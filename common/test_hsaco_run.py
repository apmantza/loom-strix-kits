#!/usr/bin/env python3
"""common/hsaco_run.py without a GPU. Recurrences it prevents:
  - argument metadata read wrong (an offset or kind off silently feeds a kernel garbage): every kernel in every code object
    under DIR is checked against llvm-readelf's own reading of the same note;
  - a kernel picked by prefix (g_gemm_x_m256 matched for g_gemm_x_m256_acc) or a config region evaluated past its own
    `kernel.launch.config`: every kernel.def in a real program is resolved by exact name, and its region either evaluates or
    is refused with the unsupported line, never guessed;
  - an argument missing, given twice or misspelt passing the kernarg packer;
  - another engine's code object (no argument names in its metadata) launched with arguments bound by guess: --arg-names
    must name them in order, and a missing or miscounted list is refused;
  - a buffer smaller than the kernel's view of it launched anyway (q104 11-22: a GPU fault naming no buffer): view_needs sizes
    each zero-offset view from the source and the given scalars.
usage: test_hsaco_run.py PROGRAM.loom CODE_OBJECT_DIR"""
import glob, os, re, statistics, subprocess, sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import hsaco_run as hr  # noqa: E402

fails = 0


def ok(cond, what):
    global fails
    print(("ok  " if cond else "FAIL") + " " + what)
    fails += not cond


def readelf_args(path):
    """kernel -> [(name, offset, size, kind)] from llvm-readelf --notes (the reference reading, its YAML read line by line)."""
    t = subprocess.run(["llvm-readelf-21", "--notes", path], capture_output=True, text=True).stdout.split("\n")
    out, args, cur, name = {}, None, None, None
    for l in t:
        if l.startswith("  - .args:"):
            args, cur, name = [], None, None
        elif args is not None and re.match(r"^      - \.", l):
            cur = {}; args.append(cur); l = l.replace("- ", "  ", 1)
        if args is None:
            continue
        m = re.match(r"^(\s+)(\.\w+):\s+(?:!str )?(\S+)?", l)
        if not m:
            continue
        ind, k, v = len(m.group(1)), m.group(2), m.group(3)
        if ind >= 8 and cur is not None:
            cur[k] = v
        elif ind == 4:
            cur = None
            if k == ".name":
                name = v
                out[name] = [(x.get(".name", ""), int(x[".offset"]), int(x[".size"]), x[".value_kind"]) for x in args]
    return out


class FakeDev:
    """hsaco_run.Hip's boundary in host memory (the device is the one process boundary; no GPU here): a bump allocator over a byte
    array, kernels as Python callables over (memory, kernarg packet), timings from a list. Records each timed launch's packet.
    Queued mode (enqueue / events / record / sync / elapsed): a kernel runs at enqueue (in order, as the null stream does); its device
    time is the callable's `ms` attribute (default 1.0) added to a device clock; an event stamps the clock; reading an event recorded
    after the last sync is an error (HIP: not ready). `ops` logs every launch ('launch' clean, 'enqueue', 'timed'), record and sync."""
    def __init__(self, times=()):
        import numpy as np
        self.mem, self.top, self.times, self.timed_packets = np.zeros(1 << 21, np.uint8), 4096, list(times), []
        self.ops, self.clock, self.stamp, self.synced, self.packets = [], 0.0, {}, set(), []

    def alloc(self, n):
        a = self.top; self.top += -(-n // 4096) * 4096
        assert self.top <= len(self.mem), "fake device out of memory"
        return a

    def write(self, addr, data):
        self.mem[addr:addr + len(data)] = data

    def read(self, addr, n):
        return self.mem[addr:addr + n].copy()

    def prepare(self, kargs):
        return kargs

    def _run(self, kind, fn, prep):
        fn(self.mem, prep); self.clock += getattr(fn, "ms", 1.0)
        self.ops.append((kind, getattr(fn, "label", "?"))); self.packets.append((kind, getattr(fn, "label", "?"), prep))

    def launch(self, fn, prep, what, grid=None, block=None):
        self._run("launch", fn, prep); self.ops.append(("sync",))

    def enqueue(self, fn, prep, grid=None, block=None):
        self._run("enqueue", fn, prep)

    def timed(self, fn, prep):
        self._run("timed", fn, prep); self.timed_packets.append(prep); self.ops.append(("sync",))
        return self.times.pop(0) if self.times else getattr(fn, "ms", 1.0)

    def events(self, n):
        return [(2 * i, 2 * i + 1) for i in range(n)]

    def record(self, e):
        self.stamp[e] = self.clock; self.synced.discard(e); self.ops.append(("record", e))

    def sync(self):
        self.synced |= set(self.stamp); self.ops.append(("sync",))

    def elapsed(self, e0, e1):
        assert e0 in self.synced and e1 in self.synced, "event read before a sync (HIP: not ready)"
        return self.stamp[e1] - self.stamp[e0]


def cold_cache_checks():
    """--rotate / --anchor (measure, rotation_plan, memory_guard, anchor_drift, llc_bytes) on the fake device. Recurrences: the
    harness re-reading one cached copy while claiming cold timing (copies not cycled, or cycled per round so arm B reads what arm A
    just pulled in); copies filled differently (a copy's output then differs for a reason that is not the kernel); a rotation
    that fills the box's memory while live serves ~53 GB; anchor drift computed against the wrong window or rounds silently dropped;
    --rotate auto sized from a figure nobody measured (TensorFold states 64 MiB; this chip's KFD topology says L2 2 + L3 32 MiB)."""
    import numpy as np, struct, tempfile
    meta = {".args": [{".name": "x", ".offset": 0, ".size": 8, ".value_kind": "global_buffer"},
                      {".name": "w", ".offset": 8, ".size": 8, ".value_kind": "global_buffer"},
                      {".name": "y", ".offset": 16, ".size": 8, ".value_kind": "global_buffer"},
                      {".name": "n", ".offset": 24, ".size": 4, ".value_kind": "by_value"}], ".kernarg_segment_size": 32}
    _, alias = hr.bind_names(meta, None)

    def kern(mem, ka, bias=0):                             # y[i] = x[i] + w[i] + BIAS (bytes, mod 256)
        x, w, y = struct.unpack_from("<QQQ", ka, 0); n, = struct.unpack_from("<i", ka, 24)
        mem[y:y + n] = ((mem[x:x + n].astype(np.int32) + mem[w:w + n] + bias) % 256).astype(np.uint8)
    n = 3000
    spec = {"x": (n, "u8"), "w": (n, "u8"), "y": (n, "zero")}
    rng = np.random.default_rng(1)
    host = {k: hr.fill(s, h, rng) for k, (s, h) in spec.items()}
    # 1. plan: copies = fewest reaching the target over the rotated (non write-only) buffers; unknown write-only refused
    rot, per, copies = hr.rotation_plan(spec, ["y"], 5 * 2 * n - 1)
    ok((rot, per, copies) == (["x", "w"], 2 * n, 5), f"plan: x and w rotate, y single, 5 copies reach {5 * 2 * n - 1} B ({rot}, {per}, {copies})")
    ok(hr.rotation_plan(spec, list(spec), 0)[2] == 1 and hr.rotation_plan(spec, ["y"], 0)[2] == 1, "rotation off: one copy")
    try:
        hr.rotation_plan(spec, ["q"], 100); ok(False, "an unknown --write-only name is refused")
    except SystemExit:
        ok(True, "an unknown --write-only name is refused")
    # 2. measure: copies allocated apart and filled identically; launches cycle copies 0..K-1 in order across arms
    dev = FakeDev()
    res, rc = hr.measure(dev, [("A", kern), ("B", kern)], meta, alias, {"n": n}, spec, host, rot, copies, compare=["y:f32"], reps=6, warmup=1)
    xs = [struct.unpack_from("<Q", p, 0)[0] for p in dev.timed_packets]
    ys = [struct.unpack_from("<Q", p, 16)[0] for p in dev.timed_packets]
    xaddr = sorted(set(xs))
    ok(len(xaddr) == copies and all(b - a >= n for a, b in zip(xaddr, xaddr[1:])), f"{copies} distinct, non-overlapping copies of x launched")
    ok(len(set(ys)) == 1, "the write-only output stays single")
    seq = [xaddr.index(v) for v in xs]
    ok(seq == [j % copies for j in range(len(seq))], f"each launch takes the next copy, across arms (sequence {seq[:12]})")
    ok(res["copy_order"]["A"] == [j % copies for j in range(2, 14, 2)] and res["copy_order"]["B"] == [j % copies for j in range(3, 14, 2)],
       f"recorded copy order per arm after the warm-up round ({res['copy_order']})")
    ok(all(np.array_equal(dev.read(a, n), host["x"]) for a in xaddr), "every copy of x holds the same bytes as the host fill")
    ok(rc == 0 and any(f"all {copies} copies equal" in l for l in res["compare"]), f"--compare checks every copy ({res['compare']})")
    # 3. a copy whose result differs is reported and fails (exit 1): every copy but the first adds 1
    first = {}

    def kern2(mem, ka):
        x, = struct.unpack_from("<Q", ka, 0); first.setdefault("x", x)
        kern(mem, ka, bias=int(x != first["x"]))
    res2, rc2 = hr.measure(FakeDev(), [("A", kern2)], meta, alias, {"n": n}, spec, host, rot, copies, compare=["y:f32"], reps=1, warmup=0)
    ok(rc2 == 1 and any("copy 1 !=" in l for l in res2["compare"]), f"a copy with a different result fails the compare ({res2['compare'][:1]})")
    # 4. memory guard: refuses over budget x free memory, passes under it; free = min(MemAvailable, free GTT)
    with tempfile.TemporaryDirectory() as t:
        mi = os.path.join(t, "meminfo"); open(mi, "w").write("MemTotal: 100 kB\nMemAvailable:   1000 kB\n")
        card = os.path.join(t, "card0", "device"); os.makedirs(card)
        open(os.path.join(card, "mem_info_gtt_total"), "w").write(str(900 * 1024)); open(os.path.join(card, "mem_info_gtt_used"), "w").write(str(100 * 1024))
        free = hr.free_memory(mi, os.path.join(t, "card*", "device"))
        ok(free[0] == 800 * 1024 and "GTT free" in free[1], f"free memory = the smaller of MemAvailable and free GTT ({free})")
        big = {"x": (100 * 1024, "u8"), "y": (4096, "zero")}
        try:
            hr.memory_guard(big, ["x"], 5, free, 0.5); ok(False, "memory guard refuses 5 x 100 KiB over 0.5 x 800 KiB")
        except SystemExit as e:
            ok("free memory" in str(e), "memory guard refuses 5 x 100 KiB over 0.5 x 800 KiB")
        ok(hr.memory_guard(big, ["x"], 3, free, 0.5) == 3 * 100 * 1024 + 4096, "memory guard passes 3 copies (304 KiB) and counts the single buffer once")
        # 5. LLC from a KFD topology: the GPU node (simd_count > 0), levels >= 2 summed, L1 left out
        for node, simd, caches in (("0", 0, [(3, 99999)]), ("1", 80, [(1, 32), (2, 2048), (3, 32768)])):
            d = os.path.join(t, "nodes", node); os.makedirs(d)
            open(os.path.join(d, "properties"), "w").write(f"cpu_cores_count 16\nsimd_count {simd}\n")
            for i, (lv, kib) in enumerate(caches):
                os.makedirs(os.path.join(d, "caches", str(i)))
                open(os.path.join(d, "caches", str(i), "properties"), "w").write(f"processor_id_low 1\nlevel {lv}\nsize {kib}\n")
        llc = hr.llc_bytes(os.path.join(t, "nodes"))
        ok(llc[0] == (2048 + 32768) * 1024 and "L2 2048 KiB + L3 32768 KiB" in llc[1], f"LLC from the GPU node, L2 + L3 ({llc})")
    # 6. anchor drift: arm A's window medians against the first window; drifting windows flagged, every round kept
    ta = [1.0] * 4 + [1.02] * 4 + [1.2] * 4 + [1.0, 1.0]
    an = hr.anchor_drift(ta, 4, 0.10)
    ok([round(w[3], 3) for w in an["windows"]] == [0.0, 0.02, 0.2, 0.0] and an["flagged"] == [8, 9, 10, 11],
       f"drift per window against the first, rounds 8-11 flagged ({[round(w[3], 3) for w in an['windows']]}, {an['flagged']})")
    ok(abs(an["max_drift"] - 0.2) < 1e-9 and hr.anchor_drift(ta, 0, 0.1) is None, "max drift reported; no anchor without N")
    dev3 = FakeDev(times=[9.0, 9.0] + [x for v in ta for x in (v, 2.0)])
    res3, _ = hr.measure(dev3, [("A", kern), ("B", kern)], meta, alias, {"n": n}, spec, host, [], 1, reps=len(ta), warmup=1, anchor=4)
    ok(res3["anchor"]["flagged"] == [8, 9, 10, 11] and len(res3["times"]["B"]) == len(ta) and res3["times"]["A"] == ta,
       "measure: the anchor reads arm A's timed rounds (warm-up excluded); flagged rounds stay in both arms' times")


def arm_checks():
    """--arm-buf / --arm-kernel (arm_options, measure's arm_host, memory_guard's arm_names) on the fake device. Recurrence (HRX-like
    q189): an A/B of one weight matrix in two byte layouts (GGUF vs re-laid-out) must launch each arm on its own weights, under
    rotation too; an override that reached no launch, or a misspelt label or buffer that fell back to the shared bytes, would time and
    compare every arm on the same input and report 'bytes equal' for a layout nobody read."""
    import numpy as np, struct
    meta = {".args": [{".name": "x", ".offset": 0, ".size": 8, ".value_kind": "global_buffer"},
                      {".name": "w", ".offset": 8, ".size": 8, ".value_kind": "global_buffer"},
                      {".name": "y", ".offset": 16, ".size": 8, ".value_kind": "global_buffer"},
                      {".name": "n", ".offset": 24, ".size": 4, ".value_kind": "by_value"}], ".kernarg_segment_size": 32}
    _, alias = hr.bind_names(meta, None)

    def kern(mem, ka):                                     # y = x + w (bytes, mod 256): the GGUF-layout reader
        x, w, y = struct.unpack_from("<QQQ", ka, 0); n, = struct.unpack_from("<i", ka, 24)
        mem[y:y + n] = ((mem[x:x + n].astype(np.int32) + mem[w:w + n]) % 256).astype(np.uint8)

    def kern_r(mem, ka):                                   # the re-laid-out reader: w stored reversed
        x, w, y = struct.unpack_from("<QQQ", ka, 0); n, = struct.unpack_from("<i", ka, 24)
        mem[y:y + n] = ((mem[x:x + n].astype(np.int32) + mem[w:w + n][::-1]) % 256).astype(np.uint8)
    n = 3000
    spec = {"x": (n, "u8"), "w": (n, "u8"), "y": (n, "zero")}
    host = {k: hr.fill(s, h, np.random.default_rng(1)) for k, (s, h) in spec.items()}
    rev = {"R": {"w": host["w"][::-1].copy()}}
    # 1. each arm launches on its own w; the relaid arm's output equals the reference's; every copy cycles per arm
    rot, per, copies = hr.rotation_plan(spec, ["y"], 3 * 2 * n)
    dev = FakeDev()
    res, rc = hr.measure(dev, [("A", kern), ("R", kern_r)], meta, alias, {"n": n}, spec, host, rot, copies, compare=["y:f32"],
                         reps=6, warmup=0, arm_host=rev)
    ws = [struct.unpack_from("<Q", p, 8)[0] for p in dev.timed_packets]
    wa, wr = set(ws[0::2]), set(ws[1::2])
    ok(len(wa) == copies and len(wr) == copies and not wa & wr, f"arm R times on its own {copies} copies of w, apart from A's ({sorted(wa)}, {sorted(wr)})")
    ok(all(np.array_equal(dev.read(a, n), rev["R"]["w"]) for a in wr) and all(np.array_equal(dev.read(a, n), host["w"]) for a in wa),
       "R's copies hold R's bytes, A's the shared bytes")
    xs = [struct.unpack_from("<Q", p, 0)[0] for p in dev.timed_packets]
    ok(set(xs[0::2]) == set(xs[1::2]), "a buffer no arm overrides stays shared")
    ok(rc == 0 and any("R == A" in l for l in res["compare"]), f"the relaid arm's output equals the reference's ({res['compare']})")
    # 2. without the override the relaid reader reads the shared bytes: the compare fails (the override is what made it pass)
    _, rc2 = hr.measure(FakeDev(), [("A", kern), ("R", kern_r)], meta, alias, {"n": n}, spec, host, rot, copies, compare=["y:f32"],
                        reps=1, warmup=0)
    ok(rc2 == 1, "without --arm-buf the relaid reader differs (exit 1)")
    # 3. arm_options refuses what would silently fall back to the shared bytes
    labels = ["A", "R"]
    k, b = hr.arm_options(["R=g_mv_relaid"], ["R:w=file:/x.bin"], labels, spec)
    ok(k == {"R": "g_mv_relaid"} and b == {"R": {"w": "file:/x.bin"}}, f"arm options parsed ({k}, {b})")
    for what, ak, ab in (("a label that is no arm", [], ["Q:w=u8"]), ("a buffer that is no --buf", [], ["R:ww=u8"]),
                         ("no fill", [], ["R:w="]), ("the first arm (the compare reference)", [], ["A:w=u8"]),
                         ("a pair twice", [], ["R:w=u8", "R:w=zero"]), ("an --arm-kernel label that is no arm", ["Q=k"], []),
                         ("an --arm-kernel twice", ["R=k", "R=k2"], [])):
        try:
            hr.arm_options(ak, ab, labels, spec); ok(False, f"arm options refuse {what}")
        except SystemExit:
            ok(True, f"arm options refuse {what}")
    # 4. the memory guard counts each arm's own copies
    free = (10 ** 9, "test")
    base = hr.memory_guard(spec, rot, copies, free, 1.0)
    ok(hr.memory_guard(spec, rot, copies, free, 1.0, ["w"]) == base + copies * 4096, "memory guard adds an arm's own w copies")


def seq_setup():
    """the sequence fixture: P1 (x -> p = x + 1), P2 (p -> m = p + 1), target T / U (m, g -> out = m + g, bytes mod 256); P1 and P2
    take 1000 / 100 ms of fake device time, T 1 and U 2, so a figure that included a predecessor cannot pass for the target's."""
    import numpy as np, struct
    def meta(bufs):
        a = [{".name": b, ".offset": 8 * i, ".size": 8, ".value_kind": "global_buffer"} for i, b in enumerate(bufs)]
        a.append({".name": "n", ".offset": 8 * len(bufs), ".size": 4, ".value_kind": "by_value"})
        return {".args": a, ".kernarg_segment_size": 8 * len(bufs) + 8}

    def kern(label, ms, f):
        def k(mem, ka):
            nb = (len(ka) - 8) // 8
            ad = struct.unpack_from("<" + "Q" * nb, ka, 0); n, = struct.unpack_from("<i", ka, 8 * nb)
            f(mem, ad, n)
        k.label, k.ms = label, ms
        return k
    add = lambda c: lambda mem, ad, n: mem.__setitem__(slice(ad[1], ad[1] + n), ((mem[ad[0]:ad[0] + n].astype(np.int32) + c) % 256).astype(np.uint8))
    tgt = lambda mem, ad, n: mem.__setitem__(slice(ad[2], ad[2] + n), ((mem[ad[0]:ad[0] + n].astype(np.int32) + mem[ad[1]:ad[1] + n]) % 256).astype(np.uint8))
    n = 3000
    mt, m1, m2 = meta(["m", "g", "out"]), meta(["x", "p"]), meta(["p", "m"])
    spec = {"x": (n, "u8"), "p": (n, "zero"), "m": (n, "u8"), "g": (n, "u8"), "out": (n, "zero")}
    host = {k: hr.fill(s, h, np.random.default_rng(3)) for k, (s, h) in spec.items()}
    pre = [{"name": "P1", "fn": kern("P1", 1000.0, add(1)), "meta": m1, "alias": hr.bind_names(m1, None)[1], "scalars": {"n": n},
            "grid": (1, 1, 1), "block": (32, 1, 1)},
           {"name": "P2", "fn": kern("P2", 100.0, add(1)), "meta": m2, "alias": hr.bind_names(m2, None)[1], "scalars": {"n": n},
            "grid": (1, 1, 1), "block": (32, 1, 1)}]
    arms = [("A", kern("A", 1.0, tgt)), ("B", kern("B", 2.0, tgt))]
    return n, mt, hr.bind_names(mt, None)[1], spec, host, pre, arms


def order_checks():
    """--order (launch_order, measure's ORDER, the per-predecessor record). Recurrence (HRX-like E858): in a fixed arm order every arm
    always follows the same arm, so a predecessor's residue lands on one arm only: q295's decode arms launched after rec_nold read
    +6 us of 25 and the A/A pair base2 / base 1.112 forward vs 0.849 reverse; q293's combo moved ~8 % with the order. The fake device
    adds that residue (0.3 ms on the launch after arm N); A and B are the same kernel (an A/A pair) with N between them."""
    n, mt, at, spec, host, _, _ = seq_setup()
    for k in range(1, 10):
        s = hr.launch_order(k, "balanced")
        pairs = [(s[i], s[(i + 1) % len(s)]) for i in range(len(s))]
        ok(len(s) == k * k and sorted(pairs) == [(a, b) for a in range(k) for b in range(k)],
           f"balanced {k} arms: every ordered pair adjacent exactly once per {k * k}-launch cycle")
    ok(hr.launch_order(5, "balanced") == hr.launch_order(5, "balanced") and hr.launch_order(4) == [0, 1, 2, 3],
       "the balanced order is deterministic; fixed is the given order")
    s8 = hr.launch_order(8, "balanced")
    spread = max(abs(sum(i for i, x in enumerate(s8) if x == a) / 8 - 31.5) for a in range(8))
    ok(spread < 0.25 * 64, f"balanced 8 arms: no arm front-loaded in the cycle (worst mean position {spread:.1f} launches off centre)")
    worst2 = {}
    for k in (3, 4, 6, 7, 8):
        s2, c2 = hr.launch_order(k, "balanced"), {}
        for i in range(len(s2)):
            c2[s2[i], s2[(i + 2) % len(s2)]] = c2.get((s2[i], s2[(i + 2) % len(s2)]), 0) + 1
        worst2[k] = max(c2.values())
    ok(all(v <= 2 for v in worst2.values()), f"balanced: no ordered pair two launches apart more than twice per cycle "
       f"(q295's residue reached lag 2: +2 us; worst per arm count {worst2})")

    class CarryDev(FakeDev):
        def _run(self, kind, fn, prep):
            lab = getattr(fn, "label", "?")
            extra = 0.3 if kind != "launch" and getattr(self, "last", None) == "N" else 0.0
            fn(self.mem, prep); self.clock += getattr(fn, "ms", 1.0) + extra
            self.ops.append((kind, lab)); self.packets.append((kind, lab, prep))
            if kind != "launch":
                self.last = lab

        def timed(self, fn, prep):
            c0 = self.clock; self._run("timed", fn, prep); self.ops.append(("sync",))
            return self.clock - c0
    import struct, numpy as np

    def k(label):
        def f(mem, ka):
            a0, a1, a2 = struct.unpack_from("<QQQ", ka, 0); m, = struct.unpack_from("<i", ka, 24)
            mem[a2:a2 + m] = ((mem[a0:a0 + m].astype(np.int32) + mem[a1:a1 + m]) % 256).astype(np.uint8)
        f.label, f.ms = label, 1.0
        return f
    fwd = [("A", k("A")), ("N", k("N")), ("B", k("B"))]
    for mode in ("sync", "queued"):
        rat = {}
        for name, arms in (("forward", fwd), ("reverse", fwd[::-1])):
            for order in ("fixed", "balanced"):
                res, _ = hr.measure(CarryDev(), arms, mt, at, {"n": n}, spec, host, [], 1, reps=6, warmup=3, mode=mode, order=order)
                t = res["times"]
                rat[name, order] = statistics.median(t["B"]) / statistics.median(t["A"])
                if order == "balanced":
                    after = {lab: sorted({round(x, 6) for x, q in zip(t[lab], res["pred"][lab]) if q == "N"}) for lab in t}
                    ok(after["A"] == after["B"] == [1.3] and len(res["pred"]["A"]) == 6 and res.get("order") == "balanced",
                       f"{mode} {name} balanced: the record names each launch's predecessor (A and B after N: {after['A']} {after['B']})")
        ok(abs(rat["forward", "fixed"] - 1.3) < 1e-9 and abs(rat["reverse", "fixed"] - 1 / 1.3) < 1e-9,
           f"{mode}: the fake carryover reproduces E858's shape in a fixed order (B / A {rat['forward', 'fixed']:.3f} forward, "
           f"{rat['reverse', 'fixed']:.3f} reverse)")
        ok(abs(rat["forward", "balanced"] - 1) < 1e-9 and abs(rat["reverse", "balanced"] - 1) < 1e-9,
           f"{mode}: balanced order, the A/A pair reads 1 in both orders ({rat['forward', 'balanced']:.3f}, {rat['reverse', 'balanced']:.3f})")
    try:
        hr.measure(FakeDev(), fwd, mt, at, {"n": n}, spec, host, [], 1, reps=4, warmup=1, mode="queued", order="balanced")
        ok(False, "balanced with reps not a multiple of the arms is refused")
    except SystemExit as e:
        ok("multiple" in str(e), f"balanced with reps not a multiple of the arms is refused ({e})")


def guarded(check):
    """run a check; an exception (the unchanged code has no --pre / --queued) is one FAIL line, not a crash of the whole file"""
    try:
        check()
    except Exception as e:                                 # noqa: BLE001
        ok(False, f"{check.__name__}: {type(e).__name__}: {e}")


def seq_order_checks():
    """1. order: with two predecessors and two arms every round is P1 P2 A P1 P2 B, in --sync and --queued, and only A / B carry
    times. Recurrence (DESIGN servedseq 11-28): a sequence that timed the predecessor would report vsplit's 1.15 ms as the combine's."""
    n, mt, at, spec, host, pre, arms = seq_setup()
    for mode in ("sync", "queued"):
        dev = FakeDev()
        res, rc = hr.measure(dev, arms, mt, at, {"n": n}, spec, host, [], 1, reps=5, warmup=2, pre=pre, mode=mode)
        clean = next(i for i, o in enumerate(dev.ops) if o[0] in ("enqueue", "timed"))
        loop = [o[1] for o in dev.ops[clean:] if o[0] in ("enqueue", "timed", "launch")]
        ok(loop == ["P1", "P2", "A", "P1", "P2", "B"] * 7, f"{mode}: every round (warm-up too) is P1 P2 A P1 P2 B ({loop[:8]})")
        ok(res["times"] == {"A": [1.0] * 5, "B": [2.0] * 5}, f"{mode}: only the target is timed, never a predecessor ({res['times']})")
        ok(res.get("mode") == mode, f"{mode}: the result names its timing mode ({res.get('mode')})")


def seq_pair_checks():
    """2. pairing: without --rotate the target reads the buffer its predecessor just wrote (the served pairing); with --rotate the
    predecessors keep copy 0 and the target cycles copies 1..K-1, never 0. Recurrence: a 'detached' arm that silently read the fresh
    partials would make the served-pairing and detached arms equal by construction (H-pred-data, DESIGN section 1)."""
    import struct
    n, mt, at, spec, host, pre, arms = seq_setup()
    arms = arms[:1]
    m_of = lambda dev, lab, off: [struct.unpack_from("<Q", p, off)[0] for k, l, p in dev.packets if l == lab and k != "launch"]
    for mode in ("sync", "queued"):
        dev = FakeDev()
        hr.measure(dev, arms, mt, at, {"n": n}, spec, host, [], 1, reps=6, warmup=1, pre=pre, mode=mode)
        tm, pm = set(m_of(dev, "A", 0)), set(m_of(dev, "P2", 8))
        ok(len(tm) == 1 and tm == pm, f"{mode}, no rotation: the target's m is the address P2 wrote ({tm}, {pm})")
        tb = dict((k, (s, h)) for k, (s, h) in spec.items() if k in ("m", "g", "out"))
        rot, per, copies = hr.rotation_plan(tb, ["out"], 3 * 2 * n, producer=True)
        ok((rot, copies) == (["m", "g"], 4), f"{mode}: the target's buffers rotate; 3 target copies + the producer's copy 0 ({rot}, {copies})")
        dev = FakeDev()
        res, _ = hr.measure(dev, arms, mt, at, {"n": n}, spec, host, rot, copies, reps=9, warmup=1, pre=pre, mode=mode)
        tm, pm = m_of(dev, "A", 0), set(m_of(dev, "P2", 8))
        addrs = sorted(set(tm) | pm)
        seq = [addrs.index(a) for a in tm]
        ok(len(pm) == 1 and addrs.index(next(iter(pm))) == 0, f"{mode}: the predecessors always bind copy 0 ({pm})")
        ok(seq == [1 + j % 3 for j in range(10)] and not set(tm) & pm, f"{mode}: the target cycles copies 1..3, never 0 ({seq})")
        ok(res["copy_order"]["A"] == [1 + j % 3 for j in range(1, 10)], f"{mode}: copy order recorded ({res['copy_order']})")


def seq_failclosed_checks():
    """3. fail closed: a --buf no launch binds; a predecessor missing a buffer; --pre-scalar / --pre-grid for a kernel not in --pre;
    --pre-grid and --pre-workload together; a kernel given twice in --pre; --arm-buf beside --pre (an arm's own buffer the shared
    predecessor never writes). Recurrence: E318's ablation that matched nothing ran and was timed as if it had."""
    n, mt, at, spec, host, pre, arms = seq_setup()
    launches = [("target", mt, at)] + [(p["name"], p["meta"], p["alias"]) for p in pre]
    plan = hr.bind_plan(launches, spec)
    ok(plan == {"target": ["m", "g", "out"], "P1": ["x", "p"], "P2": ["p", "m"]}, f"bind plan per launch ({plan})")
    for what, call in (
            ("a --buf no launch binds", lambda: hr.bind_plan(launches, {**spec, "z": (8, "zero")})),
            ("a predecessor missing a buffer", lambda: hr.measure(FakeDev(), arms, mt, at, {"n": n}, {k: v for k, v in spec.items() if k != "x"},
                                                                  host, [], 1, reps=1, warmup=0, pre=pre)),
            ("--pre-scalar for a kernel not in --pre", lambda: hr.pre_options(["P1=a.hsaco"], [], [], ["P9:n=1"])),
            ("--pre-grid for a kernel not in --pre", lambda: hr.pre_options(["P1=a.hsaco"], ["P9:1,1,1"], [], [])),
            ("--pre-workload for a kernel not in --pre", lambda: hr.pre_options(["P1=a.hsaco"], [], ["P9:tokens=8"], [])),
            ("--pre-grid and --pre-workload together", lambda: hr.pre_options(["P1=a.hsaco"], ["P1:1,1,1"], ["P1:tokens=8"], [])),
            ("a kernel twice in --pre", lambda: hr.pre_options(["P1=a.hsaco", "P1=b.hsaco"], [], [], [])),
            ("--pre without =OBJ", lambda: hr.pre_options(["P1"], [], [], [])),
            ("--arm-buf beside --pre", lambda: hr.pre_options(["P1=a.hsaco"], [], [], [], arm_buf=["B:g=u8"]))):
        try:
            call(); ok(False, f"refused: {what}")
        except SystemExit:
            ok(True, f"refused: {what}")
    po = hr.pre_options(["P1=a.hsaco", "P2=b.hsaco"], ["P2:4,1,1"], ["P1:tokens=8"], ["P1:n=3,k=2", "P2:n=4"])
    ok([(p["name"], p["obj"], p["grid"], p["workload"], p["scalars"]) for p in po]
       == [("P1", "a.hsaco", None, {"tokens": 8}, {"n": 3, "k": 2}), ("P2", "b.hsaco", (4, 1, 1), None, {"n": 4})],
       f"pre options parsed in launch order ({po})")


def seq_sync_checks():
    """4. synchronisations in the timing loop: --queued at most one per 64 rounds (+ the warm-up's end and the final drain), --sync
    one per launch; elapsed times read only after a sync. Recurrence (HRX-like E487, servedseq DESIGN section 0): the per-launch host
    sync idled the GPU between launches, every failed harness reproduction ran with busy >= 50 % in 0 % of telemetry samples."""
    import math
    n, mt, at, spec, host, pre, arms = seq_setup()
    for mode, warm, reps in (("queued", 10, 200), ("sync", 10, 200), ("queued", 0, 64)):
        dev = FakeDev()
        res, _ = hr.measure(dev, arms[:1], mt, at, {"n": n}, spec, host, [], 1, reps=reps, warmup=warm, pre=pre, mode=mode)
        clean = next(i for i, o in enumerate(dev.ops) if o[0] in ("enqueue", "timed"))
        syncs = sum(o[0] == "sync" for o in dev.ops[clean:])
        cap = math.ceil((warm + reps) / 64) + 1 if mode == "queued" else warm + reps
        ok(syncs <= cap if mode == "queued" else syncs == cap, f"{mode} {warm}+{reps} rounds: {syncs} syncs in the loop (cap {cap})")
        ok(len(res["times"]["A"]) == reps and all(t == 1.0 for t in res["times"]["A"]), f"{mode}: {reps} target times, each the target's own")
        ok(mode == "sync" or (res.get("warmup_s") is not None and res["warmup_s"] >= 0), f"{mode}: the warm-up's wall seconds reported ({res.get('warmup_s')})")
        # the timed loop's wall-clock span (epoch s), so a step reads the telemetry samples of the timed loop only, not the process's
        # setup (servedseq DESIGN section 0: a whole-process summary averaged python start, fills and uploads into the 0.8-1.25 GHz)
        lw = res.get("loop_wall")
        ok(lw is not None and len(lw) == 2 and 1.7e9 < lw[0] <= lw[1], f"{mode}: the timed loop's wall span reported ({lw})")


def seq_clean_checks():
    """5. clean launch: in sequence mode the target's clean launch runs after its predecessors', so --compare / --save see the target
    reading the predecessors' output. Recurrence: a compare done on host-filled inputs while the timed loop reads produced ones."""
    import numpy as np, tempfile
    n, mt, at, spec, host, pre, arms = seq_setup()
    with tempfile.TemporaryDirectory() as t:
        res, rc = hr.measure(FakeDev(), arms, mt, at, {"n": n}, spec, host, [], 1, compare=["out:f32"], save=[f"out={t}/o"], reps=1,
                             warmup=0, pre=pre, mode="queued")
        out = np.fromfile(f"{t}/o.A.bin", np.uint8)
        want = ((host["x"].astype(np.int32) + 2 + host["g"]) % 256).astype(np.uint8)
        ok(np.array_equal(out, want), "the clean launch's out = (x + 2) + g: the target read P2's output, not the host fill of m")
        ok(rc == 0 and any("B == A" in l for l in res["compare"]), f"--compare across arms after the predecessors ({res['compare']})")


def arg_layout_checks():
    # Recurrence (HRX-like E534, 11-25): with --arg-names every hipcc code object failed with KeyError '.name' in the layout check,
    # which read the name of the hidden arguments that name_args leaves unnamed.
    import copy
    meta = {".args": [{".offset": 0, ".size": 8, ".value_kind": "global_buffer"}, {".offset": 8, ".size": 4, ".value_kind": "by_value"},
                      {".offset": 16, ".size": 8, ".value_kind": "hidden_block_count_x"}], ".kernarg_segment_size": 24}
    try:
        lay = hr.arg_layout(hr.name_args(copy.deepcopy(meta), ["X", "M"]))
    except KeyError as e:
        lay = repr(e)
    ok(lay == [("X", 0, 8, "global_buffer"), ("M", 8, 4, "by_value"), (None, 16, 8, "hidden_block_count_x")],
       f"the layout check reads a --arg-names code object, hidden arguments unnamed ({lay})")


def main():
    cold_cache_checks()
    arm_checks()
    arg_layout_checks()
    for check in (seq_order_checks, seq_pair_checks, seq_failclosed_checks, seq_sync_checks, seq_clean_checks, order_checks):
        guarded(check)
    if len(sys.argv) < 3:                                  # the checks below need a real program and its code objects
        print("(no PROGRAM.loom CODE_OBJECT_DIR: metadata, region and packer checks skipped)")
        sys.exit(1 if fails else 0)
    prog, objdir = sys.argv[1], sys.argv[2]
    # 1. metadata against llvm-readelf, every code object
    objs = sorted(glob.glob(os.path.join(objdir, "**", "*.hsaco"), recursive=True))
    ok(len(objs) > 50, f"{len(objs)} code objects found")
    bad, n = [], 0
    for p in objs:
        ref = readelf_args(p)
        for k, args in ref.items():
            m = hr.kernel_meta(p, k)
            mine = [(a.get(".name", ""), a[".offset"], a[".size"], a[".value_kind"]) for a in m[".args"]]
            n += 1
            if mine != args:
                bad.append((p, k))
    ok(n > 50 and not bad, f"argument layouts of {n} kernels equal llvm-readelf's ({len(bad)} differ: {bad[:2]})")
    # 2. every kernel.def in the program: exact-name lookup; the region evaluates or is refused
    src = open(prog).read()
    names = re.findall(r'^kernel\.def\b[^\n]*?export\("([\w.]+)"\)', src, re.M)
    evaluated, refused, wrong = 0, [], []
    for name in names:
        work, body, dev = hr.loom_kernel(src, name)
        hdr = [l for l in src.split("\n") if l.startswith("kernel.def") and f'export("{name}")' in l]
        if len(hdr) != 1 or not re.search(r"@" + re.escape(name) + r"\(", hdr[0]):
            wrong.append(name)
        try:
            grid, block = hr.eval_config(body, {w: 4096 for w in work})
            evaluated += all(g >= 1 for g in grid) and all(b >= 1 for b in block)
        except SystemExit as e:
            refused.append((name, str(e)[:60]))
    ok(not wrong, f"{len(names)} kernel.defs resolved by exact name ({len(wrong)} not: {wrong[:3]})")
    ok(all("unsupported line" in r for _, r in refused), f"{evaluated} regions evaluated, {len(refused)} refused with the line: {refused[:2]}")
    ok(evaluated >= len(names) - 10, "nearly every region evaluates (index arithmetic only)")
    # 3. the packer refuses incomplete, doubled or unknown arguments
    gemm = [p for p in objs if os.path.basename(p) == "g_gemm_iq4_nl_store_m256.hsaco"]
    if gemm:
        m = hr.kernel_meta(gemm[0], "g_gemm_iq4_nl_store_m256")
        _, _, dev = hr.loom_kernel(src, "g_gemm_iq4_nl_store_m256")
        args, alias = hr.bind_names(m, dev)
        sc, pt = {"rows": 1024, "k": 5120, "n": 17408}, {"x": 16, "scales": 32, "w": 48, "y": 64}
        kb = hr.pack_kernargs(m, alias, sc, pt)
        import struct
        ok(struct.unpack_from("<iii", kb, 0) == (1024, 5120, 17408) and struct.unpack_from("<QQQQ", kb, 16) == (16, 32, 48, 64),
           "kernargs land at the metadata offsets in source order (x, scales, w, y = binding0..3)")
        for what, s2, p2 in (("missing", sc, {k: v for k, v in pt.items() if k != "w"}),
                             ("twice", {**sc, "k_arg": 1}, pt), ("unknown", {**sc, "kk": 1}, pt)):
            try:
                hr.pack_kernargs(m, alias, s2, p2); ok(False, f"packer refuses an argument {what}")
            except SystemExit:
                ok(True, f"packer refuses an argument {what}")
    # 4. file fill (a launch's metadata packets): bytes in order, zero-padded, oversize refused. Recurrence: a packet file
    #    longer than its buffer silently truncated would launch the head kernel with a wrong span count.
    import numpy as np, tempfile
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "m.bin"); np.array([8, 0, 0, 0, 1], np.int32).tofile(p)
        b = hr.fill(32, "file:" + p, np.random.default_rng(0))
        ok(list(b[:20].view(np.int32)) == [8, 0, 0, 0, 1] and not b[20:].any() and len(b) == 32, "file fill keeps the bytes and zero-pads")
        try:
            hr.fill(16, "file:" + p, np.random.default_rng(0)); ok(False, "file fill refuses a file larger than its buffer")
        except SystemExit:
            ok(True, "file fill refuses a file larger than its buffer")
    # 5. unnamed arguments (a hipcc build of another engine's kernel): named in order, or refused
    import copy
    meta = {".args": [{".offset": 0, ".size": 8, ".value_kind": "global_buffer"}, {".offset": 8, ".size": 4, ".value_kind": "by_value"},
                      {".offset": 16, ".size": 8, ".value_kind": "hidden_block_count_x"}], ".kernarg_segment_size": 24}
    m = hr.name_args(copy.deepcopy(meta), ["X", "M"])
    ok([x.get(".name") for x in m[".args"]] == ["X", "M", None], "--arg-names names the non-hidden arguments in order")
    for what, names in (("without --arg-names", None), ("with a wrong count", ["X"])):
        try:
            hr.name_args(copy.deepcopy(meta), names); ok(False, f"unnamed arguments refused {what}")
        except SystemExit:
            ok(True, f"unnamed arguments refused {what}")
    # 6. buffer sizes against the kernel's own views (view_needs). Recurrence (q104 11-22): the norm kernel's h16 view is
    #    [tokens]x162x32xf16 (padded rows), the run gave tokens x 5120 f16 and the GPU faulted naming no buffer.
    need, skipped = hr.view_needs(src, "g_post_add_norm_rs_live_lv", {"tokens": 4096})
    if need:
        ok(need.get("h16", (0,))[0] == 4096 * 162 * 32 * 2, f"h16's padded view sized from the source ({need.get('h16')})")
        ok(need.get("info", (0,))[0] == 4096 * 16 and skipped == 0, f"every view of the norm kernel sized ({len(need)} buffers, {skipped} skipped)")
        n2, s2 = hr.view_needs(src, "g_post_add_norm_rs_live_lv", {})
        ok("h16" not in n2 and s2 > 0, "a dimension with no value given is counted unsized, not guessed")
    toy = """kernel.def export("t") @t(%n: index) {
} launch(%n_arg: index, %a: buffer, %b: buffer) {
  %z = index.constant 0 : offset
  %o = index.constant 64 : offset
  %av = buffer.view %a[%z] : buffer -> view<[%n]x4xf32>
  %bv = buffer.view %b[%o] : buffer -> view<8xf32>
  kernel.return
}"""
    n3, s3 = hr.view_needs(toy, "t", {"n_arg": 3})
    ok(n3 == {"a": (48, "view<[%n]x4xf32>")} and s3 == 1, f"_arg names resolve; a non-zero offset is skipped, not sized ({n3}, {s3})")
    # 7. timing refused at a power level other than auto (E300: kernel A/Bs at profile_standard said 2x where serving gave 3-8 %);
    #    counts allowed with HSACO_RUN_ANY_LEVEL=1 (counters.sh); dry runs unaffected. The level comes from a fake file: no GPU is touched
    #    (the refusal precedes device setup).
    if gemm:
        with tempfile.TemporaryDirectory() as t:
            lf = os.path.join(t, "level"); open(lf, "w").write("profile_standard\n")
            base = [sys.executable, os.path.join(H, "hsaco_run.py"), "--kernel", "g_gemm_iq4_nl_store_m256", "--loom", sys.argv[1],
                    "--workload", "rows=1024,n=17408", "--scalar", "rows=1024,k=5120,n=17408", "--buf", "x=1:zero", "--buf", "scales=1:zero",
                    "--buf", "w=1:zero", "--buf", "y=1:zero", f"A={gemm[0]}"]
            env = dict(os.environ, HSACO_RUN_LEVEL_FILE=lf); env.pop("HSACO_RUN_ANY_LEVEL", None)
            r = subprocess.run(base, capture_output=True, text=True, env=env)
            ok(r.returncode != 0 and "not auto" in (r.stdout + r.stderr), "timing at profile_standard refused (exit nonzero, 'not auto')")
            r = subprocess.run(base + ["--dry-run"], capture_output=True, text=True, env=env)
            ok("not auto" not in r.stderr, "a dry run at profile_standard is not refused")
            # the CLI wires the rotation plan and the memory guard ahead of any device (dry run)
            rb = [x if x != "scales=1:zero" else "scales=8192:zero" for x in base]   # scales sized to its view (8 B x rows)
            r = subprocess.run(rb + ["--dry-run", "--rotate-bytes", "30000", "--write-only", "y"], capture_output=True, text=True, env=env)
            ok(r.returncode == 0 and "rotation: 4 copies" in r.stdout and "single: ['y']" in r.stdout, f"--rotate-bytes plans copies in a dry run ({r.stdout[-160:]!r})")
            r = subprocess.run(rb + ["--dry-run", "--rotate-bytes", "30000", "--mem-budget", "1e-12"], capture_output=True, text=True, env=env)
            ok(r.returncode != 0 and "free memory" in r.stderr, "the memory guard refuses through the CLI before any device")
    # 8. sequence mode through the CLI on the served attention trio (dry run, no device): split and vsplit before the combine, one
    #    buffer pool bound by name, the served grids; an unused buffer, an unknown --pre-scalar kernel and --sync with --queued refused.
    #    Recurrence: the q267 step's arms bind the real kernels' names; a binding the unit fixture accepts but the CLI refuses (or the
    #    reverse) would only show in the window.
    trio = {k: os.path.join(objdir, k + ".hsaco") for k in ("g_attention_split", "g_attention_vsplit", "g_attention_combine")}
    if all(os.path.exists(p) for p in trio.values()):
        C, T = 81472, 8
        seq = [sys.executable, os.path.join(H, "hsaco_run.py"), "--dry-run", "--loom", prog, "--kernel", "g_attention_combine",
               "--workload", f"tokens={T}", "--scalar", f"tokens_arg={T},sliding=0",
               "--pre", f"g_attention_split={trio['g_attention_split']}", "--pre", f"g_attention_vsplit={trio['g_attention_vsplit']}",
               "--pre-scalar", f"g_attention_split:tokens={T},layer=0,sliding=0,context={C},pool={C}",
               "--pre-scalar", f"g_attention_vsplit:tokens={T},layer=0,sliding=0,context={C},pool={C}",
               "--buf", f"q={T * 6144 * 4}:f32u", "--buf", "info=128:zero", "--buf", "tiles=128:zero",
               "--buf", f"origins={(10 + C // 16) * 4}:zero", "--buf", f"arena={33 * C * 1024}:zero",
               "--buf", f"part_acc={T * 24 * 64 * 256 * 4}:f32u", "--buf", f"part_ml={T * 24 * 64 * 2 * 4}:zero",
               "--buf", f"gate={T * 6144 * 4}:f32u", "--buf", f"out={T * 6144 * 4}:zero", "--write-only", "out",
               f"live={trio['g_attention_combine']}"]
        env = dict(os.environ); env.pop("HSACO_RUN_LEVEL_FILE", None)
        r = subprocess.run(seq + ["--queued", "--rotate-bytes", str(70 << 20)], capture_output=True, text=True, env=env)
        out = r.stdout
        ok(r.returncode == 0 and "grid (8, 24, 1) x workgroup (32, 1, 1)" in out and "pre g_attention_split: grid (8, 4, 64)" in out
           and "pre g_attention_vsplit: grid (8, 4, 64) x workgroup (192, 1, 1)" in out, f"the served trio binds and sizes as served ({(out + r.stderr)[-300:]!r})")
        ok("producer copy 0" in out and "'part_acc'" in out.split("rotation:")[-1] and "arena" not in out.split("rotation:")[-1].split(";")[0],
           "sequence rotation: the combine's buffers rotate (part_acc), the predecessors' own (arena) do not")
        for what, extra, why in (("an unused --buf", ["--buf", "spare=64:zero"], "no launch binds"),
                                 ("--pre-scalar for a kernel not in --pre", ["--pre-scalar", "g_x:a=1"], "not in --pre"),
                                 ("--sync with --queued", ["--sync", "--queued"], "not allowed with")):
            r = subprocess.run(seq + extra, capture_output=True, text=True, env=env)
            ok(r.returncode != 0 and why in r.stdout + r.stderr, f"the CLI refuses {what}, saying '{why}' ({(r.stdout + r.stderr).strip().splitlines()[-1][:120]!r})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
