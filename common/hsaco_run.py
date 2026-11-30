#!/usr/bin/env python3
"""Launch any Loom (or other) kernel from its code object through HIP, outside Loom: timing, an A/B of several code objects of
the same kernel (two compilers, two specialisations) on identical inputs, output comparison, and a process rocprofv3 can see
(Loom drives /dev/kfd itself; common/counters.sh -- hsaco_run.py ... gives the kernel's hardware counters).

What it reads instead of being told:
  - the kernel arguments (names, offsets, sizes, kinds, kernarg size, workgroup size) from the code object's AMDGPU metadata
    note; hidden arguments are zero-filled;
  - the workgroup grid from the kernel's `kernel.launch.config` region in the .loom source (--loom), evaluated on the workload
    values (--workload): index.constant / add / sub / mul / div / ceildiv / rem / min / max. A region with anything else (an
    indirect grid read from a buffer, a select) is refused: pass --grid X,Y,Z;
  - the device signature (`} launch(...)`) names scalars and buffers: --scalar and --buf accept the source names (k_arg or k)
    or the metadata names (k, binding2).
Buffers: --buf NAME=BYTES[:FILL], FILL = zero | f16u | f32u | u8 | file:PATH (uniform: f16/f32 in [-1, 1], bytes 0..255; raw file bytes, zero-padded; constant operands
raise clocks on this power-limited chip, E15) | byte:0xNN | f32:VALUE. Every buffer the kernel takes must be given (fail closed).
--save NAME=PREFIX writes buffer NAME after the clean launch to PREFIX.LABEL.bin.
--compare NAME[:f32|f16] after one launch per object: bytes equal, else the max absolute difference (exit 1 when they differ).
Cold cache: --rotate auto|BYTES keeps K identically filled copies of every buffer not --write-only (K copies together reach BYTES;
auto = 2 x the GPU's L2 + L3 from the KFD topology, 2 x 34 MiB on gfx1151) and gives each launch the next copy, so no launch reads
what the one before it left in cache; --compare then checks every copy's output. Refused over --mem-budget x free memory.
--anchor N: arm A's median per N-round window against the first window's; rounds past --drift are flagged, kept. --json FILE: the
result, every figure labelled a hypothesis (harness figures diagnose; the seeded served bench decides).
Arms that differ in more than the code object: --arm-kernel LABEL=NAME launches kernel NAME from LABEL's object (a prototype compiled
under another export name; --kernel still names the .loom launch region and the argument layout every arm must share);
--arm-buf LABEL:NAME=FILL gives arm LABEL its own buffer NAME (same size as --buf NAME, its own copies under --rotate) filled with
FILL, e.g. the same weights in another byte layout: every other arm reads the shared buffer, and --compare still checks every arm's
output against the first arm's.
Served sequence (HRX-like servedseq 11-28): --pre NAME=OBJ (repeatable, in launch order) launches kernel NAME from OBJ, untimed,
before every launch of every arm (clean, warm-up and timed), as serving runs a kernel after its producers in one command buffer. All
launches share one --buf pool; each binds the buffers among its argument names; a --buf no launch binds, a launch missing one, and a
--pre-grid / --pre-workload / --pre-scalar for a kernel not in --pre are refused. A predecessor's grid comes from --loom with
--pre-workload NAME:k=v,... (default --workload) or --pre-grid NAME:X,Y,Z; its scalars from --pre-scalar NAME:k=v,... only.
Under --rotate the predecessors bind copy 0 (they are the producer) and only the target's buffers rotate: the target reads copies
1..K-1, never what the predecessors just wrote (the detached arm); without --rotate it reads their output (the served pairing).
Timing mode: --sync (default for now) records events and synchronises the host after every timed launch, which leaves the GPU idle
between launches (HRX-like E487: 0.8-1.25 GHz in every failed reproduction); --queued enqueues every round without a host sync,
synchronises once per 64 rounds and prints the warm-up's wall seconds (size --warmup to >= 1 s).
usage: hsaco_run.py [--loom FILE --workload k=v,...] [--grid X,Y,Z] --kernel NAME [--scalar k=v ...] --buf NAME=BYTES[:FILL] ...
                    [--reps 20] [--warmup 3] [--bytes N (GB/s)] [--compare NAME] [--rotate auto|N [--write-only NAME]]
                    [--anchor N [--drift 0.10]] [--json FILE] [--arm-kernel LABEL=NAME] [--arm-buf LABEL:NAME=FILL]
                    [--pre NAME=OBJ [--pre-workload NAME:k=v | --pre-grid NAME:X,Y,Z] [--pre-scalar NAME:k=v]] [--sync | --queued]
                    [--dry-run] LABEL=OBJ.hsaco [LABEL=OBJ ...]"""
import os
import argparse, ctypes as C, hashlib, math, random, re, statistics, struct, sys, time

import msgpack
import numpy as np


# ------------------------------------------------------------------------------------------------------------ code object
def kernel_meta(path, name):
    """The AMDGPU metadata (NT_AMDGPU_METADATA, msgpack) of kernel NAME in an ELF code object."""
    b = open(path, "rb").read()
    if b[:4] != b"\x7fELF" or b[4] != 2:
        sys.exit(f"{path}: not a 64-bit ELF code object")
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", b, 0x3A)
    for i in range(shnum):
        sh_type, = struct.unpack_from("<I", b, shoff + i * shentsize + 4)
        if sh_type != 7:                                   # SHT_NOTE
            continue
        off, size = struct.unpack_from("<QQ", b, shoff + i * shentsize + 0x18)
        p = off
        while p < off + size:
            nsz, dsz, typ = struct.unpack_from("<III", b, p)
            nm = b[p + 12:p + 12 + nsz].rstrip(b"\0")
            d0 = p + 12 + ((nsz + 3) & ~3)
            if nm == b"AMDGPU" and typ == 32:
                md = msgpack.unpackb(b[d0:d0 + dsz], raw=False)
                for k in md.get("amdhsa.kernels", []):
                    if k[".name"] == name:
                        return k
                sys.exit(f"{path}: no kernel {name} (has {[k['.name'] for k in md.get('amdhsa.kernels', [])]})")
            p = d0 + ((dsz + 3) & ~3)
    sys.exit(f"{path}: no AMDGPU metadata note")


# ------------------------------------------------------------------------------------------------------------ .loom source
OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a // b,
       "ceildiv": lambda a, b: -(-a // b), "rem": lambda a, b: a % b, "min": min, "max": max}


def loom_kernel(src, name):
    """(workload params, config-region lines, device params) of kernel NAME (its export name or symbol)."""
    lines = src.split("\n")
    pat = re.compile(r'^kernel\.def\b.*?(?:export\("' + re.escape(name) + r'"\)|@' + re.escape(name) + r'\()')
    for i, l in enumerate(lines):
        if pat.search(l):
            m = re.search(r"@[\w.]+\((.*?)\)\s*\{\s*$", l)
            work = re.findall(r"%(\w+)\s*:", m.group(1)) if m else []
            body = []
            for j in range(i + 1, len(lines)):
                if lines[j].startswith("} launch("):
                    dev = re.findall(r"%(\w+)\s*:\s*([\w<>x]+)", lines[j][len("} launch("):])
                    return work, body, dev
                body.append(lines[j].strip())
    sys.exit(f"--loom: no kernel.def for {name}")


def power_levels():
    """the GPU power level(s); HSACO_RUN_LEVEL_FILE overrides the sysfs path (tests)"""
    import glob as _g, os
    paths = [os.environ["HSACO_RUN_LEVEL_FILE"]] if os.environ.get("HSACO_RUN_LEVEL_FILE") else \
        _g.glob("/sys/class/drm/card*/device/power_dpm_force_performance_level")
    return sorted({open(f).read().strip() for f in paths}) or ["unknown"]


ESIZE = {"f64": 8, "i64": 8, "f32": 4, "i32": 4, "f16": 2, "bf16": 2, "i16": 2, "i8": 1}


def view_needs(src, name, values):
    """{buffer: (bytes its largest zero-offset view of the kernel spans, the view)} for the dense views whose every dimension resolves
    (a constant, or [%v] with %v / %v_arg given as --scalar or --workload); plus the count of views it could not size. Recurrence
    (q104 11-22): h16 is [tokens]x162x32xf16 (the PF16_PAD row stride), the run allocated tokens x 5120, the kernel wrote past the end
    and the GPU fault ('illegal memory access') named no buffer and stopped the window."""
    lines = src.split("\n")
    pat = re.compile(r'^kernel\.def\b.*?(?:export\("' + re.escape(name) + r'"\)|@' + re.escape(name) + r'\()')
    i = next((j for j, l in enumerate(lines) if pat.search(l)), None)
    if i is None:
        return {}, 0
    c = next(j for j in range(i, len(lines)) if lines[j].startswith("} launch("))
    e = next((j for j in range(c + 1, len(lines)) if lines[j] == "}"), len(lines) - 1)
    text = "\n".join(lines[c:e + 1])
    zero = set(re.findall(r"%(\w+) = index\.constant 0 : offset", text))
    need, skipped = {}, 0
    for buf, off, shape in re.findall(r"buffer\.view %(\w+)\[%(\w+)\] : buffer -> view<([^>]*)>", text):
        dims = shape.split("x")
        ty = dims.pop() if dims else ""
        n = 1
        for d in dims:
            m = re.fullmatch(r"\[%(\w+)\]", d)
            v = int(d) if d.isdigit() else (values.get(m[1], values.get(m[1] + "_arg")) if m else None)
            if v is None:
                n = None
                break
            n *= int(v)
        if off not in zero or "," in shape or ty not in ESIZE or n is None:
            skipped += 1
            continue
        b = n * ESIZE[ty]
        if b > need.get(buf, (0, ""))[0]:
            need[buf] = (b, f"view<{shape}>")
    return need, skipped


def eval_config(body, workload):
    env = dict(workload)
    for l in body:
        if not l or l.startswith("//"):
            continue
        m = re.match(r"%(\w+) = index\.constant (-?\d+) : index$", l)
        if m:
            env[m.group(1)] = int(m.group(2)); continue
        m = re.match(r"%(\w+) = index\.(\w+) %(\w+), %(\w+) : index$", l)
        if m and m.group(2) in OPS:
            try:
                env[m.group(1)] = OPS[m.group(2)](env[m.group(3)], env[m.group(4)])
            except KeyError as e:
                sys.exit(f"config region: {e} has no value (give it in --workload)")
            continue
        m = re.match(r"kernel\.launch\.config workgroups\(%(\w+), %(\w+), %(\w+)\) workgroup_size\(%(\w+), %(\w+), %(\w+)\)", l)
        if m:
            v = [env.get(x) for x in m.groups()]
            if None in v:
                sys.exit(f"config region: unresolved {[x for x, y in zip(m.groups(), v) if y is None]}")
            return tuple(v[:3]), tuple(v[3:])
        sys.exit(f"config region: unsupported line (pass --grid): {l}")
    sys.exit("config region: no kernel.launch.config")


# ------------------------------------------------------------------------------------------------------------ arguments
def kv(items, conv=int):
    out = {}
    for it in items:
        for p in it.split(","):
            k, v = p.split("=", 1)
            out[k.strip()] = conv(v)
    return out


def name_args(meta, names):
    """Give the kernel's non-hidden arguments their names when the metadata has none (hipcc code objects of other engines
    carry no argument names): NAMES in argument order. Refuses a count that does not match and unnamed arguments without
    NAMES, so a kernel is never launched with arguments bound by guess."""
    args = [x for x in meta[".args"] if not x[".value_kind"].startswith("hidden_")]
    unnamed = [x for x in args if not x.get(".name")]
    if names is None:
        if unnamed:
            sys.exit(f"{len(unnamed)} of the kernel's {len(args)} arguments have no name in its metadata: pass --arg-names "
                     f"with {len(args)} names in order")
        return meta
    if len(names) != len(args):
        sys.exit(f"--arg-names gives {len(names)} names; the kernel takes {len(args)} arguments")
    for x, n in zip(args, names):
        x[".name"] = n
    return meta


def arg_layout(meta):
    """(name, offset, size, kind) per argument, for comparing two code objects' layouts. Hidden arguments carry no name in
    code objects named by --arg-names (name_args names the non-hidden ones only), so their name reads as None."""
    return [(x.get(".name"), x[".offset"], x[".size"], x[".value_kind"]) for x in meta[".args"]]


def bind_names(meta, dev):
    """metadata arg name -> every name it may be given by (metadata name, source name, source name without _arg)."""
    args = [a for a in meta[".args"] if not a[".value_kind"].startswith("hidden_")]
    sc = [a for a in args if a[".value_kind"] == "by_value"]
    bf = [a for a in args if a[".value_kind"] == "global_buffer"]
    alias = {a[".name"]: {a[".name"]} for a in args}
    if dev is not None:
        ds = [n for n, t in dev if t in ("index", "i32", "i64", "f32", "f16", "i1", "i8", "i16")]
        db = [n for n, t in dev if t == "buffer" or t.startswith("view<")]
        if len(ds) != len(sc) or len(db) != len(bf):
            sys.exit(f"device signature {dev} does not match the code object's {len(sc)} scalars and {len(bf)} buffers")
        for a, n in list(zip(sc, ds)) + list(zip(bf, db)):
            alias[a[".name"]] |= {n, re.sub(r"_arg$", "", n)}
    return args, alias


def fill(nbytes, how, rng):
    kind, _, val = how.partition(":")
    if kind == "zero":
        return np.zeros(nbytes, np.uint8)
    if kind == "u8":
        return rng.integers(0, 256, nbytes, dtype=np.uint8)
    if kind == "f16u":
        return rng.uniform(-1, 1, nbytes // 2).astype(np.float16).view(np.uint8)
    if kind == "f32u":
        return rng.uniform(-1, 1, nbytes // 4).astype(np.float32).view(np.uint8)
    if kind == "byte":
        return np.full(nbytes, int(val, 0), np.uint8)
    if kind == "f32":
        return np.full(nbytes // 4, float(val), np.float32).view(np.uint8)
    if kind == "file":                                    # raw bytes (e.g. a launch's metadata packets), zero-padded
        b = np.fromfile(val, np.uint8)
        if len(b) > nbytes:
            sys.exit(f"fill {how}: {len(b)} bytes do not fit the {nbytes}-byte buffer")
        return np.concatenate([b, np.zeros(nbytes - len(b), np.uint8)])
    sys.exit(f"unknown fill {how} (zero | f16u | f32u | u8 | byte:0xNN | f32:VALUE | file:PATH)")


def pack_kernargs(meta, alias, scalars, pointers):
    buf = bytearray(meta[".kernarg_segment_size"])
    given = set()
    for a in meta[".args"]:
        o, s, kind, nm = a[".offset"], a[".size"], a[".value_kind"], a[".name"]
        if kind.startswith("hidden_"):
            continue
        hit = [k for k in (scalars if kind == "by_value" else pointers) if k in alias[nm]]
        if len(hit) != 1:
            sys.exit(f"argument {nm} (aka {sorted(alias[nm])}): {'missing' if not hit else 'given twice: ' + str(hit)}")
        given.add(hit[0])
        v = (scalars if kind == "by_value" else pointers)[hit[0]]
        if kind == "global_buffer":
            struct.pack_into("<Q", buf, o, v)
        elif s in (4, 8):
            struct.pack_into("<i" if s == 4 else "<q", buf, o, v)
        else:
            sys.exit(f"argument {nm}: by_value of size {s} not supported")
    extra = set(scalars) | set(pointers)
    if extra - given:
        sys.exit(f"given but not kernel arguments: {sorted(extra - given)}")
    return bytes(buf)



# ------------------------------------------------------------------------------------------------------------ cold cache
# Every timed repetition used to re-read the same buffers, so inputs smaller than the last-level cache came from cache in the
# harness and from DRAM in serving: a candidate cause of the harness-vs-served gaps (HRX-like E300, E313, E386), untested until
# this option. Rotation keeps K identically filled copies of every buffer the kernel may read and gives each launch the next copy.
def llc_bytes(nodes="/sys/class/kfd/kfd/topology/nodes"):
    """(bytes, source) of the GPU's caches past L1 (every level >= 2 instance, summed), from the KFD topology the driver
    publishes (rocminfo prints the same: on gfx1151 L2 2,048 KiB + L3 / Infinity Cache 32,768 KiB, so not the 64 MiB some
    engines state). Refuses when no GPU node lists them: --rotate auto is then not computable, give --rotate-bytes."""
    import glob as _g
    for node in sorted(_g.glob(os.path.join(nodes, "*"))):
        try:
            props = dict(l.split() for l in open(os.path.join(node, "properties")) if len(l.split()) == 2)
        except OSError:
            continue
        if int(props.get("simd_count", 0)) == 0:
            continue
        lv = {}
        for c in sorted(_g.glob(os.path.join(node, "caches", "*", "properties"))):
            p = dict(l.split() for l in open(c) if len(l.split()) == 2)
            if int(p.get("level", 0)) >= 2:
                lv.setdefault(int(p["level"]), []).append(int(p["size"]))   # KiB
        if lv:
            src = " + ".join(f"L{k} {sum(v)} KiB" + (f" ({len(v)} instances)" if len(v) > 1 else "") for k, v in sorted(lv.items()))
            return sum(sum(v) for v in lv.values()) * 1024, f"KFD topology {os.path.basename(node)}: {src}"
    sys.exit("--rotate auto: no GPU node with level >= 2 caches in the KFD topology; give --rotate-bytes N")


def free_memory(meminfo="/proc/meminfo", drm="/sys/class/drm/card*/device"):
    """(bytes, source): the smaller of MemAvailable and the GPU's free GTT (unified memory: HIP allocations come from GTT, and a
    live server holds ~50 GB of it)."""
    import glob as _g
    avail = next(int(l.split()[1]) * 1024 for l in open(meminfo) if l.startswith("MemAvailable:"))
    out, src = avail, f"MemAvailable {avail / 2**30:.1f} GiB"
    for d in sorted(_g.glob(drm)):
        try:
            g = int(open(os.path.join(d, "mem_info_gtt_total")).read()) - int(open(os.path.join(d, "mem_info_gtt_used")).read())
        except OSError:
            continue
        src += f", GTT free {g / 2**30:.1f} GiB ({os.path.basename(os.path.dirname(d))})"
        out = min(out, g)
    return out, src


ALIGN = 4096


def rotation_plan(bufspec, write_only, rotate_bytes, producer=False):
    """(rotated names, bytes per copy, copies): every buffer rotates except those named write-only (the kernel never reads them:
    an unknown name is refused, and a buffer not named is assumed read, so a miss costs memory, never a warm read). Copies = the
    fewest whose rotated bytes together reach ROTATE_BYTES (1 when one copy already does, or when rotation is off). PRODUCER
    (sequence mode, BUFSPEC = the target's buffers): one more copy, copy 0, which the predecessors write and the target never reads."""
    bad = sorted(set(write_only) - set(bufspec))
    if bad:
        sys.exit(f"--write-only names no buffer: {bad} (buffers: {sorted(bufspec)})")
    rot = [k for k in bufspec if k not in write_only]
    per = sum(bufspec[k][0] for k in rot)
    copies = max(1, math.ceil(rotate_bytes / per)) if rotate_bytes and per else 1
    return rot, per, copies + (1 if producer and rotate_bytes and per else 0)


def memory_guard(bufspec, rot, copies, free, budget, arm_names=()):
    """refuse when the buffers (rotated ones x COPIES, each copy page-aligned; ARM_NAMES: one more of that buffer per arm that has
    its own, --arm-buf) exceed BUDGET x the free memory"""
    per = {k: (-(-n // ALIGN) * ALIGN) * (copies if k in rot else 1) for k, (n, _) in bufspec.items()}
    need = sum(per.values()) + sum(per[k] for k in arm_names)
    if need > budget * free[0]:
        sys.exit(f"rotation: {copies} copies need {need / 2**30:.2f} GiB, over {budget:g} x free memory ({free[1]}): "
                 f"lower --rotate-bytes, mark write-only buffers, or stop the live server")
    return need


def anchor_drift(times_a, every, threshold):
    """Arm A (the reference, timed every round of the interleave) as its own anchor: its median per window of EVERY rounds against
    the first window's. Rounds in a window whose |drift| exceeds THRESHOLD are flagged, never dropped: under the 85 W cap a clock
    change can be the candidate's own effect, so neither clock nor drift alone discards a round (llama.cpp's tuner discards, cools
    and re-times; that suits a search, not an A/B). Returns {windows: [(first, last, median, drift)], flagged: [round], max_drift}."""
    if not every or not times_a:
        return None
    win = [(i, min(i + every, len(times_a)) - 1) for i in range(0, len(times_a), every)]
    base = statistics.median(times_a[win[0][0]:win[0][1] + 1])
    rows, flagged = [], []
    for s, e in win:
        m = statistics.median(times_a[s:e + 1])
        d = m / base - 1
        rows.append((s, e, m, d))
        if abs(d) > threshold:
            flagged += range(s, e + 1)
    return {"every": every, "threshold": threshold, "windows": rows, "flagged": flagged,
            "max_drift": max((abs(r[3]) for r in rows), default=0.0)}


def arm_options(arm_kernel, arm_buf, labels, bufspec):
    """({label: kernel}, {label: {buffer: fill}}) from --arm-kernel LABEL=NAME and --arm-buf LABEL:NAME=FILL. Refuses a label that
    is no arm, a buffer that is no --buf, a pair given twice, and an override of the first arm (the --compare reference). Recurrence
    (HRX-like q189): an A/B of one matrix in two byte layouts must give each arm its own weights; an override that silently missed
    (a misspelt label or buffer) would time and compare every arm on the shared bytes."""
    kern, bufs = {}, {}
    for it in arm_kernel:
        lab, _, name = it.partition("=")
        if lab not in labels or not name:
            sys.exit(f"--arm-kernel {it!r}: LABEL=NAME with LABEL one of {labels}")
        if lab in kern:
            sys.exit(f"--arm-kernel: {lab} given twice")
        kern[lab] = name
    for it in arm_buf:
        lab, _, rest = it.partition(":")
        name, _, how = rest.partition("=")
        if lab not in labels or name not in bufspec or not how:
            sys.exit(f"--arm-buf {it!r}: LABEL:NAME=FILL with LABEL one of {labels} and NAME one of {sorted(bufspec)}")
        if lab == labels[0]:
            sys.exit(f"--arm-buf {it!r}: {lab} is the first arm, the --compare reference: give the shared --buf instead")
        if name in bufs.get(lab, {}):
            sys.exit(f"--arm-buf: {lab}:{name} given twice")
        bufs.setdefault(lab, {})[name] = how
    return kern, bufs


def pre_options(pre, pre_grid, pre_workload, pre_scalar, arm_buf=()):
    """[{name, obj, grid, workload, scalars}] in launch order from --pre NAME=OBJ, --pre-grid NAME:X,Y,Z, --pre-workload NAME:k=v,...
    and --pre-scalar NAME:k=v,... Refuses a malformed --pre, a kernel twice, an option for a kernel not in --pre or given twice, a
    grid and a workload for one kernel, and --arm-buf beside --pre (the shared predecessors write the shared buffers, so an arm's own
    copy would never hold their output). Recurrence (HRX-like E318): an option that matched nothing ran and was timed as if it had."""
    out = {}
    for it in pre:
        name, _, obj = it.partition("=")
        if not name or not obj:
            sys.exit(f"--pre {it!r}: NAME=OBJ")
        if name in out:
            sys.exit(f"--pre: {name} given twice (one launch per kernel; its options are keyed by name)")
        out[name] = {"name": name, "obj": obj, "grid": None, "workload": None, "scalars": {}}
    if out and arm_buf:
        sys.exit("--arm-buf with --pre: the predecessors write the shared buffers, an arm's own copy would never hold their output")
    for opt, items, key in (("--pre-grid", pre_grid, "grid"), ("--pre-workload", pre_workload, "workload"), ("--pre-scalar", pre_scalar, "scalars")):
        for it in items:
            name, _, val = it.partition(":")
            if name not in out or not val:
                sys.exit(f"{opt} {it!r}: NAME:VALUES with NAME a kernel in --pre ({sorted(out)}): {name} is not in --pre")
            if out[name][key]:
                sys.exit(f"{opt}: {name} given twice")
            out[name][key] = tuple(int(x) for x in val.split(",")) if key == "grid" else kv([val])
        if key == "workload":
            both = [n for n, p in out.items() if p["grid"] and p["workload"]]
            if both:
                sys.exit(f"--pre-grid and --pre-workload both given for {both}: one source of the grid")
    return list(out.values())


def bind_plan(launches, bufspec):
    """{launch: [buffers it binds, in --buf order]} for LAUNCHES [(what, meta, alias)]: a launch binds every --buf named among its
    buffer arguments' names (bind_names). Refuses a --buf no launch binds (a misspelt name, or a buffer meant for a kernel not in
    the sequence); a launch missing one of its buffers is refused by pack_kernargs."""
    plan = {}
    for what, meta, alias in launches:
        names = set().union(*([alias[a[".name"]] for a in meta[".args"] if a[".value_kind"] == "global_buffer"] or [set()]))
        plan[what] = [k for k in bufspec if k in names]
    unused = [k for k in bufspec if not any(k in v for v in plan.values())]
    if unused:
        sys.exit(f"--buf {unused}: no launch binds it (launches: {sorted(plan)})")
    return plan


# ------------------------------------------------------------------------------------------------------------ HIP
class Hip:
    """the device boundary: addresses are ints; prepare() builds a launch's kernarg packet ahead of the timed region (host work
    between the start event and the launch would be timed as GPU idle)"""
    def __init__(self, grid, block):
        self.h, self.grid, self.block = C.CDLL("libamdhip64.so"), grid, block
        self.e0, self.e1 = C.c_void_p(), C.c_void_p()
        self.ck(self.h.hipEventCreate(C.byref(self.e0)), "event"); self.ck(self.h.hipEventCreate(C.byref(self.e1)), "event")

    def ck(self, r, what):
        if r != 0:
            s = self.h.hipGetErrorString; s.restype = C.c_char_p
            sys.exit(f"{what}: HIP error {r} {s(r).decode()}")

    def alloc(self, n):
        p = C.c_void_p()
        self.ck(self.h.hipMalloc(C.byref(p), C.c_size_t(n)), f"hipMalloc {n}")
        return p.value

    def write(self, addr, data):
        self.ck(self.h.hipMemcpy(C.c_void_p(addr), data.ctypes.data_as(C.c_void_p), C.c_size_t(len(data)), 1), "hipMemcpy H2D")

    def read(self, addr, n):
        out = np.empty(n, np.uint8)
        self.ck(self.h.hipMemcpy(out.ctypes.data_as(C.c_void_p), C.c_void_p(addr), C.c_size_t(n), 2), "hipMemcpy D2H")
        return out

    def load(self, path, kernel):
        mod, fn = C.c_void_p(), C.c_void_p()
        self.ck(self.h.hipModuleLoadData(C.byref(mod), C.c_char_p(open(path, "rb").read())), f"load {path}")
        self.ck(self.h.hipModuleGetFunction(C.byref(fn), mod, kernel.encode()), f"get {kernel} from {path}")
        return fn

    def prepare(self, kargs):
        kbuf = C.create_string_buffer(kargs, len(kargs)); ksize = C.c_size_t(len(kargs))
        extra = (C.c_void_p * 5)(C.c_void_p(1), C.cast(kbuf, C.c_void_p), C.c_void_p(2), C.cast(C.pointer(ksize), C.c_void_p), C.c_void_p(3))
        return (kbuf, ksize, extra)                        # kept alive with the packet

    def enqueue(self, fn, prep, grid=None, block=None):
        """launch on the null stream, no host sync (grid / block default to the constructor's: the target's)"""
        self.ck(self.h.hipModuleLaunchKernel(fn, *(grid or self.grid), *(block or self.block), 0, None, None, prep[2]), "launch")

    def launch(self, fn, prep, what, grid=None, block=None):
        self.enqueue(fn, prep, grid, block)
        self.ck(self.h.hipDeviceSynchronize(), f"run {what}")

    def timed(self, fn, prep):
        """--sync: one launch between two events, the host waits for it (the GPU idles until the next launch: HRX-like E487)"""
        h = self.h
        self.ck(h.hipEventRecord(self.e0, None), "rec")
        self.enqueue(fn, prep)
        self.ck(h.hipEventRecord(self.e1, None), "rec")
        self.ck(h.hipEventSynchronize(self.e1), "sync")
        return self.elapsed(self.e0, self.e1)

    def events(self, n):
        """N event pairs, reused as a ring by --queued (read after each sync, before reuse)"""
        out = []
        for _ in range(n):
            e = (C.c_void_p(), C.c_void_p())
            self.ck(self.h.hipEventCreate(C.byref(e[0])), "event"); self.ck(self.h.hipEventCreate(C.byref(e[1])), "event")
            out.append(e)
        return out

    def record(self, e):
        self.ck(self.h.hipEventRecord(e, None), "rec")

    def sync(self):
        self.ck(self.h.hipDeviceSynchronize(), "sync")

    def elapsed(self, e0, e1):
        ms = C.c_float(); self.ck(self.h.hipEventElapsedTime(C.byref(ms), e0, e1), "elapsed")
        return ms.value


def launch_order(n, order="fixed"):
    """the cyclic arm sequence the timed loop repeats. 'fixed': 0..n-1, every arm once per round, so each arm always follows the
    same arm. 'balanced': an Eulerian circuit of the complete directed graph on the arms with self-loops (n * n launches), so every
    ordered pair (a, b) is adjacent exactly once per cycle: each arm follows every arm, itself included, equally often (and the
    circuit is chosen even at lag 2 and in time). Why
    (HRX-like E858): in a fixed order an arm's time carries its predecessor's residue; q295's decode arms after rec_nold read +6 us
    of 25 and the A/A pair 1.112 / 0.849 by order; q293's combo moved ~8 % between orders."""
    if order == "fixed":
        return list(range(n))
    if order != "balanced":
        sys.exit(f"--order {order!r}: fixed or balanced")

    def circuit(seed):                                      # Hierholzer over the n * n edges, neighbours in a seeded order
        rnd = random.Random(seed)
        out = {a: rnd.sample(range(n), n) for a in range(n)}
        stack, circ = [0], []
        while stack:
            v = stack[-1]
            if out[v]:
                stack.append(out[v].pop())
            else:
                circ.append(stack.pop())
        return circ[::-1][:-1]                              # closed walk 0 ... 0; the last edge wraps to the start

    def unevenness(s):                                      # (worst lag-2 pair count off 1, worst arm's mean position off centre)
        L, lag2 = len(s), {}
        for i in range(L):
            lag2[s[i], s[(i + 2) % L]] = lag2.get((s[i], s[(i + 2) % L]), 0) + 1
        return (max(abs(lag2.get((a, b), 0) - 1) for a in range(n) for b in range(n)),
                max(abs(statistics.mean(i for i, x in enumerate(s) if x == a) - (L - 1) / 2) / L for a in range(n)))
    # lag 1 is exact in every circuit; of 256 seeded ones keep the most even at lag 2 and in time (a plain circuit front-loads
    # the last arm: one cycle of q293's 8 arms is 21 s, so drift would load one arm), deterministically
    return min((circuit(sd) for sd in range(256)), key=unevenness)


def measure(dev, fns, meta, alias, scalars, bufspec, host, rot, copies, compare=(), save=(), reps=20, warmup=3, anchor=0,
            drift=0.10, arm_host=None, pre=(), mode="sync", sync_every=64, order="fixed"):
    """Allocate (rotated buffers: COPIES page-aligned copies in one block, each filled from the same host bytes; ARM_HOST {label:
    {buffer: bytes}}: that arm's own allocation of the buffer, copied the same way), launch every object once per copy (outputs of
    every copy kept for --compare), then time WARMUP + REPS interleaved rounds, launch j on copy j mod COPIES. Returns (result dict,
    exit code).
    PRE [{name, fn, meta, alias, scalars, grid, block}] (sequence mode): launched in order, untimed, before every launch of every arm
    (clean ones too, so --compare sees the target reading their output), always on copy 0; the target then reads copies 1..COPIES-1
    when COPIES > 1 (rotation_plan(producer=True)), else copy 0, the buffers they just wrote.
    MODE 'sync': the host waits after every timed launch (dev.timed). 'queued': each round enqueues pre..., event, target, event with
    no host sync; one sync per SYNC_EVERY rounds, after which that ring of event pairs is read; result['warmup_s'] is the wall time of
    the warm-up rounds. result['loop_wall']: [start, end] of the timed rounds in epoch seconds (the telemetry samples to read).
    ORDER (launch_order): the arm sequence; a round is len(fns) consecutive launches of it, so every arm is launched WARMUP + REPS
    times either way ('balanced' needs REPS a multiple of len(fns)). result['pred']: each timed launch's predecessor label."""
    arm_host = arm_host or {}
    if mode not in ("sync", "queued"):
        sys.exit(f"timing mode {mode!r}: sync or queued")
    first = 1 if pre and copies > 1 else 0                 # the target's first copy: copy 0 belongs to the predecessors
    tcopies = list(range(first, copies))

    def block(k):
        n = bufspec[k][0]
        stride = -(-n // ALIGN) * ALIGN if k in rot else 0
        b = dev.alloc(stride * copies if k in rot else n)
        return [b + c * stride for c in range(copies)]
    shared = {k: block(k) for k in bufspec}
    bound = lambda m, al: {k for k in bufspec if any(k in al[a[".name"]] for a in m[".args"] if a[".value_kind"] == "global_buffer")}
    tb = bound(meta, alias)
    addr, preps, data = {}, {}, {}
    for lab, _ in fns:
        own = {k: block(k) for k in arm_host.get(lab, {})}
        addr[lab] = [{k: (own.get(k) or shared[k])[c] for k in bufspec} for c in range(copies)]
        preps[lab] = [dev.prepare(pack_kernargs(meta, alias, scalars, {k: v for k, v in addr[lab][c].items() if k in tb}))
                      for c in range(copies)]
        data[lab] = {**host, **arm_host.get(lab, {})}
    pl = [(p, dev.prepare(pack_kernargs(p["meta"], p["alias"], p["scalars"],
                                        {k: shared[k][0] for k in bound(p["meta"], p["alias"])}))) for p in pre]

    def run_pre(launch):
        for p, pp in pl:
            launch(p["fn"], pp, p["grid"], p["block"])
    names = [c.split(":")[0] for c in compare]
    outs, rc, lines = {}, 0, []
    for lab, fn in fns:                                    # clean launches: every copy, outputs kept for --compare
        outs[lab] = []
        for c in tcopies:
            seen = set()
            for cc in sorted({0, c}) if pre else (c,):     # the predecessors' copy 0 and the target's copy, each written once
                for k, v in data[lab].items():
                    if addr[lab][cc][k] not in seen:
                        seen.add(addr[lab][cc][k]); dev.write(addr[lab][cc][k], v)
            run_pre(lambda f, pp, g, b: dev.launch(f, pp, "pre", g, b))
            dev.launch(fn, preps[lab][c], lab)
            outs[lab].append({n: dev.read(addr[lab][c][n], len(host[n])) for n in names})
            if c == tcopies[0]:
                for sv in save:
                    name, _, prefix = sv.partition("=")
                    dev.read(addr[lab][c][name], len(host[name])).tofile(f"{prefix or name}.{lab}.bin")
    for cmp in compare:
        name, _, dt = cmp.partition(":")
        ref = outs[fns[0][0]][0][name]
        for lab, _ in fns:
            for i, c in enumerate(tcopies):
                if (lab, i) == (fns[0][0], 0):
                    continue
                o, who = outs[lab][i][name], f"{lab}" + (f" copy {c}" if len(tcopies) > 1 else "")
                if np.array_equal(o, ref):
                    if i == 0:
                        lines.append(f"compare {name}: {lab} == {fns[0][0]} (bytes equal)")
                    continue
                t = {"f16": np.float16, "f32": np.float32}.get(dt or "f32")
                d = np.abs(o.view(t).astype(np.float64) - ref.view(t).astype(np.float64))
                lines.append(f"compare {name}: {who} != {fns[0][0]}" + (f" copy {tcopies[0]}" if len(tcopies) > 1 else "")
                             + f": max |diff| {np.nanmax(d):.4g}, {int((d > 0).sum())} elements differ")
                rc = 1
        if len(tcopies) > 1 and rc == 0:
            lines.append(f"compare {name}: all {len(tcopies)} copies equal, every object")
    order_kind = order
    times = {lab: [] for lab, _ in fns}
    order = {lab: [] for lab, _ in fns}
    pred = {lab: [] for lab, _ in fns}
    n = len(fns)
    seq = launch_order(n, order_kind)
    if order_kind == "balanced" and reps % n:
        sys.exit(f"--order balanced: --reps {reps} is not a multiple of the {n} arms (each arm must follow every arm equally often)")
    sched = [(k // n - warmup, fns[seq[k % len(seq)]]) for k in range((warmup + reps) * n)]   # (round, arm), round < 0: warm-up
    prev = [None]

    def note(lab, r, c, ms=None):
        if r >= 0:
            if ms is not None:
                times[lab].append(ms)
            order[lab].append(c); pred[lab].append(prev[0])
        prev[0] = lab
    j, warmup_s, loop_wall = 0, None, [None, None]
    if mode == "sync":
        for k, (r, (lab, fn)) in enumerate(sched):         # interleaved: every object once per round, each launch the next copy
            if r == 0 and k % n == 0:
                loop_wall[0] = time.time()
            c = tcopies[j % len(tcopies)]
            j += 1
            run_pre(lambda f, pp, g, b: dev.enqueue(f, pp, g, b))
            ms = dev.timed(fn, preps[lab][c])
            note(lab, r, c, ms)
        loop_wall[1] = time.time()
    else:
        ring, pending, since = dev.events(len(fns) * sync_every), [], 0

        def drain():
            dev.sync()
            for lab, k, c in pending:
                times[lab].append(dev.elapsed(*ring[k]))
            pending.clear()
        t0, warmup_s = time.perf_counter(), 0.0
        for i, (r, (lab, fn)) in enumerate(sched):
            if i % n == 0 and r == 0 and warmup:           # the warm-up's end: its wall time is the step's >= 1 s check
                drain(); since = 0; warmup_s = time.perf_counter() - t0
            if i % n == 0 and r == 0:
                loop_wall[0] = time.time()
            c = tcopies[j % len(tcopies)]
            j += 1
            run_pre(lambda f, pp, g, b: dev.enqueue(f, pp, g, b))
            if r < 0:
                dev.enqueue(fn, preps[lab][c]); note(lab, r, c)
                continue
            k = len(pending)
            dev.record(ring[k][0]); dev.enqueue(fn, preps[lab][c]); dev.record(ring[k][1])
            pending.append((lab, k, c)); note(lab, r, c)
            if i % n == n - 1:
                since += 1
                if since == sync_every:
                    drain(); since = 0
        drain()
        loop_wall[1] = time.time()
        if warmup and not reps:                            # warm-up only
            warmup_s = time.perf_counter() - t0
    anc = anchor_drift(times[fns[0][0]], anchor, drift)
    return {"times": times, "copy_order": order, "anchor": anc, "compare": lines, "mode": mode, "warmup_s": warmup_s,
            "loop_wall": loop_wall, "pred": pred, "order": order_kind}, rc


HYPOTHESIS = ("hypothesis: an isolated harness figure diagnoses; only the seeded served bench (agent bench) decides "
              "(AGENTS 7; E300, E313, E386)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("objects", nargs="+", help="LABEL=OBJ.hsaco")
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--loom")
    ap.add_argument("--workload", action="append", default=[])
    ap.add_argument("--grid")
    ap.add_argument("--block")
    ap.add_argument("--scalar", action="append", default=[])
    ap.add_argument("--buf", action="append", default=[])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--bytes", type=float)
    ap.add_argument("--compare", action="append", default=[])
    ap.add_argument("--save", action="append", default=[], help="NAME=PREFIX: after the clean launch, write buffer NAME to PREFIX.LABEL.bin "
                    "(e.g. a stamped build's per-wave stage timings, HRX-like E294)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arg-names", help="comma-separated argument names in order, for code objects whose metadata has none")
    ap.add_argument("--rotate", help="cold-cache timing: 'auto' (2 x the GPU's L2 + L3 from the KFD topology) or bytes the rotated "
                    "copies reach together; each launch reads the next of K identical copies of every buffer not --write-only")
    ap.add_argument("--rotate-bytes", type=float, help="the same as --rotate N")
    ap.add_argument("--write-only", action="append", default=[], help="NAME[,NAME]: buffers the kernel only writes (kept single "
                    "under rotation); every other buffer is assumed read and rotates")
    ap.add_argument("--mem-budget", type=float, default=0.5, help="refuse a rotation needing more than this share of free memory "
                    "(min of MemAvailable and free GTT; default 0.5)")
    ap.add_argument("--anchor", type=int, default=0, help="N: arm A's median per N-round window against the first window's; "
                    "rounds in a window drifting more than --drift are flagged, not dropped")
    ap.add_argument("--drift", type=float, default=0.10, help="anchor drift that flags a window (default 0.10, llama.cpp's tuner figure)")
    ap.add_argument("--json", help="write the result (times, rotation, anchor drift, each figure labelled a hypothesis) to this file")
    ap.add_argument("--arm-kernel", action="append", default=[], help="LABEL=NAME: launch kernel NAME from LABEL's object (default "
                    "--kernel, which still names the launch region and the shared argument layout)")
    ap.add_argument("--arm-buf", action="append", default=[], help="LABEL:NAME=FILL: arm LABEL reads its own buffer NAME (the --buf "
                    "size, own copies under --rotate) filled with FILL; not the first arm")
    ap.add_argument("--pre", action="append", default=[], help="NAME=OBJ: launch kernel NAME from OBJ, untimed, before every launch of "
                    "every arm (repeatable, in launch order); it binds the --buf pool by name, copy 0 under --rotate")
    ap.add_argument("--pre-grid", action="append", default=[], help="NAME:X,Y,Z: a predecessor's grid (instead of its --loom region)")
    ap.add_argument("--pre-workload", action="append", default=[], help="NAME:k=v,...: a predecessor's workload values (default --workload)")
    ap.add_argument("--pre-scalar", action="append", default=[], help="NAME:k=v,...: a predecessor's scalars (no default)")
    ap.add_argument("--order", choices=("fixed", "balanced"), default="fixed", help="arm sequence: 'fixed' (every round in the "
                    "given order) or 'balanced' (every arm follows every arm equally often; --reps a multiple of the arm count; "
                    "per-predecessor medians in the JSON: HRX-like E858)")
    tm = ap.add_mutually_exclusive_group()
    tm.add_argument("--sync", dest="mode", action="store_const", const="sync", help="host sync after every timed launch (default for "
                    "now; idles the GPU between launches, HRX-like E487)")
    tm.add_argument("--queued", dest="mode", action="store_const", const="queued", help="no host sync inside a batch: one per 64 rounds; "
                    "size --warmup to >= 1 s (printed)")
    ap.set_defaults(mode="sync")
    a = ap.parse_args()
    objs = [o.split("=", 1) if "=" in o else (o, o) for o in a.objects]
    labels = [lab for lab, _ in objs]
    if len(set(labels)) != len(labels):
        sys.exit(f"arm labels repeat: {labels}")
    bufspec = {}
    for b in a.buf:
        n, _, rest = b.partition("=")
        sz, _, how = rest.partition(":")
        bufspec[n] = (int(float(sz)), how or "zero")
    arm_kern, arm_bufs = arm_options(a.arm_kernel, a.arm_buf, labels, bufspec)
    pres = pre_options(a.pre, a.pre_grid, a.pre_workload, a.pre_scalar, a.arm_buf)
    kname = {lab: arm_kern.get(lab, a.kernel) for lab in labels}
    metas = [name_args(kernel_meta(p, kname[lab]), a.arg_names.split(",") if a.arg_names else None) for lab, p in objs]
    lay = [arg_layout(m) for m in metas]
    if any(l != lay[0] for l in lay):
        sys.exit("the code objects' argument layouts differ: not an A/B of one kernel")
    dev, grid, block = None, None, None
    if a.loom:
        work, body, dev = loom_kernel(open(a.loom).read(), a.kernel)
        if a.grid is None:
            w = kv(a.workload)
            miss = [x for x in work if x not in w]
            if miss:
                sys.exit(f"--workload needs {miss} (the kernel's workload signature {work})")
            grid, block = eval_config(body, w)
    if a.grid:
        grid = tuple(int(x) for x in a.grid.split(","))
    if a.block:
        block = tuple(int(x) for x in a.block.split(","))
    if grid is None:
        sys.exit("no grid: give --loom and --workload, or --grid")
    if block is None:
        rq = metas[0].get(".reqd_workgroup_size") or [metas[0][".max_flat_workgroup_size"], 1, 1]
        block = tuple(rq)
    if math.prod(block) > metas[0][".max_flat_workgroup_size"]:
        sys.exit(f"workgroup {block} exceeds the kernel's max_flat_workgroup_size {metas[0]['.max_flat_workgroup_size']}")
    args, alias = bind_names(metas[0], dev)
    scalars = kv(a.scalar)
    src = open(a.loom).read() if a.loom else None
    for p in pres:                                        # predecessors: metadata, grid (region or --pre-grid), aliases
        p["meta"] = name_args(kernel_meta(p["obj"], p["name"]), None)
        pdev, p["block"] = None, None
        if src is not None:
            pwork, pbody, pdev = loom_kernel(src, p["name"])
            if p["grid"] is None:
                w = p["workload"] if p["workload"] is not None else kv(a.workload)
                miss = [x for x in pwork if x not in w]
                if miss:
                    sys.exit(f"pre {p['name']}: workload needs {miss} (--pre-workload {p['name']}:k=v or --workload)")
                p["grid"], p["block"] = eval_config(pbody, w)
        if p["grid"] is None:
            sys.exit(f"pre {p['name']}: no grid: give --loom (and a workload) or --pre-grid {p['name']}:X,Y,Z")
        if p["block"] is None:
            p["block"] = tuple(p["meta"].get(".reqd_workgroup_size") or [p["meta"][".max_flat_workgroup_size"], 1, 1])
        if math.prod(p["block"]) > p["meta"][".max_flat_workgroup_size"]:
            sys.exit(f"pre {p['name']}: workgroup {p['block']} exceeds its max_flat_workgroup_size")
        p["alias"] = bind_names(p["meta"], pdev)[1]
        p["sha256"] = hashlib.sha256(open(p["obj"], "rb").read()).hexdigest()
    plan = bind_plan([("target", metas[0], alias)] + [(p["name"], p["meta"], p["alias"]) for p in pres], bufspec)
    print(f"kernel {a.kernel}: grid {grid} x workgroup {block}; kernarg {metas[0]['.kernarg_segment_size']} B")
    for p in pres:
        print(f"  pre {p['name']}: grid {p['grid']} x workgroup {p['block']}; {p['obj']}  vgpr {p['meta'].get('.vgpr_count')} "
              f"lds {p['meta'].get('.group_segment_fixed_size')} B; binds {plan[p['name']]}; untimed, before every launch")
    lv = power_levels()
    print(f"  power level {'/'.join(lv)}" + ("" if lv == ["auto"] else "  ** NOT the serving level (auto): times here need not hold in service (HRX-like E300) **"))
    if lv != ["auto"] and not a.dry_run and os.environ.get("HSACO_RUN_ANY_LEVEL") != "1":
        # timings at another level misled two nights of decisions (E300: 2x at profile_standard, 3-8 % served): refuse, unless the
        # caller only wants counts (common/counters.sh sets HSACO_RUN_ANY_LEVEL=1) or says so explicitly
        sys.exit(f"hsaco_run: power level {'/'.join(lv)}, not auto: timings would not hold in service (set HSACO_RUN_ANY_LEVEL=1 for counts)")
    if a.loom:                                            # buffers too small for the kernel's own views refuse before any launch
        for kn, vals in [(a.kernel, {**kv(a.workload), **scalars})] + [(p["name"], {**(p["workload"] or kv(a.workload)), **p["scalars"]}) for p in pres]:
            need, skipped = view_needs(src, kn, vals)
            short = [f"{k}: {bufspec[k][0]} B given, {v[1]} needs {v[0]} B" for k, v in sorted(need.items()) if k in bufspec and bufspec[k][0] < v[0]]
            if short:
                sys.exit(f"buffers smaller than {kn}'s views:\n  " + "\n  ".join(short))
            print(f"  buffer sizes checked against {len(need)} sized views of {kn} ({skipped} views not sizable statically)")
    for x in args:
        names = sorted(alias[x[".name"]])
        print(f"  {x['.offset']:4d} {x['.size']}B {x['.value_kind']:13s} {'/'.join(names)}")
    for (lab, p), m in zip(objs, metas):
        print(f"  {lab}: {p}" + (f" kernel {kname[lab]}" if kname[lab] != a.kernel else "")
              + f"  vgpr {m.get('.vgpr_count')} sgpr {m.get('.sgpr_count')} lds {m.get('.group_segment_fixed_size')} B"
              + "".join(f"  own {k}={h}" for k, h in arm_bufs.get(lab, {}).items()))
    if a.rotate and a.rotate_bytes:
        sys.exit("give --rotate or --rotate-bytes, not both")
    rspec = a.rotate if a.rotate else (str(int(a.rotate_bytes)) if a.rotate_bytes else None)
    llc, rbytes = None, 0
    if rspec == "auto":
        llc = llc_bytes()
        rbytes = 2 * llc[0]
    elif rspec:
        rbytes = int(float(rspec))
    wo = [x for it in a.write_only for x in it.split(",") if x]
    tspec = {k: bufspec[k] for k in plan["target"]} if pres else bufspec   # sequence mode: only the target's buffers rotate
    rot, per, copies = rotation_plan(tspec, wo if rspec else list(tspec), rbytes, producer=bool(pres))
    rinfo = {"bytes": rbytes, "spec": rspec, "llc_bytes": llc[0] if llc else None, "llc_source": llc[1] if llc else None,
             "copies": copies, "per_copy_bytes": per, "rotated": rot if rspec else [], "single": [k for k in bufspec if k not in rot],
             "producer_copy": bool(pres and copies > 1)}
    if rspec:
        free = free_memory()
        total = memory_guard(bufspec, rot, copies, free, a.mem_budget, [k for d in arm_bufs.values() for k in d])
        rinfo.update(total_bytes=total, free=free[1], budget=a.mem_budget)
        print(f"  rotation: {copies} copies x {per / 2**20:.1f} MiB of {rot} (target {rbytes / 2**20:.1f} MiB"
              + (f" = 2 x {llc[0] / 2**20:.0f} MiB, {llc[1]}" if llc else "") + f"); single: {rinfo['single']}; "
              f"{total / 2**30:.2f} GiB of {free[1]}" + ("  (1 copy: the inputs alone reach the target)" if copies == 1 else "")
              + (f"; predecessors write producer copy 0, the target reads copies 1..{copies - 1}" if rinfo["producer_copy"] else ""))
    if a.order == "balanced" and a.reps % len(labels):
        sys.exit(f"--order balanced: --reps {a.reps} is not a multiple of the {len(labels)} arms")
    print(f"  order: {a.order}" + ("  (every arm follows every arm equally often: HRX-like E858)" if a.order == "balanced" else ""))
    print(f"  timing: {a.mode}" + ("  (host sync after every timed launch: the GPU idles between launches, HRX-like E487)" if a.mode == "sync" else
                                    f"  (one sync per 64 rounds; warm-up {a.warmup} rounds, its wall seconds printed)"))
    if a.dry_run:
        pack_kernargs(metas[0], alias, scalars, {k: 0 for k in plan["target"]})   # the same checks, no device
        for p in pres:
            pack_kernargs(p["meta"], p["alias"], p["scalars"], {k: 0 for k in plan[p["name"]]})
        print("dry run: arguments complete")
        return
    hip, rng = Hip(grid, block), np.random.default_rng(a.seed)
    host = {k: fill(n, how, rng) for k, (n, how) in bufspec.items()}
    arm_host = {lab: {k: fill(bufspec[k][0], how, rng) for k, how in d.items()} for lab, d in arm_bufs.items()}
    fns = [(lab, hip.load(p, kname[lab])) for lab, p in objs]
    pre = [{**p, "fn": hip.load(p["obj"], p["name"])} for p in pres]
    res, rc = measure(hip, fns, metas[0], alias, scalars, bufspec, host, rot if rspec else [], copies, a.compare, a.save,
                      a.reps, a.warmup, a.anchor, a.drift, arm_host, pre, a.mode, order=a.order)
    for l in res["compare"]:
        print(l)
    if res["warmup_s"] is not None:
        print(f"warm-up: {a.warmup} rounds in {res['warmup_s']:.3f} s (wall)" + ("  ** under 1 s: the clock may not have settled **" if res["warmup_s"] < 1 else ""))
    times, anc = res["times"], res["anchor"]
    base = statistics.median(times[fns[0][0]])
    arms = {}
    for lab, t in times.items():
        med = statistics.median(t)
        gbs = f"  {a.bytes / (med * 1e-3) / 1e9:7.1f} GB/s" if a.bytes else ""
        arms[lab] = {"median_ms": med, "best_ms": min(t), "ratio": med / base, "times_ms": t, "status": "hypothesis"}
        bp = {}
        for x, q in zip(t, res["pred"][lab]):
            bp.setdefault(q or "-", []).append(x)
        arms[lab]["by_pred"] = {q: statistics.median(v) for q, v in bp.items()}   # carryover: this arm's median after each predecessor
        if anc and anc["flagged"]:
            keep = [x for i, x in enumerate(t) if i not in set(anc["flagged"])]
            arms[lab]["median_unflagged_ms"] = statistics.median(keep) if keep else None
        print(f"{lab:12s} median {med:9.4f} ms  best {min(t):9.4f} ms  ({len(t)} reps){gbs}  ratio {med / base:.3f}"
              + ("  cold (rotated)" if rspec and copies > 1 else ""))
    if anc:
        print(f"anchor {fns[0][0]} every {anc['every']} rounds: drift " + " ".join(f"{w[3]:+.1%}" for w in anc["windows"])
              + f"; {len(anc['flagged'])} of {len(times[fns[0][0]])} rounds flagged (> {anc['threshold']:.0%}, kept)")
    print(HYPOTHESIS)
    if a.json:
        import json
        out = {"status": HYPOTHESIS, "kernel": a.kernel, "grid": grid, "block": block, "power_level": lv, "reps": a.reps,
               "warmup": a.warmup, "rotation": rinfo, "anchor": anc, "arms": arms, "copy_order": res["copy_order"],
               "compare": res["compare"], "exit": rc, "arm_kernel": kname, "arm_buf": arm_bufs, "mode": a.mode, "order": a.order,
               "warmup_s": res["warmup_s"], "loop_wall": res["loop_wall"], "pre": [{"name": p["name"], "object": p["obj"], "sha256": p["sha256"], "grid": p["grid"],
                                                    "block": p["block"], "binds": plan[p["name"]]} for p in pres]}
        json.dump(out, open(a.json, "w"), indent=1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
