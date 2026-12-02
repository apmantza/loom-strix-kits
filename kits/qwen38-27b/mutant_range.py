#!/usr/bin/env python3
"""A kernel-test mutant may form only addresses its candidate forms (HRX-like E984: a mutant's out-of-range LDS / map row page-faulted
the GPU in loom-test, MES wedged and the driver reset the GPU under the live server). common/ktest.sh runs this before it generates a
mutant package's cases (a package whose .cmd carries ' ; MUTANT: '), so no mutant reaches the GPU unproven.

usage: mutant_range.py CANDIDATE MUTANT [--seed-extra NAME]...      (each a package dir or an llm.loom file)
exit 0 IN-RANGE; 1 OUT-OF-RANGE, or a change no model recognises (fails closed); 2 usage / unreadable input.

Generic part: the two programs must hold the same kernels in the same order with identical text between them, and exactly one kernel
differs. Each model below claims a candidate kernel by a line only its switch emits; exactly one model must claim the changed kernel,
and that model's verdict is the tool's. A changed kernel no model claims is OUT-OF-RANGE: add a model before running such a mutant.
Every model reads the facts it relies on from the candidate's text and refuses when one is missing, then evaluates every reachable
input of the changed address arithmetic, so the mutant's addresses are shown to be addresses the candidate forms.

Models (one per mutated mechanism; each was a separate checker before c47):
  vsplit_page_row   g_attention_vsplit, VSPLIT_PAGELDS: only `%pl_li_v` (the LDS page-map row) may change (E991 vpfp / E984 vpm1).
  vsplit_readahead  g_attention_vsplit, VSPLIT_READAHEAD: a data-only change of the key loop's yield (taint from arena / LDS loads must
                    reach no address or control sink), or a change of the read-ahead address chain evaluated over every split (E992).
  gdn_fold_ring     g_gdn_recurrence_rec, GDN_FOLD_RING: the ring header's base / force lines; a fixed point over header values keeps
                    every pending row a row the candidate touches (q550 frm1-4).
  dfl_ctx_hoist     g_dfl_ctx_split, DFL_CTX_HOIST: the page-select chain and map clamps, every context / split / key (q550 chm43 / chm21).
  gemm_x_carry      g_gemm_*_m256 (any 256-row GEMM with the carried activation prefetch, e.g. GEMM_F16_XCLAMP): a data-only re-route of
                    the k loop's activation carries in its yield; every load seeded, the mutant reaches no sink the candidate does not
                    (the wave skip's two branch conditions), and every sink is a branch condition (HRX-like c60, q585 xstale).
"""
import re
import sys

M64 = 1 << 64
KERNEL = re.compile(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("(\w+)"\) @\1\(.*?\n\} launch\(.*?\n\}\n')   # GEMMs carry target(@rdna3|4)


class OutOfRange(Exception):
    pass


def bad(msg):
    raise OutOfRange(msg)


def text(p):
    return open(p if p.endswith(".loom") else p + "/program/llm.loom").read()


def kernel(t, name):
    m = re.search(rf'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("{name}"\) @{name}\(.*?\n\}} launch\(.*?\n\}}\n', t)
    if not m:
        bad(f"{name} not found")
    return m


def changed_kernel(tc, tm):
    """the one kernel the mutant changes; refuses anything else (text between kernels, kernel set or order, two kernels, none)"""
    kc, km = list(KERNEL.finditer(tc)), list(KERNEL.finditer(tm))
    if [m.group(1) for m in kc] != [m.group(1) for m in km]:
        bad("the mutant's kernel set or order differs from the candidate's")
    if not kc:
        bad("no kernel found in the candidate")
    def gaps(t, ms):
        return [t[(ms[i - 1].end() if i else 0):(ms[i].start() if i < len(ms) else len(t))] for i in range(len(ms) + 1)]
    if gaps(tc, kc) != gaps(tm, km):
        bad("the mutant changes text outside kernels")
    diff = [a.group(1) for a, b in zip(kc, km) if a.group(0) != b.group(0)]
    if not diff:
        bad("the mutant is identical to the candidate (nothing to check)")
    if len(diff) > 1:
        bad(f"the mutant changes {len(diff)} kernels ({', '.join(diff[:4])}): one per mutant")
    return diff[0]


def same_but(tc, tm, name):
    mc, mm = kernel(tc, name), kernel(tm, name)
    if tc[:mc.start()] != tm[:mm.start()] or tc[mc.end():] != tm[mm.end():]:
        bad(f"the mutant changes text outside {name}")
    return mc.group(0).split("\n"), mm.group(0).split("\n")


# ---------------------------------------------------------------------------------------------------------------------------------
# vsplit_page_row (VSPLIT_PAGELDS)
PL_OLD = "        %pl_li_v = index.sub %kh_pg, %pl_base : index"


def page_row_claims(kc):
    return kc.count(PL_OLD) == 1


def page_row(tc, tm, opts):
    """(1) text: the mutant replaces only `%pl_li_v = index.sub %kh_pg, %pl_base` with index.{add,sub,mul,div} lines over the kernel's
    own values; the facts are checked in the candidate (key_low 0, ckt 32, kh_c16 16, pl_base = 2 sk_lo_w, kh_pg = key_pos / 16,
    tile_first = kt 32 + key_low). (2) model: for every split (sk_lo_w < sk_hi <= 140 tiles), pos_hi and key_valid lane, the mutant's
    (LDS row, slot) must be one the candidate reads in the same tile: then its LDS read, map value and K / V / scale addresses are the
    candidate's."""
    kc, km = same_but(tc, tm, "g_attention_vsplit")
    i = kc.index(PL_OLD)
    tail = len(kc) - i - 1
    if km[:i] != kc[:i] or km[len(km) - tail:] != kc[i + 1:]:
        bad("the mutant changes more than the row line")
    new = km[i:len(km) - tail]
    for f in ["  %key_low = index.constant 0 : index", "  %ckt = index.constant 32 : index",
              "  %kh_c16 = index.constant 16 : index", "  %pl_c2 = index.constant 2 : index", "  %c1 = index.constant 1 : index",
              "  %pl_base = index.mul %sk_lo_w, %pl_c2 : index", "    %tile_first = index.madd %kt, %ckt, %key_low : index",
              "        %kh_pg_v = index.div %kp, %kh_c16 : index"]:
        if f not in kc:
            bad(f"candidate fact missing: {f.strip()}")
    OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a // b}
    prog = []
    for l in new:
        m = re.fullmatch(r"\s*%(\w+) = index\.(add|sub|mul|div) %(\w+), %(\w+) : index", l)
        if not m:
            bad(f"mutant line not in the checked form: {l.strip()}")
        prog.append(m.groups())
    if not prog or prog[-1][0] != "pl_li_v":
        bad("the mutant's last line does not define %pl_li_v")

    def run(env):
        for dst, op, a, b in prog:
            if a not in env or b not in env:
                bad(f"mutant reads a value the model does not know: %{a} / %{b}")
            env[dst] = OPS[op](env[a], env[b])
        return env["pl_li_v"]

    n = 0
    for lo in range(0, 4):
        for hi in range(lo + 1, 141):
            base = 2 * lo
            for kt in range(lo, hi):
                tf = kt * 32
                for pos_hi in sorted({tf - 1, tf, tf + 1, tf + 15, tf + 16, tf + 17, tf + 31, tf + 40}):
                    lanes = [tf + s for s in range(32) if tf + s <= pos_hi]
                    cset = {(kp // 16 - base, kp % 16) for kp in lanes}
                    for kp in lanes:
                        r = run({"kh_pg": kp // 16, "pl_base": base, "tile_first": tf, "kh_c16": 16, "c1": 1, "kp": kp, "kt": kt,
                                 "ckt": 32, "key_low": 0, "pl_c2": 2})
                        n += 1
                        if (r, kp % 16) not in cset:
                            bad(f"split [{lo}, {hi}) tile {kt} pos_hi {pos_hi} key {kp}: mutant row {r} slot {kp % 16} is not a "
                                f"(row, slot) the candidate reads in this tile (candidate rows {sorted({c[0] for c in cset})})")
    return (f"{len(prog)} mutant line(s), {n} key_valid lanes checked; every (LDS row, slot) is one the candidate reads in the same "
            f"tile, rows in [0, 2 * (sk_hi - sk_lo_w))")


# ---------------------------------------------------------------------------------------------------------------------------------
# vsplit_readahead (VSPLIT_READAHEAD)
RA_CHAIN = {"ra_hi1", "ra_last", "rp_t_raw", "rp_t", "rp_t_first", "key_pos_rp", "kpc_rp", "kp_rp", "kh_pg_v_rp", "kh_pg_rp", "kh_wi_rp",
            "rq_t_raw", "rq_t", "rq_t_first", "key_pos_rq", "kpc_rq", "kp_rq", "kh_pg_v_rq", "kh_pg_rq",
            "ra_t1_raw", "ra_t1", "ra_t1_first", "key_pos_ra", "kpc_ra", "kp_ra", "kh_wi_ra",
            "ra_t2_raw", "ra_t2", "ra_t2_first", "key_pos_rb", "kpc_rb", "kp_rb", "kh_pg_v_rb", "kh_pg_rb"}
IXOP = re.compile(r"^\s*%(\w+) = index\.(add|sub|mul|div|rem|min|max) %(\w+), %(\w+) : index$")
IXMADD = re.compile(r"^\s*%(\w+) = index\.madd %(\w+), %(\w+), %(\w+) : index$")
DEF = re.compile(r"^\s*(%\w+(?:, %\w+)*) = (\S+)(.*)$")
RA_IN = ("sk_lo_w", "sk_hi", "pos_hi", "st_key", "kt", "key_low")


def readahead_claims(kc):
    return any(re.match(r"^\s*%kh_ph32_rb = view\.load %kh_map\[%kh_pg_rb\]", l) for l in kc)


def taint_check(lines, extra):
    """forward taint from arena / LDS loads to address and control sinks, over the kernel's text, to a fixpoint"""
    root, lds = {}, set()
    for l in lines:
        m = re.match(r"^\s*%(\w+) = buffer\.alloca<workgroup>", l)
        if m:
            lds.add(m.group(1)); root[m.group(1)] = m.group(1)
        m = re.match(r"^\s*%(\w+) = buffer\.view %(\w+)\[", l)
        if m:
            root[m.group(1)] = root.get(m.group(2), m.group(2))
    seeded_roots = lds | {"arena"}
    tainted = set(extra)
    LOAD = re.compile(r"^\s*%(\w+) = (?:vector\.load|view\.load|vector\.fragment\.load<\w+>) %(\w+)\[")
    loaded_untainted_roots = set()
    for l in lines:
        m = LOAD.match(l)
        if m:
            r = root.get(m.group(2), m.group(2))
            (tainted.add(m.group(1)) if r in seeded_roots else loaded_untainted_roots.add(r))
    seeds = len(tainted)
    sinks = []
    for _ in range(50):
        before = len(tainted)
        stack, sinks = [], []  # (results, iter_args) of open regions
        for n, l in enumerate(lines):
            s = l.strip()
            if s.startswith("}") and not s.endswith("{"):
                stack and stack.pop(); continue
            if s.startswith("} else {"):
                continue
            if s.startswith("} launch("):
                stack and stack.pop(); stack.append(([], [])); continue
            m = DEF.match(l)
            res = [x[1:] for x in m.group(1).split(", ")] if m else []
            op = m.group(2) if m else s.split(" ")[0]
            rest = m.group(3) if m else s[len(op):]
            uses = re.findall(r"%(\w+)", rest)
            iters = []
            if op == "scf.for":
                mm_ = re.search(r"\]\((.*)\) ->", rest)
                pairs = re.findall(r"%(\w+) = %(\w+) :", mm_.group(1)) if mm_ else []
                iters = [p[0] for p in pairs]
                for j, (ia, init) in enumerate(pairs):
                    if init in tainted:
                        tainted.add(ia)
                        if j < len(res):
                            tainted.add(res[j])
                bnd = re.search(r"= \[%(\w+) to %(\w+) step %(\w+)\]", rest)
                if bnd and any(b in tainted for b in bnd.groups()):
                    sinks.append((n, "scf.for bound", s))
                uses = []
            if op == "scf.yield" and stack:
                ops = re.findall(r"%(\w+)", rest.split(" : ")[0])
                rres, rit = stack[-1]
                for j, o in enumerate(ops):
                    if o in tainted:
                        if j < len(rres): tainted.add(rres[j])
                        if j < len(rit): tainted.add(rit[j])
            tu = [u for u in uses if u in tainted]
            if tu and op != "scf.yield":
                subs = re.findall(r"\[([^\]]*)\]", rest)
                sub_t = [u for sb in subs for u in re.findall(r"%(\w+)", sb) if u in tainted]
                if op.startswith("index.") and op != "index.assume" or op in ("func.call", "buffer.view", "buffer.alloca<workgroup>"):
                    sinks.append((n, op, s))
                elif op in ("scalar.assume", "index.assume"):
                    pass
                elif sub_t:
                    sinks.append((n, "subscript", s))
                elif op == "scf.if":
                    sinks.append((n, "scf.if condition", s))
                if op in ("vector.store", "view.store"):
                    mv = re.match(r"\s*%\w+, %(\w+)\[", rest)
                    r = root.get(mv.group(1), mv.group(1)) if mv else "?"
                    if r in loaded_untainted_roots or r == "?":
                        sinks.append((n, f"tainted store into {r}, which the kernel reads untainted", s))
                for x in res:
                    tainted.add(x)
            if s.endswith("{"):
                stack.append((res, iters))
        if len(tainted) == before:
            break
    return seeds, len(tainted), sinks


def readahead(tc, tm, opts):
    """(1) text: same line count; each changed line is the key loop's 17-operand scf.yield with the page-row carry (operand 17), the
    softmax / accumulator carries and the types unchanged (data), or a line of the read-ahead address chain (prologue rp / rq, loop
    ra / rb) in index.{add,sub,mul,div,rem,min,max,madd} form (addr); not both. (2a) data: no arena / LDS load reaches an address or
    control sink in the mutant. (2b) addr: the chain is compiled from each package's text and evaluated for every split (incl. empty),
    pos_hi, staging lane and iteration; every map index and (map index, slot) the mutant forms must be one the candidate forms in the
    same workgroup."""
    kc, km = same_but(tc, tm, "g_attention_vsplit")
    extra_seed = opts.get("seed_extra", [])
    if len(kc) != len(km):
        bad("the mutant adds or removes lines")
    changed = [i for i in range(len(kc)) if kc[i] != km[i]]
    kind = None
    for i in changed:
        lc, lm = kc[i].strip(), km[i].strip()
        if lc.startswith("scf.yield %m_new,") and lm.startswith("scf.yield "):
            oc, tyc = lc[len("scf.yield "):].split(" : ", 1)
            om, tym = lm[len("scf.yield "):].split(" : ", 1)
            oc, om = oc.split(", "), om.split(", ")
            if len(oc) != 17 or len(om) != 17 or tyc != tym:
                bad(f"the key loop's yield changed shape: {lm[:120]}")
            if oc[16] != om[16]:
                bad(f"the mutant changes the page-row carry: {oc[16]} -> {om[16]}")
            if oc[:10] != om[:10]:
                bad("the mutant changes the softmax / accumulator carries")
            k = "data"
        else:
            a, b = IXOP.match(kc[i]) or IXMADD.match(kc[i]), IXOP.match(km[i]) or IXMADD.match(km[i])
            if not (a and b and a.group(1) == b.group(1) and a.group(1) in RA_CHAIN):
                bad(f"changed line not in a checked form: {lm[:140]}")
            k = "addr"
        if kind not in (None, k):
            bad("the mutant mixes a data change and an address-chain change")
        kind = k
    head = f"{len(changed)} changed line(s), kind {kind}; "
    if kind == "data":
        seeds, nt, sinks = taint_check(km, extra_seed)
        if sinks:
            for n, why, s in sinks[:8]:
                print(f"  sink line {n}: {why}: {s[:140]}")
            bad(f"{len(sinks)} address / control sink(s) reached by loaded data in the mutant")
        return (head + f"data-only change (page-row carry unchanged); {seeds} arena / LDS load results seeded"
                f"{' + ' + ','.join(extra_seed) if extra_seed else ''}, {nt} tainted values, 0 address / control sinks: the "
                f"mutant's addresses are the candidate's unchanged address graph")

    consts = {}
    for l in kc:
        m = re.match(r"^\s*%(\w+) = index\.constant (\d+) : index$", l)
        if m:
            consts[m.group(1)] = int(m.group(2))

    def chain(lines):
        code = {}
        for l in lines:
            m = IXOP.match(l)
            if m and m.group(1) in RA_CHAIN:
                code[m.group(1)] = (m.group(2), m.group(3), m.group(4)); continue
            m = IXMADD.match(l)
            if m and m.group(1) in RA_CHAIN:
                code[m.group(1)] = ("madd", m.group(2), m.group(3), m.group(4)); continue
            m = re.match(r"^\s*%(\w+) = index\.assume %(\w+) \[", l)
            if m and m.group(1) in RA_CHAIN:
                code[m.group(1)] = ("id", m.group(2))
        miss = RA_CHAIN - set(code)
        if miss:
            bad(f"chain lines not found: {sorted(miss)}")
        ys = [l.strip() for l in lines if l.strip().startswith("scf.yield %m_new,")]
        pl = [l for l in lines if re.match(r"^\s*%kh_ph32_rb = view\.load %kh_map\[%kh_pg_rb\]", l)]
        if len(ys) != 1 or not ys[0].split(" : ")[0].endswith("%kh_ph32_rb") or len(pl) != 1:
            bad("the page-row carry is not map[kh_pg_rb] in the checked form")
        if not any(re.match(r"^\s*%kh_ph32_rq = view\.load %kh_map\[%kh_pg_rq\]", l) for l in lines):
            bad("the page-row carry's initial value is not map[kh_pg_rq]")
        if not any("%ra_ph = %kh_ph32_rq : i32" in l for l in lines):
            bad("the loop's page carry is not initialised from kh_ph32_rq")
        for need in ("%kh_ph_ra = index.cast %kh_phb_ra", "%kh_sb_ra = index.mul %kh_ph_ra, %kh_c16",
                     "%kh_sl_ra = index.add %kh_sb_ra, %kh_wi_ra", "%kh_sb_rp = index.mul %kh_ph_rp, %kh_c16",
                     "%kh_sl_rp = index.add %kh_sb_rp, %kh_wi_rp", "%kh_ph32_rp = view.load %kh_map[%kh_pg_rp]",
                     "%kh_phb_ra = scalar.assume %ra_ph"):
            if not any(need in l for l in lines):
                bad(f"slot formation not in the checked form: {need}")
        return code

    def compile_chain(code):
        """Python for the chain from the package's own lines (unsigned 64-bit wrap like index arithmetic)"""
        order, seen = [], set()

        def visit(nm):
            if nm in seen or nm in RA_IN or nm in consts:
                return
            if nm not in code:
                bad(f"the model does not know %{nm}")
            seen.add(nm)
            for a in code[nm][1:]:
                visit(a)
            order.append(nm)

        def ref(a):
            return a if a in RA_IN or a in code else str(consts[a])

        def body(targets):
            for tg in targets:
                visit(tg)
            out = []
            for nm in order:
                c = code[nm]
                if c[0] == "id": ex = ref(c[1])
                elif c[0] == "madd": ex = f"({ref(c[1])} * {ref(c[2])} + {ref(c[3])}) % M64"
                else:
                    a, b = ref(c[1]), ref(c[2])
                    ex = {"add": f"({a} + {b}) % M64", "sub": f"({a} - {b}) % M64", "mul": f"({a} * {b}) % M64",
                          "div": f"({a} // {b})", "rem": f"({a} % {b})", "min": f"min({a}, {b})", "max": f"max({a}, {b})"}[c[0]]
                out.append(f"    {nm} = {ex}")
            return out
        order.clear(); seen.clear()
        src = ("def pro(sk_lo_w, sk_hi, pos_hi, st_key, key_low=0):\n" + "\n".join(body(["kh_pg_rp", "kh_wi_rp", "kh_pg_rq"])) +
               "\n    return kh_pg_rp, kh_wi_rp, kh_pg_rq\n")
        order.clear(); seen.clear()
        src += ("def it(sk_lo_w, sk_hi, pos_hi, st_key, kt, key_low=0):\n" + "\n".join(body(["kh_wi_ra", "kh_pg_rb"])) +
                "\n    return kh_wi_ra, kh_pg_rb\n")
        g = {"M64": M64}
        exec(src, g)
        return g["pro"], g["it"]

    def run(fns, lo, hi, pos_hi):
        """map indices read and (map index, slot) pairs formed by one workgroup, over all key lanes and iterations"""
        pro, it = fns
        maps, slots = set(), set()
        for s in range(32):
            prp, wrp, prq = pro(lo, hi, pos_hi, s)
            maps.add(prp); maps.add(prq); slots.add((prp, wrp))
            ph = prq
            for kt in range(lo, hi):
                w, nx = it(lo, hi, pos_hi, s, kt)
                slots.add((ph, w)); maps.add(nx); ph = nx
        return maps, slots

    cc, cm = compile_chain(chain(kc)), compile_chain(chain(km))
    n = 0

    def check(lo, hi, pos_hi):
        nonlocal n
        a, b = run(cc, lo, hi, pos_hi), run(cm, lo, hi, pos_hi)
        n += 1
        top = pos_hi // 16
        if max(a[0]) > top:
            bad(f"model error: the candidate reads map index {max(a[0])} past pos_hi {pos_hi}'s page (split [{lo}, {hi}))")
        dm, ds = b[0] - a[0], b[1] - a[1]
        if dm or ds:
            bad(f"split [{lo}, {hi}) pos_hi {pos_hi}: mutant map indices {sorted(dm)[:4]} / (map index, slot) {sorted(ds)[:4]} not "
                f"formed by the candidate (candidate map indices {min(a[0])}..{max(a[0])}; pos_hi page {top})")

    # family A: every split of small key ranges, pos_hi at every offset of the last 16-key block below pos_last
    for kt_n in range(1, 11):
        for pos_hi in range(max(0, 32 * (kt_n - 1) - 15), 32 * kt_n):
            for lo in range(0, kt_n + 1):
                for hi in range(lo, kt_n + 1):
                    check(lo, hi, pos_hi)
    nA = n
    # family B: the kernel's own split formula (sk_bt = bk_end / 32, n = min(64, max(1, sk_bt)), r = ceil(sk_bt / n)) at served and
    # kernel-test positions, pos_hi at every offset of the query block, every split sk 0..63
    for pos0 in (16, 2032, 2047, 2048, 4080, 4095, 4096, 8176, 32752, 65520, 81408, 81424, 81432, 81440, 131056, 262128):
        bk_end = (pos0 - (pos0 & 4095)) + 4096
        sk_bt = bk_end // 32
        n_s = max(min(sk_bt, 64), 1)
        r = (sk_bt + n_s - 1) // n_s
        for hc in (0, 1, 7, 8, 14, 15):
            pos_hi = pos0 + hc
            key_tiles = (pos0 + 15 + 1 + 31) // 32
            for sk in range(64):
                check(min(sk * r, key_tiles), min(sk * r + r, key_tiles), pos_hi)
    return (head + f"address-chain change; {n} workgroups checked ({nA} small-range splits incl. empty, {n - nA} served-formula "
            f"splits), 32 key lanes x every iteration each: every map index and (map index, slot) the mutant forms is one the "
            f"candidate forms in the same workgroup, and the candidate's never pass pos_hi's page")


# ---------------------------------------------------------------------------------------------------------------------------------
# gdn_fold_ring (GDN_FOLD_RING=16, FOLD_W=8)
FR_ALLOWED = re.compile(r"\s*%dfr_(f0|force|base|lim32|nbc) = ")


def fold_ring_claims(kc):
    return any(re.match(r"\s*%dfr_base = ", l) for l in kc)


def fold_ring(tc, tm, opts):
    """The mutant may change only %dfr_f0 / %dfr_force / %dfr_base (and add %dfr_lim32 / %dfr_nbc) lines in scalar.ori / scf.select /
    scalar.minui / scalar.constant over the kernel's own values. The ring header holds n (word 0: pending rows) and base (word 1: where
    the next g_gdn_pend appends). Writers (checked in the candidate's whole text): word 1 only by the rec's %dfr_base; word 0 by
    g_gdn_pend (base + c, c = min(accepted, 8) or 0) and g_gdn_pend_clear (0). Fixed point over values: n read = 0 when fresh, else a
    reachable word 0; for every n, fresh, fork: base = the line's value; word 0 gains base + c for c in 0..8. Replay and flush read
    rows p < n, g_gdn_pend writes rows base + step for step < c: all inside [0, 16) and subsets of the candidate's."""
    NAME = "g_gdn_recurrence_rec"
    kc, km = same_but(tc, tm, NAME)
    if [l for l in kc if not FR_ALLOWED.match(l)] != [l for l in km if not FR_ALLOWED.match(l)]:
        bad(f"the mutant changes {NAME} beyond the allowed lines")
    for f in ["  %dfr_nb = scalar.assume %dfr_n32 [range(%dfr_n32, 0, 16)] : i32", "  %dfr_lim = index.constant 8 : index",
              "  %dfr_full = index.cmp ugt, %dfr_n, %dfr_lim : index", "  %dfr_fork = index.cmp ne, %dfr_rb, %dfr_wb : offset",
              "    %dfr_pb = index.assume %dfr_p [range(%dfr_p, 0, 15)] : index", "  %dfr_zero32 = scalar.constant 0 : i32",
              "  %dfr_n32 = scf.if %fresh -> (i32) {", "    view.store %dfr_base, %dfw_hdr[1] : i32, view<4xi32>"]:
        if f not in kc:
            bad(f"candidate fact missing in {NAME}: {f.strip()}")
    pend = kernel(tc, "g_gdn_pend").group(0)
    for f in ["    %fw = index.constant 8 : index", "    %clen = index.min %clength, %fw : index",
              "    %n = scf.select %ok, %clen, %c0 : index", "    %pw_count = index.add %pw_base, %n : index",
              "    %dst_row_v = index.add %pw_base, %step : index", "  %step = index.assume %step_id [range(%step_id, 0, 7)] : index",
              "    %in = index.cmp ult, %step, %n : index", "      view.store %n_i, %pw_hdr[0] : i32, view<4xi32>"]:
        if f not in pend:
            bad(f"candidate fact missing in g_gdn_pend: {f.strip()}")
    # the ring headers are the arena views at the pending block (6 sites: rec x2, pend, flush, clear x2)
    if tc.count("index.constant 156893184 : offset") != 6:
        bad("pending-block offset constant not at its 6 checked sites")
    H = set(re.findall(r"(%\w+) = buffer\.view %arena\[%\w+\] : buffer -> view<4xi32>", tc))
    if H != {"%dfr_hdr", "%dfw_hdr", "%pw_hdr", "%pf_hdr", "%cw_hdr", "%cr_hdr"}:
        bad(f"ring header views not the checked set: {sorted(H)}")
    st = [(v, w) for v, h, w in re.findall(r"view\.store (%\w+), (%\w+)\[(\d+)\] : i32, view<4xi32>", tc) if h in H]
    w1 = [v for v, w in st if w == "1"]; w0 = [v for v, w in st if w == "0"]
    if len(st) != len(w1) + len(w0):
        bad("a ring header word other than 0 / 1 is written")
    if sorted(set(w1)) != ["%dfr_base"] or sorted(set(w0)) != ["%n_i", "%zero32"]:
        bad(f"header writers not the checked set (word 1 {sorted(set(w1))}, word 0 {sorted(set(w0))})")

    def prog(k):
        P = []
        for l in k:
            if not FR_ALLOWED.match(l):
                continue
            s = l.strip()
            m = re.fullmatch(r"%(\w+) = scalar\.ori %(\w+), %(\w+) : i1", s) or \
                re.fullmatch(r"%(\w+) = scf\.select %(\w+), %(\w+), %(\w+) : i32", s) or \
                re.fullmatch(r"%(\w+) = scalar\.minui %(\w+), %(\w+) : i32", s) or \
                re.fullmatch(r"%(\w+) = scalar\.constant (\d+) : i32", s)
            if not m:
                bad(f"mutant line not in the checked form: {s}")
            P.append((s.split(" = ")[1].split(" ")[0], m.groups()))
        return P

    def run(P, n, fresh, fork):
        env = {"dfr_nb": n, "dfr_zero32": 0, "fresh": fresh, "dfr_fork": fork, "dfr_full": n > 8}
        for op, g in P:
            for v in g[1:]:
                if op != "scalar.constant" and v not in env:
                    bad(f"line reads a value the model does not know: %{v}")
            if op == "scalar.ori":
                env[g[0]] = env[g[1]] or env[g[2]]
            elif op == "scf.select":
                env[g[0]] = env[g[2]] if env[g[1]] else env[g[3]]
            elif op == "scalar.minui":
                env[g[0]] = min(env[g[1]], env[g[2]])
            else:
                env[g[0]] = int(g[1])
        if "dfr_base" not in env:
            bad("the mutant does not define %dfr_base")
        return env["dfr_base"]

    def reach(P):
        V0, V1, n_rows, w_rows = {0}, set(), set(), set()
        while True:
            before = (len(V0), len(V1))
            for n0 in sorted(V0):
                for fresh in (False, True):
                    n = 0 if fresh else n0
                    n_rows |= set(range(n))                     # replay (rec) and flush read rows p < n
                    for fork in (False, True):
                        b = run(P, n, fresh, fork)
                        V1.add(b)
                        for c in range(9):                      # g_gdn_pend: c = min(accepted, 8) or 0
                            w_rows |= {b + s for s in range(8) if s < c}
                            V0.add(b + c)
            if (len(V0), len(V1)) == before or max(V0) > 1 << 12:
                return V0, V1, n_rows, w_rows

    C, M = reach(prog(kc)), reach(prog(km))
    if not (max(C[0]) <= 16 and max(C[1]) <= 8 and max(C[2] | C[3]) <= 15):
        bad(f"the candidate's own model leaves the ring (n {max(C[0])}, base {max(C[1])}): model wrong")
    if max(M[0]) > 16 or max(M[1]) > 8 or (M[2] | M[3]) - set(range(16)):
        bad(f"mutant reaches n up to {max(M[0])}, base up to {max(M[1])}, rows up to {max(M[2] | M[3])} (ring rows 0..15; "
            f"g_gdn_pend's assume says base <= 8)")
    if not (M[0] <= C[0] and M[1] <= C[1] and M[2] <= C[2] and M[3] <= C[3]):
        bad("mutant reaches a header value or row the candidate does not")
    return (f"{len(prog(km))} line(s) modelled; mutant n in {min(M[0])}..{max(M[0])}, base in {min(M[1])}..{max(M[1])}, rows read "
            f"{min(M[2])}..{max(M[2])}, written {min(M[3])}..{max(M[3])} (candidate n 0..{max(C[0])}, base 0..{max(C[1])}): every "
            f"row is one the candidate touches")


# ---------------------------------------------------------------------------------------------------------------------------------
# dfl_ctx_hoist (DFL_CTX_HOIST)
CH_ALLOWED = re.compile(r"\s*%(hs\d+_\d+|hpc\d+) = ")


def ctx_hoist_claims(kc):
    return any(re.match(r"\s*%hs0_1 = scf\.select ", l) for l in kc)


def ctx_hoist(tc, tm, opts):
    """The mutant may change only the page-select chain %hs<u>_<j> = scf.select ... and the map clamps %hpc<j> = index.min %hpr<j>, ...;
    the split geometry (window 2048, 32 splits, 16-slot pages, 5 resolved pages, the key clamp to s_last) is checked in the candidate.
    For every context in 1..320 and 2,016..2,111, every residue mod 16 at ~81k and up to 262,144, the arena context at its least and at
    262,144, token offsets rel0 in {0, 8, 16, 56}, every split and every key the loop visits (both unrolled lanes, clamped keys
    included), the mutant's (map index, slot) must be one the candidate forms in the same dispatch, or a slot 0..15 of a map index the
    candidate loads in the same workgroup (the same pool page). A map index >= blocks is OUT-OF-RANGE, and at the kernel-test geometry
    (contexts 0 / 5 / 701 / 2,600 at 2,672, offsets 0..16) the mutant must form only the candidate's own addresses in the dispatch."""
    NAME = "g_dfl_ctx_split"
    kc, km = same_but(tc, tm, NAME)
    if [l for l in kc if not CH_ALLOWED.match(l)] != [l for l in km if not CH_ALLOWED.match(l)]:
        bad(f"the mutant changes {NAME} beyond the allowed lines")
    for f in ["  %cS = index.constant 32 : index", "    %w_tail = index.constant 2047 : index",
              "    %wlo_abs = index.add %ctx_count, %rel0 : index", "    %wlo_e = index.max %wlo_abs, %w_tail : index",
              "    %ctx_lo = index.sub %wlo_e, %w_tail : index", "    %span_d = index.sub %ctx_count, %ctx_lo : index",
              "    %per_p = index.add %span_n, %cSl : index", "    %per = index.div %per_p, %cSs : index",
              "    %lo_rel = index.mul %split, %per : index", "    %lo_r = index.add %ctx_lo, %lo_rel : index",
              "    %s_lo = index.min %lo_r, %ctx_count : index", "    %hi_r = index.add %lo_r, %per : index",
              "    %s_hi = index.min %hi_r, %ctx_count : index", "    %s_last = index.sub %s_hi, %c1i : index",
              "    %blocks = index.div %padded, %c16 : index", "    %hbl = index.sub %blocks, %c1i : index",
              "    %hp0 = index.div %s_lo, %c16 : index", "    %ckuw = index.constant 2 : index"]:
        if f not in kc:
            bad(f"candidate fact missing: {f.strip()}")
    PAGES, U = 5, 2
    for j in range(PAGES):
        for f in [f"    %hpr{j} = index.add %hp0, %hc{j} : index", f"    %hc{j} = index.constant {j} : index",
                  f"    %hph{j}_32 = view.load %hmap[%hpg{j}] : view<[%blocks]xi32> -> i32", f"    %hpb{j} = index.mul %hph{j}, %c16 : index"]:
            if f not in kc:
                bad(f"candidate fact missing: {f.strip()}")
    for u in range(U):
        for f in [f"      %ky{u} = index.add %kb, %cu{u} : index", f"      %kc{u} = index.min %ky{u}, %s_last : index",
                  f"      %hkp{u} = index.div %hkb{u}, %c16 : index", f"      %hki{u} = index.sub %hkp{u}, %hp0 : index",
                  f"      %hw{u} = index.rem %hkb{u}, %c16 : index", f"      %hsl{u} = index.add %hs{u}_4, %hw{u} : index"]:
            if f not in kc:
                bad(f"candidate fact missing: {f.strip()}")
    if len([l for l in kc if re.search(r"scf\.for %kb = \[%s_lo to %s_hi step %ckuw\]", l)]) != 1:
        bad("key loop 'scf.for %kb = [%s_lo to %s_hi step %ckuw]' not found once")

    def prog(k):
        clamp, sel = {}, {}
        for l in k:
            s = l.strip()
            m = re.fullmatch(r"%hpc(\d+) = index\.min %hpr\1, %(hbl|hpr\1) : index", s)
            if m:
                clamp[int(m.group(1))] = m.group(2) == "hbl"; continue
            m = re.fullmatch(r"%hs(\d+)_(\d+) = scf\.select %hq\1_\2, %(hpb\d+|hs\1_\d+), %(hpb\d+|hs\1_\d+) : index", s)
            if m:
                sel[(int(m.group(1)), int(m.group(2)))] = (m.group(3), m.group(4)); continue
            if CH_ALLOWED.match(l):
                bad(f"line not in the checked form: {s}")
        if sorted(clamp) != list(range(PAGES)) or sorted(sel) != [(u, j) for u in range(U) for j in range(1, PAGES)]:
            bad("page clamps / select chain not the checked shape")
        return clamp, sel

    def page_of(P, u, hki, hp0, hbl):
        clamp, sel = P
        idx = {f"hpb{j}": (min(hp0 + j, hbl) if clamp[j] else hp0 + j) for j in range(PAGES)}
        env = dict(idx)
        for j in range(1, PAGES):
            a, b = sel[(u, j)]
            env[f"hs{u}_{j}"] = env[a] if hki == j else env[b]
        return env[f"hs{u}_{PAGES - 1}"], idx      # the map index the slot's page comes from; the map indices loaded

    PC, PM = prog(kc), prog(km)
    ctxs = [0, 2600] + list(range(1, 321)) + list(range(2016, 2112)) + [81408 + r for r in range(48)] + [262144 - 64 + r for r in range(65)]
    n = same_wg = other_split = in_page = case_n = case_out = case_moved = 0
    for ctx in ctxs:
        for context in sorted({max(16, ctx), 262144} | ({2672} if ctx <= 2672 else set())):
            if context < ctx:
                continue
            blocks = (context + 15) // 16; hbl = blocks - 1
            for rel0 in (0, 8, 16, 56):
                ctx_lo = max(ctx + rel0, 2047) - 2047
                span_n = ctx - ctx_lo
                if span_n < 0:
                    continue
                per = (span_n + 31) // 32
                csets = []
                for split in range(32):
                    lo_r = ctx_lo + split * per; s_lo = min(lo_r, ctx); s_hi = min(lo_r + per, ctx); s_last = s_hi - 1
                    keys, kb = [], s_lo
                    while kb < s_hi:
                        keys += [(u, min(kb + u, s_last)) for u in range(U)]
                        kb += 2
                    csets.append((s_lo // 16, keys))
                union = set()
                for hp0, keys in csets:
                    for u, k in keys:
                        pg, _ = page_of(PC, u, k // 16 - hp0, hp0, hbl)
                        if pg >= blocks:
                            bad("candidate model forms a map index >= blocks: model wrong")
                        union.add((pg, k % 16))
                for hp0, keys in csets:
                    cw = {(page_of(PC, u, k // 16 - hp0, hp0, hbl)[0], k % 16) for u, k in keys}
                    loaded = set(page_of(PC, 0, 0, hp0, hbl)[1].values())
                    for u, k in keys:
                        pm, idxm = page_of(PM, u, k // 16 - hp0, hp0, hbl)
                        for j, v in idxm.items():
                            if v >= blocks:
                                bad(f"ctx {ctx} context {context} rel0 {rel0} split start {hp0 * 16}: map index {v} ({j}) >= blocks {blocks}")
                        a = (pm, k % 16); n += 1
                        if context == 2672 and ctx in (0, 5, 701, 2600) and rel0 <= 16:
                            case_n += 1; case_out += a not in union
                            case_moved += a != (page_of(PC, u, k // 16 - hp0, hp0, hbl)[0], k % 16)
                        if a in cw:
                            same_wg += 1
                        elif a in union:
                            other_split += 1
                        elif pm in loaded:
                            in_page += 1
                        else:
                            bad(f"ctx {ctx} rel0 {rel0} key {k}: mutant (map index {pm}, slot {k % 16}) not formed by the candidate")
    if case_out:
        bad(f"at the kernel-test geometry the mutant forms {case_out} address(es) the candidate does not (of {case_n})")
    return (f"{n} (key, lane) evaluations: {same_wg} the candidate's own address in the same workgroup, {other_split} one it forms in "
            f"another split of the same dispatch, {in_page} a slot 0..15 of a page the same workgroup loads; no map index >= blocks; "
            f"kernel-test geometry: {case_n} evaluations, 0 outside the candidate's addresses, {case_moved} read another key's slot "
            f"(the break the cases can see)")


# ---------------------------------------------------------------------------------------------------------------------------------
# gemm_x_carry (the 256-row GEMMs' carried activation prefetch: GEMM_F16_XCLAMP and the X_CLAMP formats, or the scf.if form)
XC_ITER = re.compile(r"%cr_x = %x_rawp : vector<32xf16>, %cr_x1 = %x_rawp1 : vector<32xf16>")
XC_NAMES = {"cr_x", "cr_x1", "x_rawn", "x_rawn1"}
XC_LOAD = re.compile(r"^\s*%(\w+) = (?:vector\.load|view\.load|vector\.fragment\.load<\w+>|buffer\.load)\s")


def x_carry_claims(kc):
    return sum(1 for l in kc if XC_ITER.search(l) and " = scf.for %step = " in l) == 1


def x_carry(tc, tm, opts):
    """(1) text: same line count; exactly one changed line, the k loop's own yield (the `scf.yield` one level inside the scf.for that
    carries %cr_x / %cr_x1), its types and every operand outside the two activation-carry positions unchanged; the carries take
    names from {%cr_x, %cr_x1, %x_rawn, %x_rawn1} (a stale or swapped tile: a value break). (2) taint from every load in the kernel
    (global, LDS, fragment), in the candidate and in the mutant: the mutant's sinks are the candidate's (by line), and each is an
    scf.if condition (a branch both of whose paths the candidate takes, with addresses no load feeds): no address or loop bound."""
    name = opts["kernel"]
    kc, km = same_but(tc, tm, name)
    if len(kc) != len(km):
        bad("the mutant adds or removes lines")
    changed = [i for i in range(len(kc)) if kc[i] != km[i]]
    if len(changed) != 1:
        bad(f"{len(changed)} changed lines: the model admits one (the k loop's yield)")
    i = changed[0]
    fl = [j for j, l in enumerate(kc) if XC_ITER.search(l) and " = scf.for %step = " in l]
    if len(fl) != 1:
        bad("the candidate's k loop with the activation carries not found exactly once")
    f = fl[0]
    ind = len(kc[f]) - len(kc[f].lstrip())
    iters = re.findall(r"%(\w+) = %\w+ :", re.search(r"\]\((.*)\) ->", kc[f]).group(1))
    end = next((j for j in range(f + 1, len(kc)) if kc[j] == " " * ind + "}"), None)
    yl = [j for j in range(f + 1, end or f) if kc[j].startswith(" " * (ind + 2) + "scf.yield ")]
    if end is None or yl != [i]:
        bad(f"changed line is not the k loop's own yield: {km[i].strip()[:140]}")
    oc, tyc = kc[i].strip()[len("scf.yield "):].split(" : ", 1)
    om, tym = km[i].strip()[len("scf.yield "):].split(" : ", 1) if km[i].strip().startswith("scf.yield ") else ("", "")
    oc, om = [o.lstrip("%") for o in oc.split(", ")], [o.lstrip("%") for o in om.split(", ")]
    if tyc != tym or len(oc) != len(iters) or len(om) != len(oc):
        bad(f"the k loop's yield changed shape: {km[i].strip()[:140]}")
    pos = {iters.index("cr_x"), iters.index("cr_x1")}
    for j, (a, b) in enumerate(zip(oc, om)):
        if a != b and (j not in pos or b not in XC_NAMES):
            bad(f"yield operand {j} {a} -> {b}: only the activation carries may change, to one of {sorted(XC_NAMES)}")
    def sinks(lines):
        seeds = [m.group(1) for l in lines for m in [XC_LOAD.match(l)] if m]
        _, nt, s = taint_check(lines, seeds)
        return len(seeds), nt, s
    nsc, _, sc = sinks(kc)
    nsm, ntm, sm = sinks(km)
    other = [x for x in sc + sm if x[1] != "scf.if condition"]
    if other:
        for n, why, s in other[:8]:
            print(f"  sink line {n}: {why}: {s[:140]}")
        bad(f"{len(other)} address / loop-bound sink(s) reached by loaded data")
    new = sorted({(n, s) for n, _, s in sm} - {(n, s) for n, _, s in sc})
    if new:
        for n, s in new[:8]:
            print(f"  new sink line {n}: {s[:140]}")
        bad(f"the mutant reaches {len(new)} branch condition(s) the candidate's loaded data does not")
    return (f"1 changed line (the k loop's yield), activation carries {[oc[j] for j in sorted(pos)]} -> {[om[j] for j in sorted(pos)]}; "
            f"{nsm} loads seeded, {ntm} tainted values, {len(sm)} sink(s), all branch conditions the candidate has: the mutant's "
            f"addresses are the candidate's unchanged address graph")


# ---------------------------------------------------------------------------------------------------------------------------------
MODELS = {  # changed kernel -> [(model name, claims(candidate kernel lines), check(cand text, mutant text, opts))]
    "g_attention_vsplit": [("vsplit_page_row", page_row_claims, page_row), ("vsplit_readahead", readahead_claims, readahead)],
    "g_gdn_recurrence_rec": [("gdn_fold_ring", fold_ring_claims, fold_ring)],
    "g_dfl_ctx_split": [("dfl_ctx_hoist", ctx_hoist_claims, ctx_hoist)],
}
MODEL_PATTERNS = [  # (kernel-name regex, models): families whose kernels share one emitted form
    (re.compile(r"^g_gemm_\w+_m256(_\w+)?$"), [("gemm_x_carry", x_carry_claims, x_carry)]),
]


def check(cand, mut, opts=None):
    """-> (model name, summary); raises OutOfRange"""
    tc, tm = text(cand), text(mut)
    name = changed_kernel(tc, tm)
    kc = kernel(tc, name).group(0).split("\n")
    models = MODELS.get(name, []) + [m for pat, ms in MODEL_PATTERNS if pat.match(name) for m in ms]
    claim = [(mn, fn) for mn, cl, fn in models if cl(kc)]
    if len(claim) != 1:
        bad(f"{name}: {'no model' if not claim else 'more than one model (' + ', '.join(c[0] for c in claim) + ')'} recognises the "
            f"candidate's kernel: a mutant of it cannot be range-checked (add a model before running it on the GPU)")
    return claim[0][0], claim[0][1](tc, tm, dict(opts or {}, kernel=name))


def main(argv):
    args, seed = [], []
    it = iter(argv)
    for a in it:
        if a == "--seed-extra":
            seed.append(next(it, ""))
        elif a.startswith("-"):
            print(__doc__.split("\n\n")[1]); return 2
        else:
            args.append(a)
    if len(args) != 2:
        print(__doc__.split("\n\n")[1]); return 2
    try:
        model, msg = check(args[0], args[1], {"seed_extra": seed})
    except OutOfRange as e:
        print(f"OUT-OF-RANGE: {e}")
        return 1
    except OSError as e:
        print(f"mutant_range: cannot read: {e}")
        return 2
    print(f"IN-RANGE ({model}): {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
