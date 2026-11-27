"""KV8 prefill flash2: keep the K/V loads in flight (HRX-like LEDGER E109/E110).

Runs on the generated program after gen_llm.kv8_readers when KV8=1 and FLASH2_PF11=1, on every gfx11 prefill flash kernel
whose loop carries the next tile's K (FLASH2_PF11's prefetch_split: g_attention_flash2, g_attention_flash2_partial). Two
moves (the switch census 11-25 folded FLASH2_KV8_KCARRY=1 and FLASH2_KV8_VLATE=2 into KV8: set in every KV8 package since
HRX-like E170):

K carry  the loop carries K(kt+1) as its raw codes + f32 scale instead of the dequantized f16 vector, and the
    dequant runs at the top of the next tile, where its K store consumes it. With the dequantized carry, the dequant must
    finish inside the iteration that issues the loads and Loom places it right after them: K(kt+1)'s codes and scale were
    waited 2-26 instructions after issue (f16: ~355), the whole prefetch lost. Same arithmetic, moved: exact.
V late   V(kt)'s dequant moves to its use (the V^T staging after the S MMAs) and is kept after the S MMAs by
    `scf.schedule.fence` (the SDK's documented issue-order boundary: loom/docs/src/guide/functions-and-control.md,
    workflows/tune-loop-schedules.md; no instruction, no memory wait). Without it Loom hoists the moved dequant back above
    barrier 1 (E110: source order is not kept), so the V loads are waited before the S MMAs (HRX-like E144; it replaced a
    data-dependency pin on an S element, E123, ROCm/hrx-system#3491/#3500).

FLASH2_KV8_KVSEL=0  (HRX-like E629; A/B switch, off by default: '1' or unset returns the text unchanged) the hot loop stores
    K(kt) and V(kt) to LDS without `scf.select %key_valid`. Exact: the hot loop runs kt < kt_hot = key_tiles - 1 with
    key_tiles = (key_count + 31) / 32 and key_count = pos_last - key_low + 1, so its largest key_pos = key_low + 32 kt + st_key
    (st_key = workitem % 32) is key_low + 32 (key_tiles - 1) - 1 <= key_low + key_count - 2 < pos_last: key_valid is true on
    every hot-loop lane and the select returns its first operand. The peeled last tile (_pt) keeps its selects (its keys past
    pos_last read stale or poisoned slots: the stale_kv kernel tests). g_attention_flash2 only (F16O_O's _f16o copy is made
    from it afterwards): the split-K partial kernel bounds key_valid by %pos_hi (the live verify tokens), not by the %pos_last
    its tiles are counted from. Every line of that argument is an anchor (KVSEL_GUARD): a kernel whose bounds differ stops the
    build. Static (HRX-like W/static-1126/f16a/kv8probe): flash2_f16o hot loop 619 -> 583 VALU per wave-tile, prefetch kept.

Every anchor must match exactly once per kernel and at least one kernel must match, or the build stops (a regex pass
that silently skips a new shape is a contract break: AGENTS.md section 4)."""
import os
import re
import sys

# kernel -> (loop result suffix of the carried K/O, the variants of the V staging / K select: "" = the loop body, "_pt" = the
# peeled last tile)
KERNELS = {"g_attention_flash2": ("_hot", ("", "_pt")), "g_attention_flash2_partial": ("_hot", ("", "_pt"))}


def _one(lines, pred, what, name):
    hits = [i for i, ln in enumerate(lines) if pred(ln)]
    if len(hits) != 1:
        sys.exit(f"kv8_late: {name}: expected one {what}, found {len(hits)}")
    return hits[0]


def _vlate(L, name, variants=("", "_pt")):
    for X in variants:
        names = [f"%vh_v{X}_k8f = ", f"%vh_v{X}_k8sh = ", f"%vh_v{X}_k8ss = ", f"%vh_v{X} = vector.mulf"]
        idx = [_one(L, lambda ln, n=n: ln.strip().startswith(n), n, name) for n in names]
        ind = re.match(r"\s*", L[idx[0]]).group(0)
        moved = [L[i] for i in idx]
        for i in sorted(idx, reverse=True):
            del L[i]
        sel = _one(L, lambda ln: ln.strip().startswith(f"%pfv_s{X} = scf.select"), f"%pfv_s{X} select", name)
        _one(L, lambda ln: ln.strip().startswith(f"%s1_7{X} = vector.mma"), f"%s1_7{X}", name)
        L[sel:sel] = [f"{ind}scf.schedule.fence"] + moved


def _kcarry(L, name, res="_hot", variants=("", "_pt")):
    h = _one(L, lambda ln: f", %pfk_f{res}, %pfo_f{res} = scf.for %kt" in ln, "carry loop header", name)
    ln = L[h]
    for a, b in ((f", %pfk_f{res}, %pfo_f{res} =", f", %pfk_f{res}, %pfks_f{res}, %pfo_f{res} ="),
                 ("%pfk = %kh_p0 : vector<32xf16>", "%pfk = %kh_p0_k8q : vector<32xi8>, %pfks = %kh_p0_k8s : f32")):
        if ln.count(a) != 1:
            sys.exit(f"kv8_late: {name}: loop header lacks {a!r}")
        ln = ln.replace(a, b)
    tail = "vector<32xf16>, offset) {"
    if not ln.rstrip().endswith(tail):
        sys.exit(f"kv8_late: {name}: loop header result types end {ln.rstrip()[-60:]!r}")
    L[h] = ln[:ln.rstrip().rindex(tail)] + "vector<32xi8>, f32, offset) {"
    y = _one(L, lambda ln: ln.strip().startswith("scf.yield %m_new, %l_new,") and "%kh_n, %k_offset_n :" in ln, "carry yield", name)
    ln = L[y].replace("%kh_n, %k_offset_n :", "%kh_n_k8q, %kh_n_k8s, %k_offset_n :")
    if not ln.rstrip().endswith("vector<32xf16>, offset"):
        sys.exit(f"kv8_late: {name}: yield types end {ln.rstrip()[-60:]!r}")
    L[y] = ln[:ln.rstrip().rindex("vector<32xf16>, offset")] + "vector<32xi8>, f32, offset"
    sels = {"": ("%pfk_s = scf.select %key_valid, %pfk,", "%pfk", "%pfks", "%pfk_dq", "kc"),
            "_pt": (f"%pfk_s_pt = scf.select %key_valid_pt, %pfk_f{res},", f"%pfk_f{res}", f"%pfks_f{res}", "%pfk_dq_pt", "kcp")}
    for sel, q, sc, out, t in (sels[X] for X in variants):
        i = _one(L, lambda ln, sel=sel: ln.strip().startswith(sel), sel, name)
        ind = re.match(r"\s*", L[i]).group(0)
        L[i] = L[i].replace(f", {q},", f", {out},", 1)
        L[i:i] = [f"{ind}%{t}_f = vector.sitofp {q} : vector<32xi8> to vector<32xf16>",
                  f"{ind}%{t}_sh = scalar.fptrunc {sc} : f32 to f16",
                  f"{ind}%{t}_ss = vector.splat %{t}_sh : vector<32xf16>",
                  f"{ind}{out} = vector.mulf %{t}_f, %{t}_ss : vector<32xf16>"]


# FLASH2_KV8_KVSEL=0: the exactness argument, line for line (see the module doc); the kernels it may rewrite
KVSEL_KERNELS = ("g_attention_flash2",)   # not _partial: its key_valid compares against %pos_hi
KVSEL_GUARD = ("%ckt_less = index.constant 31 : index",
               "%ckt = index.constant 32 : index",
               "%key_span = index.sub %pos_last, %key_low : index",
               "%key_count_value = index.add %key_span, %c1 : index",
               "%key_tiles_round = index.add %key_count, %ckt_less : index",
               "%key_tiles = index.div %key_tiles_round, %ckt : index",
               "%kt_hot = index.sub %key_tiles, %c1 : index",
               "%st_key = index.rem %workitem, %c32 : index",
               "%tile_first = index.madd %kt, %ckt, %key_low : index",
               "%key_pos = index.add %tile_first, %st_key : index",
               "%key_valid = index.cmp ule, %key_pos, %pos_last : index")
KVSEL_SELECTS = (("%pfk_s = scf.select %key_valid, %pfk_dq, %kz : vector<32xf16>", "%pfk_dq", "%pfk_s"),
                 ("%pfv_s = scf.select %key_valid, %vh_v, %kz : vector<32xf16>", "%vh_v", "%pfv_s"))


def _kvsel(L, name):
    for g in KVSEL_GUARD:
        _one(L, lambda ln, g=g: ln.strip() == g, g, name)
    h = _one(L, lambda ln: "= scf.for %kt = [%c0 to %kt_hot step %c1](" in ln, "hot loop over [0, kt_hot)", name)
    end = next((i for i in range(h + 1, len(L)) if L[i].startswith("  }")), len(L))
    for what in ("%tile_first = ", "%key_pos = ", "%key_valid = "):   # the bound lines must be the hot loop's own
        if not h < _one(L, lambda ln, w=what: ln.strip().startswith(w), what, name) < end:
            sys.exit(f"kv8_late: {name}: {what.strip()} is not in the hot loop")
    for sel, src, use in KVSEL_SELECTS:   # SSA: a value defined in the loop body is used only there
        del L[_one(L, lambda ln, sel=sel: ln.strip() == sel, sel, name)]
        for j in range(h, len(L)):
            L[j] = re.sub(re.escape(use) + r"\b", src, L[j])


def apply(text):
    kvsel = os.environ.get("FLASH2_KV8_KVSEL", "1")
    if kvsel not in ("0", "1"):
        sys.exit(f"kv8_late: FLASH2_KV8_KVSEL={kvsel!r} (0 drops the hot loop's key_valid selects, 1 or unset keeps them)")
    done, sel = [], []
    for name, (res, variants) in KERNELS.items():
        m = re.search(r'^kernel\.def (?:target\(@rdna3\) )?export\("' + name + r'"\).*?\n\} launch\(.*?\n\}\n', text, re.S | re.M)
        if not m:
            continue
        L = m.group(0).split("\n")
        _vlate(L, name, variants=variants)
        _kcarry(L, name, res, variants)
        if kvsel == "0" and name in KVSEL_KERNELS:
            _kvsel(L, name)
            sel.append(name)
        text = text.replace(m.group(0), "\n".join(L), 1)
        done.append(name)
    if not done:
        sys.exit("kv8_late: KV8 with FLASH2_PF11 but no prefill flash kernel found")
    if kvsel == "0" and not sel:
        sys.exit("kv8_late: FLASH2_KV8_KVSEL=0 but no g_attention_flash2 to rewrite")
    print(f"KV8 late: kcarry vlate-fence on {', '.join(done)}" + (f"; key_valid selects dropped in the hot loop of {', '.join(sel)}" if sel else ""), file=sys.stderr)
    return text
