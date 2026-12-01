#!/usr/bin/env python3
"""Static tests of flash2_n.apply (FLASH2_N, HRX-like E859 option N, c41) on a served program's text (live pkg-bad2r's program/llm.loom).
Recurrence each case guards:
  off     the switch-off build is not live's program (every A/B against live then compares two changes);
  scope   the rewrite reaching a kernel it was not argued for: the peeled last tile (its causal diagonal and stale tail past pos_last:
          the stale_kv tests' NaN), the partial kernels (dead columns, unaligned heads), the rdna4 twins;
  nomask  a hot-loop mask left behind (no saving) or a use not renamed (a dangling value: loom-compile error late in a build);
  stage8  a barrier inside the guard (waves 8-11 skip it: a hang on the GPU), a guarded value used after the guard, the carried K
          scale's conversion inside the guard (E520: its first use waited vmcnt(0) and retired V(kt)'s loads), V(kt)'s loads below it;
  facts   a generator change that breaks the exactness argument (32-key tiles, the 16-aligned key_low, the pos0 bound that makes the
          window term true, the listing's alignment test) while the pass keeps dropping masks: the build must stop instead;
  forms   a second application, an unknown switch value, S5's V staging (E985), or the two copies' hot loops diverging: stop, not a
          partial rewrite.
usage: python3 test_flash2_n.py PROGRAM.loom   (exit 1 on a failure)"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flash2_n  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def run(text, value):
    """flash2_n.apply under FLASH2_N=VALUE: (text, None) or (None, the stop message)"""
    old = os.environ.get("FLASH2_N")
    os.environ["FLASH2_N"] = value
    try:
        return flash2_n.apply(text), None
    except SystemExit as e:
        return None, str(e)
    finally:
        if old is None:
            os.environ.pop("FLASH2_N", None)
        else:
            os.environ["FLASH2_N"] = old


def kernels(text):
    return {m.group(1): m.group(0) for m in re.finditer(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("(\w+)"\).*?^\}\n', text)}


def hot_pt(k):
    L = k.split("\n")
    h = next(i for i, ln in enumerate(L) if flash2_n.HOT_HEAD in ln)
    e = L.index(flash2_n.HOT_END)
    return L[h:e], L[e:]


def guard_spans(lines):
    """[(open, close)] of every `scf.if %st_live {` block (close = its matching brace line)"""
    out = []
    for i, ln in enumerate(lines):
        if ln.strip() == "scf.if %st_live {":
            ind = len(ln) - len(ln.lstrip())
            j = next(j for j in range(i + 1, len(lines)) if lines[j] == " " * ind + "}")
            out.append((i, j))
    return out


def main():
    base = open(sys.argv[1]).read()
    K0 = kernels(base)
    # off
    for v in ("", "0"):
        out, err = run(base, v)
        check(out == base, f"off: FLASH2_N={v!r} returns the text unchanged")
    # on: scope
    out1, err = run(base, "1")
    check(out1 is not None, f"FLASH2_N=1 applies to the served program ({err})")
    if out1 is None:
        return
    K1 = kernels(out1)
    changed = sorted(n for n in K0 if K0[n] != K1.get(n))
    check(changed == sorted(flash2_n.KERNELS), f"scope: exactly {flash2_n.KERNELS} change ({changed})")
    check(set(K0) == set(K1), "scope: no kernel added or removed")
    rest0 = base
    rest1 = out1
    for n in flash2_n.KERNELS:
        rest0, rest1 = rest0.replace(K0[n], ""), rest1.replace(K1[n], "")
    check(rest0 == rest1, "scope: the program outside the two kernels is byte-identical")
    for n in flash2_n.KERNELS:
        h0, p0 = hot_pt(K0[n])
        h1, p1 = hot_pt(K1[n])
        pre0, pre1 = K0[n].split(flash2_n.HOT_HEAD)[0], K1[n].split(flash2_n.HOT_HEAD)[0]
        check(pre0 == pre1 and p0 == p1, f"scope {n}: prologue and peeled last tile unchanged (only the hot loop)")
        sel0 = [ln for ln in h0 if re.search(r"= vector\.select %valid[01],", ln)]
        sel1 = [ln for ln in h1 if re.search(r"= vector\.select %valid[01],", ln)]
        check(len(sel0) == 4 and not sel1, f"nomask {n}: the 4 hot-loop mask selects go ({len(sel0)} -> {len(sel1)})")
        check(not any(re.search(r"%(masked[01]|p[01])\b", ln) for ln in h1), f"nomask {n}: no hot-loop use of %masked<i> / %p<i> left")
        check(sum(bool(re.search(r"= vector\.select %valid[01]_pt,", ln)) for ln in p1) == 4, f"nomask {n}: the peeled tile keeps its 4 mask selects")
        g = guard_spans(h1)
        check(len(g) == 2, f"stage8 {n}: two st_live guards in the hot loop ({len(g)})")
        if len(g) != 2:
            continue
        inside = [ln for a, b in g for ln in h1[a + 1:b]]
        check(not any("kernel.barrier" in ln for ln in inside), f"stage8 {n}: no barrier inside a guard (waves 8-11 would skip it)")
        check(sum("vector.store %pfk_s, %k_view" in ln for ln in inside) == 1 and sum("view.store %vj, %vt_view" in ln for ln in inside) == 1,
              f"stage8 {n}: the K store and the V^T stores are inside the guards")
        check(not any(re.search(r"\b(vector|view)\.load\b", ln) for ln in inside), f"stage8 {n}: no load inside a guard (E55: a wait at the rejoin)")
        ksh = [i for i, ln in enumerate(h1) if ln.strip().startswith("%kc_sh = scalar.fptrunc %pfks")]
        vl = [i for i, ln in enumerate(h1) if re.match(r"  %vh_v_k8(q = vector|s = view)\.load", ln)]
        check(len(ksh) == 1 and len(vl) == 2 and ksh[0] < min(vl) and max(vl) < g[0][0],
              f"stage8 {n}: K scale converted outside the guard, before V(kt)'s loads, both above the K guard (E520)")
        defs = {m.group(1) for ln in inside for m in [re.match(r"\s*(%\w+) = ", ln)] if m}
        outside = [ln for i, ln in enumerate(h1) if not any(a <= i <= b for a, b in g)] + p1
        check(not [d for d in defs if any(re.search(re.escape(d) + r"\b", ln) for ln in outside)], f"stage8 {n}: no guarded value used outside")
    for n in K0:
        if n not in flash2_n.KERNELS and ("flash2" in n):
            check(K0[n] == K1[n], f"scope: {n} unchanged")
    # gen_llm's own final text has no target clause on the gfx11 kernels (build.py writes it): the same rewrite there (c41 build 1
    # stopped on 'FLASH2_N: 0 gfx11 kernels named g_attention_flash2' with a package-text-only regex)
    tl = lambda s: s.replace('kernel.def target(@rdna3) export("g_attention_flash2', 'kernel.def export("g_attention_flash2')
    u, err = run(tl(base), "1")
    check(u is not None and u == tl(out1), f"forms: the target-less gen_llm text gets the same rewrite ({err})")
    # parts compose: nomask then stage8 == 1
    a, _ = run(base, "nomask")
    b, _ = run(a, "stage8") if a else (None, None)
    check(b == out1, "forms: FLASH2_N=nomask then stage8 == FLASH2_N=1")
    # forms
    _, err = run(out1, "1")
    check(err is not None, f"forms: a second application stops ({err})")
    _, err = run(base, "2")
    check(err is not None and "0, 1, nomask or stage8" in err, f"forms: an unknown value stops ({err})")
    f16o = K0["g_attention_flash2_f16o"]
    t = base.replace(f16o, f16o.replace("    %lmax0 = vector.reduce<maxnumf> %masked0, %neg_big", "    %lmax0 = vector.reduce<maxnumf> %masked0 , %neg_big", 1))
    _, err = run(t, "1")
    check(err is not None, f"forms: the two copies' hot loops differ -> stop ({err})")
    s5 = base.replace("  %vh_v = vector.mulf %vh_v_k8f, %vh_v_k8ss : vector<32xf16>\n", "  %vh_v = vector.fmaf %vh_v_k8f, %vh_v_k8ss, %kz : vector<32xf16>\n")
    check(run(s5, "stage8")[1] is not None and run(s5, "nomask")[1] is None, "forms: another V staging (S5-like) stops stage8, nomask still applies")
    # facts: each broken one stops nomask (and only nomask needs them)
    for old, new, what in (("  %ckt = index.constant 32 : index", "  %ckt = index.constant 64 : index", "64-key tiles"),
                           ("  %key_low = index.mul %key_low_page, %c16 : index", "  %key_low = index.add %key_low_raw, %c0 : index", "unaligned key_low"),
                           ("  %pos0_bound = scalar.assume %pos0_32 [range(%pos0_32, 0, 262128)] : i32", "  %pos0_bound = scalar.assume %pos0_32 [range(%pos0_32, 0, 524272)] : i32", "pos0 past the window"),
                           ("  %cwin_i32 = scalar.constant 262143 : i32", "  %cwin_i32 = scalar.constant 4095 : i32", "a 4096 window"),
                           ("  %kt_hot = index.sub %key_tiles, %c1 : index", "  %kt_hot = index.sub %key_tiles, %c0 : index", "hot loop over every tile")):
        assert base.count(old) >= 2, (what, base.count(old))
        t = base.replace(old, new)
        _, err = run(t, "nomask")
        check(err is not None, f"facts: {what} stops nomask ({err})")
    t = base.replace("  %aligned = scalar.cmpi eq, %skew, %c0_i32 : i32", "  %aligned = scalar.cmpi sge, %skew, %c0_i32 : i32")
    assert t != base
    _, err = run(t, "nomask")
    check(err is not None and "g_tile_starts" in err, f"facts: a listing that admits unaligned tiles stops nomask ({err})")
    _, err = run(t, "stage8")
    check(err is None, "facts: stage8 does not depend on the listing")
    print(f"{'all passed' if not fails else str(len(fails)) + ' FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
