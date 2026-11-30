#!/usr/bin/env python3
"""flash2_peel.hot_key_fact (HRX-like E845 / E856; it retired kv8_late's FLASH2_KV8_KVSEL=0 text pass): with the kit recipe
(FLASH2_PF11=1, gfx11) g_attention_flash2's hot loop states its key bound as one `index.assume %key_pos [range(%key_pos, %key_low,
%pos_last)]` that its key_valid compare reads, and no other copy carries it.
Recurrences it guards: the fact reaching the peeled last tile (its keys run past pos_last: Loom would fold the select that zeroes
them, so stale or poisoned K/V slots enter the softmax: the stale_kv kernel tests' NaN, GPU only) or the split-K partial / vsplit
kernels (their key_valid is bounded by %pos_hi, not by the %pos_last the fact names); the fact silently dropped from the hot loop
(the selects come back: +32 v_cndmask in flash2_f16o's hot loop, E845 kvsel1).
usage: python3 test_flash2_hot_fact.py [KIT]   (KIT's kit.env recipe, default qwen38-27b; exit 1 on a failure)"""
import json, os, re, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_flash2_sxh import GEOMS, KERNEL, gen, recipe  # noqa: E402

FACT = "%key_pos_a = index.assume %key_pos [range(%key_pos, %key_low, %pos_last)] : index"
HOTCMP = "%key_valid = index.cmp ule, %key_pos_a, %pos_last : index"
fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def kernels(text):
    return {m.group(1): m.group(0) for m in KERNEL.finditer(text)}


def split_hot(body):
    L = body.split("\n")
    h = [i for i, ln in enumerate(L) if "= scf.for %kt = [%c0 to %kt_hot step %c1](" in ln]
    assert len(h) == 1, f"hot loops: {len(h)}"
    e = next(i for i in range(h[0] + 1, len(L)) if L[i].startswith("  }"))
    return L[h[0]:e + 1], L[:h[0]] + L[e + 1:]


def facts(lines):
    return [ln.strip() for ln in lines if "index.assume %key_pos" in ln and "%pos_last" in ln]


def main():
    kit = sys.argv[1] if len(sys.argv) > 1 else "qwen38-27b"
    base = recipe(kit)
    check(base.get("FLASH2_PF11") == "1", f"{kit}'s recipe sets FLASH2_PF11=1 (the fact's scope)")
    with tempfile.TemporaryDirectory() as tmp:
        for g in GEOMS:
            cfg = os.path.join(tmp, "cfg.json")
            json.dump(g, open(cfg, "w"))
            tag = f"kvh{g['kv_heads']}/h{g['heads']}"
            if g["heads"] // g["kv_heads"] != 6:   # FLASH2_HEADPACK (vsplit) serves 6 query heads per KV head only (as test_flash2_sxh)
                base = {k: v for k, v in base.items() if k != "FLASH2_HEADPACK"}
            r, text = gen(tmp, cfg, base, False)
            check(r.returncode == 0, f"{tag}: gen_flash2s runs ({r.stderr.strip()[-200:]})")
            ks = kernels(text)
            f2 = ks.get("g_attention_flash2", "")
            check(bool(f2) and "g_attention_flash2_partial" in ks, f"{tag}: flash2 and its partial kernel generated")
            if not f2:
                continue
            hot, rest = split_hot(f2)
            check(facts(hot) == [FACT], f"{tag}: flash2 hot loop holds exactly the one fact ({facts(hot)})")
            check(sum(ln.strip() == HOTCMP for ln in hot) == 1, f"{tag}: the hot loop's key_valid reads the refined %key_pos_a")
            check(not any("%key_pos_a" in ln for ln in rest) and not facts(rest),
                  f"{tag}: nothing outside the hot loop (the peeled last tile) carries the fact")
            check(any(ln.strip() == "%key_valid_pt = index.cmp ule, %key_pos_pt, %pos_last : index" for ln in rest),
                  f"{tag}: the peeled tile compares its own unrefined key position")
            check(not facts(ks["g_attention_flash2_partial"].split("\n")), f"{tag}: the partial kernel (bound %pos_hi) has no fact")
            r, vs = gen(tmp, cfg, base, True)
            check(r.returncode == 0 and "index.assume %key_pos [range(%key_pos, %key_low" not in vs,
                  f"{tag}: vsplit has no fact ({r.stderr.strip()[-160:]})")
            r, off = gen(tmp, cfg, {**base, "FLASH2_PF11": None}, False)
            check(r.returncode == 0 and FACT not in off, f"{tag}: FLASH2_PF11 unset: no fact (scope)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
