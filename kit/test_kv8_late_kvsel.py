#!/usr/bin/env python3
"""kv8_late FLASH2_KV8_KVSEL=0 (HRX-like E629): the KV8 prefill flash2 hot loop stores K(kt) / V(kt) to LDS without the key_valid
select, and nothing else changes.
Fixture: fixtures/kv8_late_flash2_in.loom, kv8_late.apply's input (g_attention_flash2 and g_attention_flash2_partial) captured from a
qwen38-27b kit-recipe build at kit e02fbf8 (a sitecustomize wrapper around kv8_late.apply; the build's program was byte-identical to
an unwrapped one). Recurrences it guards: the select dropped where a key can be invalid: the peeled last tile (its keys past pos_last
read stale or poisoned slots: the stale_kv kernel tests' NaN), the split-K partial kernel (key_valid bounded by %pos_hi, not the
%pos_last its tiles are counted from), or a kernel whose tile bounds no longer prove every hot-loop key <= pos_last (each line of
the argument is an anchor: a changed one must stop the build, not be rewritten); the switch unset or '1' changing any byte.
usage: python3 test_kv8_late_kvsel.py   (exit 1 on a failure)"""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FIX = open(os.path.join(HERE, "fixtures", "kv8_late_flash2_in.loom")).read()
KERNEL = re.compile(r'^kernel\.def (?:target\(@\w+\) )?export\("(\w+)"\).*?\n\} launch\(.*?\n\}\n', re.S | re.M)
fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def run(text, kvsel=None):   # a fresh interpreter per call: apply() reads the switch from the environment
    env = {k: v for k, v in os.environ.items() if k != "FLASH2_KV8_KVSEL"}
    if kvsel is not None:
        env["FLASH2_KV8_KVSEL"] = kvsel
    code = "import sys; sys.path.insert(0, sys.argv[1]); import kv8_late; sys.stdout.write(kv8_late.apply(sys.stdin.read()))"
    r = subprocess.run([sys.executable, "-c", code, HERE], input=text, capture_output=True, text=True, env=env)
    return r.returncode, r.stdout, r.stderr


def kernels(text):
    return {m.group(1): m.group(0) for m in KERNEL.finditer(text)}


def hot(body):
    L = body.split("\n")
    h = next(i for i, ln in enumerate(L) if "= scf.for %kt = [%c0 to %kt_hot step %c1](" in ln)
    e = next(i for i in range(h + 1, len(L)) if L[i].startswith("  }"))
    return L[:h], L[h:e + 1], L[e + 1:]


rc, base, err = run(FIX)
check(rc == 0, f"unset: kv8_late runs on the fixture ({err.strip()[-120:]})")
k0 = kernels(base)
check(set(k0) == {"g_attention_flash2", "g_attention_flash2_partial"}, f"fixture holds the two prefill flash kernels ({sorted(k0)})")
rc, one, _ = run(FIX, "1")
check(rc == 0 and one == base, "FLASH2_KV8_KVSEL=1: text identical to unset")

rc, out, err = run(FIX, "0")
check(rc == 0, f"FLASH2_KV8_KVSEL=0 runs ({err.strip()[-120:]})")
check("key_valid selects dropped in the hot loop of g_attention_flash2" in err and "partial" not in err.split("dropped")[-1],
      "the build log names the rewritten kernel, flash2 only")
k1 = kernels(out)
check(k1.get("g_attention_flash2_partial") == k0["g_attention_flash2_partial"], "partial kernel byte-identical (bound %pos_hi)")
a, b = k0["g_attention_flash2"], k1.get("g_attention_flash2", "")
pre0, loop0, post0 = hot(a); pre1, loop1, post1 = hot(b)
check(pre0 == pre1 and post0 == post1, "flash2: every line outside the hot loop unchanged (the peeled tile keeps its selects)")
check(sum("scf.select %key_valid_pt" in ln for ln in post1) == 2, "flash2: the peeled tile's two key_valid_pt selects present")
want = [ln for ln in loop0 if ln.strip() not in ("%pfk_s = scf.select %key_valid, %pfk_dq, %kz : vector<32xf16>",
                                                  "%pfv_s = scf.select %key_valid, %vh_v, %kz : vector<32xf16>")]
want = [re.sub(r"%pfk_s\b", "%pfk_dq", re.sub(r"%pfv_s\b", "%vh_v", ln)) for ln in want]
check(len(loop1) == len(loop0) - 2 and loop1 == want,
      "flash2 hot loop: exactly the two selects gone, their uses renamed to the selected operand, nothing else")
check(not any("scf.select %key_valid," in ln for ln in loop1), "flash2 hot loop: no key_valid select left")
check(any(ln.strip() == "vector.store %pfk_dq, %k_view[%st_key, %st_dim] : vector<32xf16>, view<32x264xf16>" for ln in loop1),
      "flash2 hot loop: K stores the dequantized tile directly")

for bad in ("2", "", "off"):
    rc, _, err = run(FIX, bad)
    check(rc != 0 and "FLASH2_KV8_KVSEL=" in err, f"FLASH2_KV8_KVSEL={bad!r} refused")

only_partial = FIX.replace(KERNEL.search(FIX).group(0), "", 1)
assert "export(\"g_attention_flash2\")" not in only_partial
rc, _, err = run(only_partial, "0")
check(rc != 0 and "no g_attention_flash2" in err, "KVSEL=0 without g_attention_flash2: refused")

# each line of the exactness argument, mutated in g_attention_flash2 only, must stop the pass (fail closed), and with the switch
# unset the same mutated text must still go through kv8_late (the refusal is the KVSEL guard's, not another anchor's)
f2 = KERNEL.search(FIX).group(0)
MUT = [("%key_valid = index.cmp ule, %key_pos, %pos_last : index", "%key_valid = index.cmp ule, %key_pos, %pos_hi : index"),
       ("%ckt_less = index.constant 31 : index", "%ckt_less = index.constant 32 : index"),
       ("%ckt = index.constant 32 : index", "%ckt = index.constant 16 : index"),
       ("%key_span = index.sub %pos_last, %key_low : index", "%key_span = index.sub %pos_hi, %key_low : index"),
       ("%key_count_value = index.add %key_span, %c1 : index", "%key_count_value = index.add %key_span, %c2 : index"),
       ("%key_tiles = index.div %key_tiles_round, %ckt : index", "%key_tiles = index.div %key_tiles_round, %c16 : index"),
       ("%kt_hot = index.sub %key_tiles, %c1 : index", "%kt_hot = index.add %key_tiles, %c0 : index"),
       ("%st_key = index.rem %workitem, %c32 : index", "%st_key = index.rem %workitem, %c64 : index"),
       ("%key_pos = index.add %tile_first, %st_key : index", "%key_pos = index.add %tile_first, %st_dim : index"),
       ("%key_tiles_round = index.add %key_count, %ckt_less : index", "%key_tiles_round = index.add %key_count, %ckt : index"),
       ("%tile_first = index.madd %kt, %ckt, %key_low : index", "%tile_first = index.madd %kt, %c64, %key_low : index"),
       ("scf.for %kt = [%c0 to %kt_hot step %c1](", "scf.for %kt = [%c0 to %key_tiles step %c1](")]
for old, new in MUT:
    n = sum(old in ln for ln in f2.split("\n"))
    if n != 1:
        check(False, f"mutant anchor {old!r} found {n} times in the fixture's flash2")
        continue
    m = FIX.replace(f2, f2.replace(old, new, 1), 1)
    rc, _, err = run(m, "0")
    rcu, _, _ = run(m)
    check(rc != 0 and "kv8_late: g_attention_flash2:" in err and rcu == 0, f"guard mutant refused (unset still builds): {new[:70]}")

# the bound lines must be the hot loop's own: key_valid computed above the loop (a generator that hoists it) is refused
kv = "  %key_valid = index.cmp ule, %key_pos, %pos_last : index\n"
assert f2.count(kv) == 1
hdr = next(ln for ln in f2.split("\n") if "= scf.for %kt = [%c0 to %kt_hot step %c1](" in ln) + "\n"
moved = f2.replace(kv, "", 1).replace(hdr, kv + hdr, 1)
rc, _, err = run(FIX.replace(f2, moved, 1), "0")
check(rc != 0 and "is not in the hot loop" in err, "key_valid outside the hot loop: refused")

sys.exit(1 if fails else 0)
