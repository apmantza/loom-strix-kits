"""Static tests of the drafting programs' GEMM threshold @llm.mm_from (gen_draft.small_gemm + build_draft.patch_prepare;
HRX-like static-1129/loom-audit W1: it replaced a regex that set %c5_mm in the warm program and skipped silently when the warm
program's shape moved). Recurrence each case prevents:
- program: every command small_gemm touches reads the threshold from config (one declaration); a command left on an
  `index.constant` threshold keeps the shared value whatever DRAFT_MM_FROM says (the old fail-open skip);
- prepare: every stage of every root that reads @llm.mm_from binds it exactly once (an unbound stage fails materialization
  when loom-serve loads the package: a GPU-time failure no build step saw), the catch-up (warm) stages to DRAFT_MM_FROM and
  every other stage (advance, verify, gated verify, propose) to SPEC_MM_FROM (warm bound to the shared value is the old skip);
- SPEC_EXACT (mm=None): prepare is byte-identical to the build without the threshold (a binding of an unread key is harmless
  to Loom but would change every SPEC_EXACT package).
usage: python3 test_draft_mm.py (exit 1 on a failure)."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "draft"))
import build_draft  # noqa: E402
import gen_draft  # noqa: E402

FAILS = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


T = "  %t = config.get @llm.tokens : index\n"
PROGRAM = (f"command.def public @llm_advance() launch() {{\n{T}  command.return\n}}\n"
           f"command.def public @llm_dflash_warm() launch() {{\n{T}  command.return\n}}\n")
out = gen_draft.small_gemm(PROGRAM)
check(out.count("config.decl @llm.mm_from :") == 1, "program: one @llm.mm_from declaration")
check(out.count("  %c5_mm = config.get @llm.mm_from : index\n") == 2, "program: both commands read the threshold from config")
check(not re.search(r"%c5_mm = index\.constant", out), "program: no constant threshold left")

TEMPLATE = open(os.path.join(HERE, "templates", "prepare.loom"), encoding="utf-8").read()
CFG = {"drafter": {"occ_min": 2}}   # the occupancy gate on: the gated verify stage exists
DRAFT = {"kind": "dflash", "depth": 7, "block_size": 16}
os.environ.pop("SPEC_OCC_MIN", None)
os.environ.pop("SPEC_CTX_MAX", None)


def bindings(text):
    """{stage variable: [bound value names]} for every func.call @stage( in prepare"""
    stages = re.findall(r"(?m)^ *(%\w+) = func\.call @stage\(", text)
    return {s: re.findall(rf"func\.call @config_i64\({re.escape(s)}, %mm_from_key, (%\w+)\)", text) for s in stages}


p = build_draft.patch_prepare(TEMPLATE, DRAFT, CFG, {"spec": 17, "warm": 5})
b = bindings(p)
check(set(b) == {"%stage", "%gvstage", "%pstage", "%vstage", "%wstage"}, f"prepare: the five stage kinds ({sorted(b)})")
check(all(len(v) == 1 for v in b.values()), f"prepare: each stage binds @llm.mm_from once ({b})")
check(b.get("%wstage") == ["%mm_warm"], "prepare: warm stages take DRAFT_MM_FROM")
check(all(v == ["%mm_spec"] for k, v in b.items() if k != "%wstage"), "prepare: every other stage takes SPEC_MM_FROM")
check("  %mm_spec = scalar.constant 17 : i64\n" in p and "  %mm_warm = scalar.constant 5 : i64\n" in p, "prepare: the values")
check(p.count('global.rodata.def @mm_from_key = bytes("' + build_draft.hx("llm.mm_from") + '")') == 1, "prepare: the key")

p0 = build_draft.patch_prepare(TEMPLATE, DRAFT, CFG)
check("mm_from" not in p0, "SPEC_EXACT: no @llm.mm_from in prepare")
strip = re.sub(r'(?m)^.*mm_(from_key|spec|warm)\b.*\n|^// "llm\.mm_from"\n', "", p)
check(strip.replace('\n\n\n// "draft"', '\n\n// "draft"') == p0, "SPEC_EXACT: prepare is the threshold build minus its lines")

print(f"{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
