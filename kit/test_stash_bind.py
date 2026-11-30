"""Tests of kit/stash_bind.py, the build-time check that DRAFT_REJECT's q writer (@llm_dflash_propose's g_dfl_chain) and reader
(@llm_verify's g_head_select_rs) bind one allocation. Recurrence each case prevents (HRX-like E872): pkg-d29r's chain stored q in
the drafter cache (execute_4's %draft_cache) while its verifier read the target arena (execute_7's %state); every kernel test passed
one array to both kernels, the served acceptance rose to 0.52-0.60 against ~0.41 and nothing failed.
- d29r_red: pkg-d29r's program with its own operands (%arena) resolves to two allocations: red (the shipped defect).
- d29r_default_red: pkg-d29r under the fixed spec (%stash) resolves nothing: red, unresolved (a renamed operand is not a pass).
- fixed_green: the fixed package (PKG_FIXED, default W/pkg-bad2r) resolves both to @epoch %committed.
- mutants on a copy of the fixed program, each must red: propose bound to %results instead of %committed (a cross-binding the
  kernels cannot see); the verifier head passed a local buffer as the stash (unresolved, not a guess); propose submitted without the
  stash (arity: the operand falls among the stage's parameter roots).
usage: python3 test_stash_bind.py   (WORK or PKG_D29R / PKG_FIXED; exit 1 on a failure)"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sampling  # noqa: E402
import stash_bind  # noqa: E402
from test_draft_couple import W  # noqa: E402  the work dir (WORK or the machine env's WORK=)

D29R = os.environ.get("PKG_D29R", f"{W}/pkg-d29r")
FIXED = os.environ.get("PKG_FIXED", f"{W}/pkg-bad2r")
OLD = (("llm_dflash_propose", "g_dfl_chain", "%arena", "%pstage"), ("llm_verify", "g_head_select_rs", "%arena", "%vstage"))
NEW = (sampling.STASH["writer"], sampling.STASH["reader"])
FAILS = []


def check(name, ok, detail):
    print(("ok   " if ok else "FAIL ") + name + ": " + detail)
    if not ok:
        FAILS.append(name)


def mutant(name, f, a, b):
    """the fixed program with A replaced by B (exactly once) in file F; the check must red."""
    with tempfile.TemporaryDirectory() as d:
        prog = os.path.join(d, "program")
        os.mkdir(prog)
        for x in ("llm.loom", "prepare.loom", "control.loom"):
            shutil.copy(os.path.join(FIXED, "program", x), prog)
        p = os.path.join(prog, f)
        t = open(p).read()
        assert t.count(a) == 1, f"mutant anchor found {t.count(a)} times in {f}: {a!r}"
        open(p, "w").write(t.replace(a, b))
        ok, msg = stash_bind.check(prog, *NEW)
    check("mutant " + name, not ok, ("RED (caught) " if not ok else "GREEN: NOT CAUGHT ") + msg)


def main():
    ok, msg = stash_bind.check(os.path.join(D29R, "program"), *OLD)
    check("d29r_red", not ok and "DIFFERENT" in msg and "%draft_cache" in msg and "%state" in msg, msg)
    ok, msg = stash_bind.check(os.path.join(D29R, "program"), *NEW)
    check("d29r_default_red", not ok and "UNRESOLVED" in msg, msg)
    ok, msg = stash_bind.check(os.path.join(FIXED, "program"), *NEW)
    check("fixed_green", ok and "@epoch %committed" in msg, msg)
    prop5 = ("    %proposal = func.call @execute_5(%pstage, %metadata, %tokens, %draft_origins, %draft_cache, %committed) : "
             "(i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)")
    mutant("propose binds %results", "control.loom", prop5, prop5.replace("%draft_cache, %committed)", "%draft_cache, %results)"))
    mutant("propose without the stash (execute_4)", "control.loom", prop5,
           "    %proposal = func.call @execute_4(%pstage, %metadata, %tokens, %draft_origins, %draft_cache) : "
           "(i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)")
    mutant("verify head reads a local buffer", "llm.loom", "%predictions, %metadata, %tokens, %committed) : [index]",
           "%predictions, %metadata, %tokens, %replay) : [index]")
    print(f"\n{len(FAILS)} failure(s)" + (f": {FAILS}" if FAILS else ""))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
