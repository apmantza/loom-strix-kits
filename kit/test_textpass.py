"""Tests of kit/textpass.py, the fail-closed text rewrites of generated .loom (rules 4). Recurrence each case prevents: a rewrite
whose anchor moved builds a package without the rewrite and nothing stops (HRX-like static-1129/loom-audit W1: the warm program's
%c5_mm regex; W26: the flash2 partial / deep launch inserts matched zero launches silently), and a count that is too high (a
doubled scratch, two renamed copies) passes as well. The build-level proof (each live guard red on a changed input shape) is the
item-2 mutant run in the HRX-like work dir; these cases pin the helper's own contract.
usage: python3 test_textpass.py (exit 1 on a failure)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import textpass  # noqa: E402

FAILS = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def stops(f):
    """the message when F stops the build (SystemExit, the type build.py's subprocess sees as a failed generator), else None"""
    try:
        f()
    except SystemExit as e:
        return str(e)
    return None


T = "a x b x c\n"
check(textpass.sub(T, "x", "y", 2, "t") == "a y b y c\n", "sub: the stated count replaces every occurrence")
check("TEXT PASS t: 'x' matched 2x, want 1" in (stops(lambda: textpass.sub(T, "x", "y", 1, "t")) or ""), "sub: one more site than stated stops")
check("matched 0x, want 1" in (stops(lambda: textpass.sub(T, "z", "y", 1, "t")) or ""), "sub: a moved anchor (zero sites) stops")
check(textpass.resub(r"x", "y", T, 2, "t") == "a y b y c\n", "resub: the stated count")
check("matched 1x, want 2" in (stops(lambda: textpass.resub(r"x b", "y", T, 2, "t")) or ""), "resub: fewer matches than stated stops")
check(textpass.resub(r"x", "y", T, textpass.ANY, "t") == "a y b y c\n", "resub: ANY admits one or more")
check("want >= 1" in (stops(lambda: textpass.resub(r"z", "y", T, textpass.ANY, "t")) or ""), "resub: ANY refuses zero")
check("want >= 1" in (stops(lambda: textpass.sub(T, "z", "y", textpass.ANY, "t")) or ""), "sub: ANY refuses zero")
check(textpass.sub(T, "z", "y", 0, "t") == T, "sub: a stated zero (feature absent) passes unchanged")

print(f"{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
