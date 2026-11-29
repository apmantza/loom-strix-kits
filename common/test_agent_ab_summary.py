#!/usr/bin/env python3
"""agent_ab_summary.py's tokens per verify step from replay rows. Recurrence it prevents (HRX-like Loom 0.3.0 port, 11-29): a 0.3.0
server running our ABI 1 package publishes no draft_proposed_tokens (hrx-system v0.3.0 loom/src/loom/service/text/statistics.c:60),
so replay.py's rows read draft_acc None and draft_proposed 0, and the summary printed tokens/step 1.00 for a package that drafts as
much as live (a bench that looks like speculation was off). Rows now carry draft_accepted; rows without it (benches before 11-29)
keep the rate x proposed form. Offline: a fixture bench directory, no server.
usage: python3 test_agent_ab_summary.py   (exit 1 on a failure)"""
import json, os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
fails = 0


def case(name, ok):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name)


def rows(old):   # 4 turns, 100 tokens out, 60 accepted each (2.50 tokens / step); old = the 0.2.0 row form only
    r = []
    for t in range(4):
        x = {"turn": t, "out": 100, "gen_s": 4.0, "new": 1000, "ttft": 2.0}
        if old:
            x.update(draft_acc=0.6, draft_proposed=100)
        else:   # the 0.3.0 form: no proposals published
            x.update(draft_acc=None, draft_proposed=0, draft_accepted=60)
        r.append(x)
    return r


with tempfile.TemporaryDirectory() as d:
    for h in ("h1", "h2"):
        for pkg, old in (("pkg-a", True), ("pkg-b", False)):
            with open(f"{d}/{h}-{pkg}.jsonl", "w") as f:
                f.write(json.dumps({"summary": {"label": pkg}, "rows": rows(old)}) + "\n")
    r = subprocess.run([sys.executable, os.path.join(HERE, "agent_ab_summary.py"), d, "pkg-a", "pkg-b", HERE, "0.01", "0.07"],
                       capture_output=True, text=True)
    ts = {m.group(1): m.group(2) for m in re.finditer(r"^(pkg-[ab]) .*tokens/step +([0-9.]+)", r.stdout, re.M)}
    case("rows without draft_accepted (0.2.0 benches): tokens/step from rate x proposed = 2.50", ts.get("pkg-a") == "2.50")
    case("0.3.0 rows (no proposals, draft_accepted): tokens/step 2.50, not 1.00", ts.get("pkg-b") == "2.50")
    if len(ts) != 2:
        print(r.stdout[-800:], r.stderr[-800:])
sys.exit(1 if fails else 0)
