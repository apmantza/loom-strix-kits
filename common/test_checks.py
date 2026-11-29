#!/usr/bin/env python3
"""Tests of checks.py. Each case names the recurrence it prevents. usage: python3 test_checks.py (exit 1 on a failure)"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checks  # noqa: E402

fails = []
ran = []


def case(name, cond):
    ran.append(name)
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


# a fast degenerate output (a list repeating itself) must not pass as a speed record
looping = " ".join(f"{i}. the same item again and again" for i in [1, 2, 3] * 30)
prose = " ".join(f"word{i} varies here" for i in range(200))
case("loop: a repeating list is flagged", checks.is_loop(looping))
case("loop: varied prose is not flagged", not checks.is_loop(prose))
case("loop: a short answer is never flagged", not checks.is_loop("yes " * 40))

# an A/B verdict must not call noise a win: a clear 10 % gain excludes 1, noise does not
a = [20.0, 21.0, 19.5, 20.5, 20.2, 19.8, 20.9, 20.1, 19.7, 20.4]
p, lo, hi = checks.paired_ratio_ci(a, [x * 1.10 for x in a])
case("ci: a 10 % gain excludes 1", lo > 1.0 and abs(p - 1.10) < 1e-9)
noisy = [x * f for x, f in zip(a, [1.08, 0.93, 1.05, 0.96, 1.02, 0.97, 1.06, 0.95, 1.01, 0.99])]
p, lo, hi = checks.paired_ratio_ci(a, noisy)
case("ci: paired noise straddles 1", lo < 1.0 < hi)

# ABBA: a candidate that wins one half and loses the other is not accepted; a secondary metric 5 % worse rejects
hb = {"decode": True, "prefill": True, "ttft": False}
win = {"h1": {"ref": {"decode": 20, "prefill": 400, "ttft": 10}, "cand": {"decode": 21, "prefill": 401, "ttft": 10}},
       "h2": {"ref": {"decode": 20, "prefill": 400, "ttft": 10}, "cand": {"decode": 21, "prefill": 399, "ttft": 10.1}}}
case("verdict: both halves better, secondaries within 3 % -> accept", checks.neighbour_verdict(win, "decode", ["prefill", "ttft"], hb)[0])
split = {"h1": win["h1"], "h2": {"ref": {"decode": 20, "prefill": 400, "ttft": 10}, "cand": {"decode": 19.5, "prefill": 400, "ttft": 10}}}
case("verdict: one half worse -> reject", not checks.neighbour_verdict(split, "decode", ["prefill", "ttft"], hb)[0])
slow = {h: {"ref": d["ref"], "cand": dict(d["cand"], ttft=10.6)} for h, d in win.items()}
case("verdict: ttft 6 % worse -> reject", not checks.neighbour_verdict(slow, "decode", ["prefill", "ttft"], hb)[0])

# unified memory: the GPU's share is only in fdinfo; two fds of one DRM client must be counted once
with tempfile.TemporaryDirectory() as d:
    os.makedirs(f"{d}/fdinfo")
    open(f"{d}/fdinfo/5", "w").write("drm-client-id:\t7\ndrm-memory-gtt: \t1048576 KiB\ndrm-memory-vram:\t1024 KiB\n")
    open(f"{d}/fdinfo/6", "w").write("drm-client-id:\t7\ndrm-memory-gtt: \t1048576 KiB\ndrm-memory-vram:\t1024 KiB\n")   # every fd of a client shows the same totals
    open(f"{d}/fdinfo/7", "w").write("drm-client-id:\t9\ndrm-resident-gtt: \t2048 KiB\n")
    os.makedirs(f"{d}/1234"); os.rename(f"{d}/fdinfo", f"{d}/1234/fdinfo")
    m = checks.drm_memory(1234, proc=d)
    case("drm: one client counted once, resident used when memory is absent", m == {"gtt": 1048576 + 2048, "vram": 1024})

# compare_outputs.py --diff decides EXACT; its planted-fault control must refuse a comparison that cannot fail. Recurrence: an
# always-equal comparison (a key never compared, an edit that makes eq constant) would report every candidate EXACT.
import json, subprocess  # noqa: E401,E402
CO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_outputs.py")
with tempfile.TemporaryDirectory() as d:
    ref = {"p1": {"text": "the same answer", "prompt_tokens": 70, "draft": {"draft_proposed_tokens": 9.0}},
           "p2": {"text": "", "prompt_tokens": 80, "draft": {}}}
    json.dump(ref, open(f"{d}/a.json", "w"))
    bad = json.loads(json.dumps(ref)); bad["p1"]["text"] = "the same answeR"
    json.dump(bad, open(f"{d}/b.json", "w"))
    run = lambda prog, b: subprocess.run([sys.executable, prog, "--diff", f"{d}/a.json", f"{d}/{b}.json"], capture_output=True,
                                         text=True, env=dict(os.environ, LOOM_SKILLS=""))
    r = run(CO, "a")
    case("eq: identical outputs pass after the control, offline (no LOOM_SKILLS)", r.returncode == 0 and "control ok: 4 planted" in r.stdout)
    case("eq: one changed character differs", run(CO, "b").returncode == 1)
    src = open(CO).read()
    for what, a_, b_ in (("always-equal texts and drafts", "eq = x == y", "eq = True"),
                         ("drafts never compared", "(text_only or dsame == len(A))", "True")):
        assert src.count(a_) == 1, f"compare_outputs.py changed: update the mutation of {what}"
        m = src.replace(a_, b_).replace("dsame += deq", "dsame += True") if what.startswith("always") else src.replace(a_, b_)
        open(f"{d}/mut.py", "w").write(m)
        os.symlink(os.path.join(os.path.dirname(CO), "checks.py"), f"{d}/checks.py") if not os.path.exists(f"{d}/checks.py") else None
        r = run(f"{d}/mut.py", "a")
        case(f"eq control: a comparison with {what} is refused (exit 3, CONTROL FAILED)", r.returncode == 3 and "CONTROL FAILED" in r.stdout)

# Cross-SDK EXACT (HRX-like Loom 0.3.0 port, 11-29): a 0.3.0 server running our ABI 1 package publishes no draft_proposed_tokens
# (hrx-system v0.3.0 statistics.c:60), so the 0.2.0 reference's drafts {proposed, accepted} meet {accepted}. Recurrence: the
# comparison called every 0.3.0 candidate 'DRAFTS DIFFER' (a false KILL), or, loosened by hand, compared no draft counter at all.
with tempfile.TemporaryDirectory() as d:
    r20 = {"p1": {"text": "t", "prompt_tokens": 70, "draft": {"draft_proposed_tokens": 175.0, "draft_accepted_inputs": 94.0}}}
    r30 = {"p1": {"text": "t", "prompt_tokens": 70, "draft": {"draft_accepted_inputs": 94.0}}}
    json.dump(r20, open(f"{d}/r20.json", "w")); json.dump(r30, open(f"{d}/r30.json", "w"))
    r = subprocess.run([sys.executable, CO, "--diff", f"{d}/r20.json", f"{d}/r30.json"], capture_output=True, text=True,
                       env=dict(os.environ, LOOM_SKILLS=""))
    case("eq: a 0.3.0 candidate (no proposals) vs a 0.2.0 reference, same text and accepted -> EXACT (exit 0)", r.returncode == 0)
    sys.path.insert(0, os.path.dirname(CO))
    import types  # noqa: E402
    co = types.ModuleType("co"); co.__file__ = CO; src_ = open(CO).read()
    exec(compile(src_[:src_.index("\nargv = [")], CO, "exec"), co.__dict__)   # the definitions only (the rest is the CLI)
    A = {"draft_proposed_tokens": 175.0, "draft_accepted_inputs": 94.0}
    case("drafts: the 0.3.0 side without proposals, accepted equal -> equal", co.drafts_equal(A, {"draft_accepted_inputs": 94.0})[0] is True)
    case("drafts: either side may be the one without", co.drafts_equal({"draft_accepted_inputs": 94.0}, A)[0] is True)
    case("drafts: accepted differs -> differ", co.drafts_equal(A, {"draft_accepted_inputs": 95.0})[0] is False)
    case("drafts: accepted missing on one side -> differ", co.drafts_equal(A, {"draft_proposed_tokens": 175.0})[0] is False)
    case("drafts: an unknown key on one side -> differ", co.drafts_equal(A, {"draft_accepted_inputs": 94.0, "x": 1})[0] is False)
    case("drafts: empty vs counters -> differ", co.drafts_equal({}, {"draft_accepted_inputs": 94.0})[0] is False)
    ref = {"p1": {"text": "t", "prompt_tokens": 70, "draft": dict(A)}}
    case("control: the accepted-only plant is generated and reported",
         any("one side without" in w for w, _ in co.planted(ref)) and co.control(ref) == [])
    m = open(CO).read().replace('    return all(da[k] == db[k] for k in shared), ', '    return True, ', 1)
    open(f"{d}/mut2.py", "w").write(m)
    os.symlink(os.path.join(os.path.dirname(CO), "checks.py"), f"{d}/checks.py")
    json.dump(ref, open(f"{d}/a.json", "w"))
    r = subprocess.run([sys.executable, f"{d}/mut2.py", "--diff", f"{d}/a.json", f"{d}/a.json"], capture_output=True, text=True,
                       env=dict(os.environ, LOOM_SKILLS=""))
    case("eq control: a cross-SDK branch that compares no counter is refused (exit 3)", r.returncode == 3 and "CONTROL FAILED" in r.stdout)

print(f"{len(ran) - len(fails)}/{len(ran)} passed" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
