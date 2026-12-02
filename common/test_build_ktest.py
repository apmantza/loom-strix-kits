"""common/build.sh's post-build lint exit and verdict file, and common/ktest.sh's selected-mode fallbacks, on a stub kit tree (the real
scripts, stubbed kit/build.py, cand_lint.py, make_kernel_tests.py and run_kernel_tests.sh; no compiler, no GPU). Recurrences:
  - build.sh exiting 0 on a failed candidate lint (review r1 R1), or leaving no verdict a resume can check (F7: a rerun that skips
    the build because PKG/model.json exists forgot the rejection);
  - build.sh not forwarding LINT_ALLOW / LINT_ACCEPT to cand_lint (verify r2 V10 / V11: the untouched-kernel verdict silently
    unjudged);
  - a candidate that retires kernels on purpose (a matvec rows-table change: MISSING 7 / NEW 7) failing its own lint, so the
    builder re-ran cand_lint --allow-missing by hand (HRX-like E1019 and drafter-1201, c61); LINT_ALLOW_MISSING admits named kernels
    only: a pattern or a name it does not list must still fail;
  - ktest.sh not rerunning the full suite when the generator refuses a selection (exit 3, review R2), or selecting with a gate file
    made for another package or another build of it (F5 and its verify r2 residual);
  - a failed or interrupted generation leaving its partial inputs behind (11-26, HRX-like E625: generated .npy outlived their runs).
usage: python3 -m unittest common/test_build_ktest.py"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

H = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(H, "..", "kit")

LINT_STUB = """import json, os, sys
print("ARGV " + json.dumps(sys.argv[1:]))
m = os.environ.get("STUB_LINT")
print("CAND_LINT: " + ("PASS" if m in ("pass", "crash") else "FAIL"))
sys.exit(0 if m == "pass" else 1)
"""
BUILD_STUB = """import os, sys
os.makedirs(sys.argv[2], exist_ok=True); open(os.path.join(sys.argv[2], "model.json"), "w").write("{}")
print("serve with --memory_bytes=1")
"""
GEN_STUB = """import os, sys
sel = "KTEST_KERNELS" in os.environ
if sel and os.environ.get("STUB_REFUSE"):
    print("selected generation: stub refuses"); sys.exit(3)
os.makedirs(sys.argv[2], exist_ok=True)
open(os.path.join(sys.argv[2], "cases.loom-test"), "w").write("check.case public @a {\\n}\\n")
open(os.path.join(sys.argv[2], "a_x.npy"), "wb").write(b"x")
if os.environ.get("STUB_GENFAIL"):
    print("stub generation fails"); sys.exit(1)
print("stub " + ("selected " + os.environ["KTEST_KERNELS"] if sel else "full") + " generation")
"""
RUN_STUB = """#!/bin/bash
[ -n "${STUB_RUNFAIL:-}" ] && { echo "FAIL a"; echo "0/1 passed"; exit 1; }
echo "1/1 passed"
"""


def wr(path, text):
    with open(path, "w") as f:
        f.write(text)


class Stub(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp(prefix="test_build_ktest.")
        t = self.t
        os.makedirs(os.path.join(t, "common"))
        for f in ("build.sh", "ktest.sh", "env.sh"):
            shutil.copy(os.path.join(H, f), os.path.join(t, "common", f))
        wr(os.path.join(t, "common", "cand_lint.py"), LINT_STUB)
        os.makedirs(os.path.join(t, "kit"))
        wr(os.path.join(t, "kit", "build.py"), BUILD_STUB)
        wr(os.path.join(t, "kit", "make_kernel_tests.py"), GEN_STUB)
        wr(os.path.join(t, "kit", "run_kernel_tests.sh"), RUN_STUB)
        for f in ("ktest_select.py", "dual_target.py"):
            shutil.copy(os.path.join(KIT, f), os.path.join(t, "kit", f))
        os.makedirs(os.path.join(t, "kits", "k"))
        wr(os.path.join(t, "kits", "k", "kit.env"),
            'KIT_CONFIG=config.json\nKIT_TOKENIZER=tok\nKIT_RECIPE="A=1"\nKIT_BUILD_ARGS=""\n')
        wr(os.path.join(t, "kits", "k", "config.json"), "{}")
        self.work = os.path.join(t, "work")
        os.makedirs(os.path.join(self.work, "base"))
        wr(os.path.join(self.work, "base", "model.json"), "{}")
        wr(os.path.join(t, "env"), f"WORK={self.work}\nSTATE={self.work}/state\nLOOM_KB_ROOT={t}\nPYTHON={sys.executable}\n")
        # build.sh refuses while a real loom-benchmark / loom-test runs (pgrep -x): this test's own pgrep reports none
        os.makedirs(os.path.join(t, "bin"))
        wr(os.path.join(t, "bin", "pgrep"), "#!/bin/sh\nexit 1\n")
        os.chmod(os.path.join(t, "bin", "pgrep"), 0o755)
        self.env = dict(os.environ, LSK_ENV=os.path.join(t, "env"), HOME=t, PATH=os.path.join(t, "bin") + ":" + os.environ["PATH"])
        for k in ("VENV", "KIT_SRC", "EXTRA", "LINT_BASE", "LINT_ALLOW", "LINT_ACCEPT", "LINT_ALLOW_MISSING", "KTEST_CHANGED", "KTEST_BASE", "WORK", "STATE"):
            self.env.pop(k, None)

    def tearDown(self):
        shutil.rmtree(self.t)

    def run_sh(self, script, *args, **env):
        p = subprocess.run(["bash", os.path.join(self.t, "common", script), *args], env=dict(self.env, **env),
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def verdict(self, pkg):
        with open(os.path.join(self.work, pkg, "cand_lint.verdict")) as f:
            return f.read()


class Build(Stub):
    def test_lint_failure_exits_3_with_a_verdict(self):   # R1 / F7
        rc, out = self.run_sh("build.sh", "k", "cand", LINT_BASE="base", STUB_LINT="fail")
        self.assertEqual(rc, 3, out)
        self.assertTrue(os.path.exists(os.path.join(self.work, "cand", "model.json")))   # complete, but rejected
        self.assertTrue(self.verdict("cand").startswith("CAND_LINT: FAIL"), self.verdict("cand"))

    def test_lint_arguments_forwarded(self):   # verify r2 V10 / V11: LINT_ALLOW and LINT_ACCEPT reach cand_lint
        rc, out = self.run_sh("build.sh", "k", "cand", LINT_BASE="base", STUB_LINT="pass", LINT_ALLOW="^a$ ^b$",
                              LINT_ACCEPT="k:exposed:1->3,z:pf:kept->drain")
        self.assertEqual(rc, 0, out)
        with open(os.path.join(self.work, "cand.lint.txt")) as f:
            argv = json.loads(f.readline()[len("ARGV "):])
        self.assertEqual(argv[:2], ["check", "base"])
        self.assertIn(["--allow", "^a$"], [argv[i:i + 2] for i in range(len(argv))])
        self.assertIn(["--allow", "^b$"], [argv[i:i + 2] for i in range(len(argv))])
        self.assertIn(["--accept", "k:exposed:1->3,z:pf:kept->drain"], [argv[i:i + 2] for i in range(len(argv))])

    def argv(self):
        with open(os.path.join(self.work, "cand.lint.txt")) as f:
            return json.loads(f.readline()[len("ARGV "):])

    def test_allow_missing_names_forwarded_anchored(self):   # E1019 / c61: named retired kernels reach cand_lint as exact names
        rc, out = self.run_sh("build.sh", "k", "cand", LINT_BASE="base", STUB_LINT="pass",
                              LINT_ALLOW_MISSING="g_mv_q5_k_k17408_t8_q8 g_mv_q6_k_k17408_t8_q8")
        self.assertEqual(rc, 0, out)
        am = [v for f, v in zip(self.argv(), self.argv()[1:]) if f == "--allow-missing"]
        self.assertEqual(am, ["^g_mv_q5_k_k17408_t8_q8$", "^g_mv_q6_k_k17408_t8_q8$"])
        # the forwarded patterns, in the real judge: named kernels pass; an unnamed one and a longer name sharing the prefix fail
        sys.path.insert(0, H)
        import binary_gate
        base = {k: ("f", k) for k in ("g_mv_q5_k_k17408_t8_q8", "g_mv_q6_k_k17408_t8_q8", "g_mv_q4_k_k17408_t8_q8")}
        _, fails = binary_gate.judge(base, {}, {}, [], am)
        self.assertEqual(fails, ["g_mv_q4_k_k17408_t8_q8: missing in the candidate"])
        _, fails = binary_gate.judge({"g_mv_q5_k_k17408_t8_q8_r8": ("f", "x")}, {}, {}, [], am[:1])
        self.assertEqual(len(fails), 2, fails)   # the longer name is not admitted, and the stale name matched nothing

    def test_allow_missing_refuses_patterns(self):   # never a blanket: anything but a plain kernel name stops before the build
        for bad in ("g_mv_.*", ".", "g_mv_q5_k_k17408_t8_q8,g_x", "^g_x$", "*"):
            rc, out = self.run_sh("build.sh", "k", "cand", LINT_BASE="base", STUB_LINT="pass", LINT_ALLOW_MISSING=bad)
            self.assertEqual(rc, 2, f"{bad!r}: {out}")
            self.assertIn("LINT_ALLOW_MISSING", out)
            self.assertFalse(os.path.exists(os.path.join(self.work, "cand.lint.txt")), bad)

    def test_lint_allow_not_globbed(self):   # c61: an unquoted word loop globbed LINT_ALLOW over WORK's files ('g_a*' became 'g_ab')
        wr(os.path.join(self.work, "g_ab"), "")
        rc, out = self.run_sh("build.sh", "k", "cand", LINT_BASE="base", STUB_LINT="pass", LINT_ALLOW="g_a*")
        self.assertEqual(rc, 0, out)
        self.assertEqual([v for f, v in zip(self.argv(), self.argv()[1:]) if f == "--allow"], ["g_a*"])

    def test_allow_missing_needs_lint_base(self):   # names with no lint to admit them into are a mistake, not a no-op
        rc, out = self.run_sh("build.sh", "k", "cand", LINT_ALLOW_MISSING="g_x")
        self.assertEqual(rc, 2, out)

    def test_lint_exit_decides_not_its_text(self):   # a lint that printed PASS and then failed is not a pass
        rc, out = self.run_sh("build.sh", "k", "cand", LINT_BASE="base", STUB_LINT="crash")
        self.assertEqual(rc, 3, out)
        self.assertTrue(self.verdict("cand").startswith("CAND_LINT: FAIL"))

    def test_lint_pass(self):
        rc, out = self.run_sh("build.sh", "k", "cand", LINT_BASE="base", STUB_LINT="pass")
        self.assertEqual(rc, 0, out)
        self.assertTrue(self.verdict("cand").startswith("CAND_LINT: PASS"))

    def test_no_lint_base(self):
        rc, out = self.run_sh("build.sh", "k", "cand")
        self.assertEqual(rc, 0, out)
        self.assertTrue(self.verdict("cand").startswith("CAND_LINT: NOT RUN"))


class KtestBase(Stub):
    def setUp(self):
        super().setUp()
        c = os.path.join(self.work, "cand")
        os.makedirs(c)
        os.makedirs(c + ".lint")
        wr(os.path.join(c, "model.json"), "{}")
        wr(os.path.join(c, "llm_config.json"), "{}")
        wr(c + ".cmd", "env A=1 kit/build.py kits/k/config.json cand --tokenizer tok\n")
        wr(os.path.join(c + ".lint", "bgate.json"), '[{"kernel": "g_x", "verdict": "CHANGED"}]')
        self.ident(c)

    def ident(self, cand, base=None):
        with open(os.path.join(self.work, "cand.cmd"), "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        wr(os.path.join(self.work, "cand.lint", "verdict.json"),
           json.dumps({"base": base or os.path.join(self.work, "base"), "cand": cand, "cand_cmd_sha": sha}))

    def gen(self, t="t"):
        with open(os.path.join(self.work, t + ".gen.log")) as f:
            return f.read()


class Ktest(KtestBase):
    def test_selected(self):
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json")
        self.assertEqual(rc, 0, out)
        self.assertIn("ktest: selected", out)
        self.assertIn("stub selected g_x", self.gen())

    def test_refused_selection_runs_the_full_suite(self):   # R2
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json", STUB_REFUSE="1")
        self.assertEqual(rc, 0, out)
        self.assertIn("full suite", out)
        self.assertIn("stub full generation", self.gen())

    def test_gate_file_of_another_package(self):   # F5
        self.ident(os.path.join(self.work, "other"))
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json")
        self.assertIn("changed set unknown: full suite", out)
        self.assertIn("stub full generation", self.gen())

    def test_gate_file_of_another_build(self):   # verify r2 F5 residual: PKG rebuilt with other switches after the gate ran
        with open(os.path.join(self.work, "cand.cmd"), "a") as f:
            f.write("env B=1 kit/build.py kits/k/config.json cand\n")
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json")
        self.assertIn("changed set unknown: full suite", out)

    def test_failed_generation_removes_its_inputs(self):   # a generation that stops half-way leaves no .npy behind
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", STUB_GENFAIL="1")
        self.assertNotEqual(rc, 0, out)
        t = os.path.join(self.work, "t")
        self.assertEqual([f for f in os.listdir(t) if f.endswith(".npy")], [], out)
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", STUB_GENFAIL="1", KTEST_KEEP="1")
        self.assertEqual([f for f in os.listdir(t) if f.endswith(".npy")], ["a_x.npy"], out)
        # a finished generation is the runner's to clean: the inputs a failing run kept (its failing cases') stay
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", STUB_RUNFAIL="1")
        self.assertNotEqual(rc, 0, out)
        self.assertEqual([f for f in os.listdir(t) if f.endswith(".npy")], ["a_x.npy"], out)

    def test_gate_file_of_another_base(self):   # F5: KTEST_BASE names the base the gate must have used
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json", KTEST_BASE="cand")
        self.assertIn("changed set unknown: full suite", out)


# the kit's range checker is a separate process: this stub records its arguments and answers STUB_RANGE (the real one is tested in
# kits/qwen38-27b/test_mutant_range.py)
RANGE_STUB = """import os, sys
open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "range.argv"), "w").write(" ".join(sys.argv[1:]))
ok = os.environ.get("STUB_RANGE") == "in"
print("IN-RANGE (stub): ok" if ok else "OUT-OF-RANGE: stub row 1")
sys.exit(0 if ok else 1)
"""


class KtestMutant(KtestBase):
    """common/ktest.sh refuses a kernel-test mutant before generating its cases unless the kit's mutant_range.py proves it in range
    against the candidate its binary gate names (HRX-like E984: a mutant page-faulted the GPU and the driver reset it under live)."""
    def setUp(self):
        super().setUp()
        with open(os.path.join(self.work, "cand.cmd")) as f:
            cmd = f.read().rstrip("\n")
        wr(os.path.join(self.work, "cand.cmd"), cmd + " ; MUTANT: row off by one\n")
        self.ident(os.path.join(self.work, "cand"))
        wr(os.path.join(self.t, "kits", "k", "mutant_range.py"), RANGE_STUB)

    def generated(self):
        return os.path.exists(os.path.join(self.work, "t.gen.log"))

    def test_in_range_runs(self):
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json", STUB_RANGE="in")
        self.assertEqual(rc, 0, out)
        self.assertIn("ktest: mutant range: IN-RANGE (stub): ok", out)
        with open(os.path.join(self.work, "range.argv")) as f:
            self.assertEqual(f.read(), os.path.join(self.work, "base") + " cand")
        self.assertTrue(self.generated(), out)

    def test_out_of_range_refused_before_generation(self):   # E984
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json", STUB_RANGE="out")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("not proven in range", out)
        self.assertIn("OUT-OF-RANGE: stub row 1", out)
        self.assertFalse(self.generated(), out)

    def test_no_gate_file_refused(self):   # no candidate to prove the mutant against
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", STUB_RANGE="in")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("is a mutant: its candidate must come from KTEST_CHANGED", out)
        self.assertFalse(self.generated(), out)

    def test_gate_file_of_another_package_refused(self):
        self.ident(os.path.join(self.work, "other"))
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json", STUB_RANGE="in")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("is a mutant: its candidate must come from KTEST_CHANGED", out)
        self.assertFalse(self.generated(), out)

    def test_kit_without_a_model_refused(self):
        os.remove(os.path.join(self.t, "kits", "k", "mutant_range.py"))
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json", STUB_RANGE="in")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("has no mutant_range.py", out)
        self.assertFalse(self.generated(), out)

    def test_not_a_mutant_skips_the_check(self):
        with open(os.path.join(self.work, "cand.cmd")) as f:
            cmd = f.read().replace(" ; MUTANT: row off by one", "")
        wr(os.path.join(self.work, "cand.cmd"), cmd)
        self.ident(os.path.join(self.work, "cand"))
        rc, out = self.run_sh("ktest.sh", "k", "cand", "t", KTEST_CHANGED="cand.lint/bgate.json", STUB_RANGE="out")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("mutant range", out)
        self.assertFalse(os.path.exists(os.path.join(self.work, "range.argv")))


if __name__ == "__main__":
    unittest.main()
