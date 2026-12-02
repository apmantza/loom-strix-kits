"""kits/qwen38-27b/mutant_range.py on fixtures cut from the real packages (mutant_range_fixtures/: each candidate program reduced to the
kernels its model reads, each mutant as the line replacements that made it). Recurrences:
  - E984: the kernel-test mutant vpm1 (LDS page-map row + 1) page-faulted the GPU in loom-test and the driver reset the GPU under live;
    the tool must call it OUT-OF-RANGE at the address it forms, and pass the value break that replaced it (vpfp);
  - E992 / q550: the read-ahead (stale, page1, kswap), fold-ring (frm1-4) and ctx-hoist (chm43, chm21) mutants that ran must pass, and
    the out-of-range forms built and retired on the way (t2-below, rb-noclamp, yield-page, q225's frm3, chmcl) must stay red;
  - a mutant of a kernel no model owns, of two kernels, or identical to its candidate must be refused (the gate fails closed);
  - HRX-like c60 / q585: the 256-row GEMMs carry `target(@rdna3)` (the kernel cut missed them: every GEMM mutant read as text outside
    kernels); xstale / xswap (activation carries re-routed in the k loop's yield) must pass, an accumulator / weight-carry / clamp
    change must stay red, and a loaded value that reaches an address must be red (the taint is live, not vacuous).
usage: python3 -m unittest kits/qwen38-27b/test_mutant_range.py   (~1 min of CPU)"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

H = os.path.dirname(os.path.abspath(__file__))
FX = os.path.join(H, "mutant_range_fixtures")
TOOL = os.path.join(H, "mutant_range.py")


class MutantRange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.mkdtemp(prefix="test_mutant_range.")

    def program(self, cand, mutant=None, extra=()):
        with open(os.path.join(FX, cand + ".loom")) as f:
            t = f.read()
        reps = []
        if mutant:
            with open(os.path.join(FX, f"{cand}.{mutant}.json")) as f:
                reps = json.load(f)
        for old, new in list(reps) + list(extra):
            self.assertEqual(t.count(old), 1, old[:80])
            t = t.replace(old, new)
        p = os.path.join(self.t, f"{cand}.{mutant or 'cand'}.{len(extra)}.loom")
        with open(p, "w") as f:
            f.write(t)
        return p

    def run_tool(self, cand, mutant, *args, extra=()):
        p = subprocess.run([sys.executable, "-I", TOOL, self.program(cand), self.program(cand, mutant, extra), *args],
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def assertVerdict(self, cand, mutant, rc_want, text, *args, extra=()):
        rc, out = self.run_tool(cand, mutant, *args, extra=extra)
        self.assertEqual(rc, rc_want, out)
        self.assertIn(text, out)
        if rc_want == 1:
            self.assertIn("OUT-OF-RANGE: ", out)

    # E984 and its replacement
    def test_vpm1_faulting_mutant_is_red(self):
        self.assertVerdict("vp", "vpm1", 1, "tile 0 pos_hi 0 key 0: mutant row 1 slot 0 is not a (row, slot) the candidate reads")

    def test_vpfp_value_break_passes(self):
        self.assertVerdict("vp", "vpfp", 0, "IN-RANGE (vsplit_page_row): 2 mutant line(s), 4559992 key_valid lanes")

    # q390's read-ahead mutants and the out-of-range forms
    def test_readahead_mutants_pass(self):
        self.assertVerdict("ra", "stale", 0, "IN-RANGE (vsplit_readahead): 1 changed line(s), kind data")
        self.assertVerdict("ra", "kswap", 0, "IN-RANGE (vsplit_readahead): 1 changed line(s), kind data")
        self.assertVerdict("ra", "page1", 0, "IN-RANGE (vsplit_readahead): 1 changed line(s), kind addr; address-chain change; 19494")

    def test_readahead_out_of_range_forms_are_red(self):
        self.assertVerdict("ra", "t2-below", 1, "split [1, 2) pos_hi 17: mutant map indices [0]")
        self.assertVerdict("ra", "rb-noclamp", 1, "split [0, 1) pos_hi 0: mutant map indices [1]")
        self.assertVerdict("ra", "yield-page", 1, "changes the page-row carry")
        # a loaded value that reaches the page row must hit an address sink (the taint crosses the loop's yield)
        self.assertVerdict("ra", "kswap", 1, "address / control sink(s) reached by loaded data", "--seed-extra", "ra_ph")
        self.assertVerdict("ra", "stale", 1, "address / control sink(s) reached by loaded data", "--seed-extra", "kh_ph32_rb")

    # q550's fold-ring and ctx-hoist mutants
    def test_fold_ring_mutants_pass(self):
        for m in ("frm1", "frm2", "frm3", "frm4"):
            self.assertVerdict("fr", m, 0, "IN-RANGE (gdn_fold_ring)")

    def test_fold_ring_q225_form_is_red(self):
        self.assertVerdict("fr", "frm3-q225", 1, "mutant reaches n up to 4104, base up to 4096")

    def test_ctx_hoist_mutants_pass(self):
        for m in ("chm43", "chm21"):
            self.assertVerdict("ch", m, 0, "IN-RANGE (dfl_ctx_hoist): 4866816 (key, lane) evaluations")

    def test_ctx_hoist_unclamped_map_is_red(self):
        self.assertVerdict("ch", "chmcl", 1, "map index 163 (hpb4) >= blocks 163")

    # q585's GEMM mutants (gemm_x_carry; gx = live-recipe + GEMM_F16_XCLAMP's g_gemm_f16_store_m256 and the unmodelled g_gemm_f16_store)
    def test_gemm_x_carry_mutants_pass(self):
        self.assertVerdict("gx", "xstale", 0, "IN-RANGE (gemm_x_carry): 1 changed line (the k loop's yield), activation carries "
                                              "['x_rawn', 'x_rawn1'] -> ['cr_x', 'cr_x1']; 48 loads seeded")
        self.assertVerdict("gx", "xswap", 0, "IN-RANGE (gemm_x_carry)")

    def test_gemm_x_carry_other_changes_are_red(self):
        self.assertVerdict("gx", "yield-acc", 1, "yield operand 0 wsk_o0 -> wsk_o1: only the activation carries may change")
        self.assertVerdict("gx", "yield-w", 1, "yield operand 16 dqan_raw -> dqbn_raw")
        self.assertVerdict("gx", "xnew", 1, "yield operand 18 x_rawn -> x_rawp")
        self.assertVerdict("gx", "yield-wx", 1, "yield operand 16 dqan_raw -> x_rawn")   # a carry name in a weight position
        self.assertVerdict("gx", "xns2", 1, "changed line is not the k loop's own yield")

    def test_gemm_x_carry_taint_reaches_address_is_red(self):
        # both programs feed a loaded carry into the activation address: the sink must be found (and the mutant refused)
        leak = [("    %x_kob = index.scale %x_ko, %x_two : index, offset -> offset\n",
                 "    %x_kob = index.scale %cr_x, %x_two : index, offset -> offset\n")]
        cand = self.program("gx", extra=leak)
        mut = self.program("gx", "xswap", extra=leak)
        p = subprocess.run([sys.executable, "-I", TOOL, cand, mut], capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("address / loop-bound sink(s) reached by loaded data", p.stdout)

    def test_gemm_unmodelled_kernel_is_refused(self):
        self.assertVerdict("gx", "unmodelled-store", 1, "g_gemm_f16_store: no model recognises")

    # the gate fails closed
    def test_unmodelled_kernel_is_refused(self):
        self.assertVerdict("fr", "unmodelled-pend", 1, "g_gdn_pend: no model recognises")

    def test_two_kernels_refused(self):
        with open(os.path.join(FX, "fr.frm2.json")) as f:
            extra = json.load(f)
        self.assertVerdict("fr", "unmodelled-pend", 1, "the mutant changes 2 kernels", extra=extra)

    def test_identical_refused(self):
        p = subprocess.run([sys.executable, "-I", TOOL, self.program("ra"), self.program("ra")], capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("identical to the candidate", p.stdout)

    def test_text_between_kernels_refused(self):
        rc, out = self.run_tool("fr", "frm1", extra=[("kernel.def export(\"g_gdn_pend\")", "// x\nkernel.def export(\"g_gdn_pend\")")])
        self.assertEqual(rc, 1, out)
        self.assertIn("changes text outside kernels", out)


if __name__ == "__main__":
    unittest.main()
