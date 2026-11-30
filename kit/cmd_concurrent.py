"""CMD_CONCURRENT=1 (HRX-like E853 / E861): independent projection launches of a trunk layer grouped in `command.concurrent`
(loom/docs/src/guide/command-programs.md at v0.3.0, 'State dependencies with structured schedules': siblings get no dependency
edge and join on exit; buffer identity adds no edge, so every group below is hazard-free by construction, argued per group).
Emitted by the generator (gen_llm.layer_text / gdn_layer), so @llm_advance and @llm_verify (derived from its text) both carry it.

Groups, and why no member writes what another member reads or writes:
- GDN {qkv, alpha, beta}: qkv writes %gq (and, on the prefill f16-scratch path, %pf16a it then reads); alpha / beta read %h and
  write %galpha / %gbeta. Nothing else in the group touches %gq / %pf16a / %galpha / %gbeta, and all three only read %h / %h16 /
  %h16q / %s_h. (GDN_AB_Q8 would add a g_quant_q8 writing %h16q before alpha, which qkv reads: refused.)
- GDN {recurrence (the all-spans launch), z}: the recurrence reads %gs / %ginv / %galpha / %gbeta and writes the arena state,
  %graw (and the fold bank %gbankd in @llm_verify); z reads %h / %h16 / %h16q / %s_h and writes %gz (and %pf16a on the prefill
  scratch path). Disjoint. z moves after conv / conv_commit / qk_norm, which neither read nor write %h* or %gz. The 64+-token
  recurrence (scf.if %gemm) stays after the group, serial, as before.
- attention {q, k, v}, matvec branch only (the `scf.if %gemm` else; draft/gen_draft.small_gemm renames the condition %mm later): q writes %qg, k %k, v %v, all three read %h16q (or %h): disjoint.
  The GEMM branch stays serial: on the prefill f16-scratch path q, k and v each convert into the one %pf16a scratch.
  g_split_qgate (reads %qg, writes %q / %gate) moves after k and v, which do not touch those buffers.
Not grouped: the last layer under LAST_ROWS (last_rows.py moves its q block after V and needs the serial order there).
Off (unset or 0): the text is unchanged. A switch while q301's served lane ABBA is open (rules section 4: a switch is a fixture)."""
import os

ON = os.environ.get("CMD_CONCURRENT", "0").strip().lower() not in ("", "0", "false", "no", "off")


def group(blocks):
    """blocks (each one or more complete statements, 2-space top level, newline-terminated or not) inside one
    command.concurrent, each block in its own command.serial: Loom flattens and canonicalizes the command program before it
    schedules (guide/command-programs.md 'Specialize the subgraph as one program'), so a block's `scf.if` folds away and its
    launches would become siblings of the other blocks' launches AND of each other. The prefill f16-scratch path converts the
    weight into %pf16a and then runs the GEMM on it: without the serial wrapper the GEMM and its own conversion race (HRX-like
    builtin-adopt-1130: the folded @llm_advance at 4,096 tokens failed rw_proof exactly there). Children keep their text and
    indentation (Loom text is not indentation-sensitive), so the generator's later fail-closed passes see the same lines."""
    body = "".join("  command.serial {\n" + (b if b.endswith("\n") else b + "\n") + "  }\n" for b in blocks)
    return "  command.concurrent {\n" + body + "  }\n"


def split_mm(block):
    """A projection block from gen_llm.lin(): `scf.if %gemm {<GEMM>} else {<matvec>}` (with or without the caller's 2-space
    lead). Returns (gemm_inner, matvec_inner) as text; refuses any other shape by name (fail closed)."""
    lines = block.rstrip("\n").split("\n")
    if lines[0].strip() != "scf.if %gemm {" or lines[-1].strip() != "}":
        raise SystemExit(f"CMD_CONCURRENT: projection block not `scf.if %gemm {{..}} else {{..}}`: {lines[0].strip()[:80]!r}")
    depth, cut = 0, None
    for j, ln in enumerate(lines):
        if j and depth == 1 and ln.strip() == "} else {":
            if cut is not None:
                raise SystemExit("CMD_CONCURRENT: two top-level else branches in a projection block")
            cut = j
        depth += ln.count("{") - ln.count("}")
        if depth == 0 and j != len(lines) - 1:
            raise SystemExit("CMD_CONCURRENT: projection block closes before its last line")
    if cut is None or depth != 0:
        raise SystemExit("CMD_CONCURRENT: projection block has no top-level else branch (no matvec path)")
    return "\n".join(lines[1:cut]) + "\n", "\n".join(lines[cut + 1:-1]) + "\n"


def attention(blocks, after):
    """q / k / v projection blocks (lin() text, each `scf.if %gemm`) -> one `scf.if %gemm` with the GEMMs serial and the matvecs in
    one command.concurrent, then `after` (g_split_qgate)."""
    parts = [split_mm(b) for b in blocks]
    return ("  scf.if %gemm {\n" + "".join(p[0] for p in parts) + "  } else {\n" + group([p[1] for p in parts]) + "  }\n"
            + after)
