---
name: loom-strix-optimise
description: Push a Loom-served LLM on AMD Strix Halo (gfx1151) toward the hardware limits, kernel by kernel, with served evidence. Use for decode or prefill speed work on a kit in this repository: finding where time goes (served per-dispatch events against per-lane floors), diagnosing a kernel, changing the generator, judging a candidate package against the current one.
---

# Loom on Strix Halo: toward the hardware limits

Plain markdown for any coding agent. The rules are in rules.md (read sections 1, 2 and 6 first), the tools by step in tools.md, the device facts in
devices/gfx1151.md, the traps in gotchas.md, what the Loom SDK offers our kernels in loom-0.2-seams.md, the facilities every design note checks in loom-facilities.md, and the model's own
knowledge in kits/<kit>/NOTES.md. Commands below run from the repository root; `KIT` is a directory under kits/.
Keep a log: one entry per try (what ran, where the data is, the result, the decision), refuted tries included.

## Which skill for what

This file is the entry point and the loop; the companion skills hold one procedure each and end in one verdict line per tool
(`TOOL: VERDICT`, exit 0 pass / 1 fail / 2 usage or unknown input). Load the one that matches what you measured or need:

| You have / need | Load | Main tools |
|---|---|---|
| where served time goes, a part's floor at the machine's power setting, which lever next, the limits table | [strix-critical-path](../strix-critical-path/SKILL.md) | common/events_summary.py --device, ceiling.py, amdahl.py |
| tokens per verify step, draft depth, drafter cost, greedy vs sampled drafts | [strix-drafter](../strix-drafter/SKILL.md) | common/draft_depth.py |
| several clients on one server, TTFT spikes, a turn re-prefilling its whole history, KV pool sizing | [strix-concurrency](../strix-concurrency/SKILL.md) | common/kv_budget.py, concurrency_audit.py, decode_while_prefill.py |
| a kernel's compiled loop: waits, copies, spills, loads in flight | this file, step 6 | common/kernel_lint.py, loop_census.py, load_cover.py |
| a switch that should change only some kernels | this file, step 8 | common/binary_gate.py |
| is the candidate exact, is it faster | this file, step 8 | common/eq.sh (planted-difference control), common/agent_ab.sh |

## The loop

0. **Weights and floors first.** `common/kit_check.sh KIT`: local files match pins.json, upstream freshness, and lanes.json
   reproduces from the weights (`common/make_lanes.py`); a stale floor misranks every lane.
1. **Scoreboard from serving, not from a bench.** `common/events_ab.sh KIT OUT LENGTH PKG` serves the package with a
   per-dispatch profile at a long prompt, then `common/events_summary.py kits/KIT/lanes.json RUN` prints every lane
   against its floor (common/ceiling.py). Cite the served prompt size it prints, not the label. Work on the lane with the
   largest (measured - floor) x likelihood.
2. **Distributions, not means.** `--split KERNEL` shows a kernel's time clusters; the top-kernels table splits by
   workgroup count. One kernel's mean hid two populations (aligned and straddling verify tokens) at 1.62 and 3.01 ms.
3. **Classify the bound** (rules section 1): bytes / time against bandwidth, FLOPs / time against the WMMA peak, latency
   (a timing ablation without loads and one with cache-resident loads), or registers / LDS (Loom's compile report:
   `loom-compile-report show` for the resource that sets the residency tier, `suggest --include-experimental` for a cliff two
   resources set together; tools.md, step 3).
   Before designing, run `common/kernel_lint.py` over the package's compiled kernels: it flags the defect shapes already
   found (a scalarised lookup, byte-vector repacking, a hot-loop spill) and prints instructions per MMA and the registers to
   the next residency tier.
4. **Read the SDK and this repository's generator before designing around a limit** (rules section 6): grep an hrx-system
   checkout at the installed tag (loom/docs/src, loom/py/loom/dialect) and kit/, and the tools' `--help=all`; `common/fresh.py`
   prints the flags, tools and workflows a Loom release added (step 0).
5. **Prior art at the diagnosis step** (rules section 3), with the measured diagnosis in the brief; spot-check key claims.
   Loom's oracle workflows (tools.md) say how to freeze another engine's selected kernel (llama.cpp, RADV) or a native schedule
   as a reference.
6. **Cheapest evidence first** (rules section 2): the compile report, `common/loop_census.py` (the hot loop from its
   backward branch: length, moves, waits), `common/load_cover.py` (where each load is waited), `common/kernel_lint.py`
   (every root of a package or program; against another build or compiler with `--baseline`), `loom-compile-report show/suggest` on a details report and
   `loom-compile-report diff` against the other build's report (wait reasons, copy waits, the LDS
   bank model), Radeon GPU Analyzer for live registers; then a timing ablation; then the served binary (`common/serve_code_dump.py`) timed through
   HIP, with rocprofv3 counters or thread trace on it when the question is about caches, LDS or stalls; then a build.
7. **Change test-first.** Kernel cases that straddle every new boundary (`kit/make_kernel_tests.py`), then deliberate
   breaks of each new guard in the built program: a break that survives is a missing case.
8. **Candidate check.** `common/build.sh KIT PKG` (EXTRA="SWITCH=1" for the candidate; the exact command lands in PKG.cmd),
   `common/binary_gate.py REF PKG --allow 'KERNEL_REGEX'` (only the kernels the switch names may compile differently; an --allow that
   matches nothing means the switch did not apply),
   `common/ktest.sh KIT PKG DIR` (kernel tests stop the chain), `common/eq.sh KIT PKG REF OUT` when the change is meant to
   be exact (texts and draft counters), `common/gates.sh KIT PKG OUT`, then the served ABBA
   (`common/events_ab.sh KIT OUT LENGTH REF CAND CAND REF`) and the agent bench
   (`common/agent_ab.sh KIT REF CAND OUT SESSION`: its paired CI must exclude 1 and its neighbour rule must ACCEPT).
   **A generator knob with several values** (tile sizes, rows per workgroup, unroll, GEMM256_KT): `common/autotune.py search
   SPACE.json --out DIR` instead of hand-built variants. It builds each configuration (the base .cmd's recipe), compiles the family's
   kernels and disqualifies a spill, a kernel_lint flag the base lacked, fewer waves (unless the knob declares `trades_occupancy`)
   and generation or compile errors; survivors are ranked by instructions per MMA, then waves. `autotune.py step` writes the
   window step that times the finalists through common/hsaco_run.py (A/A pair, rotated order) and builds the best for this
   check. Both rankings only screen: decode runs at the 85 W cap, so device time can fall while served time does not (a faster
   kernel can lower the clock of the whole step); a finalist goes forward on the agent bench like any other candidate.
9. **Adopt** only after both pass, with the rollback package named.
10. **New weights** (another quant, a re-upload): `common/quant_eval.sh` against the reference quant, a `variants/<name>/` in the
   kit, `KIT_VARIANT=<name> common/kit_check.sh`, then the same candidate check.

Loom tools still pending verification here (sanitizers in kernel tests, one-kernel served profiles, IR-level ablation and pass
bisect, `--config` schedule search) are listed under tools.md's table: try them, and move one into a step only with the row that
verified it.

## Running long jobs

One GPU job at a time; a measurement on a quiet machine (`common/wait_quiet.sh`; no build beside it, `common/build.sh`
refuses during one). Write a chain as one script that restores the production server on every exit (common/env.sh's
lsk_restore), start it in the background, and chain the next with `common/wait_pid.sh PID "EXACT ARGS"`. Never find
processes with `pgrep -f`.

## Setup

`common/env.example` -> `~/.config/loom-strix-kits/env` (venv, loom-skills checkout, llama.cpp for the gates, work dir,
IREE_PROFILE, and hooks to stop / restore a server another tool manages). Each kit's `kit.env` holds its recipe, build
and serve flags, reference GGUF and lanes file.

## Using this with an agent

Point the agent at this file (e.g. from your AGENTS.md or system prompt). Agents that load skill folders can link this
directory into their skills path (for Claude Code: `.claude/skills/loom-strix-optimise`).
