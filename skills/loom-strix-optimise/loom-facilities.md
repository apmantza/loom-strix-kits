# Loom facilities to consider before designing a kernel change, a workaround or an upstream request

A checklist, not a survey. Every design note and every generator change goes through it and states, per line that could
apply, one of: **used**, **refuted** (with the compile or timing that showed it), **n/a** (why), or **unknown** (what was
searched). The kernel-source syntax and doc pointers for the loop and LDS features are in loom-0.2-seams.md; this file adds
the command-program, memory-contract, specialization, test and serving facilities that the seams survey did not cover.

Why it exists (HRX-like, Qwen3.8-27B on gfx1151): a scheduling workaround was built and an upstream request filed for a fence
0.2.0 already documented (E124 / E144); "not configurable" was claimed from one source line (E461); in an audit of 15 kit
commits that declared no Loom facility applied, 7 were wrong or incomplete, and none of the wrong ones named what was searched
(E837). The same audit found that AMD's own port of the same model (hrx-loom-library) uses `command.concurrent`,
`buffer.assume.noalias` and `continuation_epochs: 2`, none of which our program used.

Paths: D = hrx-system/loom/docs/src, P = loom/py/loom (dialect definitions), S = loom/src/loom, L = ROCm/hrx-loom-library, all
at the installed tag. Search all four, plus `--help` of the installed and the next release's tools, before writing "Loom has no
X". A claim of absence names the paths searched and the version.

## Checklist

| # | Facility | Check it when | Cheapest test | Version | Known results on gfx1151 |
|---|---|---|---|---|---|
| 1 | Prior art in L (the library's own port of the model, its kernels for your formats, its motifs) | always, first | read L's program for the same kernel class; compare structural choices (rules 3, consensus gaps) | any | the L Qwen3.8-27B port was not surveyed kernel by kernel until E837 |
| 2 | `command.concurrent` / `command.serial` (and `kernel.launch.concurrent`) | independent launches run back to back and one of them under-fills the chip or is bound by a different resource | D/guide/command-programs.md:57, :118-122, :293-314; check that the runtime overlaps siblings on one queue before pricing | 0.2 | unused by our program; L uses it 34x; runtime waves and barriers per S/.../schedule.c:137-152, profiling flushes around every dispatch (0.2.0 pm4/command_buffer.c:913-942; 0.3.0 :1043-1057), so judge overlap unprofiled (`loom-benchmark --compare`, the agent bench). command.concurrent on loom-serve 0.3.0 (gfx1151): no overlap observed, +315 dispatches and a reorder in prefill, +0.1-0.45 s per 81k (HRX-like E882 / E884); the 315 are generated `__command_launch_counts_N` producers (a producer in an unordered scope gets its own serial command, S/target/arch/cmd/lower/launch_count_realization.h:51-65), the reorder is wave alignment of nested serial spans (schedule.h:100-104); zero overlap is what a profiled run shows by construction |
| 3 | `buffer.assume.noalias`, `buffer.restrict.*`, `.alignment` / `.same_root` facts | a loop keeps loads behind stores, or wide transfers are split | add the fact to the served kernel, compile, diff the binary (P/buffer/defs.py:543-576) | 0.2 | Loom 0.2.0 aliasing is type-based (S/.../op_defs.h:1544-1550): noalias only changes kernels that load and store one element type through different roots, mostly turning uniform loads into s_load. 8 hot kernels byte-identical (GEMMs, matvecs, head, conv, deq16), flash2's hot loop identical, vsplit worse (HRX-like E845) |
| 4 | `index.assume` / `scalar.assume` range and order facts | guards, selects or clamps the code cannot prove away | add the fact, compile, count the selects (D/guide/facts-and-specialization.md:146-226) | 0.2 | one `index.assume %key_pos [range(...)]` makes flash2's guarded selects compile byte-identical to a hand text pass on 0.3.0 (HRX-like E845); a trailer had claimed Loom could not drop them |
| 5 | `config.decl` / `config.get` + prepare `config(_i64)` | a generator patches a constant into generated text | replace the text patch; the program must stay byte-identical except the config lines | 0.2 | DRAFT_MM_FROM's regex patch is replaceable (E837 W1) |
| 6 | Loop policy `pipeline(%d)` / `unroll(%f)` / `schedule(...)`, fixed inner tile under a runtime loop, `scf.schedule.fence` | a loop waits on loads issued in the same iteration | seams table; verify the binary's waits (common/load_cover.py) | 0.2 | pipeline on a runtime-bound loop rejected (E540); fixed-inner-tile form for paged attention never tried |
| 7 | Device-produced dispatch counts (indirect dispatch) | the host or a ladder shape sizes a grid the device already knows | D/guide/kernels-and-launch.md:63-90 | 0.2 | used by three live kernels (E837) |
| 8 | Launch-site specialization (what the server compiles per site) | timing a kernel outside the server | dump the served image (common/serve_code_dump.py), never the generic compile (rules 5) | 0.2 | E791 / E795 |
| 9 | Subgroup / workgroup collectives (`kernel.subgroup.scan` / `.reduce`, `kernel.workgroup.*`) | hand-written reductions or scans across lanes | replace one, compile, compare instruction count and LDS traffic | 0.2 | not tried |
| 10 | Module linking (`loom-link`, `loom-test --library`) | tests or tools concatenate program text | `loom-test --library=<module>` (S/tools/loom-test) | 0.2 | ktest concatenation broke runs twice (E609, E616); port open |
| 11 | Serving: `continuation_epochs`, `variant_capacity` + `/v1/models/variants`, `--device_profiling_filter_function`, model-document execution fields | the host round trip per step, A/A noise across server starts, profiling cost | D/serving/model-documents.md:322-362; D/serving/workflows/live-model-development.md | 0.2 | continuation_epochs: unused, L uses 2; live variants: unused (E837) |
| 12 | Next release's facilities (0.3.0: invariant-read hoisting, ABI 2 live counts, allocator fixes) | a hand transform the next release may do itself | compile the next release with the hand transform off and diff | 0.3 | FLATADDR off on 0.3.0: +0.8 s served, kept (HRX-like E879); KVH11 off on 0.3.0: open (E837) |

Dead ends on gfx11 (do not re-search): cache-policy hints (dropped with a remark), `view.prefetch`, `kernel.async.copy`, split
barriers (full-barrier fallback), a VGPR cap or occupancy request, a VGPR bank choice for WMMA operands (gemm-shape note, E835);
`command.timestamp` is unimplemented in the HAL at 0.2.0, 0.3.0 and main.

## Trailer

A kit commit's `Loom-builtin:` line follows this file: `used: <facility>`, `ruled out: <facility> (<evidence>)`, `none
(searched: <paths> at vX.Y.Z; <reason>)` naming at least one path outside D/guide, or `n/a (<reason>)` for a commit that changes
no program text.
