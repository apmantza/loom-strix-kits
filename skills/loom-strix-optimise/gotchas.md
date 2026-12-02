# Gotchas (each cost a session; E-numbers point into the authors' log)

## Measuring
- **The profile label is not the served size**: "dec100k" served 81,432 tokens (E128/E133). Cite `prompt_tokens`
  (common/context_label_check.py; events_summary reads it and refuses without it).
- **Means hide populations**: vsplit 2.32 ms mean = 1.62 ms aligned + 3.01 ms straddling, 50/50 (E143). Use `--split`.
- **Benches sample one input; serving samples a distribution**: every vsplit bench put the verify tokens block-aligned;
  half of served steps straddle (E141/E143). Chunk starts, offsets, live-row counts: report the served-weighted mix.
- **Constant-filled K/V reads ~10 % fast** (E116, E143: 1.45 vs 1.58 ms aligned). Benches judged against serving use
  random data.
- **loom-serve runs launch-site specializations loom-benchmark never compiles** (E138/E142): a generic compile can be
  0.3 ms off in decode attention and flips prefetch verdicts. Time the served binary (common/serve_code_dump.py + a HIP harness).
- **Prefill epochs run decode-looking kernels** (drafter attention, matvecs): attribute per submission, not per name
  (events_summary does; per-name it read the drafter at 3.6x its per-step cost).
- **Floors drift with the model file**: a weight-bytes floor from an earlier quant was off by 8 % (18.3 vs 16.93 GB).
  Recompute constants from the served GGUF (gguf.GGUFReader) when the quant changes.
- **Two head matvecs per verify step, two owners** (Qwen3.8 kit): g_head_mv_t8_q8 is @llm_verify on the target Q6_K head;
  g_head_mv_t8_q8_p40 is @llm_dflash_propose on the drafter's q4_0 head copy (715 MB). Attribute a kernel by the command
  that launches it, not by its name.
- **In a single-kernel HIP rig an arm's time depends on the arm launched just before it.** Decode arms read up to +6 us of 25
  after one predecessor, so a fixed cyclic order gave a byte-identical A/A pair 1.112 forward and 0.849 reversed (HRX-like E858 /
  E866; cause unknown: TLB, MALL residue and start state are hypotheses). Run arms with `common/hsaco_run.py --order balanced`
  (every arm follows every arm equally often; per-predecessor medians in the JSON's `by_pred`). Balanced order does not cancel the
  arm's slot: under it a byte-identical A/A pair still read 10-13 %, and the stored per-launch data tie that to the slot (each slot
  loads its own copy of the code object), not the code: identical arms swapped times when their slots swapped (HRX-like E875 / E878;
  cause per slot unknown). Give every arm every slot across passes (cyclic shifts of the arm list) and read an A/A pair as a slot
  floor.
- **Profiling serializes every dispatch**: with dispatch-events profiling on, the PM4 command buffer puts a compute flush and a
  timestamp before and after each dispatch (hrx-system v0.3.0 runtime/src/iree/hal/driver/amd/gpu/queue/pm4/command_buffer.c:1043-1057;
  v0.2.0 :913-942), so no two profiled dispatches overlap. '0 of 158k dispatches overlapped' measured the profiler, not
  command.concurrent (HRX-like E882 -> E887). Judge concurrency unprofiled: a seeded served bench, or loom-benchmark --compare
  with an A/A pair beside it (its pair form had a ~5 % A/A floor, E873).
  Until an unprofiled probe shows two siblings overlapping on one gfx1151 queue, price a command.concurrent lever as if they ran back
  to back: a cache-warming touch priced as free inside its partner's wave (-1.1 % of the verify step, HRX-like E971) served +0.5 %
  [0.4, 0.6], its fully serialized net within 0.07 ms of a ~114 ms step (E1007); the one concurrency gain on file (-0.6 %, E895) has
  no shown mechanism.

## Kernels and the SDK
- **A HIP control built from another engine's source is only a control once its schedule is checked.** Strata's 8-column Q5_K matvec
  built with distro clang 21 waited its loads a median 6 instructions after issue at 69 VGPRs; the same source with ROCm 10.2 waited
  24 at 96 VGPRs, and at 7 columns 42 (HRX-like E931; a likely cause of an 'invalid control' reading 1.91x, E742). Build with the
  ROCm the engine targets and report load cover (common/load_cover.py) and VGPRs beside any timing.
- **Loom places a pending load's consumer at its earliest legal point**; source order is not kept (E110). Keep a consumer
  late with `scf.schedule.fence`; check with common/load_events.py / load_cover.py that the wait moved.
- **A data-dependency pin must hold for every value, NaN included**: dead padding columns read stale workspace (E123).
- **A loop-carried converted value drags its loads' wait into the issuing iteration** (E109): carry raw codes.
- **Spills and global loads share vmcnt**: any spill drains the prefetch (gfx11).
- **A wait inside a branch retires every load issued before it**: a carried value (a prefetched scale) first used inside an
  `scf.if` gets a full `s_waitcnt vmcnt(0)` there, so loads issued ahead of the branch for later use are waited too. Two flash
  changes each kept the V prefetch (cover 174-190 instructions) and together lost it (23-25), because one put the use in a branch
  and the other moved the loads before it (HRX-like E520 / E521). Convert the carried value before the early loads issue,
  and lint every combined build, not only each change alone (kernel_lint's pf column said 'drain').
- **f16 accumulation is not free speed on gfx1151**: strix-llama.cpp measured it 6.9 % slower than f32 (their #193); weigh that before
  an inexact f16 accumulator (HRX-like E394).
- **I2: a token's result must not depend on its span** (alone == in span, atol 0). Partitions (split-K boundaries) must
  depend on the token's position only (E144: absolute key splits sized by a 4096-position bucket).
- **LLVM 21's llvm-objdump mis-decodes gfx1151** (E230): it cannot decode `v_cmp_*_e64` with an SGPR result, prints `.long` plus a
  phantom instruction (mostly `v_cndmask`), shows no `v_cmp`, and can drop a loop's branch target. A '972 v_cndmask' loop was
  480 `v_cmp` + 480 `v_cndmask`. Decode with ROCm 10.2's llvm-objdump; common/loop_census.disasm refuses listings with `.long`.
- **Byte vectors: mask lookup indices as bytes, do shifts as words** (E230, E233). An i32 `andi 0x0f0f0f0f` then a bitcast to
  bytes hides that each index is < 16: `vector.table.lookup` became a 960-instruction compare/select chain per GEMM tile;
  `andi vector<16xi8> splat 15` after the bitcast gives `v_perm_b32`. The reverse for shifts by a runtime amount: on
  `vector<32xi8>` the compiler extracts and repacks every byte (q6_k matvec loop 616 vs 290 instructions); do them on
  `vector<8xi32>` (exact when the kept bits never cross a byte) and subtract a per-byte bias as `(c | 0x80) - k, ^ 0x80`.
- **Generated-text rewrites are contracts**: every anchor exactly once, build fails otherwise (kit/kv8_late.py, gen_flash2s.py
  FLASH2_SPLITK_ANY), proven with a mutant.
- **A kernel-test mutant must break values, never addresses** (HRX-like E984, E991, E1001): a mutant that read one LDS row
  past its tile page-faulted the GPU on its wanted case instead of failing it; the reset closed the GPU queue and the production
  server listed its model with registration "failed" (serving nothing) for 1 h 45 min. Before a mutant runs on the GPU, prove
  over the case geometry that it forms only addresses the candidate forms (a range check: kits/<kit>/mutant_range.py, which
  common/ktest.sh runs on any package whose .cmd is marked ' ; MUTANT: ' and refuses without); a value break (another row of the same
  tile) then reds as an ordinary FAIL (E1001: 10 vsplit cases). A server is up only when its model is listed as ready, not listed.

## Running
- **The harness must serve as production serves**: a harness default ran ELASTIC backing while production ran
  `--pool_backing=fixed` (common/serve_as.sh takes the kit's flags). KV8 corrupts on elastic only (E146: a day of 'live bug' hunting was a harness configuration).
- **Never `pgrep -f`**; waiters verify the PID's exact args (common/wait_pid.sh). An awk field error gave an empty PID
  and a waiter that returned at once; a reaped-late child is a zombie that `kill -0` still sees.
- **No build or second server beside a profile** (GEMMs 123 -> 131 s). common/build.sh refuses during one.
- **loom-serve needs unlimited memlock**; elastic backing needs power-of-two pages (E73/E74).
- **Restore the production server on every exit path** (trap; LSK_RESTORE_HOOK); a manual run once left it down ~20 min.
- **A dry run that stubs a stage cannot catch that stage's defect.** A kernel-test generator raised NameError on its first real
  run after six dry passes that stubbed it (HRX-like E886); benchmark stubs wrote .hsaco files the real tool never writes (its
  bundles held only assembly listings), so the kernel-identity check passed every dry run and read nothing on every real one (E861 /
  E873). Before a step is queued, run each stubbed stage for real on the CPU (generation, compile, load) or on a stored real output,
  and have the dry run name the stages it stubbed.
  A stub copied per harness drifts from the contract it fakes: a server check tightened to require a listed model passed the real
  server and failed every copied stub that still answered an empty list; the sweep found the shared stub and missed six copies (HRX-like
  E912 / E919). Keep one stub per faked service, and change it in the same commit as the check it must satisfy.
- **On a hybrid (GDN / SSM) model, prefix reuse needs the client to resend history byte-identical.** A recurrent row cannot roll back,
  so a resent prompt that differs anywhere before the cached tip (a block injected into one request and dropped from the next) reuses
  only the last checkpoint or nothing: an agent at 208k context paid a ~17-minute prefill at ~205 tok/s, past its client's 5-minute
  timeout, and every retry paid it again (HRX-like E913; 11 of 184 turns lost the prefix, each after an injected turn). Have clients
  re-send injected blocks verbatim, and size client timeouts to context / prefill rate, not to decode.
- **A proxy in front of loom-serve must cancel upstream when its client disconnects.** loom-serve cancels when its own client drops
  (cancelled +1, generation stopped at 5 tokens); a Node proxy that listened on the request's 'close' (Node 22 fires it once the body
  is read) never did, so timed-out retries kept the GPU busy (HRX-like E916; fixed on the response's 'close', E918). Check any proxy
  with a 3-second client drop against the server's cancelled counter.

- Timing inside a kernel on gfx11: read the shader cycle counter (`s_getreg_b32` of HW_REG_SHADER_CYCLES, id 29, 20 bits, wrap-aware
  deltas) from a `low.func` asm helper, fenced with `scf.schedule.fence`. The realtime clock (`s_sendmsg_rtn_b64` message 131)
  makes the compiler wait for every outstanding LDS load (lgkmcnt(0)) at each read: it slowed a GEMM 41 % and flash2 3.2x, so its
  phase shares described another kernel; the cycle counter cost +1.7 % / +3.4 % with exact outputs (kit/stamp_loop.py; HRX-like E304 / E305).
  `low.invoke` results need parentheses (`: () -> (i32)`).
- A static instruction count is not executed cost: an `scf.if` on a workgroup-uniform condition compiles to a scalar branch, and
  everything behind it runs only when it is taken. Attention's masked P.V path (V zeroed per query column for a block that straddles
  the causal diagonal) held 384 of a decode kernel's 496 selects, yet runs once per split, so a change that removed selects there
  was worth ~0 (HRX-like E334). Before attributing time to a count, check which branch guards it (common/loop_census.py prints the
  guarded regions) or time it (stamps, ablations).

- **Never build a .loom by concatenating files** (`cat program.loom cases.loom-test`): hrx-loom 0.1-0.3 keeps an SSA encoding's
  value id in 16 bits, so an encoding-typed kernel past the module's 65,536th value names an unrelated earlier value (ENCODING/004
  at parse, or `source value %N has no target remap` in loom-serve). Join through `kit/ktest_select.py combine LIB CASES OUT`, which
  reorders with dual_target.encodings_first. It hit three times on one model: the package build, the kernel-test file and a race-step
  file written by hand beside the fixed one (HRX-like E21, E609, E616).
