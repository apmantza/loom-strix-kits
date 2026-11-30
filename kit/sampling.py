"""The token draw, one emitter for every kernel that picks a sampled token (HRX-like draft-1129, design note
W/static-1129/draft-1129/DESIGN.md): the target's g_head_select (gen_llm.py head()), the DFlash2 drafter's coupled chain
(draft/gen_dflash.py g_dfl_chain under DRAFT_COUPLE / DRAFT_REJECT) and the rejection-sampling verifier (g_head_select_rs).
Coupled drafts are exact only while the drafter's draw is the target's arithmetic in the target's order, so the text lives here
once; head()'s text is byte-identical to the inline version it replaced when no switch is set.

Draw modes (the request's temperature T > 0; greedy is the caller's argmax, untouched):
- quantile (today's sampler): softmax(l / T) over the k candidates sorted by (value desc, id asc), the shortest prefix whose
  weight reaches top_p of the total, then the inverse CDF at u(seed, position): a 24-bit counter hash of (seed, position).
- gumbel (DRAFT_COUPLE=gumbel): over the same kept prefix, argmax of (l - m) / T + G with G = -log(-log(u(seed, position,
  token))), a hash keyed per (seed, position, token): Gumbel-max samples the same truncated softmax, and the drafter can rank its
  own candidates with the very noise the target will draw with. Technique from TensorFold (Apache-2.0; technique only, no code):
  zig/src/native/qwen27_drafts.zig:14-29 (the drafter takes the target's keyed noise), zig/src/core/lanes/sampling.zig:116-177
  (chooseOrdered: top-k, top-p keep, keyed Gumbel argmax).

Every emitter takes a prefix `p` for the names it defines, so a caller can place two draws in one kernel; with p = "" the names
are g_head_select's own."""
import os
import re

# Switches (test fixtures, rules section 4; HRX-like draft-1129, both off on live):
# DRAFT_COUPLE=quantile: the DFlash2 chain draws each draft with the target's own u(seed, position) over its cut candidate
#   distribution (exact: the target's draw is untouched). DRAFT_COUPLE=gumbel: the target's sampler becomes keyed Gumbel-max and
#   the chain ranks with the same noise (outputs change per seed vs today, plain == speculative at a seed).
# DRAFT_REJECT=1: sampled drafts (the quantile chain) + rejection sampling in the verifier (g_head_select_rs): exact in
#   distribution only; parked by the owner (E448), built on request 11-29, never live without the owner.
COUPLE = os.environ.get("DRAFT_COUPLE", "")
REJECT = os.environ.get("DRAFT_REJECT", "0") == "1"
if COUPLE not in ("", "quantile", "gumbel") or os.environ.get("DRAFT_REJECT", "0") not in ("0", "1"):
    raise SystemExit(f"DRAFT_COUPLE={COUPLE!r} (quantile | gumbel) / DRAFT_REJECT (0 | 1): unknown value")
if REJECT and COUPLE == "gumbel":
    raise SystemExit("DRAFT_REJECT=1 draws its drafts with the quantile chain; DRAFT_COUPLE=gumbel changes the target's sampler")
CHAIN = COUPLE or ("quantile" if REJECT else "")   # the drafter chain's draw at temperature > 0 ('' = greedy chain, live)

# u(seed, position) as g_head_select draws it (8-space indent, the head kernel's names); %seed and %position are i32 inputs.
UNIFORM = """        %golden = scalar.constant -1640531527 : i32
        %mix_a = scalar.constant -2048144789 : i32
        %mix_b = scalar.constant 2146121005 : i32
        %mix_c = scalar.constant -2073254261 : i32
        %c15_i32 = scalar.constant 15 : i32
        %c16_i32 = scalar.constant 16 : i32
        %c8_i32 = scalar.constant 8 : i32
        %h0 = scalar.muli %seed, %golden : i32
        %p0 = scalar.muli %position, %mix_a : i32
        %h1 = scalar.xori %h0, %p0 : i32
        %s1 = scalar.shrui %h1, %c16_i32 : i32
        %h2 = scalar.xori %h1, %s1 : i32
        %h3 = scalar.muli %h2, %mix_b : i32
        %s2 = scalar.shrui %h3, %c15_i32 : i32
        %h4 = scalar.xori %h3, %s2 : i32
        %h5 = scalar.muli %h4, %mix_c : i32
        %s3 = scalar.shrui %h5, %c16_i32 : i32
        %h6 = scalar.xori %h5, %s3 : i32
        %u24 = scalar.shrui %h6, %c8_i32 : i32
        %uf = scalar.uitofp %u24 : i32 to f32
        %scale24 = scalar.constant 5.9604644775390625e-08 : f32
        %u = scalar.mulf %uf, %scale24 : f32
"""

# u(seed, position, key) in the open interval (0, 1): the same finaliser with the key (a token id, or a negative salt for a
# stream no token can name) mixed in, 23 bits as the odd numerator (2 x + 1) / 2^24, so u is exact in f32 and never 0 or 1
# (log(-log(u)) stays finite). %seed, %position and %KEY are i32 inputs.
KEYED = """        %kh_golden = scalar.constant -1640531527 : i32
        %kh_mix_a = scalar.constant -2048144789 : i32
        %kh_mix_t = scalar.constant -1028477379 : i32
        %kh_mix_b = scalar.constant 2146121005 : i32
        %kh_mix_c = scalar.constant -2073254261 : i32
        %kh_c15 = scalar.constant 15 : i32
        %kh_c16 = scalar.constant 16 : i32
        %kh_c9 = scalar.constant 9 : i32
        %kh_one = scalar.constant 1 : i32
        %kh_h0 = scalar.muli %seed, %kh_golden : i32
        %kh_p0 = scalar.muli %position, %kh_mix_a : i32
        %kh_t0 = scalar.muli %KEY, %kh_mix_t : i32
        %kh_hp = scalar.xori %kh_h0, %kh_p0 : i32
        %kh_h1 = scalar.xori %kh_hp, %kh_t0 : i32
        %kh_s1 = scalar.shrui %kh_h1, %kh_c16 : i32
        %kh_h2 = scalar.xori %kh_h1, %kh_s1 : i32
        %kh_h3 = scalar.muli %kh_h2, %kh_mix_b : i32
        %kh_s2 = scalar.shrui %kh_h3, %kh_c15 : i32
        %kh_h4 = scalar.xori %kh_h3, %kh_s2 : i32
        %kh_h5 = scalar.muli %kh_h4, %kh_mix_c : i32
        %kh_s3 = scalar.shrui %kh_h5, %kh_c16 : i32
        %kh_h6 = scalar.xori %kh_h5, %kh_s3 : i32
        %kh_u23 = scalar.shrui %kh_h6, %kh_c9 : i32
        %kh_twice = scalar.addi %kh_u23, %kh_u23 : i32
        %kh_odd = scalar.addi %kh_twice, %kh_one : i32
        %kh_uf = scalar.uitofp %kh_odd : i32 to f32
        %kh_scale = scalar.constant 5.9604644775390625e-08 : f32
        %kh_u = scalar.mulf %kh_uf, %kh_scale : f32
"""

# The head kernel's softmax / top-p prefix (shared by both modes). Inputs: %top_p_raw, %temperature (f32), %k (index), %VALS
# (sorted candidate values, VTY), %zero_f, %c0, %c1.
PREFIX = """        // One lane: softmax(l / T) over the k candidates, keep the top-p prefix, draw.
        %one_f = scalar.constant 1.0 : f32
        %p_ok = scalar.cmpf ogt, %top_p_raw, %zero_f : f32
        %p_low = scalar.minnumf %top_p_raw, %one_f : f32
        %top_p = scf.select %p_ok, %p_low, %one_f : f32
        %inv_t = scalar.divf %one_f, %temperature : f32
        %m = view.load %VALS[0] : VTY -> f32
        %total = scf.for %r = [%c0 to %k step %c1](%acc = %zero_f : f32) -> (f32) {
          %rr = index.assume %r [range(%r, 0, RMAX)] : index
          %l = view.load %VALS[%rr] : VTY -> f32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %next = scalar.addf %acc, %w : f32
          scf.yield %next : f32
        }
        %mass = scalar.mulf %top_p, %total : f32
"""

# quantile: the kept prefix's weight, u(seed, position), the inverse CDF. Inputs as PREFIX plus %IDS (ITY), %DONE0 (i1 false in
# a sampling branch), %big, and the POSITION lines that define %position (i32).
QUANTILE = """        // Candidates kept: the shortest prefix whose weight reaches top_p of the total.
        %kept_total, %kept_done = scf.for %r = [%c0 to %k step %c1](%acc = %zero_f : f32, %done = %DONE0 : i1) -> (f32, i1) {
          %rr = index.assume %r [range(%r, 0, RMAX)] : index
          %l = view.load %VALS[%rr] : VTY -> f32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %added = scalar.addf %acc, %w : f32
          %next = scf.select %done, %acc, %added : f32
          %reached = scalar.cmpf oge, %next, %mass : f32
          %now_done = scalar.ori %done, %reached : i1
          scf.yield %next, %now_done : f32, i1
        }
        // Counter-based uniform in [0, 1) from (seed, position of the drawn token).
POSITION""" + UNIFORM + """        %target = scalar.mulf %u, %kept_total : f32
        %chosen, %picked = scf.for %r = [%c0 to %k step %c1](%acc = %zero_f : f32, %pick = %big : i32) -> (f32, i32) {
          %rr = index.assume %r [range(%r, 0, RMAX)] : index
          %l = view.load %VALS[%rr] : VTY -> f32
          %id = view.load %IDS[%rr] : ITY -> i32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %next = scalar.addf %acc, %w : f32
          %unset = scalar.cmpi eq, %pick, %big : i32
          %hit = scalar.cmpf ogt, %next, %target : f32
          %take = scalar.andi %unset, %hit : i1
          %np = scf.select %take, %id, %pick : i32
          scf.yield %next, %np : f32, i32
        }
        %fallback = view.load %IDS[0] : ITY -> i32
        %unset_final = scalar.cmpi eq, %picked, %big : i32
        %sampled = scf.select %unset_final, %fallback, %picked : i32
"""

# gumbel: argmax over the kept prefix of (l - m) / T - log(-log(u(seed, position, id))); a candidate is kept while the weight
# before it is below top_p of the total (the quantile mode's prefix, same arithmetic). Ties keep the earlier candidate.
GUMBEL = """        // Keyed Gumbel-max over the kept prefix: noise per (seed, position, token) (TensorFold lanes/sampling.zig chooseOrdered).
POSITION        %g_neg = scalar.constant -3.0e38 : f32
        %g_true = scalar.constant true : i1
        %kept_total, %kept_done, %g_best, %picked = scf.for %r = [%c0 to %k step %c1](%acc = %zero_f : f32, %done = %DONE0 : i1, %best = %g_neg : f32, %pick = %big : i32) -> (f32, i1, f32, i32) {
          %rr = index.assume %r [range(%r, 0, RMAX)] : index
          %l = view.load %VALS[%rr] : VTY -> f32
          %id = view.load %IDS[%rr] : ITY -> i32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
GKEYED          %g_lu = scalar.logf<afn> %kh_u : f32
          %g_nlu = scalar.subf %zero_f, %g_lu : f32
          %g_llu = scalar.logf<afn> %g_nlu : f32
          %g_score = scalar.subf %ds, %g_llu : f32
          %kept = scalar.xori %done, %g_true : i1
          %better = scalar.cmpf ogt, %g_score, %best : f32
          %take = scalar.andi %kept, %better : i1
          %nb = scf.select %take, %g_score, %best : f32
          %np = scf.select %take, %id, %pick : i32
          %added = scalar.addf %acc, %w : f32
          %next = scf.select %done, %acc, %added : f32
          %reached = scalar.cmpf oge, %next, %mass : f32
          %now_done = scalar.ori %done, %reached : i1
          scf.yield %next, %now_done, %nb, %np : f32, i1, f32, i32
        }
        %fallback = view.load %IDS[0] : ITY -> i32
        %unset_final = scalar.cmpi eq, %picked, %big : i32
        %sampled = scf.select %unset_final, %fallback, %picked : i32
"""

# g_head_select's position lines: the drawn token's position = span start + length.
HEAD_POSITION = """        %start32 = view.load %packets[%span, 1] : view<[%spans]x9xi32> -> i32
        %length32 = view.load %packets[%span, 0] : view<[%spans]x9xi32> -> i32
        %position = scalar.addi %start32, %length32 : i32
"""

_LHS = re.compile(r"^\s*((?:%\w+, )*%\w+) = ", re.M)
_BIND = re.compile(r"%(\w+) = (?:%|\[)")


def defined(text):
    """The SSA names a template defines: results, loop variables and iteration arguments."""
    names = set()
    for m in _LHS.finditer(text):
        names.update(n.strip()[1:] for n in m.group(1).split(","))
    names.update(_BIND.findall(text))
    return names


def prefixed(text, p, keep=()):
    """TEXT with every name it defines renamed %name -> %{p}name (names in KEEP stay)."""
    if not p:
        return text
    names = sorted(defined(text) - set(keep), key=len, reverse=True)
    return re.sub(r"%(" + "|".join(map(re.escape, names)) + r")\b", lambda m: "%" + p + m.group(1), text)


def keyed_uniform(p, key, indent=8):
    """%{p}kh_u = u(seed, position, %key) in (0, 1). %seed and %position are read as they are named in the caller."""
    t = KEYED.replace("%KEY", key)
    t = prefixed(t, p)
    pad = " " * indent
    return "".join(pad + ln[8:] + "\n" for ln in t.splitlines())


def draw(mode, p="", vals="%cand_v", ids="%cand_i", n=64, done0="%greedy", position=HEAD_POSITION, indent=8):
    """The sampled draw over N sorted candidates in views VALS / IDS (f32 / i32 of N): defines %{p}sampled (i32), and
    %{p}kept_total / %{p}inv_t / %{p}m / %{p}mass for callers that reuse the distribution. POSITION defines %position."""
    vty, ity = f"view<{n}xf32>", f"view<{n}xi32>"
    if mode == "quantile":
        body = PREFIX + QUANTILE
    elif mode == "gumbel":
        gk = "\n".join("  " + ln for ln in KEYED.replace("%KEY", "%id").splitlines()) + "\n"
        body = PREFIX + GUMBEL.replace("GKEYED", gk)
    else:
        raise SystemExit(f"sampling.draw: unknown mode {mode!r}")
    body = body.replace("POSITION", position)
    body = (body.replace("%VALS", vals).replace("%IDS", ids).replace("VTY", vty).replace("ITY", ity)
            .replace("RMAX", str(n - 1)).replace("%DONE0", done0))
    body = prefixed(body, p, keep={v[1:] for v in (vals, ids)})
    pad = " " * indent
    return "".join((pad + ln[8:] if ln.startswith("        ") else ln) + "\n" for ln in body.splitlines())


def head_draw():
    """g_head_select's sampled branch as it was written inline (the switch-off text): quantile, or gumbel under
    DRAFT_COUPLE=gumbel."""
    return draw("gumbel" if COUPLE == "gumbel" else "quantile")


# DRAFT_REJECT's q stash (HRX-like E872 / reject-fix-1130): the chain (@llm_dflash_propose) writes, per drafted verifier input slot s
# (the span's cursor + 1 + j, where g_dfl_publish puts the draft id), 16 ids + 16 f32 probabilities at STASH_ORIGIN + s * STASH_SLOT
# of the committed allocation (storage slot 7); g_head_select_rs (@llm_verify) reads them there in the same epoch. Both commands
# bind that allocation: verify already did (g_spec_accept's packet), propose gains it as its fifth buffer (execute_5). The packet
# uses [0, 16 + 40 * spans) with spans <= 8192 (llm.epoch_spans' range), so the stash starts past its largest extent, 256-aligned;
# storage sizes the allocation to STASH_ORIGIN + epoch_tokens * STASH_SLOT. Rival rejected: binding the drafter's table and cache
# into @llm_verify (execute_9) is not available, loom-serve 0.3.0's text service exposes runner.execute_N up to N = 7
# (hrx-system v0.3.0 loom/src/loom/serve/service/text/control.c:115 binding_capacity = 7) and verify already binds 7.
STASH_ORIGIN = (16 + 40 * 8192 + 255) // 256 * 256
STASH_SLOT = 128
# The writer and reader launches whose stash operands must resolve to one allocation (kit/stash_bind.py, run by build.py):
# (command, kernel, kernel parameter, the control stage value that submits the command).
STASH = {"writer": ("llm_dflash_propose", "g_dfl_chain", "%stash", "%pstage"),
         "reader": ("llm_verify", "g_head_select_rs", "%stash", "%vstage")}


# DRAFT_REJECT, verifier side (g_head_select_rs, after head()'s quantile draw has defined %sampled, %m, %inv_t, %kept_total,
# %mass, %position, %length32 and the sorted candidates %cand_v / %cand_i): a head row that verifies drafted position P + j + 1
# of a speculative span (j < width - 1) keeps the draft d with probability min(1, p(d) / q(d)), else draws from the normalised
# residual max(0, p - q). p is this kernel's own distribution (the kept top-k / top-p prefix: what plain decode samples);
# q is the drafter's cut distribution over its 16 candidates as the chain stored it at the draft's verifier input slot in the
# q stash (STASH_* below; ids in words 0-15, probabilities in 16-31). max(0, p - q) is 0 wherever p is, so the residual lives on p's kept candidates (<= k): nothing is
# truncated. Accept and residual uniforms are keyed salts -1 / -2 (independent of u(seed, position), which drew the draft).
# Every other row (known spans, a span's last row, greedy) keeps %sampled: plain decode's draw.
REJECT_ROWS = """        // DRAFT_REJECT: is this head row a drafted position (row j < width - 1 of a speculative span)? g_spec_rows' expansion.
        %rs_false = scalar.constant false : i1
        %rs_true = scalar.constant true : i1
        %rs_c1_i32 = scalar.constant 1 : i32
        %rs_c4_i32 = scalar.constant 4 : i32
        %rs_c0_i32 = scalar.constant 0 : i32
        %rs_ep_header = buffer.view %epoch[%zero] : buffer -> view<4xi32>
        %rs_count32 = view.load %rs_ep_header[0] : view<4xi32> -> i32
        %rs_mixed_word = view.load %rs_ep_header[2] : view<4xi32> -> i32
        %rs_count_b = scalar.assume %rs_count32 [range(%rs_count32, 0, 8192)] : i32
        %rs_count_v = index.cast %rs_count_b : i32 to index
        %rs_count = index.min %rs_count_v, %ep_spans : index
        %rs_recs = buffer.view %epoch[%c16] : buffer -> view<[%ep_spans]x9xi32>
        %rs_end, %rs_spec = scf.for %rs_s = [%c0 to %rs_count step %c1](%rs_r0 = %c0 : index, %rs_hit = %rs_false : i1) -> (index, i1) {
          %rs_sb = index.assume %rs_s [range(%rs_s, 0, 8191), lt(%rs_s, %ep_spans)] : index
          %rs_len32 = view.load %rs_recs[%rs_sb, 0] : view<[%ep_spans]x9xi32> -> i32
          %rs_flags = view.load %rs_recs[%rs_sb, 6] : view<[%ep_spans]x9xi32> -> i32
          %rs_selb = scalar.andi %rs_flags, %rs_c1_i32 : i32
          %rs_sel = scalar.cmpi ne, %rs_selb, %rs_c0_i32 : i32
          %rs_specb = scalar.andi %rs_flags, %rs_c4_i32 : i32
          %rs_isspec = scalar.cmpi ne, %rs_specb, %rs_c0_i32 : i32
          %rs_len_b = scalar.assume %rs_len32 [range(%rs_len32, 0, 8)] : i32
          %rs_n_spec = scf.select %rs_isspec, %rs_len_b, %rs_c1_i32 : i32
          %rs_n32 = scf.select %rs_sel, %rs_n_spec, %rs_c0_i32 : i32
          %rs_n_b = scalar.assume %rs_n32 [range(%rs_n32, 0, 8)] : i32
          %rs_n = index.cast %rs_n_b : i32 to index
          %rs_r1 = index.add %rs_r0, %rs_n : index
          %rs_ge = index.cmp ule, %rs_r0, %span : index
          %rs_lt = index.cmp ult, %span, %rs_r1 : index
          %rs_in = scalar.andi %rs_ge, %rs_lt : i1
          %rs_jj = index.sub %span, %rs_r0 : index
          %rs_jj1 = index.add %rs_jj, %c1 : index
          %rs_len_i = index.cast %rs_len_b : i32 to index
          %rs_drafted = index.cmp ult, %rs_jj1, %rs_len_i : index
          %rs_a = scalar.andi %rs_in, %rs_isspec : i1
          %rs_here = scalar.andi %rs_a, %rs_drafted : i1
          %rs_hit2 = scalar.ori %rs_hit, %rs_here : i1
          scf.yield %rs_r1, %rs_hit2 : index, i1
        }
        // the draft d at input cursor + length (the verifier's input after this row's), its stash, q(d) and p(d)
        %rs_cursor32 = view.load %packets[%span, 4] : view<[%spans]x9xi32> -> i32
        // a row that verifies no draft (rs_spec false) reads its own input slot instead: cursor + length is one past the epoch's ids
        // (and q stash slots) on the last row (HRX-like E871: pkg-d29r read past its frontier there). Its draw ignores the values.
        %rs_next32 = scalar.addi %rs_cursor32, %length32 : i32
        %rs_slot32 = scf.select %rs_spec, %rs_next32, %rs_cursor32 : i32
        %rs_c8 = index.constant 8 : index
        %rs_mixed = scalar.cmpi ne, %rs_mixed_word, %rs_c0_i32 : i32
        %rs_stride = scf.select %rs_mixed, %rs_c8, %c1 : index
        %rs_n_ids = index.mul %ep_tokens, %rs_stride : index
        %rs_ids = buffer.view %ids[%zero] : buffer -> view<[%rs_n_ids]xi32>
        %rs_slot_b = scalar.assume %rs_slot32 [range(%rs_slot32, 0, 8191)] : i32
        %rs_slot = index.cast %rs_slot_b : i32 to index
        %rs_e0 = index.mul %rs_slot, %rs_stride : index
        %rs_e = index.assume %rs_e0 [range(%rs_e0, 0, 65535), lt(%rs_e0, %rs_n_ids)] : index
        %rs_draft = view.load %rs_ids[%rs_e] : view<[%rs_n_ids]xi32> -> i32
        // q of the draft at its verifier slot: the stash both commands bind (@llm_dflash_propose writes it, this verify reads it:
        // kit/stash_bind.py checks at build time that both launches resolve to the same allocation, HRX-like E872)
        %rs_c16i = index.constant 16 : index
        %rs_sorigin = index.constant STASH_ORIGIN : offset
        %rs_sbytes = index.constant STASH_SLOT : offset
        %rs_srel = index.scale %rs_slot, %rs_sbytes : index, offset -> offset
        %rs_soff = index.add %rs_sorigin, %rs_srel : offset
        %rs_qi = buffer.view %stash[%rs_soff] : buffer -> view<32xi32>
        %rs_qf = buffer.view %stash[%rs_soff] : buffer -> view<32xf32>
        %rs_qd = scf.for %rs_o = [%c0 to %rs_c16i step %c1](%rs_qa = %zero_f : f32) -> (f32) {
          %rs_ob = index.assume %rs_o [range(%rs_o, 0, 15)] : index
          %rs_ob16 = index.add %rs_ob, %rs_c16i : index
          %rs_oid = view.load %rs_qi[%rs_ob] : view<32xi32> -> i32
          %rs_oq = view.load %rs_qf[%rs_ob16] : view<32xf32> -> f32
          %rs_ohit = scalar.cmpi eq, %rs_oid, %rs_draft : i32
          %rs_qa2 = scf.select %rs_ohit, %rs_oq, %rs_qa : f32
          scf.yield %rs_qa2 : f32
        }
        // residual weights r(x) = max(0, p(x) - q(x)) over the kept candidates; p(d) on the way
        %rs_pd, %rs_rtot, %rs_acc_e, %rs_done_e = scf.for %rs_r = [%c0 to %k step %c1](%rs_pa = %zero_f : f32, %rs_ra = %zero_f : f32, %rs_acc = %zero_f : f32, %rs_done = %rs_false : i1) -> (f32, f32, f32, i1) {
RS_CAND          %rs_dhit0 = scalar.cmpi eq, %rs_id, %rs_draft : i32
          %rs_dhit = scalar.andi %rs_dhit0, %rs_kept : i1
          %rs_pa2 = scf.select %rs_dhit, %rs_px, %rs_pa : f32
          %rs_ra2 = scalar.addf %rs_ra, %rs_rk : f32
RS_KEEP          scf.yield %rs_pa2, %rs_ra2, %rs_next, %rs_now_done : f32, f32, f32, i1
        }
RS_V        %rs_vq = scalar.mulf %rs_v_kh_u, %rs_qd : f32
        %rs_accept = scalar.cmpf olt, %rs_vq, %rs_pd : f32
RS_W        %rs_target = scalar.mulf %rs_w_kh_u, %rs_rtot : f32
        %rs_cum_e, %rs_pick, %rs_acc_f, %rs_done_f = scf.for %rs_r = [%c0 to %k step %c1](%rs_cum = %zero_f : f32, %rs_pk = %big : i32, %rs_acc = %zero_f : f32, %rs_done = %rs_false : i1) -> (f32, i32, f32, i1) {
RS_CAND          %rs_cum2 = scalar.addf %rs_cum, %rs_rk : f32
          %rs_unset = scalar.cmpi eq, %rs_pk, %big : i32
          %rs_over = scalar.cmpf ogt, %rs_cum2, %rs_target : f32
          %rs_pos_w = scalar.cmpf ogt, %rs_rk, %zero_f : f32
          %rs_t0 = scalar.andi %rs_unset, %rs_over : i1
          %rs_take = scalar.andi %rs_t0, %rs_pos_w : i1
          %rs_pk2 = scf.select %rs_take, %rs_id, %rs_pk : i32
RS_KEEP          scf.yield %rs_cum2, %rs_pk2, %rs_next, %rs_now_done : f32, i32, f32, i1
        }
        %rs_none = scalar.cmpi eq, %rs_pick, %big : i32
        %rs_res = scf.select %rs_none, %sampled, %rs_pick : i32
        %rs_tok = scf.select %rs_accept, %rs_draft, %rs_res : i32
        %rs_out = scf.select %rs_spec, %rs_tok, %sampled : i32
"""

# one kept candidate of the residual walks: its p, its q (a scan of the 16 stash entries) and r = max(0, p - q) when kept
RS_CAND = """          %rs_rr = index.assume %rs_r [range(%rs_r, 0, 63)] : index
          %rs_l = view.load %cand_v[%rs_rr] : view<64xf32> -> f32
          %rs_id = view.load %cand_i[%rs_rr] : view<64xi32> -> i32
          %rs_d = scalar.subf %rs_l, %m : f32
          %rs_ds = scalar.mulf %rs_d, %inv_t : f32
          %rs_w = scalar.expf<afn> %rs_ds : f32
          %rs_kept = scalar.xori %rs_done, %rs_true : i1
          %rs_px = scalar.divf %rs_w, %kept_total : f32
          %rs_qx = scf.for %rs_o = [%c0 to %rs_c16i step %c1](%rs_qa = %zero_f : f32) -> (f32) {
            %rs_ob = index.assume %rs_o [range(%rs_o, 0, 15)] : index
            %rs_ob16 = index.add %rs_ob, %rs_c16i : index
            %rs_oid = view.load %rs_qi[%rs_ob] : view<32xi32> -> i32
            %rs_oq = view.load %rs_qf[%rs_ob16] : view<32xf32> -> f32
            %rs_ohit = scalar.cmpi eq, %rs_oid, %rs_id : i32
            %rs_qa2 = scf.select %rs_ohit, %rs_oq, %rs_qa : f32
            scf.yield %rs_qa2 : f32
          }
          %rs_diff = scalar.subf %rs_px, %rs_qx : f32
          %rs_pos_r = scalar.maxnumf %rs_diff, %zero_f : f32
          %rs_rk = scf.select %rs_kept, %rs_pos_r, %zero_f : f32
"""
# the kept-prefix walk's carry (the quantile draw's own arithmetic)
RS_KEEP = """          %rs_added = scalar.addf %rs_acc, %rs_w : f32
          %rs_next = scf.select %rs_done, %rs_acc, %rs_added : f32
          %rs_reached = scalar.cmpf oge, %rs_next, %mass : f32
          %rs_now_done = scalar.ori %rs_done, %rs_reached : i1
"""


def reject_lines(residual="max"):
    """The DRAFT_REJECT verifier block (defines %rs_out). residual='p' is a deliberately wrong residual for the statistical
    test's mutant (draw the correction from p itself instead of max(0, p - q))."""
    t = REJECT_ROWS.replace("RS_CAND", RS_CAND).replace("RS_KEEP", RS_KEEP)
    t = t.replace("STASH_ORIGIN", str(STASH_ORIGIN)).replace("STASH_SLOT", str(STASH_SLOT))
    t = t.replace("RS_V", "        %rs_salt_v = scalar.constant -1 : i32\n" + keyed_uniform("rs_v_", "%rs_salt_v"))
    t = t.replace("RS_W", "        %rs_salt_w = scalar.constant -2 : i32\n" + keyed_uniform("rs_w_", "%rs_salt_w"))
    if residual == "p":
        t = t.replace("%rs_rk = scf.select %rs_kept, %rs_pos_r, %zero_f : f32", "%rs_rk = scf.select %rs_kept, %rs_px, %zero_f : f32")
    return t
