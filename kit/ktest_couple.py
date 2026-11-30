"""GPU kernel-test cases of the drafter levers of HRX-like draft-1129 (kit/sampling.py; draft/gen_dflash.py chain_couple; gen_llm.py
head_rs), read off the package's own kernels (make_kernel_tests.py adds them beside ktest_spec's). The CPU twin with statistics and
mutants is kit/test_draft_couple.py (loomsim, shrunk vocabulary); these run the served kernels at the model's vocabulary on the GPU,
where the expf<afn> / logf<afn> the draws use are the hardware's. Recurrence each case prevents:
- couple_chain (a coupled chain, DRAFT_COUPLE / DRAFT_REJECT): with the drafter's 16 candidates equal to the target's whole live
  distribution (the rest of the target's row at -1e30) the chain's pick equals g_head_select's draw at the same position and seed, all
  84 picks (a drafter keyed at another position, sorted or cut differently, or ranked without the target's noise drafts tokens the
  target would not draw). Negative control: the target keyed one position later must FAIL.
- couple_chain_greedy: temperature <= 0 keeps the argmax chain (live's greedy drafts); T = -0.5 blocks draw a non-argmax pick
  without the greedy guard (CPU mutant M4).
- prepare_keeps_temperature (a coupled chain): g_dfl_prepare keeps the request's temperature in the block record (live zeroes it).
- head_spec_form (every package): the verifier's record form (length j + 1 at the span start) draws what plain decode's form (length
  1 at position + j) draws: the identity plain == speculative decoding rests on (E189). Negative control: one position off must FAIL.
- reject_rows (DRAFT_REJECT): g_head_select_rs leaves rows that verify no draft (a width-1 speculative span, a known span, a greedy
  speculative span) with g_head_select's draw; a draft p gives all its mass is accepted when q = p; a draft p gives no mass is replaced
  by the residual (here p's single token). Negative control: expecting the rejected drafts must FAIL.
cases(lib, save, rng, ks, cfg) -> [check.case text]."""
import re

import numpy as np

from ktest_spec import _Case, _def, _ty, SENT

f32 = np.float32


def _fb(x):
    return int(np.array([x], f32).view(np.int32)[0])


def _rec(length, position, temp, row, cursor, top_p, flags, top_k, seed):
    return [length, position, _fb(temp), row, cursor, _fb(top_p), flags, top_k, seed]


def _meta(recs, eos=-5):
    return np.array([len(recs), eos, 0, 0] + [w for r in recs for w in r], np.int32)


def _head(c, tag, recs, logits, CH, kern="g_head_select", extra_args=(), extra_ty=(), nidx=4):
    """launch KERN over recs; EXTRA_ARGS / EXTRA_TY: NIDX index arguments (after the row count), then buffers (after the outputs)."""
    n = len(recs)
    m = c.inp(f"meta{tag}", _meta(recs))
    lg = c.inp(f"logits{tag}", logits)
    lg3 = np.asarray(logits, f32).reshape(n, CH, 128)   # the greedy rows read the head matvec's (max bits, argmax) per chunk
    am = lg3.argmax(2)
    part = np.stack([np.take_along_axis(lg3, am[..., None], 2)[..., 0].view(np.int32), am + np.arange(CH) * 128], 2).astype(np.int32)
    c.inp(f"part{tag}", part.reshape(-1))
    c.lines.append(f"  %out{tag} = check.generate.fill value({SENT}) : tensor<{n}xi32>")
    c.lines.append(f"  %n{tag} = check.literal value({n}) : index")
    args = [f"%n{tag}"] + list(extra_args[:nidx]) + [m[0], f"%part{tag}", lg[0], f"%out{tag}"] + list(extra_args[nidx:])
    tys = ["index"] + list(extra_ty[:nidx]) + [m[1], f"tensor<{n * CH * 2}xi32>", lg[1], f"tensor<{n}xi32>"] + list(extra_ty[nidx:])
    c.lines.append(f"  kernel.launch @{kern}[%n{tag}]({', '.join(args)}) : [index]({', '.join(tys)})")
    return f"%out{tag}", f"tensor<{n}xi32>"


def _row(CH, V, ids, vals):
    r = np.full(CH * 128, -1.0e30, f32)
    r[V:] = -3.0e38
    r[ids] = vals
    return r


def _chain(c, lib, nb, depth, blocks, ids, scores, stash=None):
    """launch g_dfl_chain over nb blocks; returns its output (value, type)."""
    launch = re.search(r"kernel\.launch @g_dfl_chain\[[^\n]*view<(\d+)xi8>, view<(\d+)xi8>", lib)
    dp, ds = int(launch.group(1)), int(launch.group(2))
    rank = int(re.search(r"%group_c = index\.constant (\d+) : index", _def(lib, "g_dfl_chain")).group(1)) * 32
    bs = depth + 1
    draft = np.array([nb, -5, 0, 0] + [w for r, _ in blocks for w in r], np.int32)
    dids = np.full(nb * bs, 7, np.int32)
    for b, (_, a) in enumerate(blocks):
        dids[b * bs] = a
    T = nb * bs
    a_d, a_i = c.inp("draft", draft), c.inp("dids", dids)
    a_c, a_s = c.inp("cids", np.asarray(ids, np.int32)), c.inp("cscores", np.asarray(scores, f32))
    c.lines.append(f"  %hid = check.generate.fill value(0.0) : tensor<{T * rank}xf32>")
    c.lines.append(f"  %wp = check.generate.fill value(0) : tensor<{dp}xi8>")
    c.lines.append(f"  %ws = check.generate.fill value(0) : tensor<{ds}xi8>")
    c.lines.append(f"  %cout = check.generate.fill value({SENT}) : tensor<{nb * depth}xi32>")
    lits = [c.lit("nb", nb)[0], c.lit("dep", depth)[0], c.lit("tk", T)[0], c.lit("bs", bs)[0]]
    slot = bool(stash) and "slots" in stash   # the fixed chain: per-block verifier slots + the committed q stash
    idx = [] if not stash or slot else [stash["ctx"], stash["pool"]]
    bufs = [] if not stash else ([stash["slots"], stash["stash"]] if slot else [stash["origins"], stash["arena"]])
    args = lits + [x[0] for x in idx] + [a_d[0], a_i[0], a_c[0], a_s[0], "%hid", "%wp", "%ws", "%cout"] + [x[0] for x in bufs]
    tys = ["index"] * 4 + [x[1] for x in idx] + [a_d[1], a_i[1], a_c[1], a_s[1], f"tensor<{T * rank}xf32>",
                                                 f"tensor<{dp}xi8>", f"tensor<{ds}xi8>", f"tensor<{nb * depth}xi32>"] + [x[1] for x in bufs]
    c.lines.append(f"  kernel.launch @g_dfl_chain[%nb]({', '.join(args)}) : [index]({', '.join(tys)})")
    return "%cout", f"tensor<{nb * depth}xi32>"


def _posb(lib):
    t = lib[lib.index("func.def inline @g_dfl_kv_offset("):]
    return int(re.search(r"%position_bytes = index\.constant (\d+) : offset", t).group(1))


def _stash(c, lib, rows, pages, fill=None):
    """page maps (row r's page i -> physical page r * pages + pages - 1 - i) and an arena; FILL: {(row, pos): (ids16, q16)}."""
    pool = rows * pages * 16
    P = _posb(lib)
    orig = np.zeros(rows * 40 + 64 + rows * pages * 4, np.uint8)
    o64 = orig[:rows * 40].view(np.int64).reshape(rows, 5)
    base = rows * 40 + 64
    for r in range(rows):
        o64[r, 4] = base + r * pages * 4
        orig[base + r * pages * 4: base + (r + 1) * pages * 4].view(np.int32)[:] = [r * pages + pages - 1 - i for i in range(pages)]
    arena = np.zeros(pool * P * 2, np.uint8)
    for (r, pos), (ids, q) in (fill or {}).items():
        off = ((r * pages + pages - 1 - pos // 16) * 16 + pos % 16) * P
        arena[off:off + 64].view(np.int32)[:] = ids
        arena[off + 64:off + 128].view(f32)[:] = q
    return {"origins": c.inp("origins", orig.view(np.int8)), "arena": c.inp("arena", arena.view(np.int8)),
            "ctx": c.lit("ctx", pages * 16), "pool": c.lit("pool", pool)}


def _slot_form(lib):
    """True when the package's DRAFT_REJECT kernels use the slot-form q stash (sampling.STASH_*: %stash at the draft's input slot);
    False for pkg-d29r's page-mapped form (%origins / %arena at (row, position))."""
    return "%stash: buffer" in (_def(lib, "g_head_select_rs") or _def(lib, "g_dfl_chain") or "")


def _qstash(c, tokens, fill=None, nb=0, bs=0):
    """the slot-form q stash for TOKENS input slots (exactly as storage sizes it); FILL: {slot: (ids16, q16)}; NB / BS: also the
    chain's per-block slots (block b at b * BS)."""
    import sampling
    arena = np.zeros(sampling.STASH_ORIGIN + tokens * sampling.STASH_SLOT, np.uint8)
    for s, (ids, q) in (fill or {}).items():
        off = sampling.STASH_ORIGIN + s * sampling.STASH_SLOT
        arena[off:off + 64].view(np.int32)[:] = ids
        arena[off + 64:off + 128].view(f32)[:] = q
    out = {"stash": c.inp("stash", arena.view(np.int8))}
    if nb:
        out["slots"] = c.inp("slots", np.arange(nb, dtype=np.int32) * bs)
    return out


def _rs_extra(c, ep, ids, st):
    """g_head_select_rs's extra (args, types, index count) for the epoch packet EP, input ids IDS and stash ST (either form)."""
    epoch, idsv = c.inp("epoch", _meta(ep)), c.inp("ids", np.array(ids, np.int32))
    if "stash" in st:
        lits = [c.lit("eps", len(ep)), c.lit("ept", len(ids))]
        bufs = [epoch, idsv, st["stash"]]
    else:
        lits = [c.lit("eps", len(ep)), c.lit("ept", len(ids)), st["ctx"], st["pool"]]
        bufs = [epoch, idsv, st["origins"], st["arena"]]
    return [x[0] for x in lits + bufs], [x[1] for x in lits + bufs], len(lits)


def _negtwin(case, a, b):
    """CASE with its input file A replaced by B, named <case>_negcontrol (must FAIL: ktest_verdict exit 3 if it passes)."""
    import ktest_spec
    a, b = a.replace(".npy", ktest_spec.KS + ".npy"), b.replace(".npy", ktest_spec.KS + ".npy")
    t = case
    name = re.search(r"check\.case public @(\w+)", t).group(1)
    assert t.count(a) == 1, a
    return t.replace(f"@{name} ", f"@{name}_negcontrol ", 1).replace(a, b)


def couple_cases(lib, save, rng, cfg):
    out = []
    V = cfg["vocab"]
    CH = (V + 127) // 128
    chain = _def(lib, "g_dfl_chain")
    if not chain or "%dq_sampled" not in chain:
        return out
    stash_needed = "%context_arg" in chain or "%stash: buffer" in chain
    depth, nb = 7, 12
    settings = [(1.0, 0.95, 20), (1.0, 1.0, 0), (0.7, 0.5, 8), (1.3, 0.95, 16)]
    blocks, ids, scores, recs, rows, recs_bad = [], [], [], [], [], []
    for b in range(nb):
        temp, top_p, top_k = settings[b % 4]
        seed, P = int(rng.integers(1, 2 ** 31 - 1)), int(rng.integers(50, 4000))
        blocks.append((_rec(depth + 1, P, temp, 0, 0, top_p, 1, top_k, seed), 3))
        for j in range(depth):
            cid = rng.choice(V, 16, replace=False).astype(np.int32)
            val = (rng.standard_normal(16) * 2.0).astype(f32)
            perm = rng.permutation(16)
            ids.append(cid[perm]); scores.append(val[perm])
            rows.append(_row(CH, V, cid, val))
            recs.append(_rec(1, P + j, temp, 0, 0, top_p, 1, top_k, seed))
    for kind in ("couple_chain", "couple_chain_greedy"):
        c = _Case(kind, save)
        st = (_qstash(c, nb * (depth + 1), nb=nb, bs=depth + 1) if _slot_form(lib) else _stash(c, lib, 1, 260)) if stash_needed else None   # positions up to 4,056 + 8
        if kind == "couple_chain":
            exp_v = _head(c, "", recs, np.array(rows), CH)
            bl = blocks
        else:
            bl = [(_rec(depth + 1, 100 + b, 0.0 if b % 2 == 0 else -0.5, 0, 0, 0.95, 1, 20, 9), 3) for b in range(nb)]   # T < 0: greedy too
            argmax = np.array([int(i[np.argmax(s)]) for i, s in zip(ids, scores)], np.int32)
            exp_v = c.inp("argmax", argmax)
        got = _chain(c, lib, nb, depth, bl, ids, scores, st)
        c.checks.append(f"  check.expect.equal actual({got[0]}) expected({exp_v[0]}) : {got[1]}")
        out.append(c.text())
        if kind == "couple_chain":   # the target keyed one position later: the picks must not all agree
            out.append(_negtwin(out[-1], f'path("couple_chain_meta.npy")', f'path("couple_chain_metan.npy")'))
            save("couple_chain_metan", _meta([r[:1] + [r[1] + 1] + r[2:] for r in recs]))
    return out


def prepare_cases(lib, save, rng, cfg):
    """prepare_keeps_temperature: under a coupled chain g_dfl_prepare copies a proposing span's record into its block record with the
    temperature (word 2) kept (live zeroes it: the chain then draws greedily). Draft buffer checked whole: header, block records,
    delta table. Negative control: live's zeroed temperature as the expectation must FAIL."""
    if "%dq_sampled" not in (_def(lib, "g_dfl_chain") or "") or not _def(lib, "g_dfl_prepare"):
        return []
    depth, blocks, count = 7, 2, 3
    bs = depth + 1
    recs = [_rec(1, 500, 0.7, 0, 0, 0.9, 1, 12, 31), _rec(2, 900, 0.7, 1, 1, 0.95, 1 | 2, 20, 4242), _rec(1, 77, 1.0, 2, 3, 1.0, 1, 0, 5)]
    deltas = [5, -3, 9]
    meta = np.array([count, -5, 0, 0] + [w for r in recs for w in r] + deltas, np.int32)
    ids = np.array([101, 102, 103, 104], np.int32)
    exp = np.zeros(4 + 9 * blocks + blocks, np.int32)
    exp[:4] = [1, -5, 0, 0]
    r = list(recs[1]); r[0], r[4], r[6] = bs, 0, 1
    exp[4:13] = r
    exp[4 + 9 * blocks] = deltas[1]
    c = _Case("prepare_keeps_temperature", save)
    m, i = c.inp("meta", meta), c.inp("ids", ids)
    e = c.inp("expect", exp)
    nd = len(exp)
    c.lines.append(f"  %draft = check.generate.fill value(0) : tensor<{nd}xi32>")
    c.lines.append(f"  %dids = check.generate.fill value(0) : tensor<{blocks * bs}xi32>")
    c.lines.append(f"  %slots = check.generate.fill value(0) : tensor<{blocks}xi32>")
    c.lines.append(f"  %rows = check.generate.fill value(0) : tensor<{4 + 9 * blocks * depth}xi32>")
    lits = [c.lit("sp", count)[0], c.lit("bl", blocks)[0], c.lit("tk", len(ids))[0], c.lit("dp", depth)[0]]
    c.lines.append(f"  kernel.launch @g_dfl_prepare({', '.join(lits)}, {m[0]}, {i[0]}, %draft, %dids, %slots, %rows) : (index, index, index, index, "
                   f"{m[1]}, {i[1]}, tensor<{nd}xi32>, tensor<{blocks * bs}xi32>, tensor<{blocks}xi32>, tensor<{4 + 9 * blocks * depth}xi32>)")
    c.checks.append(f"  check.expect.equal actual(%draft) expected({e[0]}) : tensor<{nd}xi32>")
    t = c.text()
    bad = exp.copy(); bad[4 + 2] = 0
    save("prepare_keeps_temperature_expectn", bad)
    return [t, _negtwin(t, 'path("prepare_keeps_temperature_expect.npy")', 'path("prepare_keeps_temperature_expectn.npy")')]


def head_form_cases(lib, save, rng, cfg):
    if not _def(lib, "g_head_select"):
        return []
    V = cfg["vocab"]
    CH = (V + 127) // 128
    n, P = 8, 300
    lg = (rng.standard_normal((n, CH * 128)) * 2.0).astype(f32)
    lg[:, V:] = -3.0e38
    c = _Case("head_spec_form", save)
    a = _head(c, "p", [_rec(1, P + j, 1.0, 0, 0, 0.95, 1, 20, 4321) for j in range(n)], lg, CH)
    b = _head(c, "s", [_rec(j + 1, P, 1.0, 0, 0, 0.95, 1, 20, 4321) for j in range(n)], lg, CH)
    c.checks.append(f"  check.expect.equal actual({b[0]}) expected({a[0]}) : {a[1]}")
    t = c.text()
    save("head_spec_form_metasn", _meta([_rec(j + 1, P + 1, 1.0, 0, 0, 0.95, 1, 20, 4321) for j in range(n)]))
    return [t, _negtwin(t, 'path("head_spec_form_metas.npy")', 'path("head_spec_form_metasn.npy")')]


def reject_cases(lib, save, rng, cfg):
    if not _def(lib, "g_head_select_rs"):
        return []
    V = cfg["vocab"]
    CH = (V + 127) // 128
    out = []
    # (1) rows verifying no draft: equal to g_head_select's draw
    ep, rows_r, ids, lgs = [], [], [], []
    for s, (width, temp, flags) in enumerate([(1, 1.0, 1 | 4), (3, 1.0, 1), (2, 0.0, 1 | 4), (1, 0.8, 1 | 4)]):
        cur = len(ids); ids += [int(x) for x in rng.integers(0, V, width)]
        ep.append(_rec(width, 40 + s, temp, s, cur, 0.95, flags | (8 << 8), 20, 900 + s))
        n_rows = width if flags & 4 else 1
        for j in range(n_rows):
            rows_r.append(_rec(j + 1 if flags & 4 else width, 40 + s, temp, s, cur, 0.95, 1, 20, 900 + s))
            lgs.append((rng.standard_normal(CH * 128) * 2.0).astype(f32))
    lg = np.array(lgs); lg[:, V:] = -3.0e38
    c = _Case("reject_plain_rows", save)
    st = _qstash(c, len(ids)) if _slot_form(lib) else _stash(c, lib, 4, 4)
    xa, xt, ni = _rs_extra(c, ep, ids, st)
    a = _head(c, "h", rows_r, lg, CH)
    b = _head(c, "r", rows_r, lg, CH, "g_head_select_rs", xa, xt, ni)
    c.checks.append(f"  check.expect.equal actual({b[0]}) expected({a[0]}) : {a[1]}")
    out.append(c.text())
    # (2) width-2 speculative spans: span A has p = q on 10 tokens (a draft among them is accepted); span B's draft has p = 0 and its
    # q has no mass on p's single token T (rejected: the residual is p, so T). Bonus rows hold one token (deterministic).
    ep, rows_r, ids, lgs, fill, sfill, expect, wrong = [], [], [], [], {}, {}, [], []
    for s in range(6):
        P, accept = 60 + 3 * s, s % 2 == 0
        if accept:
            tok = rng.choice(V, 10, replace=False).astype(np.int32)
            val = (rng.standard_normal(10) * 1.5).astype(f32)
            w = np.exp(val.astype(np.float64) - val.max()); p = (w / w.sum()).astype(f32)
            d = int(tok[s % 10])
            q_ids, q = np.concatenate([tok, rng.choice(np.setdiff1d(np.arange(V), tok), 6, replace=False)]).astype(np.int32), np.concatenate([p, np.zeros(6, f32)])
            lg0 = _row(CH, V, tok, val)
        else:
            T = int(rng.integers(0, V))
            q_ids = rng.choice(np.setdiff1d(np.arange(V), [T]), 16, replace=False).astype(np.int32)
            q = np.full(16, 1 / 16, f32)
            d = int(q_ids[3])
            lg0 = _row(CH, V, np.array([T]), np.array([0.5], f32))
        B = int(rng.integers(0, V))
        cur = len(ids); ids += [11, d]
        ep.append(_rec(2, P, 1.0, s % 4, cur, 1.0, 1 | 4 | (8 << 8), 20, 700 + s))
        rows_r += [_rec(1, P, 1.0, s % 4, cur, 1.0, 1, 20, 700 + s), _rec(2, P, 1.0, s % 4, cur, 1.0, 1, 20, 700 + s)]
        lgs += [lg0, _row(CH, V, np.array([B]), np.array([1.0], f32))]
        fill[(s % 4, P + 1)] = (q_ids, q)
        sfill[cur + 1] = (q_ids, q)   # the slot form: the draft's input slot
        expect += [d if accept else T, B]
        wrong += [d, B]
    c = _Case("reject_accept", save)
    st = _qstash(c, len(ids), sfill) if _slot_form(lib) else _stash(c, lib, 4, 8, fill)
    xa, xt, ni = _rs_extra(c, ep, ids, st)
    b = _head(c, "r", rows_r, np.array(lgs), CH, "g_head_select_rs", xa, xt, ni)
    e = c.inp("expect", np.array(expect, np.int32))
    c.checks.append(f"  check.expect.equal actual({b[0]}) expected({e[0]}) : {b[1]}")
    t = c.text()
    save("reject_accept_expectn", np.array(wrong, np.int32))
    out += [t, _negtwin(t, 'path("reject_accept_expect.npy")', 'path("reject_accept_expectn.npy")')]
    out.append(reject_frontier_case(lib, save, rng, cfg))
    return out


def reject_frontier_case(lib, save, rng, cfg):
    """reject_frontier (HRX-like E871): rows that verify no draft must not dereference the page map at their next position.
    Loom 0.2.0 maps a row's pages only up to ceil((position + extent) / 16) (serve/service/text/state.c, epoch growth), so the
    next position start + length of a span whose end falls on a page boundary indexes map[block_count], an entry the runtime never
    uploads for that row (stale, or host-heap garbage after a full-table re-upload). pkg-d29r's g_head_select_rs read the q stash
    through that entry on every sampled row; live faulted (TCP read, PERMISSION_FAULTS 0x3) under two concurrent agents. Rows 1 and
    2 end at position 48 with their page 3 past the frontier and poisoned; row 0 ends
    inside its frontier. Every row verifies no draft, so each must return g_head_select's draw and read nothing out of bounds.
    The poisoned entry names the first page past the case's arena (not a far address: an unsanitized run of the defective text
    reads just past the buffer instead of faulting the GPU), so the case reds only under loom-test --sanitizer=access; the values
    match either way (non-drafted rows ignore what they read). The CPU twin (test_draft_couple.py reject_frontier) reds without a GPU."""
    V = cfg["vocab"]
    CH = (V + 127) // 128
    rows, pages = 4, 4
    poison = 2 * rows * pages        # the arena holds 2 planes of rows * pages pages: the first page past its end
    ep, rows_r, ids, lgs = [], [], [], []
    for s, (row, P, width, flags) in enumerate([(0, 40, 1, 1 | 4), (1, 47, 1, 1 | 4), (2, 45, 3, 1)]):
        cur = len(ids); ids += [int(x) for x in rng.integers(0, V, width)]
        ep.append(_rec(width, P, 1.0, row, cur, 0.95, flags | (8 << 8), 20, 950 + s))
        rows_r.append(_rec(1 if flags & 4 else width, P, 1.0, row, cur, 0.95, 1, 20, 950 + s))
        lgs.append((rng.standard_normal(CH * 128) * 2.0).astype(f32))
    lg = np.array(lgs); lg[:, V:] = -3.0e38
    c = _Case("reject_frontier", save)
    if _slot_form(lib):   # the fixed verifier reads no page map; its stash holds exactly the epoch's input slots, so the last row's
        st = _qstash(c, len(ids))   # cursor + length (one past) leaves the buffer: red under --sanitizer=access only
        xa, xt, ni = _rs_extra(c, ep, ids, st)
        a = _head(c, "h", rows_r, lg, CH)
        b = _head(c, "r", rows_r, lg, CH, "g_head_select_rs", xa, xt, ni)
        c.checks.append(f"  check.expect.equal actual({b[0]}) expected({a[0]}) : {a[1]}")
        return c.text()
    P_bytes = _posb(lib)
    pool = rows * pages * 16
    orig = np.zeros(rows * 40 + 64 + rows * pages * 4, np.uint8)
    o64 = orig[:rows * 40].view(np.int64).reshape(rows, 5)
    base = rows * 40 + 64
    for r in range(rows):
        o64[r, 4] = base + r * pages * 4
        m = [r * pages + pages - 1 - i for i in range(pages)]
        if r in (1, 2):
            m[48 // 16] = poison    # page 3: past rows 1 and 2's frontier (their spans end at position 47)
        orig[base + r * pages * 4: base + (r + 1) * pages * 4].view(np.int32)[:] = m
    st = {"origins": c.inp("origins", orig.view(np.int8)), "arena": c.inp("arena", np.zeros(pool * P_bytes * 2, np.int8)),
          "ctx": c.lit("ctx", pages * 16), "pool": c.lit("pool", pool)}
    xa, xt, ni = _rs_extra(c, ep, ids, st)
    a = _head(c, "h", rows_r, lg, CH)
    b = _head(c, "r", rows_r, lg, CH, "g_head_select_rs", xa, xt, ni)
    c.checks.append(f"  check.expect.equal actual({b[0]}) expected({a[0]}) : {a[1]}")
    return c.text()


def cases(lib, save, rng, ks="", cfg=None):
    import ktest_spec
    ktest_spec.KS = ks
    if not lib or not cfg:
        return []
    return couple_cases(lib, save, rng, cfg) + prepare_cases(lib, save, rng, cfg) + head_form_cases(lib, save, rng, cfg) + reject_cases(lib, save, rng, cfg)
