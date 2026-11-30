"""Static value tests of the drafter levers of HRX-like draft-1129 (design: W/static-1129/draft-1129/DESIGN.md): coupled drafts
(DRAFT_COUPLE=quantile | gumbel) and sampled drafts + rejection sampling (DRAFT_REJECT=1), on kit/loomsim.py, over the kernels
as the packages serve them (each package's program/llm.loom, built by common/build.sh with the switch; rules section 2, E230).
The vocabulary of g_head_select is shrunk to VS tokens by rewriting its size constants (the scan is the same code over fewer
columns); the DFlash2 selector's transition term is zeroed by setting its group count to 0 (the selector weights' format
kernels are not under test: the coupling acts on the scores after them). Recurrence each case prevents:
- couple_identical_{quantile,gumbel}: when the drafter's cut distribution equals the target's, the drafter's pick IS the target's
  draw at that position, every seed (the coupling's contract; a drafter that keys another position, sorts its candidates
  differently, cuts top-k / top-p differently or ranks without the target's noise drafts tokens the target would not draw);
- greedy_unchanged: temperature 0 keeps the argmax chain (live's) and the target's argmax (a coupled drafter or a Gumbel
  target that leaks into greedy requests changes every greedy output and acceptance);
- plain_vs_spec_{off,quantile,gumbel}: on a toy model (logits a hash of the last tokens and the position), plain decode and
  speculative decode (the chain drafts, the verifier draws each drafted position, the longest equal prefix is kept) emit the same
  tokens at the same seed at T 1.0 / top-p 0.95 / top-k 20 (the exactness every EXACT gate relies on, E189);
- gumbel_distribution: the Gumbel target samples the truncated softmax (top-k, top-p) it replaces: chi-square over seeds
  (a Gumbel draw that keeps tokens past top-p, or flips the noise sign, samples another distribution);
- reject_distribution: DRAFT_REJECT's verifier outputs the target's distribution p whatever the drafter's q (chi-square over
  seeds; the deliberately wrong residual (draw the correction from p, not max(0, p - q)) must fail), accepts at the rate
  sum min(p, q), and leaves every row that is not a drafted position with plain decode's draw (bit-equal);
- reject_stash: the chain stores the distribution it drew from (ids in its sorted order, kept probabilities) where the verifier
  reads it (a stash of another position or of uncut weights makes the residual wrong: inexact in distribution).
- reject_epoch: one epoch with the program's own bindings (kit/stash_bind.py resolves each kernel's q operand to its @epoch
  allocation, distinct allocations are distinct arrays): the chain's q must reach the verifier (HRX-like E872: pkg-d29r wrote q into
  the drafter cache and read the target arena, so q(d) = 0 and the verifier accepted every draft in p's kept set; served acceptance
  0.52-0.60 against ~0.41). Accept rate sum min(p, q) and chi-square against p.
- reject_frontier: rows that verify no draft read no page-map entry past their row's frontier and no id past the epoch's
  (HRX-like E871: pkg-d29r read the q stash at start + length on every sampled row; Loom leaves that map entry unmaintained when
  the span ends on a page boundary, and live faulted under two concurrent agents). loomsim's check_access is the bounds check.
usage: python3 test_draft_couple.py [--mutants] [--only NAME]   (exit 1 on a failure; packages: env PKG_OFF / PKG_QUANTILE /
PKG_GUMBEL / PKG_REJECT, default W's pkg-k3c4 / pkg-d29q / pkg-d29g / pkg-d29r). --mutants runs each guard's mutant: every one
must turn its case red (the output is the mutation table)."""
import argparse
import hashlib
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loomsim  # noqa: E402
import sampling  # noqa: E402  the q stash layout (STASH_ORIGIN / STASH_SLOT / STASH)
import stash_bind  # noqa: E402  resolves a kernel operand to the @epoch allocation it binds

def _work():
    """the work dir holding the packages: $WORK, else WORK= in the machine env (common/env.sh's file)"""
    if os.environ.get("WORK"):
        return os.environ["WORK"]
    env = os.path.expanduser(os.environ.get("LSK_ENV", "~/.config/loom-strix-kits/env"))
    for line in open(env) if os.path.exists(env) else []:
        if line.startswith("WORK="):
            return line.split("=", 1)[1].strip().strip('"')
    sys.exit("test_draft_couple: set WORK (or PKG_OFF / PKG_QUANTILE / PKG_GUMBEL / PKG_REJECT): the packages' directory")


W = _work()
PKG = {"off": os.environ.get("PKG_OFF", f"{W}/pkg-k3c4"), "quantile": os.environ.get("PKG_QUANTILE", f"{W}/pkg-d29q"),
       "gumbel": os.environ.get("PKG_GUMBEL", f"{W}/pkg-d29g"), "reject": os.environ.get("PKG_REJECT", f"{W}/pkg-d29r")}
VS, CS = 256, 2          # shrunk vocabulary (columns) and chunks of g_head_select
FAILS = []
f32 = np.float32


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)
    return ok


_TEXT = {}


def program(arm):
    if arm not in _TEXT:
        _TEXT[arm] = open(os.path.join(PKG[arm], "program", "llm.loom")).read()
    return _TEXT[arm]


def kernel(arm, name):
    t = program(arm)
    a = t.index(f'kernel.def export("{name}") @{name}(')
    a = t.rindex("\n", 0, a) + 1
    return t[a:t.index("\n}\n", t.index("kernel.return", a)) + 3]


def shrink_head(text):
    """g_head_select(_rs) over VS columns and CS chunks instead of the model's vocabulary."""
    V = int(re.search(r"%vocab = index\.constant (\d+) : index", text).group(1))
    C = int(re.search(r"%chunks = index\.constant (\d+) : index", text).group(1))
    subs = [(f"%vocab = index.constant {V} : index", f"%vocab = index.constant {VS} : index"),
            (f"range(%v, 0, {V - 1})", f"range(%v, 0, {VS - 1})"), (f"x{C * 128}xf32>", f"x{CS * 128}xf32>"),
            (f"%chunks = index.constant {C} : index", f"%chunks = index.constant {CS} : index"),
            (f"range(%c, 0, {C - 1})", f"range(%c, 0, {CS - 1})"), (f"x{C}x2xi32>", f"x{CS}x2xi32>")]
    for a, b in subs:
        assert a in text, f"shrink_head: {a!r} not in the kernel"
        text = text.replace(a, b)
    return text


def no_transition(text):
    a = "%group_c = index.constant 8 : index"
    assert text.count(a) == 1, "g_dfl_chain: the selector's group count line moved"
    return text.replace(a, "%group_c = index.constant 0 : index")


def fbits(x):
    return int(np.array([x], f32).view(np.int32)[0])


def record(length, position, temp, row, cursor, top_p, flags, top_k, seed):
    return [length, position, fbits(temp), row, cursor, fbits(top_p), flags, top_k, seed]


# ---------------------------------------------------------------------------------------------------------------- kernels
def run_head(text, recs, logits, eos=-5, extra=None, check_access=False):
    """g_head_select(_rs) over rows: recs [n][9], logits [n][VS] (f32). Returns the n drawn tokens."""
    n = len(recs)
    meta = np.array([n, eos, 0, 0] + [w for r in recs for w in r], np.int32)
    lg = np.full((n, CS * 128), -3.0e38, f32)
    lg[:, :VS] = logits
    part = np.zeros((n, CS, 2), np.int32)
    for i in range(n):           # greedy partials: (max bits, argmax) per 128-column chunk
        for c in range(CS):
            sl = lg[i, c * 128:(c + 1) * 128]
            j = int(np.argmax(sl))
            part[i, c] = (fbits(sl[j]), c * 128 + j)
    out = np.full(n, -7, np.int32)
    bufs = {"metadata": meta, "partials": part.reshape(-1), "logits": lg.reshape(-1), "outputs": out}
    sc = {"spans_arg": n}
    if extra:
        bufs.update(extra["bufs"]); sc.update(extra["scalars"])
    loomsim.run(text, bufs, sc, (n, 1, 1), 256, funcs=extra.get("funcs", "") if extra else "", check_access=check_access)
    return out


def slot_form(text):
    """True for the fixed q stash (a %stash buffer at the draft's input slot, sampling.STASH_*); False for pkg-d29r's page-map form
    (%origins / %arena at (row, position))."""
    return "%stash: buffer" in text


def run_chain(text, blocks, depth, cand_ids, cand_scores, stash=None, slots=None):
    """g_dfl_chain over blocks: blocks = [(record9, anchor)], cand_* [blocks * depth][16]. Returns proposals [blocks][depth].
    STASH: the q stash buffers (new_stash / new_qstash); SLOTS: block b's verifier slot (default b * (depth + 1), the slot form)."""
    nb = len(blocks)
    bs = depth + 1
    draft = np.array([nb, -5, 0, 0] + [w for r, _ in blocks for w in r], np.int32)
    dids = np.full(nb * bs, 7, np.int32)
    for b, (_, a) in enumerate(blocks):
        dids[b * bs] = a
    tokens = nb * bs
    out = np.full(nb * depth, -7, np.int32)
    bufs = {"draft": draft, "draft_ids": dids, "ids": np.asarray(cand_ids, np.int32).reshape(-1),
            "scores": np.asarray(cand_scores, f32).reshape(-1), "hidden": np.zeros(tokens * 8 * 32, f32),
            "pred": np.zeros(16, np.int8), "succ": np.zeros(16, np.int8), "out": out}
    sc = {"blocks_arg": nb, "depth_arg": depth, "tokens_arg": tokens, "block_tokens": bs}
    funcs = ""
    if slot_form(text):   # the fixed chain: q at the verifier slot of the committed stash
        stash = new_qstash(nb * bs) if stash is None else stash
        bufs.update(stash=stash["stash"], slots=np.asarray(slots if slots is not None else [b * bs for b in range(nb)], np.int32))
    elif "%context_arg" in text:   # pkg-d29r's chain stores q in the page-mapped arena
        stash = new_stash("reject") if stash is None else stash
        bufs.update(origins=stash["origins"], arena=stash["arena"])
        sc.update(context_arg=stash["context"], pool_arg=stash["pool"])
        funcs = stash["funcs"]
    loomsim.run(text, bufs, sc, (nb, 1, 1), 128, funcs=funcs)
    return out.reshape(nb, depth)


def kv_funcs(arm):
    t = program(arm)
    a = t.index("func.def inline @g_dfl_kv_offset(")
    return t[a:t.index("\n}\n", a) + 3]


def posb(arm):
    return int(re.search(r"%position_bytes = index\.constant (\d+) : offset", kv_funcs(arm)).group(1))


def new_stash(arm, rows=2, pages=8):
    """page maps (row r's page i -> physical page r * pages + pages - 1 - i: scattered on purpose) and a zero arena."""
    pool = rows * pages * 16
    orig = np.zeros(rows * 40 + 64 + rows * pages * 4, np.uint8)
    o64 = orig[:rows * 40].view(np.int64).reshape(rows, 5)
    base = rows * 40 + 64
    for r in range(rows):
        o64[r, 4] = base + r * pages * 4
        orig[base + r * pages * 4: base + (r + 1) * pages * 4].view(np.int32)[:] = [r * pages + pages - 1 - i for i in range(pages)]
    return {"origins": orig, "arena": np.zeros(pool * posb(arm) * 2, np.uint8), "context": pages * 16, "pool": pool,
            "funcs": kv_funcs(arm), "pages": pages, "rows": rows}


def new_qstash(tokens):
    """the slot-form q stash: the committed allocation's stash region for TOKENS input slots (zero), exactly as large as storage
    makes it (sampling.STASH_ORIGIN + tokens x STASH_SLOT), so a slot past the epoch's inputs reads outside it."""
    return {"stash": np.zeros(sampling.STASH_ORIGIN + tokens * sampling.STASH_SLOT, np.uint8), "tokens": tokens}


def qslot(st, slot):
    """(ids[16] view, probs[16] view) of slot SLOT in a slot-form stash."""
    off = sampling.STASH_ORIGIN + slot * sampling.STASH_SLOT
    return st["stash"][off:off + 64].view(np.int32), st["stash"][off + 64:off + 128].view(f32)


def stash_read(st, arm, row, pos):
    """(ids[16], probs[16]) the chain stored for (row, pos) (page-map form)."""
    pages = st["pages"]
    phys = row * pages + pages - 1 - pos // 16
    off = (phys * 16 + pos % 16) * posb(arm)
    words = st["arena"][off:off + 128]
    return words[:64].view(np.int32).copy(), words[64:].view(f32).copy()


# ------------------------------------------------------------------------------------------------------- reference model
def cut(values, temp, top_k, top_p, n):
    """(order, probs) of the target's draw over values (sorted desc, ties lower index): top-k (k <= n), top-p kept prefix."""
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))[:n]
    k = min(top_k, n) if top_k > 0 else n
    v = np.array([values[i] for i in order[:k]], np.float64)
    w = np.exp((v - v[0]) / temp)
    mass = min(top_p, 1.0) * w.sum() if top_p > 0 else w.sum()
    keep, acc = 0, 0.0
    for x in w:
        keep += 1
        acc += x
        if acc >= mass:
            break
    p = np.zeros(len(order))
    p[:keep] = w[:keep] / w[:keep].sum()
    return order, p


def toy_logits(prefix, t, salt=0):
    h = hashlib.sha256(repr((tuple(prefix[-3:]), t, salt)).encode()).digest()
    return (np.random.default_rng(int.from_bytes(h[:8], "little")).standard_normal(VS) * 2.5).astype(f32)


# ----------------------------------------------------------------------------------------------------------------- cases
def case_couple_identical(mode, head, chain, label=None):
    """chain pick == the target's draw when both see the same 16 candidates (the rest of the target's row at -1e30)."""
    rng = np.random.default_rng(29)
    depth, nb = 7, 12
    settings = [(1.0, 0.95, 20), (1.0, 1.0, 0), (0.7, 0.5, 8), (1.3, 0.95, 16)]
    blocks, ids, scores, recs, rows = [], [], [], [], []
    for b in range(nb):
        temp, top_p, top_k = settings[b % len(settings)]
        seed, P = int(rng.integers(1, 2 ** 31 - 1)), int(rng.integers(50, 4000))
        blocks.append((record(depth + 1, P, temp, 0, 0, top_p, 1, top_k, seed), 3))
        for j in range(depth):
            cid = rng.choice(VS, 16, replace=False).astype(np.int32)
            val = (rng.standard_normal(16) * 2.0).astype(f32)
            if j == 2:
                val[5] = val[9]          # a tie: the lower id comes first in both orders
            perm = rng.permutation(16)   # the chain's candidates arrive in any order
            ids.append(cid[perm]); scores.append(val[perm])
            row = np.full(VS, -1.0e30, f32)
            row[cid] = val
            rows.append(row)
            recs.append(record(1, P + j, temp, 0, 0, top_p, 1, top_k, seed))   # plain decode's record: draws at P + j + 1
    got = run_chain(chain, blocks, depth, ids, scores).reshape(-1)
    want = run_head(head, recs, np.array(rows))
    n = int((got == want).sum())
    return check(label or f"couple_identical_{mode}", n == len(want), f"{n} / {len(want)} drafted picks equal the target's draw")


def case_greedy_unchanged(arm, head_off, head, chain_off, chain):
    rng = np.random.default_rng(7)
    depth, nb = 7, 4
    blocks, ids, scores = [], [], []
    for b in range(nb):
        # greedy is temperature <= 0 (both kernels' %greedy): T = -0.5 straddles it with a draw that is NOT the argmax (inv_t < 0
        # reverses the order), so a chain whose greedy guard is dropped shows (M4); at T = 0 the draw degenerates to the argmax
        blocks.append((record(depth + 1, 100 + b, 0.0 if b % 2 == 0 else -0.5, 0, 0, 0.95, 1, 20, 1234 + b), 3))
        for j in range(depth):
            ids.append(rng.choice(VS, 16, replace=False).astype(np.int32)); scores.append((rng.standard_normal(16) * 2).astype(f32))
    a = run_chain(chain_off, blocks, depth, ids, scores)
    b_ = run_chain(chain, blocks, depth, ids, scores)
    ok = check(f"greedy_unchanged_chain_{arm}", np.array_equal(a, b_), f"{int((a == b_).sum())} / {a.size} equal to live's chain")
    lg = (rng.standard_normal((6, VS)) * 2).astype(f32)
    recs = [record(1, 40 + i, 0.0 if i % 2 == 0 else -0.5, 0, 0, 0.95, 1, 20, 99) for i in range(6)]
    x, y = run_head(head_off, recs, lg), run_head(head, recs, lg)
    return check(f"greedy_unchanged_head_{arm}", np.array_equal(x, y), f"{x.tolist()} vs {y.tolist()}") and ok


def decode(head, chain, seed, n_out, spec, temp=1.0, top_p=0.95, top_k=20, depth=7):
    """Toy decode from a fixed prompt: plain (one draw per position) or speculative (chain drafts, verifier rows, longest
    equal prefix kept, then the first unequal draw). Returns (tokens, verify steps)."""
    seq = [5, 17, 42]
    steps = 0
    while len(seq) - 3 < n_out:
        P = len(seq) - 1              # the anchor (last token) sits at position P; the next draw is at P + 1
        if not spec:
            tok = run_head(head, [record(1, P, temp, 0, 0, top_p, 1, top_k, seed)], toy_logits(seq, P + 1)[None])[0]
            seq.append(int(tok))
            continue
        # drafter: row j's candidates = top-16 of a noisy copy of the target at P + j + 1 given the target's argmax path
        guess, ids, scores = list(seq), [], []
        for j in range(depth):
            dl = toy_logits(guess, P + j + 1) + (np.random.default_rng(seed * 1000 + P * 10 + j).standard_normal(VS) * 1.0).astype(f32)
            top = np.argsort(-dl, kind="stable")[:16]
            ids.append(top.astype(np.int32)); scores.append(dl[top])
            guess.append(int(np.argmax(toy_logits(guess, P + j + 1))))
        drafts = run_chain(chain, [(record(depth + 1, P, temp, 0, 0, top_p, 1, top_k, seed), seq[-1])], depth, ids, scores)[0]
        inp = seq + [int(d) for d in drafts]
        rows = [toy_logits(inp[:P + 1 + j], P + j + 1) for j in range(depth + 1)]
        recs = [record(j + 1, P, temp, 0, 0, top_p, 1, top_k, seed) for j in range(depth + 1)]   # g_spec_rows' rows
        pred = run_head(head, recs, np.array(rows))
        steps += 1
        for j in range(depth + 1):
            seq.append(int(pred[j]))
            if j == depth or pred[j] != drafts[j]:
                break
    return seq[3:3 + n_out], steps


def case_plain_vs_spec(arm, head, chain, seeds=(1, 77, 2026), n_out=40):
    ok, toks, steps = True, 0, 0
    for s in seeds:
        a, _ = decode(head, chain, s, n_out, False)
        b, st = decode(head, chain, s, n_out, True)
        ok &= a == b
        toks += n_out; steps += st
    return check(f"plain_vs_spec_{arm}", ok, f"seeds {list(seeds)}, {n_out} tokens each; toy tokens / verify step {toks / max(steps, 1):.2f}")


def chi2(counts, p):
    """(statistic, dof, p-value) of counts against probabilities p (cells with p > 0)."""
    from math import exp, lgamma, log
    n = counts.sum()
    m = p > 0
    stat = float((((counts[m] - n * p[m]) ** 2) / (n * p[m])).sum())
    k = int(m.sum()) - 1
    extra = int(counts[~m].sum())
    if extra:
        return stat, k, 0.0
    # upper tail of chi-square(k) by the regularised gamma series / continued fraction
    a, x = k / 2.0, stat / 2.0
    if x < a + 1:
        s, term, ap = 1.0 / a, 1.0 / a, a
        for _ in range(500):
            ap += 1; term *= x / ap; s += term
        lower = s * exp(-x + a * log(x) - lgamma(a))
        return stat, k, max(0.0, 1.0 - lower)
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)
    h = d
    for i in range(1, 500):
        an = -i * (i - a); b += 2
        d = an * d + b; d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c; c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d; h *= d * c
    return stat, k, h * exp(-x + a * log(x) - lgamma(a))


def case_gumbel_distribution(head, n=3000, label="gumbel_distribution"):
    rng = np.random.default_rng(11)
    row = (rng.standard_normal(VS) * 1.5).astype(f32)
    temp, top_p, top_k = 1.0, 0.95, 20
    recs = [record(1, 1000 + i, temp, 0, 0, top_p, 1, top_k, 4242) for i in range(n)]
    got = run_head(head, recs, np.repeat(row[None], n, 0))
    order, p = cut(row.tolist(), temp, top_k, top_p, 64)
    counts = np.zeros(len(order))
    pos = {t: i for i, t in enumerate(order)}
    stray = sum(1 for g in got if int(g) not in pos)
    for g in got:
        if int(g) in pos:
            counts[pos[int(g)]] += 1
    stat, k, pv = chi2(counts, p)   # a draw in a candidate cell past top-p (p = 0) gives p-value 0
    cut_out = int(counts[np.asarray(p) == 0].sum())
    return check(label, stray == 0 and pv > 1e-3, f"chi2 {stat:.1f} dof {k} p {pv:.3g}, {stray} draws outside the top-k candidates, "
                 f"{cut_out} past top-p, n {n}")


def rs_setup(arm, n, temp=1.0, top_p=0.95, top_k=20, seed0=500, slot=False):
    """n speculative spans of width 2 (row 0 verifies a draft, row 1 is the bonus row) + one known span; p: one shrunk row; q: a
    drafter distribution over 16 candidates (half inside p's kept set) stored in each span's stash; drafts d ~ q (numpy)."""
    rng = np.random.default_rng(3)
    row = (rng.standard_normal(VS) * 1.5).astype(f32)
    order, p = cut(row.tolist(), temp, top_k, top_p, 64)
    kept = [order[i] for i in range(len(order)) if p[i] > 0]
    qids = np.array(kept[:8] + [int(x) for x in rng.choice([i for i in range(VS) if i not in kept], 8, replace=False)], np.int32)
    qw = np.exp(rng.standard_normal(16) * 1.2)
    qp = (qw / qw.sum()).astype(f32)
    st = new_stash(arm, rows=5, pages=4)      # spans share 4 KV rows: every span stores the same q, so a shared slot is harmless
    ep_recs, rows_recs, ids, at = [], [], [], []
    drng = np.random.default_rng(seed0)
    for s in range(n):
        P = 30 + (s % 5)
        d = int(drng.choice(qids, p=qp.astype(np.float64) / qp.sum()))
        cur = len(ids)
        ids += [9, d]
        r = s % 4
        ep_recs.append(record(2, P, temp, r, cur, top_p, 1 | 4 | (8 << 8), top_k, seed0 + s))
        rows_recs += [record(1, P, temp, r, cur, top_p, 1, top_k, seed0 + s), record(2, P, temp, r, cur, top_p, 1, top_k, seed0 + s)]
        at.append((r, P + 1, cur + 1))
    cur = len(ids)
    ids += [11, 12, 13]
    ep_recs.append(record(3, 7, temp, 4, cur, top_p, 1, top_k, 77))            # a known span: its one row draws plainly
    rows_recs.append(record(3, 7, temp, 4, cur, top_p, 1, top_k, 77))
    epoch = np.array([n + 1, -5, 0, 0] + [w for r in ep_recs for w in r], np.int32)
    if slot:   # the fixed verifier: q at the draft's input slot (cursor + 1) of the committed stash
        qs = new_qstash(len(ids))
        for _, _, s in at:
            sid, sq = qslot(qs, s)
            sid[:] = qids; sq[:] = qp
        extra = {"bufs": {"epoch": epoch, "ids": np.array(ids, np.int32), "stash": qs["stash"]},
                 "scalars": {"ep_spans_arg": n + 1, "ep_tokens_arg": len(ids)}}
        return row, order, p, qids, qp, rows_recs, extra
    for r, pos, _ in at:
        sid, sq = stash_slot(st, arm, r, pos)
        sid[:] = qids; sq[:] = qp
    extra = {"bufs": {"epoch": epoch, "ids": np.array(ids, np.int32), "origins": st["origins"], "arena": st["arena"]},
             "scalars": {"ep_spans_arg": n + 1, "ep_tokens_arg": len(ids), "ep_context_arg": st["context"], "ep_pool_arg": st["pool"]},
             "funcs": st["funcs"]}
    return row, order, p, qids, qp, rows_recs, extra


def stash_slot(st, arm, row, pos):
    pages = st["pages"]
    phys = row * pages + pages - 1 - pos // 16
    off = (phys * 16 + pos % 16) * posb(arm)
    return st["arena"][off:off + 64].view(np.int32), st["arena"][off + 64:off + 128].view(f32)


def case_reject(rs, head, n=1200, label="reject_distribution"):   # ~1.2 s per span on loomsim
    row, order, p, qids, qp, recs, extra = rs_setup("reject", n, slot=slot_form(rs))
    rows = np.repeat(row[None], len(recs), 0)
    got = run_head(rs, recs, rows, extra=extra)
    plain = run_head(head, recs, rows)
    drafted = got[0:2 * n:2]
    pos = {t: i for i, t in enumerate(order)}
    counts = np.zeros(len(order))
    stray = 0
    for g in drafted:
        if int(g) in pos:
            counts[pos[int(g)]] += 1
        else:
            stray += 1
    stat, k, pv = chi2(counts, p)
    qmap = {int(i): float(x) for i, x in zip(qids, qp)}
    accept_exp = sum(min(p[i], qmap.get(t, 0.0)) for i, t in enumerate(order))
    drafts = extra["bufs"]["ids"][1:2 * n:2]
    acc = float((drafted == drafts).mean())
    same_plain = np.array_equal(got[1:2 * n:2], plain[1:2 * n:2]) and got[-1] == plain[-1]
    ok = check(label, stray == 0 and pv > 1e-3, f"chi2 {stat:.1f} dof {k} p {pv:.3g}, {stray} outside p's kept set, n {n}; "
               f"accepted {acc:.3f} vs sum min(p, q) {accept_exp:.3f}")
    ok &= check(label + "_accept_rate", abs(acc - accept_exp) < 4 * np.sqrt(accept_exp * (1 - accept_exp) / n),
                f"{acc:.3f} vs {accept_exp:.3f} (4 sigma)")
    ok &= check(label + "_plain_rows", bool(same_plain), "bonus rows and the known span's row keep plain decode's draw")
    return ok


def case_reject_stash(chain, label="reject_stash"):
    rng = np.random.default_rng(5)
    depth = 7
    slot = slot_form(chain)
    st = new_qstash(40) if slot else new_stash("reject", rows=2, pages=4)
    temp, top_p, top_k, P, S = 1.0, 0.9, 12, 21, 13   # S: the block's verifier slot (its span's cursor); drafts at S + 1 .. S + depth
    blocks = [(record(depth + 1, P, temp, 1, 0, top_p, 1, top_k, 31), 3)]
    ids, scores = [], []
    for j in range(depth):
        ids.append(rng.choice(VS, 16, replace=False).astype(np.int32)); scores.append((rng.standard_normal(16) * 2).astype(f32))
    drafts = run_chain(chain, blocks, depth, ids, scores, stash=st, slots=[S])[0]
    ok, worst = True, 0.0
    for j in range(depth):
        order, q = cut(scores[j].tolist(), temp, top_k, top_p, 16)
        sid, sq = qslot(st, S + j + 1) if slot else stash_read(st, "reject", 1, P + j + 1)
        ok &= list(sid) == [int(ids[j][i]) for i in order]
        worst = max(worst, float(np.abs(sq - q).max()))
        ok &= int(drafts[j]) in [int(ids[j][i]) for i, x in zip(order, q) if x > 0]
    return check(label, ok and worst < 1e-5, f"7 positions: stored ids in sorted order, probabilities within {worst:.1e} of the cut q"
                 + (f", at slots {S + 1}..{S + depth}" if slot else ""))


def case_reject_frontier(rs, head, label="reject_frontier"):
    """Rows that verify no draft read nothing past their row's frontier (HRX-like E871; the GPU twin is ktest_couple.py
    reject_frontier_case, same layout). Loom 0.2.0 maps a row's pages up to ceil((position + extent) / 16) per epoch, so the next
    position of a span ending on a page boundary indexes a map entry Loom never uploads; pkg-d29r's verifier read the q stash through
    it on every sampled row and live faulted under two concurrent agents. Rows 1 and 2 end at position 47 with map entry 3 poisoned
    (physical page 2^27 - 1); every row must keep plain decode's draw and every access stay inside its buffer (loomsim check_access)."""
    rng = np.random.default_rng(11)
    st = new_stash("reject", rows=4, pages=4)
    m32 = st["origins"].view(np.int32)
    base = (4 * 40 + 64) // 4
    for r in (1, 2):
        m32[base + r * 4 + 48 // 16] = (1 << 27) - 1
    ep, recs, ids = [], [], []
    for s, (row, P, width, flags) in enumerate([(0, 40, 1, 1 | 4), (1, 47, 1, 1 | 4), (2, 45, 3, 1)]):
        cur = len(ids); ids += [int(x) for x in rng.integers(0, VS, width)]
        ep.append(record(width, P, 1.0, row, cur, 0.95, flags | (8 << 8), 20, 950 + s))
        recs.append(record(1 if flags & 4 else width, P, 1.0, row, cur, 0.95, 1, 20, 950 + s))
    rows = (rng.standard_normal((3, VS)) * 2.0).astype(f32)
    epoch = np.array([3, -5, 0, 0] + [w for r in ep for w in r], np.int32)
    if slot_form(rs):   # the slot-form stash holds exactly the epoch's input slots: a read at cursor + length on the last row leaves it
        extra = {"bufs": {"epoch": epoch, "ids": np.array(ids, np.int32), "stash": new_qstash(len(ids))["stash"]},
                 "scalars": {"ep_spans_arg": 3, "ep_tokens_arg": len(ids)}}
    else:
        extra = {"bufs": {"epoch": epoch, "ids": np.array(ids, np.int32), "origins": st["origins"], "arena": st["arena"]},
                 "scalars": {"ep_spans_arg": 3, "ep_tokens_arg": len(ids), "ep_context_arg": st["context"], "ep_pool_arg": st["pool"]},
                 "funcs": st["funcs"]}
    try:
        got = run_head(rs, recs, rows, extra=extra, check_access=True)
    except loomsim.AccessError as e:
        return check(label, False, str(e))
    plain = run_head(head, recs, rows)
    return check(label, np.array_equal(got, plain), f"3 rows (rows 0 / 1 / 2) keep plain decode's draw, no access past the frontier: {got} vs {plain}")


def epoch_bindings(arm, cmd, kernel, stage, params):
    """{kernel parameter: the @epoch argument it binds} in PKG[arm]'s program (kit/stash_bind.py: kernel launch -> command parameter
    -> runner call -> @epoch argument)."""
    prog = os.path.join(PKG[arm], "program")
    return {q: stash_bind.resolve(prog, cmd, kernel, q, stage)[0] for q in params}


def case_reject_epoch(chain, rs, head, arm="reject", n=240, bind=None, label="reject_epoch"):
    """One epoch as the program binds it (HRX-like E872): @llm_dflash_propose's chain draws each span's draft from the drafter's
    16 candidates and stores q into the buffers its launch resolves to; @llm_verify's g_head_select_rs reads q from the buffers ITS
    launch resolves to. Each distinct @epoch allocation is its own array: the writer's starts zeroed, any other one holds target bytes
    (random), as the target arena does. pkg-d29r's chain writes the drafter cache and its head reads the target arena, so q(d) = 0 and
    every draft inside p's kept set is accepted: the accept rate is q's mass on p's kept set, not sum min(p, q), and the outputs follow
    q, not p. BIND: {"writer": {...}, "reader": {...}} overrides the program's bindings (the mutant)."""
    slot = slot_form(rs)
    assert slot_form(chain) == slot, "chain and verifier from different stash forms"
    params = ["%stash"] if slot else ["%origins", "%arena"]
    wb = (bind or {}).get("writer") or epoch_bindings(arm, "llm_dflash_propose", "g_dfl_chain", "%pstage", params)
    rb = (bind or {}).get("reader") or epoch_bindings(arm, "llm_verify", "g_head_select_rs", "%vstage", params)
    rng = np.random.default_rng(17)
    temp, top_p, top_k, depth = 1.0, 0.95, 20, 1
    row = (rng.standard_normal(VS) * 1.5).astype(f32)
    order, p = cut(row.tolist(), temp, top_k, top_p, 64)
    kept = [order[i] for i in range(len(order)) if p[i] > 0]
    # q: 8 of p's least likely kept tokens and 8 tokens p cuts, the inside ones heavy: sum min(p, q) is far below q's mass on kept
    cids = np.array(kept[-8:] + [int(x) for x in rng.choice([i for i in range(VS) if i not in kept], 8, replace=False)], np.int32)
    cscore = np.concatenate([rng.standard_normal(8) * 0.3 + 1.0, rng.standard_normal(8) * 0.3]).astype(f32)
    qorder, q = cut(cscore.tolist(), temp, top_k, top_p, 16)
    qmap = {int(cids[i]): float(x) for i, x in zip(qorder, q)}
    ntok = 2 * n + 3
    st = new_stash("reject", rows=5, pages=4) if not slot else None
    E = {}
    for name in sorted(set(wb.values()) | set(rb.values())):
        tables = not slot and name in (wb["%origins"], rb["%origins"])
        if tables:
            E[name] = st["origins"].copy()       # Loom uploads the same page ids to both tables
        elif name in wb.values():
            E[name] = np.zeros(new_qstash(ntok)["stash"].size if slot else st["arena"].size, np.uint8)
        else:
            E[name] = rng.integers(0, 256, new_qstash(ntok)["stash"].size if slot else st["arena"].size).astype(np.uint8)
    blocks, recs, ep, slots = [], [], [], []
    for s in range(n):
        P, r = 30 + (s % 5), s % 4
        blocks.append((record(depth + 1, P, temp, r, 2 * s, top_p, 1, top_k, 700 + s), 9))
        slots.append(2 * s)
    wst = {"stash": E[wb["%stash"]]} if slot else dict(st, origins=E[wb["%origins"]], arena=E[wb["%arena"]])
    drafts = run_chain(chain, blocks, depth, [cids] * n, [cscore] * n, stash=wst, slots=slots)[:, 0]
    ids = []
    for s in range(n):
        P, r = 30 + (s % 5), s % 4
        cur = len(ids); ids += [9, int(drafts[s])]
        ep.append(record(2, P, temp, r, cur, top_p, 1 | 4 | (8 << 8), top_k, 700 + s))
        recs += [record(1, P, temp, r, cur, top_p, 1, top_k, 700 + s), record(2, P, temp, r, cur, top_p, 1, top_k, 700 + s)]
    cur = len(ids); ids += [11, 12, 13]
    ep.append(record(3, 7, temp, 4, cur, top_p, 1, top_k, 77)); recs.append(record(3, 7, temp, 4, cur, top_p, 1, top_k, 77))
    epoch = np.array([n + 1, -5, 0, 0] + [w for x in ep for w in x], np.int32)
    if slot:
        extra = {"bufs": {"epoch": epoch, "ids": np.array(ids, np.int32), "stash": E[rb["%stash"]]},
                 "scalars": {"ep_spans_arg": n + 1, "ep_tokens_arg": len(ids)}}
    else:
        extra = {"bufs": {"epoch": epoch, "ids": np.array(ids, np.int32), "origins": E[rb["%origins"]], "arena": E[rb["%arena"]]},
                 "scalars": {"ep_spans_arg": n + 1, "ep_tokens_arg": len(ids), "ep_context_arg": st["context"], "ep_pool_arg": st["pool"]},
                 "funcs": st["funcs"]}
    rows = np.repeat(row[None], len(recs), 0)
    got = run_head(rs, recs, rows, extra=extra)
    drafted = got[0:2 * n:2]
    pos = {tk: i for i, tk in enumerate(order)}
    counts = np.zeros(len(order))
    stray = 0
    for g in drafted:
        if int(g) in pos:
            counts[pos[int(g)]] += 1
        else:
            stray += 1
    stat, k, pv = chi2(counts, p)
    acc = float((drafted == drafts).mean())
    exp_acc = sum(min(p[i], qmap.get(tk, 0.0)) for i, tk in enumerate(order))
    q_on_kept = sum(x for tk, x in qmap.items() if tk in kept)
    in_q = bool(all(int(d) in qmap and qmap[int(d)] > 0 for d in drafts))
    where = f"writer {sorted(wb.items())} reader {sorted(rb.items())}"
    ok = check(label, stray == 0 and pv > 1e-3 and in_q, f"chi2 {stat:.1f} dof {k} p {pv:.3g}, {stray} outside p's kept set, drafts in q "
               f"{in_q}, n {n}; {where}")
    ok &= check(label + "_accept_rate", abs(acc - exp_acc) < 4 * np.sqrt(exp_acc * (1 - exp_acc) / n),
                f"accepted {acc:.3f} vs sum min(p, q) {exp_acc:.3f} (4 sigma; q's mass on p's kept set, what a q = 0 read accepts: {q_on_kept:.3f})")
    return ok


# ---------------------------------------------------------------------------------------------------------------- mutants
def mut(text, a, b, n=1):
    assert text.count(a) == n, f"mutant anchor found {text.count(a)} times: {a!r}"
    return text.replace(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--only")
    a = ap.parse_args()
    H = {arm: shrink_head(kernel(arm, "g_head_select")) for arm in PKG}
    C = {arm: no_transition(kernel(arm, "g_dfl_chain")) for arm in PKG}
    RS = shrink_head(kernel("reject", "g_head_select_rs"))
    run = lambda n: a.only is None or a.only in n   # noqa: E731
    if run("couple_identical"):
        case_couple_identical("quantile", H["quantile"], C["quantile"])
        case_couple_identical("gumbel", H["gumbel"], C["gumbel"])
        case_couple_identical("off_red", H["off"], C["off"], label="couple_identical_off (live's greedy chain: expected red)")
    if run("greedy"):
        for arm in ("quantile", "gumbel", "reject"):
            case_greedy_unchanged(arm, H["off"], H[arm], C["off"], C[arm])
    if run("plain_vs_spec"):
        for arm in ("off", "quantile", "gumbel"):
            case_plain_vs_spec(arm, H[arm], C[arm])
    if run("gumbel_distribution"):
        case_gumbel_distribution(H["gumbel"])
    if run("reject_distribution"):
        case_reject(RS, H["reject"])
    if run("reject_stash"):
        case_reject_stash(C["reject"])
    if run("reject_frontier"):
        case_reject_frontier(RS, H["reject"])
    if run("reject_epoch"):
        case_reject_epoch(C["reject"], RS, H["reject"])
    if a.mutants:
        print("\n# mutants (each must turn its case red)")
        before = list(FAILS)
        M = []
        cq, cg, hg, cr = C["quantile"], C["gumbel"], H["gumbel"], C["reject"]
        M.append(("chain: key the draw at P + j (not P + j + 1)", lambda: case_couple_identical(
            "quantile", H["quantile"], mut(cq, "%dq_jp = scalar.addi %dq_j32, %dq_one_i32 : i32", "%dq_jp = scalar.addi %dq_j32, %c0_i32 : i32"), "M1 couple_identical_quantile")))
        M.append(("chain: rank without the id tie-break", lambda: case_couple_identical(
            "quantile", H["quantile"], mut(cq, "%obefore = scalar.ori %ogt, %otie : i1", "%obefore = scalar.ori %ogt, %ogt : i1"), "M2 couple_identical_quantile")))
        M.append(("chain: ignore the request's top-k (16 always)", lambda: case_couple_identical(
            "quantile", H["quantile"], mut(cq, "%k32 = scf.select %k_set, %k_small, %ck16_i32 : i32", "%k32 = scf.select %k_set, %ck16_i32, %ck16_i32 : i32"), "M3 couple_identical_quantile")))
        M.append(("chain: greedy blocks take the sampled pick", lambda: case_greedy_unchanged(
            "quantile", H["off"], H["quantile"], C["off"], mut(cq, "%pick = scf.select %greedy, %chosen, %dq_sampled : i32", "%pick = scf.select %greedy, %dq_sampled, %dq_sampled : i32"))))
        M.append(("gumbel chain: rank without the target's noise (drop G)", lambda: case_couple_identical(
            "gumbel", H["gumbel"], mut(cg, "%dq_g_score = scalar.subf %dq_ds, %dq_g_llu : f32", "%dq_g_score = scalar.subf %dq_ds, %zero_f : f32"), "M5 couple_identical_gumbel")))
        M.append(("gumbel target: keep tokens past top-p", lambda: case_gumbel_distribution(
            mut(hg, "%kept = scalar.xori %done, %g_true : i1", "%kept = scalar.ori %done, %g_true : i1"), label="M6 gumbel_distribution")))
        M.append(("gumbel target: noise sign flipped", lambda: case_gumbel_distribution(
            mut(hg, "%g_score = scalar.subf %ds, %g_llu : f32", "%g_score = scalar.addf %ds, %g_llu : f32"), label="M7 gumbel_distribution")))
        import sampling
        good = sampling.reject_lines()
        M.append(("reject: residual drawn from p, not max(0, p - q)", lambda: case_reject(
            mut(RS, good, sampling.reject_lines("p")), H["reject"], n=600, label="M8 reject_distribution")))   # n 600: a broken sampler is far off
        M.append(("reject: accept test inverted (v q > p)", lambda: case_reject(
            mut(RS, "%rs_accept = scalar.cmpf olt, %rs_vq, %rs_pd : f32", "%rs_accept = scalar.cmpf ogt, %rs_vq, %rs_pd : f32"), H["reject"], n=600, label="M9 reject_distribution")))
        M.append(("reject: the bonus row treated as drafted", lambda: case_reject(
            mut(RS, "%rs_drafted = index.cmp ult, %rs_jj1, %rs_len_i : index", "%rs_drafted = index.cmp ule, %rs_jj1, %rs_len_i : index"), H["reject"], n=600, label="M10 reject_distribution")))
        M.append(("stash: uncut weights (w / total, not kept)", lambda: case_reject_stash(
            mut(cr, "%st_qk = scf.select %st_kept, %st_q, %zero_f : f32", "%st_qk = scf.select %st_in_k, %st_q, %zero_f : f32"), label="M11 reject_stash")))
        if slot_form(cr):
            M.append(("stash: stored at the block's own slot (not slot + j + 1)", lambda: case_reject_stash(
                mut(cr, "%st_s32 = scalar.addi %st_slot32, %dq_jp : i32", "%st_s32 = scalar.addi %st_slot32, %c0_i32 : i32"), label="M12 reject_stash")))
        else:
            M.append(("stash: stored at the anchor position P", lambda: case_reject_stash(
                mut(cr, "%st_pos_b = scalar.assume %dq_position", "%st_pos_b = scalar.assume %bpos"), label="M12 reject_stash")))
        M.append(("verifier: every row reads cursor + length (E871's slot select reverted)", lambda: case_reject_frontier(
            mut(RS, "%rs_slot32 = scf.select %rs_spec, %rs_next32, %rs_cursor32 : i32", "%rs_slot32 = scalar.addi %rs_next32, %rs_c0_i32 : i32"),
            H["reject"], label="M14 reject_frontier")))
        M.append(("binding: the verifier reads q from another allocation (E872's shape)", lambda: case_reject_epoch(
            C["reject"], RS, H["reject"], n=120, bind={"reader": {q: "%results" for q in (["%stash"] if slot_form(RS) else ["%origins", "%arena"])}},
            label="M15 reject_epoch")))
        M.append(("head: key the draw by the record start only (plain and verify forms then differ)", lambda: case_plain_vs_spec(
            "gumbel", mut(hg, "%position = scalar.addi %start32, %length32 : i32", "%position = scalar.addi %start32, %c0_i32 : i32"),
            C["gumbel"], seeds=(1,))))
        for name, f in M:
            if a.only and a.only not in name:
                continue
            n0 = len(FAILS)
            f()
            print(f"  mutant {name}: {'RED (caught)' if len(FAILS) > n0 else 'GREEN: NOT CAUGHT'}")
            if len(FAILS) > n0:
                del FAILS[n0:]
            else:
                FAILS.append("mutant not caught: " + name)
        assert FAILS[:len(before)] == before
    expected_red = [f for f in FAILS if f.startswith("couple_identical_off")]
    real = [f for f in FAILS if f not in expected_red]
    print(f"\n{len(real)} failure(s)" + (f": {real}" if real else "") + (f"; expected red: {expected_red}" if expected_red else ""))
    return 1 if real else 0


if __name__ == "__main__":
    sys.exit(main())
