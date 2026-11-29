"""Rows per workgroup (R) of the decode matrix-vector kernels, shared by gen_llm.py (which emits the
variants) and make_kernel_tests.py (which must test the variant the model launches: a disagreement
silently SKIPs the case in run_kernel_tests.sh).

Catalog lever: halve R while the grid is under-filled. Env: MV_ADAPT=0 (always R=16), MV_WG1 / MV_WG_LONG
(1-token workgroup targets; K >= 8192 uses MV_WG_LONG), MV_WG4 (a separate 4-token target).
The 1- and 4-token variants of a projection use the same R unless MV_WG4 is set: R changes the summation
order, so different R makes a request's output depend on whether it was decoded alone or batched
(consistency.py fails). MV_WG4 opts into that anyway (more c4 throughput: record it in the report).
"""
import os
import sys

ADAPT = os.environ.get("MV_ADAPT", "1") not in ("", "0")
WG1 = int(os.environ.get("MV_WG1", "4096")); WG4 = int(os.environ.get("MV_WG4", "128"))
WG_LONG = int(os.environ.get("MV_WG_LONG", "640"))
SAME_R = "MV_WG4" not in os.environ


def pick_r(n, K, TG):
    if not ADAPT or n is None:
        return 16
    if SAME_R:
        TG = 1
    target = (WG_LONG if K >= 8192 else WG1) if TG == 1 else WG4
    R = 16
    while R > 1 and n // R < target and n % (R // 2) == 0:
        R //= 2
    return R


KINDS = {"single": 0, "swiglu": 1}   # table kinds -> iq_r's sw (a silu-store kernel takes its single-weight sibling's rows)


def load_table(path):
    """MV_ROWS_TABLE (A/B switch, open: HRX-like E800, kit mvrows-1129): per-shape rows of the 8-token int8-activation matvecs,
    chosen at build time from a harness sweep (HRX-like q278). Lines: `fmt K kind tokens n rows` (whitespace-separated, '#'
    comments). Refuses (exit) what it does not recognize: a malformed or duplicate line, a kind other than single / swiglu, rows
    that do not divide n (the kernel assumes multiple_of(n, R) and launches n / R workgroups: a remainder is rows never written),
    partials beyond 64 KiB of LDS. Returns {(fmt, K, sw, tokens, n): rows}."""
    t = {}
    for i, line in enumerate(open(path), 1):
        f = line.split("#", 1)[0].split()
        if not f:
            continue
        where = f"MV_ROWS_TABLE {path}:{i}"
        if len(f) != 6 or f[2] not in KINDS or not all(x.isascii() and x.isdigit() for x in [f[1]] + f[3:]):
            sys.exit(f"{where}: want 'fmt K kind tokens n rows' (kind single / swiglu, decimal integers), got {line.strip()!r}")
        fmt, K, sw, tg, n, R = f[0], int(f[1]), KINDS[f[2]], int(f[3]), int(f[4]), int(f[5])
        if not (K % 32 == 0 and 0 < K // 32 <= 1024 and 1 <= tg <= 16 and R >= 1 and n >= R and n % R == 0):
            sys.exit(f"{where}: rows {R} must divide width {n} (K a multiple of 32 up to 32768, 1-16 tokens)")
        if (K // 32 + 31) // 32 * R * tg * (2 if sw else 1) * 4 > 65536:
            sys.exit(f"{where}: {R} rows x {tg} tokens need more than 64 KiB of workgroup partials")
        if (fmt, K, sw, tg, n) in t:
            sys.exit(f"{where}: a second line for {fmt} K{K} {f[2]} t{tg} n{n}")
        t[(fmt, K, sw, tg, n)] = R
    return t


TABLE = load_table(os.environ["MV_ROWS_TABLE"]) if os.environ.get("MV_ROWS_TABLE") else {}
TABLE_HITS = set()   # the keys an iq_r lookup matched


def unused_rows():
    """The table lines no iq_r lookup matched (gen_llm refuses them once the program is generated: a line that reaches no launch,
    e.g. a drafter width gen_llm cannot resolve, would otherwise pass as applied)."""
    kind = {v: k for k, v in KINDS.items()}
    return [f"{f} K{K} {kind[s]} t{tg} n{n} rows {R}" for (f, K, s, tg, n), R in sorted(TABLE.items()) if (f, K, s, tg, n) not in TABLE_HITS]


def iq_r(n, K, TG, sw=False, fmt=None):
    """Rows per workgroup of the int8-activation (ACT_Q8) matvecs. A row's arithmetic does not depend on R (explicit
    ops, explicit butterfly), so R is free per variant without changing any result:
    - 8+ tokens: 16 rows (fewer activation reloads; Qwen3.8-27B 17408x5120 t16: 395 -> 368 us).
    - 16 tokens, gate/up (swiglu) or K >= 8192: 32 rows. Each workgroup loads its 16 tokens' int8 activations for the
      whole K once; 32 rows halve that per weight row. Muse-Glimmer t16 (interleaved): gate/up 6656x19968 -5.5 %
      (with BFLY_PERM), down 19968x6656 -3.7 %; K = 4096 / 6656 single-weight projections measured flat or +4 %.
      MV_Q8_R32=0 turns it off.
    - Pair kernels (sw == 2: attention q + gate, k + v in one launch): 16 rows, halved (down to 4) while fewer than
      32 row groups would remain. Muse-Glimmer t16 (interleaved, vs two single launches): q + gate 6656x4096
      R16 -9 % (R32 -1 %), k + v 6656x256 R8 -36 % (R16 -16 %, R32 +52 %).
    - MV_ROWS_TABLE=path (load_table): per-shape rows for single / swiglu kernels; fmt names the weight format."""
    R = pick_r(n, K, TG)
    if TG >= 8 and n and n % 16 == 0 and os.environ.get("MV_Q8_R16", "1") == "1":
        R = 16
    if sw == 2 and n:
        R = 16
        while R > 4 and n // R < 32 and n % (R // 2) == 0:
            R //= 2
        return R
    waves = (K // 32 + 31) // 32
    lds = waves * 32 * TG * (2 if sw else 1) * 4   # the workgroup's F32 partials (waves x R x TG per weight)
    if (TG >= 16 and n and n % 32 == 0 and (sw or K >= 8192) and K // 32 <= 1024 and lds <= 48 * 1024
            and os.environ.get("MV_Q8_R32", "1") == "1"):
        R = 32
    if TABLE:   # MV_ROWS_TABLE: an exact (format, K, kind, tokens, width) line overrides the rule above (exact, as above)
        if fmt is None:
            sys.exit("MV_ROWS_TABLE: iq_r called without the weight format (each caller names it, so generator and tests agree)")
        key = (fmt, K, int(sw), TG, n)
        if key in TABLE:
            TABLE_HITS.add(key)
            return TABLE[key]
    return R


def flash2_deep_from(cfg):
    """First key position at which gen_flash2.py's prefill attention runs two 16-token tiles per workgroup (pairs of
    uniform tiles of one row) for 2 < G < 16 query heads per KV head at head_dim <= 128 (one tile by default there);
    0 = never. Shared with make_kernel_tests.py (which tests both kernels the program launches). Each staged K/V tile
    then serves twice the queries: deep prefill is bandwidth-bound on the KV cache (Qwen3-4B, G = 4, a 131k prompt:
    2152 s with one tile, 530 s with two; 64k: 320 vs 136 s; 32k: 41 vs 38 s), while shallower tiles keep one (16k:
    11.3 vs 11.9 s; two lost 3-16 % at 1k-32k prompts at G = 3 / 4). Dispatch vs one tile, needle TTFT: G = 5 at 36k
    92 vs 150 s, G = 7 at 32k / 64k 141 / 413 vs 213 / 1111 s, G = 8 at 64k 138 vs 183 s.
    The depth follows head_dim, not G or the KV head count: at head_dim 128 two tiles win at 32k wherever measured
    (Llama-3.2-3B G = 3 +3 %, Qwen3-4B G = 4 +7 %, Qwen2.5-1.5B G = 6 with 2 KV heads +3 %), while at head_dim 64
    (Qwen2.5-0.5B, G = 7, 2 KV heads) two tiles from 16384 lost 10 % of 32k prefill (7.4k vs 8.2k tok/s) and from
    32768 lost nothing: a key row is half the bytes, so the bandwidth-bound crossover is twice as deep.
    FLASH2_TS_DEPTH overrides (0: off); FLASH2_TS forces one kernel."""
    v = os.environ.get("FLASH2_TS_DEPTH")
    if v:
        return int(v)
    G = cfg["heads"] // cfg["kv_heads"]
    deep = cfg["head_dim"] <= 128 and 2 < G < 16 and not cfg.get("attn_sinks") and not os.environ.get("FLASH2_TS")
    return (16384 if cfg["head_dim"] == 128 else 32768) if deep else 0
