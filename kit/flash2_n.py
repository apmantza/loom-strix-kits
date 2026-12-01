"""FLASH2_N (HRX-like E859 option N, c41 / E988): two exact edits of the prefill flash kernels' hot key-tile loop (every tile but the peeled
last one), as q293's exact arms measured them (W/static-1129/flash2-shape/arms.py: nomask 0.9623, stage8 0.9721 of live's kernel at F77R,
outputs byte-identical in 4 / 4 passes; additive ~0.935, a hypothesis until the served lane ABBA).

  FLASH2_N=1        both parts;  FLASH2_N=nomask / FLASH2_N=stage8: one part (attribution); unset / 0: the text is returned unchanged.

nomask   the hot loop's causal / window masks go: %masked<i> := %st<i> and %p<i> := %pe<i> (the two vector.select per key block; the
         compares go dead). Exact when every hot-loop key is visible to every query column of the tile, which holds by:
         (a) the listing contract: a whole-tile kernel takes only tiles g_attention_fallback_list lists, and its @g_tile_starts lists a token
             only when its position is a multiple of 16 (`%skew = pos & 15`, `%aligned = skew == 0`) and the 16 tokens are one uniform run
             (LAST_Q's g_flash_tiles_out keeps a subset of that list); so pos0 % 16 == 0 and query positions are pos0 .. pos0 + 15;
         (b) key_low = (key_low_raw / 16) * 16 (a multiple of 16), pos_last = pos0 + 15, key_count = pos_last - key_low + 1 = 16 n,
             key_tiles = ceil(key_count / 32), kt_hot = key_tiles - 1, 32-key tiles: the hot loop's last key is
             key_low + 32 (key_tiles - 1) - 1 <= key_low + 16 n - 17 = pos0 - 1 (n odd: exactly pos0 - 1, the boundary; n even: pos0 - 17),
             so causal (kpos <= qp, qp >= pos0) is true for every hot-loop key;
         (c) the window term: winok = (kpos >= qp - 262143) | !sliding, and pos0 <= 262128 (the kernel's assume) gives qp <= 262143, so
             qp - 262143 <= 0 <= kpos: true on every layer (Qwen3.8 has no sliding layer either; key_low_raw is 0 then).
         With valid all true, select(valid, st, -3e38) == st and select(valid, pe, 0) == pe bit for bit (NaN included). The peeled tile
         (the causal diagonal and the stale tail past pos_last) keeps every mask; the partial kernels (dead columns, unaligned heads /
         tails) are not touched. The build stops when any fact (a)-(c) is not in the text as written here.
stage8   the hot loop's K staging (dequant, key_valid select, LDS store) and V^T staging (dequant, select, 32 transposed stores) run under
         `scf.if %st_live` (workitem / 32 < 8): waves 8-11 no longer rewrite wave 7's slots. Exact: st_seg = min(workitem / 32, 7) and
         st_key = workitem % 32, so a lane with st_live false stores the bytes lane 224 + workitem % 32 stores, read from the same
         addresses, to the same LDS slots; dropping a duplicate store of equal bytes changes no LDS byte (the barriers after each staging
         stay outside the guard, so every wave still reaches them). Form: FLASH2_STAGE_LIVE's (combo-1125 20638e7 / 6cdf6b5, E496 / E520):
         V(kt)'s code and scale loads move above the K guard (they were right after the K store; global loads vs an LDS store: no
         dependency), and the carried K scale's fptrunc stays outside the guard (inside it its first use waited vmcnt(0), E520).
         q293's stage8 arm left V(kt)'s loads below the guard; its static counts are recorded beside this form's (c41 counts.txt).

Kernels: the gfx11 g_attention_flash2 and g_attention_flash2_f16o (F16O_O's copy; the served one), both required and with identical hot
loops; the rdna4 twins and the partial kernels are left as they are. Every anchor must match exactly once per kernel or the build stops
(AGENTS.md section 4: a text rewrite is a contract). S5_LAYOUT (HRX-like E985) rewrites the V staging this pass anchors on: under it
stage8's V anchor does not match and the build stops (they compose in meaning, nomask unchanged and the guard around S5's two row stores;
not built here)."""
import os
import re
import sys

KERNELS = ("g_attention_flash2", "g_attention_flash2_f16o")
HOT_HEAD = "= scf.for %kt = [%c0 to %kt_hot step %c1]("
HOT_END = "    %tile_first_pt = index.madd %kt_hot, %ckt, %key_low : index"
# (a)-(c): the facts nomask's exactness rests on, as the kernel states them (each must appear once, verbatim)
FACTS = ["  %pos0_bound = scalar.assume %pos0_32 [range(%pos0_32, 0, 262128)] : i32",
         "  %pos_last = index.add %pos0, %c15 : index",
         "  %key_low_page = index.div %key_low_raw, %c16 : index",
         "  %key_low = index.mul %key_low_page, %c16 : index",
         "  %key_span = index.sub %pos_last, %key_low : index",
         "  %key_count_value = index.add %key_span, %c1 : index",
         "  %ckt_less = index.constant 31 : index",
         "  %ckt = index.constant 32 : index",
         "  %key_tiles_round = index.add %key_count, %ckt_less : index",
         "  %key_tiles = index.div %key_tiles_round, %ckt : index",
         "  %kt_hot = index.sub %key_tiles, %c1 : index",
         "  %cwin_i32 = scalar.constant 262143 : i32",
         "  %query_pos = index.add %pos0, %lane_col : index",
         "  %low32 = scalar.subi %qp32, %cwin_i32 : i32"]
LISTER = ["  %skew = scalar.andi %pos, %c15_i32 : i32", "  %aligned = scalar.cmpi eq, %skew, %c0_i32 : i32", "  %starts = scf.if %aligned -> (i1) {"]
HOT_TILE = "    %tile_first = index.madd %kt, %ckt, %key_low : index"
STAGE_K = ["  %kc_f = vector.sitofp %pfk : vector<32xi8> to vector<32xf16>",
           "  %kc_sh = scalar.fptrunc %pfks : f32 to f16",
           "  %kc_ss = vector.splat %kc_sh : vector<32xf16>",
           "  %pfk_dq = vector.mulf %kc_f, %kc_ss : vector<32xf16>",
           "  %pfk_s = scf.select %key_valid, %pfk_dq, %kz : vector<32xf16>",
           "  vector.store %pfk_s, %k_view[%st_key, %st_dim] : vector<32xf16>, view<32x264xf16>"]
STAGE_VLOAD = ["  %v_offset_v = index.add %pfo, %v_plane_delta : offset",
               "  %v_cache_v = buffer.view %arena[%v_offset_v] : buffer -> view<4x256xi8>",
               "  %vh_v_k8q = vector.load %v_cache_v[%kv, %st_dim] : view<4x256xi8> -> vector<32xi8>",
               "  %vh_v_k8o = index.constant 1 : index",
               "  %vh_v_k8so = func.call @g_kv8_scale_offset(%v_offset_v, %layer, %vh_v_k8o, %pool) : (offset, index, index, index) -> (offset)",
               "  %vh_v_k8sv = buffer.view %arena[%vh_v_k8so] : buffer -> view<4xf32>",
               "  %vh_v_k8s = view.load %vh_v_k8sv[%kv] : view<4xf32> -> f32"]
STAGE_V = ["  scf.schedule.fence",
           "  %vh_v_k8f = vector.sitofp %vh_v_k8q : vector<32xi8> to vector<32xf16>",
           "  %vh_v_k8sh = scalar.fptrunc %vh_v_k8s : f32 to f16",
           "  %vh_v_k8ss = vector.splat %vh_v_k8sh : vector<32xf16>",
           "  %vh_v = vector.mulf %vh_v_k8f, %vh_v_k8ss : vector<32xf16>",
           "  %pfv_s = scf.select %key_valid, %vh_v, %kz : vector<32xf16>",
           "    scf.for %j = [%c0 to %cseg_w step %c1] unroll {",
           "      %vj = vector.extract %pfv_s[%j] : vector<32xf16> -> f16",
           "      %vt_row_value = index.add %st_dim, %j : index",
           "      %vt_row = index.assume %vt_row_value [range(%vt_row_value, 0, 255)] : index",
           "      view.store %vj, %vt_view[%vt_row, %st_key] : f16, view<256x40xf16>",
           "    }",
           "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)"]
BARRIER = "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)"
# the guard's meaning: live = the unclamped dim segment is one of the 8 slots (the clamp's last segment is 7, 32 dims each)
STAGE_DEFS = ["  %st_key = index.rem %workitem, %c32 : index", "  %st_seg_value = index.div %workitem, %c32 : index",
              "  %cseg_n = index.constant 8 : index", "  %st_live = index.cmp ult, %st_seg_value, %cseg_n : index",
              "  %cseg_last = index.constant 7 : index", "  %st_seg = index.min %st_seg_value, %cseg_last : index"]


def mode():
    v = os.environ.get("FLASH2_N", "0").strip()
    if v in ("", "0"):
        return set()
    parts = {"1": {"nomask", "stage8"}, "nomask": {"nomask"}, "stage8": {"stage8"}}.get(v)
    if parts is None:
        sys.exit(f"FLASH2_N={v!r}: 0, 1, nomask or stage8")
    return parts


def _stop(name, what):
    sys.exit(f"FLASH2_N: {name}: {what}")


def _once(L, lines, what, name, lo=0, hi=None):
    hi = len(L) if hi is None else hi
    hits = [i for i in range(lo, hi - len(lines) + 1) if L[i:i + len(lines)] == lines]
    if len(hits) != 1:
        _stop(name, f"expected one {what} block, found {len(hits)}")
    return hits[0]


def _hot(L, name):
    h = [i for i, ln in enumerate(L) if HOT_HEAD in ln]
    e = [i for i, ln in enumerate(L) if ln == HOT_END]
    if len(h) != 1 or len(e) != 1 or not h[0] < e[0]:
        _stop(name, f"hot loop not found once (headers {len(h)}, peeled-tile starts {len(e)})")
    if L[h[0] + 1] != HOT_TILE:
        _stop(name, "the hot loop does not start with its tile_first")
    return h[0], e[0]


def nomask(L, name):
    for f in FACTS:
        if sum(ln == f for ln in L) != 1:
            _stop(name, f"exactness fact not in the text once: {f.strip()!r}")
    h, e = _hot(L, name)
    for i in (0, 1):
        for old, new, defn in ((f"%masked{i}", f"%st{i}", f"    %masked{i} = vector.select %valid{i}, %st{i}, %neg_v : vector<8xf32>"),
                               (f"%p{i}", f"%pe{i}", f"    %p{i} = vector.select %valid{i}, %pe{i}, %zero8 : vector<8xf32>")):
            d = [j for j in range(h, e) if L[j] is not None and L[j] == defn]
            if len(d) != 1:
                _stop(name, f"hot-loop mask {defn.strip()!r} found {len(d)} times")
            pat = re.compile(re.escape(old) + r"\b")
            uses = [j for j in range(h, e) if j != d[0] and L[j] is not None and pat.search(L[j])]
            if len(uses) != 2:   # the reduction and the subtraction (masked); the row sum and the f16 pack (p)
                _stop(name, f"{old}: {len(uses)} hot-loop uses, want 2")
            for j in uses:
                L[j] = pat.sub(new, L[j])
            L[d[0]] = None
    return [ln for ln in L if ln is not None]


def stage8(L, name):
    d = _once(L, STAGE_DEFS, "st_key / st_live / st_seg definition", name)
    if [i for i, ln in enumerate(L) if ln.strip().startswith("%st_live = ")] != [d + 3]:
        _stop(name, "%st_live is defined more than once")
    if any("%st_live" in ln for i, ln in enumerate(L) if i != d + 3):
        _stop(name, "%st_live is already used (another form of the staging)")
    h, e = _hot(L, name)
    k = _once(L, STAGE_K, "K staging", name, h, e)
    if not (L[k - 1] == "  %key_valid = index.cmp ule, %key_pos_a, %pos_last : index"
            and L[k - 2] == "  %key_pos_a = index.assume %key_pos [range(%key_pos, %key_low, %pos_last)] : index"):
        _stop(name, "the K staging does not follow the hot loop's refined key_valid (flash2_peel.hot_key_fact)")
    if L[k + len(STAGE_K):k + len(STAGE_K) + len(STAGE_VLOAD)] != STAGE_VLOAD or L[k + len(STAGE_K) + len(STAGE_VLOAD)] != BARRIER:
        _stop(name, "V(kt)'s loads and the tile's first barrier do not follow the K staging")
    v = _once(L, STAGE_V, "V^T staging", name, k, e)
    if not any(L[i].strip().startswith("%s1_7 = vector.mma") for i in range(k, v)):
        _stop(name, "the V^T staging is not after the S MMAs")
    # every value the guarded lines define must be used only inside them (an scf.if region does not export values)
    ksh = "  %kc_sh = scalar.fptrunc %pfks : f32 to f16"
    inner = [ln for ln in STAGE_K if ln != ksh] + STAGE_V[1:-1]
    defs = {m.group(1) for ln in inner for m in [re.match(r"\s*(%\w+) = ", ln)] if m}
    rest = L[:k] + L[k + len(STAGE_K):v + 1] + L[v + len(STAGE_V) - 1:]
    leak = sorted(x for x in defs if any(re.search(re.escape(x) + r"\b", ln) for ln in rest))
    if leak:
        _stop(name, f"guarded values used outside the guard: {leak}")
    L[v + 1:v + len(STAGE_V) - 1] = ["  scf.if %st_live {"] + ["  " + ln for ln in STAGE_V[1:-1]] + ["  }"]   # after the fence, before the barrier
    L[k:k + len(STAGE_K) + len(STAGE_VLOAD)] = ([ksh] + STAGE_VLOAD + ["  scf.if %st_live {"]
                                                + ["  " + ln for ln in STAGE_K if ln != ksh] + ["  }"])
    return L


def _kernel(text, name):
    # gen_llm's final text has no target clause yet (build.py writes target(@rdna3) and the rdna4 twins); a package's text has it
    m = list(re.finditer(r'(?ms)^kernel\.def (?:target\(@rdna3\) )?export\("' + name + r'"\) @' + name + r"\(.*?^\}\n", text))
    if len(m) != 1:
        sys.exit(f"FLASH2_N: {len(m)} gfx11 kernels named {name}, want 1")
    return m[0]


def apply(text):
    """FLASH2_N (module docstring); unset: text unchanged. Returns the text."""
    parts = mode()
    if not parts:
        return text
    if "nomask" in parts:
        m = re.search(r"(?ms)^func\.def inline @g_tile_starts\(.*?^\}\n", text)
        if not m or any(sum(ln == f for ln in m.group(0).split("\n")) != 1 for f in LISTER):
            sys.exit("FLASH2_N=nomask: @g_tile_starts does not list only 16-aligned tiles as written here (the exactness contract (a))")
    hots = []
    for name in KERNELS:
        m = _kernel(text, name)
        L = m.group(0).split("\n")
        h, e = _hot(L, name)
        hots.append(L[h + 1:e])
        if "nomask" in parts:
            L = nomask(L, name)
        if "stage8" in parts:
            L = stage8(L, name)
        new = "\n".join(L)
        if new == m.group(0):
            _stop(name, "changed nothing")
        text = text[:m.start()] + new + text[m.end():]
    if hots[0] != hots[1]:
        sys.exit("FLASH2_N: g_attention_flash2 and g_attention_flash2_f16o hot loops differ before the rewrite (F16O_O's copy changed shape)")
    print(f"FLASH2_N={os.environ['FLASH2_N']}: {' + '.join(sorted(parts))} in the hot loop of {', '.join(KERNELS)}", file=sys.stderr)
    return text
