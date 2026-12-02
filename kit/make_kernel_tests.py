"""Kernel unit tests for a gen_llm.py build: numpy references from gguf dequantization.

usage: python make_kernel_tests.py CONFIG.json OUTDIR      (tools venv: gguf, numpy)
       run_kernel_tests.sh PACKAGE OUTDIR                  (loom-test on the GPU)
Covers g_embed, the decode matvecs (1- and 4-token variants; with ACT_Q8, the default, g_quant_q8 + the
int8-activation 1-/4-/8-/16-token variants for formats.ICODES) for one tensor of each (format, K), the QK-norm + RoPE kernel (incl. head_dim 256 / partial
RoPE, q/k/v biases), and for hybrid models the whole gated delta-net chain on a span that
continues a stored recurrent state (conv, history commit, q/k norms,
recurrence, gated norm, published state). Extend it
when you add a kernel: a kernel that passes here but breaks end-to-end is
usually a launch-shape/indexing assumption (e.g. one-wave rows), so test the
real shapes of the model, not toy ones.
"""
import json, sys, os, re, numpy as np
_PFPAD = int(os.environ.get("PF16_PAD", "0") or 0)   # HRX-like E167: f16 GEMM operand rows padded to K + PF16_PAD halves


def pfpad(a, fill=np.nan):
    """a [..., K] f16 GEMM operand -> [..., K + PF16_PAD]; pad = NaN on inputs (a kernel that reads past K poisons its output)
    and 0 on expected outputs (the producers leave the pad as allocated)"""
    return a if not _PFPAD else np.concatenate([a, np.full(a.shape[:-1] + (_PFPAD,), fill, a.dtype)], -1)
from gguf import GGUFReader
from gguf.quants import dequantize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kb_choices  # noqa: E402  the choices the model's kernels were generated with (resolved.env of the package, else resolved here)
kb_choices.apply_for_tests(json.load(open(sys.argv[1])))
from mv_rows import pick_r, iq_r, flash2_deep_from  # noqa: E402
import mv_rows  # noqa: E402  (MV_ROWS_TABLE: the widths its lines set)
from gen_gemm import HELPER as GEMM_HELPER  # noqa: E402
from gen_gemm_rdna4 import f16o_swiglu as _f16o_on  # noqa: E402  formats with no 256-row (_m256) GEMM
ACT_Q8 = os.environ.get("ACT_Q8", "1") == "1"   # gen_llm.py's default: int8 activations for these formats
from formats import ICODES as IQ_FMTS  # noqa: E402  (gen_llm.py takes int8 activations for these)
import attn_rules  # noqa: E402


def q8_ref(xs):
    """llama.cpp quantize_q8_1 per 32-value group (d = amax/127 rounded to F16, q = round(x/d)): the dequantized
    activations the _q8 kernels contract with."""
    g = xs.reshape(xs.shape[0], -1, 32).astype(np.float32)
    d = np.abs(g).max(-1, keepdims=True) / np.float32(127)
    v = np.divide(g, d, out=np.zeros_like(g), where=d > 0)
    q = np.sign(v) * np.floor(np.abs(v) + 0.5)
    return (q * d.astype(np.float16).astype(np.float32)).reshape(xs.shape)


cfg = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)


def _pkg_file(name):
    """A package's llm_config.json names its parameter files without a path (build.py); they are in PKG/parameter/.
    An absolute path (an older package, or a source cfg.json) is used as it is. A named file that is not found stops
    the run: the drafter cases below skip when their GGUF is absent, so an unresolved name would drop them silently."""
    if not name or os.path.isabs(name):
        return name
    for c in (os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "parameter", name), name):
        if os.path.exists(c):
            return os.path.abspath(c)
    sys.exit(f"make_kernel_tests: {name} (named in {sys.argv[1]}) is not in the package's parameter/ directory")


for _owner, _key in ((cfg, "gguf"), (cfg.get("vision") or {}, "mmproj"), (cfg.get("drafter") or {}, "gguf"),
                     (cfg.get("draft") or {}, "gguf"), (cfg.get("assistant") or {}, "gguf")):
    if isinstance(_owner.get(_key), str):
        _owner[_key] = _pkg_file(_owner[_key])
# The layers whose tensors the coverage matvecs look in: the trunk plus an MTP block (upstream loom-skills e5f1490, #1293;
# only this definition is taken from it: ktest_more.cover_sources (#1301) reads it).
KT_LAYERS = list(range(cfg["layers"])) + [li for li in (cfg.get("mtp") or {}).get("layers", []) if li >= cfg["layers"]]
from formats import split_parts, SPLIT  # noqa: E402
if (cfg.get("source") or {}).get("kind") == "safetensors":   # an HF checkpoint (inspect_safetensors.py): its own bytes, numpy references
    import st_tensors
    T = st_tensors.load(cfg)
    def raw(name): return np.asarray(T[name].data).view(np.int8).reshape(-1)
    def deq(name):
        t = T[name]; v = t.values()
        return v.reshape(int(t.shape[1]), int(t.shape[0])) if len(t.shape) == 2 else np.asarray(v, dtype=np.float32)
else:
    T = {t.name: t for p in split_parts(cfg["gguf"]) for t in GGUFReader(p).tensors}
    def raw(name): return np.asarray(T[name].data).view(np.int8).reshape(-1)
    def deq(name):
        t = T[name]; return dequantize(np.asarray(t.data), t.tensor_type).reshape(int(t.shape[1]), int(t.shape[0])) if len(t.shape) == 2 else np.asarray(t.data, dtype=np.float32)
def raw_scale(name): return np.asarray(T[name].scale).view(np.int8).reshape(-1)   # the scale plane of a split-plane format (formats.SPLIT)
def split_w(name, tag, key="w"):
    """(file decl, launch arg, launch type) of a split-plane weight's scale operand, saved as <tag>_<key>s; empty for other formats."""
    if T[name].tensor_type.name.lower() not in SPLIT:
        return "", "", ""
    ws = raw_scale(name); save(f"{tag}_{key}s", ws)
    return f'  %{key}s = check.file.read.npy path("{tag}_{key}s.npy") : {ty(ws)}\n', f", %{key}s", ", " + ty(ws)
G_GROUPED = (cfg.get("gdn") or {}).get("v_order") == "grouped"   # HF value heads are grouped by key head (gen_gdn.kh_line); GGUF files hold them tiled
H, D, QH, KVH, eps = cfg["hidden"], cfg["head_dim"], cfg["heads"], cfg["kv_heads"], cfg["rms_eps"]
rng = np.random.default_rng(0)


def ffn_act(g):
    """The FFN gate activation of the reference: gelu-tanh for GEGLU (cfg ffn_act "gelu"), else SiLU (SwiGLU)."""
    if cfg.get("ffn_act") == "gelu":
        return 0.5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g ** 3)))
    return g / (1 + np.exp(-g))
cases = []
KS = os.environ.get("KTEST_HEADS_SFX", "")   # a child run for a narrower query-head count (see the end): _h<heads>
import ktest_select  # noqa: E402
# Selected generation (common/ktest.sh KTEST_CHANGED, from binary_gate's changed kernels against a base package): KTEST_KERNELS, a
# comma-separated list (empty: the smoke set only), keeps the cases that launch one of them plus ktest_select.SMOKE (by_kernels, at
# the end) and skips the costly sections (kt_section) whose cases launch none of them. Unset: every case (go-live candidates).
KT_ONLY = {k for k in os.environ["KTEST_KERNELS"].split(",") if k} if "KTEST_KERNELS" in os.environ else None


KT_SKIPPED = []   # the declarations of the sections a selected generation skipped


_KT_DEFINED = []


def kt_defined():
    """the package's kernel names (ktest_select.kernel_of places launched copies with them), or None without a package"""
    if not _KT_DEFINED:
        t = _pkg_llm_text()
        _KT_DEFINED.append(ktest_select.defined_kernels(t) if t else None)
    return _KT_DEFINED[0]


def kt_section(kernels, build):
    """Run case builder BUILD unless a selected generation wants none of KERNELS, the package kernels its cases test (copies
    count as their kernel). The declaration is checked on every run that builds the section (ktest_select.check_declared): a case
    testing a package kernel outside it stops the generation, so a skipped section cannot hide a case of a selected kernel for long."""
    if KT_ONLY is not None and not KT_ONLY & set(kernels):
        KT_SKIPPED.append(kernels)
        return
    n = len(cases)
    build()
    ktest_select.check_declared(cases[n:], kernels, kt_defined() or set(kernels))
def save(n, a): ktest_select.save_npy(os.path.join(out, n + KS + ".npy"), a)   # written, then out of the page cache (E625)


def negtwin(case, *subs):
    """The negative-control twin of a case's text: the case renamed @<name>_negcontrol (run_kernel_tests.sh: it must FAIL on an
    expectation) and each (old, new) of SUBS applied; each OLD must occur exactly once, so a twin cannot silently stop
    differing from its case when the case's text changes."""
    t = re.sub(r"^check\.case public @(\w+) \{", r"check.case public @\1_negcontrol {", case, count=1)
    assert t != case, "negtwin: not a case"
    for old, new in subs:
        assert t.count(old) == 1, f"negtwin: {old!r} occurs {t.count(old)} times"
        t = t.replace(old, new)
    return t


def one_off(e, atol, rtol, at=0):
    """A copy of expected array E with its flat element AT moved by 10x the tolerance of a close check (atol + rtol |e|)."""
    n = np.array(e, copy=True); f = n.reshape(-1)
    f[at] += 10 * (atol + rtol * abs(float(f[at]))) + 1e-3
    return n
# The output gate as llama.cpp applies it (cfg attn_gate_act): sigmoid, or softplus (laguna, applied per head by
# g_gate_heads); gate_mul is what the combine / flash kernels apply to the gate buffer (softplus: the value as stored).
def gate_act(g): return np.log1p(np.exp(g)) if cfg.get("attn_gate_act") == "softplus" else 1 / (1 + np.exp(-g))
def gate_mul(g): return g if cfg.get("attn_gate_act") == "softplus" else gate_act(g)
def tile_starts(info):
    """First tokens of the 16-token tiles g_attention_fallback_list gives to flash2: live, one row, consecutive
    positions, the first at a position multiple of 16. Every other token is the listed fallback's."""
    return [s for s in range(len(info) - 15)
            if info[s, 1] % 16 == 0 and (info[s:s + 16, 0] == info[s, 0]).all() and (info[s:s + 16, 2] != 0).all()
            and (info[s:s + 16, 1] == info[s, 1] + np.arange(16)).all()]
def covered_tokens(info):
    cov = np.zeros(len(info), bool)
    for s in tile_starts(info): cov[s:s + 16] = True
    return cov
def partial_tokens(info):
    """Tokens g_attention_flash2_partial computes: those of a run of 9 or more tokens (one row, consecutive positions, live)
    that no whole tile covers (the run's head and tail blocks, or all of it when it never fills a block)."""
    cov = covered_tokens(info); out = np.zeros(len(info), bool); i = 0
    while i < len(info):
        j = i
        while info[j, 2] != 0 and j + 1 < len(info) and info[j + 1, 2] != 0 and info[j + 1, 0] == info[i, 0] and info[j + 1, 1] == info[j, 1] + 1:
            j += 1
        if info[i, 2] != 0 and j - i + 1 >= 9:
            out[i:j + 1] = ~cov[i:j + 1]
        i = j + 1
    return out
def flash_covered(info):
    """Tokens the flash kernels (whole tiles and partial tiles) compute; every other token is the listed fallback's."""
    return covered_tokens(info) | partial_tokens(info)
def list_launch(tv, t, info, sfx=""):
    """Build the epoch's work lists from INFO (%tiles, %flist, %fcount, each + SFX); TV: the token count's SSA value."""
    return (f"  %tiles{sfx} = check.generate.fill value(1073741823) : tensor<{t}xi32>\n  %flist{sfx} = check.generate.fill value(0) : tensor<{t}xi32>\n"
            f"  %fcount{sfx} = check.generate.fill value(0) : tensor<64xi32>\n"
            f"  kernel.launch @g_attention_fallback_list[{tv}]({tv}, {info}, %tiles{sfx}, %flist{sfx}, %fcount{sfx}) : "
            f"[index](index, tensor<{t}x4xi32>, tensor<{t}xi32>, tensor<{t}xi32>, tensor<64xi32>)\n")
def ty(a): return "tensor<" + "x".join(map(str, a.shape)) + "x" + {"float32": "f32", "int8": "i8", "int32": "i32", "float16": "f16"}[str(a.dtype)] + ">"
# 1. embed
ids = np.array([0, cfg['vocab'] - 1, cfg['vocab'] // 2, 1000], dtype=np.int32); t = len(ids)
# M-RoPE (cfg "mrope"): the rope kernel also reads the epoch metadata (one span, offset 0: rotary position =
# KV position, as in a text-only epoch) and the input buffer (unused without media)
MR = bool(cfg.get("mrope"))
if MR:
    save("mr_meta", np.array([1] + [0] * 15, np.int32))
def mr_decl(t):
    return (f"  %mr_meta = check.file.read.npy path(\"mr_meta.npy\") : tensor<16xi32>\n  %mr_ids = check.generate.fill value(0) : tensor<{t * 8}xi32>\n" if MR else "")
MR_ARGS = ", %mr_meta, %mr_ids" if MR else ""
def mr_types(t):
    return f", tensor<16xi32>, tensor<{t * 8}xi32>" if MR else ""
# image input (cfg "vision"): g_embed also takes the epoch metadata and token info; plain epochs have metadata word 2 = 0
VIS = bool(cfg.get("vision"))
VMETA = (f"\n  %meta = check.generate.fill value(0) : tensor<4xi32>\n  %tinfo = check.generate.fill value(0) : tensor<{t}x4xi32>" if VIS else "")
VARGS = ", %meta, %tinfo" if VIS else ""
VTYPES = f", tensor<4xi32>, tensor<{t}x4xi32>" if VIS else ""
E = deq("token_embd.weight"); w = deq("blk.0.attn_norm.weight")
x = E[ids]
if cfg.get("embed_norm"): x = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)  # weightless embedding RMSNorm
if cfg.get("embed_scale"): x = x * cfg["embed_scale"]
h = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w
tab = raw("token_embd.weight")
for n, a in [("e_ids", ids), ("e_tab", tab), ("e_w", w.astype(np.float32)), ("e_x", x.astype(np.float32)), ("e_h", h.astype(np.float32))]: save(n, a)
cases.append(f"""check.case public @embed {{
  %t = check.literal value({t}) : index
  %ids = check.file.read.npy path("e_ids.npy") : {ty(ids)}
  %tab = check.file.read.npy path("e_tab.npy") : {ty(tab)}
  %w = check.file.read.npy path("e_w.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("e_x.npy") : tensor<{t}x{H}xf32>
  %eh = check.file.read.npy path("e_h.npy") : tensor<{t}x{H}xf32>
  %x = check.generate.fill value(0.0) : tensor<{t}x{H}xf32>
  %h = check.generate.fill value(0.0) : tensor<{t}x{H}xf32>{VMETA}
  kernel.launch @g_embed[%t](%t, %ids{VARGS}, %tab, %w, %x, %h) : [index](index, {ty(ids)}{VTYPES}, {ty(tab)}, tensor<{H}xf32>, tensor<{t}x{H}xf32>, tensor<{t}x{H}xf32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
if VIS:   # a media epoch: 8-word records, token 1 carries a feature row (copied unscaled), all inputs live
    rng = np.random.default_rng(0); feat = rng.standard_normal(H).astype(np.float32)
    recs = np.zeros((t, 8), np.int32); recs[:, 0] = ids; recs[1, 1] = t * 32
    packet = np.concatenate([recs.reshape(-1), feat.view(np.int32)])
    meta = np.array([t, 0, 1, 0], np.int32); tinfo = np.zeros((t, 4), np.int32); tinfo[:, 2] = 1
    xm = x.astype(np.float32).copy()
    xm[1] = feat / np.sqrt((feat * feat).mean() + 1e-5) if cfg.get("embed_norm") else feat   # the weightless embedding norm applies to features too
    hm = xm / np.sqrt((xm * xm).mean(-1, keepdims=True) + eps) * w
    for n, a in [("m_pk", packet), ("m_meta", meta), ("m_info", tinfo), ("m_x", xm.astype(np.float32)), ("m_h", hm.astype(np.float32))]: save(n, a)
    # DeepStack: g_deepstack adds feature slice `level` of image inputs (tokens 1 and 3) to x and renormalizes h
    NDS = int((cfg.get("vision") or {}).get("deepstack") or 0)
    if NDS:
        level = NDS; drng = np.random.default_rng(7)
        drows = drng.standard_normal((2, (NDS + 1) * H)).astype(np.float32)
        drecs = np.zeros((t, 8), np.int32); drecs[:, 0] = ids; drecs[1, 1] = t * 32; drecs[3, 1] = t * 32 + (NDS + 1) * H * 4
        dpk = np.concatenate([drecs.reshape(-1), drows.reshape(-1).view(np.int32)])
        x0 = drng.standard_normal((t, H)).astype(np.float32); h0 = drng.standard_normal((t, H)).astype(np.float32)
        xd, hd = x0.copy(), h0.copy()
        for j, tok in enumerate((1, 3)):
            xd[tok] = x0[tok] + drows[j, level * H:(level + 1) * H]
            hd[tok] = xd[tok] / np.sqrt((xd[tok] * xd[tok]).mean() + eps) * w
        for n, a in [("d_pk", dpk), ("d_x0", x0), ("d_h0", h0), ("d_x", xd), ("d_h", hd.astype(np.float32))]: save(n, a)
        cases.append(f"""check.case public @deepstack_media {{
  %t = check.literal value({t}) : index
  %level = check.literal value({level}) : index
  %pk = check.file.read.npy path("d_pk.npy") : {ty(dpk)}
  %meta = check.file.read.npy path("m_meta.npy") : tensor<4xi32>
  %tinfo = check.file.read.npy path("m_info.npy") : tensor<{t}x4xi32>
  %w = check.file.read.npy path("e_w.npy") : tensor<{H}xf32>
  %x = check.file.read.npy path("d_x0.npy") : tensor<{t}x{H}xf32>
  %h = check.file.read.npy path("d_h0.npy") : tensor<{t}x{H}xf32>
  %ex = check.file.read.npy path("d_x.npy") : tensor<{t}x{H}xf32>
  %eh = check.file.read.npy path("d_h.npy") : tensor<{t}x{H}xf32>
  kernel.launch @g_deepstack[%t](%t, %level, %pk, %meta, %tinfo, %w, %x, %h) : [index](index, index, {ty(dpk)}, tensor<4xi32>, tensor<{t}x4xi32>, tensor<{H}xf32>, tensor<{t}x{H}xf32>, tensor<{t}x{H}xf32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
    cases.append(f"""check.case public @embed_media {{
  %t = check.literal value({t}) : index
  %pk = check.file.read.npy path("m_pk.npy") : {ty(packet)}
  %meta = check.file.read.npy path("m_meta.npy") : tensor<4xi32>
  %tinfo = check.file.read.npy path("m_info.npy") : tensor<{t}x4xi32>
  %tab = check.file.read.npy path("e_tab.npy") : {ty(tab)}
  %w = check.file.read.npy path("e_w.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("m_x.npy") : tensor<{t}x{H}xf32>
  %eh = check.file.read.npy path("m_h.npy") : tensor<{t}x{H}xf32>
  %x = check.generate.fill value(0.0) : tensor<{t}x{H}xf32>
  %h = check.generate.fill value(0.0) : tensor<{t}x{H}xf32>
  kernel.launch @g_embed[%t](%t, %pk, %meta, %tinfo, %tab, %w, %x, %h) : [index](index, {ty(packet)}, tensor<4xi32>, tensor<{t}x4xi32>, {ty(tab)}, tensor<{H}xf32>, tensor<{t}x{H}xf32>, tensor<{t}x{H}xf32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
# 2. matvec per (tensor) for t=1 and t=4 variants
seen = set(); todo = []
VD = cfg["gdn"]["inner"] if cfg.get("gdn") else 0
for li in range(cfg["layers"]):
    for nm_, K in [("attn_q", H), ("attn_k", H), ("attn_v", H), ("ffn_down", cfg["ffn"][li] if isinstance(cfg["ffn"], list) else cfg["ffn"]), ("attn_output", (cfg.get("layer_heads") or [QH] * cfg["layers"])[li] * D), ("ffn_gate", H),
                   ("attn_qkv", H), ("attn_gate", H), ("ssm_alpha", H), ("ssm_out", VD),
                   ("ffn_gate_shexp", H), ("ffn_down_shexp", (cfg.get("moe") or {}).get("shared_ffn", 0))]:
        name = f"blk.{li}.{nm_}.weight"
        if name not in T:
            continue
        key = (T[name].tensor_type.name.lower(), K)
        if key not in seen: seen.add(key); todo.append((name, K))
for name, K in todo:
    fmt = T[name].tensor_type.name.lower(); W = deq(name); n = W.shape[0]
    for tg in (1, 4):
        if ACT_Q8 and fmt in IQ_FMTS:
            break
        xs = rng.standard_normal((tg, K)).astype(np.float32); y = xs @ W.T.astype(np.float64)
        tag = name.replace(".", "_") + f"_t{tg}"
        save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
        kern = f"g_mv_{fmt}_k{K}" + ("_t4" if tg == 4 else "")
        _R = pick_r(n, K, tg)   # the variant the model launches (gen_llm uses the same rule)
        if _R != 16: kern += f"_r{_R}"
        wt = ty(raw(name))
        sd, sa, st = split_w(name, tag)
        cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, %w{sa}, %y) : [index, index](index, index, i32, tensor<{tg}x{K}xf32>, {wt}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
        if (name, tg) == (todo[0][0], 1):   # negative control (E398): one expected value 10x the tolerance off; guards a loosened close check
            save(tag + "_yn", one_off(y.astype(np.float32), 2.0e-3, 2.0e-3))
            cases.append(negtwin(cases[-1], (f'path("{tag}_y.npy")', f'path("{tag}_yn.npy")')))
    if ACT_Q8 and fmt in IQ_FMTS:   # g_quant_q8 then the int8 matvec, at the 1-, 4- and 8-token variants
        for tg in (1, 4, 8, 16):
            xs = rng.standard_normal((tg, K)).astype(np.float32); y = q8_ref(xs).astype(np.float64) @ W.T.astype(np.float64)
            tag = name.replace(".", "_") + f"_q8_t{tg}"
            save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
            _R = iq_r(n, K, tg, fmt=fmt)   # gen_llm.py mv_name's rule
            kern = f"g_mv_{fmt}_k{K}" + (f"_t{tg}" if tg > 1 else "") + "_q8" + (f"_r{_R}" if _R != 16 else "")
            _R1 = iq_r(n, K, 1, fmt=fmt)
            k1 = f"g_mv_{fmt}_k{K}_q8" + (f"_r{_R1}" if _R1 != 16 else "")
            # verify == decode: the multi-token variant must round every token exactly as the 1-token kernel
            # (run here over the same tg tokens) does
            same = (f"""  %y1 = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %w{sa}, %y1) : [index, index](index, index, i32, tensor<{tg}x{2 * K}xi8>, {ty(raw(name))}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%y1) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
""" if tg > 1 else "")
            wt = ty(raw(name)); sd, sa, st = split_w(name, tag)
            cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({K}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * K}xi8>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, tensor<{tg}x{2 * K}xi8>)
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %xq, %w{sa}, %y) : [index, index](index, index, i32, tensor<{tg}x{2 * K}xi8>, {wt}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
{same}  check.return
}}
""")
            # Negative controls on the first tensor only (HRX-like E398: the mv family had none). @mv_<tag>_t1_negcontrol: one
            # expected value moved by 10x the tolerance. Recurrence it guards: a close check loosened (atol / rtol widened, the
            # actual compared with itself) so a wrong row passes. @mv_<tag>_t8_negcontrol: the 1-token kernel of the verify ==
            # decode comparison reads activations with one value moved by 1.0 (its int8 group changes); only that equality can
            # fail. Recurrence it guards: a blind verify == decode comparison (the same kernel launched twice, or %y vs %y).
            if name == todo[0][0] and tg in (1, 8):
                if tg == 1:
                    save(tag + "_yn", one_off(y.astype(np.float32), 2.0e-3, 2.0e-3))
                    cases.append(negtwin(cases[-1], (f'path("{tag}_y.npy")', f'path("{tag}_yn.npy")')))
                else:
                    _xn = xs.copy(); _xn[0, 0] += 1.0; save(tag + "_xn", _xn)
                    cases.append(negtwin(cases[-1],
                        (f"  %xq = check.generate.fill", f'  %xn = check.file.read.npy path("{tag}_xn.npy") : tensor<{tg}x{K}xf32>\n  %xq1 = check.generate.fill value(0) : tensor<{tg}x{2 * K}xi8>\n  %xq = check.generate.fill'),
                        (f"  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, tensor<{tg}x{2 * K}xi8>)\n",
                         f"  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, tensor<{tg}x{2 * K}xi8>)\n"
                         f"  kernel.launch @g_quant_q8[%t, %k](%t, %k, %xn, %xq1) : [index, index](index, index, tensor<{tg}x{K}xf32>, tensor<{tg}x{2 * K}xi8>)\n"),
                        (f"(%n, %t, %acc, %xq, %w{sa}, %y1)", f"(%n, %t, %acc, %xq1, %w{sa}, %y1)")))
# 2'. split-plane formats: every output width of one K picks its own rows-per-workgroup variant (pick_r), and prefill takes the 16-row
# 4-token kernel for a 48-row projection (gen_llm.lin_mv): one case per (K, output width) the model's projections have beyond section 2's first
seen_split = {(T[nm].tensor_type.name.lower(), K, int(T[nm].shape[1])) for nm, K in todo}
for li in range(cfg["layers"]):
    for nm_, K in [("attn_q", H), ("attn_k", H), ("attn_v", H), ("attn_qkv", H), ("attn_gate", H), ("ssm_alpha", H), ("ssm_beta", H), ("ssm_out", VD)]:
        name = f"blk.{li}.{nm_}.weight"
        if name not in T or T[name].tensor_type.name.lower() not in SPLIT:
            continue
        n = int(T[name].shape[1]); key = (T[name].tensor_type.name.lower(), K, n)
        if key in seen_split or nm_ == "attn_gate" and cfg.get("attn_gate") == "per_head":
            continue
        seen_split.add(key); fmt = key[0]; W = deq(name)
        for tg in (1, 4):
            xs = rng.standard_normal((tg, K)).astype(np.float32); y = xs @ W.T.astype(np.float64)
            tag = name.replace(".", "_") + f"_t{tg}"
            save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
            kern = f"g_mv_{fmt}_k{K}" + ("_t4" if tg == 4 else ""); _R = pick_r(n, K, tg)
            if _R != 16: kern += f"_r{_R}"
            wt = ty(raw(name)); sd, sa, st = split_w(name, tag)
            cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, %w{sa}, %y) : [index, index](index, index, i32, tensor<{tg}x{K}xf32>, {wt}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
        if ACT_Q8 and fmt in IQ_FMTS:   # the int8-activation variants of this width (decode.mxfp4s.act_q8): g_quant_q8 then g_mv_<fmt>_k<K>[_t<tg>]_q8[_r<R>]
            for tg in (1, 4, 8, 16):
                xs = rng.standard_normal((tg, K)).astype(np.float32); y = q8_ref(xs).astype(np.float64) @ W.T.astype(np.float64)
                tag = name.replace(".", "_") + f"_q8_t{tg}"
                save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
                _R = iq_r(n, K, tg, fmt=fmt); kern = f"g_mv_{fmt}_k{K}" + (f"_t{tg}" if tg > 1 else "") + "_q8" + (f"_r{_R}" if _R != 16 else "")
                wt = ty(raw(name)); sd, sa, st = split_w(name, tag)
                cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({K}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * K}xi8>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, tensor<{tg}x{2 * K}xi8>)
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %xq, %w{sa}, %y) : [index, index](index, index, i32, tensor<{tg}x{2 * K}xi8>, {wt}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
        if n % 16 == 0 and pick_r(n, K, 4) != 16 and nm_ in ("ssm_alpha", "ssm_beta"):   # prefill's 16-row 4-token kernel (lin_mv) on the same weight
            xs = rng.standard_normal((4, K)).astype(np.float32); y = xs @ W.T.astype(np.float64)
            _abr = os.environ.get("GDN_AB_R", "0") == "1"   # HRX-like E165: gen_llm.lin_mv launches all n rows in one workgroup
            tag = name.replace(".", "_") + (f"_t4r{n}" if _abr else "_t4r16")
            save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
            wt = ty(raw(name)); sd, sa, st = split_w(name, tag)
            cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value(4) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<4x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<4x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<4x{n}xf32>
  kernel.launch @g_mv_{fmt}_k{K}_t4{f"_r{n}" if _abr else ""}[%n, %t](%n, %t, %acc, %x, %w{sa}, %y) : [index, index](index, index, i32, tensor<4x{K}xf32>, {wt}{st}, tensor<4x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<4x{n}xf32>
  check.return
}}
""")
# 2a. per-head attention gate (cfg attn_gate "per_head"): n = heads rows, run by gen_llm.lin_mv on f32 activations at
# every token count: the 1-token and 4-token kernels at the decode R, and the 4-token R=16 kernel prefill takes
if cfg.get("attn_gate") == "per_head":
    name = next(f"blk.{i}.attn_gate.weight" for i in range(cfg["layers"]) if f"blk.{i}.attn_gate.weight" in T)
    fmt = T[name].tensor_type.name.lower(); W = deq(name); n = W.shape[0]
    R1 = pick_r(n, H, 1)
    variants = [(1, R1), (4, R1)] + ([(4, 16)] if R1 != 16 and n % 16 == 0 else [])
    save("hg_w", raw(name)); wt = ty(raw(name))
    for tg, R in variants:
        xs = rng.standard_normal((tg, H)).astype(np.float32); y = xs @ W.T.astype(np.float64)
        tag = f"hg_t{tg}_r{R}"; save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
        kern = f"g_mv_{fmt}_k{H}" + (f"_t{tg}" if tg > 1 else "") + (f"_r{R}" if R != 16 else "")
        cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("hg_w.npy") : {wt}
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{H}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, %w, %y) : [index, index](index, index, i32, tensor<{tg}x{H}xf32>, {wt}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
# 2b. int8 gate/up (swiglu) matvec: the 8/16-token variants (BFLY_PERM, 32 rows) equal the 1-token kernel bit for bit
_g = next((li for li in range(cfg["layers"]) if f"blk.{li}.ffn_gate.weight" in T and f"blk.{li}.ffn_up.weight" in T), None)
if ACT_Q8 and _g is not None:
    gn, un = f"blk.{_g}.ffn_gate.weight", f"blk.{_g}.ffn_up.weight"
    fmt = T[gn].tensor_type.name.lower(); n = int(T[gn].shape[1])
    if fmt in IQ_FMTS and T[un].tensor_type.name.lower() == fmt:
        save("sw_g", raw(gn)); save("sw_u", raw(un)); gt, ut = ty(raw(gn)), ty(raw(un))
        for tg in (8, 16):
            _swx = rng.standard_normal((tg, H)).astype(np.float32); save(f"sw_x{tg}", _swx)
            R1, Rt = iq_r(n, H, 1, True, fmt=fmt), iq_r(n, H, tg, True, fmt=fmt)
            k1 = f"g_mv_{fmt}_k{H}_swiglu_q8" + (f"_r{R1}" if R1 != 16 else "")
            kt = f"g_mv_{fmt}_k{H}_swiglu_t{tg}_q8" + (f"_r{Rt}" if Rt != 16 else "")
            sig = f"[index, index](index, index, i32, tensor<{tg}x{2 * H}xi8>, {gt}, {ut}, tensor<{tg}x{n}xf32>)"
            cases.append(f"""check.case public @mvsw_same_t{tg} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({H}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("sw_g.npy") : {gt}
  %wu = check.file.read.npy path("sw_u.npy") : {ut}
  %x = check.file.read.npy path("sw_x{tg}.npy") : tensor<{tg}x{H}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * H}xi8>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  %y1 = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{H}xf32>, tensor<{tg}x{2 * H}xi8>)
  kernel.launch @{kt}[%n, %t](%n, %t, %acc, %xq, %w, %wu, %y) : {sig}
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %w, %wu, %y1) : {sig}
  check.expect.close actual(%y) expected(%y1) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
            # @mvsw_same_t8_negcontrol (E398): the 1-token kernel reads activations with one value moved by 1.0, so the atol-0
            # comparison must FAIL. Recurrence it guards: a blind equality-only comparison (one kernel launched twice, a buffer
            # compared with itself, neither writing): the case has no numpy reference of its own.
            if tg == 8:
                _xn = _swx.copy(); _xn[0, 0] += 1.0; save("sw_x8n", _xn)
                cases.append(negtwin(cases[-1],
                    ("  %xq = check.generate.fill", f'  %xn = check.file.read.npy path("sw_x8n.npy") : tensor<{tg}x{H}xf32>\n  %xq1 = check.generate.fill value(0) : tensor<{tg}x{2 * H}xi8>\n  %xq = check.generate.fill'),
                    (f"  kernel.launch @{kt}[", f"  kernel.launch @g_quant_q8[%t, %k](%t, %k, %xn, %xq1) : [index, index](index, index, tensor<{tg}x{H}xf32>, tensor<{tg}x{2 * H}xi8>)\n  kernel.launch @{kt}["),
                    ("(%n, %t, %acc, %xq, %w, %wu, %y1)", "(%n, %t, %acc, %xq1, %w, %wu, %y1)")))
        # the 1-token kernel against numpy: act(gate) * up on the int8 activations (SwiGLU, or GEGLU for ffn_act gelu)
        xs = rng.standard_normal((1, H)).astype(np.float32); xq = q8_ref(xs).astype(np.float64)
        ysw = ffn_act(xq @ deq(gn).T.astype(np.float64)) * (xq @ deq(un).T.astype(np.float64))
        save("sw_x1", xs); save("sw_y1", ysw.astype(np.float32))
        R1 = iq_r(n, H, 1, True, fmt=fmt)
        k1 = f"g_mv_{fmt}_k{H}_swiglu_q8" + (f"_r{R1}" if R1 != 16 else "")
        cases.append(f"""check.case public @mvsw_ref_t1 {{
  %n = check.literal value({n}) : index
  %t = check.literal value(1) : index
  %k = check.literal value({H}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("sw_g.npy") : {gt}
  %wu = check.file.read.npy path("sw_u.npy") : {ut}
  %x = check.file.read.npy path("sw_x1.npy") : tensor<1x{H}xf32>
  %e = check.file.read.npy path("sw_y1.npy") : tensor<1x{n}xf32>
  %xq = check.generate.fill value(0) : tensor<1x{2 * H}xi8>
  %y = check.generate.fill value(0.0) : tensor<1x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<1x{H}xf32>, tensor<1x{2 * H}xi8>)
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %w, %wu, %y) : [index, index](index, index, i32, tensor<1x{2 * H}xi8>, {gt}, {ut}, tensor<1x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(3.0e-3) rtol(3.0e-3) nan(different) : tensor<1x{n}xf32>
  check.return
}}
""")
# 2b'. g_silu_mul (layers whose ffn_gate and ffn_up formats differ: two projections, then act(gate) * up in place).
# GEGLU builds only: the SwiGLU kernel's bounds are proven from the model's launch (constant n), not as a test root.
if cfg.get("ffn_act") == "gelu" and any(f"blk.{li}.ffn_gate.weight" in T and f"blk.{li}.ffn_up.weight" in T
       and T[f"blk.{li}.ffn_gate.weight"].tensor_type != T[f"blk.{li}.ffn_up.weight"].tensor_type for li in range(cfg["layers"])):
    FFW = max(cfg["ffn"]) if isinstance(cfg["ffn"], list) else cfg["ffn"]
    fg = (2 * rng.standard_normal((3, FFW))).astype(np.float32); fu = rng.standard_normal((3, FFW)).astype(np.float32)
    save("sm_f", fg); save("sm_u", fu); save("sm_y", (ffn_act(fg.astype(np.float64)) * fu).astype(np.float32))
    cases.append(f"""check.case public @silu_mul {{
  %t = check.literal value(3) : index
  %n = check.literal value({FFW}) : index
  %f = check.file.read.npy path("sm_f.npy") : tensor<3x{FFW}xf32>
  %u = check.file.read.npy path("sm_u.npy") : tensor<3x{FFW}xf32>
  %e = check.file.read.npy path("sm_y.npy") : tensor<3x{FFW}xf32>
  kernel.launch @g_silu_mul[%t](%t, %n, %f, %u) : [index](index, index, tensor<3x{FFW}xf32>, tensor<3x{FFW}xf32>)
  check.expect.close actual(%f) expected(%e) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{FFW}xf32>
  check.return
}}
""")
# 2c. int8 pair matvecs (gen_llm PAIR_PROJ: attention q + gate, k + v of one format and shape): at 8 and 16 tokens
# each output equals the 1-token single-weight kernel on that weight bit for bit
_a = next((li for li in range(cfg["layers"]) if f"blk.{li}.attn_q.weight" in T), None)
for pa, pb in (("attn_q", "attn_gate"), ("attn_k", "attn_v")):
    if not ACT_Q8 or _a is None:
        break
    an, bn = f"blk.{_a}.{pa}.weight", f"blk.{_a}.{pb}.weight"
    if bn not in T or T[an].tensor_type != T[bn].tensor_type or tuple(T[an].shape) != tuple(T[bn].shape):
        continue
    fmt = T[an].tensor_type.name.lower(); n = int(T[an].shape[1])
    if fmt not in IQ_FMTS or H // 32 > 1024:
        continue
    save(f"pr_{pa}_a", raw(an)); save(f"pr_{pa}_b", raw(bn)); at, bt = ty(raw(an)), ty(raw(bn))
    for tg in (8, 16):
        save(f"pr_{pa}_x{tg}", rng.standard_normal((tg, H)).astype(np.float32))
        R1, Rt = iq_r(n, H, 1, fmt=fmt), iq_r(n, H, tg, 2, fmt=fmt)
        k1 = f"g_mv_{fmt}_k{H}_q8" + (f"_r{R1}" if R1 != 16 else "")
        kt = f"g_mv_{fmt}_k{H}_pair_t{tg}_q8" + (f"_r{Rt}" if Rt != 16 else "")
        s1 = f"[index, index](index, index, i32, tensor<{tg}x{2 * H}xi8>, {at}, tensor<{tg}x{n}xf32>)"
        cases.append(f"""check.case public @mvpair_{pa}_t{tg} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({H}) : index
  %acc = check.literal value(0) : i32
  %wa = check.file.read.npy path("pr_{pa}_a.npy") : {at}
  %wb = check.file.read.npy path("pr_{pa}_b.npy") : {bt}
  %x = check.file.read.npy path("pr_{pa}_x{tg}.npy") : tensor<{tg}x{H}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * H}xi8>
  %ya = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  %yb = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  %ea = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  %eb = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{H}xf32>, tensor<{tg}x{2 * H}xi8>)
  kernel.launch @{kt}[%n, %t](%n, %t, %acc, %xq, %wa, %wb, %ya, %yb) : [index, index](index, index, i32, tensor<{tg}x{2 * H}xi8>, {at}, {bt}, tensor<{tg}x{n}xf32>, tensor<{tg}x{n}xf32>)
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %wa, %ea) : {s1}
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %wb, %eb) : {s1}
  check.expect.close actual(%ya) expected(%ea) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
  check.expect.close actual(%yb) expected(%eb) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
# 3. qk norm + rope on q (live = 0: no KV store)
t = 4; pos = np.array([0, 1, 7, 300])
A0 = next(i for i in range(cfg["layers"]) if i not in set(cfg.get("recurrent_layers", [])))
RD = cfg.get("rope_dims") or D
qn = deq(f"blk.{A0}.attn_q_norm.weight") if cfg["qk_norm"] else np.ones(D, np.float32)
kn = deq(f"blk.{A0}.attn_k_norm.weight") if cfg["qk_norm"] else np.ones(D, np.float32)
q = rng.standard_normal((t, QH, D)).astype(np.float32); k = rng.standard_normal((t, KVH, D)).astype(np.float32); v = rng.standard_normal((t, KVH, D)).astype(np.float32)
def norm(a, w): return a / np.sqrt((a * a).mean(-1, keepdims=True) + eps) * w
def yarn(inv, y=cfg.get("rope_scaling"), rd=RD, theta=cfg["rope_theta"]):
    """(frequencies, cos/sin scale) of llama.cpp's YaRN y (a rope_scaling block; gen_llm.yarn_constants) for a RoPE of
    rd rotated dims and base theta; unchanged without YaRN (y None or not yarn)."""
    if (y or {}).get("type") != "yarn":
        return inv, 1.0
    f, n0 = float(y["factor"]), float(y["orig_ctx"])
    dim = lambda rot: rd * np.log(n0 / (rot * 2 * np.pi)) / (2 * np.log(theta))
    low, high = max(0.0, np.floor(dim(y.get("beta_fast", 32.0)))), min(rd - 1.0, np.ceil(dim(y.get("beta_slow", 1.0))))
    ramp = np.clip((np.arange(len(inv)) - low) / max(0.001, high - low), 0, 1)
    return inv * (1 - (1 - 1 / f) * ramp), y.get("attn_factor", 1.0) * (1 + 0.1 * np.log(f))
def rope(a, RD=RD, theta=cfg["rope_theta"], factors=cfg.get("rope_freq_factors"), y=cfg.get("rope_scaling"), at=None):
    """RoPE of a (tokens x heads x D) at positions `at` (default: the global pos)."""
    inv = theta ** (-np.arange(0, RD // 2) * 2.0 / RD)
    if factors:   # llama3 rope_freqs: each pair's frequency divided by its factor
        inv = inv / np.asarray(factors[:RD // 2], np.float64)
    inv, msc = yarn(inv, y, RD, theta); ang = (pos if at is None else at)[:, None] * inv[None]
    c, s = np.cos(ang)[:, None] * msc, np.sin(ang)[:, None] * msc
    if cfg["rope_type"] == "neox":
        a1, a2 = a[..., :RD // 2], a[..., RD // 2:RD]; return np.concatenate([a1 * c - a2 * s, a2 * c + a1 * s, a[..., RD:]], -1)
    a1, a2 = a[..., 0::2], a[..., 1::2]; o = np.empty_like(a); o[..., 0::2] = a1 * c - a2 * s; o[..., 1::2] = a2 * c + a1 * s; return o
# attention projection biases (cfg "attn_bias", qwen2): g_qk_rope_store adds them to q/k/v before the norm and RoPE
BIAS = cfg.get("attn_bias") or []
BW = {"q": QH * D, "k": KVH * D, "v": KVH * D}
bq, bk, bv = (deq(f"blk.{A0}.attn_{p}.bias").astype(np.float32).reshape(-1, D) if p in BIAS else np.zeros((BW[p] // D, D), np.float32)
              for p in "qkv")
for p, b_ in zip("qkv", (bq, bk, bv)):
    if p in BIAS: save(f"b_{p}", b_.reshape(-1))
B_DECL = "".join(f'  %b{p} = check.file.read.npy path("b_{p}.npy") : tensor<{BW[p]}xf32>\n' for p in BIAS)
B_ARGS = "".join(f", %b{p}" for p in BIAS)
B_TYPES = "".join(f", tensor<{BW[p]}xf32>" for p in BIAS)
qe = rope(norm(q + bq, qn) if cfg["qk_norm"] else q + bq)
info = np.zeros((t, 4), np.int32); info[:, 1] = pos
for n, a in [("r_q", q.reshape(t, -1)), ("r_k", k.reshape(t, -1)), ("r_v", v.reshape(t, -1)), ("r_qn", qn.astype(np.float32)), ("r_kn", kn.astype(np.float32)), ("r_qe", qe.reshape(t, -1).astype(np.float32)), ("r_info", info), ("r_orig", np.zeros(64, np.int32))]: save(n, a)
cases.append(f"""check.case public @qk_rope {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %rope = check.literal value(1) : i32
  %ctx = check.literal value(1024) : index
  %pool = check.literal value(1024) : index
  %q = check.file.read.npy path("r_q.npy") : tensor<{t}x{QH * D}xf32>
  %k = check.file.read.npy path("r_k.npy") : tensor<{t}x{KVH * D}xf32>
  %v = check.file.read.npy path("r_v.npy") : tensor<{t}x{KVH * D}xf32>
  %qn = check.file.read.npy path("r_qn.npy") : tensor<{D}xf32>
  %kn = check.file.read.npy path("r_kn.npy") : tensor<{D}xf32>
  %info = check.file.read.npy path("r_info.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("r_orig.npy") : tensor<64xi32>
  %qe = check.file.read.npy path("r_qe.npy") : tensor<{t}x{QH * D}xf32>
  %arena = check.generate.fill value(0.0) : tensor<1024xf16>
{B_DECL}{mr_decl(t)}  kernel.launch @g_qk_rope_store[%t](%t, %layer, %rope, %ctx, %pool, %q, %k, %v, %qn, %kn, %info, %orig, %arena{MR_ARGS}{B_ARGS}) : [index](index, index, i32, index, index, tensor<{t}x{QH * D}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{D}xf32>, tensor<{D}xf32>, tensor<{t}x4xi32>, tensor<64xi32>, tensor<1024xf16>{mr_types(t)}{B_TYPES})
  check.expect.close actual(%q) expected(%qe) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{t}x{QH * D}xf32>
  check.return
}}
""")
# 3'. sliding layers with their own rotary dims / base at the same head_dim (gen_llm SWA_ROPE): g_qk_rope_store_swa
RD_SWA, TH_SWA = cfg.get("rope_dims_swa") or RD, cfg.get("rope_theta_swa") or cfg["rope_theta"]
if cfg.get("sliding_layers") and (cfg.get("head_dim_swa") or D) == D and ((RD_SWA, TH_SWA) != (RD, cfg["rope_theta"]) or
        bool(cfg.get("rope_scaling")) and cfg.get("rope_scaling_swa") == "none"):
    qs = rope(norm(q + bq, qn) if cfg["qk_norm"] else q + bq, RD_SWA, TH_SWA, None, None)   # no frequency factors, no YaRN
    save("r_qs", qs.reshape(t, -1).astype(np.float32))
    cases.append(cases[-1].replace("@qk_rope {", "@qk_rope_swa {").replace("@g_qk_rope_store[", "@g_qk_rope_store_swa[")
                 .replace('path("r_qe.npy")', 'path("r_qs.npy")'))
# 3''. KV8 store (gen_llm.py KV8=1; HRX-like DESIGN-KV8.md): g_qk_rope_store writes int8 codes + one f32 scale per
# (position, KV head) into a 1040-byte slot. Read off the package (g_kv_offset's position bytes), like L17_LIVE. V is
# stored without norm or RoPE, so its codes and scale bytes are compared exactly against numpy's quantizer (roundf,
# scale = max|x| / 127 in f32); K passes the kernel's own rmsnorm + RoPE first, so it is read back dequantized
# (kt_kv8_read: code * scale) and compared with numpy's rope(norm(k)) within half a quantization step plus the f32
# norm/RoPE error. The _negcontrol twin expects V codes off by one and must FAIL. Recurrence it guards: a quantizer
# drift (rounding mode, scale formula, slot layout) between the writer and the readers' assumptions.
# KV8 layout (gen_llm.py, E74): code slots of KVH x D bytes per position and plane, plus one scale plane (index
# 2 x kv_layers) whose slot holds f32 scales at ((2 * layer + kv) * KVH + head) * 4. Read off the package (its helper).
POS8 = KVH * D
SP8 = 2 * cfg.get("kv_layers", cfg["layers"])
_lib8 = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "program", "llm.loom")
KV8_LIVE = os.path.exists(_lib8) and "func.def inline @g_kv8_scale_offset(" in open(_lib8).read()
# the package's scale layout, read from its own helper: v2 (gen_llm.py's only layout since the switch census 11-25). A package
# built with the retired page-local layout 3 (E80; its helper splits the slot offset with masks) is refused, not tested as v2.
import re  # noqa: E402
_h8 = re.search(r"func\.def inline @g_kv8_scale_offset\(.*?\n\}", open(_lib8).read(), re.S) if KV8_LIVE else None
if _h8 and "scalar.andi" in _h8.group(0):
    sys.exit("make_kernel_tests: the package uses the retired KV8 layout 3 (page-local); test it with a kit before the 11-25 fold")


def kv8_scale_at(plane, slot):
    """byte offset of (plane 0 = K / 1 = V of layer 0, physical slot)'s KVH f32 scales inside the scale plane"""
    return slot * POS8 + plane * KVH * 4
KT_SCALE_ADDR = ("""  // v2: the position's slot in the scale plane, then the plane's record
  %spl = index.constant {SP8} : index
  %sp_row = index.mul %spl, %pool : index
  %sp_pos = index.add %sp_row, %p : index
  %s_slot = index.scale %sp_pos, %posb : index, offset -> offset
  %k_rec = index.constant 0 : offset
  %v_rec = index.constant {KVH4} : offset
""").replace("{SP8}", str(SP8)).replace("{KVH4}", str(KVH * 4))
KV8_READ = f"""
// Test helper: dequantized K and the raw V slot bytes (codes, then the head's f32 scale) of each token's KV8 slot
// (identity page map, layer 0).
kernel.def export("kt_kv8_read") @kt_kv8_read(%t: index) {{
  %ckv = index.constant {KVH} : index
  %cd = index.constant {D} : index
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%t, %ckv, %c1) workgroup_size(%cd, %c1, %c1) : index
}} launch(%t_arg: index, %pool_arg: index, %info: buffer, %arena: buffer, %kout: buffer, %vout: buffer) {{
  %t = index.assume %t_arg [range(%t_arg, 1, 64)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 4096)] : index
  %zero = index.constant 0 : offset
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %cd = index.constant {D} : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %t)] : index
  %h_id = kernel.workgroup.id<y> : index
  %h = index.assume %h_id [range(%h_id, 0, {KVH - 1})] : index
  %l_id = kernel.workitem.id<x> : index
  %l = index.assume %l_id [range(%l_id, 0, {D - 1})] : index
  %info_v = buffer.view %info[%zero] : buffer -> view<[%t]x4xi32>
  %p32 = view.load %info_v[%tok, %c1] : view<[%t]x4xi32> -> i32
  %pb = scalar.assume %p32 [range(%p32, 0, 4095)] : i32
  %p = index.cast %pb : i32 to index
  %posb = index.constant {POS8} : offset
  %k_off = index.scale %p, %posb : index, offset -> offset
  %vp = index.add %pool, %p : index
  %v_off = index.scale %vp, %posb : index, offset -> offset
{KT_SCALE_ADDR}  %k_codes = buffer.view %arena[%k_off] : buffer -> view<{KVH}x{D}xi8>
  %v_codes = buffer.view %arena[%v_off] : buffer -> view<{KVH}x{D}xi8>
  %k_so = index.add %s_slot, %k_rec : offset
  %v_so = index.add %s_slot, %v_rec : offset
  %k_sc = buffer.view %arena[%k_so] : buffer -> view<{KVH}xf32>
  %v_sb = buffer.view %arena[%v_so] : buffer -> view<{4 * KVH}xi8>
  %code = view.load %k_codes[%h, %l] : view<{KVH}x{D}xi8> -> i8
  %cf = scalar.sitofp %code : i8 to f32
  %s = view.load %k_sc[%h] : view<{KVH}xf32> -> f32
  %kd = scalar.mulf %cf, %s : f32
  %kout_v = buffer.view %kout[%zero] : buffer -> view<[%t]x{KVH}x{D}xf32>
  view.store %kd, %kout_v[%tok, %h, %l] : f32, view<[%t]x{KVH}x{D}xf32>
  %vout_v = buffer.view %vout[%zero] : buffer -> view<[%t]x{KVH}x{D + 4}xi8>
  %vc = view.load %v_codes[%h, %l] : view<{KVH}x{D}xi8> -> i8
  view.store %vc, %vout_v[%tok, %h, %l] : i8, view<[%t]x{KVH}x{D + 4}xi8>
  %small = index.cmp ult, %l, %c4 : index
  scf.if %small {{
    %l4 = index.assume %l [range(%l, 0, 3)] : index
    %hb4 = index.mul %h, %c4 : index
    %bi_v = index.add %hb4, %l4 : index
    %bi = index.assume %bi_v [range(%bi_v, 0, {4 * KVH - 1})] : index
    %b = view.load %v_sb[%bi] : view<{4 * KVH}xi8> -> i8
    %dl_v = index.add %cd, %l4 : index
    %dl = index.assume %dl_v [range(%dl_v, {D}, {D + 3})] : index
    view.store %b, %vout_v[%tok, %h, %dl] : i8, view<[%t]x{KVH}x{D + 4}xi8>
  }}
  kernel.return
}}
"""


def kv8_quant(x, f16_scale=True):
    """numpy twin of the KV8 store's quantizer, per (token, head) over the last axis: int8 codes (roundf) and the scale,
    f16-representable for the main KV (E76: the flash readers dequantize in f16), plain f32 for the drafter's."""
    x = x.astype(np.float32)
    amax = np.abs(x).max(-1, keepdims=True).astype(np.float32)
    d = (amax / np.float32(127.0)).astype(np.float32)
    if f16_scale:
        d = d.astype(np.float16).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(d > 0, x / np.where(d > 0, d, np.float32(1)), np.float32(0)).astype(np.float32).astype(np.float64)
    codes = (np.sign(y) * np.floor(np.abs(y) + 0.5)).astype(np.int8)
    return codes, d[..., 0]


def kv_seen(x):
    """What the attention readers see of K or V values x (..., KVH, D) once stored: f16 rounding, or with KV8 the
    int8 codes times the f32 scale (the kernels' sitofp(code) * scale in f32)."""
    if not KV8_LIVE:
        return x.astype(np.float16).astype(np.float32)
    c, d = kv8_quant(x)
    return (c.astype(np.float32) * d[..., None]).astype(np.float16).astype(np.float32)   # f16(code x scale), as every reader


def kv_arena_ty(positions):
    """The test tensor type of a KV arena of `positions` per plane (2 planes): f16 values, or with KV8 the slots' bytes
    as i32 words (a byte arena past 2^31 bytes still has fewer than 2^31 elements)."""
    return f"tensor<{(SP8 + 1) * positions * POS8 // 4}xi32>" if KV8_LIVE else f"tensor<{2 * positions * KVH * D}xf16>"


KV_FILL = "value(0)" if KV8_LIVE else "value(0.0)"


def kv_arena(planes):
    """A test arena from K/V values planes (2, P, KVH, D): (array to save, values the readers see (2, P, KVH, D) f32).
    f16: the values in f16. KV8: per position and plane the slot bytes (KVH x D int8 codes, then KVH f32 scales), saved
    as i32 words to match kv_arena_ty()."""
    if not KV8_LIVE:
        a = planes.astype(np.float16)
        return a, a.astype(np.float32)
    c, d = kv8_quant(planes)
    P = planes.shape[1]
    arena = np.zeros((SP8 + 1, P, POS8), np.int8)   # layer 0: K codes plane 0, V codes plane 1, the scale plane last
    arena[0], arena[1] = c[0].reshape(P, -1), c[1].reshape(P, -1)
    sp = arena[SP8].reshape(-1)   # page-local scales (E80): page block of 16 slots, [plane][slot in page][head] f32
    for pl in (0, 1):
        for slot in range(P):
            at = kv8_scale_at(pl, slot)
            sp[at:at + KVH * 4] = d[pl, slot].astype(np.float32).view(np.int8)
    return arena.reshape(-1).view(np.int32), (c.astype(np.float32) * d[..., None]).astype(np.float16).astype(np.float32)


# Stale-KV pairs (stale_kv_* cases; HRX-like E431 / worklist S1, idea from strix-llama.cpp #20 / #127, MIT, ideas only).
# Recurrence they guard: the stale-KV WMMA leak. A masked key gets P = +0.0, but a kernel that multiplies masked or unwritten
# KV slots instead of skipping or zeroing them still sums 0 x NaN = NaN (0 x Inf = NaN; a stale +Inf / NaN score masked by
# adding -inf is NaN), so its output depends on bytes no writer put there; in serving those are a recycled page's or a fresh
# allocation's. And E88's benign-fill blind spot: every earlier case filled unwritten KV with finite bytes (0x3C, random
# values, x64 values), which such a kernel multiplies by 0 harmlessly. Each case runs the same inputs over two arenas that
# differ only in their UNWRITTEN bytes (a row's positions past its last token incl. the ragged tail of its last page, pages
# in no row's map, other layers' planes, KV8 scale records of those slots and the scale plane's unused bytes): once E88's
# clean 0x3C bytes, once a poison fill, and expects the outputs equal at atol 0 (the sign of a zero is not distinguished).
# Poison fills: nan (f16 NaN; KV8 codes 0x7F, f32 NaN scales), negzero (f16 -0.0; KV8 codes 0x01, -0.0 scales: code x
# scale = -0.0), inf (f16 +Inf; KV8 codes 0x7F, +Inf scales). Each family's _nan_negcontrol twin also puts NaN in one
# WRITTEN V slot live tokens read (KV8: its V scale records): its output must change, or the comparison is blind.
SKV_FILLS = (("clean", np.uint16(0x3C3C).view(np.float16), 0x3C, np.uint32(0x3C3C3C3C).view(np.float32)),
             ("nan", np.float16(np.nan), 0x7F, np.float32(np.nan)), ("negzero", np.float16(-0.0), 0x01, np.float32(-0.0)),
             ("inf", np.float16(np.inf), 0x7F, np.float32(np.inf)))
SKV_POISON = ("nan", "negzero", "inf")


def skv_arenas(planes, written, neg_slot):
    """Arenas (kv_arena()'s layout and saved dtype) of K/V values PLANES (2, P, KVH, D) whose physical slots WRITTEN (P bools)
    hold the values and every other byte a SKV_FILLS fill: {fill: array, "neg": the nan arena with slot NEG_SLOT's V NaN (KV8:
    its V scale records)}, and the values the readers see of the written slots (2, P, KVH, D) f32."""
    P = planes.shape[1]; w = np.asarray(written, bool); out = {}
    if KV8_LIVE:
        c, d = kv8_quant(planes)
    for kind, f16v, code, f32v in SKV_FILLS:
        if not KV8_LIVE:
            a = np.full((2, P, KVH * D), f16v, np.float16)
            for pl in (0, 1):
                a[pl, w] = planes[pl, w].reshape(-1, KVH * D)
            out[kind] = a
            continue
        a = np.full((SP8 + 1, P, POS8), code, np.int8)
        sb = a[SP8].reshape(-1); sb.view(np.float32)[:] = f32v   # the scale plane: every record and unused byte
        for pl in (0, 1):
            a[pl, w] = c[pl, w].reshape(-1, POS8)
            for slot in np.flatnonzero(w):
                at = kv8_scale_at(pl, slot); sb[at:at + KVH * 4] = d[pl, slot].astype(np.float32).view(np.int8)
        out[kind] = a
    n = out["nan"].copy()
    if KV8_LIVE:
        at = kv8_scale_at(1, neg_slot); n[SP8].reshape(-1)[at:at + KVH * 4] = np.full(KVH, np.nan, np.float32).view(np.int8)
    else:
        n[1, neg_slot] = np.float16(np.nan)
    out["neg"] = n
    seen = (c.astype(np.float32) * d[..., None]).astype(np.float16).astype(np.float32) if KV8_LIVE else planes.astype(np.float16).astype(np.float32)
    return {k: (a.reshape(-1).view(np.int32) if KV8_LIVE else a.reshape(-1)) for k, a in out.items()}, seen


if KV8_LIVE:
    t8, ctx8 = 4, 64; blocks8 = ctx8 // 16; pos8 = np.array([0, 1, 7, 30])
    k8 = (rng.standard_normal((t8, KVH, D)) * 1.5).astype(np.float32); v8 = (rng.standard_normal((t8, KVH, D)) * 1.5).astype(np.float32)
    k8[1, 0] = 0.0                    # an all-zero K head: scale 0, codes 0 (no NaN)
    v8[2, 1, 5] = 40.0                # an outlier channel sets its V head's scale
    v8[3, 2] = 0.0                    # an all-zero V head
    pos_save = pos; pos = pos8
    ke8 = rope(norm(k8 + bk, kn) if cfg["qk_norm"] else k8 + bk); pos = pos_save
    vc8, vd8 = kv8_quant(v8 + bv)
    kc8, kd8 = kv8_quant(ke8)
    vslot = np.concatenate([vc8.view(np.int8), vd8.astype(np.float32).view(np.int8).reshape(t8, KVH, 4)], -1)
    q8 = rng.standard_normal((t8, QH, D)).astype(np.float32)
    info8 = np.zeros((t8, 4), np.int32); info8[:, 1] = pos8; info8[:, 2] = 1
    orig8 = np.zeros(10 + blocks8, np.int32); orig8[8] = 40; orig8[10:] = np.arange(blocks8)
    k_atol = float(0.5 * kd8.max() + 4e-3 * np.abs(ke8).max())
    for n_, a_ in [("k8_q", q8.reshape(t8, -1)), ("k8_k", k8.reshape(t8, -1)), ("k8_v", v8.reshape(t8, -1)), ("k8_info", info8),
                   ("k8_orig", orig8), ("k8_ke", ke8.reshape(t8, -1).astype(np.float32)), ("k8_vslot", vslot.reshape(t8, -1)),
                   ("k8_vslot_neg", np.where(vc8 < 127, vc8 + 1, vc8 - 1).astype(np.int8).reshape(t8, KVH, D))]:
        save(n_, a_)
    neg_slot = np.concatenate([np.load(os.path.join(out, "k8_vslot_neg" + KS + ".npy")), vslot[..., D:]], -1)
    save("k8_vslot_neg", neg_slot.reshape(t8, -1))
    AB = (SP8 + 1) * ctx8 * POS8
    cases.append(KV8_READ)
    for neg in (False, True):
        cases.append(f"""check.case public @kv8_store{"_negcontrol" if neg else ""} {{
  %t = check.literal value({t8}) : index
  %layer = check.literal value(0) : index
  %rope = check.literal value(1) : i32
  %ctx = check.literal value({ctx8}) : index
  %pool = check.literal value({ctx8}) : index
  %q = check.file.read.npy path("k8_q.npy") : tensor<{t8}x{QH * D}xf32>
  %k = check.file.read.npy path("k8_k.npy") : tensor<{t8}x{KVH * D}xf32>
  %v = check.file.read.npy path("k8_v.npy") : tensor<{t8}x{KVH * D}xf32>
  %qn = check.file.read.npy path("r_qn.npy") : tensor<{D}xf32>
  %kn = check.file.read.npy path("r_kn.npy") : tensor<{D}xf32>
  %info = check.file.read.npy path("k8_info.npy") : tensor<{t8}x4xi32>
  %orig = check.file.read.npy path("k8_orig.npy") : tensor<{10 + blocks8}xi32>
  %ke = check.file.read.npy path("k8_ke.npy") : tensor<{t8}x{KVH * D}xf32>
  %ve = check.file.read.npy path("{"k8_vslot_neg" if neg else "k8_vslot"}.npy") : tensor<{t8}x{KVH * (D + 4)}xi8>
  %arena = check.generate.fill value(0) : tensor<{AB}xi8>
  %kout = check.generate.fill value(0.0) : tensor<{t8}x{KVH * D}xf32>
  %vout = check.generate.fill value(0) : tensor<{t8}x{KVH * (D + 4)}xi8>
{B_DECL}{mr_decl(t8)}  kernel.launch @g_qk_rope_store[%t](%t, %layer, %rope, %ctx, %pool, %q, %k, %v, %qn, %kn, %info, %orig, %arena{MR_ARGS}{B_ARGS}) : [index](index, index, i32, index, index, tensor<{t8}x{QH * D}xf32>, tensor<{t8}x{KVH * D}xf32>, tensor<{t8}x{KVH * D}xf32>, tensor<{D}xf32>, tensor<{D}xf32>, tensor<{t8}x4xi32>, tensor<{10 + blocks8}xi32>, tensor<{AB}xi8>{mr_types(t8)}{B_TYPES})
  kernel.launch @kt_kv8_read[%t](%t, %pool, %info, %arena, %kout, %vout) : [index](index, index, tensor<{t8}x4xi32>, tensor<{AB}xi8>, tensor<{t8}x{KVH * D}xf32>, tensor<{t8}x{KVH * (D + 4)}xi8>)
  check.expect.equal actual(%vout) expected(%ve) : tensor<{t8}x{KVH * (D + 4)}xi8>
""" + ("" if neg else f"  check.expect.close actual(%kout) expected(%ke) atol({k_atol:.6e}) rtol(0.0) nan(different) : tensor<{t8}x{KVH * D}xf32>\n") + "  check.return\n}\n")

# 3d. KV8 drafter store (draft/gen_dflash.py KV8): g_dfl_kv_store writes int8 codes + one f32 scale per 64 values of a
# head (lane t of the head's workgroup holds dims t and t + D/2, so wave w = (d mod D/2) div 32). The V slot (codes, then
# every scale of the position) is compared exactly with numpy's quantizer: it checks the quantizer, the slot layout and
# the dim -> scale mapping (K shares that code path after its norm + RoPE). Negative control: V codes off by one.
import re as _re_d  # noqa: E402
_dr = cfg.get("draft") or {}
_lib_d = open(_lib8).read() if os.path.exists(_lib8) else ""
if _dr.get("kind") == "dflash" and 'export("g_dfl_kv_store")' in _lib_d:
    DKVH, DD = int(_dr["kv_heads"]), int(_dr["head_dim"])
    DSPW = DD // 64
    DPOS8 = DKVH * DD + DKVH * DSPW * 4   # the expected V slot: codes, then this position's V scales (gathered by the helper)
    DCODE = DKVH * DD
    DSP8 = 2 * int(_dr["layers"])
    if "func.def inline @g_dfl_kv8_scale_offset(" in _lib_d:
        td, ctxd = 4, 64; bld = ctxd // 16; posd = np.array([0, 3, 17, 40])
        vd = (rng.standard_normal((td, DKVH, DD)) * 1.5).astype(np.float32)
        vd[1, 2, 70] = 30.0; vd[2, 3] = 0.0; vd[3, 5 % DKVH, :64] = 0.0   # an outlier in a wave's upper half, a zero head, a half-zero head (5 % DKVH: drafters with 4 KV heads, HRX-like q199)
        kd_ = rng.standard_normal((td, DKVH, DD)).astype(np.float32)
        slots = np.zeros((td, DPOS8), np.int8); slots_neg = np.zeros((td, DPOS8), np.int8)
        for ti in range(td):
            for h in range(DKVH):
                for w in range(DSPW):
                    dims = np.concatenate([np.arange(32 * w, 32 * w + 32), DD // 2 + np.arange(32 * w, 32 * w + 32)])
                    c_, d_ = kv8_quant(vd[ti, h, dims][None], f16_scale=False)
                    slots[ti, h * DD + dims] = c_[0]
                    slots_neg[ti, h * DD + dims] = np.where(c_[0] < 127, c_[0] + 1, c_[0] - 1)
                    sl = DKVH * DD + (h * DSPW + w) * 4
                    slots[ti, sl:sl + 4] = np.float32(d_[0]).reshape(1).view(np.int8)
        slots_neg[:, DKVH * DD:] = slots[:, DKVH * DD:]
        infod = np.zeros((td, 4), np.int32); infod[:, 1] = posd; infod[:, 2] = 1
        origd = np.zeros(10 + bld, np.int32); origd[8] = 40; origd[10:] = np.arange(bld)
        for n_, a_ in [("dk8_k", kd_.reshape(td, -1)), ("dk8_v", vd.reshape(td, -1)), ("dk8_w", np.ones(DD, np.float32)), ("dk8_info", infod),
                       ("dk8_orig", origd), ("dk8_slot", slots), ("dk8_slot_neg", slots_neg)]:
            save(n_, a_)
        DAB = (DSP8 + 1) * ctxd * DCODE // 4
        # M-RoPE packages pass the rope positions as one more buffer (rinfo: [row, rope position, ..]): the info table
        _dmr = bool(_re_d.search(r'export\("g_dfl_kv_store"\)[^\n]*\n(?:[^\n]*\n){0,4}?\} launch\([^)]*%rinfo: buffer', _lib_d))
        DMR_ARG, DMR_TY = (", %info", f", tensor<{td}x4xi32>") if _dmr else ("", "")
        cases.append(f"""
// Test helper: the raw V slot bytes of each token's drafter KV8 slot (identity page map, layer 0).
kernel.def export("kt_dkv8_read") @kt_dkv8_read(%t: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%t_arg: index, %pool_arg: index, %info: buffer, %cache: buffer, %out: buffer) {{
  %t = index.assume %t_arg [range(%t_arg, 1, 64)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 4096)] : index
  %zero = index.constant 0 : offset
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cn = index.constant {DPOS8} : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %t)] : index
  %l_id = kernel.workitem.id<x> : index
  %l = index.assume %l_id [range(%l_id, 0, 255)] : index
  %info_v = buffer.view %info[%zero] : buffer -> view<[%t]x4xi32>
  %p32 = view.load %info_v[%tok, %c1] : view<[%t]x4xi32> -> i32
  %pb = scalar.assume %p32 [range(%p32, 0, 4095)] : i32
  %p = index.cast %pb : i32 to index
  %vp = index.add %pool, %p : index
  %posb = index.constant {DCODE} : offset
  %v_off = index.scale %vp, %posb : index, offset -> offset
  %spl = index.constant {DSP8} : index
  %sp_row = index.mul %spl, %pool : index
  %sp_pos = index.add %sp_row, %p : index
  %s_slot = index.scale %sp_pos, %posb : index, offset -> offset
  %v_rec = index.constant {DKVH * DSPW * 4} : offset
  %s_off = index.add %s_slot, %v_rec : offset
  %codes = buffer.view %cache[%v_off] : buffer -> view<{DCODE}xi8>
  %scales = buffer.view %cache[%s_off] : buffer -> view<{DKVH * DSPW * 4}xi8>
  %ccode = index.constant {DCODE} : index
  %out_v = buffer.view %out[%zero] : buffer -> view<[%t]x{DPOS8}xi8>
  scf.for %b = [%l to %cn step %c256] {{
    %bb = index.assume %b [range(%b, 0, {DPOS8 - 1})] : index
    %is_code = index.cmp ult, %bb, %ccode : index
    %x = scf.if %is_code -> (i8) {{
      %bc = index.assume %bb [range(%bb, 0, {DCODE - 1})] : index
      %xc = view.load %codes[%bc] : view<{DCODE}xi8> -> i8
      scf.yield %xc : i8
    }} else {{
      %bs_v = index.sub %bb, %ccode : index
      %bs = index.assume %bs_v [range(%bs_v, 0, {DKVH * DSPW * 4 - 1})] : index
      %xs = view.load %scales[%bs] : view<{DKVH * DSPW * 4}xi8> -> i8
      scf.yield %xs : i8
    }}
    view.store %x, %out_v[%tok, %bb] : i8, view<[%t]x{DPOS8}xi8>
  }}
  kernel.return
}}
""")
        for neg in (False, True):
            cases.append(f"""check.case public @kv8_dfl_store{"_negcontrol" if neg else ""} {{
  %t = check.literal value({td}) : index
  %layer = check.literal value(0) : index
  %ctx = check.literal value({ctxd}) : index
  %pool = check.literal value({ctxd}) : index
  %k = check.file.read.npy path("dk8_k.npy") : tensor<{td}x{DKVH * DD}xf32>
  %v = check.file.read.npy path("dk8_v.npy") : tensor<{td}x{DKVH * DD}xf32>
  %w = check.file.read.npy path("dk8_w.npy") : tensor<{DD}xf32>
  %info = check.file.read.npy path("dk8_info.npy") : tensor<{td}x4xi32>
  %orig = check.file.read.npy path("dk8_orig.npy") : tensor<{10 + bld}xi32>
  %expect = check.file.read.npy path("{'dk8_slot_neg' if neg else 'dk8_slot'}.npy") : tensor<{td}x{DPOS8}xi8>
  %cache = check.generate.fill value(0) : tensor<{DAB}xi32>
  %out = check.generate.fill value(0) : tensor<{td}x{DPOS8}xi8>
  kernel.launch @g_dfl_kv_store[%t](%t, %layer, %ctx, %pool, %k, %v, %w, %info, %orig, %cache{DMR_ARG}) : [index](index, index, index, index, tensor<{td}x{DKVH * DD}xf32>, tensor<{td}x{DKVH * DD}xf32>, tensor<{DD}xf32>, tensor<{td}x4xi32>, tensor<{10 + bld}xi32>, tensor<{DAB}xi32>{DMR_TY})
  kernel.launch @kt_dkv8_read[%t](%t, %pool, %info, %cache, %out) : [index](index, index, tensor<{td}x4xi32>, tensor<{DAB}xi32>, tensor<{td}x{DPOS8}xi8>)
  check.expect.equal actual(%out) expected(%expect) : tensor<{td}x{DPOS8}xi8>
  check.return
}}
""")

# 3a. output head (argmax over the vocabulary) for one selected span of 3 tokens
t = 3
head_name = "output.weight" if "output.weight" in T else "token_embd.weight"
Wh = deq(head_name).astype(np.float64)
_PKG_TEXT = []


def _pkg_llm_text():
    """The generated llm.loom of the package under test (next to the config, or in a build dir beside it), or None."""
    if _PKG_TEXT:
        return _PKG_TEXT[0]
    import glob
    d = os.path.dirname(os.path.abspath(sys.argv[1]))
    # the config inside its own package (PKG/llm_config.json, how this kit's packages are tested) first: without it a
    # sibling build's pkg/ two levels up was read instead (another package, even another SDK spelling: LEDGER E70)
    cands = [os.path.join(d, "program", "llm.loom")] + [os.path.join(d, g) for g in ("pkg/program/llm.loom", "*/pkg/program/llm.loom")] \
        + [os.path.join(os.path.dirname(d), g) for g in ("pkg/program/llm.loom", "*/pkg/program/llm.loom")]
    text = None
    for c in cands:
        for f in glob.glob(c) if c else []:
            text = text or open(f, errors="replace").read()
    _PKG_TEXT.append(text)
    return text


import re as _re_hp  # noqa: E402
# Heads read as several load-time prepared tensors (gen_llm.HEAD_PIECES: decode.head.verify, draft.propose.head_pieces), from the package's
# llm.loom: (prefix, rows, piece rows, pieces, format, kernel suffix, root)
HEAD_PIECE_SETS = [(m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5), m.group(6), m.group(7))
                   for m in _re_hp.finditer(r"// head pieces: (\S+) rows=(\d+) piece=(\d+) n=(\d+) fmt=(\w+) suffix=(\S*) on (%\w+)", _pkg_llm_text() or "")]
VHEAD = next((p for p in HEAD_PIECE_SETS if p[6] == "%weights"), None)   # the verified head is a load-time Q8_0 copy of a BF16 head


def q8_rows_dot(W, xs, rows=8192):
    """Logits of the load-time Q8_0 copy of BF16 rows W (llama.cpp quantize_row_q8_0: d = amax/127 as F16, q = round(x/d))
    with activations xs (S x H), float64, in row blocks (a whole 248320-row head at once would need tens of GB)."""
    out = np.zeros((xs.shape[0], W.shape[0]))
    for a in range(0, W.shape[0], rows):
        g = W[a:a + rows].astype(np.float32).reshape(-1, 32)
        d = np.abs(g).max(-1, keepdims=True) / np.float32(127)
        v = np.divide(g, d, out=np.zeros_like(g), where=d > 0)
        q = np.sign(v) * np.floor(np.abs(v) + 0.5)
        wq = (q * d.astype(np.float16).astype(np.float32)).reshape(-1, W.shape[1]).astype(np.float64)
        out[:, a:a + rows] = xs.astype(np.float64) @ wq.T
    return out


hs = rng.standard_normal((t, H)).astype(np.float32)
HEAD_Q8 = ACT_Q8 and T[head_name].tensor_type.name.lower() in IQ_FMTS
logits = Wh @ (q8_ref(hs[-1:])[0] if HEAD_Q8 else hs[-1]).astype(np.float64)
if VHEAD:   # decode.head.verify: the kernels read g_prep_bf16r_q8_0's copy of the BF16 head with int8 activations
    logits = q8_rows_dot(Wh, q8_ref(hs[-1:]))[0]
VQB = cfg["vocab"] * H // 32 * 34   # bytes of that copy
VQ_PREP = (f"""  %vb = check.literal value({cfg["vocab"] * H // 32}) : index
  %vo = check.literal value(0) : i64
  %wq = check.generate.fill value(0) : tensor<{VQB}xi8>
  kernel.launch @g_prep_bf16r_q8_0[%vb](%vb, %vo, %vo, %vo, %wq, %w) : [index](index, i64, i64, i64, tensor<{VQB}xi8>, {{hwt}})
""")
meta = np.zeros(4 + 9, np.int32); meta[0] = 1; meta[4 + 0] = t; meta[4 + 6] = 1
order = np.argsort(-logits)
for n, a in [("hd_meta", meta), ("hd_h", hs), ("hd_w", raw(head_name)), ("hd_out", np.array([order[0]], np.int32))]:
    save(n, a)
CH = (cfg["vocab"] + 127) // 128
eos = set([cfg["eos_id"]] + cfg.get("extra_eos_ids", []))
print("head test: expected token", order[0], "logit gap to runner-up", float(logits[order[0]] - logits[order[1]]))
hwt = ty(raw(head_name))
cases.append(f"""check.case public @head_argmax {{
  %spans = check.literal value(1) : index
  %t = check.literal value({t}) : index
  %meta = check.file.read.npy path("hd_meta.npy") : tensor<13xi32>
  %h = check.file.read.npy path("hd_h.npy") : tensor<{t}x{H}xf32>
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %expect = check.file.read.npy path("hd_out.npy") : tensor<1xi32>
  %partials = check.generate.fill value(0) : tensor<{CH * 2}xi32>
  %logits = check.generate.fill value(0.0) : tensor<{CH * 128}xf32>
  %out = check.generate.fill value(0) : tensor<1xi32>
""" + (f"""  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{t}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, tensor<{t}x{H}xf32>, tensor<{t}x{2 * H}xi8>)
""" + (VQ_PREP.replace("{hwt}", hwt) + f"""  kernel.launch @g_head_mv_q8[%spans](%spans, %t, %meta, %hq, %wq, %partials, %logits) : [index](index, index, tensor<13xi32>, tensor<{t}x{2 * H}xi8>, tensor<{VQB}xi8>, tensor<{CH * 2}xi32>, tensor<{CH * 128}xf32>)""" if VHEAD else
      f"""  kernel.launch @g_head_mv_q8[%spans](%spans, %t, %meta, %hq, %w, %partials, %logits) : [index](index, index, tensor<13xi32>, tensor<{t}x{2 * H}xi8>, {hwt}, tensor<{CH * 2}xi32>, tensor<{CH * 128}xf32>)""") if HEAD_Q8 or VHEAD else
      f"""  kernel.launch @g_head_mv[%spans](%spans, %t, %meta, %h, %w, %partials, %logits) : [index](index, index, tensor<13xi32>, tensor<{t}x{H}xf32>, {hwt}, tensor<{CH * 2}xi32>, tensor<{CH * 128}xf32>)""") + f"""
  kernel.launch @g_head_select[%spans](%spans, %meta, %partials, %logits, %out) : [index](index, tensor<13xi32>, tensor<{CH * 2}xi32>, tensor<{CH * 128}xf32>, tensor<1xi32>)
  check.expect.equal actual(%out) expected(%expect) : tensor<1xi32>
  check.return
}}
""")
# @head_argmax_negcontrol (E398): the runner-up token expected (one code off the argmax) must FAIL. Recurrence it guards: a select
# check that cannot tell the argmax from its neighbour (e.g. %out unwritten and the expectation zero-filled, or compared with itself).
save("hd_outn", np.array([order[1]], np.int32))
cases.append(negtwin(cases[-1], ('path("hd_out.npy")', 'path("hd_outn.npy")')))
# 3a''. logits export (loom-skills#736): the flagged selected span's full row lands in `outputs` at the 32768-byte region, bit-exact;
# a selected span without the top_k flag and a flagged span beyond the slots export nothing. (Softcap models: the capped value, close.)
LS, SLOTS = 3, 2
lg = np.random.default_rng(736).standard_normal((LS, CH * 128)).astype(np.float32) * 5   # its own generator: a draw from `rng` would shift every later case's inputs
lg[:, cfg["vocab"]:] = -3.0e38                                       # padded columns, as g_head_mv writes them
lm = np.zeros(4 + 9 * LS, np.int32); lm[0] = LS
lm[4 + 6] = 1; lm[4 + 7] = (1 << 30) | 40                            # span 0: selected, export flag, k = 40
lm[4 + 9 + 6] = 1; lm[4 + 9 + 7] = 40                                # span 1: selected, no flag
lm[4 + 18 + 6] = 1; lm[4 + 18 + 7] = (1 << 30) | 40                  # span 2: flagged but beyond the slots
region = 32768 // 4
exp_out = np.zeros(region + LS * CH * 128, np.float32)
_sc = cfg.get("logit_softcap") or 0.0
if _sc:
    _ls = cfg.get("logit_scale") or 1.0
    row = np.where(np.arange(CH * 128) < cfg["vocab"], _sc * np.tanh(lg[0] * (_ls / _sc)), lg[0])
else:
    row = lg[0]
exp_out[region:region + CH * 128] = row
for n, a in [("lx_meta", lm), ("lx_logits", lg), ("lx_out", exp_out)]:
    save(n, a)
cases.append(f"""check.case public @logits_export {{
  %spans = check.literal value({LS}) : index
  %slots = check.literal value({SLOTS}) : index
  %meta = check.file.read.npy path("lx_meta.npy") : tensor<{lm.size}xi32>
  %logits = check.file.read.npy path("lx_logits.npy") : tensor<{LS}x{CH * 128}xf32>
  %expect = check.file.read.npy path("lx_out.npy") : tensor<{exp_out.size}xf32>
  %out = check.generate.fill value(0.0) : tensor<{exp_out.size}xf32>
  kernel.launch @g_logits_export[%spans](%spans, %slots, %meta, %logits, %out) : [index](index, index, tensor<{lm.size}xi32>, tensor<{LS}x{CH * 128}xf32>, tensor<{exp_out.size}xf32>)
  check.expect.close actual(%out) expected(%expect) atol({"1.0e-3" if _sc else "0.0"}) rtol({"1.0e-3" if _sc else "0.0"}) nan(different) : tensor<{exp_out.size}xf32>
  check.return
}}
""")
# 3a'. multi-span int8 head: the 4/8/16-span kernels must give every span's logits and argmax partials bit-identical to
# the 1-span kernel (verification rounds like decode); 16 and 12 live spans (a partial span group)
if HEAD_Q8 or VHEAD:   # VHEAD: over the load-time Q8_0 copy (g_prep_bf16r_q8_0) of the BF16 head
    hwq = f"tensor<{VQB}xi8>" if VHEAD else hwt
    for S in (16, 12):
        hm = np.zeros(4 + 9 * S, np.int32); hm[0] = S
        for j in range(S):
            hm[4 + 9 * j + 0] = 1; hm[4 + 9 * j + 4] = j; hm[4 + 9 * j + 6] = 1
        save(f"hdm_meta{S}", hm); save(f"hdm_h{S}", rng.standard_normal((S, H)).astype(np.float32))
        mt, ht = f"tensor<{hm.size}xi32>", f"tensor<{S}x{H}xf32>"
        def hl(k, tag):
            return (f"  %p{tag} = check.generate.fill value(0) : tensor<{S * CH * 2}xi32>\n  %l{tag} = check.generate.fill value(0.0) : tensor<{S * CH * 128}xf32>\n"
                    f"  kernel.launch @{k}[%spans](%spans, %t, %meta, %hq, {'%wq' if VHEAD else '%w'}, %p{tag}, %l{tag}) : [index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {hwq}, tensor<{S * CH * 2}xi32>, tensor<{S * CH * 128}xf32>)\n")
        variants = [("g_head_mv_t4_q8", "4"), ("g_head_mv_t8_q8", "8"), ("g_head_mv_t16_q8", "16")]
        cases.append(f"""check.case public @head_spans{S} {{
  %spans = check.literal value({S}) : index
  %t = check.literal value({S}) : index
  %meta = check.file.read.npy path("hdm_meta{S}.npy") : {mt}
  %h = check.file.read.npy path("hdm_h{S}.npy") : {ht}
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{S}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, {ht}, tensor<{S}x{2 * H}xi8>)
""" + (VQ_PREP.replace("{hwt}", hwt) if VHEAD else "") + hl("g_head_mv_q8", "1") + "".join(hl(k, tag) for k, tag in variants) + "".join(
            f"  check.expect.close actual(%l{tag}) expected(%l1) atol(0.0) rtol(0.0) nan(different) : tensor<{S * CH * 128}xf32>\n"
            f"  check.expect.equal actual(%p{tag}) expected(%p1) : tensor<{S * CH * 2}xi32>\n" for _, tag in variants) + "  check.return\n}\n")
# 3b. attention chain: [q/gate split] -> qk norm + rope + paged KV store -> split-K attention -> combine (gate)
t, ctx = 4, 64
pos = np.arange(t)
gate_kind = cfg.get("attn_gate", False)
q = rng.standard_normal((t, QH, D)).astype(np.float32); k = rng.standard_normal((t, KVH, D)).astype(np.float32)
v = rng.standard_normal((t, KVH, D)).astype(np.float32); gate = rng.standard_normal((t, QH, D)).astype(np.float32)
qr = rope(norm(q + bq, qn) if cfg["qk_norm"] else q + bq); kr = rope(norm(k + bk, kn) if cfg["qk_norm"] else k + bk)
# the paged KV cache holds F16 K and V: with large biases (k up to |130|) their rounding moves the output past atol
kr, vs = (kv_seen(a) for a in (kr, v + bv))   # (KV8: the int8 codes x scale the readers see)
att = np.zeros((t, QH, D))
sinks = deq(f"blk.{A0}.attn_sinks.weight") if cfg.get("attn_sinks") else np.zeros(QH, np.float32)
for hh in range(QH):
    kv = hh // (QH // KVH); sc = qr[:, hh] @ kr[:, kv].T / np.sqrt(D); sc[np.triu_indices(t, 1)] = -1e30
    if cfg.get("attn_sinks"):
        mx = np.maximum(sc.max(-1, keepdims=True), sinks[hh]); pr = np.exp(sc - mx); pr /= pr.sum(-1, keepdims=True) + np.exp(sinks[hh] - mx)
    else:
        pr = np.exp(sc - sc.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
    att[:, hh] = pr @ vs[:, kv]
gh = rng.standard_normal((t, QH)).astype(np.float32)   # per-head gate logits (attn_gate "per_head")
if gate_kind == "per_head":
    gate = np.repeat(gh[:, :, None], D, 2)
if gate_kind:
    att = att * gate_act(gate)
blocks = (ctx + 15) // 16
orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)  # record: map origin 40; identity page map
info = np.zeros((t, 4), np.int32); info[:, 1] = pos; info[:, 2] = 1
S = 64
for n, a in [("a_q", q.reshape(t, -1)), ("a_k", k.reshape(t, -1)), ("a_v", v.reshape(t, -1)), ("a_g", gate.reshape(t, -1)),
             ("a_qg", np.stack([q, gate], 2).reshape(t, -1)), ("a_gh", gh), ("a_qkv", np.concatenate([q, k, v], 1).reshape(t, -1)), ("a_info", info), ("a_orig", orig), ("a_sinks", sinks.astype(np.float32)), ("a_o", att.reshape(t, -1).astype(np.float32))]:
    save(n, a)
QD = QH * D
split_text = ""
if gate_kind == "fused_q":
    split_text = f"""  %qg = check.file.read.npy path("a_qg.npy") : tensor<{t}x{2 * QD}xf32>
  kernel.launch @g_split_qgate[%t](%t, %qg, %q, %g) : [index](index, tensor<{t}x{2 * QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>)
"""
if gate_kind == "per_head":   # g_gate_heads broadcasts each head's logit over its D dims
    split_text += f"""  %gh = check.file.read.npy path("a_gh.npy") : tensor<{t}x{QH}xf32>
  kernel.launch @g_gate_heads[%t](%t, %gh, %g) : [index](index, tensor<{t}x{QH}xf32>, tensor<{t}x{QD}xf32>)
"""
QKV = cfg.get("attn_qkv", False)
if QKV:   # one fused [q | k | v] projection row per token: g_split_qkv fills q, k and v
    split_text += f"""  %qkv = check.file.read.npy path("a_qkv.npy") : tensor<{t}x{QD + 2 * KVH * D}xf32>
  kernel.launch @g_split_qkv[%t](%t, %qkv, %q, %k, %v) : [index](index, tensor<{t}x{QD + 2 * KVH * D}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{t}x{KVH * D}xf32>)
"""
cases.append(f"""check.case public @attention_chain {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %rope = check.literal value(1) : i32
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({ctx}) : index
  %q = {"check.generate.fill value(0.0)" if gate_kind == "fused_q" or QKV else 'check.file.read.npy path("a_q.npy")'} : tensor<{t}x{QD}xf32>
  %g = {"check.generate.fill value(0.0)" if gate_kind in ("fused_q", "per_head") else 'check.file.read.npy path("a_g.npy")'} : tensor<{t}x{QD}xf32>
  %k = {"check.generate.fill value(0.0)" if QKV else 'check.file.read.npy path("a_k.npy")'} : tensor<{t}x{KVH * D}xf32>
  %v = {"check.generate.fill value(0.0)" if QKV else 'check.file.read.npy path("a_v.npy")'} : tensor<{t}x{KVH * D}xf32>
  %qn = check.file.read.npy path("r_qn.npy") : tensor<{D}xf32>
  %kn = check.file.read.npy path("r_kn.npy") : tensor<{D}xf32>
  %info = check.file.read.npy path("a_info.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("a_orig.npy") : tensor<{10 + blocks}xi32>
  %eo = check.file.read.npy path("a_o.npy") : tensor<{t}x{QD}xf32>
  %sinks = check.file.read.npy path("a_sinks.npy") : tensor<{QH}xf32>
  %arena = check.generate.fill {KV_FILL} : {kv_arena_ty(ctx)}
  %pacc = check.generate.fill value(0.0) : tensor<{t * QH * S * D}xf32>
  %pml = check.generate.fill value(0.0) : tensor<{t * QH * S * 2}xf32>
  %o = check.generate.fill value(0.0) : tensor<{t}x{QD}xf32>
{split_text}{B_DECL}{mr_decl(t)}  kernel.launch @g_qk_rope_store[%t](%t, %layer, %rope, %ctx, %pool, %q, %k, %v, %qn, %kn, %info, %orig, %arena{MR_ARGS}{B_ARGS}) : [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{D}xf32>, tensor<{D}xf32>, tensor<{t}x4xi32>, tensor<{10 + blocks}xi32>, {kv_arena_ty(ctx)}{mr_types(t)}{B_TYPES})
  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml) : [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x4xi32>, tensor<{10 + blocks}xi32>, {kv_arena_ty(ctx)}, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>)
  kernel.launch @g_attention_combine[%t](%t, %sliding, %info, %pacc, %pml, {"%sinks" if cfg.get("attn_sinks") else "%g" if gate_kind else "%q"}, %o) : [index](index, i32, tensor<{t}x4xi32>, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>, {f"tensor<{QH}xf32>" if cfg.get("attn_sinks") else f"tensor<{t}x{QD}xf32>"}, tensor<{t}x{QD}xf32>)
  check.expect.close actual(%o) expected(%eo) atol(3.0e-3) rtol(3.0e-3) nan(different) : tensor<{t}x{QD}xf32>
  check.return
}}
""")
_chain = cases[-1]   # the attention chain case: the variants below are derived from it
if gate_kind == "fused_q" and os.environ.get("ROPE_QG") == "1":   # choice prefill.attn.rope_qg: the fused q|gate RoPE kernel replaces g_split_qgate + g_qk_rope_store
    _c = _chain.replace("@attention_chain", "@attention_chain_qg", 1)
    _c = _c.replace(f"  kernel.launch @g_split_qgate[%t](%t, %qg, %q, %g) : [index](index, tensor<{t}x{2 * QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>)\n", "", 1)
    _c = _c.replace("kernel.launch @g_qk_rope_store[%t](%t, %layer, %rope, %ctx, %pool, %q, ", "kernel.launch @g_qk_rope_store_qg[%t](%t, %layer, %rope, %ctx, %pool, %qg, %q, %g, ", 1)
    _c = _c.replace(f": [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>,",
                    f": [index](index, index, i32, index, index, tensor<{t}x{2 * QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>,", 1)
    assert "@g_qk_rope_store_qg[" in _c and "@g_split_qgate" not in _c and f"tensor<{t}x{2 * QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>" in _c
    cases.append(_c)
# 3b'. the same chain on a KV pool of more than 2^20 positions whose pages sit at the top of it (the SDK sizes the pool from --memory_bytes;
# the kernels' `llm.pool` range is 16..2147483584): K and V written by g_qk_rope_store and read by g_attention_split at byte offsets past 2^31,
# against the same numpy reference. A package whose KV per position is too large for a 2^31-element arena has no such case.
_KD = KVH * D
# KV8: the arena spans the scale plane (SP8 + 1 planes); a pool whose scale plane starts past 2^31 bytes (an arena of
# ~2.4 GB) instead of a pool above 2^20 positions, which would need tens of GB of arena here
_big = (-(-2_250_000_000 // (SP8 * POS8)) if KV8_LIVE else max(1048576 + 4096, -(-1_300_000_000 // (2 * _KD))))
_big = -(-_big // 64) * 64
if ((SP8 + 1) * _big * POS8 // 4 if KV8_LIVE else 2 * _big * _KD) < 2**31:
    _ob = orig.copy(); _ob[10:] = _big // 16 - blocks + np.arange(blocks)   # physical pages: the last `blocks` pages of the pool
    save("a_orig_big", _ob)
    _c = _chain.replace("@attention_chain", "@attention_bigpool", 1).replace(f"%pool = check.literal value({ctx})", f"%pool = check.literal value({_big})")
    _c = _c.replace('path("a_orig.npy")', 'path("a_orig_big.npy")').replace(kv_arena_ty(ctx), kv_arena_ty(_big))
    assert _c != _chain and kv_arena_ty(_big) in _c
    cases.append(_c)
    print(f"attention_bigpool: pool {_big} positions ({((SP8 + 1) * _big * POS8 if KV8_LIVE else 2 * _big * _KD * 2) / 2**30:.1f} GiB arena), pages {_big // 16 - blocks}..{_big // 16 - 1}")
# 3c. prefill attention on a span that CONTINUES stored KV: history positions [0, p0) are written
# by g_qk_rope_store, then a span at p0 (t tokens, the last `pad` rows not live) runs the prefill
# path (g_attention_flash2 on the listed 16-token tiles + the listed split/combine fallback for the
# rest) and, separately, the decode path (g_attention_split + combine). Both vs numpy, on a
# sliding and a non-sliding layer with that layer's real norms and sinks.
# The decode half's tolerance matches the flash half's atol: scalar.expf<afn> carries ~1e-3 relative error, which sits at the old 1.5e-3
# for a small output element (Flint pc_part_2 after a new case shifted the random stream: 1.62e-3 against 1.61e-3 allowed).
def prefill_cont_case(li, p0, t, pad, tag, qscale=1.0):
    sl = 1 if li in set(cfg.get("sliding_layers", [])) else 0
    rp = 0 if li in set(cfg.get("nope_layers", [])) else 1
    W = cfg.get("sliding_window") or 0
    qn_ = (deq(f"blk.{li}.attn_q_norm.weight") if cfg["qk_norm"] else np.ones(D, np.float32)) * np.float32(qscale)
    kn_ = deq(f"blk.{li}.attn_k_norm.weight") if cfg["qk_norm"] else np.ones(D, np.float32)
    snk = deq(f"blk.{li}.attn_sinks.weight").astype(np.float32) if cfg.get("attn_sinks") else np.zeros(QH, np.float32)
    n = p0 + t; ctx = ((n + 15) // 16) * 16 + 64; blocks = ctx // 16
    allpos = np.arange(n)
    qa = (rng.standard_normal((n, QH, D)) * (1.0 if cfg["qk_norm"] else qscale)).astype(np.float32); ka = rng.standard_normal((n, KVH, D)).astype(np.float32)
    va = rng.standard_normal((n, KVH, D)).astype(np.float32)
    qr_ = norm(qa, qn_) if cfg["qk_norm"] else qa; kr_ = norm(ka, kn_) if cfg["qk_norm"] else ka
    if rp: qr_, kr_ = rope(qr_, at=allpos), rope(kr_, at=allpos)
    kf = kr_.astype(np.float16).astype(np.float64); vf = va.astype(np.float16).astype(np.float64)
    live = np.ones(t, bool); live[t - pad:] = False
    att = np.zeros((t, QH, D))
    for i in range(t):
        if not live[i]: continue
        p = p0 + i; lo = max(0, p - (W - 1)) if (sl and W) else 0
        for hh in range(QH):
            kv = hh // (QH // KVH)
            sc = kf[lo:p + 1, kv] @ qr_[p, hh].astype(np.float64) / np.sqrt(D)
            mx = max(sc.max(), snk[hh]) if cfg.get("attn_sinks") else sc.max()
            pr = np.exp(sc - mx); den = pr.sum() + (np.exp(snk[hh] - mx) if cfg.get("attn_sinks") else 0.0)
            att[i, hh] = (pr @ vf[lo:p + 1, kv]) / den
    orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)
    hinfo = np.zeros((p0, 4), np.int32); hinfo[:, 1] = allpos[:p0]; hinfo[:, 2] = 1
    sinfo = np.zeros((t, 4), np.int32); sinfo[:, 1] = allpos[p0:]; sinfo[:, 2] = live
    att_f = np.where(flash_covered(sinfo)[:, None, None], att, 0.0)   # flash2 and its partial kernel write the listed tiles only
    for nn, a in [("hq", qa[:p0].reshape(p0, -1)), ("hk", ka[:p0].reshape(p0, -1)), ("hv", va[:p0].reshape(p0, -1)), ("hinfo", hinfo),
                  ("sq", qa[p0:].reshape(t, -1)), ("sk", ka[p0:].reshape(t, -1)), ("sv", va[p0:].reshape(t, -1)), ("sinfo", sinfo),
                  ("orig", orig), ("qn", qn_.astype(np.float32)), ("kn", kn_.astype(np.float32)), ("sinks", snk), ("o", att.reshape(t, -1).astype(np.float32)), ("of", att_f.reshape(t, -1).astype(np.float32)),
                  # a used KV pool: positions this sequence never wrote hold another sequence's keys and values
                  ("arena", (rng.standard_normal(2 * ctx * KVH * D) * 4).astype(np.float16))]:
        save(f"{tag}_{nn}", a)
    print(f"{tag}: layer {li} sliding={sl} rope={rp} p0={p0} t={t} pad={pad} |o| max {np.abs(att).max():.4f} mean {np.abs(att).mean():.5f}")
    QD = QH * D; KD = KVH * D; AR = f"tensor<{2 * ctx * KD}xf16>"; OT = f"tensor<{t}x{QD}xf32>"
    S = 64; S16 = 16
    gt = f"tensor<{QH}xf32>" if cfg.get("attn_sinks") else OT
    # a gated model's flash2 and combine kernels scale the output by the gate: pass a saturated one so the numpy reference (ungated) holds
    # (the query used to stand in for it, which scaled every element by sigmoid(q): LFM3-1.7B pc_gqa, expected -0.038 vs -0.027)
    gate_fill = "1.0" if cfg.get("attn_gate_act") == "softplus" else "40.0"   # sigmoid(40) = 1.0 in f32; softplus gates hold the value
    gv = "%sinks" if cfg.get("attn_sinks") else "%pcgate" if cfg.get("attn_gate") else "%sq"
    # projection biases (if the model has them) are zero here: g_qk_rope_store's bias add is checked by @qk_rope
    ZB_DECL = "".join(f"  %zb{p} = check.generate.fill value(0.0) : tensor<{BW[p]}xf32>\n" for p in BIAS)
    ZB_ARGS = "".join(f", %zb{p}" for p in BIAS)
    def st(tt, pre):
        mr = (f"  %{pre}mr_meta = check.file.read.npy path(\"mr_meta.npy\") : tensor<16xi32>\n  %{pre}mr_ids = check.generate.fill value(0) : tensor<{tt * 8}xi32>\n" if MR else "")
        mra = f", %{pre}mr_meta, %{pre}mr_ids" if MR else ""
        return (mr + f"  kernel.launch @g_qk_rope_store[%{pre}t](%{pre}t, %layer, %rope, %ctx, %pool, %{pre}q, %{pre}k, %{pre}v, %qn, %kn, %{pre}info, %orig, %arena{mra}{ZB_ARGS}) : "
                f"[index](index, index, i32, index, index, tensor<{tt}x{QD}xf32>, tensor<{tt}x{KD}xf32>, tensor<{tt}x{KD}xf32>, tensor<{D}xf32>, tensor<{D}xf32>, tensor<{tt}x4xi32>, tensor<{10 + blocks}xi32>, {AR}{mr_types(tt)}{B_TYPES})\n")
    cases.append(f"""check.case public @{tag} {{
  %ht = check.literal value({p0}) : index
  %st = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %rope = check.literal value({rp}) : i32
  %sliding = check.literal value({sl}) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({ctx}) : index
  %hq = check.file.read.npy path("{tag}_hq.npy") : tensor<{p0}x{QD}xf32>
  %hk = check.file.read.npy path("{tag}_hk.npy") : tensor<{p0}x{KD}xf32>
  %hv = check.file.read.npy path("{tag}_hv.npy") : tensor<{p0}x{KD}xf32>
  %hinfo = check.file.read.npy path("{tag}_hinfo.npy") : tensor<{p0}x4xi32>
  %sq = check.file.read.npy path("{tag}_sq.npy") : {OT}
  %sk = check.file.read.npy path("{tag}_sk.npy") : tensor<{t}x{KD}xf32>
  %sv = check.file.read.npy path("{tag}_sv.npy") : tensor<{t}x{KD}xf32>
  %sinfo = check.file.read.npy path("{tag}_sinfo.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("{tag}_orig.npy") : tensor<{10 + blocks}xi32>
  %qn = check.file.read.npy path("{tag}_qn.npy") : tensor<{D}xf32>
  %kn = check.file.read.npy path("{tag}_kn.npy") : tensor<{D}xf32>
  %sinks = check.file.read.npy path("{tag}_sinks.npy") : tensor<{QH}xf32>
  %eo = check.file.read.npy path("{tag}_o.npy") : {OT}
  %eof = check.file.read.npy path("{tag}_of.npy") : {OT}
  %arena = check.file.read.npy path("{tag}_arena.npy") : {AR}
  %pacc = check.generate.fill value(0.0) : tensor<{t * QH * S * D}xf32>
  %pml = check.generate.fill value(0.0) : tensor<{t * QH * S * 2}xf32>
  %o_pre = check.generate.fill value(0.0) : {OT}
{f"  %pcgate = check.generate.fill value({gate_fill}) : {OT}" + chr(10) if cfg.get("attn_gate") and not cfg.get("attn_sinks") else ""}  %o_dec = check.generate.fill value(0.0) : {OT}
{ZB_DECL}{st(p0, "h")}{st(t, "s")}{list_launch("%st", t, "%sinfo")}  kernel.launch @g_attention_flash2[%st](%st, %layer, %sliding, %ctx, %pool, %sq, {gv}, %sinfo, %tiles, %orig, %arena, %o_pre) : [index](index, index, i32, index, index, {OT}, {gt}, tensor<{t}x4xi32>, tensor<{t}xi32>, tensor<{10 + blocks}xi32>, {AR}, {OT})
  kernel.launch @g_attention_split[%st](%st, %layer, %sliding, %ctx, %pool, %sq, %sinfo, %orig, %arena, %pacc, %pml) : [index](index, index, i32, index, index, {OT}, tensor<{t}x4xi32>, tensor<{10 + blocks}xi32>, {AR}, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>)
  kernel.launch @g_attention_combine[%st](%st, %sliding, %sinfo, %pacc, %pml, {gv}, %o_dec) : [index](index, i32, tensor<{t}x4xi32>, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>, {gt}, {OT})
  check.expect.close actual(%o_dec) expected(%eo) atol(2.5e-3) rtol(3.0e-3) nan(different) : {OT}
  check.expect.close actual(%o_pre) expected(%eof) atol(2.5e-3) rtol(1.0e-2) nan(different) : {OT}
  check.return
}}
""")
# gen_llm.gqa_split: head_dim 128 packages (drafting ones too, but the segment path) decode past attn_rules.ATTN_GQA_FROM visible keys with the K/V-once kernel body;
# no other case here reaches 4096 keys, so this span (4296 keys, decode path vs numpy) is its only coverage
_draft = cfg.get("draft") or json.loads(os.environ.get("LLM_DRAFT") or "null") or {}
from gen_gdn import single_form  # noqa: E402  the recurrence form gen_llm.py built (one form for MTP drafting)
single_form(_draft.get("kind"))
_seg = bool(_draft.get("kind") and D in (64, 128) and KVH <= 2)   # gen_llm.seg_tokens(): drafting builds with few KV heads take the segment path
_gqa = attn_rules.gqa(bool(_draft.get("kind")), _seg, D) and attn_rules.paged(attn_rules.UNROLL) and attn_rules.butterfly(attn_rules.UNROLL)
if _gqa and D == 128 and os.environ.get("PREFILL_CONT", "1") != "0":
    prefill_cont_case(A0, attn_rules.ATTN_GQA_FROM + 200, 16, 0, "pc_gqa")
if cfg.get("attn_sinks") and os.environ.get("PREFILL_CONT", "1") != "0":
    _sl = cfg.get("sliding_layers") or []
    _ns = [i for i in range(cfg["layers"]) if i not in set(_sl) and i not in set(cfg.get("recurrent_layers", []))]
    _p0 = max(300, (cfg.get("sliding_window") or 0) + 100)
    for _li in ([_sl[0]] if _sl else []) + _ns[:1]:
        prefill_cont_case(_li, _p0, 48, 0, f"pc_full_{_li}")     # 3 uniform tiles: flash2 only
        prefill_cont_case(_li, _p0, 48, 7, f"pc_part_{_li}")     # last tile partly padding: listed fallback
        prefill_cont_case(_li, _p0, 48, 0, f"pc_small_{_li}", 0.1)  # small scores: the sink dominates the softmax
        prefill_cont_case(_li, 64, 64, 60, f"pc_reuse_{_li}")    # a reused 64-token prefix, 4 new tokens in a 64-row epoch
# 3d. long-context decode over verification spans (gen_llm.py seg_attention: drafting builds, head_dim 64/128, at
# most 2 KV heads): one decode epoch of three sequences, KV written straight into a paged pool (each row its own
# pages). Row 0's 8-token span crosses SEG_MIN (the first tokens stay on g_attention_split, then a span, then tokens
# past the span length one at a time), row 1 is one span at a position that is not block-aligned (partial first and
# last blocks), row 2 a single token. g_attention_split then g_attention_combine; every token vs numpy (causal, per row).
def seg_case(li):
    G_ = QH // KVH; SEG_MIN = int(os.environ.get("SEG_MIN", "8192"))   # gen_llm.py's
    TS = min(cfg["draft"]["depth"] + 1, 65536 // (G_ * 4 * (D + 32)))
    rows = [(0, SEG_MIN - 3, 8), (1, SEG_MIN + 37, TS), (2, SEG_MIN + 100, 1)]   # (row, first position, tokens)
    ctx = ((max(p + n for _, p, n in rows) + 15) // 16) * 16 + 32; blocks = ctx // 16; R = len(rows); pool = R * ctx
    info, toks = [], []
    for r, p0, n in rows:
        for i in range(n):
            info.append([r, p0 + i, 1, 0]); toks.append((r, p0 + i))
    info = np.array(info, np.int32); t = len(toks)
    kv = (rng.standard_normal((R, ctx, 2, KVH, D)) * 0.5).astype(np.float16)   # [row, position, K/V, head, dim]
    # each query points at the key one position AFTER its own (scaled up): a key leaking past a token's causal end
    # dominates its output, and an off-by-one or a span-shared range shows at once
    q = rng.standard_normal((t, QH, D)).astype(np.float32)
    for i, (r, p) in enumerate(toks):
        q[i] += 3 * kv[r, p + 1, 0].astype(np.float32)[np.arange(QH) // G_]
    orig = np.zeros(10 * R + R * blocks, np.int32)
    arena = np.zeros((2, pool, KVH, D), np.float16)
    for r in range(R):
        orig[r * 10 + 8] = (10 * R + r * blocks) * 4
        orig[10 * R + r * blocks:10 * R + (r + 1) * blocks] = np.arange(blocks) + r * blocks
        arena[0, r * ctx:(r + 1) * ctx] = kv[r, :, 0]; arena[1, r * ctx:(r + 1) * ctx] = kv[r, :, 1]
    att = np.zeros((t, QH, D))
    for i, (r, p) in enumerate(toks):
        for hh in range(QH):
            k_, v_ = kv[r, :p + 1, 0, hh // G_].astype(np.float64), kv[r, :p + 1, 1, hh // G_].astype(np.float64)
            sc = k_ @ q[i, hh].astype(np.float64) / np.sqrt(D); pr = np.exp(sc - sc.max())
            att[i, hh] = pr @ v_ / pr.sum()
    tag = f"seg_batch_{li}"
    for nn, a in [("q", q.reshape(t, -1)), ("info", info), ("orig", orig), ("arena", arena.reshape(-1)), ("o", att.reshape(t, -1).astype(np.float32))]:
        save(f"{tag}_{nn}", a)
    print(f"{tag}: {t} tokens in {R} rows (span {TS}), positions {SEG_MIN - 3}..{SEG_MIN + 100}")
    QD, S = QH * D, 64
    OT, IT, RT, AR = f"tensor<{t}x{QD}xf32>", f"tensor<{t}x4xi32>", f"tensor<{len(orig)}xi32>", f"tensor<{2 * pool * KVH * D}xf16>"
    PA, PM = f"tensor<{t * QH * S * D}xf32>", f"tensor<{t * QH * S * 2}xf32>"
    cases.append(f"""check.case public @{tag} {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %q = check.file.read.npy path("{tag}_q.npy") : {OT}
  %info = check.file.read.npy path("{tag}_info.npy") : {IT}
  %orig = check.file.read.npy path("{tag}_orig.npy") : {RT}
  %arena = check.file.read.npy path("{tag}_arena.npy") : {AR}
  %eo = check.file.read.npy path("{tag}_o.npy") : {OT}
  %pacc = check.generate.fill value(0.0) : {PA}
  %pml = check.generate.fill value(0.0) : {PM}
  %o = check.generate.fill value(0.0) : {OT}
  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml) : [index](index, index, i32, index, index, {OT}, {IT}, {RT}, {AR}, {PA}, {PM})
  kernel.launch @g_attention_combine[%t](%t, %sliding, %info, %pacc, %pml, %q, %o) : [index](index, i32, {IT}, {PA}, {PM}, {OT}, {OT})
  check.expect.close actual(%o) expected(%eo) atol(1.5e-3) rtol(3.0e-3) nan(different) : {OT}
  check.return
}}
""")
# the drafting settings: the config's (a package's llm_config.json) or build.py's LLM_DRAFT (a pre-build cfg.json)
cfg.setdefault("draft", json.loads(os.environ.get("LLM_DRAFT") or "null"))
if cfg.get("draft") and not cfg.get("attn_gate") and not cfg.get("attn_sinks"):   # combine's gate input: none here
    seg_case([i for i in range(cfg["layers"]) if i not in set(cfg.get("sliding_layers") or []) | set(cfg.get("recurrent_layers", []))][0])
# 4. gated delta-net chain on one 5-token span at position 3 that continues the reader slot
if cfg.get("recurrent_layers"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gen_gdn import gdn_geometry
    G = gdn_geometry(cfg); HK, HV, DK, DV, K, C, VD = (G[k] for k in ("HK", "HV", "DK", "DV", "K", "C", "VD"))
    li = cfg["recurrent_layers"][0]; b = f"blk.{li}."
    conv_w = deq(b + "ssm_conv1d.weight").reshape(C, K).astype(np.float32)
    a_log = deq(b + "ssm_a").astype(np.float32); dt = deq(b + "ssm_dt.bias").astype(np.float32); nw = deq(b + "ssm_norm.weight").astype(np.float32)
    t, p0 = 40, 3   # over 32 tokens: the recurrence stores its outputs in 32-step batches
    qkv = rng.standard_normal((t, C)).astype(np.float32); hist0 = rng.standard_normal((K - 1, C)).astype(np.float32)
    S0 = (0.1 * rng.standard_normal((HV, DV, DK))).astype(np.float32)  # [head][b][a]
    alpha = rng.standard_normal((t, HV)).astype(np.float32); beta = rng.standard_normal((t, HV)).astype(np.float32)
    z = rng.standard_normal((t, VD)).astype(np.float32)
    full = np.concatenate([hist0, qkv], 0)
    conv = np.stack([(full[i:i + K] * conv_w.T).sum(0) for i in range(t)])
    silu = conv / (1 + np.exp(-conv)); hist1 = full[-(K - 1):]
    qs, ks, vs = silu[:, :HK * DK].reshape(t, HK, DK), silu[:, HK * DK:2 * HK * DK].reshape(t, HK, DK), silu[:, 2 * HK * DK:].reshape(t, HV, DV)
    qinv = 1 / np.sqrt((qs ** 2).sum(-1) + eps); kinv = 1 / np.sqrt((ks ** 2).sum(-1) + eps)
    inv = np.stack([qinv, kinv], -1).reshape(t, 2 * HK)
    S = S0.astype(np.float64).copy(); raw_o = np.zeros((t, HV, DV))
    for i in range(t):
        for h in range(HV):
            kh = (h // (HV // HK) if G_GROUPED else h % HK); q = qs[i, kh] * qinv[i, kh] / np.sqrt(DK); k = ks[i, kh] * kinv[i, kh]
            g = np.log1p(np.exp(alpha[i, h] + dt[h])) * a_log[h]
            St = S[h] * np.exp(g)                      # [b][a]
            d = (vs[i, h] - St @ k) / (1 + np.exp(-beta[i, h]))
            St = St + np.outer(d, k); S[h] = St; raw_o[i, h] = St @ q
    o = raw_o / np.sqrt((raw_o ** 2).mean(-1, keepdims=True) + eps) * nw * (z.reshape(t, HV, DV) / (1 + np.exp(-z.reshape(t, HV, DV))))
    LB, SB = G["layer_bytes"], G["state_bytes"]
    arena = np.zeros(2 * LB // 4, np.float32)
    arena[:SB // 4] = S0.reshape(-1); arena[SB // 4:SB // 4 + (K - 1) * C] = hist0.reshape(-1)
    expect = arena.copy(); expect[LB // 4:LB // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
    expect[LB // 4 + SB // 4:LB // 4 + SB // 4 + (K - 1) * C] = hist1.reshape(-1)
    meta = np.zeros(4 + 9, np.int32); meta[0] = 1; meta[4 + 0] = t; meta[4 + 1] = p0; meta[4 + 3] = 0; meta[4 + 4] = 0
    origins = np.zeros(5, np.int64); origins[0] = 0; origins[1] = LB; origins[3] = p0
    info = np.zeros((t, 4), np.int32); info[:, 1] = p0 + np.arange(t); info[:, 2] = 1
    for n, a in [("g_meta", meta), ("g_orig", origins.view(np.int32)), ("g_info", info), ("g_arena", arena), ("g_expect", expect),
                 ("g_qkv", qkv), ("g_conv_w", conv_w.reshape(-1)), ("g_silu", silu.astype(np.float32)), ("g_inv", inv.astype(np.float32)),
                 ("g_alpha", alpha), ("g_beta", beta), ("g_a", a_log), ("g_dt", dt), ("g_nw", nw), ("g_z", z),
                 ("g_raw", raw_o.reshape(t, VD).astype(np.float32)), ("g_o", o.reshape(t, VD).astype(np.float32))]:
        save(n, a)
    AT = f"tensor<{2 * LB // 4}xf32>"
    cases.append(f"""check.case public @gdn_chain {{
  %t = check.literal value({t}) : index
  %spans = check.literal value(1) : index
  %layer = check.literal value(0) : index
  %meta = check.file.read.npy path("g_meta.npy") : tensor<13xi32>
  %orig = check.file.read.npy path("g_orig.npy") : tensor<10xi32>
  %info = check.file.read.npy path("g_info.npy") : tensor<{t}x4xi32>
  %arena = check.file.read.npy path("g_arena.npy") : {AT}
  %expect = check.file.read.npy path("g_expect.npy") : {AT}
  %qkv = check.file.read.npy path("g_qkv.npy") : tensor<{t}x{C}xf32>
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %esilu = check.file.read.npy path("g_silu.npy") : tensor<{t}x{C}xf32>
  %einv = check.file.read.npy path("g_inv.npy") : tensor<{t}x{2 * HK}xf32>
  %alpha = check.file.read.npy path("g_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("g_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %nw = check.file.read.npy path("g_nw.npy") : tensor<{DV}xf32>
  %z = check.file.read.npy path("g_z.npy") : tensor<{t}x{VD}xf32>
  %eraw = check.file.read.npy path("g_raw.npy") : tensor<{t}x{VD}xf32>
  %eo = check.file.read.npy path("g_o.npy") : tensor<{t}x{VD}xf32>
  %silu = check.generate.fill value(0.0) : tensor<{t}x{C}xf32>
  %inv = check.generate.fill value(0.0) : tensor<{t}x{2 * HK}xf32>
  %raw = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
  %o = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %meta, %info, %orig, %arena, %qkv, %w, %silu) : [index](index, index, index, tensor<13xi32>, tensor<{t}x4xi32>, tensor<10xi32>, {AT}, tensor<{t}x{C}xf32>, tensor<{C * K}xf32>, tensor<{t}x{C}xf32>)
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena, %qkv) : [index](index, index, index, tensor<13xi32>, tensor<10xi32>, {AT}, tensor<{t}x{C}xf32>)
  kernel.launch @g_gdn_qk_norm[%t](%t, %silu, %inv) : [index](index, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>)
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %meta, %orig, %arena, %silu, %inv, %alpha, %beta, %a, %dt, %raw) : [index](index, index, index, tensor<13xi32>, tensor<10xi32>, {AT}, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, tensor<{t}x{VD}xf32>)
  kernel.launch @g_gdn_norm_gate[%t](%t, %info, %raw, %nw, %z, %o) : [index](index, tensor<{t}x4xi32>, tensor<{t}x{VD}xf32>, tensor<{DV}xf32>, tensor<{t}x{VD}xf32>, tensor<{t}x{VD}xf32>)
  check.expect.close actual(%silu) expected(%esilu) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{C}xf32>
  check.expect.close actual(%inv) expected(%einv) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{2 * HK}xf32>
  check.expect.close actual(%raw) expected(%eraw) atol(1.0e-4) rtol(2.0e-3) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%o) expected(%eo) atol(1.0e-3) rtol(2.0e-3) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%arena) expected(%expect) atol(1.0e-4) rtol(1.0e-3) nan(different) : {AT}
  check.return
}}
""")
    # @gdn_chain_negcontrol (E398): the chain's output (g_gdn_norm_gate) with one value 10x its tolerance off must FAIL. Recurrence it
    # guards: the chain's last close check loosened or blind (an unwritten %o read as zeros against a zero expectation, nan(same))
    # so a wrong chain passes.
    save("g_on", one_off(o.reshape(t, VD).astype(np.float32), 1.0e-3, 2.0e-3, at=(t - 1) * VD))
    cases.append(negtwin(cases[-1], ('path("g_o.npy")', 'path("g_on.npy")')))
# 4b. g_gdn_recurrence alone on one launch of two spans: a fresh 37-token span (position 0) and a 5-token span that
# continues its reader slot, plus a 70-token span that runs in the prefill-form kernel (odd lengths: partial output batches; each span's own reader/writer slots).
if cfg.get("recurrent_layers"):
    from gen_gdn import chunk_mode as _cm
    _chunk11 = os.environ.get("GDN_CHUNK11", "0") == "1"   # gfx11 chunked prefill kernel in g_gdn_recurrence_pf's place (HRX-like E160)
    _chunk = bool(_cm(gdn_geometry(cfg))) or _chunk11   # chunked prefill kernel: spans of 64+ tokens are its (case gdn_chunk_spans), so this case keeps every span under 64
    spans_ = [(37, 0, False), (63 if _chunk else 70, 0, False), (5, 10, True)]; t = sum(L for L, _, _ in spans_); ns = len(spans_)
    x = rng.standard_normal((t, C)).astype(np.float32)
    qs, ks, vs = x[:, :HK * DK].reshape(t, HK, DK), x[:, HK * DK:2 * HK * DK].reshape(t, HK, DK), x[:, 2 * HK * DK:].reshape(t, HV, DV)
    qinv = 1 / np.sqrt((qs.astype(np.float64) ** 2).sum(-1) + eps); kinv = 1 / np.sqrt((ks.astype(np.float64) ** 2).sum(-1) + eps)
    inv = np.stack([qinv, kinv], -1).reshape(t, 2 * HK).astype(np.float32)
    alpha = rng.standard_normal((t, HV)).astype(np.float32); beta = rng.standard_normal((t, HV)).astype(np.float32)
    arena = np.zeros(2 * ns * LB // 4, np.float32); meta = np.zeros(4 + 9 * ns, np.int32); meta[0] = ns
    origins = np.zeros((ns, 5), np.int64); raw_o = np.zeros((t, HV, DV)); first = 0; finals = []
    for si, (L, p0, cont) in enumerate(spans_):
        rd, wr = 2 * si * LB, (2 * si + 1) * LB
        origins[si] = [rd, wr, 0, p0, 0]; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, first]
        S = np.zeros((HV, DV, DK))
        if cont:
            S0 = (0.3 * rng.standard_normal((HV, DV, DK))).astype(np.float32)
            arena[rd // 4:rd // 4 + SB // 4] = S0.reshape(-1); S = S0.astype(np.float64)
        for i in range(first, first + L):
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK); q = qs[i, kh] * qinv[i, kh] / np.sqrt(DK); k = ks[i, kh] * kinv[i, kh]
                St = S[h] * np.exp(np.log1p(np.exp(float(alpha[i, h]) + dt[h])) * a_log[h])
                d = (vs[i, h] - St @ k) / (1 + np.exp(-float(beta[i, h])))
                S[h] = St + np.outer(d, k); raw_o[i, h] = S[h] @ q
        finals.append((wr, S)); first += L
    expect = arena.copy()
    for wr, S in finals:
        expect[wr // 4:wr // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
    for n, a in [("gr_meta", meta), ("gr_orig", origins.reshape(-1).view(np.int32)), ("gr_arena", arena), ("gr_expect", expect),
                 ("gr_x", x), ("gr_inv", inv), ("gr_alpha", alpha), ("gr_beta", beta), ("gr_raw", raw_o.reshape(t, VD).astype(np.float32))]:
        save(n, a)
    AT = f"tensor<{2 * ns * LB // 4}xf32>"; MT = f"tensor<{4 + 9 * ns}xi32>"; OT = f"tensor<{10 * ns}xi32>"
    from gen_gdn import gdn_geometry as _gg, recurrence_pf as _rpf
    PF_LAUNCH = f'\n  kernel.launch @g_gdn_recurrence_pf[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %inv, %alpha, %beta, %a, %dt, %raw) : [index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, tensor<{t}x{VD}xf32>)' if _rpf(_gg(cfg)) else ""
    cases.append(f"""check.case public @gdn_recurrence_spans {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ns}) : index
  %layer = check.literal value(0) : index
  %meta = check.file.read.npy path("gr_meta.npy") : {MT}
  %orig = check.file.read.npy path("gr_orig.npy") : {OT}
  %arena = check.file.read.npy path("gr_arena.npy") : {AT}
  %expect = check.file.read.npy path("gr_expect.npy") : {AT}
  %x = check.file.read.npy path("gr_x.npy") : tensor<{t}x{C}xf32>
  %inv = check.file.read.npy path("gr_inv.npy") : tensor<{t}x{2 * HK}xf32>
  %alpha = check.file.read.npy path("gr_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("gr_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %eraw = check.file.read.npy path("gr_raw.npy") : tensor<{t}x{VD}xf32>
  %raw = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %inv, %alpha, %beta, %a, %dt, %raw) : [index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, tensor<{t}x{VD}xf32>){PF_LAUNCH}
  check.expect.close actual(%raw) expected(%eraw) atol(1.0e-4) rtol(2.0e-3) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%arena) expected(%expect) atol(1.0e-4) rtol(1.0e-3) nan(different) : {AT}
  check.return
}}
""")
    # @gdn_recurrence_spans_negcontrol (E398): one value of the continuing span's published state (its writer slot, the state the next
    # decode step reads) 10x the tolerance off must FAIL. Recurrence it guards: an arena check that cannot see a wrong published state
    # (loosened, or comparing the reader slot both sides leave as input).
    _wr = finals[-1][0] // 4; save("gr_expectn", one_off(expect, 1.0e-4, 1.0e-3, at=_wr))
    cases.append(negtwin(cases[-1], ('path("gr_expect.npy")', 'path("gr_expectn.npy")')))
def _pend_fix(arena, nslots):
    """decode.spec.gdn_fold_defer: test slots at the layer stride LB hold layer 0 only; its pending fold lives at the slot + pend_base
    (gen_gdn.gdn_geometry): the arena is extended to hold every slot's block and the blocks are zero (no pending fold)."""
    Gp = gdn_geometry(cfg)
    if not Gp.get("pend_stride"):
        return arena
    from gen_gdn import FOLD_W as _fw, PEND_HEAD as _ph
    block = (_ph + _fw * (HK * DK + VD + HV) * 4) // 4
    need = ((nslots - 1) * LB + Gp["pend_base"]) // 4 + block
    arena = np.concatenate([arena, np.zeros(max(0, need - arena.size), arena.dtype)])
    for sl in range(nslots):
        b = (sl * LB + Gp["pend_base"]) // 4
        arena[b:b + block] = 0
    return arena


# 4d. decode.spec.gdn_fold (gen_gdn.fold_kernels): a drafted verification of three speculative spans (4 tokens at a fork: reader !=
# writer, accepted 2; 4 tokens accepted 4; 3 tokens accepted 1), once with the fold path (g_gdn_conv_bank, g_gdn_recurrence_rec, then
# g_gdn_fold + g_gdn_fold_hist on the committed packet) and once with the replay path it replaces (verification, then conv + commit +
# q/k norms + recurrence over the accepted inputs). The verification outputs and the published state + conv history must be EQUAL
# (bit-exact); the replay's state is also checked against numpy so neither path is trivially unchanged.
from gen_gdn import fold_enabled as _fold_on  # noqa: E402
if cfg.get("recurrent_layers") and cfg.get("draft") and _fold_on(gdn_geometry(cfg)):
    spans_ = [(4, 10, 2, True), (4, 20, 4, False), (3, 30, 1, False)]   # (length, start, accepted, at the fork: reader != writer)
    t = sum(L for L, _, _, _ in spans_); ns = len(spans_)
    qkv = rng.standard_normal((t, C)).astype(np.float32)
    alpha = rng.standard_normal((t, HV)).astype(np.float32); beta = rng.standard_normal((t, HV)).astype(np.float32)
    arena = _pend_fix(np.zeros(2 * ns * LB // 4, np.float32), 2 * ns); meta = np.zeros(4 + 9 * ns, np.int32); meta[0] = ns
    comm = np.zeros(4 + 9 * ns, np.int32); comm[0] = ns
    origins = np.zeros((ns, 5), np.int64); info = np.zeros((t, 4), np.int32); info2 = np.zeros((t, 4), np.int32)
    expect = None; first = 0; finals = []
    for si, (L, p0, acc, fork) in enumerate(spans_):
        rd, wr = 2 * si * LB, (2 * si + 1) * LB
        origins[si] = [rd, wr, 0, p0, 0] if fork else [rd, rd, 0, 0, 0]
        src = rd
        S0 = (0.3 * rng.standard_normal((HV, DV, DK))).astype(np.float32); h0 = rng.standard_normal((K - 1, C)).astype(np.float32)
        arena[src // 4:src // 4 + SB // 4] = S0.reshape(-1); arena[src // 4 + SB // 4:src // 4 + SB // 4 + (K - 1) * C] = h0.reshape(-1)
        meta[4 + 9 * si:4 + 9 * si + 9] = [L, p0, 0, si, first, 0, 4, 0, 0]
        comm[4 + 9 * si:4 + 9 * si + 9] = [acc, p0, 0, si, first, 0, 0, 0, 0]
        info[first:first + L] = [[0, p0 + i, 1, si] for i in range(L)]
        info2[first:first + L] = [[0, p0 + i, 1 if i < acc else 0, si] for i in range(L)]
        full = np.concatenate([h0, qkv[first:first + acc]], 0).astype(np.float64)
        cv = np.stack([(full[i:i + K] * conv_w.T).sum(0) for i in range(acc)]); sv = cv / (1 + np.exp(-cv))
        qs_, ks_, vs_ = sv[:, :HK * DK].reshape(acc, HK, DK), sv[:, HK * DK:2 * HK * DK].reshape(acc, HK, DK), sv[:, 2 * HK * DK:].reshape(acc, HV, DV)
        ks_ = ks_ / np.sqrt((ks_ ** 2).sum(-1, keepdims=True) + eps)
        S = S0.astype(np.float64)
        for i in range(acc):
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK)
                St = S[h] * np.exp(np.log1p(np.exp(float(alpha[first + i, h]) + dt[h])) * a_log[h])
                d = (vs_[i, h] - St @ ks_[i, kh]) / (1 + np.exp(-float(beta[first + i, h])))
                S[h] = St + np.outer(d, ks_[i, kh])
        finals.append((wr if fork else rd, S, full[-(K - 1):]))
        first += L
    expect = arena.copy()
    for w_, S, h1 in finals:
        expect[w_ // 4:w_ // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
        expect[w_ // 4 + SB // 4:w_ // 4 + SB // 4 + (K - 1) * C] = h1.astype(np.float32).reshape(-1)
    for n, a in [("gf_meta", meta), ("gf_comm", comm), ("gf_orig", origins.reshape(-1).view(np.int32)), ("gf_info", info), ("gf_info2", info2),
                 ("gf_arena", arena), ("gf_expect", expect), ("gf_qkv", qkv), ("gf_alpha", alpha), ("gf_beta", beta)]:
        save(n, a)
    from gen_gdn import FOLD_W as _FW
    AT = f"tensor<{arena.size}xf32>"; MT = f"tensor<{4 + 9 * ns}xi32>"; OT = f"tensor<{10 * ns}xi32>"; IT = f"tensor<{t}x4xi32>"
    XT, ST, VT = f"tensor<{t}x{C}xf32>", f"tensor<{t}x{2 * HK}xf32>", f"tensor<{t}x{VD}xf32>"
    BX, BK, BD = (f"tensor<{ns * _FW}x{w}xf32>" for w in (C, HK * DK, VD + HV))
    REC = f"[index](index, index, index, {MT}, {OT}, {AT}, {XT}, {ST}, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, {VT}"
    cases.append(f"""check.case public @gdn_fold_vs_replay {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ns}) : index
  %layer = check.literal value(0) : index
  %layers = check.literal value(1) : index
  %meta = check.file.read.npy path("gf_meta.npy") : {MT}
  %comm = check.file.read.npy path("gf_comm.npy") : {MT}
  %orig = check.file.read.npy path("gf_orig.npy") : {OT}
  %info = check.file.read.npy path("gf_info.npy") : {IT}
  %info2 = check.file.read.npy path("gf_info2.npy") : {IT}
  %arena1 = check.file.read.npy path("gf_arena.npy") : {AT}
  %arena2 = check.file.read.npy path("gf_arena.npy") : {AT}
  %expect = check.file.read.npy path("gf_expect.npy") : {AT}
  %qkv = check.file.read.npy path("gf_qkv.npy") : {XT}
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %alpha = check.file.read.npy path("gf_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("gf_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %s1 = check.generate.fill value(0.0) : {XT}
  %i1 = check.generate.fill value(0.0) : {ST}
  %r1 = check.generate.fill value(0.0) : {VT}
  %bx = check.generate.fill value(0.0) : {BX}
  %bk = check.generate.fill value(0.0) : {BK}
  %bd = check.generate.fill value(0.0) : {BD}
  %s2 = check.generate.fill value(0.0) : {XT}
  %i2 = check.generate.fill value(0.0) : {ST}
  %r2 = check.generate.fill value(0.0) : {VT}
  %s3 = check.generate.fill value(0.0) : {XT}
  %i3 = check.generate.fill value(0.0) : {ST}
  %r3 = check.generate.fill value(0.0) : {VT}
  kernel.launch @g_gdn_conv_bank[%t](%t, %spans, %layer, %meta, %info, %orig, %arena1, %qkv, %w, %s1, %bx, %bk) : [index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT}, {BX}, {BK})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %qkv) : [index](index, index, index, {MT}, {OT}, {AT}, {XT})
  kernel.launch @g_gdn_qk_norm[%t](%t, %s1, %i1) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence_rec[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %s1, %i1, %alpha, %beta, %a, %dt, %r1, %bd) : {REC}, {BD})
  kernel.launch @g_gdn_fold[%spans, %layers](%t, %spans, %meta, %comm, %orig, %arena1, %bk, %bd) : [index, index](index, index, {MT}, {MT}, {OT}, {AT}, {BK}, {BD})
  kernel.launch @g_gdn_fold_hist[%spans, %layers](%t, %spans, %meta, %comm, %orig, %arena1, %bx) : [index, index](index, index, {MT}, {MT}, {OT}, {AT}, {BX})
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %meta, %info, %orig, %arena2, %qkv, %w, %s2) : [index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %qkv) : [index](index, index, index, {MT}, {OT}, {AT}, {XT})
  kernel.launch @g_gdn_qk_norm[%t](%t, %s2, %i2) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %s2, %i2, %alpha, %beta, %a, %dt, %r2) : {REC})
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %comm, %info2, %orig, %arena2, %qkv, %w, %s3) : [index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %comm, %orig, %arena2, %qkv) : [index](index, index, index, {MT}, {OT}, {AT}, {XT})
  kernel.launch @g_gdn_qk_norm[%t](%t, %s3, %i3) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %comm, %orig, %arena2, %s3, %i3, %alpha, %beta, %a, %dt, %r3) : {REC})
  check.expect.equal actual(%r1) expected(%r2) : {VT}
  check.expect.equal actual(%arena1) expected(%arena2) : {AT}
  check.expect.close actual(%arena2) expected(%expect) atol(1.0e-4) rtol(1.0e-3) nan(different) : {AT}
  check.return
}}
""")
    # @gdn_fold_vs_replay_negcontrol (E398): the replay path's launches read qkv with token 0's last channel (a V value of span 0, an
    # accepted token) moved by 1.0, and the numpy check is dropped: the verification outputs and the published state differ, so the
    # equalities must FAIL. Recurrence it guards: a blind fold == replay comparison (neither path publishing, so both arenas keep
    # the input bytes; or a buffer compared with itself).
    _qn = qkv.copy(); _qn[0, C - 1] += 1.0; save("gf_qkvn", _qn)
    _tw = cases[-1].split("  kernel.launch @g_gdn_conv[%t]", 1)
    _tw = _tw[0] + "  kernel.launch @g_gdn_conv[%t]" + _tw[1].replace("%qkv,", "%qkvn,").replace("%qkv)", "%qkvn)")
    cases.append(negtwin(_tw, (f'  %w = check.file.read.npy path("g_conv_w.npy")', f'  %qkvn = check.file.read.npy path("gf_qkvn.npy") : {XT}\n  %w = check.file.read.npy path("g_conv_w.npy")'),
                         (f"  check.expect.close actual(%arena2) expected(%expect) atol(1.0e-4) rtol(1.0e-3) nan(different) : {AT}\n", "")))
# 4e. decode.spec.gdn_fold_defer (gen_gdn.defer_kernels): two drafted verifications of three speculative spans in a row (the first at a
# fork: reader != writer), once with the eager fold (g_gdn_fold after each acceptance; g_gdn_pend + g_gdn_pend_clear also run so the
# pending blocks hold the same bytes) and once deferred (g_gdn_pend only; the second verification's recurrence applies the first's
# pending fold, a publishing epoch's g_gdn_flush + g_gdn_pend_clear the second's). The second verification's outputs and the final
# arena must be EQUAL (bit-exact); the deferred outputs are also checked against numpy (the first round's accepted steps in the state).
from gen_gdn import defer_enabled as _defer_on  # noqa: E402
if cfg.get("recurrent_layers") and cfg.get("draft") and _defer_on(gdn_geometry(cfg)):
    Gd = gdn_geometry(cfg); LBd = Gd["layer_bytes"]   # test slots at the layer stride (layer 0 only); each one's pending block at pend_base
    from gen_gdn import FOLD_W as _FW, PEND_HEAD as _PH
    AW = ((2 * len([0, 1, 2])) * LBd + Gd["pend_base"] + _PH + _FW * (HK * DK + VD + HV) * 4 + 255) // 256 * 64   # f32 words of the arena
    r1 = [(4, 10, 2, True), (4, 20, 4, False), (3, 30, 1, False)]   # (length, start, accepted, at the fork)
    r2 = [(4, 3), (3, 1), (4, 4)]                                      # (length, accepted) of the second verification
    ns = len(r1); t = sum(L for L, _, _, _ in r1); assert t == sum(L for L, _ in r2)
    qkv1 = rng.standard_normal((t, C)).astype(np.float32); qkv2 = rng.standard_normal((t, C)).astype(np.float32)
    al1, be1, al2, be2 = (rng.standard_normal((t, HV)).astype(np.float32) for _ in range(4))
    # + a fourth row that forks from the first row's writer slot at its retained position (the final publishing epoch: two spans read
    # that slot, g_gdn_flush applies its pending fold once) and publishes to a slot of its own
    assert ns == 3; arena = np.zeros(AW, np.float32); origins = np.zeros((ns + 1, 5), np.int64)
    mk = lambda: np.zeros(4 + 9 * ns, np.int32)
    m1, c1, m2, c2, m2p = mk(), mk(), mk(), mk(), mk()
    m3 = np.zeros(4 + 9 * (ns + 1), np.int32)
    for m in (m1, c1, m2, c2, m2p):
        m[0] = ns
    m3[0] = ns + 1
    i1 = np.zeros((t, 4), np.int32); i2 = np.zeros((t, 4), np.int32)
    raw2 = np.zeros((t, HV, DV)); f1 = f2 = 0
    for si, ((L1, p0, a1, fork), (L2, a2)) in enumerate(zip(r1, r2)):
        rd, wr = 2 * si * LBd, (2 * si + 1) * LBd
        origins[si] = [rd, wr, 0, p0, 0] if fork else [rd, rd, 0, 0, 0]
        S0 = (0.3 * rng.standard_normal((HV, DV, DK))).astype(np.float32); h0 = rng.standard_normal((K - 1, C)).astype(np.float32)
        arena[rd // 4:rd // 4 + SB // 4] = S0.reshape(-1); arena[rd // 4 + SB // 4:rd // 4 + SB // 4 + (K - 1) * C] = h0.reshape(-1)
        p1 = p0 + a1
        m1[4 + 9 * si:4 + 9 * si + 9] = [L1, p0, 0, si, f1, 0, 4, 0, 0]; c1[4 + 9 * si:4 + 9 * si + 9] = [a1, p0, 0, si, f1, 0, 0, 0, 0]
        m2[4 + 9 * si:4 + 9 * si + 9] = [L2, p1, 0, si, f2, 0, 4, 0, 0]; c2[4 + 9 * si:4 + 9 * si + 9] = [a2, p1, 0, si, f2, 0, 0, 0, 0]
        m2p[4 + 9 * si:4 + 9 * si + 9] = [1, p1, 0, si, 0, 0, 0, 0, 0]; m3[4 + 9 * si:4 + 9 * si + 9] = [1, p1 + a2, 0, si, 0, 0, 0, 0, 0]
        i1[f1:f1 + L1] = [[0, p0 + i, 1, si] for i in range(L1)]; i2[f2:f2 + L2] = [[0, p1 + i, 1, si] for i in range(L2)]
        # numpy: the second verification's outputs from the state after the first one's accepted steps
        full = np.concatenate([h0, qkv1[f1:f1 + a1], qkv2[f2:f2 + L2]], 0).astype(np.float64)
        rows = [(qkv1, al1, be1, f1 + i) for i in range(a1)] + [(qkv2, al2, be2, f2 + i) for i in range(L2)]
        S = S0.astype(np.float64)
        for n, (_, al, be, ti) in enumerate(rows):
            cv = (full[n:n + K] * conv_w.T).sum(0); sv = cv / (1 + np.exp(-cv))
            qs_, ks_, vs_ = sv[:HK * DK].reshape(HK, DK), sv[HK * DK:2 * HK * DK].reshape(HK, DK), sv[2 * HK * DK:].reshape(HV, DV)
            qs_ = qs_ / np.sqrt((qs_ ** 2).sum(-1, keepdims=True) + eps) / np.sqrt(DK); ks_ = ks_ / np.sqrt((ks_ ** 2).sum(-1, keepdims=True) + eps)
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK)
                St = S[h] * np.exp(np.log1p(np.exp(float(al[ti, h]) + dt[h])) * a_log[h])
                d = (vs_[h] - St @ ks_[kh]) / (1 + np.exp(-float(be[ti, h])))
                S[h] = St + np.outer(d, ks_[kh])
                if n >= a1:
                    raw2[ti, h] = S[h] @ qs_[kh]
        f1 += L1; f2 += L2
    w0, pr = origins[0][1], r1[0][1] + r1[0][2] + r2[0][1]
    origins[ns] = [w0, 2 * ns * LBd, 0, pr, 0]; m3[4 + 9 * ns:4 + 9 * ns + 9] = [1, pr, 0, ns, 0, 0, 0, 0, 0]
    for n, a in [("gd_m1", m1), ("gd_c1", c1), ("gd_m2", m2), ("gd_c2", c2), ("gd_m2p", m2p), ("gd_m3", m3), ("gd_orig", origins.reshape(-1).view(np.int32)),
                 ("gd_i1", i1), ("gd_i2", i2), ("gd_arena", arena), ("gd_q1", qkv1), ("gd_q2", qkv2), ("gd_al1", al1), ("gd_be1", be1),
                 ("gd_al2", al2), ("gd_be2", be2), ("gd_raw2", raw2.reshape(t, VD).astype(np.float32))]:
        save(n, a)
    from gen_gdn import FOLD_W as _FW
    AT = f"tensor<{AW}xf32>"; MT = f"tensor<{4 + 9 * ns}xi32>"; OT = f"tensor<{10 * (ns + 1)}xi32>"; IT = f"tensor<{t}x4xi32>"
    M3 = f"tensor<{4 + 9 * (ns + 1)}xi32>"
    XT, ST, VT, HT = f"tensor<{t}x{C}xf32>", f"tensor<{t}x{2 * HK}xf32>", f"tensor<{t}x{VD}xf32>", f"tensor<{t}x{HV}xf32>"
    BX, BK, BD = (f"tensor<{ns * _FW}x{w}xf32>" for w in (C, HK * DK, VD + HV))
    REC = f"[index](index, index, index, {MT}, {OT}, {AT}, {XT}, {ST}, {HT}, {HT}, tensor<{HV}xf32>, tensor<{HV}xf32>, {VT}, {BD})"
    TWO = "[index, index](index, index"

    def rnd(ar, m, c, inf, q, al, be, tag, eager, clear_m):
        s = f"""  %s{tag} = check.generate.fill value(0.0) : {XT}
  %i{tag} = check.generate.fill value(0.0) : {ST}
  %r{tag} = check.generate.fill value(0.0) : {VT}
  %bx{tag} = check.generate.fill value(0.0) : {BX}
  %bk{tag} = check.generate.fill value(0.0) : {BK}
  %bd{tag} = check.generate.fill value(0.0) : {BD}
  kernel.launch @g_gdn_conv_bank[%t](%t, %spans, %layer, {m}, {inf}, %orig, {ar}, {q}, %w, %s{tag}, %bx{tag}, %bk{tag}) : [index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT}, {BX}, {BK})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, {m}, %orig, {ar}, {q}) : [index](index, index, index, {MT}, {OT}, {AT}, {XT})
  kernel.launch @g_gdn_qk_norm[%t](%t, %s{tag}, %i{tag}) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence_rec[%spans](%t, %spans, %layer, {m}, %orig, {ar}, %s{tag}, %i{tag}, {al}, {be}, %a, %dt, %r{tag}, %bd{tag}) : {REC}
"""
        if eager:
            s += f"  kernel.launch @g_gdn_fold[%spans, %layers](%t, %spans, {m}, {c}, %orig, {ar}, %bk{tag}, %bd{tag}) : {TWO}, {MT}, {MT}, {OT}, {AT}, {BK}, {BD})\n"
        s += f"""  kernel.launch @g_gdn_fold_hist[%spans, %layers](%t, %spans, {m}, {c}, %orig, {ar}, %bx{tag}) : {TWO}, {MT}, {MT}, {OT}, {AT}, {BX})
  kernel.launch @g_gdn_pend[%spans, %layers](%t, %spans, {m}, {c}, %orig, {ar}, %bk{tag}, %bd{tag}) : {TWO}, {MT}, {MT}, {OT}, {AT}, {BK}, {BD})
"""
        if eager:
            cs, ct = ("%spans3", M3) if clear_m == "%m3" else ("%spans", MT)
            s += f"  kernel.launch @g_gdn_pend_clear[{cs}, %layers](%t, {cs}, {clear_m}, %orig, {ar}) : {TWO}, {ct}, {OT}, {AT})\n"
        return s
    fin = lambda ar: (f"  kernel.launch @g_gdn_flush[%spans3, %layers](%t, %spans3, %m3, %orig, {ar}) : {TWO}, {M3}, {OT}, {AT})\n"
                      f"  kernel.launch @g_gdn_pend_clear[%spans3, %layers](%t, %spans3, %m3, %orig, {ar}) : {TWO}, {M3}, {OT}, {AT})\n")
    cases.append(f"""check.case public @gdn_fold_defer {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ns}) : index
  %layer = check.literal value(0) : index
  %layers = check.literal value(1) : index
  %spans3 = check.literal value({ns + 1}) : index
{"".join(f'  %{n} = check.file.read.npy path("gd_{n}.npy") : {MT}{chr(10)}' for n in ("m1", "c1", "m2", "c2", "m2p"))}  %m3 = check.file.read.npy path("gd_m3.npy") : {M3}
  %orig = check.file.read.npy path("gd_orig.npy") : {OT}
  %i1 = check.file.read.npy path("gd_i1.npy") : {IT}
  %i2 = check.file.read.npy path("gd_i2.npy") : {IT}
  %ae = check.file.read.npy path("gd_arena.npy") : {AT}
  %ad = check.file.read.npy path("gd_arena.npy") : {AT}
  %q1 = check.file.read.npy path("gd_q1.npy") : {XT}
  %q2 = check.file.read.npy path("gd_q2.npy") : {XT}
{"".join(f'  %{n} = check.file.read.npy path("gd_{n}.npy") : {HT}{chr(10)}' for n in ("al1", "be1", "al2", "be2"))}  %eraw2 = check.file.read.npy path("gd_raw2.npy") : {VT}
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
{rnd("%ae", "%m1", "%c1", "%i1", "%q1", "%al1", "%be1", "e1", True, "%m2p")}{rnd("%ae", "%m2", "%c2", "%i2", "%q2", "%al2", "%be2", "e2", True, "%m3")}{fin("%ae")}{rnd("%ad", "%m1", "%c1", "%i1", "%q1", "%al1", "%be1", "d1", False, None)}{rnd("%ad", "%m2", "%c2", "%i2", "%q2", "%al2", "%be2", "d2", False, None)}{fin("%ad")}  check.expect.equal actual(%rd2) expected(%re2) : {VT}
  check.expect.equal actual(%ad) expected(%ae) : {AT}
  check.expect.close actual(%rd2) expected(%eraw2) atol(1.0e-4) rtol(2.0e-3) nan(different) : {VT}
  check.return
}}
""")
# 4c. g_gdn_chunk_rdna4 (gfx12 chunked prefill, gen_gdn_chunk.py) alone on three spans of 64+ tokens: a fresh 130-token span (two full chunks and a
# 2-token tail), a 64-token span that continues a stored state (one full chunk) and a fresh 97-token span; f16 WMMA products with f32 state, so the
# tolerances are those of f16 operands (about 1e-3 of the largest value), not of the f32 sequential kernel.
def _chunk_case(cname, pre, spans_, kerns, rng_):
    """spans_ (length, start, continuing) in one launch packet, run by the launches of kerns in order, against float64."""
    t = sum(L for L, _, _ in spans_); ns = len(spans_)
    x = rng_.standard_normal((t, C)).astype(np.float32)
    qs, ks, vs = x[:, :HK * DK].reshape(t, HK, DK), x[:, HK * DK:2 * HK * DK].reshape(t, HK, DK), x[:, 2 * HK * DK:].reshape(t, HV, DV)
    qinv = 1 / np.sqrt((qs.astype(np.float64) ** 2).sum(-1) + eps); kinv = 1 / np.sqrt((ks.astype(np.float64) ** 2).sum(-1) + eps)
    inv = np.stack([qinv, kinv], -1).reshape(t, 2 * HK).astype(np.float32)
    alpha = rng_.standard_normal((t, HV)).astype(np.float32); beta = rng_.standard_normal((t, HV)).astype(np.float32)
    arena = np.zeros(2 * ns * LB // 4, np.float32); meta = np.zeros(4 + 9 * ns, np.int32); meta[0] = ns
    origins = np.zeros((ns, 5), np.int64); raw_o = np.zeros((t, HV, DV)); first = 0; finals = []
    for si, (L, p0, cont) in enumerate(spans_):
        rd, wr = 2 * si * LB, (2 * si + 1) * LB
        origins[si] = [rd, wr, 0, p0, 0]; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, first]
        S = np.zeros((HV, DV, DK))
        if cont:
            S0 = (0.3 * rng_.standard_normal((HV, DV, DK))).astype(np.float32)
            arena[rd // 4:rd // 4 + SB // 4] = S0.reshape(-1); S = S0.astype(np.float64)
        for i in range(first, first + L):
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK); q = qs[i, kh] * qinv[i, kh] / np.sqrt(DK); k = ks[i, kh] * kinv[i, kh]
                St = S[h] * np.exp(np.log1p(np.exp(float(alpha[i, h]) + dt[h])) * a_log[h])
                d = (vs[i, h] - St @ k) / (1 + np.exp(-float(beta[i, h])))
                S[h] = St + np.outer(d, k); raw_o[i, h] = S[h] @ q
        finals.append((wr, S)); first += L
    expect = arena.copy()
    for wr, S in finals:
        expect[wr // 4:wr // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
    for n, a in [(f"{pre}_meta", meta), (f"{pre}_orig", origins.reshape(-1).view(np.int32)), (f"{pre}_arena", arena), (f"{pre}_expect", expect),
                 (f"{pre}_x", x), (f"{pre}_inv", inv), (f"{pre}_alpha", alpha), (f"{pre}_beta", beta), (f"{pre}_raw", raw_o.reshape(t, VD).astype(np.float32))]:
        save(n, a)
    AT = f"tensor<{2 * ns * LB // 4}xf32>"; MT = f"tensor<{4 + 9 * ns}xi32>"; OT = f"tensor<{10 * ns}xi32>"
    _scale = float(np.abs(raw_o).max()); _sscale = float(max(np.abs(S).max() for _, S in finals))
    cases.append(f"""check.case public @{cname} {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ns}) : index
  %layer = check.literal value(0) : index
  %meta = check.file.read.npy path("{pre}_meta.npy") : {MT}
  %orig = check.file.read.npy path("{pre}_orig.npy") : {OT}
  %arena = check.file.read.npy path("{pre}_arena.npy") : {AT}
  %expect = check.file.read.npy path("{pre}_expect.npy") : {AT}
  %x = check.file.read.npy path("{pre}_x.npy") : tensor<{t}x{C}xf32>
  %inv = check.file.read.npy path("{pre}_inv.npy") : tensor<{t}x{2 * HK}xf32>
  %alpha = check.file.read.npy path("{pre}_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("{pre}_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %eraw = check.file.read.npy path("{pre}_raw.npy") : tensor<{t}x{VD}xf32>
  %raw = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
{"".join(f"  kernel.launch @{k}[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %inv, %alpha, %beta, %a, %dt, %raw) : [index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, tensor<{t}x{VD}xf32>){chr(10)}" for k in kerns)}  check.expect.close actual(%raw) expected(%eraw) atol({3e-3 * _scale:.3e}) rtol(1.0e-2) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%arena) expected(%expect) atol({3e-3 * _sscale:.3e}) rtol(1.0e-2) nan(different) : {AT}
  check.return
}}
""")
if cfg.get("recurrent_layers") and _chunk:
    _ck = "g_gdn_recurrence_pf" if _chunk11 else "g_gdn_chunk_rdna4"   # gfx11 port: the chunk kernel is served as g_gdn_recurrence_pf
    _chunk_case("gdn_chunk_spans", "gc", [(130, 0, False), (64, 10, True), (97, 0, False)], [_ck], rng)
    if _chunk11:
        # gdn_chunk_mixed (HRX-like E644, after loom-skills d630a7c's case): the serving shape of a prompt epoch beside decode / verify spans,
        # both kernels of the split launched on one packet as the program does (g_gdn_recurrence, then the pf kernel): each span (fresh 130,
        # continuing 5, continuing 64, continuing 1, fresh 97, continuing 63) must be run by exactly one of them (a span both or neither ran
        # leaves a wrong or a zero state / output). Recurrence it guards: a span-class guard that drops or doubles a span at the 64 boundary.
        _chunk_case("gdn_chunk_mixed", "gm", [(130, 0, False), (5, 10, True), (64, 10, True), (1, 7, True), (97, 0, False), (63, 3, True)],
                    ["g_gdn_recurrence", _ck], np.random.default_rng(51))

# 4d. g_gdn_fa_rdna4 + g_gdn_fb_rdna4 (gfx12 fused prefill, gen_gdn_fused.py) against float64 (conv, norms, recurrence, norm-gate of the whole
# chain; f16-operand tolerances as gdn_chunk_spans). gdn_fused_spans: four prompt spans packed back to back (fresh 130, continuing 64, fresh 97,
# continuing 2: the history commit shifts the stored rows). gdn_fused_serve: the serving shape of a mixed epoch: 8 span packets of which 6 are
# live (the 2 stale ones must be ignored), 1- and 3-token decode / verify spans beside prompt spans, rows packed in another order than the
# packets with gaps and padding rows (the workspace slots must not collide for any packing order).
from gen_gdn import fused_mode as _fm
if cfg.get("recurrent_layers") and _fm(gdn_geometry(cfg)):
    from gen_gdn_fused import nslots_bytes as _nsb

    def _gdn_fused_case(name, spans_, firsts, t, ncfg, stale, r):
        """spans_: (length, start, continuing) per live packet; firsts: each one's first row; t rows (gaps and padding are zero rows);
        ncfg span packets, live ones first, then `stale` (length, start, first) packets past the header count."""
        ns = len(spans_)
        x = (1.5 * r.standard_normal((t, C))).astype(np.float32)
        alpha = r.standard_normal((t, HV)).astype(np.float32); beta = r.standard_normal((t, HV)).astype(np.float32)
        z = r.standard_normal((t, VD)).astype(np.float32)
        arena = (0.1 * r.standard_normal(2 * ncfg * LB // 4)).astype(np.float32); meta = np.zeros(4 + 9 * ncfg, np.int32); meta[0] = ns
        origins = np.zeros((ncfg, 5), np.int64); raw_o = np.zeros((t, HV, DV)); finals = []; live = np.zeros(t, bool)
        for si in range(ncfg):
            origins[si] = [2 * si * LB, (2 * si + 1) * LB, 0, 0, 0]
        for k, (L, p0, f0) in enumerate(stale):
            si = ns + k; origins[si, 3] = p0; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, f0]
        for si, ((L, p0, cont), first) in enumerate(zip(spans_, firsts)):
            rd, wr = 2 * si * LB, (2 * si + 1) * LB
            origins[si, 3] = p0; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, first]; live[first:first + L] = True
            S = np.zeros((HV, DV, DK)); hist = np.zeros((K - 1, C))
            if cont:
                S0 = (0.3 * r.standard_normal((HV, DV, DK))).astype(np.float32); h0 = r.standard_normal((K - 1, C)).astype(np.float32)
                arena[rd // 4:rd // 4 + SB // 4] = S0.reshape(-1); arena[rd // 4 + SB // 4:rd // 4 + SB // 4 + (K - 1) * C] = h0.reshape(-1)
                S = S0.astype(np.float64); hist = h0.astype(np.float64)
            full = np.concatenate([hist, x[first:first + L].astype(np.float64)], 0)
            cv = np.stack([(full[i:i + K] * conv_w.T).sum(0) for i in range(L)]); sv = cv / (1 + np.exp(-cv))
            qs, ks, vs = sv[:, :HK * DK].reshape(L, HK, DK), sv[:, HK * DK:2 * HK * DK].reshape(L, HK, DK), sv[:, 2 * HK * DK:].reshape(L, HV, DV)
            qs = qs / np.sqrt((qs ** 2).sum(-1, keepdims=True) + eps) / np.sqrt(DK); ks = ks / np.sqrt((ks ** 2).sum(-1, keepdims=True) + eps)
            for i in range(L):
                for h in range(HV):
                    kh = (h // (HV // HK) if G_GROUPED else h % HK)
                    St = S[h] * np.exp(np.log1p(np.exp(float(alpha[first + i, h]) + dt[h])) * a_log[h])
                    d = (vs[i, h] - St @ ks[i, kh]) / (1 + np.exp(-float(beta[first + i, h])))
                    S[h] = St + np.outer(d, ks[i, kh]); raw_o[first + i, h] = S[h] @ qs[i, kh]
            finals.append((wr, S, full[-(K - 1):]))
        zz = z.reshape(t, HV, DV).astype(np.float64)
        o = raw_o / np.sqrt((raw_o ** 2).mean(-1, keepdims=True) + eps) * nw * (zz / (1 + np.exp(-zz)))
        o[~live] = 0.0   # rows of no live span (gaps, padding) are never written: the output buffer keeps its zero fill
        expect = arena.copy()
        for wr, S, h1 in finals:
            expect[wr // 4:wr // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
            expect[wr // 4 + SB // 4:wr // 4 + SB // 4 + (K - 1) * C] = h1.astype(np.float32).reshape(-1)
        tg = name.replace("gdn_fused_", "gf")
        for n, a in [("meta", meta), ("orig", origins.reshape(-1).view(np.int32)), ("arena", arena), ("expect", expect), ("x", x),
                     ("alpha", alpha), ("beta", beta), ("z", z), ("o", o.reshape(t, VD).astype(np.float32))]:
            save(f"{tg}_{n}", a)
        AT = f"tensor<{2 * ncfg * LB // 4}xf32>"; MT = f"tensor<{4 + 9 * ncfg}xi32>"; OT = f"tensor<{10 * ncfg}xi32>"
        WT = f"tensor<{((t + 31) // 32 + ncfg + 1) * _nsb(gdn_geometry(cfg)) // 4}xf32>"
        _oscale = float(np.abs(o).max()); _sscale = float(max(np.abs(S).max() for _, S, _ in finals))
        cases.append(f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ncfg}) : index
  %layer = check.literal value(0) : index
  %meta = check.file.read.npy path("{tg}_meta.npy") : {MT}
  %orig = check.file.read.npy path("{tg}_orig.npy") : {OT}
  %arena = check.file.read.npy path("{tg}_arena.npy") : {AT}
  %expect = check.file.read.npy path("{tg}_expect.npy") : {AT}
  %x = check.file.read.npy path("{tg}_x.npy") : tensor<{t}x{C}xf32>
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %alpha = check.file.read.npy path("{tg}_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("{tg}_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %nw = check.file.read.npy path("g_nw.npy") : tensor<{DV}xf32>
  %z = check.file.read.npy path("{tg}_z.npy") : tensor<{t}x{VD}xf32>
  %eo = check.file.read.npy path("{tg}_o.npy") : tensor<{t}x{VD}xf32>
  %work = check.generate.fill value(0.0) : {WT}
  %o = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
  kernel.launch @g_gdn_fa_rdna4[%t, %spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %w, %alpha, %beta, %a, %dt, %work) : [index, index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, tensor<{C * K}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, {WT})
  kernel.launch @g_gdn_fb_rdna4[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %work, %nw, %z, %o) : [index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, {WT}, tensor<{DV}xf32>, tensor<{t}x{VD}xf32>, tensor<{t}x{VD}xf32>)
  check.expect.close actual(%o) expected(%eo) atol({1e-2 * _oscale:.3e}) rtol(2.0e-2) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%arena) expected(%expect) atol({3e-3 * _sscale:.3e}) rtol(1.0e-2) nan(different) : {AT}
  check.return
}}
""")
    _sp = [(130, 0, False), (64, 10, True), (97, 0, False), (2, 20, True)]
    _gdn_fused_case("gdn_fused_spans", _sp, [0, 130, 194, 291], 293, 4, [], rng)
    # packets: decode 1, prompt 150, verify 3, continuing prompt 64, decode 1, prompt 33; rows: 33 | gap 2 | 1 | 64 | gap 1 | 150 | 1 | 3 | pad 7
    _sp = [(1, 37, True), (150, 0, False), (3, 12, True), (64, 50, True), (1, 9, True), (33, 0, False)]
    _gdn_fused_case("gdn_fused_serve", _sp, [35, 101, 252, 36, 251, 0], 262, 8, [(40, 5, 0), (17, 0, 100)], np.random.default_rng(42))
# 4e. decode.spec.gdn_fold in a GEMM-shape verify epoch (gdn_fold_serve): the runtime packs other requests' prompt rows with the speculative
# spans (t >= 64), and under the fold @llm_verify runs the chain there (draft/gen_draft.drop_fused_gdn: the fused pair records no fold factors).
# Served gfx12 kernels: g_gdn_conv_bank, g_gdn_conv_commit, g_gdn_qk_norm, g_gdn_recurrence_rec (its gfx12 twin: spans under 64) + g_gdn_chunk_rdna4 (64+),
# then g_gdn_fold + g_gdn_fold_hist on the committed packet; against the replay path (verification with the plain kernels, then g_token_info on
# the replay packet: the speculative spans only, compacted, + conv / commit / q/k norm / recurrence over their accepted inputs). 8 packets, 6 live:
# speculative 4 at a fork (accepted 2), fresh prompt 150 (chunked), speculative 3 (accepted 3), continuing prompt 40, decode anchor 1,
# speculative 4 (accepted 1); rows in another order than the packets, gaps and padding, two stale packets. Verification outputs and the
# arena (every span's state and conv history, prompt spans included) must be EQUAL; the replay's arena is also checked against numpy.
if cfg.get("recurrent_layers") and cfg.get("draft") and _fold_on(gdn_geometry(cfg)) and _chunk:
    from gen_gdn import FOLD_W as _FW2
    r = np.random.default_rng(49)
    # (length, start, speculative, accepted, fork, fresh) per live packet, first row of each
    _sv = [(4, 37, True, 2, True, False), (150, 0, False, 150, False, True), (3, 12, True, 3, False, False), (40, 50, False, 40, False, False),
           (1, 9, False, 1, False, False), (4, 20, True, 1, False, False)]
    _fr = [42, 46, 197, 0, 200, 201]; t = 210; ncfg = 8; ns = len(_sv); stale = [(40, 5, 0), (17, 0, 100)]
    x = (1.5 * r.standard_normal((t, C))).astype(np.float32)
    alpha = r.standard_normal((t, HV)).astype(np.float32); beta = r.standard_normal((t, HV)).astype(np.float32)
    arena = _pend_fix((0.1 * r.standard_normal(2 * ncfg * LB // 4)).astype(np.float32), 2 * ncfg)
    meta = np.zeros(4 + 9 * ncfg, np.int32); meta[0] = ns; comm = np.zeros(4 + 9 * ncfg, np.int32); comm[0] = ns
    repl = np.zeros(4 + 9 * ncfg, np.int32); origins = np.zeros((ncfg, 5), np.int64); raw_o = np.zeros((t, HV, DV)); finals = []; k_r = 0
    for si in range(ncfg):
        origins[si] = [2 * si * LB, 2 * si * LB, 0, 0, 0]
    for k, (L, p0, f0) in enumerate(stale):
        si = ns + k; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, f0]; comm[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, f0]
    for si, ((L, p0, spec, acc, fork, fresh), first) in enumerate(zip(_sv, _fr)):
        rd, wr = 2 * si * LB, (2 * si + 1) * LB
        origins[si] = [rd, wr, 0, p0, 0] if (fork or fresh) else [rd, rd, 0, 0, 0]
        meta[4 + 9 * si:4 + 9 * si + 9] = [L, p0, 0, si, first, 0, 4 if spec else 0, 0, 0]
        comm[4 + 9 * si:4 + 9 * si + 9] = [acc, p0, 0, si, first, 0, 0, 0, 0]
        if spec:
            repl[4 + 9 * k_r:4 + 9 * k_r + 9] = [acc, p0, 0, si, first, 0, 0, 0, 0]; k_r += 1
        S = np.zeros((HV, DV, DK)); hist = np.zeros((K - 1, C))
        if not fresh:
            S = arena[rd // 4:rd // 4 + SB // 4].reshape(HV, DV, DK).astype(np.float64)
            hist = arena[rd // 4 + SB // 4:rd // 4 + SB // 4 + (K - 1) * C].reshape(K - 1, C).astype(np.float64)
        full = np.concatenate([hist, x[first:first + L].astype(np.float64)], 0)
        cv = np.stack([(full[i:i + K] * conv_w.T).sum(0) for i in range(L)]); sv = cv / (1 + np.exp(-cv))
        qs, ks, vs = sv[:, :HK * DK].reshape(L, HK, DK), sv[:, HK * DK:2 * HK * DK].reshape(L, HK, DK), sv[:, 2 * HK * DK:].reshape(L, HV, DV)
        qs = qs / np.sqrt((qs ** 2).sum(-1, keepdims=True) + eps) / np.sqrt(DK); ks = ks / np.sqrt((ks ** 2).sum(-1, keepdims=True) + eps)
        Sa = None
        for i in range(L):
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK)
                St = S[h] * np.exp(np.log1p(np.exp(float(alpha[first + i, h]) + dt[h])) * a_log[h])
                d = (vs[i, h] - St @ ks[i, kh]) / (1 + np.exp(-float(beta[first + i, h])))
                S[h] = St + np.outer(d, ks[i, kh]); raw_o[first + i, h] = S[h] @ qs[i, kh]
            if i + 1 == acc:
                Sa = S.copy()
        finals.append((wr if (fork or fresh) else rd, Sa, full[acc:acc + K - 1]))
    repl[0] = k_r
    expect = arena.copy()
    for w_, S, h1 in finals:
        expect[w_ // 4:w_ // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
        expect[w_ // 4 + SB // 4:w_ // 4 + SB // 4 + (K - 1) * C] = h1.astype(np.float32).reshape(-1)
    for n, a in [("meta", meta), ("comm", comm), ("repl", repl), ("orig", origins.reshape(-1).view(np.int32)), ("arena", arena),
                 ("expect", expect), ("x", x), ("alpha", alpha), ("beta", beta), ("raw", raw_o.reshape(t, VD).astype(np.float32)),
                 ("info0", np.zeros((t, 4), np.int32))]:
        save(f"gv_{n}", a)
    AT = f"tensor<{arena.size}xf32>"; MT = f"tensor<{4 + 9 * ncfg}xi32>"; OT = f"tensor<{10 * ncfg}xi32>"; IT = f"tensor<{t}x4xi32>"
    XT, ST, VT = f"tensor<{t}x{C}xf32>", f"tensor<{t}x{2 * HK}xf32>", f"tensor<{t}x{VD}xf32>"
    BX, BK, BD = (f"tensor<{min(ncfg, 32) * _FW2}x{w}xf32>" for w in (C, HK * DK, VD + HV))
    REC = f"[index](index, index, index, {MT}, {OT}, {AT}, {XT}, {ST}, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, {VT}"
    CONV = f"[index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT}"
    COMMIT = f"[index](index, index, index, {MT}, {OT}, {AT}, {XT})"
    _scale = float(np.abs(raw_o).max()); _sscale = float(max(np.abs(S).max() for _, S, _ in finals))
    cases.append(f"""check.case public @gdn_fold_serve {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ncfg}) : index
  %layer = check.literal value(0) : index
  %layers = check.literal value(1) : index
  %meta = check.file.read.npy path("gv_meta.npy") : {MT}
  %comm = check.file.read.npy path("gv_comm.npy") : {MT}
  %repl = check.file.read.npy path("gv_repl.npy") : {MT}
  %orig = check.file.read.npy path("gv_orig.npy") : {OT}
  %arena1 = check.file.read.npy path("gv_arena.npy") : {AT}
  %arena2 = check.file.read.npy path("gv_arena.npy") : {AT}
  %expect = check.file.read.npy path("gv_expect.npy") : {AT}
  %eraw = check.file.read.npy path("gv_raw.npy") : {VT}
  %x = check.file.read.npy path("gv_x.npy") : {XT}
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %alpha = check.file.read.npy path("gv_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("gv_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %info = check.file.read.npy path("gv_info0.npy") : {IT}
  %info2 = check.file.read.npy path("gv_info0.npy") : {IT}
  %s1 = check.generate.fill value(0.0) : {XT}
  %i1 = check.generate.fill value(0.0) : {ST}
  %r1 = check.generate.fill value(0.0) : {VT}
  %bx = check.generate.fill value(0.0) : {BX}
  %bk = check.generate.fill value(0.0) : {BK}
  %bd = check.generate.fill value(0.0) : {BD}
  %s2 = check.generate.fill value(0.0) : {XT}
  %i2 = check.generate.fill value(0.0) : {ST}
  %r2 = check.generate.fill value(0.0) : {VT}
  %s3 = check.generate.fill value(0.0) : {XT}
  %i3 = check.generate.fill value(0.0) : {ST}
  %r3 = check.generate.fill value(0.0) : {VT}
  kernel.launch @g_token_info[%t](%t, %spans, %meta, %info) : [index](index, index, {MT}, {IT})
  kernel.launch @g_gdn_conv_bank[%t](%t, %spans, %layer, %meta, %info, %orig, %arena1, %x, %w, %s1, %bx, %bk) : {CONV}, {BX}, {BK})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %x) : {COMMIT}
  kernel.launch @g_gdn_qk_norm[%t](%t, %s1, %i1) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence_rec[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %s1, %i1, %alpha, %beta, %a, %dt, %r1, %bd) : {REC}, {BD})
  kernel.launch @g_gdn_chunk_rdna4[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %s1, %i1, %alpha, %beta, %a, %dt, %r1) : {REC})
  kernel.launch @g_gdn_fold[%spans, %layers](%t, %spans, %meta, %comm, %orig, %arena1, %bk, %bd) : [index, index](index, index, {MT}, {MT}, {OT}, {AT}, {BK}, {BD})
  kernel.launch @g_gdn_fold_hist[%spans, %layers](%t, %spans, %meta, %comm, %orig, %arena1, %bx) : [index, index](index, index, {MT}, {MT}, {OT}, {AT}, {BX})
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %meta, %info, %orig, %arena2, %x, %w, %s2) : {CONV})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %x) : {COMMIT}
  kernel.launch @g_gdn_qk_norm[%t](%t, %s2, %i2) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %s2, %i2, %alpha, %beta, %a, %dt, %r2) : {REC})
  kernel.launch @g_gdn_chunk_rdna4[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %s2, %i2, %alpha, %beta, %a, %dt, %r2) : {REC})
  kernel.launch @g_token_info[%t](%t, %spans, %repl, %info2) : [index](index, index, {MT}, {IT})
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %repl, %info2, %orig, %arena2, %x, %w, %s3) : {CONV})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %repl, %orig, %arena2, %x) : {COMMIT}
  kernel.launch @g_gdn_qk_norm[%t](%t, %s3, %i3) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %repl, %orig, %arena2, %s3, %i3, %alpha, %beta, %a, %dt, %r3) : {REC})
  check.expect.equal actual(%s1) expected(%s2) : {XT}
  check.expect.equal actual(%r1) expected(%r2) : {VT}
  check.expect.equal actual(%arena1) expected(%arena2) : {AT}
  check.expect.close actual(%r1) expected(%eraw) atol({3e-3 * _scale:.3e}) rtol(1.0e-2) nan(different) : {VT}
  check.expect.close actual(%arena2) expected(%expect) atol({3e-3 * _sscale:.3e}) rtol(1.0e-2) nan(different) : {AT}
  check.return
}}
""")
# g_row_scale_f16 (the GEMM A operand): per-row power-of-two scale 2^-e, e = clamp(floor(log2 max|x|) - 13, 0, 100),
# x16 = f16(x * scale); rows of very different magnitude, width = the FFN width (the widest the model uses).
if os.environ.get("GEMM_TESTS", "1") == "1":
    rs_k = cfg["ffn"] if isinstance(cfg.get("ffn"), int) else H
    rs_x = (rng.standard_normal((3, rs_k)) * np.array([[1e-3], [1.0], [3e5]])).astype(np.float32)
    rs_e = np.clip(np.frexp(np.abs(rs_x).max(1))[1] - 1 - 13, 0, 100)
    rs_s = np.stack([2.0 ** -rs_e, 2.0 ** rs_e], 1).astype(np.float32)
    save("rs_x", rs_x); save("rs_s", rs_s); save("rs_h", pfpad((rs_x * rs_s[:, :1]).astype(np.float16), 0))
    cases.append(f"""check.case public @row_scale_f16 {{
  %rows = check.literal value(3) : index
  %k = check.literal value({rs_k}) : index
  %x = check.file.read.npy path("rs_x.npy") : tensor<3x{rs_k}xf32>
  %es = check.file.read.npy path("rs_s.npy") : tensor<3x2xf32>
  %eh = check.file.read.npy path("rs_h.npy") : tensor<3x{rs_k + _PFPAD}xf16>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h = check.generate.fill value(0.0) : tensor<3x{rs_k + _PFPAD}xf16>
  kernel.launch @g_row_scale_f16[%rows](%rows, %k, %x, %s, %h) : [index](index, index, tensor<3x{rs_k}xf32>, tensor<3x2xf32>, tensor<3x{rs_k + _PFPAD}xf16>)
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(0.0) rtol(1.0e-3) nan(different) : tensor<3x{rs_k + _PFPAD}xf16>
  check.return
}}
""")
# g_post_add_norm_rs[_live] (gen_llm fuse_post_add_row_scale): x += (rmsnorm(y) * w_post if post norms else y);
# h = rmsnorm(x) * w_next; then g_row_scale_f16's scale / f16 row of h. _live: a row with info word 2 = 0 gets scale 0
# and a zero f16 row (x and h are still updated). _live_lv (gen_llm live_row_skip): a padding row only gets scale 0.
if os.environ.get("GEMM_TESTS", "1") == "1":
    pa_y = (rng.standard_normal((3, H)) * np.array([[1e-2], [1.0], [30.0]])).astype(np.float32)
    pa_x = (rng.standard_normal((3, H)) * np.array([[1.0], [1e2], [1e-3]])).astype(np.float32)
    pa_wp = (1 + 0.1 * rng.standard_normal(H)).astype(np.float32)
    pa_wn = (rng.standard_normal(H) * np.array([3e3])).astype(np.float32)
    def _rms(v, e): return v / np.sqrt((v.astype(np.float64) ** 2).mean(-1, keepdims=True) + e)
    pa_r = (_rms(pa_y, cfg.get("post_norm_eps", 1e-8)) * pa_wp) if cfg.get("post_norms") else pa_y
    pa_xe = (pa_x + pa_r).astype(np.float32)
    pa_h = (_rms(pa_xe, eps) * pa_wn).astype(np.float32)
    pa_e = np.clip(np.frexp(np.abs(pa_h).max(1))[1] - 1 - 13, 0, 100)
    pa_live = np.array([1, 0, 1])
    pa_info = np.zeros((3, 4), np.int32); pa_info[:, 2] = pa_live
    for live in (0, 1, 2):
        sc = np.stack([2.0 ** -pa_e, 2.0 ** pa_e], 1).astype(np.float32)
        if live:
            sc = sc * pa_live[:, None]
        h16 = (pa_h * sc[:, :1]).astype(np.float16)
        sfx, xs = ["", "_live", "_live_lv"][live], "_lv" if live == 2 else ""
        dead = pa_live[:, None] == 0 if live == 2 else np.zeros((3, 1), bool)
        for n, a in [("pa_y", pa_y), ("pa_x", pa_x), ("pa_wp", pa_wp), ("pa_wn", pa_wn), ("pa_xe" + xs, np.where(dead, pa_x, pa_xe)), ("pa_he" + xs, np.where(dead, 0, pa_h).astype(np.float32)),
                     ("pa_info", pa_info), ("pa_s" + sfx, sc.astype(np.float32)), ("pa_h16" + sfx, pfpad(h16, 0))]:
            save(n, a)
        info_decl = '  %info = check.file.read.npy path("pa_info.npy") : tensor<3x4xi32>\n' if live else ""
        cases.append(f"""check.case public @post_add_norm_rs{sfx} {{
  %rows = check.literal value(3) : index
  %y = check.file.read.npy path("pa_y.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("pa_x.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("pa_wp.npy") : tensor<{H}xf32>
  %wn = check.file.read.npy path("pa_wn.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("pa_xe{xs}.npy") : tensor<3x{H}xf32>
  %eh = check.file.read.npy path("pa_he{xs}.npy") : tensor<3x{H}xf32>
  %es = check.file.read.npy path("pa_s{sfx}.npy") : tensor<3x2xf32>
  %eh16 = check.file.read.npy path("pa_h16{sfx}.npy") : tensor<3x{H + _PFPAD}xf16>
{info_decl}  %h = check.generate.fill value(0.0) : tensor<3x{H}xf32>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<3x{H + _PFPAD}xf16>
  kernel.launch @g_post_add_norm_rs{sfx}[%rows](%rows, {"%info, " if live else ""}%y, %wp, %x, %wn, %h, %s, %h16) : [index](index, {"tensor<3x4xi32>, " if live else ""}tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x2xf32>, tensor<3x{H + _PFPAD}xf16>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-5) rtol(1.0e-5) nan(different) : tensor<3x{H}xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-2) rtol(1.0e-4) nan(different) : tensor<3x{H}xf32>
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.close actual(%h16) expected(%eh16) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H + _PFPAD}xf16>
  check.return
}}
""")
# Prefill GEMMs (gen_gemm.py): y = (x16 . W^T) * inv per row, x16 the f16 row-scaled activations and inv the
# row's inverse scale (g_row_scale_f16's contract); swiglu: silu(gate) * up. One tensor per (format, K) the
# model's prefill uses: the 64-, 128- (_m128) and 256-row (_m256) kernels, two row tiles each.
from formats import DECODES as _GEMM_FMTS  # noqa: E402
def gemm_cases():
    seen_g = set()
    for li in range(cfg["layers"]):
        for nm_ in ("ffn_gate", "ffn_up", "ffn_down", "attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_output", "ssm_out"):
            name = f"blk.{li}.{nm_}.weight"
            if name not in T or (nm_ == "attn_gate" and cfg.get("attn_gate") == "per_head"):   # per head: matvec only
                continue
            fmt = T[name].tensor_type.name.lower()
            up = f"blk.{li}.ffn_up.weight"
            sw = nm_ == "ffn_gate" and up in T and T[up].tensor_type == T[name].tensor_type and fmt not in SPLIT   # split formats: two projections + g_silu_mul
            if (fmt not in (_GEMM_FMTS if os.environ.get("KTEST_GEMM_ALL", "0") not in ("", "0") else IQ_FMTS) and fmt not in SPLIT) or (fmt, sw) in seen_g:   # the formats with GEMM kernel tests (formats.ICODES; KTEST_GEMM_ALL=1: every GEMM format, e.g. bf16/f32/q4_0 on a new device)
                continue
            seen_g.add((fmt, sw))
            yield name, fmt, sw
    if os.environ.get("KTEST_GEMM_ALL", "0") not in ("", "0"):   # formats no named projection above has (gemma4's bf16 / f32 per-layer matrices ...): the smallest tile-able weight of each
        pick = {}
        for name, t in T.items():
            fmt = t.tensor_type.name.lower()
            if (fmt, False) in seen_g or fmt not in _GEMM_FMTS or not name.endswith(".weight") or len(t.shape) != 2:
                continue
            k_, n_ = int(t.shape[0]), int(t.shape[1])
            if k_ % 256 == 0 and n_ % 64 == 0 and n_ >= 128 and (fmt not in pick or k_ * n_ < pick[fmt][1]):
                pick[fmt] = (name, k_ * n_)
        for fmt, (name, _) in sorted(pick.items()):
            seen_g.add((fmt, False))
            yield name, fmt, False
if os.environ.get("GEMM_TESTS", "1") == "1":
    for name, fmt, swiglu in gemm_cases():
        W = deq(name); n, K = W.shape
        n_use = min(n, 1024 + n % 128)                # a slice of output rows keeps the reference cheap (an output
                                                      # width the 128-wide tiles do not divide keeps its remainder)
        Wr = raw(name).reshape(n, -1)[:n_use].reshape(-1)
        Ws = W[:n_use].astype(np.float64)
        if swiglu:
            up = name.replace("ffn_gate", "ffn_up"); U = deq(up)[:n_use].astype(np.float64); Ur = raw(up).reshape(n, -1)[:n_use].reshape(-1)
        base_k = f"g_gemm_{fmt}_{'swiglu' if swiglu else 'store'}"
        # gen_llm.linear launches the 128/256-row kernels only on output widths their 128-wide tiles divide
        big = n_use % (64 if swiglu else 128) == 0
        for rows, kern in ((128, base_k),) + (((256, base_k + "_m128"),) + (() if fmt in GEMM_HELPER else ((512, base_k + "_m256"),)) if big else ()):
            x16 = rng.standard_normal((rows, K)).astype(np.float16)
            inv = rng.uniform(0.25, 2.0, rows).astype(np.float32)
            sc = np.stack([np.ones(rows, np.float32), inv], 1)
            g = (x16.astype(np.float64) @ Ws.T) * inv[:, None]
            if swiglu:
                u = (x16.astype(np.float64) @ U.T) * inv[:, None]
                yv = ffn_act(g) * u   # GEGLU ports (gemma4) swap the GEMM's silu for gelu-tanh
            else:
                yv = g
            tag = f"gm_{fmt}_{'sw' if swiglu else 'st'}_{rows}"
            save(tag + "_x", pfpad(x16)); save(tag + "_s", sc); save(tag + "_y", yv.astype(np.float32)); save(tag + "_w", Wr)
            wdecl = f'  %w = check.file.read.npy path("{tag}_w.npy") : {ty(Wr)}\n'
            wargs, wtys = "%w", ty(Wr)
            if fmt in SPLIT:   # the scale plane of the slice of output rows
                Sr = raw_scale(name).reshape(n, -1)[:n_use].reshape(-1); save(tag + "_ws", Sr)
                wdecl += f'  %ws = check.file.read.npy path("{tag}_ws.npy") : {ty(Sr)}\n'; wargs += ", %ws"; wtys += ", " + ty(Sr)
            if swiglu:
                save(tag + "_u", Ur); wdecl += f'  %u = check.file.read.npy path("{tag}_u.npy") : {ty(Ur)}\n'; wargs += ", %u"; wtys += ", " + ty(Ur)
            tol = 3.0e-2 * float(np.abs(yv).std() + 1e-6)
            _case = (f"""check.case public @{tag} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n_use}) : index
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{rows}x{K + _PFPAD}xf16>
  %s = check.file.read.npy path("{tag}_s.npy") : tensor<{rows}x2xf32>
{wdecl}  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{rows}x{n_use}xf32>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n_use}xf32>
  kernel.launch @{kern}[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y) : [index, index](index, index, index, tensor<{rows}x{K + _PFPAD}xf16>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{n_use}xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{n_use}xf32>
  check.return
}}
""")
            cases.append(_case)
            if swiglu and _f16o_on(cfg):
                # the gfx12 f16-output swiglu twin (f16o_fuse.py's group): f16 result, scales_out = (1, 1) per live row and (0, 0) per dead
                # row (a row whose input scale is 0: its x16 row is zeros); gfx12 only (ktest_select.py skips it elsewhere)
                dead = rng.choice(rows, 5, replace=False)
                x16d = x16.copy(); x16d[dead] = 0
                scd = sc.copy(); scd[dead] = 0
                gd = (x16d.astype(np.float64) @ Ws.T) * inv[:, None]; ud = (x16d.astype(np.float64) @ U.T) * inv[:, None]
                yd = ffn_act(gd) * ud
                so = np.ones((rows, 2), np.float32); so[dead] = 0
                save(tag + "_xd", pfpad(x16d)); save(tag + "_sd", scd); save(tag + "_yd", yd.astype(np.float16)); save(tag + "_so", so)
                cases.append(f"""check.case public @{tag}_f16o {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n_use}) : index
  %x = check.file.read.npy path("{tag}_xd.npy") : tensor<{rows}x{K + _PFPAD}xf16>
  %s = check.file.read.npy path("{tag}_sd.npy") : tensor<{rows}x2xf32>
{wdecl}  %e = check.file.read.npy path("{tag}_yd.npy") : tensor<{rows}x{n_use}xf16>
  %eso = check.file.read.npy path("{tag}_so.npy") : tensor<{rows}x2xf32>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n_use}xf16>
  %so = check.generate.fill value(7.0) : tensor<{rows}x2xf32>
  kernel.launch @{kern}_f16o_rdna4[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y, %so) : [index, index](index, index, index, tensor<{rows}x{K + _PFPAD}xf16>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{n_use}xf16>, tensor<{rows}x2xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{n_use}xf16>
  check.expect.close actual(%so) expected(%eso) atol(0.0) rtol(0.0) nan(different) : tensor<{rows}x2xf32>
  check.return
}}
""")
            if os.environ.get("KTEST_GEMM_ERR", "0") not in ("", "0"):   # error probe: the case again at 0.3 / 0.1 / 0.03 / 0.01 of its tolerance; the tightest one that passes bounds the error
                for f in (0.3, 0.1, 0.03, 0.01):
                    cases.append(_case.replace(f"@{tag} {{", f"@{tag}_x{round(f * 100)} {{", 1).replace(f"atol({tol:.3e}) rtol(1.0e-2)", f"atol({tol * f:.3e}) rtol({1.0e-2 * f:.3e})", 1))
                cases.append(_case.replace(f"@{tag} {{", f"@{tag}_err {{", 1).replace(f"atol({tol:.3e}) rtol(1.0e-2)", "atol(0.0) rtol(0.0)", 1))
# 3a'. PREFILL_F16_SCRATCH end to end (HRX-like E167; the f16 path had no kernel test): g_deq16_<fmt> writes a real weight's
# f16 copy into a scratch that starts as 0xFF bytes (f16 NaN), the f16 m256 GEMM reads it; vs float64. With PF16_PAD the rows sit
# at stride K + PAD and the X pad is NaN too: a reader past K, or a writer that misses its row stride, poisons the output.
if os.environ.get("GEMM_TESTS", "1") == "1" and 'export("g_gemm_f16_store_m256")' in (_pkg_llm_text() or ""):
    _pfn = next((f"blk.{i}.{nm}.weight" for nm in ("ssm_out", "attn_output") for i in range(cfg["layers"])
                 if f"blk.{i}.{nm}.weight" in T and T[f"blk.{i}.{nm}.weight"].tensor_type.name.lower() not in SPLIT), None)
    if _pfn:
        _f = T[_pfn].tensor_type.name.lower(); _W = deq(_pfn); _n, _K = _W.shape; _nu = 1024
        _Wr = raw(_pfn).reshape(_n, -1)[:_nu].reshape(-1); _rows = 512; _KP = _K + _PFPAD
        _x = rng.standard_normal((_rows, _K)).astype(np.float16); _inv = rng.uniform(0.25, 2.0, _rows).astype(np.float32)
        _y = (_x.astype(np.float64) @ _W[:_nu].astype(np.float64).T) * _inv[:, None]
        save("pf16c_x", pfpad(_x)); save("pf16c_s", np.stack([np.ones(_rows, np.float32), _inv], 1)); save("pf16c_w", _Wr); save("pf16c_y", _y.astype(np.float32))
        _SB = _nu * _KP * 2; _tol = 3.0e-2 * float(np.abs(_y).std() + 1e-6)
        cases.append(f"""check.case public @pf16_chain_{_f}_k{_K} {{
  %n = check.literal value({_nu}) : index
  %k = check.literal value({_K}) : index
  %rows = check.literal value({_rows}) : index
  %w = check.file.read.npy path("pf16c_w.npy") : {ty(_Wr)}
  %x = check.file.read.npy path("pf16c_x.npy") : tensor<{_rows}x{_KP}xf16>
  %s = check.file.read.npy path("pf16c_s.npy") : tensor<{_rows}x2xf32>
  %e = check.file.read.npy path("pf16c_y.npy") : tensor<{_rows}x{_nu}xf32>
  %sb = check.generate.fill value(-1) : tensor<{_SB}xi8>
  %y = check.generate.fill value(0.0) : tensor<{_rows}x{_nu}xf32>
  kernel.launch @g_deq16_{_f}[%n, %k](%n, %k, %w, %sb) : [index, index](index, index, {ty(_Wr)}, tensor<{_SB}xi8>)
  kernel.launch @g_gemm_f16_store_m256[%rows, %n](%rows, %k, %n, %x, %s, %sb, %y) : [index, index](index, index, index, tensor<{_rows}x{_KP}xf16>, tensor<{_rows}x2xf32>, tensor<{_SB}xi8>, tensor<{_rows}x{_nu}xf32>)
  check.expect.close actual(%y) expected(%e) atol({_tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{_rows}x{_nu}xf32>
  check.return
}}
""")
# 3a''. F16O11 (HRX-like E180, kit f16o11.py): the f16-output swiglu GEMM must equal the live chain bit for bit: the f32 swiglu GEMM
# then g_row_scale_f16_live_lv (f16 rows + row scales). Exact while every live row's max|f| < 2^14 (row scale 1). @f16o11_eq_<K>:
# rows of max ~4 (5 dead rows: input scale 0, info word 0, x16 zero); padded strides with NaN input pads. @f16o11_big_<K> straddles
# the condition: one row near 3 x 2^14, where the live chain's scale is 2^-2 and F16O's stays 1 (E178: no served row >= 2^11).
_F16O_K = [k for k in ("g_gemm_f16_swiglu_m256", "g_gemm_f16_swiglu_m128", "g_gemm_f16_swiglu")
           if f'export("{k}_f16o")' in (_pkg_llm_text() or "")]
if os.environ.get("GEMM_TESTS", "1") == "1" and _F16O_K:
    _rows, _K, _nu = 512, 1024, 256; _KP, _NP = _K + _PFPAD, _nu + _PFPAD
    _xf = (rng.standard_normal((_rows, _K)) * 0.5).astype(np.float16)
    _wg = (rng.standard_normal((_nu, _K)) * 0.06).astype(np.float16); _wu = (rng.standard_normal((_nu, _K)) * 0.06).astype(np.float16)
    _inv = rng.uniform(0.5, 2.0, _rows).astype(np.float32)
    _dead = rng.choice(_rows, 5, replace=False)
    _xf[_dead] = 0; _sc = np.stack([np.ones(_rows, np.float32), _inv], 1); _sc[_dead] = 0
    _info = np.zeros((_rows, 4), np.int32); _info[:, 2] = 1; _info[_dead, 2] = 0
    _wb = lambda w: pfpad(w, np.float16(0)).reshape(-1).view(np.int8)   # the f16 weight scratch: rows at stride K + PAD
    save("f16o_w", _wb(_wg)); save("f16o_u", _wb(_wu)); save("f16o_s", _sc); save("f16o_info", _info)
    _big = _xf.copy(); _br = int(np.setdiff1d(np.arange(_rows), _dead)[7])
    _g = _big[_br].astype(np.float64) @ _wg.astype(np.float64).T * _inv[_br]; _u = _big[_br].astype(np.float64) @ _wu.astype(np.float64).T * _inv[_br]
    _f0 = np.abs(ffn_act(_g) * _u).max()
    _big[_br] = (_big[_br].astype(np.float64) * np.sqrt(3 * 16384 / _f0)).astype(np.float16)   # swiglu ~ quadratic in x: max ~ 3 x 2^14
    _gb = _big[_br].astype(np.float64) @ _wg.astype(np.float64).T * _inv[_br]; _ub = _big[_br].astype(np.float64) @ _wu.astype(np.float64).T * _inv[_br]
    _fb = np.abs(ffn_act(_gb) * _ub).max(); _lb = np.log2(_fb); _eb = int(np.floor(_lb)) - 13
    assert _eb >= 1 and 0.02 < _lb - np.floor(_lb) < 0.98, f"f16o11 big row: max {_fb:.1f} (e {_eb}) too close to a power of two"
    _feq = max(np.abs(ffn_act((_xf.astype(np.float64) @ _wg.astype(np.float64).T) * _inv[:, None]) * ((_xf.astype(np.float64) @ _wu.astype(np.float64).T) * _inv[:, None])).max(), 1e-3)
    assert _feq < 2.0 ** 13, f"f16o11 eq rows: max {_feq:.1f} not below the exact condition with margin"
    save("f16o_x", pfpad(_xf)); save("f16o_xbig", pfpad(_big))
    _sbig = np.ones((_rows, 2), np.float32); _sbig[_dead] = 0; _sbig[_br] = (2.0 ** -_eb, 2.0 ** _eb)   # the live chain's scales on the big row
    save("f16o_sbig", _sbig); save("f16o_s1", np.where(_sc[:, :1] != 0, 1.0, 0.0).astype(np.float32).repeat(2, 1))
    _WB = _nu * _KP * 2
    for _k in _F16O_K:
        for _case, _xn in (("eq", "f16o_x"), ("big", "f16o_xbig")):
            _tail = ("""  check.expect.equal actual(%hb) expected(%ha) : tensor<{r}x{np_}xf16>
  check.expect.equal actual(%sb) expected(%sa) : tensor<{r}x2xf32>
""" if _case == "eq" else """  %esa = check.file.read.npy path("f16o_sbig.npy") : tensor<{r}x2xf32>
  %esb = check.file.read.npy path("f16o_s1.npy") : tensor<{r}x2xf32>
  check.expect.equal actual(%sa) expected(%esa) : tensor<{r}x2xf32>
  check.expect.equal actual(%sb) expected(%esb) : tensor<{r}x2xf32>
""").format(r=_rows, np_=_NP)
            cases.append(f"""check.case public @f16o11_{_case}_{_k} {{
  %rows = check.literal value({_rows}) : index
  %k = check.literal value({_K}) : index
  %n = check.literal value({_nu}) : index
  %x = check.file.read.npy path("{_xn}.npy") : tensor<{_rows}x{_KP}xf16>
  %s = check.file.read.npy path("f16o_s.npy") : tensor<{_rows}x2xf32>
  %info = check.file.read.npy path("f16o_info.npy") : tensor<{_rows}x4xi32>
  %w = check.file.read.npy path("f16o_w.npy") : tensor<{_WB}xi8>
  %u = check.file.read.npy path("f16o_u.npy") : tensor<{_WB}xi8>
  %f = check.generate.fill value(0.0) : tensor<{_rows}x{_nu}xf32>
  %ha = check.generate.fill value(0.0) : tensor<{_rows}x{_NP}xf16>
  %hb = check.generate.fill value(0.0) : tensor<{_rows}x{_NP}xf16>
  %sa = check.generate.fill value(7.0) : tensor<{_rows}x2xf32>
  %sb = check.generate.fill value(7.0) : tensor<{_rows}x2xf32>
  kernel.launch @{_k}[%rows, %n](%rows, %k, %n, %x, %s, %w, %u, %f) : [index, index](index, index, index, tensor<{_rows}x{_KP}xf16>, tensor<{_rows}x2xf32>, tensor<{_WB}xi8>, tensor<{_WB}xi8>, tensor<{_rows}x{_nu}xf32>)
  kernel.launch @g_row_scale_f16_live_lv[%rows](%rows, %info, %n, %f, %sa, %ha) : [index](index, tensor<{_rows}x4xi32>, index, tensor<{_rows}x{_nu}xf32>, tensor<{_rows}x2xf32>, tensor<{_rows}x{_NP}xf16>)
  kernel.launch @{_k}_f16o[%rows, %n](%rows, %k, %n, %x, %s, %w, %u, %hb, %sb) : [index, index](index, index, index, tensor<{_rows}x{_KP}xf16>, tensor<{_rows}x2xf32>, tensor<{_WB}xi8>, tensor<{_WB}xi8>, tensor<{_rows}x{_NP}xf16>, tensor<{_rows}x2xf32>)
{_tail}  check.return
}}
""")
            # @f16o11_eq_negcontrol_<K> (E398; first kernel only): the f16o kernel is given the gate weights as its up weights, the
            # shape of E372's defect (the FLATADDR rewrite loaded %w where the swiglu kernels choose %w or %w2 per lane): the
            # f16 rows must differ and the equality FAIL. Recurrence it guards: an equality-only comparison that cannot see a
            # wrong-operand f16o kernel (e.g. %hb compared with %ha after one producer wrote both).
            if _case == "eq" and _k == _F16O_K[0]:
                cases.append(negtwin(cases[-1], ("(%rows, %k, %n, %x, %s, %w, %u, %hb, %sb)", "(%rows, %k, %n, %x, %s, %w, %w, %hb, %sb)"))
                             .replace(f"@f16o11_eq_{_k}_negcontrol ", f"@f16o11_eq_negcontrol_{_k} "))
# 3a''-o. F16O_O (HRX-like E375, kit f16o_o.py): the attention / GDN output producers' f16 copies must equal the live chain bit for bit:
# the f32 producer then g_row_scale_f16_live_lv (f16 rows at the padded stride + row scales). Exact while every live row's max|o| <
# 2^14 (row scale 1); E375: every served row < 2^11. @f16oo_eq_gdn_norm_gate: 64 rows of max ~10, 5 dead (info word 2 = 0: no f16
# row, scales (0, 0)); o16 and scales equal. @f16oo_big_gdn_norm_gate: one row near 1.5 x 2^15 (z constant), where the live chain's
# scale is 2^-2 and F16O's stays 1. The combine pair (kto_: the f32 reference copy, kt_: the f16o copy; ktest_variants.listed_copy,
# the count a scalar, the list every token): the f16 rows equal (it writes no scales: the GDN layer before it leaves (1, 1) / (0, 0)
# in %s_o, f16o_o.py); @f16oo_big_combine_listed: the live chain's scales on one row near 1.5 x 2^15 are 2^-2, and (the negative
# control) its f16 rows differ from F16O's, which are not rescaled.
_OO = _pkg_llm_text() or ""
if not KS and 'export("g_gdn_norm_gate_lv_f16o")' in _OO and cfg.get("recurrent_layers"):
    from gen_gdn import gdn_geometry as _oo_geo
    _og = _oo_geo(cfg); _VD, _DV = _og["VD"], _og["DV"]
    _orng = np.random.default_rng(375)   # own stream: the other cases' inputs do not move with this block
    _t = 64; _VP = _VD + _PFPAD
    _raw = _orng.standard_normal((_t, _VD)).astype(np.float32); _z = _orng.standard_normal((_t, _VD)).astype(np.float32)
    _nw = (1 + 0.1 * _orng.standard_normal(_DV)).astype(np.float32)
    _dead = _orng.choice(_t, 5, replace=False)
    _info = np.zeros((_t, 4), np.int32); _info[:, 2] = 1; _info[_dead, 2] = 0
    _r3 = _raw.reshape(_t, -1, _DV).astype(np.float64)
    _nr = _r3 / np.sqrt((_r3 ** 2).mean(-1, keepdims=True) + eps) * _nw
    _oeq = np.abs(_nr * (_z.reshape(_nr.shape) / (1 + np.exp(-_z.reshape(_nr.shape))))).max()
    assert _oeq < 2.0 ** 13, f"f16oo eq rows: max {_oeq:.1f} not below the exact condition with margin"
    _br = int(np.setdiff1d(np.arange(_t), _dead)[7]); _zb = _z.copy()
    _zb[_br] = 1.5 * 2 ** 15 / np.abs(_nr[_br]).max()   # silu(z) = z for z > 30 in f32: the row's max |o| ~ 1.5 x 2^15 (e = 2)
    assert _zb[_br, 0] > 30, "f16oo big row: z too small for silu(z) = z"
    _sbig = np.ones((_t, 2), np.float32); _sbig[_dead] = 0; _sbig[_br] = (2.0 ** -2, 2.0 ** 2)
    _s1 = np.ones((_t, 2), np.float32); _s1[_dead] = 0
    for _n, _a in (("oo_raw", _raw), ("oo_z", _z), ("oo_zb", _zb), ("oo_nw", _nw), ("oo_info", _info), ("oo_sbig", _sbig), ("oo_s1", _s1)):
        save(_n, _a)
    _RT, _HT, _ST = f"tensor<{_t}x{_VD}xf32>", f"tensor<{_t}x{_VP}xf16>", f"tensor<{_t}x2xf32>"
    for _case, _zn in (("eq", "oo_z"), ("big", "oo_zb")):
        _tail = (f"  check.expect.equal actual(%hb) expected(%ha) : {_HT}\n  check.expect.equal actual(%sb) expected(%sa) : {_ST}\n"
                 if _case == "eq" else f"""  %esa = check.file.read.npy path("oo_sbig.npy") : {_ST}
  %esb = check.file.read.npy path("oo_s1.npy") : {_ST}
  check.expect.equal actual(%sa) expected(%esa) : {_ST}
  check.expect.equal actual(%sb) expected(%esb) : {_ST}
""")
        cases.append(f"""check.case public @f16oo_{_case}_gdn_norm_gate {{
  %t = check.literal value({_t}) : index
  %n = check.literal value({_VD}) : index
  %info = check.file.read.npy path("oo_info.npy") : tensor<{_t}x4xi32>
  %raw = check.file.read.npy path("oo_raw.npy") : {_RT}
  %z = check.file.read.npy path("{_zn}.npy") : {_RT}
  %nw = check.file.read.npy path("oo_nw.npy") : tensor<{_DV}xf32>
  %o = check.generate.fill value(0.0) : {_RT}
  %ha = check.generate.fill value(0.0) : {_HT}
  %hb = check.generate.fill value(0.0) : {_HT}
  %sa = check.generate.fill value(7.0) : {_ST}
  %sb = check.generate.fill value(7.0) : {_ST}
  kernel.launch @g_gdn_norm_gate_lv[%t](%t, %info, %raw, %nw, %z, %o) : [index](index, tensor<{_t}x4xi32>, {_RT}, tensor<{_DV}xf32>, {_RT}, {_RT})
  kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %n, %o, %sa, %ha) : [index](index, tensor<{_t}x4xi32>, index, {_RT}, {_ST}, {_HT})
  kernel.launch @g_gdn_norm_gate_lv_f16o[%t](%t, %info, %raw, %nw, %z, %hb, %sb) : [index](index, tensor<{_t}x4xi32>, {_RT}, tensor<{_DV}xf32>, {_RT}, {_HT}, {_ST})
{_tail}  check.return
}}
""")
if not KS and 'export("g16_attention_combine_listed_f16o")' in _OO:
    import ktest_variants as _oo_kv
    _ref = _oo_kv.listed_copy(_OO, "g16_attention_combine_listed"); _cp = _oo_kv.listed_copy(_OO, "g16_attention_combine_listed_f16o")
    assert _ref and _cp, "f16oo: no listed copy of the combine kernels"
    cases.append(_ref.replace("kt_g16_attention_combine_listed", "kto_g16_attention_combine_listed"))   # kto_: not counted as K's test
    cases.append(_cp)
    _orng = np.random.default_rng(376)
    _t, _QD = 64, QH * D; _QP = _QD + _PFPAD
    assert D == 256, "f16oo combine: 32 lanes x 8 values per head"
    _info = np.zeros((_t, 4), np.int32); _info[:, 1] = _orng.integers(0, 6000, _t); _info[:, 2] = 1
    _dead = _orng.choice(_t, 5, replace=False); _info[_dead, 2] = 0
    _ml = np.stack([_orng.standard_normal((_t, QH, 16)), _orng.uniform(0.5, 2.0, (_t, QH, 16))], -1).astype(np.float32)
    _acc = _orng.standard_normal((_t, QH, 16, 32, 8)).astype(np.float32)
    _gt = _orng.standard_normal((_t, _QD)).astype(np.float32)
    # a convex combination of acc_s / l_s, times sigmoid(gate) < 1: |o| <= max|acc| / min l
    assert np.abs(_acc).max() / 0.5 < 2.0 ** 13, "f16oo combine eq rows: not below the exact condition with margin"
    _br = int(np.setdiff1d(np.arange(_t), _dead)[7]); _accb = _acc.copy(); _gb = _gt.copy()
    _cb = 1.5 * 2 ** 15 * (1 + 0.01 * _orng.standard_normal((QH, 32, 8)))   # acc_s = C l_s on the big row: o = C sigmoid(30) = C
    _accb[_br] = (_cb[:, None] * _ml[_br, :, :, 1][:, :, None, None]).astype(np.float32); _gb[_br] = 30.0
    _sbig = np.ones((_t, 2), np.float32); _sbig[_dead] = 0; _sbig[_br] = (2.0 ** -2, 2.0 ** 2)
    for _n, _a in (("ooc_info", _info), ("ooc_ml", _ml.reshape(-1)), ("ooc_acc", _acc.reshape(-1)), ("ooc_accb", _accb.reshape(-1)),
                   ("ooc_g", _gt), ("ooc_gb", _gb), ("ooc_list", np.arange(_t, dtype=np.int32)), ("ooc_sbig", _sbig)):
        save(_n, _a)
    _OT, _HT, _PT, _MT = f"tensor<{_t}x{_QD}xf32>", f"tensor<{_t}x{_QP}xf16>", f"tensor<{_acc.size}xf32>", f"tensor<{_ml.size}xf32>"
    _sig = lambda out: f"[index](index, tensor<{_t}xi32>, i32, tensor<{_t}x4xi32>, {_PT}, {_MT}, {_OT}, {out})"
    for _case, _an, _gn in (("eq", "ooc_acc", "ooc_g"), ("big", "ooc_accb", "ooc_gb"), ("big_negcontrol", "ooc_accb", "ooc_gb")):
        _tail = (f'  %esa = check.file.read.npy path("ooc_sbig.npy") : tensor<{_t}x2xf32>\n  check.expect.equal actual(%sa) expected(%esa) : tensor<{_t}x2xf32>\n'
                 if _case == "big" else f"  check.expect.equal actual(%hb) expected(%ha) : {_HT}\n")
        cases.append(f"""check.case public @f16oo_{_case}_combine_listed {{
  %t = check.literal value({_t}) : index
  %n = check.literal value({_QD}) : index
  %sliding = check.literal value(0) : i32
  %list = check.file.read.npy path("ooc_list.npy") : tensor<{_t}xi32>
  %info = check.file.read.npy path("ooc_info.npy") : tensor<{_t}x4xi32>
  %pacc = check.file.read.npy path("{_an}.npy") : {_PT}
  %pml = check.file.read.npy path("ooc_ml.npy") : {_MT}
  %g = check.file.read.npy path("{_gn}.npy") : {_OT}
  %o = check.generate.fill value(0.0) : {_OT}
  %ha = check.generate.fill value(0.0) : {_HT}
  %hb = check.generate.fill value(0.0) : {_HT}
  %sa = check.generate.fill value(7.0) : tensor<{_t}x2xf32>
  kernel.launch @kto_g16_attention_combine_listed[%t](%t, %list, %sliding, %info, %pacc, %pml, %g, %o) : {_sig(_OT)}
  kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %n, %o, %sa, %ha) : [index](index, tensor<{_t}x4xi32>, index, {_OT}, tensor<{_t}x2xf32>, {_HT})
  kernel.launch @kt_g16_attention_combine_listed_f16o[%t](%t, %list, %sliding, %info, %pacc, %pml, %g, %hb) : {_sig(_HT)}
{_tail}  check.return
}}
""")
# 3a'''. EPI_FUSE (HRX-like E200, kit epi_fuse.py): two chains on the same inputs must agree bit for bit (check.expect.equal).
# resid: f16 store m256 GEMM -> y, then g_post_add_norm_rs_live[_noh]_lv (x += y; norm)  vs  f16 acc m256 GEMM (x += acc * inv),
# then g_add_norm_rs_live[_noh]_lv (reads x only; its y operand is a 7.0-filled decoy). x, h16, scales (and h, unless _noh) equal;
# _noh leaves h untouched (7.0 fill). noh: g_post_add_norm_rs_live_noh_lv == g_post_add_norm_rs_live_lv on x / h16 / scales.
# 512 rows (two m256 tiles), 5 dead rows (input scale 0, info word 2 = 0, zero x16), every third residual row x30, padded strides.
_EPI = _pkg_llm_text() or ""
if os.environ.get("GEMM_TESTS", "1") == "1" and 'export("g_gemm_f16_acc_m256")' in _EPI:
    _rows, _K, _nu = 512, 1024, H
    _KP, _HP = _K + _PFPAD, H + _PFPAD
    _xe = (rng.standard_normal((_rows, _K)) * 0.5).astype(np.float16)
    _we = (rng.standard_normal((_nu, _K)) * 0.05).astype(np.float16)
    _inv = rng.uniform(0.5, 2.0, _rows).astype(np.float32)
    _dead = rng.choice(_rows, 5, replace=False)
    _xe[_dead] = 0
    _sc = np.stack([np.ones(_rows, np.float32), _inv], 1)
    _sc[_dead] = 0
    _info = np.zeros((_rows, 4), np.int32)
    _info[:, 2] = 1
    _info[_dead, 2] = 0
    save("epi_x16", pfpad(_xe)); save("epi_s", _sc); save("epi_info", _info)
    save("epi_w", pfpad(_we, np.float16(0)).reshape(-1).view(np.int8))
    save("epi_r", (rng.standard_normal((_rows, H)) * np.where(np.arange(_rows) % 3 == 0, 30.0, 1.0)[:, None]).astype(np.float32))
    save("epi_wp", (1 + 0.1 * rng.standard_normal(H)).astype(np.float32))
    save("epi_wn", (rng.standard_normal(H) * 3e3).astype(np.float32))
    _WB = _nu * _KP * 2

    def _T(s):
        return f"tensor<{_rows}x{s}>"
    _NTY = (f"[index](index, {_T('4xi32')}, {_T(f'{H}xf32')}, tensor<{H}xf32>, {_T(f'{H}xf32')}, tensor<{H}xf32>, "
            f"{_T(f'{H}xf32')}, {_T('2xf32')}, {_T(f'{_HP}xf16')})")
    _GTY = f"[index, index](index, index, index, {_T(f'{_KP}xf16')}, {_T('2xf32')}, tensor<{_WB}xi8>, {_T(f'{H}xf32')})"
    _head = f"""  %rows = check.literal value({_rows}) : index
  %k = check.literal value({_K}) : index
  %n = check.literal value({_nu}) : index
  %x16 = check.file.read.npy path("epi_x16.npy") : {_T(f'{_KP}xf16')}
  %s = check.file.read.npy path("epi_s.npy") : {_T('2xf32')}
  %info = check.file.read.npy path("epi_info.npy") : {_T('4xi32')}
  %w = check.file.read.npy path("epi_w.npy") : tensor<{_WB}xi8>
  %wp = check.file.read.npy path("epi_wp.npy") : tensor<{H}xf32>
  %wn = check.file.read.npy path("epi_wn.npy") : tensor<{H}xf32>
  %xa = check.file.read.npy path("epi_r.npy") : {_T(f'{H}xf32')}
  %xb = check.file.read.npy path("epi_r.npy") : {_T(f'{H}xf32')}
  %y = check.generate.fill value(0.0) : {_T(f'{H}xf32')}
  %yd = check.generate.fill value(7.0) : {_T(f'{H}xf32')}
  %ha = check.generate.fill value(7.0) : {_T(f'{H}xf32')}
  %hb = check.generate.fill value(7.0) : {_T(f'{H}xf32')}
  %h7 = check.generate.fill value(7.0) : {_T(f'{H}xf32')}
  %sa = check.generate.fill value(7.0) : {_T('2xf32')}
  %sb = check.generate.fill value(7.0) : {_T('2xf32')}
  %qa = check.generate.fill value(0.0) : {_T(f'{_HP}xf16')}
  %qb = check.generate.fill value(0.0) : {_T(f'{_HP}xf16')}
"""

    def _eq(a, b, ty):
        return f"  check.expect.equal actual(%{a}) expected(%{b}) : {ty}\n"
    _XE, _SE, _QE = _eq("xb", "xa", _T(f"{H}xf32")), _eq("sb", "sa", _T("2xf32")), _eq("qb", "qa", _T(f"{_HP}xf16"))
    for _noh in ("", "_noh"):
        if f'export("g_add_norm_rs_live{_noh}_lv")' in _EPI:
            _HE = _eq("hb", "h7", _T(f"{H}xf32")) if _noh else _eq("hb", "ha", _T(f"{H}xf32"))
            cases.append(f"""check.case public @epi_resid{_noh} {{
{_head}  kernel.launch @g_gemm_f16_store_m256[%rows, %n](%rows, %k, %n, %x16, %s, %w, %y) : {_GTY}
  kernel.launch @g_post_add_norm_rs_live{_noh}_lv[%rows](%rows, %info, %y, %wp, %xa, %wn, %ha, %sa, %qa) : {_NTY}
  kernel.launch @g_gemm_f16_acc_m256[%rows, %n](%rows, %k, %n, %x16, %s, %w, %xb) : {_GTY}
  kernel.launch @g_add_norm_rs_live{_noh}_lv[%rows](%rows, %info, %yd, %wp, %xb, %wn, %hb, %sb, %qb) : {_NTY}
{_XE}{_HE}{_SE}{_QE}  check.return
}}
""")
    if 'export("g_post_add_norm_rs_live_noh_lv")' in _EPI:
        cases.append(f"""check.case public @epi_noh {{
{_head}  kernel.launch @g_gemm_f16_store_m256[%rows, %n](%rows, %k, %n, %x16, %s, %w, %y) : {_GTY}
  kernel.launch @g_post_add_norm_rs_live_lv[%rows](%rows, %info, %y, %wp, %xa, %wn, %ha, %sa, %qa) : {_NTY}
  kernel.launch @g_post_add_norm_rs_live_noh_lv[%rows](%rows, %info, %y, %wp, %xb, %wn, %hb, %sb, %qb) : {_NTY}
{_XE}{_SE}{_QE}{_eq("hb", "h7", _T(f"{H}xf32"))}  check.return
}}
""")
# 3a-qgs. QG_SPLIT (HRX-like static-1127/upsw, kit qg_split.py): the q GEMM's _qgs epilogue must equal store + g_split_qgate bit for bit
# (check.expect.equal): q and gate of every row, both starting as 7.0 fills. 512 rows (two m256 tiles), N = heads x 2 x D (the
# served q / gate layout g_split_qgate reads), 5 dead rows (input scale 0, zero x16: written by both chains), padded strides.
if os.environ.get("GEMM_TESTS", "1") == "1" and 'export("g_gemm_f16_store_m256_qgs")' in (_pkg_llm_text() or ""):
    _rows, _K, _nq = 512, 1024, 2 * QH * D
    _KP, _hq = _K + _PFPAD, QH * D
    _xq = (rng.standard_normal((_rows, _K)) * 0.5).astype(np.float16)
    _wq = (rng.standard_normal((_nq, _K)) * 0.05).astype(np.float16)
    _sq = np.stack([np.ones(_rows, np.float32), rng.uniform(0.5, 2.0, _rows).astype(np.float32)], 1)
    _dq = rng.choice(_rows, 5, replace=False)
    _xq[_dq] = 0
    _sq[_dq] = 0
    save("qgs_x16", pfpad(_xq)); save("qgs_s", _sq); save("qgs_w", pfpad(_wq, np.float16(0)).reshape(-1).view(np.int8))
    _WQ = _nq * _KP * 2
    _QT = f"tensor<{_rows}x{_hq}xf32>"
    _GT = f"[index, index](index, index, index, tensor<{_rows}x{_KP}xf16>, tensor<{_rows}x2xf32>, tensor<{_WQ}xi8>"
    cases.append(f"""check.case public @qgs_split {{
  %rows = check.literal value({_rows}) : index
  %k = check.literal value({_K}) : index
  %n = check.literal value({_nq}) : index
  %x16 = check.file.read.npy path("qgs_x16.npy") : tensor<{_rows}x{_KP}xf16>
  %s = check.file.read.npy path("qgs_s.npy") : tensor<{_rows}x2xf32>
  %w = check.file.read.npy path("qgs_w.npy") : tensor<{_WQ}xi8>
  %qg = check.generate.fill value(0.0) : tensor<{_rows}x{_nq}xf32>
  %qa = check.generate.fill value(7.0) : {_QT}
  %ga = check.generate.fill value(7.0) : {_QT}
  %qb = check.generate.fill value(7.0) : {_QT}
  %gb = check.generate.fill value(7.0) : {_QT}
  kernel.launch @g_gemm_f16_store_m256[%rows, %n](%rows, %k, %n, %x16, %s, %w, %qg) : {_GT}, tensor<{_rows}x{_nq}xf32>)
  kernel.launch @g_split_qgate[%rows](%rows, %qg, %qa, %ga) : [index](index, tensor<{_rows}x{_nq}xf32>, {_QT}, {_QT})
  kernel.launch @g_gemm_f16_store_m256_qgs[%rows, %n](%rows, %k, %n, %x16, %s, %w, %qb, %gb) : {_GT}, {_QT}, {_QT})
  check.expect.equal actual(%qb) expected(%qa) : {_QT}
  check.expect.equal actual(%gb) expected(%ga) : {_QT}
  check.return
}}
""")
# 3a''''. 64-row wave skip in the 256-row f16 GEMMs (GEMM_WAVE_SKIP, kit/gemm_wave_skip.py; HRX-like E635 / shortpf O4): every served
# gfx11 f16 m256 GEMM run twice on the same x / weights / inverse scales, once with padding rows (scale column 0 = 0, run A) and once
# with every row live (column 0 = 1, run B: no wave can skip). Padding rows are laid out so each wave case occurs: tile 0 with wave 0
# and wave 3 all padding and waves 1-2 live (a skip in a non-last tile; a wave 0 that skips while later waves compute), tile 1 with
# wave 0 live, wave 1 33 live rows then padding (the served shape: a live prefix), wave 2 padding in its first 40 rows and live in its
# last 24 (live rows only in the lanes' second load), wave 3 all padding; tile 2 with wave 0 one live row (its row 0), wave 1 a 31-row
# prefix, wave 2 one live row at its row 63 (the last row of the lanes' second load), wave 3 one live row at its row 0 with padding after
# it to the tile's end (served: an epoch of N = 1 mod 64 rows); tile 3 all padding beside it (the tile skip). Padding rows' x is zero. Faults each pattern exists for (HRX-like E690, DIAG.md round-4 table): a predicate that
# reads rows 32-63 only (tile 2 waves 0-1), rows 0-47 / lanes 0-15 / rows 0-62 (tile 2 wave 2), rows 1-64 (tile 2 wave 3: E704;
# in wave 0 the shifted read reached wave 1's live row). Residuals, not red here: a predicate that drops only row 31 or only row 32
# (one lane of one load; no wave has that row as its only live row).
# Expectations (HRX-like E675 / E678: their state table is static-1127/wsk-fail/DIAG.md):
#   0: run A's y against a float64 numpy reference (3a's form and tolerance): the independent check; it reds every predicate fault
#      that zeroes a live row in run A, including those that hit both runs alike (inverted, always-skip: q246's pkg-wskm2 passed a
#      pairwise-only case, both runs zero);
#   1: run A == run B bit for bit: the pass's exactness claim (live waves run the same ops in the same order), below 0's tolerance;
#   swiglu _f16o 2 / 3: its second output (F16O11, kit/f16o11.py: each row's flag, 1 live / 0 padding, both columns) depends on the
#      scales alone, so each run's flags are checked against their own expectation (A: wsk_fa from column 0; B: 1), never against
#      each other (q236: that pairwise check failed at row 192 on every package).
# Recurrences: a skip predicate that reads the wrong rows, only the first 32 rows of a wave, wave 0's rows for the whole tile, or is
# inverted, or reads rows 32-63 only, or rows 1-64 (mutants pkg-wskm1 / 3 / 2 / 4 / 5, HRX-like q246, each red at named expectations), or a region
# rewrite that drops an MMA.
# QG_SPLIT's g_gemm_f16_store_m256_qgs (when the program has it): N = 512, q (expectations 0 / 1, store's reference) and gate
# (2: its own reference, 3: A == B) from the same rows and padding layout.
# Without the switch the case is a control (every expectation holds: q246 ran it on pkg-e480).
_WSK = [k for k in ("g_gemm_f16_store_m256", "g_gemm_f16_acc_m256", "g_gemm_f16_swiglu_m256_f16o", "g_gemm_f16_store_m256_qgs") if f'export("{k}")' in (_pkg_llm_text() or "")]
if os.environ.get("GEMM_TESTS", "1") == "1" and _WSK:
    _wrng = np.random.default_rng(653)   # own stream (E653): this case's shape changes no other case's inputs
    _rows, _K, _nu = 1024, 1024, 256
    _KP, _NP = _K + _PFPAD, _nu + _PFPAD
    _live = np.ones(_rows, bool)
    _live[0:64] = False; _live[192:256] = False; _live[353:384] = False; _live[384:424] = False; _live[448:512] = False
    _live[512:] = False; _live[512] = True; _live[576:607] = True; _live[703] = True; _live[704] = True   # tile 2 (512-767); tile 3 all padding
    _xw = (_wrng.standard_normal((_rows, _K)) * 0.5).astype(np.float16); _xw[~_live] = 0
    _inv = _wrng.uniform(0.5, 2.0, _rows).astype(np.float32)
    save("wsk_x", pfpad(_xw)); save("wsk_sp", np.stack([_live.astype(np.float32), _inv], 1))   # padding rows: column 0 = 0
    save("wsk_sl", np.stack([np.ones(_rows, np.float32), _inv], 1))   # every row live
    save("wsk_fa", np.repeat(_live.astype(np.float32)[:, None], 2, 1))   # F16O11 flags of the padded run (both columns)
    _wb = lambda w: pfpad(w, np.float16(0)).reshape(-1).view(np.int8)   # the f16 weight scratch: rows at stride K + PAD
    _ww = (_wrng.standard_normal((_nu, _K)) * 0.05).astype(np.float16); _wu = (_wrng.standard_normal((_nu, _K)) * 0.05).astype(np.float16)
    _rr = _wrng.standard_normal((_rows, _nu)).astype(np.float32)
    save("wsk_w", _wb(_ww)); save("wsk_u", _wb(_wu)); save("wsk_r", _rr)
    # the independent reference of run A (padding rows: x = 0, so 0 / r there, as the kernel must leave them)
    _gw = (_xw.astype(np.float64) @ _ww.astype(np.float64).T) * _inv[:, None]
    _sw = ffn_act(_gw) * ((_xw.astype(np.float64) @ _wu.astype(np.float64).T) * _inv[:, None])
    save("wsk_e_store", _gw.astype(np.float32)); save("wsk_e_acc", (_rr.astype(np.float64) + _gw).astype(np.float32))
    save("wsk_e_swiglu", np.pad(_sw, ((0, 0), (0, _NP - _nu))).astype(np.float16))   # the padded stride's columns stay 0
    _wtol = {"store": 3.0e-2 * float(np.abs(_gw[_live]).std() + 1e-6), "acc": 3.0e-2 * float(np.abs(_gw[_live]).std() + 1e-6),
             "swiglu": 3.0e-2 * float(np.abs(_sw[_live]).std() + 1e-6)}
    _WB = _nu * _KP * 2
    if "g_gemm_f16_store_m256_qgs" in _WSK:   # QG_SPLIT's q GEMM: N = 512 (one head: q = weight rows 0-255, gate = 256-511)
        save("wsk_wq", _wb(np.concatenate([_ww, _wu])))
        save("wsk_e_qgs_g", ((_xw.astype(np.float64) @ _wu.astype(np.float64).T) * _inv[:, None]).astype(np.float32))
    _XT, _ST, _WT = f"tensor<{_rows}x{_KP}xf16>", f"tensor<{_rows}x2xf32>", f"tensor<{_WB}xi8>"
    for _k in _WSK:
        _m = _k.split("_")[3]   # store / acc / swiglu (_qgs: store, its q reference)
        if "swiglu" in _k:   # F16O11: f16 rows + row scales out
            _YT = f"tensor<{_rows}x{_NP}xf16>"
            _outs = (f"  %u = check.file.read.npy path(\"wsk_u.npy\") : {_WT}\n"
                     f"  %ya = check.generate.fill value(0.0) : {_YT}\n  %yb = check.generate.fill value(0.0) : {_YT}\n"
                     f"  %oa = check.generate.fill value(7.0) : {_ST}\n  %ob = check.generate.fill value(7.0) : {_ST}\n"
                     f"  %fa = check.file.read.npy path(\"wsk_fa.npy\") : {_ST}\n  %fb = check.generate.fill value(1.0) : {_ST}\n")
            _ta = f"[index, index](index, index, index, {_XT}, {_ST}, {_WT}, {_WT}, {_YT}, {_ST})"
            _la = f"  kernel.launch @{_k}[%rows, %n](%rows, %k, %n, %x, %sp, %w, %u, %ya, %oa) : {_ta}\n"
            _lb = f"  kernel.launch @{_k}[%rows, %n](%rows, %k, %n, %x, %sl, %w, %u, %yb, %ob) : {_ta}\n"
            _eq = (f"  check.expect.equal actual(%oa) expected(%fa) : {_ST}\n  check.expect.equal actual(%ob) expected(%fb) : {_ST}\n")
        elif _k.endswith("_qgs"):   # q and gate written by the epilogue (qg_split.py); q's reference is store's, gate's its own
            _YT, _WQT = f"tensor<{_rows}x{_nu}xf32>", f"tensor<{2 * _WB}xi8>"
            _outs = (f"  %wq = check.file.read.npy path(\"wsk_wq.npy\") : {_WQT}\n  %n2 = check.literal value({2 * _nu}) : index\n"
                     f"  %eg = check.file.read.npy path(\"wsk_e_qgs_g.npy\") : {_YT}\n"
                     + "".join(f"  %{v} = check.generate.fill value(0.0) : {_YT}\n" for v in ("ya", "yb", "ga", "gb")))
            _ta = f"[index, index](index, index, index, {_XT}, {_ST}, {_WQT}, {_YT}, {_YT})"
            _la = f"  kernel.launch @{_k}[%rows, %n2](%rows, %k, %n2, %x, %sp, %wq, %ya, %ga) : {_ta}\n"
            _lb = f"  kernel.launch @{_k}[%rows, %n2](%rows, %k, %n2, %x, %sl, %wq, %yb, %gb) : {_ta}\n"
            _eq = (f"  check.expect.close actual(%ga) expected(%eg) atol({_wtol['store']:.3e}) rtol(1.0e-2) nan(different) : {_YT}\n"
                   f"  check.expect.equal actual(%ga) expected(%gb) : {_YT}\n")
            _m = "store"
        else:   # store writes y; acc adds into y, which starts as residual rows
            _YT = f"tensor<{_rows}x{_nu}xf32>"
            _src = 'check.file.read.npy path("wsk_r.npy")' if "_acc_" in _k else "check.generate.fill value(0.0)"
            _outs = f"  %ya = {_src} : {_YT}\n  %yb = {_src} : {_YT}\n"
            _ta = f"[index, index](index, index, index, {_XT}, {_ST}, {_WT}, {_YT})"
            _la = f"  kernel.launch @{_k}[%rows, %n](%rows, %k, %n, %x, %sp, %w, %ya) : {_ta}\n"
            _lb = f"  kernel.launch @{_k}[%rows, %n](%rows, %k, %n, %x, %sl, %w, %yb) : {_ta}\n"
            _eq = ""
        cases.append(f"""check.case public @wave_skip_{_k} {{
  %rows = check.literal value({_rows}) : index
  %k = check.literal value({_K}) : index
  %n = check.literal value({_nu}) : index
  %x = check.file.read.npy path("wsk_x.npy") : {_XT}
  %sp = check.file.read.npy path("wsk_sp.npy") : {_ST}
  %sl = check.file.read.npy path("wsk_sl.npy") : {_ST}
  %w = check.file.read.npy path("wsk_w.npy") : {_WT}
  %e = check.file.read.npy path("wsk_e_{_m}.npy") : {_YT}
{_outs}{_la}{_lb}  check.expect.close actual(%ya) expected(%e) atol({_wtol[_m]:.3e}) rtol(1.0e-2) nan(different) : {_YT}
  check.expect.equal actual(%ya) expected(%yb) : {_YT}
{_eq}  check.return
}}
""")
# 3b'. the producers' fp8 twins (gen_mxfp4s.fuse_mxfp4s_f8; choice prefill.gemm.mxfp4s_f8, gfx12 only) against numpy's e4m3 rounding. The fp8 GEMM itself is tested by the
# gemm_mxfp4s kbench suite (loom-test cases on synthetic split planes).
def e4m3_round(x):
    """x (float) -> float64 values of the nearest finite e4m3fn numbers (round to nearest even, saturating at 448)."""
    x = np.asarray(x, np.float64); a = np.minimum(np.abs(x), 448.0)
    e = np.maximum(np.floor(np.log2(np.maximum(a, 2.0 ** -20))), -6)
    q = 2.0 ** (e - 3)
    return np.sign(x) * np.minimum(np.rint(a / q) * q, 448.0)
def e4m3_bytes(v):
    """float64 values that are e4m3fn numbers -> their bytes (int8 view)."""
    v = np.asarray(v, np.float64); a = np.abs(v)
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -20))).astype(np.int64)
    sub = a < 2.0 ** -6
    ef = np.where(sub, 0, e + 7); mant = np.where(sub, np.rint(a / 2.0 ** -9), np.rint((a / 2.0 ** e - 1) * 8)).astype(np.int64)
    b = np.where(a == 0, 0, (ef << 3) | mant) | np.where(np.signbit(v), 0x80, 0)   # a negative value that rounds to zero is -0 (0x80), as the hardware conversion keeps it
    return b.astype(np.uint8).view(np.int8)
from gen_mxfp4s import f8_enabled as _f8_on  # noqa: E402
if os.environ.get("GEMM_TESTS", "1") == "1" and _f8_on():   # choice prefill.gemm.mxfp4s_f8: the fp8 twins of the row-scale producers (ktest_select skips them when the build has none)
    # the fp8 GEMM on the model's own split-plane weights (real nibbles and scales; the kbench suite gemm_mxfp4s tests it on synthetic planes): the exactly
    # dequantized weights times the e4m3 activations it is given, one case per (K, plain / SwiGLU pair)
    _f8s_pick = {}
    for li in range(cfg["layers"]):
        for nm_ in ("ffn_gate", "ffn_down", "attn_qkv", "attn_gate", "ssm_out", "attn_q"):
            name = f"blk.{li}.{nm_}.weight"
            if name in T and T[name].tensor_type.name.lower() in SPLIT:
                sw_ = nm_ == "ffn_gate" and f"blk.{li}.ffn_up.weight" in T and T[f"blk.{li}.ffn_up.weight"].tensor_type.name.lower() in SPLIT
                _f8s_pick.setdefault((int(T[name].shape[0]), sw_), (name, sw_))
    for name, swiglu in _f8s_pick.values():
        W = deq(name); n, K = W.shape
        if K % 128:
            continue
        n_use = min(n, 1024 + n % 128) // (64 if swiglu else 128) * (64 if swiglu else 128)
        sel = lambda nm: (raw(nm).reshape(n, -1)[:n_use].reshape(-1), raw_scale(nm).reshape(n, -1)[:n_use].reshape(-1))
        Wr, Ws_ = sel(name); Wd = W[:n_use].astype(np.float64)
        if swiglu:
            up = name.replace("ffn_gate", "ffn_up"); U = deq(up)[:n_use].astype(np.float64); Ur, Us_ = sel(up)
        rows = 512
        xf = e4m3_round(np.clip(rng.standard_normal((rows, K)) * 30.0, -440, 440))
        inv = rng.uniform(0.25, 2.0, rows).astype(np.float32)
        sc = np.stack([np.ones(rows, np.float32), inv * np.float32(2.0 ** -8)], 1)
        g = (xf @ Wd.T) * inv[:, None].astype(np.float64)
        yv = ffn_act(g) * ((xf @ U.T) * inv[:, None].astype(np.float64)) if swiglu else g
        tag = f"gm8s_{'sw' if swiglu else 'st'}_{K}_{n_use}"
        save(tag + "_x", e4m3_bytes(xf)); save(tag + "_s", sc); save(tag + "_y", yv.astype(np.float32)); save(tag + "_w", Wr); save(tag + "_ws", Ws_)
        wdecl = f'  %w = check.file.read.npy path("{tag}_w.npy") : {ty(Wr)}\n  %ws = check.file.read.npy path("{tag}_ws.npy") : {ty(Ws_)}\n'
        wargs, wtys = "%w, %ws", f"{ty(Wr)}, {ty(Ws_)}"
        if swiglu:
            save(tag + "_u", Ur); save(tag + "_us", Us_)
            wdecl += f'  %u = check.file.read.npy path("{tag}_u.npy") : {ty(Ur)}\n  %us = check.file.read.npy path("{tag}_us.npy") : {ty(Us_)}\n'
            wargs += ", %u, %us"; wtys += f", {ty(Ur)}, {ty(Us_)}"
        tol = 1.0e-3 * float(np.abs(yv).std() + 1e-6)
        cases.append(f"""check.case public @{tag} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n_use}) : index
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{rows}x{K}xi8>
  %s = check.file.read.npy path("{tag}_s.npy") : tensor<{rows}x2xf32>
{wdecl}  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{rows}x{n_use}xf32>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n_use}xf32>
  kernel.launch @g_gemm_mxfp4s_{'swiglu' if swiglu else 'store'}_f8_m256_rdna4[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y) : [index, index](index, index, index, tensor<{rows}x{K}xi8>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{n_use}xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(2.0e-3) nan(different) : tensor<{rows}x{n_use}xf32>
  check.return
}}
""")
    # the paired skinny fp8 GEMM of the GDN alpha / beta projections (choice prefill.gdn.ab_f8): one launch, both weights, the first GDN layer's planes
    from gen_mxfp4s import ab_f8_enabled as _abf8_on
    _gl = (cfg.get("recurrent_layers") or [None])[0]
    if _abf8_on() and _gl is not None and f"blk.{_gl}.ssm_alpha.weight" in T and T[f"blk.{_gl}.ssm_alpha.weight"].tensor_type.name.lower() in SPLIT:
        na, nb = f"blk.{_gl}.ssm_alpha.weight", f"blk.{_gl}.ssm_beta.weight"
        Wa, Wb = deq(na).astype(np.float64), deq(nb).astype(np.float64); n, K = Wa.shape
        rows = 96
        _r = np.random.default_rng(96)   # its own generator: the later cases keep their data
        xf = e4m3_round(np.clip(_r.standard_normal((rows, K)) * 30.0, -440, 440))
        inv = _r.uniform(0.25, 2.0, rows).astype(np.float32)
        sc = np.stack([np.ones(rows, np.float32), inv * np.float32(2.0 ** -8)], 1)
        ya = (xf @ Wa.T) * inv[:, None].astype(np.float64); yb = (xf @ Wb.T) * inv[:, None].astype(np.float64)
        tag = "gm8s_ab"
        for nm_, a_ in (("x", e4m3_bytes(xf)), ("s", sc), ("ya", ya.astype(np.float32)), ("yb", yb.astype(np.float32)), ("wa", raw(na)), ("was", raw_scale(na)),
                        ("wb", raw(nb)), ("wbs", raw_scale(nb))):
            save(f"{tag}_{nm_}", a_)
        tys = {k_: ty(v_) for k_, v_ in (("wa", raw(na)), ("was", raw_scale(na)), ("wb", raw(nb)), ("wbs", raw_scale(nb)))}
        tol = 1.0e-3 * float(max(np.abs(ya).std(), np.abs(yb).std()) + 1e-6)
        cases.append(f"""check.case public @{tag} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n}) : index
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{rows}x{K}xi8>
  %s = check.file.read.npy path("{tag}_s.npy") : tensor<{rows}x2xf32>
  %wa = check.file.read.npy path("{tag}_wa.npy") : {tys['wa']}
  %was = check.file.read.npy path("{tag}_was.npy") : {tys['was']}
  %wb = check.file.read.npy path("{tag}_wb.npy") : {tys['wb']}
  %wbs = check.file.read.npy path("{tag}_wbs.npy") : {tys['wbs']}
  %ea = check.file.read.npy path("{tag}_ya.npy") : tensor<{rows}x{n}xf32>
  %eb = check.file.read.npy path("{tag}_yb.npy") : tensor<{rows}x{n}xf32>
  %ya = check.generate.fill value(0.0) : tensor<{rows}x{n}xf32>
  %yb = check.generate.fill value(0.0) : tensor<{rows}x{n}xf32>
  kernel.launch @g_ab_gemm_mxfp4s_store_pair_f8_m256_rdna4[%rows, %n](%rows, %k, %n, %x, %s, %wa, %was, %wb, %wbs, %ya, %yb) : [index, index](index, index, index, tensor<{rows}x{K}xi8>, tensor<{rows}x2xf32>, {tys['wa']}, {tys['was']}, {tys['wb']}, {tys['wbs']}, tensor<{rows}x{n}xf32>, tensor<{rows}x{n}xf32>)
  check.expect.close actual(%ya) expected(%ea) atol({tol:.3e}) rtol(2.0e-3) nan(different) : tensor<{rows}x{n}xf32>
  check.expect.close actual(%yb) expected(%eb) atol({tol:.3e}) rtol(2.0e-3) nan(different) : tensor<{rows}x{n}xf32>
  check.return
}}
""")
    # the row-scale producer's fp8 twin (the live-row-skip variant the prefill launches): row 1 is a padding row
    rs_k = cfg["ffn"] if isinstance(cfg.get("ffn"), int) else H
    f8_x = (rng.standard_normal((3, rs_k)) * np.array([[1e-3], [1.0], [3e5]])).astype(np.float32)
    f8_info = np.zeros((3, 4), np.int32); f8_info[:, 2] = np.array([1, 0, 1])
    f8_live = f8_info[:, 2] != 0
    f8_mx = np.abs(f8_x).max(1); f8_e = np.frexp(f8_mx)[1] - 1                       # exponent of the row max
    f8_sc = np.where(f8_live, 2.0 ** (7 - f8_e), 0.0); f8_iv = np.where(f8_live, 2.0 ** (f8_e - 7 - 8.0), 0.0)
    f8_s = np.stack([f8_sc, f8_iv], 1).astype(np.float32)
    f16_e = np.clip(f8_e - 13, 0, 100)
    f16_s = np.stack([2.0 ** -f16_e, 2.0 ** f16_e], 1).astype(np.float32) * f8_live[:, None]
    f8_q = np.where(f8_live[:, None], e4m3_bytes(e4m3_round(f8_x * f8_sc[:, None])), 0).astype(np.int8)
    for n_, a_ in (("rs8_x", f8_x), ("rs8_info", f8_info), ("rs8_s", f8_s), ("rs8_q", f8_q), ("rs8_s16", f16_s),
                   ("rs8_h", np.where(f8_live[:, None], f8_x * f16_s[:, :1], 0).astype(np.float16))):
        save(n_, a_)
    cases.append(f"""check.case public @row_scale_f16_live_lv_f8 {{
  %rows = check.literal value(3) : index
  %k = check.literal value({rs_k}) : index
  %info = check.file.read.npy path("rs8_info.npy") : tensor<3x4xi32>
  %x = check.file.read.npy path("rs8_x.npy") : tensor<3x{rs_k}xf32>
  %es8 = check.file.read.npy path("rs8_s.npy") : tensor<3x2xf32>
  %eq8 = check.file.read.npy path("rs8_q.npy") : tensor<3x{rs_k}xi8>
  %es16 = check.file.read.npy path("rs8_s16.npy") : tensor<3x2xf32>
  %eh = check.file.read.npy path("rs8_h.npy") : tensor<3x{rs_k}xf16>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h = check.generate.fill value(0.0) : tensor<3x{rs_k}xf16>
  %s8 = check.generate.fill value(7.0) : tensor<3x2xf32>
  %w16 = check.literal value(1) : index
  %q8 = check.generate.fill value(0) : tensor<3x{rs_k}xi8>
  kernel.launch @g_row_scale_f16_live_lv_f8_rdna4[%rows](%rows, %info, %k, %x, %s, %h, %q8, %s8, %w16) : [index](index, tensor<3x4xi32>, index, tensor<3x{rs_k}xf32>, tensor<3x2xf32>, tensor<3x{rs_k}xf16>, tensor<3x{rs_k}xi8>, tensor<3x2xf32>, index)
  check.expect.close actual(%s) expected(%es16) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(0.0) rtol(1.0e-3) nan(different) : tensor<3x{rs_k}xf16>
  check.expect.close actual(%s8) expected(%es8) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.equal actual(%q8) expected(%eq8) : tensor<3x{rs_k}xi8>
  check.return
}}
""")
    cases.append(f"""check.case public @row_scale_f16_live_lv_f8_nof16 {{
  %rows = check.literal value(3) : index
  %k = check.literal value({rs_k}) : index
  %info = check.file.read.npy path("rs8_info.npy") : tensor<3x4xi32>
  %x = check.file.read.npy path("rs8_x.npy") : tensor<3x{rs_k}xf32>
  %es8 = check.file.read.npy path("rs8_s.npy") : tensor<3x2xf32>
  %eq8 = check.file.read.npy path("rs8_q.npy") : tensor<3x{rs_k}xi8>
  %es16 = check.file.read.npy path("rs8_s16.npy") : tensor<3x2xf32>
  %eh = check.file.read.npy path("rs8_h.npy") : tensor<3x{rs_k}xf16>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h = check.generate.fill value(0.0) : tensor<3x{rs_k}xf16>
  %s8 = check.generate.fill value(7.0) : tensor<3x2xf32>
  %w16 = check.literal value(0) : index
  %q8 = check.generate.fill value(0) : tensor<3x{rs_k}xi8>
  kernel.launch @g_row_scale_f16_live_lv_f8_rdna4[%rows](%rows, %info, %k, %x, %s, %h, %q8, %s8, %w16) : [index](index, tensor<3x4xi32>, index, tensor<3x{rs_k}xf32>, tensor<3x2xf32>, tensor<3x{rs_k}xf16>, tensor<3x{rs_k}xi8>, tensor<3x2xf32>, index)
  check.expect.close actual(%s) expected(%es16) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  %hz = check.generate.fill value(0.0) : tensor<3x{rs_k}xf16>
  check.expect.equal actual(%h) expected(%hz) : tensor<3x{rs_k}xf16>
  check.expect.close actual(%s8) expected(%es8) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.equal actual(%q8) expected(%eq8) : tensor<3x{rs_k}xi8>
  check.return
}}
""")
    # g_post_add_norm_rs_live_lv's fp8 twin on the arrays of its f16 test above (pa_*): the fp8 row and its scales
    pa8_live = pa_live != 0
    pa8_e = np.frexp(np.abs(pa_h).max(1))[1] - 1
    pa8_sc = np.where(pa8_live, 2.0 ** (7 - pa8_e), 0.0); pa8_iv = np.where(pa8_live, 2.0 ** (pa8_e - 7 - 8.0), 0.0)
    pa8_q = np.where(pa8_live[:, None], e4m3_bytes(e4m3_round(pa_h * pa8_sc[:, None])), 0).astype(np.int8)
    save("pa8_s", np.stack([pa8_sc, pa8_iv], 1).astype(np.float32)); save("pa8_q", pa8_q)
    cases.append(f"""check.case public @post_add_norm_rs_live_lv_f8 {{
  %rows = check.literal value(3) : index
  %info = check.file.read.npy path("pa_info.npy") : tensor<3x4xi32>
  %y = check.file.read.npy path("pa_y.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("pa_x.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("pa_wp.npy") : tensor<{H}xf32>
  %wn = check.file.read.npy path("pa_wn.npy") : tensor<{H}xf32>
  %es8 = check.file.read.npy path("pa8_s.npy") : tensor<3x2xf32>
  %eh16 = check.file.read.npy path("pa_h16_live_lv.npy") : tensor<3x{H}xf16>
  %h = check.generate.fill value(0.0) : tensor<3x{H}xf32>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<3x{H}xf16>
  %s8 = check.generate.fill value(7.0) : tensor<3x2xf32>
  %q8 = check.generate.fill value(0) : tensor<3x{H}xi8>
  %w16 = check.literal value(1) : index
  kernel.launch @g_post_add_norm_rs_live_lv_f8_rdna4[%rows](%rows, %info, %y, %wp, %x, %wn, %h, %s, %h16, %q8, %s8, %w16) : [index](index, tensor<3x4xi32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x2xf32>, tensor<3x{H}xf16>, tensor<3x{H}xi8>, tensor<3x2xf32>, index)
  check.expect.close actual(%h16) expected(%eh16) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H}xf16>
  check.expect.close actual(%s8) expected(%es8) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.return
}}
""")
    cases.append(f"""check.case public @post_add_norm_rs_live_lv_f8_nof16 {{
  %rows = check.literal value(3) : index
  %info = check.file.read.npy path("pa_info.npy") : tensor<3x4xi32>
  %y = check.file.read.npy path("pa_y.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("pa_x.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("pa_wp.npy") : tensor<{H}xf32>
  %wn = check.file.read.npy path("pa_wn.npy") : tensor<{H}xf32>
  %es8 = check.file.read.npy path("pa8_s.npy") : tensor<3x2xf32>
  %eh16 = check.file.read.npy path("pa_h16_live_lv.npy") : tensor<3x{H}xf16>
  %h = check.generate.fill value(0.0) : tensor<3x{H}xf32>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<3x{H}xf16>
  %s8 = check.generate.fill value(7.0) : tensor<3x2xf32>
  %q8 = check.generate.fill value(0) : tensor<3x{H}xi8>
  %w16 = check.literal value(0) : index
  kernel.launch @g_post_add_norm_rs_live_lv_f8_rdna4[%rows](%rows, %info, %y, %wp, %x, %wn, %h, %s, %h16, %q8, %s8, %w16) : [index](index, tensor<3x4xi32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x2xf32>, tensor<3x{H}xf16>, tensor<3x{H}xi8>, tensor<3x2xf32>, index)
  %h16z = check.generate.fill value(0.0) : tensor<3x{H}xf16>
  check.expect.equal actual(%h16) expected(%h16z) : tensor<3x{H}xf16>
  check.expect.close actual(%s8) expected(%es8) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.return
}}
""")
# 3c. a verify span at long context: ATTN_MT tokens of one row at consecutive positions past ATTN_MT_FROM take the
# multi-token split-K path (one K/V load per key for the span); K/V written straight into the arena (identity pages).
# The model's attention scale and sinks are in the reference; a sliding layer (window W) gets its own case.
def attention_span_case(tag, sliding, p0=None, t=None):
    W = cfg.get("sliding_window") or 0
    t = t or attn_rules.ATTN_MT
    p0 = p0 or max(attn_rules.ATTN_MT_FROM + 76, W + 100 if sliding else 0)
    ctx = (p0 + t + 15) // 16 * 16 + 64
    scale = cfg["attn_scale"] if cfg.get("attn_scale") is not None else 1 / np.sqrt(D)
    sinks = deq(f"blk.{A0}.attn_sinks.weight").astype(np.float32) if cfg.get("attn_sinks") else None
    kvk = (0.5 * rng.standard_normal((ctx, KVH, D))).astype(np.float16); kvv = rng.standard_normal((ctx, KVH, D)).astype(np.float16)
    kvv[p0 + 1:] *= 64   # keys after a token's own position: a causal leak (one span member's range for another) dominates
    q = rng.standard_normal((t, QH, D)).astype(np.float32); gate = rng.standard_normal((t, QH, D)).astype(np.float32)
    att = np.zeros((t, QH, D))
    for i in range(t):
        p = p0 + i; lo = p - (W - 1) if sliding else 0
        for hh in range(QH):
            kv = hh // (QH // KVH)
            sc = kvk[lo:p + 1, kv].astype(np.float64) @ q[i, hh] * scale
            mx = sc.max() if sinks is None else max(sc.max(), sinks[hh])
            pr = np.exp(sc - mx); den = pr.sum() + (0.0 if sinks is None else np.exp(sinks[hh] - mx))
            att[i, hh] = pr @ kvv[lo:p + 1, kv].astype(np.float64) / den
    if gate_kind and sinks is None:
        att = att * gate_mul(gate)   # the combine kernel multiplies the gate buffer as stored
    blocks = ctx // 16
    orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)
    info = np.zeros((t, 4), np.int32); info[:, 1] = p0 + np.arange(t); info[:, 2] = 1
    for n, a in [("q", q.reshape(t, -1)), ("g", gate.reshape(t, -1)), ("info", info), ("orig", orig),
                 ("sinks", sinks if sinks is not None else np.zeros(QH, np.float32)),
                 ("arena", np.concatenate([kvk.reshape(-1), kvv.reshape(-1)])), ("o", att.reshape(t, -1).astype(np.float32))]:
        save(f"{tag}_{n}", a)
    S = 64
    gv, gt = ("%sinks", f"tensor<{QH}xf32>") if sinks is not None else ("%g" if gate_kind else "%q", f"tensor<{t}x{QD}xf32>")
    cases.append(f"""check.case public @{tag} {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value({int(sliding)}) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({ctx}) : index
  %q = check.file.read.npy path("{tag}_q.npy") : tensor<{t}x{QD}xf32>
  %g = check.file.read.npy path("{tag}_g.npy") : tensor<{t}x{QD}xf32>
  %sinks = check.file.read.npy path("{tag}_sinks.npy") : tensor<{QH}xf32>
  %info = check.file.read.npy path("{tag}_info.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("{tag}_orig.npy") : tensor<{10 + blocks}xi32>
  %arena = check.file.read.npy path("{tag}_arena.npy") : tensor<{2 * ctx * KVH * D}xf16>
  %eo = check.file.read.npy path("{tag}_o.npy") : tensor<{t}x{QD}xf32>
  %pacc = check.generate.fill value(0.0) : tensor<{t * QH * S * D}xf32>
  %pml = check.generate.fill value(0.0) : tensor<{t * QH * S * 2}xf32>
  %o = check.generate.fill value(0.0) : tensor<{t}x{QD}xf32>
  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml) : [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x4xi32>, tensor<{10 + blocks}xi32>, tensor<{2 * ctx * KVH * D}xf16>, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>)
  kernel.launch @g_attention_combine[%t](%t, %sliding, %info, %pacc, %pml, {gv}, %o) : [index](index, i32, tensor<{t}x4xi32>, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>, {gt}, tensor<{t}x{QD}xf32>)
  check.expect.close actual(%o) expected(%eo) atol(3.0e-3) rtol(3.0e-3) nan(different) : tensor<{t}x{QD}xf32>
  check.return
}}
""")


# 3c'. L17 invariant I1 (DESIGN-L17-span-verify-attention.md): a token's verify attention is bit-identical whether it is
# verified in a span of T consecutive tokens of one row or alone. Case A: one row, T tokens at p0..p0+T-1. Case B: T rows
# whose page tables point at the SAME pages, one token each at the same positions (no span forms). Both go through
# g_attention_split + g_attention_combine; outputs compared with atol 0, plus each vs numpy. The _negcontrol twin shifts
# case B's positions by one: it must FAIL, or atol 0 is not seeing anything. Recurrence it guards: the upstream WMMA verify
# kernel whose results depended on the span (masked keys inside a block; spec gate 15/16, loom-kb long-context.md).
def attention_span_alone_case(tag, p0, T, neg=False):
    tag = tag + ("_negcontrol" if neg else "")   # its own files: a shared tag let the control overwrite the case's inputs
    G_ = QH // KVH
    ctx = ((p0 + T + 1 + 15) // 16) * 16 + 32; blocks = ctx // 16
    kv = (rng.standard_normal((ctx, 2, KVH, D)) * 0.5).astype(np.float16)
    q = rng.standard_normal((T, QH, D)).astype(np.float32)
    for i in range(T):   # each query leans on the key one position after its own: a causal leak would dominate
        q[i] += 3 * kv[p0 + i + 1, 0].astype(np.float32)[np.arange(QH) // G_]
    arena = np.zeros((2, ctx, KVH, D), np.float16); arena[0], arena[1] = kv[:, 0], kv[:, 1]
    def tables(R):
        o = np.zeros(10 * R + blocks, np.int32)
        for r in range(R):
            o[r * 10 + 8] = (10 * R) * 4          # every row's page table: the same pages
        o[10 * R:] = np.arange(blocks)
        return o
    infoA = np.array([[0, p0 + i, 1, 0] for i in range(T)], np.int32)
    shift = 1 if neg else 0
    infoB = np.array([[i, p0 + i + shift, 1, 0] for i in range(T)], np.int32)
    att = np.zeros((T, QH, D))
    for i in range(T):
        p = p0 + i
        for hh in range(QH):
            k_, v_ = kv[:p + 1, 0, hh // G_].astype(np.float64), kv[:p + 1, 1, hh // G_].astype(np.float64)
            sc = k_ @ q[i, hh].astype(np.float64) / np.sqrt(D); pr = np.exp(sc - sc.max())
            att[i, hh] = pr @ v_ / pr.sum()
    for nn, a in [("q", q.reshape(T, -1)), ("infoA", infoA), ("infoB", infoB), ("origA", tables(1)), ("origB", tables(T)),
                  ("arena", arena.reshape(-1)), ("o", att.reshape(T, -1).astype(np.float32))]:
        save(f"{tag}_{nn}", a)
    QD_, S = QH * D, 64
    OT, IT, AR = f"tensor<{T}x{QD_}xf32>", f"tensor<{T}x4xi32>", f"tensor<{2 * ctx * KVH * D}xf16>"
    RA, RB = f"tensor<{10 + blocks}xi32>", f"tensor<{10 * T + blocks}xi32>"
    PA, PM = f"tensor<{T * QH * S * D}xf32>", f"tensor<{T * QH * S * 2}xf32>"
    gv, gt = ("%q", OT)
    def run(x, info, orig, RT):
        return (f"  %pacc{x} = check.generate.fill value(0.0) : {PA}\n  %pml{x} = check.generate.fill value(0.0) : {PM}\n"
                f"  %o{x} = check.generate.fill value(0.0) : {OT}\n"
                f"  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, {info}, {orig}, %arena, %pacc{x}, %pml{x}) : [index](index, index, i32, index, index, {OT}, {IT}, {RT}, {AR}, {PA}, {PM})\n"
                f"  kernel.launch @g_attention_combine[%t](%t, %sliding, {info}, %pacc{x}, %pml{x}, {gv}, %o{x}) : [index](index, i32, {IT}, {PA}, {PM}, {gt}, {OT})\n")
    name = tag
    ref = "" if neg or gate_kind else f"  check.expect.close actual(%oA) expected(%eo) atol(3.0e-3) rtol(3.0e-3) nan(different) : {OT}\n"
    cases.append(f"""check.case public @{name} {{
  %t = check.literal value({T}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({ctx}) : index
  %q = check.file.read.npy path("{tag}_q.npy") : {OT}
  %infoA = check.file.read.npy path("{tag}_infoA.npy") : {IT}
  %infoB = check.file.read.npy path("{tag}_infoB.npy") : {IT}
  %origA = check.file.read.npy path("{tag}_origA.npy") : {RA}
  %origB = check.file.read.npy path("{tag}_origB.npy") : {RB}
  %arena = check.file.read.npy path("{tag}_arena.npy") : {AR}
  %eo = check.file.read.npy path("{tag}_o.npy") : {OT}
""" + run("A", "%infoA", "%origA", RA) + run("B", "%infoB", "%origB", RB) + ref +
        f"  check.expect.close actual(%oA) expected(%oB) atol(0.0) rtol(0.0) nan(different) : {OT}\n  check.return\n}}\n")


# 3c''. L17 step 2b: g_attention_vsplit (gen_flash2s.py FLASH2_SPLITK=1: WMMA partial tiles over 64 key splits) +
# g_attention_combine. Same span-vs-alone comparison (I1, atol 0) and a numpy check (the gate input is +30, so the
# combine's sigmoid gate is exactly 1 and the reference is plain attention). Case A: one row, T tokens at p0..; case B:
# T rows sharing the pages, one token each. Tokens are padded to 32 (the partial-tile list sits at tokens / 2 + 1 ..).
def attention_vsplit_case(tag, p0, T, neg=False, tok0=0, scatter=False):
    tag = tag + ("_negcontrol" if neg else "")
    G_ = QH // KVH; NT = 32
    assert tok0 + T <= NT
    ctx = ((p0 + T + 1 + 15) // 16) * 16 + 32; blocks = ctx // 16
    kv = (rng.standard_normal((ctx, 2, KVH, D)) * 0.5).astype(np.float16)
    q = np.zeros((NT, QH, D), np.float32); q[tok0:tok0 + T] = rng.standard_normal((T, QH, D)).astype(np.float32)
    for i in range(T):
        q[tok0 + i] += 3 * kv[p0 + i + 1, 0].astype(np.float32)[np.arange(QH) // G_]
    gate = np.full((NT, QH * D), 30.0, np.float32)
    arena, _seen = kv_arena(np.stack([kv[:, 0], kv[:, 1]]))
    if scatter:   # HRX-like E146: the same K/V on a 4x pool, the row's pages at random physical pages, every other page stale
        SPOOL = 4 * blocks; perm = np.random.default_rng(146).permutation(SPOOL)[:blocks]
        full = (np.random.default_rng(147).standard_normal((2, SPOOL * 16, KVH, D)) * 0.5).astype(np.float16)
        for b_ in range(blocks):
            full[:, perm[b_] * 16:(perm[b_] + 1) * 16] = np.stack([kv[b_ * 16:(b_ + 1) * 16, 0], kv[b_ * 16:(b_ + 1) * 16, 1]])
        # E146 q44: the row's OWN positions past its last token (unwritten in serving: a recycled page holds an earlier
        # request's bytes) get different values than in the identity arena; a reader that is exactly masked cannot see them
        stale = np.random.default_rng(148)
        for pos in range(p0 + T, ctx):
            ph = perm[pos // 16] * 16 + pos % 16
            full[:, ph] = (stale.standard_normal((2, KVH, D)) * 0.5).astype(np.float16)
        arenaS, _ = kv_arena(full)
    kv = np.stack([_seen[0], _seen[1]], 1)   # the reference attends what the readers see (f16, or KV8 code x scale)
    def tables(R):
        o = np.zeros(10 * R + blocks, np.int32)
        for r in range(R):
            o[r * 10 + 8] = (10 * R) * 4
        o[10 * R:] = np.arange(blocks)
        return o
    shift = 1 if neg else 0
    def info_tiles(alone):
        info = np.zeros((NT, 4), np.int32)
        for i in range(T):
            info[tok0 + i] = [i if alone else 0, p0 + i + (shift if alone else 0), 1, 0]
        tl = np.zeros(NT, np.int32); ent = []
        if alone:
            ent = list(range(T))
        else:
            for i in range(T):
                if i == 0 or (p0 + i) % 16 == 0:
                    ent.append(i)
        ent = ent[:NT // 2 - 1]   # the old tile list (unread by the self-listing vsplit) holds NT / 2 - 1 entries
        tl[NT // 2] = len(ent)
        for k, e in enumerate(ent):
            tl[NT // 2 + 1 + k] = e
        return info, tl
    infoA, tilesA = info_tiles(False); infoB, tilesB = info_tiles(True)
    if scatter:
        tS = np.zeros(10 + blocks, np.int32); tS[8] = 40; tS[10:] = perm
        save(f"{tag}_origS", tS); save(f"{tag}_arenaS", arenaS.reshape(-1))
    att = np.zeros((NT, QH, D))
    for i in range(T):
        p = p0 + i
        for hh in range(QH):
            k_, v_ = kv[:p + 1, 0, hh // G_].astype(np.float64), kv[:p + 1, 1, hh // G_].astype(np.float64)
            sc = k_ @ q[tok0 + i, hh].astype(np.float64) / np.sqrt(D); pr = np.exp(sc - sc.max())
            att[tok0 + i, hh] = pr @ v_ / pr.sum()
    for nn, a in [("q", q.reshape(NT, -1)), ("gate", gate), ("infoA", infoA), ("infoB", infoB), ("tilesA", tilesA), ("tilesB", tilesB),
                  ("origA", tables(1)), ("origB", tables(T)), ("arena", arena.reshape(-1)), ("o", att.reshape(NT, -1).astype(np.float32))]:
        save(f"{tag}_{nn}", a)
    QD_, S = QH * D, 64
    OT, IT, TT, AR = f"tensor<{NT}x{QD_}xf32>", f"tensor<{NT}x4xi32>", f"tensor<{NT}xi32>", kv_arena_ty(ctx)
    RA, RB = f"tensor<{10 + blocks}xi32>", f"tensor<{10 * T + blocks}xi32>"
    PA, PM = f"tensor<{NT * QH * S * D}xf32>", f"tensor<{NT * QH * S * 2}xf32>"
    def run(x, info, tiles, orig, RT, ar="%arena", AT=AR, pool="%pool"):
        fillv = "7.0" if x == "S" else "0.0"   # E146: the scattered run's partials start non-neutral: an unwritten slot read by combine shows
        return (f"  %pacc{x} = check.generate.fill value({fillv}) : {PA}\n  %pml{x} = check.generate.fill value({fillv}) : {PM}\n"
                f"  %o{x} = check.generate.fill value(0.0) : {OT}\n"
                # the program's decode branch: the K/V-once split kernel (tokens under L17_FROM) first, then vsplit, then combine
                f"  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, {pool}, %q, {info}, {orig}, {ar}, %pacc{x}, %pml{x}) : [index](index, index, i32, index, index, {OT}, {IT}, {RT}, {AT}, {PA}, {PM})\n"
                f"  kernel.launch @g_attention_vsplit[%t](%t, %layer, %sliding, %ctx, {pool}, %q, %pml{x}, {info}, {tiles}, {orig}, {ar}, %pacc{x}) : [index](index, index, i32, index, index, {OT}, {PM}, {IT}, {TT}, {RT}, {AT}, {PA})\n"
                f"  kernel.launch @g_attention_combine[%t](%t, %sliding, {info}, %pacc{x}, %pml{x}, %gate, %o{x}) : [index](index, i32, {IT}, {PA}, {PM}, {OT}, {OT})\n")
    ref = "" if neg else f"  check.expect.close actual(%oA) expected(%eo) atol(5.0e-3) rtol(5.0e-3) nan(different) : {OT}\n"
    cases.append(f"""check.case public @{tag} {{
  %t = check.literal value({NT}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({ctx}) : index
  %q = check.file.read.npy path("{tag}_q.npy") : {OT}
  %gate = check.file.read.npy path("{tag}_gate.npy") : {OT}
  %infoA = check.file.read.npy path("{tag}_infoA.npy") : {IT}
  %infoB = check.file.read.npy path("{tag}_infoB.npy") : {IT}
  %tilesA = check.file.read.npy path("{tag}_tilesA.npy") : {TT}
  %tilesB = check.file.read.npy path("{tag}_tilesB.npy") : {TT}
  %origA = check.file.read.npy path("{tag}_origA.npy") : {RA}
  %origB = check.file.read.npy path("{tag}_origB.npy") : {RB}
  %arena = check.file.read.npy path("{tag}_arena.npy") : {AR}
  %eo = check.file.read.npy path("{tag}_o.npy") : {OT}
""" + run("A", "%infoA", "%tilesA", "%origA", RA) + run("B", "%infoB", "%tilesB", "%origB", RB) + ref +
        (f"  %poolS = check.literal value({SPOOL * 16}) : index\n"
         f"  %origS = check.file.read.npy path(\"{tag}_origS.npy\") : {RA}\n"
         f"  %arenaS = check.file.read.npy path(\"{tag}_arenaS.npy\") : {kv_arena_ty(SPOOL * 16)}\n"
         + run("S", "%infoA", "%tilesA", "%origS", RA, "%arenaS", kv_arena_ty(SPOOL * 16), "%poolS")
         + f"  check.expect.close actual(%oS) expected(%oA) atol(0.0) rtol(0.0) nan(different) : {OT}\n" if scatter else "") +
        f"  check.expect.close actual(%oA) expected(%oB) atol(0.0) rtol(0.0) nan(different) : {OT}\n  check.return\n}}\n")


def skv_vsplit_cases():
    """Stale-KV pairs (see SKV_FILLS), decode / verify: @stale_kv_vsplit_<fill> and @stale_kv_vsplit_nan_negcontrol. vsplit_2043_8's
    shape (a span of 8 tokens across L17_FROM = 2048: g_attention_split alone below it, then g_attention_vsplit, then combine)
    with 24 dead padding tokens, on a 2x pool: the row's pages at random physical pages, its positions 2051.. (the ragged tail
    of page 128 and pages 129-130 of its map) and the other half of the pool unwritten. Clean run vs numpy, poison run == clean
    at atol 0. Own generator: the other cases' inputs do not move."""
    p0, T, NT = 2043, 8, 32
    G_ = QH // KVH; r_ = np.random.default_rng(4311)
    ctx = ((p0 + T + 1 + 15) // 16) * 16 + 32; blocks = ctx // 16; SPOOL = 2 * blocks
    perm = r_.permutation(SPOOL)[:blocks]
    phys = perm[np.arange(ctx) // 16] * 16 + np.arange(ctx) % 16   # the row's position -> physical slot
    planes = (r_.standard_normal((2, SPOOL * 16, KVH, D)) * 0.5).astype(np.float16)
    written = np.zeros(SPOOL * 16, bool); written[phys[:p0 + T]] = True
    arenas, seen = skv_arenas(planes, written, phys[p0])   # negcontrol: V of key p0, which every span token reads
    q = np.zeros((NT, QH, D), np.float32); q[:T] = r_.standard_normal((T, QH, D)).astype(np.float32)
    gate = np.full((NT, QH * D), 30.0, np.float32)   # sigmoid(30) = 1 in f32: the reference is plain attention
    info = np.zeros((NT, 4), np.int32); info[:T, 1] = p0 + np.arange(T); info[:T, 2] = 1
    tl = np.zeros(NT, np.int32); ent = [i for i in range(T) if i == 0 or (p0 + i) % 16 == 0]
    tl[NT // 2] = len(ent); tl[NT // 2 + 1:NT // 2 + 1 + len(ent)] = ent
    orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = perm
    att = np.zeros((NT, QH, D))
    for i in range(T):
        ks = phys[:p0 + i + 1]
        for hh in range(QH):
            k_, v_ = seen[0, ks, hh // G_].astype(np.float64), seen[1, ks, hh // G_].astype(np.float64)
            sc = k_ @ q[i, hh].astype(np.float64) / np.sqrt(D); pr = np.exp(sc - sc.max())
            att[i, hh] = pr @ v_ / pr.sum()
    for nn, a in [("q", q.reshape(NT, -1)), ("gate", gate), ("info", info), ("tiles", tl), ("orig", orig),
                  ("o", att.reshape(NT, -1).astype(np.float32))] + [(f"arena_{k}", a) for k, a in arenas.items()]:
        save(f"skv_v_{nn}", a)
    QD_, S = QH * D, 64
    OT, IT, TT, AR, RT = f"tensor<{NT}x{QD_}xf32>", f"tensor<{NT}x4xi32>", f"tensor<{NT}xi32>", kv_arena_ty(SPOOL * 16), f"tensor<{10 + blocks}xi32>"
    PA, PM = f"tensor<{NT * QH * S * D}xf32>", f"tensor<{NT * QH * S * 2}xf32>"
    def run(x, fill):
        return (f"  %arena{x} = check.file.read.npy path(\"skv_v_arena_{fill}.npy\") : {AR}\n"
                f"  %pacc{x} = check.generate.fill value(0.0) : {PA}\n  %pml{x} = check.generate.fill value(0.0) : {PM}\n"
                f"  %o{x} = check.generate.fill value(0.0) : {OT}\n"
                f"  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena{x}, %pacc{x}, %pml{x}) : [index](index, index, i32, index, index, {OT}, {IT}, {RT}, {AR}, {PA}, {PM})\n"
                f"  kernel.launch @g_attention_vsplit[%t](%t, %layer, %sliding, %ctx, %pool, %q, %pml{x}, %info, %tiles, %orig, %arena{x}, %pacc{x}) : [index](index, index, i32, index, index, {OT}, {PM}, {IT}, {TT}, {RT}, {AR}, {PA})\n"
                f"  kernel.launch @g_attention_combine[%t](%t, %sliding, %info, %pacc{x}, %pml{x}, %gate, %o{x}) : [index](index, i32, {IT}, {PA}, {PM}, {OT}, {OT})\n")
    for fill in SKV_POISON:
        cases.append(f"""check.case public @stale_kv_vsplit_{fill} {{
  %t = check.literal value({NT}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({SPOOL * 16}) : index
  %q = check.file.read.npy path("skv_v_q.npy") : {OT}
  %gate = check.file.read.npy path("skv_v_gate.npy") : {OT}
  %info = check.file.read.npy path("skv_v_info.npy") : {IT}
  %tiles = check.file.read.npy path("skv_v_tiles.npy") : {TT}
  %orig = check.file.read.npy path("skv_v_orig.npy") : {RT}
  %eo = check.file.read.npy path("skv_v_o.npy") : {OT}
""" + run("C", "clean") + run("P", fill) +
            f"  check.expect.close actual(%oC) expected(%eo) atol(5.0e-3) rtol(5.0e-3) nan(different) : {OT}\n"
            f"  check.expect.close actual(%oP) expected(%oC) atol(0.0) rtol(0.0) nan(different) : {OT}\n  check.return\n}}\n")
        if fill == "nan":
            nan_case = cases[-1]
    cases.append(negtwin(nan_case, ('path("skv_v_arena_nan.npy")', 'path("skv_v_arena_neg.npy")')))


# L17 step 2b live (gen_llm.py ATTN_L17_VS=1): read off the package, not the environment, so the cases follow what was built.
# Decode/verify tokens past L17_FROM (2048 visible keys) go to g_attention_vsplit after g_attention_split, so the cases below
# that launch g_attention_split alone past that point test a path the package never takes (their tokens are left to vsplit
# and read back NaN: the 6 failures carried since E46/E57); with vsplit live the vsplit cases replace them (LEDGER E70).
_lib = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "program", "llm.loom")
L17_LIVE = os.path.exists(_lib) and 'export("g_attention_vsplit")' in open(_lib).read()
def _vsplit_cases():
    for _p0, _T in ((4109, 8), (4109, 3), (20013, 8), (4156, 8), (2043, 8)):   # 2043: the span crosses the L17_FROM = 2048 threshold
        attention_vsplit_case(f"vsplit_{_p0}_{_T}", _p0, _T)
    attention_vsplit_case("vsplit_4109_8", 4109, 8, neg=True)
    # FLASH2_SPLITK_ANY (HRX-like E143: a tile starts at its leader's position; leaders at run starts, the 16-token grid and
    # 4096-position buckets; absolute key splits sized by the bucket). Boundaries of that rule, each span vs alone at atol 0
    # plus the reference: a run longer than 16 (grid leader at token 16); a span across the 8192 bucket start (two tiles, two
    # split sizes); a span whose first column (4223) ends a split (r = 4 in bucket 1: split 33 starts at 4224, wholly past
    # it -> the neutral partial); a span placed at token 12 so the grid at 16 cuts it (a leader inside a run).
    # 4078 + 8: alone, the tokens' key-tile counts cross 128 (split size 2 -> 3 if it came from the tile, not the bucket):
    # the mutant that sizes splits by the tile survived every other case (HRX-like E144).
    for _tag, _p0, _T, _t0 in (("vsplit_4109_20", 4109, 20, 0), ("vsplit_8188_8", 8188, 8, 0), ("vsplit_4223_8", 4223, 8, 0),
                               ("vsplit_4109_8_t12", 4109, 8, 12), ("vsplit_4078_8", 4078, 8, 0)):
        attention_vsplit_case(_tag, _p0, _T, tok0=_t0)
    # E146 (HRX-like): page placement and stale neighbour pages must not change a bit: the span on a 4x pool with the row's
    # pages scattered and every other page random, == the identity-map run at atol 0. Below vsplit's threshold (the split
    # kernel alone: the path whose served outputs changed after earlier requests on KV8) and above it, decode (T 1) and verify (T 8).
    for _tag, _p0, _T in (("vscat_300_8", 300, 8), ("vscat_300_1", 300, 1), ("vscat_4109_8", 4109, 8)):
        attention_vsplit_case(_tag, _p0, _T, scatter=True)
    skv_vsplit_cases()   # E431: NaN / -0.0 / +Inf in the unwritten slots must not change a bit (E146's stale pages were finite)


if L17_LIVE or os.environ.get("L17_VSPLIT_TESTS") == "1":
    kt_section(("g_attention_split", "g_attention_vsplit", "g_attention_combine"), _vsplit_cases)

if _gqa and not L17_LIVE and os.environ.get("L17_TESTS", "1") == "1":   # head_dim 256 drafting builds (the K/V-once body): spans that cross a 16-key block
    # (4156, 8) and (20030, 8): visible crosses a multiple of 64, so the span's tokens get different split lengths
    # (ceil(visible / 64)) and split starts up to 63 keys apart: a token sees fully masked leading blocks of the span's
    # union range, which must leave its state untouched (the guard that exp(-big - -big) = 1 would otherwise break)
    for _p0, _T in ((4109, 8), (4109, 3), (20013, 8), (4156, 8), (20030, 8)):
        attention_span_alone_case(f"span_alone_{_p0}_{_T}", _p0, _T)
    attention_span_alone_case("span_alone_4109_8", 4109, 8, neg=True)

if _gqa and not L17_LIVE:   # a run of 6 tokens that crosses ATTN_GQA_FROM (the first token's visible keys are below it): per-head body, then the K/V-once body
    attention_span_case("attention_gqa", False, attn_rules.ATTN_GQA_FROM - 2, 6)
if attn_rules.multi_token(attn_rules.UNROLL, KVH):   # the condition gen_llm.py emits the multi-token path on
    attention_span_case("attention_span", False)
    if cfg.get("sliding_layers") and cfg.get("sliding_window"):
        attention_span_case("attention_span_sliding", True)

# 3a''. DFlash proposals' head (draft/prep_weights.py, PROPOSE_HEAD=q4_0): g_prep_<fmt>_q4_0 converts the head at load,
# then the int8 head runs over the Q4_0 copy. Logits vs numpy on llama.cpp's quantize_row_q4_0 of the same values (a
# code at a rounding boundary may differ: tolerance), and the 4/8/16-span variants bit-identical to 1 span.
HEAD_FMT = T[head_name].tensor_type.name.lower()
if (HEAD_Q8 and HEAD_FMT in ("q8_0", "bf16", "f16") and H % 32 == 0 and (cfg.get("drafter") or {}).get("gguf")
        and os.environ.get("PROPOSE_HEAD", "q4_0") == "q4_0"):
    blk = Wh.astype(np.float32).reshape(-1, 32)
    m = blk[np.arange(len(blk)), np.abs(blk).argmax(1)]
    d4 = m / np.float32(-8)
    id4 = np.divide(np.float32(1), d4, out=np.zeros_like(d4), where=d4 != 0)
    c4 = np.minimum(np.float32(15), np.floor(blk * id4[:, None] + np.float32(8.5)))
    W4 = ((c4 - 8) * d4.astype(np.float16).astype(np.float32)[:, None]).reshape(Wh.shape)
    del blk, c4
    S, nb = 8, Wh.size // 32
    hm = np.zeros(4 + 9 * S, np.int32); hm[0] = S
    for j in range(S):
        hm[4 + 9 * j + 0] = 1; hm[4 + 9 * j + 4] = j; hm[4 + 9 * j + 6] = 1
    hp = rng.standard_normal((S, H)).astype(np.float32)
    lp = (q8_ref(hp) @ W4.T).astype(np.float32)   # S x V
    del W4
    CHP = CH * 128
    lpad = np.full((S, CHP), -3.0e38, np.float32); lpad[:, :cfg["vocab"]] = lp
    save("ph_meta", hm); save("ph_h", hp); save("ph_l", lpad.reshape(-1))
    mt, ht, w4t = f"tensor<{hm.size}xi32>", f"tensor<{S}x{H}xf32>", f"tensor<{nb * 18}xi8>"
    # a code at a rounding boundary (the GPU's reciprocal / fma vs numpy) moves a logit by ~d x |activation|; a
    # layout or nibble-order error moves it by the logit's own scale
    tol = 3.0e-2 * float(np.abs(lp).max())
    def phl(k, tag):
        return (f"  %p{tag} = check.generate.fill value(0) : tensor<{S * CH * 2}xi32>\n  %l{tag} = check.generate.fill value(0.0) : tensor<{S * CHP}xf32>\n"
                f"  kernel.launch @{k}[%spans](%spans, %t, %meta, %hq, %w4, %p{tag}, %l{tag}) : [index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {w4t}, tensor<{S * CH * 2}xi32>, tensor<{S * CHP}xf32>)\n")
    pv = [("g_head_mv_t4_q8_p40", "4"), ("g_head_mv_t8_q8_p40", "8"), ("g_head_mv_t16_q8_p40", "16")]
    cases.append(f"""check.case public @propose_head_q4 {{
  %spans = check.literal value({S}) : index
  %t = check.literal value({S}) : index
  %b = check.literal value({nb}) : index
  %o = check.literal value(0) : i64
  %meta = check.file.read.npy path("ph_meta.npy") : {mt}
  %h = check.file.read.npy path("ph_h.npy") : {ht}
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %le = check.file.read.npy path("ph_l.npy") : tensor<{S * CHP}xf32>
  %w4 = check.generate.fill value(0) : {w4t}
  kernel.launch @g_prep_{HEAD_FMT}_q4_0[%b](%b, %o, %w4, %w) : [index](index, i64, {w4t}, {hwt})
  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{S}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, {ht}, tensor<{S}x{2 * H}xi8>)
""" + phl("g_head_mv_q8_p40", "1") + "".join(phl(k, tag) for k, tag in pv) + f"""  check.expect.close actual(%l1) expected(%le) atol({tol:.3e}) rtol(0.0) nan(different) : tensor<{S * CHP}xf32>
""" + "".join(f"  check.expect.close actual(%l{tag}) expected(%l1) atol(0.0) rtol(0.0) nan(different) : tensor<{S * CHP}xf32>\n"
              f"  check.expect.equal actual(%p{tag}) expected(%p1) : tensor<{S * CH * 2}xi32>\n" for _, tag in pv) + "  check.return\n}\n")
# 3a'''. MTP proposals over a reduced draft vocabulary (draft/prep_weights.py, PROPOSE_HEAD_ROWS=N): g_prep_q6_k_q4_0 converts rows
# [0, N) + the added-token rows of the Q6_K head to Q4_0 (llama.cpp dequantize_row_q6_K numerics, then quantize_row_q4_0), the int8
# head runs over the copy (logits vs numpy), and g_head_select_p maps a winning row back to its token id (synthetic partials: a head
# row, a tail row, an end-of-turn token). The split / shift the generator baked into g_head_select_p are read from the package's llm.loom.
def _phead_params():
    import re
    t = _pkg_llm_text()
    i = t.find("@g_head_select_p(") if t else -1
    m = re.search(r"%split = scalar\.constant (\d+) : i32\n\s*%shift = scalar\.constant (\d+) : i32", t[i:]) if i >= 0 else None
    return (int(m.group(1)), int(m.group(2)), "@g_prep_q6_k_q6_k(" in t) if m else None


# a Q6_K head (GGUF) or a BF16 head (safetensors, prep_weights "bf16r"); the package's llm.loom says whether the copy exists
_PH = _phead_params() if ((HEAD_Q8 and HEAD_FMT == "q6_k" and H % 256 == 0 or ACT_Q8 and HEAD_FMT == "bf16" and H % 32 == 0)
                          and (cfg.get("mtp") or cfg.get("drafter"))) else None
PSRC = "bf16r" if HEAD_FMT == "bf16" else "q6_k"
if _PH:
    split_rows, shift, SAME = _PH                        # SAME: the copy keeps the Q6_K rows (PROPOSE_HEAD=q6_k), else Q4_0
    PSUF = "_pq6" if SAME else "_p40"
    base_tok = split_rows + shift                     # first added-token id; the copy holds rows [0, split_rows) + [base_tok, V)
    V_ = cfg["vocab"]; rows_p = split_rows + V_ - base_tok; CHp = (rows_p + 127) // 128
    sel = np.concatenate([np.arange(split_rows), np.arange(base_tok, V_)])
    Wp = Wh[sel].astype(np.float32)
    if SAME:
        W4, nb = Wp, rows_p * H // 256
    else:
        blk = Wp.reshape(-1, 32)
        m = blk[np.arange(len(blk)), np.abs(blk).argmax(1)]
        d4 = m / np.float32(-8)
        id4 = np.divide(np.float32(1), d4, out=np.zeros_like(d4), where=d4 != 0)
        c4 = np.minimum(np.float32(15), np.floor(blk * id4[:, None] + np.float32(8.5)))
        W4 = ((c4 - 8) * d4.astype(np.float16).astype(np.float32)[:, None]).reshape(Wp.shape)
        del blk, c4, Wp
        nb = rows_p * H // 32
    S = 8
    hm = np.zeros(4 + 9 * S, np.int32); hm[0] = S
    for j in range(S):
        hm[4 + 9 * j + 0] = 1; hm[4 + 9 * j + 4] = j; hm[4 + 9 * j + 6] = 1
    hp = rng.standard_normal((S, H)).astype(np.float32)
    lp = (q8_ref(hp) @ W4.T).astype(np.float32)
    del W4
    CHP = CHp * 128
    lpad = np.full((S, CHP), -3.0e38, np.float32); lpad[:, :rows_p] = lp
    save("pr_meta", hm); save("pr_h", hp); save("pr_l", lpad.reshape(-1))
    unit = 256 if SAME else 32
    mt, ht, w4t = f"tensor<{hm.size}xi32>", f"tensor<{S}x{H}xf32>", f"tensor<{nb * (210 if SAME else 18)}xi8>"
    tol = (2.0e-3 if SAME else 3.0e-2) * float(np.abs(lp).max())
    skip_blocks = base_tok * H * 2 if PSRC == "bf16r" else (base_tok - split_rows) * H // unit   # bf16r: the tail range's byte origin in the one buffer
    def prl(k, tag):
        return (f"  %p{tag} = check.generate.fill value(0) : tensor<{S * CHp * 2}xi32>\n  %l{tag} = check.generate.fill value(0.0) : tensor<{S * CHP}xf32>\n"
                f"  kernel.launch @{k}[%spans](%spans, %t, %meta, %hq, %w4, %p{tag}, %l{tag}) : [index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {w4t}, tensor<{S * CHp * 2}xi32>, tensor<{S * CHP}xf32>)\n")
    pv = [(f"g_head_mv_t4_q8{PSUF}", "4"), (f"g_head_mv_t8_q8{PSUF}", "8"), (f"g_head_mv_t16_q8{PSUF}", "16")]
    cases.append(f"""check.case public @propose_head_rows {{
  %spans = check.literal value({S}) : index
  %t = check.literal value({S}) : index
  %b = check.literal value({nb}) : index
  %o = check.literal value(0) : i64
  %sp = check.literal value({split_rows * H // unit}) : i64
  %sk = check.literal value({skip_blocks}) : i64
  %meta = check.file.read.npy path("pr_meta.npy") : {mt}
  %h = check.file.read.npy path("pr_h.npy") : {ht}
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %le = check.file.read.npy path("pr_l.npy") : tensor<{S * CHP}xf32>
  %w4 = check.generate.fill value(0) : {w4t}
  kernel.launch @g_prep_{PSRC}_{"q6_k" if SAME else "q4_0"}[%b](%b, %o, %sp, %sk, %w4, %w) : [index](index, i64, i64, i64, {w4t}, {hwt})
  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{S}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, {ht}, tensor<{S}x{2 * H}xi8>)
""" + prl(f"g_head_mv_q8{PSUF}", "1") + "".join(prl(k, tag) for k, tag in pv) + f"""  check.expect.close actual(%l1) expected(%le) atol({tol:.3e}) rtol(0.0) nan(different) : tensor<{S * CHP}xf32>
""" + "".join(f"  check.expect.close actual(%l{tag}) expected(%l1) atol(0.0) rtol(0.0) nan(different) : tensor<{S * CHP}xf32>\n"
              f"  check.expect.equal actual(%p{tag}) expected(%p1) : tensor<{S * CHp * 2}xi32>\n" for _, tag in pv) + "  check.return\n}\n")
    # g_head_select_p: span j's best row sits in chunk j (value 1 + j); span 0: a head row, span 1: a tail row, span 2: an end-of-turn
    # token (-> the metadata's eos), span 3: the last row. Rows -> token ids: row < split is the id, from there + shift.
    eos_ids = list(cfg.get("extra_eos_ids", []))
    rowsel = [7, split_rows + 3, (split_rows + eos_ids[0] - base_tok) if eos_ids and eos_ids[0] >= base_tok else 11, rows_p - 1]
    eosv = cfg["eos_id"]
    want = [r if r < split_rows else r + shift for r in rowsel]
    want = [eosv if w in eos_ids else w for w in want]
    SS = len(rowsel)
    part = np.zeros((SS, CHp, 2), np.int32)
    part[:, :, 0] = np.float32(-1.0e30).view(np.int32)
    for j, r in enumerate(rowsel):
        part[j, r // 128, 0] = np.float32(1.0 + j).view(np.int32); part[j, r // 128, 1] = r
    sm = np.zeros(4 + 9 * SS, np.int32); sm[0] = SS; sm[1] = eosv
    for j in range(SS):
        sm[4 + 9 * j + 6] = 1
    save("ps_meta", sm); save("ps_part", part.reshape(-1)); save("ps_out", np.array(want, np.int32))
    cases.append(f"""check.case public @propose_head_select {{
  %spans = check.literal value({SS}) : index
  %meta = check.file.read.npy path("ps_meta.npy") : tensor<{sm.size}xi32>
  %part = check.file.read.npy path("ps_part.npy") : tensor<{part.size}xi32>
  %want = check.file.read.npy path("ps_out.npy") : tensor<{SS}xi32>
  %logits = check.generate.fill value(0.0) : tensor<{SS * CHP}xf32>
  %got = check.generate.fill value(0) : tensor<{SS}xi32>
  kernel.launch @g_head_select_p[%spans](%spans, %meta, %part, %logits, %got) : [index](index, tensor<{sm.size}xi32>, tensor<{part.size}xi32>, tensor<{SS * CHP}xf32>, tensor<{SS}xi32>)
  check.expect.equal actual(%got) expected(%want) : tensor<{SS}xi32>
  check.return
}}
""")
# 3a-p. Heads read as several load-time prepared tensors (gen_llm HEAD_PIECES: decode.head.verify, draft.propose.head_pieces): each piece
# is prepared from its own source rows of the BF16 head (g_prep_bf16r_<fmt> at the piece's offsets, the ranges its policy entry stages) and
# its _pc<LC> kernels write the whole head's chunks: logits and partials bit-identical to the whole copy's kernel (1 and 4 spans).
for _pfx, _rows, _P, _n, _fmt, _suf, _root in HEAD_PIECE_SETS:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft"))
    import prep_weights as _pw
    V_ = cfg["vocab"]
    _N, _base = (_PH[0], _PH[0] + _PH[1]) if (_root == "%w_phead" and _PH) else (V_, V_)
    _ents, _sizes = _pw.piece_entries(_fmt, "k", _N, _base, V_, H, _P, "p")
    assert len(_sizes) == _n and sum(_sizes) == _rows, (_sizes, _rows)
    _, _, _bw, (_l1, _spw, _, _o2w, _l2w) = _pw.subset_entry("bf16r", _fmt, _N, _base, V_, H)
    _bpb = _pw.DST[_fmt]
    CHq = (_rows + 127) // 128
    S = 8
    hm = np.zeros(4 + 9 * S, np.int32); hm[0] = S
    for j in range(S):
        hm[4 + 9 * j + 0] = 1; hm[4 + 9 * j + 4] = j; hm[4 + 9 * j + 6] = 1
    _tag = "v" if _root == "%weights" else "p"
    save(f"hp{_tag}_meta", hm); save(f"hp{_tag}_h", rng.standard_normal((S, H)).astype(np.float32))
    mt, ht = f"tensor<{hm.size}xi32>", f"tensor<{S}x{H}xf32>"
    wt = lambda b: f"tensor<{b * _bpb}xi8>"
    pt, lt = f"tensor<{S * CHq * 2}xi32>", f"tensor<{S * CHq * 128}xf32>"
    body = (f"""  %spans = check.literal value({S}) : index
  %t = check.literal value({S}) : index
  %meta = check.file.read.npy path("hp{_tag}_meta.npy") : {mt}
  %h = check.file.read.npy path("hp{_tag}_h.npy") : {ht}
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{S}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, {ht}, tensor<{S}x{2 * H}xi8>)
  %bw = check.literal value({_bw}) : index
  %ow = check.literal value(0) : i64
  %sw = check.literal value({_spw}) : i64
  %tw = check.literal value({_o2w}) : i64
  %ww = check.generate.fill value(0) : {wt(_bw)}
  kernel.launch @g_prep_bf16r_{_fmt}[%bw](%bw, %ow, %sw, %tw, %ww, %w) : [index](index, i64, i64, i64, {wt(_bw)}, {hwt})
""")
    c0 = 0
    for k in range(len(_sizes)):
        _s, _d, _b, (_ln1, _sp, _z, _o2, _ln2, _o1, _) = _ents[f"p{k}"]
        body += (f"  %b{k} = check.literal value({_b}) : index\n  %o{k} = check.literal value({_o1}) : i64\n  %s{k} = check.literal value({_sp}) : i64\n"
                 f"  %t{k} = check.literal value({_o2}) : i64\n  %c{k} = check.literal value({c0}) : index\n  %w{k} = check.generate.fill value(0) : {wt(_b)}\n"
                 f"  kernel.launch @g_prep_bf16r_{_fmt}[%b{k}](%b{k}, %o{k}, %s{k}, %t{k}, %w{k}, %w) : [index](index, i64, i64, i64, {wt(_b)}, {hwt})\n")
        c0 += _sizes[k] // 128
    for tg, nm in (("1", f"g_head_mv_q8{_suf}"), ("4", f"g_head_mv_t4_q8{_suf}")):
        body += (f"  %pw{tg} = check.generate.fill value(0) : {pt}\n  %lw{tg} = check.generate.fill value(0.0) : {lt}\n"
                 f"  kernel.launch @{nm}[%spans](%spans, %t, %meta, %hq, %ww, %pw{tg}, %lw{tg}) : [index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {wt(_bw)}, {pt}, {lt})\n"
                 f"  %pp{tg} = check.generate.fill value(0) : {pt}\n  %lp{tg} = check.generate.fill value(0.0) : {lt}\n")
        for k, n in enumerate(_sizes):
            body += (f"  kernel.launch @{nm}_pc{(n + 127) // 128}[%spans](%spans, %t, %meta, %hq, %w{k}, %pp{tg}, %lp{tg}, %c{k}) : "
                     f"[index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {wt(n * H // 32)}, {pt}, {lt}, index)\n")
        body += (f"  check.expect.close actual(%lp{tg}) expected(%lw{tg}) atol(0.0) rtol(0.0) nan(different) : {lt}\n"
                 f"  check.expect.equal actual(%pp{tg}) expected(%pw{tg}) : {pt}\n")
    cases.append(f"check.case public @head_pieces_{_tag} {{\n" + body + "  check.return\n}\n")
# Drafter matrices without an int8 path (a vendor BF16/F16 DFlash drafter used as-is, cfg["drafter"]["gguf"]):
# the f32-activation matvecs (1 and 4 tokens; gate/up pair) and the GEMMs (64-, 128- and 256-row tiles) the drafter's
# propose / warm programs launch, one tensor per (format, K), vs float64 numpy on the dequantized weights. Rows per
# workgroup as gen_llm.py picks them: mv_rows.pick_r / iq_r for outputs of the trunk's hidden width (gen_dflash's %nH:
# fc, attn_output, ffn_down), 16 for the drafter's own widths (%nDQ/%nDKV/%nDF are not in gen_llm's NVAL).
PREP = os.environ.get("DRAFTER_PREP", "1") != "0"   # gen_dflash.py: BF16/F16 drafter matrices become Q8_0 at load


def prep_cases(nm, up, fmt, K, n, W, U, tag0, seen_mv):
    """Load-time drafter preparation (draft/prep_weights.py): g_prep_<fmt>_q8_0 converts the file's BF16/F16
    bytes to Q8_0, then the drafter's int8 matvecs (1/4/8/16 tokens; gate/up as one swiglu launch) run on it.
    Reference: llama.cpp's Q8_0 rounding of the weights (q8_ref per row) times q8_ref(x). The 4/8/16-token variants
    must equal the 1-token kernel bit for bit (zero tolerance)."""
    if (fmt, K, bool(up)) in seen_mv or K // 32 > 1024:
        return
    seen_mv.add((fmt, K, bool(up)))
    B = n * K // 32
    Wq = q8_ref(W.astype(np.float32)).astype(np.float64); Uq = q8_ref(U.astype(np.float32)).astype(np.float64) if up else None
    names = [("w", nm)] + ([("u", up)] if up else [])
    decl, preps, wq_args, wq_tys = "", "", [], []
    for v, name in names:
        rw = np.asarray(DT[name].data).view(np.int8).reshape(-1)
        save(f"{tag0}_p{v}", rw)
        decl += (f'  %{v} = check.file.read.npy path("{tag0}_p{v}.npy") : tensor<{rw.size}xi8>\n'
                 f"  %{v}q = check.generate.fill value(0) : tensor<{B * 34}xi8>\n")
        preps += (f"  kernel.launch @g_prep_{fmt}_q8_0[%b](%b, %o, %{v}q, %{v}) : [index](index, i64, tensor<{B * 34}xi8>, "
                  f"tensor<{rw.size}xi8>)\n")
        wq_args.append(f"%{v}q"); wq_tys.append(f"tensor<{B * 34}xi8>")
    sw = "_swiglu" if up else ""
    sig = lambda tg: (f"[index, index](index, index, i32, tensor<{tg}x{2 * K}xi8>, {', '.join(wq_tys)}, tensor<{tg}x{n}xf32>)")
    nr = n if n == H else None   # the drafter's own widths take R = 16 (not in gen_llm's NVAL)
    R1 = iq_r(nr, K, 1, bool(up), fmt="q8_0")
    k1 = f"g_mv_q8_0_k{K}{sw}_q8" + (f"_r{R1}" if R1 != 16 else "")
    for tg in (1, 4, 8, 16):
        xs = rng.standard_normal((tg, K)).astype(np.float32); xr = q8_ref(xs).astype(np.float64)
        y = ffn_act(xr @ Wq.T) * (xr @ Uq.T) if up else xr @ Wq.T
        tag = f"{tag0}_prep_t{tg}"; save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
        Rt = iq_r(nr, K, tg, bool(up), fmt="q8_0")
        kt = f"g_mv_q8_0_k{K}{sw}" + (f"_t{tg}" if tg > 1 else "") + "_q8" + (f"_r{Rt}" if Rt != 16 else "")
        same = (f"""  %y1 = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, {", ".join(wq_args)}, %y1) : {sig(tg)}
  check.expect.close actual(%y) expected(%y1) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
""" if tg > 1 else "")
        tol = 2.0e-3 * max(1.0, float(np.abs(y).std()))
        cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({K}) : index
  %b = check.literal value({B}) : index
  %o = check.literal value(0) : i64
  %acc = check.literal value(0) : i32
{decl}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * K}xi8>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
{preps}  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, tensor<{tg}x{2 * K}xi8>)
  kernel.launch @{kt}[%n, %t](%n, %t, %acc, %xq, {", ".join(wq_args)}, %y) : {sig(tg)}
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
{same}  check.return
}}
""")


def drafter_cases():
    dg = (cfg.get("drafter") or {}).get("gguf")
    if not dg or not os.path.exists(dg) or os.environ.get("DRAFTER_TESTS", "1") != "1":
        return
    global DT
    DT = {t_.name: t_ for t_ in GGUFReader(dg).tensors}
    fmt_of = lambda nm: DT[nm].tensor_type.name.lower()
    if not any(n_.startswith("blk.0.") and fmt_of(n_) not in IQ_FMTS | {"f32"} for n_ in DT):
        return
    draw = lambda nm: np.asarray(DT[nm].data).view(np.int8).reshape(-1)
    ddeq = lambda nm: dequantize(np.asarray(DT[nm].data), DT[nm].tensor_type).reshape(int(DT[nm].shape[1]), int(DT[nm].shape[0]))
    names = ["fc.weight"] + [f"blk.0.{s}.weight" for s in ("attn_q", "attn_k", "attn_output", "ffn_gate", "ffn_down")]
    seen_mv, seen_gm = set(), set()
    for nm in names:
        if nm not in DT or len(DT[nm].shape) != 2:
            continue
        fmt = fmt_of(nm)
        if fmt in IQ_FMTS | {"f32"}:
            continue
        K, n = int(DT[nm].shape[0]), int(DT[nm].shape[1])
        up = nm.replace("ffn_gate", "ffn_up")
        sw = nm != up and up in DT and fmt_of(up) == fmt
        W = ddeq(nm).astype(np.float64); U = ddeq(up).astype(np.float64) if sw else None
        tag0 = "dr_" + nm.replace(".weight", "").replace(".", "_")
        if PREP and fmt in ("bf16", "f16") and K % 32 == 0:
            prep_cases(nm, up if sw else None, fmt, K, n, W, U, tag0, seen_mv)
            continue
        save(tag0 + "_w", draw(nm)); wt = ty(draw(nm))
        wdecl = f'  %w = check.file.read.npy path("{tag0}_w.npy") : {wt}\n'; wargs, wtys = "%w", wt
        if sw:
            save(tag0 + "_u", draw(up)); wdecl += f'  %u = check.file.read.npy path("{tag0}_u.npy") : {ty(draw(up))}\n'
            wargs += ", %u"; wtys += ", " + ty(draw(up))
        if K // 32 <= 1024 and (fmt, K, sw) not in seen_mv:   # wider K runs mv_wide (not covered here)
            seen_mv.add((fmt, K, sw))
            for tg in (1, 4):
                xs = rng.standard_normal((tg, K)).astype(np.float32)
                y = ffn_act(xs @ W.T) * (xs @ U.T) if sw else xs @ W.T
                tag = f"{tag0}_t{tg}"; save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
                _R = pick_r(n, K, tg) if n == H else 16
                kern = f"g_mv_{fmt}_k{K}" + ("_swiglu" if sw else "") + ("_t4" if tg == 4 else "") + (f"_r{_R}" if _R != 16 else "")
                cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value(0) : i32
{wdecl}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, {wargs}, %y) : [index, index](index, index, i32, tensor<{tg}x{K}xf32>, {wtys}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
        if (fmt, sw) in seen_gm or os.environ.get("GEMM_TESTS", "1") != "1":
            continue
        seen_gm.add((fmt, sw))
        base_k = f"g_gemm_{fmt}_{'swiglu' if sw else 'store'}"
        for rows, kern in ((128, base_k), (256, base_k + "_m128"), (512, base_k + "_m256")):
            x16 = rng.standard_normal((rows, K)).astype(np.float16)
            inv = rng.uniform(0.25, 2.0, rows).astype(np.float32)
            sc = np.stack([np.ones(rows, np.float32), inv], 1)
            g = (x16.astype(np.float64) @ W.T) * inv[:, None]
            yv = ffn_act(g) * ((x16.astype(np.float64) @ U.T) * inv[:, None]) if sw else g
            tag = f"{tag0}_gm{rows}"
            save(tag + "_x", pfpad(x16)); save(tag + "_s", sc); save(tag + "_y", yv.astype(np.float32))
            tol = 3.0e-2 * float(np.abs(yv).std() + 1e-6)
            cases.append(f"""check.case public @{tag} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n}) : index
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{rows}x{K + _PFPAD}xf16>
  %s = check.file.read.npy path("{tag}_s.npy") : tensor<{rows}x2xf32>
{wdecl}  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{rows}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n}xf32>
  kernel.launch @{kern}[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y) : [index, index](index, index, index, tensor<{rows}x{K + _PFPAD}xf16>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{n}xf32>
  check.return
}}
""")
drafter_cases()


def mtp_block_cases():
    """MTP_BLOCK_PREP=q8_0 (safetensors, draft/prep_weights.py): the NextN block's BF16 matrices are converted at load (g_prep_bf16_q8_0)
    and the proposals run the int8 matvecs on the copy: prep_cases() on the block's matrices whose output is the hidden width
    (eh_proj, attn_output, ffn_down: the widths gen_llm picks rows-per-workgroup for), reference = llama.cpp's Q8_0 rounding."""
    t = _pkg_llm_text()
    if not t or "@g_prep_bf16_q8_0(" not in t or not cfg.get("mtp") or (cfg.get("source") or {}).get("kind") != "safetensors":
        return
    global DT
    DT = T
    M = cfg["mtp"]["layers"][0]
    seen_mv = set()
    for sfx in ("nextn.eh_proj", "attn_output", "ffn_down"):
        nm = f"blk.{M}.{sfx}.weight"
        if nm not in T or T[nm].tensor_type.name.lower() != "bf16":
            continue
        K, n = int(T[nm].shape[0]), int(T[nm].shape[1])
        if K % 32 == 0 and n == H:
            prep_cases(nm, None, "bf16", K, n, deq(nm).astype(np.float64), None, "mb_" + sfx.replace(".", "_"), seen_mv)


mtp_block_cases()


def dflash_attention_case():
    """DFlash v1 draft attention, split-K (draft/gen_dflash.py: g_dfl_ctx_split + g_dfl_attention): three spans of
    three rows (context 701, 5 and 0 keys; 11, 16 and 4 block tokens, so 8-token chunks end mid-span) and a dead
    token, on permuted pages. Every block token attends its row's context [0, P) and the whole block. Context
    positions at or past P hold large values: a key read past the span's own context dominates the output."""
    dg = (cfg.get("drafter") or {}).get("gguf")
    if (cfg.get("drafter") or {}).get("kind") != "dflash" or not dg or not os.path.exists(dg):
        return
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft"))
    import gen_dflash
    F = gen_dflash.config(dg)
    # The split-K pair (g_dfl_ctx_split + g_dfl_attention with partials) when the package has it; otherwise the plain
    # g_dfl_attention, the kernel our packages run (until 11-19 this case returned here, so the live drafter attention
    # had no case: HRX-like retro). With drafter KV8 the context cache is the int8 arena (codes per plane, one f32 scale
    # per 64 values of a head in the scale plane) and the reference uses what the reader sees, f16(code x scale).
    split = gen_dflash.split_enabled(F)
    dkv8 = "func.def inline @g_dfl_kv8_scale_offset(" in _lib_d
    if split and dkv8 and not gen_dflash.DFL_SPLIT_W:
        return   # KV8 refuses the old split-K kernel (gen_dflash); DFL_SPLIT_W=1 reads KV8 itself
    W = F["window"] or 0   # DFlash2: sliding window over the context (HRX-like E149: no case had P > W before)
    QH, KVH, D, S = F["heads"], F["kv_heads"], F["head_dim"], gen_dflash.DFL_SPLITS
    spans = [(701, 11), (5, 16), (0, 4)] + ([(W + 552, 9)] if W else [])   # (context P, block length); the last binds the window
    t = sum(n for _, n in spans) + 1
    nb = max(48, -(-(max(P for P, _ in spans) + 64) // 16)); pool = 16 * nb * len(spans); layer = min(1, F["layers"] - 1)
    perm = rng.permutation(nb * len(spans)).astype(np.int32)
    cache = rng.standard_normal((2 * layer + 2, pool, KVH, D)).astype(np.float16)
    q = rng.standard_normal((t, QH, D)).astype(np.float32)
    bk = rng.standard_normal((t, KVH, D)).astype(np.float32); bv = rng.standard_normal((t, KVH, D)).astype(np.float32)
    meta = np.zeros(4 + 9 * len(spans), np.int32); info = np.zeros((t, 4), np.int32)
    orig = np.zeros(10 * len(spans) + nb * len(spans), np.int32)
    o = np.zeros((t, QH, D))
    for r, (P, n) in enumerate(spans):   # positions at or past a row's context hold large values (see the docstring)
        cache[2 * layer + 1, (perm[nb * r:nb * (r + 1), None] * 16 + np.arange(16)).reshape(-1)[P:]] *= 64
        if W and P > W:   # and keys below every block token's window: a reader ignoring the window is dominated by them
            cache[2 * layer + 1, (perm[nb * r:nb * (r + 1), None] * 16 + np.arange(16)).reshape(-1)[:P - W + 1]] *= 64
    if dkv8:
        SPW, HALF = D // 64, D // 2
        arena = np.zeros((2 * F["layers"] + 1, pool, KVH * D), np.int8)
        arena_neg = None
        for pl in (2 * layer, 2 * layer + 1):
            for w in range(SPW):
                dims = np.concatenate([np.arange(32 * w, 32 * w + 32), HALF + np.arange(32 * w, 32 * w + 32)])
                c_, d_ = kv8_quant(cache[pl][:, :, dims].astype(np.float32), f16_scale=False)   # (pool, KVH, 64), (pool, KVH)
                for h in range(KVH):
                    arena[pl][:, h * D + dims] = c_[:, h]
                    rec = pl * KVH * SPW * 4 + (h * SPW + w) * 4
                    arena[2 * F["layers"], :, rec:rec + 4] = d_[:, h].astype(np.float32).view(np.int8).reshape(pool, 4)
                cache[pl][:, :, dims] = (c_.astype(np.float32) * d_[..., None]).astype(np.float16)
        arena_neg = arena.copy()   # negative control: each head's two wave scales swapped (a reader indexing the wrong wave)
        for pl in (2 * layer, 2 * layer + 1):
            for h in range(KVH):
                r0 = pl * KVH * SPW * 4 + h * SPW * 4
                arena_neg[2 * F["layers"], :, r0:r0 + 4 * SPW] = np.roll(arena[2 * F["layers"], :, r0:r0 + 4 * SPW].reshape(pool, SPW, 4), 1, axis=1).reshape(pool, -1)
    cur = 0
    for r, (P, n) in enumerate(spans):
        meta[4 + 9 * r:4 + 9 * r + 5] = [n, P, 0, 0, cur]
        info[cur:cur + n] = [[r, P + j, 1, r] for j in range(n)]
        orig[10 * r + 8] = 4 * (10 * len(spans) + nb * r)   # the row's page map (byte offset into origins)
        orig[10 * len(spans) + nb * r:10 * len(spans) + nb * (r + 1)] = perm[nb * r:nb * (r + 1)]
        slots = (perm[nb * r:nb * (r + 1), None] * 16 + np.arange(16)).reshape(-1)   # the row's positions -> pool slots
        kc = cache[2 * layer, slots[:P]].astype(np.float64); vc = cache[2 * layer + 1, slots[:P]].astype(np.float64)
        for j in range(cur, cur + n):
            st = max(P + (j - cur), W - 1) - (W - 1) if W else 0   # the per-token kernel's window start (gen_dflash.py)
            for h in range(QH):
                kv = h // (QH // KVH)
                keys = np.concatenate([kc[st:, kv], bk[cur:cur + n, kv]]); vals = np.concatenate([vc[st:, kv], bv[cur:cur + n, kv]])
                sc = keys @ q[j, h] * D ** -0.5; pr = np.exp(sc - sc.max())
                o[j, h] = pr @ vals / pr.sum()
        cur += n
    info[cur] = [0, 0, 0, 0]   # a dead token: no output
    tag = "dfl_attention" if split else "dfl_attention_plain"
    cache_saved = arena.reshape(-1).view(np.int32) if dkv8 else cache.reshape(-1)
    for nm, a in [("meta", meta), ("info", info), ("orig", orig), ("q", q.reshape(t, -1)), ("bk", bk.reshape(t, -1)),
                  ("bv", bv.reshape(t, -1)), ("cache", cache_saved), ("o", o.reshape(t, -1).astype(np.float32))]:
        save(f"{tag}_{nm}", a)
    if dkv8:
        save(f"{tag}_cacheneg", arena_neg.reshape(-1).view(np.int32))
    QD, KD = QH * D, KVH * D
    T = lambda n: f"tensor<{t}x{n}xf32>"
    tys = {"meta": ty(meta), "info": ty(info), "orig": ty(orig), "q": T(QD), "bk": T(KD), "bv": T(KD),
           "cache": f"tensor<{cache_saved.size}xi32>" if dkv8 else f"tensor<{cache.size}xf16>"}
    PT, MT = f"tensor<{t * QH * S * D}xf32>", f"tensor<{t * QH * S * 2}xf32>"
    # Stale-KV pairs (see SKV_FILLS): @stale_kv_dfl_<fill>, @stale_kv_dfl_nan_negcontrol. The same inputs over caches whose
    # written slots (each row's context [0, P), keys below a window included: serving wrote them) are this case's and whose
    # every other byte is a fill: positions >= P of each row (its ragged last context page and the pages past it; the x64
    # values above were finite), the other layers' planes, and with KV8 the scale records of those slots and the scale plane's
    # unused bytes. Clean run vs the reference above, poison run == clean at atol 0; negcontrol: V of row 0's last context key NaN.
    wmask = np.zeros(pool, bool)
    for r, (P, n) in enumerate(spans):
        wmask[(perm[nb * r:nb * (r + 1), None] * 16 + np.arange(16)).reshape(-1)[:P]] = True
    neg_slot = perm[nb * 0 + (spans[0][0] - 1) // 16] * 16 + (spans[0][0] - 1) % 16
    skv = {}
    for kind, f16v, code, f32v in SKV_FILLS:
        if dkv8:
            a = np.full_like(arena, code); a[2 * F["layers"]].view(np.float32)[:] = f32v
            for pl in (2 * layer, 2 * layer + 1):
                rec = slice(pl * KVH * SPW * 4, (pl + 1) * KVH * SPW * 4)
                a[pl, wmask] = arena[pl, wmask]; a[2 * F["layers"], wmask, rec] = arena[2 * F["layers"], wmask, rec]
        else:
            a = np.full_like(cache, f16v)
            for pl in (2 * layer, 2 * layer + 1):
                a[pl, wmask] = cache[pl, wmask]
        skv[kind] = a
    skv["neg"] = skv["nan"].copy()
    if dkv8:
        rv = (2 * layer + 1) * KVH * SPW * 4
        skv["neg"][2 * F["layers"], neg_slot, rv:rv + KVH * SPW * 4] = np.full(KVH * SPW, np.nan, np.float32).view(np.int8)
    else:
        skv["neg"][2 * layer + 1, neg_slot] = np.float16(np.nan)
    for kind, a in skv.items():
        save(f"skv_d_cache_{kind}", a.reshape(-1).view(np.int32) if dkv8 else a.reshape(-1))

    def skv_run(x, fill):
        r = f'  %cache{x} = check.file.read.npy path("skv_d_cache_{fill}.npy") : {tys["cache"]}\n  %o{x} = check.generate.fill value(0.0) : {T(QD)}\n'
        if not split:
            return r + f'  kernel.launch @g_dfl_attention[%t](%t, %spans, %layer, %ctx, %pool, %meta, %info, %q, %bk, %bv, %orig, %cache{x}, %o{x}) : [index](index, index, index, index, index, {tys["meta"]}, {tys["info"]}, {T(QD)}, {T(KD)}, {T(KD)}, {tys["orig"]}, {tys["cache"]}, {T(QD)})\n'
        return r + (f"  %pacc{x} = check.generate.fill value(0.0) : {PT}\n  %pml{x} = check.generate.fill value(0.0) : {MT}\n"
                    f'  kernel.launch @g_dfl_ctx_split[%t](%t, %spans, %layer, %ctx, %pool, %meta, %info, %q, %orig, %cache{x}, %pacc{x}, %pml{x}) : [index](index, index, index, index, index, {tys["meta"]}, {tys["info"]}, {T(QD)}, {tys["orig"]}, {tys["cache"]}, {PT}, {MT})\n'
                    f'  kernel.launch @g_dfl_attention[%t](%t, %spans, %layer, %ctx, %pool, %meta, %info, %q, %bk, %bv, %orig, %cache{x}, %o{x}, %pacc{x}, %pml{x}) : [index](index, index, index, index, index, {tys["meta"]}, {tys["info"]}, {T(QD)}, {T(KD)}, {T(KD)}, {tys["orig"]}, {tys["cache"]}, {T(QD)}, {PT}, {MT})\n')

    def skv_cases():
        out_ = []
        for fill in SKV_POISON:
            out_.append(f"""check.case public @stale_kv_dfl_{fill} {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({len(spans)}) : index
  %layer = check.literal value({layer}) : index
  %ctx = check.literal value({16 * nb}) : index
  %pool = check.literal value({pool}) : index
""" + "".join(f'  %{nm} = check.file.read.npy path("{tag}_{nm}.npy") : {tt}\n' for nm, tt in tys.items() if nm != "cache") +
                f'  %eo = check.file.read.npy path("{tag}_o.npy") : {T(QD)}\n' + skv_run("C", "clean") + skv_run("P", fill) +
                f"  check.expect.close actual(%oC) expected(%eo) atol(2.0e-3) rtol(3.0e-3) nan(different) : {T(QD)}\n"
                f"  check.expect.close actual(%oP) expected(%oC) atol(0.0) rtol(0.0) nan(different) : {T(QD)}\n  check.return\n}}\n")
        return out_ + [negtwin(out_[0], ('path("skv_d_cache_nan.npy")', 'path("skv_d_cache_neg.npy")'))]
    if not split:
        for neg in ((False, True) if dkv8 else (False,)):
            cn = f"{tag}_cacheneg" if neg else f"{tag}_cache"
            cases.append(f"""check.case public @{tag}{"_negcontrol" if neg else ""} {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({len(spans)}) : index
  %layer = check.literal value({layer}) : index
  %ctx = check.literal value({16 * nb}) : index
  %pool = check.literal value({pool}) : index
""" + "".join(f'  %{nm} = check.file.read.npy path("{cn if nm == "cache" else tag + "_" + nm}.npy") : {tt}\n' for nm, tt in tys.items()) + f"""  %eo = check.file.read.npy path("{tag}_o.npy") : {T(QD)}
  %o = check.generate.fill value(0.0) : {T(QD)}
  kernel.launch @g_dfl_attention[%t](%t, %spans, %layer, %ctx, %pool, %meta, %info, %q, %bk, %bv, %orig, %cache, %o) : [index](index, index, index, index, index, {tys["meta"]}, {tys["info"]}, {T(QD)}, {T(KD)}, {T(KD)}, {tys["orig"]}, {tys["cache"]}, {T(QD)})
  check.expect.close actual(%o) expected(%eo) atol(2.0e-3) rtol(3.0e-3) nan(different) : {T(QD)}
  check.return
}}
""")
        cases.extend(skv_cases())
        return
    cases.append(f"""check.case public @{tag} {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({len(spans)}) : index
  %layer = check.literal value({layer}) : index
  %ctx = check.literal value({16 * nb}) : index
  %pool = check.literal value({pool}) : index
""" + "".join(f'  %{nm} = check.file.read.npy path("{tag}_{nm}.npy") : {tt}\n' for nm, tt in tys.items()) + f"""  %eo = check.file.read.npy path("{tag}_o.npy") : {T(QD)}
  %pacc = check.generate.fill value(0.0) : {PT}
  %pml = check.generate.fill value(0.0) : {MT}
  %o = check.generate.fill value(0.0) : {T(QD)}
  kernel.launch @g_dfl_ctx_split[%t](%t, %spans, %layer, %ctx, %pool, %meta, %info, %q, %orig, %cache, %pacc, %pml) : [index](index, index, index, index, index, {tys["meta"]}, {tys["info"]}, {T(QD)}, {tys["orig"]}, {tys["cache"]}, {PT}, {MT})
  kernel.launch @g_dfl_attention[%t](%t, %spans, %layer, %ctx, %pool, %meta, %info, %q, %bk, %bv, %orig, %cache, %o, %pacc, %pml) : [index](index, index, index, index, index, {tys["meta"]}, {tys["info"]}, {T(QD)}, {T(KD)}, {T(KD)}, {tys["orig"]}, {tys["cache"]}, {T(QD)}, {PT}, {MT})
  check.expect.close actual(%o) expected(%eo) atol(2.0e-3) rtol(3.0e-3) nan(different) : {T(QD)}
  check.return
}}
""")
    cases.extend(skv_cases())


kt_section(("g_dfl_attention", "g_dfl_ctx_split"), dflash_attention_case)
# Prefill flash attention (gen_flash2.py / gen_flash2s.py): 64 uniform tokens at the end of a 1024-key context,
# paged arena filled directly (identity page map), layer 0, causal; q scaled so attention is sharp (a kernel that
# drops part of the score sum fails). Reference in float64 from f16 Q/K/V, times sigmoid(gate) when gated.
WIN = cfg.get("sliding_window") or 0


def flash_cases(kern, D, KVH, width, scale, WIN, tag=""):
    """Cases for flash kernel KERN (head_dim D, KVH KV heads; WIDTH K or V values per arena position, more than
    KVH * D when a wider layer kind sets the stride; TAG names its files and cases)."""
    def flash_ref(q, kk, vv, pos, win=0):   # float64 reference: query p sees keys j <= p (and j > p - win)
        o = np.zeros(q.shape); j_ = np.arange(len(kk))[None, :]; p_ = np.asarray(pos)[:, None]
        hidden = (j_ > p_) | (j_ <= p_ - win) if win else j_ > p_
        for hh in range(QH):
            kv = hh // (QH // KVH); sc = q[:, hh] @ kk[:, kv].astype(np.float64).T * scale
            sc[hidden] = -1e30
            pr = np.exp(sc - sc.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True); o[:, hh] = pr @ vv[:, kv].astype(np.float64)
        return o
    gated = (lambda o, g: o * gate_mul(g)) if cfg.get("attn_gate") else (lambda o, g: o)

    def flash_case(name, sfx, t, pool, norig):
        sfx += tag
        AT = kv_arena_ty(pool) if KV8_LIVE else f"tensor<{2 * pool * width}xf16>"
        return f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %q = check.file.read.npy path("f_q{sfx}.npy") : tensor<{t}x{QD}xf32>
  %g = check.file.read.npy path("f_g{sfx}.npy") : tensor<{t}x{QD}xf32>
  %info = check.file.read.npy path("f_info{sfx}.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("f_orig{sfx}.npy") : tensor<{norig}xi32>
  %arena = check.file.read.npy path("f_arena{sfx}.npy") : {AT}
  %e = check.file.read.npy path("f_o{sfx}.npy") : tensor<{t}x{QD}xf32>
  %o = check.generate.fill value(0.0) : tensor<{t}x{QD}xf32>
{list_launch("%t", t, "%info")}  kernel.launch @{kern}[%t](%t, %layer, %sliding, %ctx, %pool, %q, %g, %info, %tiles, %orig, %arena, %o) : [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x4xi32>, tensor<{t}xi32>, tensor<{norig}xi32>, {AT}, tensor<{t}x{QD}xf32>)
  check.expect.close actual(%o) expected(%e) atol(4.0e-3) rtol(4.0e-3) nan(different) : tensor<{t}x{QD}xf32>
  check.return
}}
"""
    t, ctx = 64, 1024
    P0 = ctx - t; blocks = ctx // 16; pool = ctx
    kk = rng.standard_normal((ctx, KVH, D)).astype(np.float16); vv = rng.standard_normal((ctx, KVH, D)).astype(np.float16)
    kk_raw, vv_raw = kk, vv
    if KV8_LIVE:   # int8 slots; the references attend what the kernel reads (code x scale)
        assert width == KVH * D, "KV8: one layer kind"
        arena, _s = kv_arena(np.stack([kk, vv])); kk, vv = _s[0], _s[1]
    else:
        arena = np.zeros((2, pool, width), np.float16); arena[0, :, :KVH * D], arena[1, :, :KVH * D] = kk.reshape(ctx, -1), vv.reshape(ctx, -1)
    qq = (rng.standard_normal((t, QH, D)) * 2.5).astype(np.float32); gg = rng.standard_normal((t, QH, D)).astype(np.float32)
    orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)
    info = np.zeros((t, 4), np.int32); info[:, 1] = P0 + np.arange(t); info[:, 2] = 1
    qd = qq.astype(np.float16).astype(np.float64)
    o = gated(flash_ref(qd, kk, vv, info[:, 1]), gg)
    QD = QH * D
    ow = None
    if WIN:   # sliding layers: key j visible from position p when p - WIN < j <= p (llama.cpp LLAMA_SWA_TYPE_STANDARD)
        ow = gated(flash_ref(qd, kk, vv, info[:, 1], WIN), gg)
        save("f_ow" + tag, ow.reshape(t, QD).astype(np.float32))
    for n, a in [("f_arena", arena.reshape(-1)), ("f_q", qq.reshape(t, QD)), ("f_g", gg.reshape(t, QD)), ("f_orig", orig),
                 ("f_info", info), ("f_o", o.reshape(t, QD).astype(np.float32))]:
        save(n + tag, a)
    # Two rows in one prefill: row 1 at tokens 0-39 (positions 984-1023), row 0 (the keys above) at tokens 40-111
    # (positions 952-1023). flash2 must compute the tiles at positions 992 and 1008 of row 1 (tokens 8-39) and
    # 960-1008 of row 0 (tokens 48-111), whichever tiles share its workgroups (gen_flash2.py TS), and leave the
    # heads (tokens 0-7, 40-47: the listed fallback's) untouched.
    tm = 112; k2 = rng.standard_normal((2, ctx, KVH, D)).astype(np.float16)
    if KV8_LIVE:   # quantized from the raw values (re-quantizing code x scale could round differently)
        arena_m, _s2 = kv_arena(np.stack([np.concatenate([kk_raw, k2[0]]), np.concatenate([vv_raw, k2[1]])]))
        k2 = np.stack([_s2[0, pool:], _s2[1, pool:]])
    else:
        arena_m = np.zeros((2, 2 * pool, width), np.float16); arena_m[:, :pool] = arena; arena_m[:, pool:, :KVH * D] = k2.reshape(2, ctx, -1)
    orig_m = np.zeros(20 + 2 * blocks, np.int32); orig_m[8] = 80; orig_m[18] = 80 + 4 * blocks
    orig_m[20:] = np.arange(2 * blocks)
    row = (np.arange(tm) < 40).astype(np.int32)
    pos = np.where(row == 1, ctx - 40, ctx - tm) + np.arange(tm)
    info_m = np.zeros((tm, 4), np.int32); info_m[:, 0] = row; info_m[:, 1] = pos; info_m[:, 2] = 1
    qm = (rng.standard_normal((tm, QH, D)) * 2.5).astype(np.float32); gm = rng.standard_normal((tm, QH, D)).astype(np.float32)
    qmd = qm.astype(np.float16).astype(np.float64); om = np.zeros((tm, QH, D))
    for r, kr, vr in ((0, kk, vv), (1, k2[0], k2[1])):
        sel = row == r; om[sel] = gated(flash_ref(qmd[sel], kr, vr, pos[sel]), gm[sel])
    om[~covered_tokens(info_m)] = 0
    for n, a in [("f_arena_m", arena_m.reshape(-1)), ("f_q_m", qm.reshape(tm, QD)), ("f_g_m", gm.reshape(tm, QD)),
                 ("f_orig_m", orig_m), ("f_info_m", info_m), ("f_o_m", om.reshape(tm, QD).astype(np.float32))]:
        save(n + tag, a)
    cases.append(flash_case(f"flash_prefill_rows{tag}", "_m", tm, 2 * pool, len(orig_m)))
    cases.append(flash_case(f"flash_prefill{tag}", "", t, pool, len(orig)))
    if ow is not None:
        cases.append(cases[-1].replace(f"@flash_prefill{tag} {{", f"@flash_prefill_window{tag} {{").replace("%sliding = check.literal value(0)", "%sliding = check.literal value(1)")
                     .replace(f'path("f_o{tag}.npy")', f'path("f_ow{tag}.npy")'))


DEEP_CASES = []
if os.environ.get("FLASH_TESTS", "1") == "1" and not cfg.get("attn_sinks") and (not WIN or not cfg.get("head_dim_swa")):
    flash_cases("g_attention_flash2", D, KVH, KVH * D, D ** -0.5, WIN)
    DEEP = flash2_deep_from(cfg)
    # Epochs of several rows at chosen positions, over 3 rows' aliased 1024-key arenas (page b of a row maps to its
    # arena page b % 64, so key j of a row is that row's key j % 1024 and a position p sees key k (p - k) // 1024 + 1
    # times): the reference of a flash2 / listed fallback result at deep positions without a deep arena.
    SENT = 7.0
    ctx_a = 2 * 1024 + (max(DEEP, 1024) // 1024) * 1024; blk_a = ctx_a // 16; pool_a = 3 * 1024
    arena_a = rng.standard_normal((2, pool_a, KVH, D)).astype(np.float16)
    orig_a = np.zeros(30 + 3 * blk_a, np.int32)
    for r in range(3):
        orig_a[10 * r + 8] = 4 * (30 + r * blk_a)
        orig_a[30 + r * blk_a:30 + (r + 1) * blk_a] = r * 64 + np.arange(blk_a) % 64
    arena_a_raw = arena_a   # the raw values: a case that varies the arena quantizes its own copy (masked keys)
    if KV8_LIVE:   # int8 slots; aliased_ref below then attends what the kernels read (code x scale)
        _aa, arena_a = kv_arena(arena_a)
        save("f_arena_a", _aa)
    else:
        save("f_arena_a", arena_a.reshape(-1))
    save("f_orig_a", orig_a)

    def epoch_info(spans):
        """info rows of an epoch: SPANS = [(row, first position, tokens)]; a row of None is dead padding."""
        rows = []
        for r, p, n in spans:
            rows += [(0, 0, 0)] * n if r is None else [(r, p + i, 1) for i in range(n)]
        pad = -len(rows) % 16
        return np.array(rows + [(0, 0, 0)] * pad, np.int32).reshape(-1, 3)

    def aliased_ref(q, info, win=0):
        """float64 attention (before the gate) of every live token of INFO (q: [t, QH, D]) over the aliased arenas."""
        o = np.zeros(q.shape)
        for i in np.flatnonzero(info[:, 2]):
            r, p = info[i, 0], info[i, 1]
            kk, vv = arena_a[0, r * 1024:(r + 1) * 1024], arena_a[1, r * 1024:(r + 1) * 1024]
            k_ = np.arange(1024)
            mult = (p - k_) // 1024 + 1                       # copies of key k at positions <= p
            if win: mult = np.maximum(0, (p - k_) // 1024 + 1) - np.maximum(0, (p - win - k_) // 1024 + 1)
            for hh in range(QH):
                kv = hh // (QH // KVH); sc = kk[:, kv].astype(np.float64) @ q[i, hh] * scale_a
                w = np.exp(sc - sc.max()) * mult
                o[i, hh] = (w / w.sum()) @ vv[:, kv].astype(np.float64)
        return o
    scale_a = D ** -0.5
    AA = kv_arena_ty(pool_a); OA = f"tensor<{len(orig_a)}xi32>"

    def epoch_case(name, info3, q, g, expect, sliding=0, kerns=("g_attention_flash2",)):
        """A prefill epoch: the work lists, the flash kernels KERNS, and the output compared with EXPECT (flash-only
        rows: the sentinel / zero where the fallback's tokens are left alone)."""
        t = len(info3); QD = QH * D
        info = np.zeros((t, 4), np.int32); info[:, :3] = info3
        save(f"fa_info_{name}", info); save(f"fa_q_{name}", q.reshape(t, QD)); save(f"fa_g_{name}", g.reshape(t, QD))
        save(f"fa_e_{name}", expect.reshape(t, QD).astype(np.float32))
        OT = f"tensor<{t}x{QD}xf32>"
        launch = "".join(f"  kernel.launch @{k}[%t](%t, %layer, %sliding, %ctx, %pool, %q, %g, %info, %tiles, %orig, %arena, %o) : [index](index, "
                         f"index, i32, index, index, {OT}, {OT}, tensor<{t}x4xi32>, tensor<{t}xi32>, {OA}, {AA}, {OT})\n" for k in kerns)
        return f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %q = check.file.read.npy path("fa_q_{name}.npy") : {OT}
  %g = check.file.read.npy path("fa_g_{name}.npy") : {OT}
  %info = check.file.read.npy path("fa_info_{name}.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
  %e = check.file.read.npy path("fa_e_{name}.npy") : {OT}
  %o = check.generate.fill value({SENT}) : {OT}
{list_launch("%t", t, "%info")}{launch}  check.expect.close actual(%o) expected(%e) atol(4.0e-3) rtol(4.0e-3) nan(different) : {OT}
  check.return
}}
"""
    if DEEP:   # depth dispatch (gen_flash2.py): which kernel computes which tile, and that the pair is exact
        # Three rows in one prefill, positions chosen so the 16-token tiles (position // 16 = tile number T) are:
        # row 1: an 8-token head, tiles D0 .. D0 + 3 (two deep pairs, D0 = DEEP / 16 + 64), a 5-token tail;
        # row 2: a 3-token head, T0 - 2 .. T0 + 2 (T0 = DEEP / 16: the pair below it is one-tile, T0 / T0 + 1 deep,
        #   T0 + 2 alone with a 5-token tail);
        # row 0: tiles T0 + 65 (alone: its partner T0 + 64 is not in the span), T0 + 66, T0 + 67 (deep);
        # plus dead padding. The deep and one-tile kernels each write only their own pairs.
        T0 = DEEP // 16; assert T0 % 2 == 0
        spans = [(1, 16 * (T0 + 64) - 8, 8 + 64 + 5), (2, 16 * (T0 - 2) - 3, 3 + 80 + 5), (0, 16 * (T0 + 65), 48), (None, 0, 11)]
        info_d = epoch_info(spans)
        qd_ = (rng.standard_normal((len(info_d), QH, D)) * 2.5).astype(np.float32); gd_ = rng.standard_normal(qd_.shape).astype(np.float32)
        o_d = aliased_ref(qd_.astype(np.float16).astype(np.float64), info_d)
        if cfg.get("attn_gate"):
            o_d = o_d * gate_mul(gd_)
        starts = set(tile_starts(info_d)); deep_tok = np.zeros(len(info_d), bool); one_tok = np.zeros(len(info_d), bool)
        for s in starts:
            p = info_d[s, 1]; odd = (p // 16) % 2; partner = s - 16 if odd else s + 16
            pair = partner in starts and info_d[partner, 0] == info_d[s, 0] and info_d[partner, 1] == p + (-16 if odd else 16)
            (deep_tok if pair and p - 16 * odd >= DEEP else one_tok)[s:s + 16] = True
        assert deep_tok.sum() == 16 * 4 + 16 * 2 + 16 * 2 and one_tok.sum() == 16 * 3 + 16 * 1, (deep_tok.sum(), one_tok.sum())
        for name, kerns, mask in (("both", ("g_attention_flash2", "g_attention_flash2_deep"), deep_tok | one_tok),
                                  ("one", ("g_attention_flash2",), one_tok), ("deep", ("g_attention_flash2_deep",), deep_tok)):
            DEEP_CASES.append(epoch_case(f"flash_prefill_deep_{name}", info_d, qd_, gd_, np.where(mask[:, None, None], o_d, SENT), 0, kerns))

    # Batch invariance: one span (X, row 0) attended alone and packed at other offsets of an epoch between other rows'
    # spans must give bit-identical outputs through the prefill path's choice of kernel per token (work lists, then
    # flash2 over the split-K result of every token, as the listed fallback leaves the tokens flash2 does not take;
    # loom-test cannot dispatch the listed kernels from a tensor count). X's positions start at 5 mod 16, and at the
    # deep boundary when there is one.
    COPY_ROWS = """
// Test helper: dst[r] = src[skip + r] for r < rows (F32 rows of `width`).
kernel.def export("test_copy_rows") @test_copy_rows(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %width_arg: index, %skip_arg: index, %src_rows_arg: index, %src: buffer, %dst: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 1, 1048576)] : index
  %src_rows = index.assume %src_rows_arg [range(%src_rows_arg, 1, 8192)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lane = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %src_view = buffer.view %src[%zero] : buffer -> view<[%src_rows]x[%width]xf32>
  %dst_view = buffer.view %dst[%zero] : buffer -> view<[%rows]x[%width]xf32>
  %skip = index.assume %skip_arg [range(%skip_arg, 0, 8191)] : index
  %src_row_value = index.add %skip, %row : index
  %src_row = index.assume %src_row_value [range(%src_row_value, 0, 8191), lt(%src_row_value, %src_rows)] : index
  scf.for %c = [%lane to %width step %c256] {
    %col = index.assume %c [lt(%c, %width)] : index
    %v = view.load %src_view[%src_row, %col] : view<[%src_rows]x[%width]xf32> -> f32
    view.store %v, %dst_view[%row, %col] : f32, view<[%rows]x[%width]xf32>
  }
  kernel.return
}
"""

    def invariance_case(sliding, start=5, neg=False):   # start: X's first position mod 16, or 'zero' (a prompt's own start)
        # neg (@..._negcontrol): two packings, and in the second one Q value of X's token 50 (a whole flash tile's) moved by 4.0,
        # so that token's output differs and the atol-0 comparison must FAIL. Recurrence it guards: a blind invariance
        # comparison (test_copy_rows copying rows both epochs leave equal, e.g. padding or an unwritten buffer, or a
        # comparison of a buffer with itself) passes whatever the kernels do. Own generator and files: the real cases'
        # inputs do not move.
        r_ = np.random.default_rng(3609) if neg else rng; sx = "n" if neg else ""
        n, QD = 100, QH * D
        p0 = 0 if start == 'zero' else (DEEP - 64 if DEEP else 896) + start
        x_q = (r_.standard_normal((n, QH, D)) * 2.5).astype(np.float32); x_g = r_.standard_normal((n, QH, D)).astype(np.float32)
        packings = [(0, 0), (7, 14), (19, 1), (80, 0), (37, 21)][:2 if neg else 5]   # tokens of other rows before / after X
        text, ref, t_0 = "", None, None
        for k, (a, b) in enumerate(packings):
            info3 = epoch_info([(1, 333, a), (0, p0, n), (2, 5 + 16 * a, b)]); t = len(info3)
            info = np.zeros((t, 4), np.int32); info[:, :3] = info3
            q = (r_.standard_normal((t, QH, D)) * 2.5).astype(np.float32); g = r_.standard_normal((t, QH, D)).astype(np.float32)
            q[a:a + n], g[a:a + n] = x_q, x_g
            if neg and k == 1:
                q[a + 50, 0, 0] += 4.0
            if k == 0:
                ref = aliased_ref(q.astype(np.float16).astype(np.float64), info, WIN if sliding else 0)[:n]
                ref = ref * gate_mul(x_g) if cfg.get("attn_gate") else ref
                save(f"fi_ref{sliding}_{start}{sx}", ref.reshape(n, QD).astype(np.float32))
            for nm, arr in (("info", info), ("q", q.reshape(t, QD)), ("g", g.reshape(t, QD))):
                save(f"fi_{nm}{sliding}_{start}{sx}_{k}", arr)
            OT = f"tensor<{t}x{QD}xf32>"; IT = f"tensor<{t}x4xi32>"; XT = f"tensor<{n}x{QD}xf32>"; PT = f"tensor<{t * QH * 64 * D}xf32>"; MT = f"tensor<{t * QH * 64 * 2}xf32>"
            text += f"""  %t{k} = check.literal value({t}) : index
  %skip{k} = check.literal value({a}) : index
  %q{k} = check.file.read.npy path("fi_q{sliding}_{start}{sx}_{k}.npy") : {OT}
  %g{k} = check.file.read.npy path("fi_g{sliding}_{start}{sx}_{k}.npy") : {OT}
  %info{k} = check.file.read.npy path("fi_info{sliding}_{start}{sx}_{k}.npy") : {IT}
  %o{k} = check.generate.fill value(0.0) : {OT}
  %pacc{k} = check.generate.fill value(0.0) : {PT}
  %pml{k} = check.generate.fill value(0.0) : {MT}
  %x{k} = check.generate.fill value(0.0) : {XT}
  kernel.launch @g_attention_split[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %info{k}, %orig, %arena, %pacc{k}, %pml{k}) : [index](index, index, i32, index, index, {OT}, {IT}, {OA}, {AA}, {PT}, {MT})
  kernel.launch @g_attention_combine[%t{k}](%t{k}, %sliding, %info{k}, %pacc{k}, %pml{k}, %g{k}, %o{k}) : [index](index, i32, {IT}, {PT}, {MT}, {OT}, {OT})
{list_launch(f"%t{k}", t, f"%info{k}", k)}  kernel.launch @g_attention_flash2[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %g{k}, %info{k}, %tiles{k}, %orig, %arena, %o{k}) : [index](index, index, i32, index, index, {OT}, {OT}, {IT}, tensor<{t}xi32>, {OA}, {AA}, {OT})
  kernel.launch @test_copy_rows[%nx](%nx, %wd, %skip{k}, %t{k}, %o{k}, %x{k}) : [index](index, index, index, index, {OT}, {XT})
"""
            if k:
                text += f"  check.expect.close actual(%x{k}) expected(%x0) atol(0.0) rtol(0.0) nan(different) : {XT}\n"
        XT = f"tensor<{n}x{QD}xf32>"
        check = f"  %ref = check.file.read.npy path(\"fi_ref{sliding}_{start}{sx}.npy\") : {XT}\n  check.expect.close actual(%x0) expected(%ref) atol(4.0e-3) rtol(4.0e-3) nan(different) : {XT}\n" if not sliding else ""
        return f"""check.case public @flash_batch_invariant{'_window' if sliding else ''}_s{start}{'_negcontrol' if neg else ''} {{
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %nx = check.literal value({n}) : index
  %wd = check.literal value({QD}) : index
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
{text}{check}  check.return
}}
"""
    def order_case(sliding, neg=False):
        """Three prompts of unequal length, each from position 0 (rows 0-2), packed in every order: each prompt's output
        must be the same in all six epochs (the situation of concurrent requests in one prefill epoch).
        NEG (@..._negcontrol): the first two orders only, and in the second one Q value of prompt 0's token 40 (a whole flash
        tile's) moved by 4.0: that row differs and the atol-0 comparison must FAIL. Recurrence it guards: a blind comparison
        (rows copied from offsets both epochs leave equal, or a buffer compared with itself) that passes whatever the kernels do."""
        r_ = np.random.default_rng(3658) if neg else rng; sx = "n" if neg else ""
        lens, QD = (156, 190, 287), QH * D
        qs = [(r_.standard_normal((n, QH, D)) * 2.5).astype(np.float32) for n in lens]
        gs = [r_.standard_normal((n, QH, D)).astype(np.float32) for n in lens]
        import itertools
        text = ""
        for k, order in enumerate(list(itertools.permutations(range(3)))[:2 if neg else 6]):
            info3 = epoch_info([(i, 0, lens[i]) for i in order]); t = len(info3)
            info = np.zeros((t, 4), np.int32); info[:, :3] = info3
            q = (r_.standard_normal((t, QH, D)) * 2.5).astype(np.float32); g = r_.standard_normal((t, QH, D)).astype(np.float32)
            at, off = {}, 0
            for i in order:
                at[i] = off; q[off:off + lens[i]], g[off:off + lens[i]] = qs[i], gs[i]; off += lens[i]
            if neg and k == 1:
                q[at[0] + 40, 0, 0] += 4.0
            for nm, arr in (("info", info), ("q", q.reshape(t, QD)), ("g", g.reshape(t, QD))):
                save(f"fo_{nm}{sliding}{sx}_{k}", arr)
            OT = f"tensor<{t}x{QD}xf32>"; IT = f"tensor<{t}x4xi32>"; PT = f"tensor<{t * QH * 64 * D}xf32>"; MT = f"tensor<{t * QH * 64 * 2}xf32>"
            text += f"""  %t{k} = check.literal value({t}) : index
  %q{k} = check.file.read.npy path("fo_q{sliding}{sx}_{k}.npy") : {OT}
  %g{k} = check.file.read.npy path("fo_g{sliding}{sx}_{k}.npy") : {OT}
  %info{k} = check.file.read.npy path("fo_info{sliding}{sx}_{k}.npy") : {IT}
  %o{k} = check.generate.fill value(0.0) : {OT}
  %pacc{k} = check.generate.fill value(0.0) : {PT}
  %pml{k} = check.generate.fill value(0.0) : {MT}
  kernel.launch @g_attention_split[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %info{k}, %orig, %arena, %pacc{k}, %pml{k}) : [index](index, index, i32, index, index, {OT}, {IT}, {OA}, {AA}, {PT}, {MT})
  kernel.launch @g_attention_combine[%t{k}](%t{k}, %sliding, %info{k}, %pacc{k}, %pml{k}, %g{k}, %o{k}) : [index](index, i32, {IT}, {PT}, {MT}, {OT}, {OT})
{list_launch(f"%t{k}", t, f"%info{k}", k)}  kernel.launch @g_attention_flash2[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %g{k}, %info{k}, %tiles{k}, %orig, %arena, %o{k}) : [index](index, index, i32, index, index, {OT}, {OT}, {IT}, tensor<{t}xi32>, {OA}, {AA}, {OT})
"""
            for i in range(3):
                XT = f"tensor<{lens[i]}x{QD}xf32>"
                text += f"""  %skip{k}_{i} = check.literal value({at[i]}) : index
  %x{k}_{i} = check.generate.fill value(0.0) : {XT}
  kernel.launch @test_copy_rows[%nx{i}](%nx{i}, %wd, %skip{k}_{i}, %t{k}, %o{k}, %x{k}_{i}) : [index](index, index, index, index, {OT}, {XT})
"""
                if k:
                    text += f"  check.expect.close actual(%x{k}_{i}) expected(%x0_{i}) atol(0.0) rtol(0.0) nan(different) : {XT}\n"
        return f"""check.case public @flash_batch_invariant_order{'_window' if sliding else ''}{'_negcontrol' if neg else ''} {{
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %wd = check.literal value({QD}) : index
  %nx0 = check.literal value({lens[0]}) : index
  %nx1 = check.literal value({lens[1]}) : index
  %nx2 = check.literal value({lens[2]}) : index
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
{text}  check.return
}}
"""
    cases.append(COPY_ROWS)
    # Which runs reach the flash kernels: a 100-token run at an unaligned position (partial head and tail blocks), a 9-token
    # run (the shortest that qualifies) and an 8-token one (a verify span at most: stays on the split-K fallback), over
    # padding. The flash and partial kernels fill exactly the tokens of runs of 9 or more.
    info_r = epoch_info([(1, 301, 100), (2, 77, 8), (0, 1013, 9), (2, 400, 8), (None, 0, 11)])
    q_r = (rng.standard_normal((len(info_r), QH, D)) * 2.5).astype(np.float32); g_r = rng.standard_normal(q_r.shape).astype(np.float32)
    o_r = aliased_ref(q_r.astype(np.float16).astype(np.float64), info_r)
    if cfg.get("attn_gate"):
        o_r = o_r * gate_mul(g_r)
    info_r4 = np.zeros((len(info_r), 4), np.int32); info_r4[:, :3] = info_r
    cases.append(epoch_case("flash_prefill_runs", info_r, q_r, g_r, np.where(flash_covered(info_r4)[:, None, None], o_r, SENT), 0,
                            ("g_attention_flash2", "g_attention_flash2_partial")))
    def cut_case(sliding, cut, neg=False):
        """One prompt (row 1, positions 0..n-1) attended in one epoch, and as two epochs cut at position CUT (the scheduler cuts
        a prefill wherever its budget ends): every token's result is bit-identical. A cut leaves partial 16-token tiles,
        which the partial kernel computes with the bits of the whole tile (a run of 9 or more tokens is cut-invariant).
        NEG (@..._negcontrol): in the first cut epoch one Q value of token 20 (a whole flash tile's) moved by 4.0: that row
        differs from the one epoch's and the atol-0 comparison must FAIL. Recurrence it guards: a blind cut comparison (rows
        copied from offsets both sides leave equal, e.g. the cut epoch's padding, or the 1.0 / 0.0 fills compared unwritten)."""
        r_ = np.random.default_rng(3684) if neg else rng; sx = "n" if neg else ""
        n, QD = 100, QH * D
        x_q = (r_.standard_normal((n, QH, D)) * 2.5).astype(np.float32); x_g = r_.standard_normal((n, QH, D)).astype(np.float32)
        text = ""
        for k, (lo, hi) in enumerate(((0, n), (0, cut), (cut, n))):
            info3 = epoch_info([(1, lo, hi - lo)]); t = len(info3)
            info = np.zeros((t, 4), np.int32); info[:, :3] = info3
            q = np.zeros((t, QH, D), np.float32); g = np.zeros((t, QH, D), np.float32)
            q[:hi - lo], g[:hi - lo] = x_q[lo:hi], x_g[lo:hi]
            if neg and k == 1:
                q[20, 0, 0] += 4.0
            for nm, arr in (("info", info), ("q", q.reshape(t, QD)), ("g", g.reshape(t, QD))):
                save(f"fc_{nm}{sliding}_{cut}{sx}_{k}", arr)
            OT = f"tensor<{t}x{QD}xf32>"; IT = f"tensor<{t}x4xi32>"; PT = f"tensor<{t * QH * 64 * D}xf32>"; MT = f"tensor<{t * QH * 64 * 2}xf32>"
            text += f"""  %t{k} = check.literal value({t}) : index
  %q{k} = check.file.read.npy path("fc_q{sliding}_{cut}{sx}_{k}.npy") : {OT}
  %g{k} = check.file.read.npy path("fc_g{sliding}_{cut}{sx}_{k}.npy") : {OT}
  %info{k} = check.file.read.npy path("fc_info{sliding}_{cut}{sx}_{k}.npy") : {IT}
  %o{k} = check.generate.fill value(0.0) : {OT}
  %pacc{k} = check.generate.fill value(0.0) : {PT}
  %pml{k} = check.generate.fill value(0.0) : {MT}
  kernel.launch @g_attention_split[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %info{k}, %orig, %arena, %pacc{k}, %pml{k}) : [index](index, index, i32, index, index, {OT}, {IT}, {OA}, {AA}, {PT}, {MT})
  kernel.launch @g_attention_combine[%t{k}](%t{k}, %sliding, %info{k}, %pacc{k}, %pml{k}, %g{k}, %o{k}) : [index](index, i32, {IT}, {PT}, {MT}, {OT}, {OT})
{list_launch(f"%t{k}", t, f"%info{k}", k)}  kernel.launch @g_attention_flash2[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %g{k}, %info{k}, %tiles{k}, %orig, %arena, %o{k}) : [index](index, index, i32, index, index, {OT}, {OT}, {IT}, tensor<{t}xi32>, {OA}, {AA}, {OT})
"""
        for nm, k, skip, rows in (("a", 1, 0, cut), ("b", 2, 0, n - cut)):   # the cut epochs' rows against the one epoch's
            XT = f"tensor<{rows}x{QD}xf32>"; OT0 = f"tensor<{len(epoch_info([(1, 0, n)]))}x{QD}xf32>"
            OTk = f"tensor<{len(epoch_info([(1, 0, cut if k == 1 else n - cut)]))}x{QD}xf32>"
            text += f"""  %nx{nm} = check.literal value({rows}) : index
  %skip0{nm} = check.literal value({0 if nm == 'a' else cut}) : index
  %skipk{nm} = check.literal value(0) : index
  %xf{nm} = check.generate.fill value(0.0) : {XT}
  %xc{nm} = check.generate.fill value(1.0) : {XT}
  kernel.launch @test_copy_rows[%nx{nm}](%nx{nm}, %wd, %skip0{nm}, %t0, %o0, %xf{nm}) : [index](index, index, index, index, {OT0}, {XT})
  kernel.launch @test_copy_rows[%nx{nm}](%nx{nm}, %wd, %skipk{nm}, %t{k}, %o{k}, %xc{nm}) : [index](index, index, index, index, {OTk}, {XT})
  check.expect.close actual(%xc{nm}) expected(%xf{nm}) atol(0.0) rtol(0.0) nan(different) : {XT}
"""
        return f"""check.case public @flash_cut_invariant{'_window' if sliding else ''}_c{cut}{'_negcontrol' if neg else ''} {{
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %wd = check.literal value({QD}) : index
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
{text}  check.return
}}
"""
    def masked_case(p0, n, tag, compare=None, diff_from=None):
        """One run (row 1, positions p0..p0+n-1) attended over two arenas that differ only in row 1's keys and values past its
        last position (finite values): the outputs are bit-identical, so what a partial tile reads past the run (stale memory,
        or the real keys of a later token that a whole tile of the uncut run reads) never reaches the result."""
        QD = QH * D
        last = 1024 + (diff_from if diff_from is not None else p0 + n)   # row 1's first arena slot that differs
        ab = arena_a_raw.copy(); ab[:, last:2 * 1024] = (rng.standard_normal(ab[:, last:2 * 1024].shape) * 3).astype(np.float16)
        save(f"f_arena_m{tag}", kv_arena(ab)[0] if KV8_LIVE else ab.reshape(-1))
        info3 = epoch_info([(1, p0, n)]); t = len(info3)
        cmp_n = compare or n   # rows compared: the first CMP_N tokens
        info = np.zeros((t, 4), np.int32); info[:, :3] = info3
        q = np.zeros((t, QH, D), np.float32); g = np.zeros((t, QH, D), np.float32)
        q[:n] = (rng.standard_normal((n, QH, D)) * 2.5).astype(np.float32); g[:n] = rng.standard_normal((n, QH, D)).astype(np.float32)
        for nm, arr in (("info", info), ("q", q.reshape(t, QD)), ("g", g.reshape(t, QD))):
            save(f"fm_{nm}_{tag}", arr)
        OT = f"tensor<{t}x{QD}xf32>"; IT = f"tensor<{t}x4xi32>"; PT = f"tensor<{t * QH * 64 * D}xf32>"; MT = f"tensor<{t * QH * 64 * 2}xf32>"; XT = f"tensor<{cmp_n}x{QD}xf32>"
        text = ""
        for k in (0, 1):
            text += f"""  %q{k} = check.file.read.npy path("fm_q_{tag}.npy") : {OT}
  %g{k} = check.file.read.npy path("fm_g_{tag}.npy") : {OT}
  %info{k} = check.file.read.npy path("fm_info_{tag}.npy") : {IT}
  %arena{k} = check.file.read.npy path("{'f_arena_a' if k == 0 else 'f_arena_m' + tag}.npy") : {AA}
  %o{k} = check.generate.fill value(0.0) : {OT}
  %pacc{k} = check.generate.fill value(0.0) : {PT}
  %pml{k} = check.generate.fill value(0.0) : {MT}
  %x{k} = check.generate.fill value({k}.0) : {XT}
  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q{k}, %info{k}, %orig, %arena{k}, %pacc{k}, %pml{k}) : [index](index, index, i32, index, index, {OT}, {IT}, {OA}, {AA}, {PT}, {MT})
  kernel.launch @g_attention_combine[%t](%t, %sliding, %info{k}, %pacc{k}, %pml{k}, %g{k}, %o{k}) : [index](index, i32, {IT}, {PT}, {MT}, {OT}, {OT})
{list_launch("%t", t, f"%info{k}", k)}  kernel.launch @g_attention_flash2[%t](%t, %layer, %sliding, %ctx, %pool, %q{k}, %g{k}, %info{k}, %tiles{k}, %orig, %arena{k}, %o{k}) : [index](index, index, i32, index, index, {OT}, {OT}, {IT}, tensor<{t}xi32>, {OA}, {AA}, {OT})
  kernel.launch @test_copy_rows[%nx](%nx, %wd, %skip, %t, %o{k}, %x{k}) : [index](index, index, index, index, {OT}, {XT})
"""
        return f"""check.case public @flash_masked_keys_{tag} {{
  %t = check.literal value({t}) : index
  %nx = check.literal value({cmp_n}) : index
  %skip = check.literal value(0) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %wd = check.literal value({QD}) : index
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
{text}  check.expect.close actual(%x1) expected(%x0) atol(0.0) rtol(0.0) nan(different) : {XT}
  check.return
}}
"""
    cases += [masked_case(301, 100, "p301"), masked_case(0, 53, "p0"), masked_case(40, 47, "p40"),
              # inside a whole tile: token 304 (the tile's first) must not see the V of tokens 305-335
              masked_case(304, 32, "whole", compare=1, diff_from=305)]
    cases += [cut_case(s, c) for s in ((0, 1) if WIN else (0,)) for c in (53, 48, 75)]   # cuts inside a tile / on a tile boundary / in a later tile
    cases.append(cut_case(0, 53, neg=True))
    # Keys past a run's last position are not written yet: stale memory, possibly NaN. A partial tail tile must not let them
    # reach the output (0 * NaN): the run (row 1, positions 301-400) ends one token into a block, over an arena whose row-1
    # keys and values past position 400 are NaN.
    if KV8_LIVE:   # int8 codes hold no NaN: the stale slots get NaN scales (and +127 codes), as strict a poison
        _sn = kv_arena(arena_a_raw)[0].view(np.int8).reshape(SP8 + 1, pool_a, POS8).copy()
        _sn[:2, 1024 + 401:2 * 1024] = 127
        _sp = _sn[SP8].reshape(-1)   # page-local scale records (E80) of the stale slots, K and V planes
        for _slot in range(1024 + 401, 2 * 1024):
            for _pl in (0, 1):
                _at = kv8_scale_at(_pl, _slot)
                _sp[_at:_at + KVH * 4] = np.full((KVH,), np.nan, np.float32).view(np.int8)
        save("f_arena_nan", _sn.reshape(-1).view(np.int32))
    else:
        arena_nan = arena_a.copy(); arena_nan[:, 1024 + 401:2 * 1024] = np.nan
        save("f_arena_nan", arena_nan.reshape(-1))
    info_n = epoch_info([(1, 301, 100), (None, 0, 12)])
    q_n = (rng.standard_normal((len(info_n), QH, D)) * 2.5).astype(np.float32); g_n = rng.standard_normal(q_n.shape).astype(np.float32)
    # Dead padding tokens' Q rows are NaN: in serving they hold stale workspace bits, and the run's tail block computes them
    # as dead columns. Live outputs must not depend on them (HRX-like E123: a V-dequant pin on `oeq S, S` zeroed a live key's
    # V when its lane's S came from a NaN dead column; spec gate FAIL on a sampled image request).
    q_n[info_n[:, 2] == 0] = np.nan
    o_n = aliased_ref(q_n.astype(np.float16).astype(np.float64), info_n)
    if cfg.get("attn_gate"):
        o_n = o_n * gate_mul(g_n)
    cases.append(epoch_case("flash_prefill_stale", info_n, q_n, g_n, np.where((np.arange(len(info_n)) < 100)[:, None, None], o_n, SENT), 0,
                            ("g_attention_flash2", "g_attention_flash2_partial")).replace("f_arena_a.npy", "f_arena_nan.npy"))
    cases += [invariance_case(s, st) for s in ((0, 1) if WIN else (0,)) for st in (5, 0, 'zero')]
    cases += [order_case(s) for s in ((0, 1) if WIN else (0,))]
    cases += [invariance_case(0, 5, neg=True), order_case(0, neg=True)]
    # F16O_O (HRX-like E375, kit f16o_o.py): the f16-output flash kernels (whole and partial tiles) against the live chain, the f32
    # kernels then g_row_scale_f16_live_lv over every row, bit for bit. One epoch whose live tokens are all the flash kernels'
    # (a 100-token run with partial head and tail blocks, a 9-token run, three aligned whole tiles) plus padding: the dead rows
    # are no kernel's (f16 rows untouched, 0); the scales are the GDN producer's (f16oo_*_gdn_norm_gate). @flash_prefill_f16oo_eq:
    # |o| <= max|V| < 2^13. @flash_prefill_f16oo_big: V ~ 1.5 x 2^15 and gate 30, every live row's max in [2^15, 2^16): the live
    # chain's scales are 2^-2 there; @flash_prefill_f16oo_big_negcontrol: its f16 rows differ from F16O's (not rescaled).
    if not KS and 'export("g_attention_flash2_f16o")' in (_pkg_llm_text() or ""):
        _oi3 = epoch_info([(1, 301, 100), (0, 1013, 9), (2, 64, 48), (None, 0, 11)]); _ot = len(_oi3); _oqd = QH * D
        _oinfo = np.zeros((_ot, 4), np.int32); _oinfo[:, :3] = _oi3
        assert (flash_covered(_oinfo) == (_oinfo[:, 2] != 0)).all(), "f16oo flash: a live token outside the flash kernels"
        _orng = np.random.default_rng(377)
        _oq = (_orng.standard_normal((_ot, _oqd)) * 2.5).astype(np.float32); _og = _orng.standard_normal((_ot, _oqd)).astype(np.float32)
        assert np.abs(arena_a_raw[1].astype(np.float32)).max() < 2.0 ** 13, "f16oo flash eq: V not below the exact condition"
        _ab = arena_a_raw.copy(); _ab[1] = (1.5 * 2 ** 15 * (1 + 0.01 * _orng.standard_normal(_ab[1].shape))).astype(np.float16)
        save("foo_arena_big", kv_arena(_ab)[0] if KV8_LIVE else _ab.reshape(-1))
        _osb = np.zeros((_ot, 2), np.float32); _osb[_oinfo[:, 2] != 0] = (2.0 ** -2, 2.0 ** 2)
        for _n, _a in (("foo_info", _oinfo), ("foo_q", _oq), ("foo_g", _og), ("foo_gb", np.full_like(_og, 30.0)), ("foo_sbig", _osb)):
            save(_n, _a)
        _OT, _HT, _IT = f"tensor<{_ot}x{_oqd}xf32>", f"tensor<{_ot}x{_oqd + _PFPAD}xf16>", f"tensor<{_ot}x4xi32>"
        for _case, _arn, _gn in (("eq", "f_arena_a", "foo_g"), ("big", "foo_arena_big", "foo_gb"), ("big_negcontrol", "foo_arena_big", "foo_gb")):
            _fl = lambda k, sfx, out, oty: (f"  kernel.launch @{k}[%t](%t, %layer, %sliding, %ctx, %pool, %q, %g, %info, %tiles{sfx}, %orig, %arena, {out}) : "
                                            f"[index](index, index, i32, index, index, {_OT}, {_OT}, {_IT}, tensor<{_ot}xi32>, {OA}, {AA}, {oty})\n")
            _tail = (f'  %esa = check.file.read.npy path("foo_sbig.npy") : tensor<{_ot}x2xf32>\n  check.expect.equal actual(%sa) expected(%esa) : tensor<{_ot}x2xf32>\n'
                     if _case == "big" else f"  check.expect.equal actual(%hb) expected(%ha) : {_HT}\n")
            cases.append(f"""check.case public @flash_prefill_f16oo_{_case} {{
  %t = check.literal value({_ot}) : index
  %n = check.literal value({_oqd}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %q = check.file.read.npy path("foo_q.npy") : {_OT}
  %g = check.file.read.npy path("{_gn}.npy") : {_OT}
  %info = check.file.read.npy path("foo_info.npy") : {_IT}
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("{_arn}.npy") : {AA}
  %o = check.generate.fill value(0.0) : {_OT}
  %ha = check.generate.fill value(0.0) : {_HT}
  %hb = check.generate.fill value(0.0) : {_HT}
  %sa = check.generate.fill value(7.0) : tensor<{_ot}x2xf32>
{list_launch("%t", _ot, "%info", "a")}{_fl("g_attention_flash2", "a", "%o", _OT)}{_fl("g_attention_flash2_partial", "a", "%o", _OT)}  kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %n, %o, %sa, %ha) : [index](index, {_IT}, index, {_OT}, tensor<{_ot}x2xf32>, {_HT})
{list_launch("%t", _ot, "%info", "b")}{_fl("g_attention_flash2_f16o", "b", "%hb", _HT)}{_fl("g_attention_flash2_partial_f16o", "b", "%hb", _HT)}{_tail}  check.return
}}
""")
    # Stale-KV pairs (see SKV_FILLS), prefill. @stale_kv_flash_<fill>: the prefill path as served (work lists, g_attention_split +
    # combine for every token, then g_attention_flash2, the partial kernel and the deep one added below) on one epoch: row 1 at
    # positions 301-400 (a 3-token head and a 1-token tail for the partial kernel, six whole tiles with their causal diagonal;
    # 400 is the first slot of its page: the ragged rest of the page and the pages past it unwritten), row 2 at 77-84 (8 tokens,
    # the split-K fallback's) and 11 dead padding tokens. Written: rows 1 and 2 up to their last positions (f_arena_a's values);
    # unwritten: the rest of their pages and all of row 0's. The live rows (0-107) vs numpy on the clean run, poison == clean at
    # atol 0. @stale_kv_flash_f16o_<fill> (F16O_O packages): g_attention_flash2_f16o + its partial kernel on row 1's run alone,
    # the f16 rows. Negcontrols: V of row 1's position 350 NaN (read by tokens 350-400). Own generator: other inputs do not move.
    _skr = np.random.default_rng(4312)
    _skw = np.zeros(pool_a, bool); _skw[1024:1024 + 401] = True; _skw[2048:2048 + 85] = True
    _ska, _ = skv_arenas(arena_a_raw, _skw, 1024 + 350)
    for _k, _a in _ska.items():
        save(f"skv_f_arena_{_k}", _a)
    _ski = np.zeros((len(epoch_info([(1, 301, 100), (2, 77, 8), (None, 0, 11)])), 4), np.int32)
    _ski[:, :3] = epoch_info([(1, 301, 100), (2, 77, 8), (None, 0, 11)]); _skt, _skn, _skd = len(_ski), 108, QH * D
    _skq = np.zeros((_skt, QH, D), np.float32); _skg = np.zeros((_skt, QH, D), np.float32)
    _skq[:_skn] = (_skr.standard_normal((_skn, QH, D)) * 2.5).astype(np.float32); _skg[:_skn] = _skr.standard_normal((_skn, QH, D)).astype(np.float32)
    _skref = aliased_ref(_skq.astype(np.float16).astype(np.float64), _ski)[:_skn]   # the live tokens see only written keys
    _skref = _skref * gate_mul(_skg[:_skn]) if cfg.get("attn_gate") else _skref
    for _n, _a in (("info", _ski), ("q", _skq.reshape(_skt, -1)), ("g", _skg.reshape(_skt, -1)), ("ref", _skref.reshape(_skn, -1).astype(np.float32))):
        save(f"skv_f_{_n}", _a)
    _skOT, _skIT, _skXT = f"tensor<{_skt}x{_skd}xf32>", f"tensor<{_skt}x4xi32>", f"tensor<{_skn}x{_skd}xf32>"
    _skPT, _skMT = f"tensor<{_skt * QH * 64 * D}xf32>", f"tensor<{_skt * QH * 64 * 2}xf32>"

    def _skv_run(x, fill, ofill):
        return (f'  %arena{x} = check.file.read.npy path("skv_f_arena_{fill}.npy") : {AA}\n'
                f"  %o{x} = check.generate.fill value({ofill}) : {_skOT}\n  %pacc{x} = check.generate.fill value(0.0) : {_skPT}\n"
                f"  %pml{x} = check.generate.fill value(0.0) : {_skMT}\n  %x{x} = check.generate.fill value({ofill}) : {_skXT}\n"
                f"  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena{x}, %pacc{x}, %pml{x}) : [index](index, index, i32, index, index, {_skOT}, {_skIT}, {OA}, {AA}, {_skPT}, {_skMT})\n"
                f"  kernel.launch @g_attention_combine[%t](%t, %sliding, %info, %pacc{x}, %pml{x}, %g, %o{x}) : [index](index, i32, {_skIT}, {_skPT}, {_skMT}, {_skOT}, {_skOT})\n"
                f"{list_launch('%t', _skt, '%info', x)}  kernel.launch @g_attention_flash2[%t](%t, %layer, %sliding, %ctx, %pool, %q, %g, %info, %tiles{x}, %orig, %arena{x}, %o{x}) : [index](index, index, i32, index, index, {_skOT}, {_skOT}, {_skIT}, tensor<{_skt}xi32>, {OA}, {AA}, {_skOT})\n"
                f"  kernel.launch @test_copy_rows[%nx](%nx, %wd, %skip, %t, %o{x}, %x{x}) : [index](index, index, index, index, {_skOT}, {_skXT})\n")

    def _skv_head(t):
        return f"""  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
"""
    for _fill in SKV_POISON:
        cases.append(f"""check.case public @stale_kv_flash_{_fill} {{
{_skv_head(_skt)}  %nx = check.literal value({_skn}) : index
  %wd = check.literal value({_skd}) : index
  %skip = check.literal value(0) : index
  %q = check.file.read.npy path("skv_f_q.npy") : {_skOT}
  %g = check.file.read.npy path("skv_f_g.npy") : {_skOT}
  %info = check.file.read.npy path("skv_f_info.npy") : {_skIT}
  %ref = check.file.read.npy path("skv_f_ref.npy") : {_skXT}
""" + _skv_run("C", "clean", "0.0") + _skv_run("P", _fill, "7.0") +
            f"  check.expect.close actual(%xC) expected(%ref) atol(4.0e-3) rtol(4.0e-3) nan(different) : {_skXT}\n"
            f"  check.expect.close actual(%xP) expected(%xC) atol(0.0) rtol(0.0) nan(different) : {_skXT}\n  check.return\n}}\n")
        if _fill == "nan":
            _skv_nan = cases[-1]
    cases.append(negtwin(_skv_nan, ('path("skv_f_arena_nan.npy")', 'path("skv_f_arena_neg.npy")')))
    if not KS and 'export("g_attention_flash2_f16o")' in (_pkg_llm_text() or ""):
        _skhi = np.zeros((len(epoch_info([(1, 301, 100), (None, 0, 12)])), 4), np.int32); _skhi[:, :3] = epoch_info([(1, 301, 100), (None, 0, 12)])
        assert (flash_covered(_skhi) == (_skhi[:, 2] != 0)).all(), "stale_kv_flash_f16o: a live token outside the flash kernels"
        _skht = len(_skhi); _skhOT, _skhIT, _skhHT = f"tensor<{_skht}x{_skd}xf32>", f"tensor<{_skht}x4xi32>", f"tensor<{_skht}x{_skd + _PFPAD}xf16>"
        save("skv_h_info", _skhi); save("skv_h_q", _skq[:_skht].reshape(_skht, -1)); save("skv_h_g", _skg[:_skht].reshape(_skht, -1))

        def _skv_hrun(x, fill):
            return (f'  %arena{x} = check.file.read.npy path("skv_f_arena_{fill}.npy") : {AA}\n  %h{x} = check.generate.fill value(0.0) : {_skhHT}\n'
                    + list_launch("%t", _skht, "%info", x) + "".join(
                        f"  kernel.launch @{k}[%t](%t, %layer, %sliding, %ctx, %pool, %q, %g, %info, %tiles{x}, %orig, %arena{x}, %h{x}) : "
                        f"[index](index, index, i32, index, index, {_skhOT}, {_skhOT}, {_skhIT}, tensor<{_skht}xi32>, {OA}, {AA}, {_skhHT})\n"
                        for k in ("g_attention_flash2_f16o", "g_attention_flash2_partial_f16o")))
        for _fill in SKV_POISON:
            cases.append(f"""check.case public @stale_kv_flash_f16o_{_fill} {{
{_skv_head(_skht)}  %q = check.file.read.npy path("skv_h_q.npy") : {_skhOT}
  %g = check.file.read.npy path("skv_h_g.npy") : {_skhOT}
  %info = check.file.read.npy path("skv_h_info.npy") : {_skhIT}
""" + _skv_hrun("C", "clean") + _skv_hrun("P", _fill) +
                f"  check.expect.close actual(%hP) expected(%hC) atol(0.0) rtol(0.0) nan(different) : {_skhHT}\n  check.return\n}}\n")
            if _fill == "nan":
                _skv_hnan = cases[-1]
        cases.append(negtwin(_skv_hnan, ('path("skv_f_arena_nan.npy")', 'path("skv_f_arena_neg.npy")')))

    # FLASH2_N (HRX-like E859 option N, c41; kit/flash2_n.py): KTEST_F2N_REF names a reference program (live's llm.loom, a package
    # built without the rewrite: never the candidate's own text undone, rules 4 / E760); its gfx11 g_attention_flash2 and
    # g_attention_flash2_f16o, renamed kt_f2nref_<name>, run beside the package's on one epoch and every output element must be
    # bit-identical. @f2n_eq: whole tiles at positions 0-63 of row 2 (tiles 0 / 16: no hot tile; 32: one hot tile ending at pos0 - 1,
    # the n-odd boundary; 48: one hot tile ending at pos0 - 17), row 1 at 301-400 (tiles 304-384, both parities; its 3-token head and
    # 1-token tail are the partial kernels', not launched here: those rows stay 0 on both sides), row 0 at ctx_a - 64 .. ctx_a - 17
    # over the aliased deep pages (~95 hot tiles), then padding. Recurrence: a FLASH2_N defect the tolerance cases cannot see (an
    # exact rewrite must be exact; EXACT end-to-end samples it only through the tokens a prompt picks): a hot-loop mask dropped on a
    # tile that holds a masked key (the boundary), a staging slot skipped, a select or store left out of a guard.
    # @f2n_eq_negcontrol: the reference reads Q with one element of token 20 (row 1, tile 304) moved by 1.0: the comparison must FAIL.
    _f2n_ref = os.environ.get("KTEST_F2N_REF", "")
    if _f2n_ref and not KS and 'export("g_attention_flash2_f16o")' in (_pkg_llm_text() or ""):
        _rt = open(_f2n_ref).read()
        _refk = []
        for _k in ("g_attention_flash2", "g_attention_flash2_f16o"):
            _m = re.findall(r'(?ms)^kernel\.def target\(@rdna3\) export\("' + _k + r'"\) @' + _k + r"\(.*?^\}\n", _rt)
            assert len(_m) == 1, f"KTEST_F2N_REF={_f2n_ref}: {len(_m)} gfx11 {_k}"
            _refk.append(_m[0].replace(f'export("{_k}") @{_k}(', f'export("kt_f2nref_{_k}") @kt_f2nref_{_k}(', 1))
        assert "scf.if %st_live {" not in "".join(_refk), f"KTEST_F2N_REF={_f2n_ref}: the reference carries FLASH2_N's stage8 guard"
        _fi3 = epoch_info([(2, 0, 64), (1, 301, 100), (0, ctx_a - 64, 48), (None, 0, 11)]); _ft = len(_fi3); _fqd = QH * D
        _finfo = np.zeros((_ft, 4), np.int32); _finfo[:, :3] = _fi3
        _fts = sorted(int(_finfo[s, 1]) for s in tile_starts(_finfo))
        assert set(_fts) >= {0, 16, 32, 48, 304, 320, ctx_a - 64}, _fts
        _frng = np.random.default_rng(859)
        _fq = (_frng.standard_normal((_ft, _fqd)) * 2.5).astype(np.float32); _fg = _frng.standard_normal((_ft, _fqd)).astype(np.float32)
        _fqn = _fq.copy(); _fqn[70, 0] += 1.0
        assert _finfo[70, 0] == 1 and 304 <= _finfo[70, 1] < 320, _finfo[70]
        for _n, _a in (("f2n_info", _finfo), ("f2n_q", _fq), ("f2n_qn", _fqn), ("f2n_g", _fg)):
            save(_n, _a)
        _OT, _HT, _IT = f"tensor<{_ft}x{_fqd}xf32>", f"tensor<{_ft}x{_fqd + _PFPAD}xf16>", f"tensor<{_ft}x4xi32>"
        _fl = lambda k, q, out, oty: (f"  kernel.launch @{k}[%t](%t, %layer, %sliding, %ctx, %pool, {q}, %g, %info, %tiles, %orig, %arena, {out}) : "
                                      f"[index](index, index, i32, index, index, {_OT}, {_OT}, {_IT}, tensor<{_ft}xi32>, {OA}, {AA}, {oty})\n")
        cases += _refk
        cases.append(f"""check.case public @f2n_eq {{
  %t = check.literal value({_ft}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %q = check.file.read.npy path("f2n_q.npy") : {_OT}
  %qr = check.file.read.npy path("f2n_q.npy") : {_OT}
  %g = check.file.read.npy path("f2n_g.npy") : {_OT}
  %info = check.file.read.npy path("f2n_info.npy") : {_IT}
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
  %o = check.generate.fill value(0.0) : {_OT}
  %or = check.generate.fill value(0.0) : {_OT}
  %h = check.generate.fill value(0.0) : {_HT}
  %hr = check.generate.fill value(0.0) : {_HT}
{list_launch("%t", _ft, "%info")}{_fl("g_attention_flash2", "%q", "%o", _OT)}{_fl("kt_f2nref_g_attention_flash2", "%qr", "%or", _OT)}{_fl("g_attention_flash2_f16o", "%q", "%h", _HT)}{_fl("kt_f2nref_g_attention_flash2_f16o", "%qr", "%hr", _HT)}  check.expect.equal actual(%o) expected(%or) : {_OT}
  check.expect.equal actual(%h) expected(%hr) : {_HT}
  check.return
}}
""")
        cases.append(negtwin(cases[-1], ('%qr = check.file.read.npy path("f2n_q.npy")', '%qr = check.file.read.npy path("f2n_qn.npy")')))
        print(f"FLASH2_N reference: {_f2n_ref} (f2n_eq: {_ft} tokens, whole tiles at {_fts})")

    def _lastq_cases():
        """LAST_Q (HRX-like E661, kit/last_q.py): the served prefill chain from the epoch metadata (g_token_info, the work lists,
        g_flash_tiles_out, the f16-output flash kernels on its list) against the same chain on the full list. @lastq_crop_<x>:
        the cropped output equals the full one on every row of a tile / block that holds a selected span's last token (the head's
        rows), and every other row is left untouched (the sentinel): check.expect.equal on the whole f16 output. Recurrence: a
        crop that drops the tile of a row the head reads (an off-by-one on the span's last token, a 1-token tail block, a whole
        tile ending the span) changes served logits, which EXACT sees only on a request whose span ends there; a crop that keeps
        everything passes EXACT and saves nothing. (a) row 1 at 301-400 selected (its last token is a 1-token partial tail
        block), row 0 at 1013-1021 not selected (an intermediate chunk: all partial, none kept), row 2 at 64-111 selected (its
        last token ends a whole tile); (b) row 1 at 301-390 selected (a 7-token tail block), row 2 at 77-84 selected (8 tokens:
        the split-K fallback's, in no flash list), row 0 at 1000-1023 not selected (a partial head block and a whole tile).
        @lastq_crop_a_negcontrol: the expected keeps row 1's tail block out (must FAIL)."""
        cases.append("""
// Test helper: dst[r][c] = src[r][c] for c < width on the rows with mask[r] != 0 (f16 rows of `stride`); other rows untouched.
kernel.def export("test_keep_rows_f16") @test_keep_rows_f16(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %width_arg: index, %stride_arg: index, %mask: buffer, %src: buffer, %dst: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 1, 1048576)] : index
  %stride = index.assume %stride_arg [range(%stride_arg, 1, 1048576)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lane = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %mask_view = buffer.view %mask[%zero] : buffer -> view<[%rows]xi32>
  %m = view.load %mask_view[%row] : view<[%rows]xi32> -> i32
  %keep = scalar.cmpi ne, %m, %c0_i32 : i32
  %src_view = buffer.view %src[%zero] : buffer -> view<[%rows]x[%stride]xf16>
  %dst_view = buffer.view %dst[%zero] : buffer -> view<[%rows]x[%stride]xf16>
  scf.if %keep {
    scf.for %c = [%lane to %width step %c256] {
      %col = index.assume %c [lt(%c, %width), lt(%c, %stride)] : index
      %v = view.load %src_view[%row, %col] : view<[%rows]x[%stride]xf16> -> f16
      view.store %v, %dst_view[%row, %col] : f16, view<[%rows]x[%stride]xf16>
    }
  }
  kernel.return
}
""")
        QD = QH * D; lrng = np.random.default_rng(661)
        for tag, spans in (("a", [(1, 301, 100, 1), (0, 1013, 9, 0), (2, 64, 48, 1)]),
                           ("b", [(1, 301, 90, 1), (2, 77, 8, 1), (0, 1000, 24, 0)])):
            n_live = sum(s[2] for s in spans); t = n_live + (-n_live % 16) + 16   # dead padding after the spans
            meta = np.zeros(4 + 9 * len(spans), np.int32); meta[0] = len(spans)
            info = np.zeros((t, 4), np.int32); info[:, 0] = -1; info[:, 3] = -1   # g_token_info's dead rows
            mask = np.zeros(t, np.int32); mask_neg = None; at = 0
            for s, (row, p0, n, sel) in enumerate(spans):
                meta[4 + 9 * s:4 + 9 * s + 9] = [n, p0, 0, row, at, 0, sel, 0, 0]
                info[at:at + n] = [(row, p0 + i, 1, s) for i in range(n)]
                at += n
            cov = covered_tokens(info[:, :3]); part = partial_tokens(info[:, :3])
            at = 0
            for s, (row, p0, n, sel) in enumerate(spans):
                r = at + n - 1; pr = p0 + n - 1   # the head's row of the span
                if sel and n >= 9:
                    assert cov[r] or part[r], f"lastq_crop_{tag}: row {r} in no flash work item"
                    lo = r - pr % 16 if cov[r] else max(at, r - pr % 16)   # its whole tile, or its tail block
                    mask[lo:lo + 16 if cov[r] else r + 1] = 1
                    if mask_neg is None and not cov[r]:
                        mask_neg = mask.copy(); mask_neg[lo:r + 1] = 0
                at += n
            assert 0 < mask.sum() < (cov | part).sum(), f"lastq_crop_{tag}: the crop keeps {mask.sum()} of {(cov | part).sum()} rows"
            q = (lrng.standard_normal((t, QD)) * 2.5).astype(np.float32); g = lrng.standard_normal((t, QD)).astype(np.float32)
            for n_, a_ in (("meta", meta), ("q", q), ("g", g), ("mask", mask)) + ((("mask_neg", mask_neg),) if tag == "a" else ()):
                save(f"lq_{n_}_{tag}", a_)
            MT, IT, OT, HT = f"tensor<{meta.size}xi32>", f"tensor<{t}x4xi32>", f"tensor<{t}x{QD}xf32>", f"tensor<{t}x{QD + _PFPAD}xf16>"

            def fl(k, lst, out):
                return (f"  kernel.launch @{k}[%t](%t, %layer, %sliding, %ctx, %pool, %q, %g, %info, {lst}, %orig, %arena, {out}) : "
                        f"[index](index, index, i32, index, index, {OT}, {OT}, {IT}, tensor<{t}xi32>, {OA}, {AA}, {HT})\n")
            cases.append(f"""check.case public @lastq_crop_{tag} {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({len(spans)}) : index
  %wd = check.literal value({QD}) : index
  %stride = check.literal value({QD + _PFPAD}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %meta = check.file.read.npy path("lq_meta_{tag}.npy") : {MT}
  %q = check.file.read.npy path("lq_q_{tag}.npy") : {OT}
  %g = check.file.read.npy path("lq_g_{tag}.npy") : {OT}
  %mask = check.file.read.npy path("lq_mask_{tag}.npy") : tensor<{t}xi32>
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
  %info = check.generate.fill value(0) : {IT}
  %tout = check.generate.fill value(1073741823) : tensor<{t}xi32>
  %ha = check.generate.fill value(0.0) : {HT}
  %hb = check.generate.fill value({SENT}) : {HT}
  %he = check.generate.fill value({SENT}) : {HT}
  kernel.launch @g_token_info[%t](%t, %spans, %meta, %info) : [index](index, index, {MT}, {IT})
{list_launch("%t", t, "%info", "a")}  kernel.launch @g_flash_tiles_out[%t](%t, %spans, %meta, %info, %tilesa, %tout) : [index](index, index, {MT}, {IT}, tensor<{t}xi32>, tensor<{t}xi32>)
{fl("g_attention_flash2_f16o", "%tilesa", "%ha")}{fl("g_attention_flash2_partial_f16o", "%tilesa", "%ha")}{fl("g_attention_flash2_f16o", "%tout", "%hb")}{fl("g_attention_flash2_partial_f16o", "%tout", "%hb")}  kernel.launch @test_keep_rows_f16[%t](%t, %wd, %stride, %mask, %ha, %he) : [index](index, index, index, tensor<{t}xi32>, {HT}, {HT})
  check.expect.equal actual(%hb) expected(%he) : {HT}
  check.return
}}
""")
            if tag == "a":
                cases.append(negtwin(cases[-1], ('path("lq_mask_a.npy")', 'path("lq_mask_neg_a.npy")')))

    if not KS and 'export("g_flash_tiles_out")' in (_pkg_llm_text() or ""):
        kt_section(["g_flash_tiles_out", "g_token_info", "g_attention_fallback_list", "g_attention_flash2_f16o",
                    "g_attention_flash2_partial_f16o"], _lastq_cases)


# 5''. LAST_ROWS (HRX-like static-1127 SWEEP A1, kit/last_rows.py): the last layer's q, o, gate/up and down GEMMs read row scales
# masked by g_scale_head_rows to the rows the head reads (the last token of a selected span). @lastrows_chain_<x> runs the served
# f16 chain twice on the same operands (512 rows, two m256 tiles): reference = LAST_Q alone (store / acc / swiglu_f16o / store on
# the producers' scales), candidate = the same launches after the masks (on copies of the scales, as the program does: s_h before
# the q and the gate/up GEMM, s_o before the o GEMM, s_f before the down GEMM; candidate outputs start at the 7.0 sentinel).
# Checks: the masked scales equal the numpy mask (head rows kept bit for bit, every other row and the rows past the tokens zero);
# the f16o swiglu's output flags follow the mask; every output's head rows equal the reference bit for bit (check.expect.equal on
# copies of the head rows into sentinel buffers). (a) a final chunk: row 0 at 100-299 selected (head row 199, tile 0), row 1 at
# 2000-2279 not selected, row 2 at 5000 a 1-token selected span (head row 480, tile 1), padding after; (b) an intermediate chunk,
# nothing selected: every candidate output is still its sentinel (the residual unchanged): every tile skipped, the lever's mechanism.
# Recurrence: a mask that drops a head row (an off-by-one on the span's last token, a 1-token span) changes served logits, which
# EXACT sees only on a request whose span ends there; a mask that keeps every row passes EXACT and saves nothing (b catches it);
# a GEMM whose head row depends on another row's scale or stale rows (a tile- or wave-wide reduction over values) breaks (a).
# @lastrows_chain_a_negcontrol: the expected mask also drops head row 480 (must FAIL).
def _lastrows_cases():
    cases.append("""
// Test helper: dst[r][c] = src[r][c] for c < width on the rows with mask[r] != 0 (f32 rows of `stride`); other rows untouched.
kernel.def export("test_keep_rows_f32") @test_keep_rows_f32(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %width_arg: index, %stride_arg: index, %mask: buffer, %src: buffer, %dst: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 1, 1048576)] : index
  %stride = index.assume %stride_arg [range(%stride_arg, 1, 1048576)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lane = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %mask_view = buffer.view %mask[%zero] : buffer -> view<[%rows]xi32>
  %m = view.load %mask_view[%row] : view<[%rows]xi32> -> i32
  %keep = scalar.cmpi ne, %m, %c0_i32 : i32
  %src_view = buffer.view %src[%zero] : buffer -> view<[%rows]x[%stride]xf32>
  %dst_view = buffer.view %dst[%zero] : buffer -> view<[%rows]x[%stride]xf32>
  scf.if %keep {
    scf.for %c = [%lane to %width step %c256] {
      %col = index.assume %c [lt(%c, %width), lt(%c, %stride)] : index
      %v = view.load %src_view[%row, %col] : view<[%rows]x[%stride]xf32> -> f32
      view.store %v, %dst_view[%row, %col] : f32, view<[%rows]x[%stride]xf32>
    }
  }
  kernel.return
}
""")
    lr = np.random.default_rng(1127)
    R, K, N, F = 512, 1024, 256, 256            # rows (two m256 tiles), K, q / o / down output width, swiglu width
    KP, FP, OP = K + _PFPAD, F + _PFPAD, N + _PFPAD
    wb = lambda w: pfpad(w, np.float16(0)).reshape(-1).view(np.int8)   # the f16 weight scratch: rows at stride K + PAD
    wq, wo, wg, wu = ((lr.standard_normal((n, K)) * 0.05).astype(np.float16) for n in (N, N, F, F))
    wd = (lr.standard_normal((N, F)) * 0.05).astype(np.float16)
    for n_, w_ in (("q", wq), ("o", wo), ("g", wg), ("u", wu), ("d", wd)):
        save(f"lr_w{n_}", wb(w_))
    x16 = (lr.standard_normal((R, K)) * 0.5).astype(np.float16); o16 = (lr.standard_normal((R, K)) * 0.5).astype(np.float16)
    save("lr_x16", pfpad(x16)); save("lr_o16", pfpad(o16))
    save("lr_resid", (lr.standard_normal((R, N)) * 3).astype(np.float32))
    WQ, WD = N * KP * 2, N * FP * 2
    for tag, spans in (("a", [(0, 100, 200, 1), (1, 2000, 280, 0), (2, 5000, 1, 1)]), ("b", [(0, 4096, 500, 0)])):
        n_live = sum(s[2] for s in spans)
        meta = np.zeros(4 + 9 * len(spans), np.int32); meta[0] = len(spans)
        head = np.zeros(R, np.int32); at = 0
        for s, (row, p0, n, sel) in enumerate(spans):
            meta[4 + 9 * s:4 + 9 * s + 9] = [n, p0, 0, row, at, 0, sel, 0, 0]
            if sel:
                head[at + n - 1] = 1
            at += n
        live = np.arange(R) < n_live
        sc = np.stack([np.ones(R, np.float32), lr.uniform(0.5, 2.0, R).astype(np.float32)], 1); sc[~live] = 0
        so = np.stack([np.ones(R, np.float32), lr.uniform(0.5, 2.0, R).astype(np.float32)], 1); so[~live] = 0
        save(f"lr_meta_{tag}", meta); save(f"lr_s_{tag}", sc); save(f"lr_so_{tag}", so); save(f"lr_head_{tag}", head)
        save(f"lr_sm_{tag}", np.where(head[:, None] != 0, sc, 0).astype(np.float32))
        save(f"lr_som_{tag}", np.where(head[:, None] != 0, so, 0).astype(np.float32))
        save(f"lr_sfm_{tag}", np.where(head[:, None] != 0, 1.0, 0.0).astype(np.float32).repeat(2, 1))
        if tag == "a":
            hn = head.copy(); hn[480] = 0
            assert head[199] == 1 and head[480] == 1 and head.sum() == 2
            save("lr_sm_neg_a", np.where(hn[:, None] != 0, sc, 0).astype(np.float32))
        else:
            assert head.sum() == 0
        MT = f"tensor<{meta.size}xi32>"
        T2, TX, TF, TN, TI = f"tensor<{R}x2xf32>", f"tensor<{R}x{KP}xf16>", f"tensor<{R}x{FP}xf16>", f"tensor<{R}x{N}xf32>", f"tensor<{R}x4xi32>"

        def chain(sfx, sh, so_, sf, f16):
            return (f"  kernel.launch @g_gemm_f16_store_m256[%rows, %n](%rows, %k, %n, %x16, {sh}, %wq, %q{sfx}) : [index, index](index, index, index, {TX}, {T2}, tensor<{WQ}xi8>, {TN})\n"
                    f"  kernel.launch @g_gemm_f16_acc_m256[%rows, %n](%rows, %k, %n, %o16, {so_}, %wo, %x{sfx}) : [index, index](index, index, index, {TX}, {T2}, tensor<{WQ}xi8>, {TN})\n"
                    f"  kernel.launch @g_gemm_f16_swiglu_m256_f16o[%rows, %nf](%rows, %k, %nf, %x16, {sh}, %wg, %wu, {f16}, {sf}) : [index, index](index, index, index, {TX}, {T2}, tensor<{WQ}xi8>, tensor<{WQ}xi8>, {TF}, {T2})\n")

        def down(sfx, sf, f16):
            return f"  kernel.launch @g_gemm_f16_store_m256[%rows, %n](%rows, %nf, %n, {f16}, {sf}, %wd, %y{sfx}) : [index, index](index, index, index, {TF}, {T2}, tensor<{WD}xi8>, {TN})\n"
        mask = lambda s: f"  kernel.launch @g_scale_head_rows[%rows](%rows, %t, %spans, %meta, %info, {s}) : [index](index, index, index, {MT}, {TI}, {T2})\n"
        keep = lambda src, dst: f"  kernel.launch @test_keep_rows_f32[%rows](%rows, %n, %n, %head, {src}, {dst}) : [index](index, index, index, tensor<{R}xi32>, {TN}, {TN})\n"
        if tag == "a":
            tail = "".join(keep(f"%{o}a", f"%e{o}") + keep(f"%{o}b", f"%c{o}") + f"  check.expect.equal actual(%c{o}) expected(%e{o}) : {TN}\n" for o in "qxy")
        else:
            tail = (f"  check.expect.equal actual(%qb) expected(%sent) : {TN}\n  check.expect.equal actual(%yb) expected(%sent) : {TN}\n"
                    f"  check.expect.equal actual(%xb) expected(%resid) : {TN}\n")
        sents = "".join(f"  %{v} = check.generate.fill value(7.0) : {TN}\n" for v in ("qb", "yb", "sent", "eq", "cq", "ex", "cx", "ey", "cy"))
        cases.append(f"""check.case public @lastrows_chain_{tag} {{
  %rows = check.literal value({R}) : index
  %t = check.literal value({R}) : index
  %spans = check.literal value({len(spans)}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({N}) : index
  %nf = check.literal value({F}) : index
  %meta = check.file.read.npy path("lr_meta_{tag}.npy") : {MT}
  %head = check.file.read.npy path("lr_head_{tag}.npy") : tensor<{R}xi32>
  %x16 = check.file.read.npy path("lr_x16.npy") : {TX}
  %o16 = check.file.read.npy path("lr_o16.npy") : {TX}
  %wq = check.file.read.npy path("lr_wq.npy") : tensor<{WQ}xi8>
  %wo = check.file.read.npy path("lr_wo.npy") : tensor<{WQ}xi8>
  %wg = check.file.read.npy path("lr_wg.npy") : tensor<{WQ}xi8>
  %wu = check.file.read.npy path("lr_wu.npy") : tensor<{WQ}xi8>
  %wd = check.file.read.npy path("lr_wd.npy") : tensor<{WD}xi8>
  %sa = check.file.read.npy path("lr_s_{tag}.npy") : {T2}
  %sb = check.file.read.npy path("lr_s_{tag}.npy") : {T2}
  %soa = check.file.read.npy path("lr_so_{tag}.npy") : {T2}
  %sob = check.file.read.npy path("lr_so_{tag}.npy") : {T2}
  %esb = check.file.read.npy path("lr_sm_{tag}.npy") : {T2}
  %esob = check.file.read.npy path("lr_som_{tag}.npy") : {T2}
  %esfb = check.file.read.npy path("lr_sfm_{tag}.npy") : {T2}
  %resid = check.file.read.npy path("lr_resid.npy") : {TN}
  %xa = check.file.read.npy path("lr_resid.npy") : {TN}
  %xb = check.file.read.npy path("lr_resid.npy") : {TN}
  %info = check.generate.fill value(0) : {TI}
  %qa = check.generate.fill value(0.0) : {TN}
  %ya = check.generate.fill value(0.0) : {TN}
{sents}  %fa = check.generate.fill value(0.0) : {TF}
  %fb = check.generate.fill value(7.0) : {TF}
  %sfa = check.generate.fill value(7.0) : {T2}
  %sfb = check.generate.fill value(7.0) : {T2}
  kernel.launch @g_token_info[%t](%t, %spans, %meta, %info) : [index](index, index, {MT}, {TI})
{chain("a", "%sa", "%soa", "%sfa", "%fa")}{down("a", "%sfa", "%fa")}{mask("%sb")}{mask("%sob")}{chain("b", "%sb", "%sob", "%sfb", "%fb")}{mask("%sfb")}{down("b", "%sfb", "%fb")}  check.expect.equal actual(%sb) expected(%esb) : {T2}
  check.expect.equal actual(%sob) expected(%esob) : {T2}
  check.expect.equal actual(%sfb) expected(%esfb) : {T2}
{tail}  check.return
}}
""")
        if tag == "a":
            cases.append(negtwin(cases[-1], ('path("lr_sm_a.npy")', 'path("lr_sm_neg_a.npy")')))
    if 'export("g_gemm_f16_store_m256_qgs")' in (_pkg_llm_text() or ""):
        _lastrows_qgs_case(R, K, N, KP, wb)


# @lastrows_qgs (keeps-review 11-28, before go-live): the mask feeding QG_SPLIT's q GEMM, the served layer-63 q launch of the all-four
# package (with GEMM_WAVE_SKIP its waves skip on the masked scales): g_scale_head_rows, then g_gemm_f16_store_m256_qgs over 512 rows
# (two m256 tiles, N = 512: one head, q = weight rows 0-255, gate = 256-511) with one head row (row 100: tile 0, wave 1, so waves 0, 2
# and 3 of tile 0 and all of tile 1 skip). Reference: the same launch on the unmasked scales (every row live). Checks: the masked
# scales equal the numpy mask; q and gate of the candidate (both starting at the 7.0 sentinel) equal, with check.expect.equal (atol
# 0): the reference's head row, 0.0 on every other row of its tile (written: acc x a zero inverse, or a skipped wave's zero
# accumulators), and the sentinel on tile 1 (skipped whole). Recurrence: a wave-skip predicate or mask that drops the head row's wave
# (served logits change, EXACT sees it only on a request whose span ends there), or a head row that depends on its tile's other rows.
# @lastrows_qgs_negcontrol: the expected output keeps no head row (must FAIL).
def _lastrows_qgs_case(R, K, N, KP, wb):
    qr = np.random.default_rng(1128)   # own stream: this case changes no other case's inputs
    HR = 100
    save("lrq_w", wb((qr.standard_normal((2 * N, K)) * 0.05).astype(np.float16)))
    save("lrq_x16", pfpad((qr.standard_normal((R, K)) * 0.5).astype(np.float16)))
    sq = np.stack([np.ones(R, np.float32), qr.uniform(0.5, 2.0, R).astype(np.float32)], 1)
    meta = np.zeros(4 + 9, np.int32); meta[0] = 1
    meta[4:13] = [HR + 1, 3000, 0, 0, 0, 0, 1, 0, 0]   # one selected span of row 0 at 3000: tokens 0-100, the head reads token 100
    head = np.zeros(R, np.int32); head[HR] = 1
    base = np.full((R, N), 7.0, np.float32); base[:256] = 0.0
    save("lrq_s", sq); save("lrq_meta", meta); save("lrq_head", head); save("lrq_head_neg", np.zeros(R, np.int32))
    save("lrq_sm", np.where(head[:, None] != 0, sq, 0).astype(np.float32)); save("lrq_base", base)
    WQ2 = 2 * N * KP * 2
    MT, T2, TX, TN, TI = "tensor<13xi32>", f"tensor<{R}x2xf32>", f"tensor<{R}x{KP}xf16>", f"tensor<{R}x{N}xf32>", f"tensor<{R}x4xi32>"
    TG = f"[index, index](index, index, index, {TX}, {T2}, tensor<{WQ2}xi8>, {TN}, {TN})"
    keep = lambda src, dst: f"  kernel.launch @test_keep_rows_f32[%rows](%rows, %n, %n, %head, {src}, {dst}) : [index](index, index, index, tensor<{R}xi32>, {TN}, {TN})\n"
    case = f"""check.case public @lastrows_qgs {{
  %rows = check.literal value({R}) : index
  %t = check.literal value({R}) : index
  %spans = check.literal value(1) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({N}) : index
  %n2 = check.literal value({2 * N}) : index
  %meta = check.file.read.npy path("lrq_meta.npy") : {MT}
  %head = check.file.read.npy path("lrq_head.npy") : tensor<{R}xi32>
  %x16 = check.file.read.npy path("lrq_x16.npy") : {TX}
  %w = check.file.read.npy path("lrq_w.npy") : tensor<{WQ2}xi8>
  %sa = check.file.read.npy path("lrq_s.npy") : {T2}
  %sb = check.file.read.npy path("lrq_s.npy") : {T2}
  %esb = check.file.read.npy path("lrq_sm.npy") : {T2}
  %eq = check.file.read.npy path("lrq_base.npy") : {TN}
  %eg = check.file.read.npy path("lrq_base.npy") : {TN}
  %info = check.generate.fill value(0) : {TI}
  %qa = check.generate.fill value(0.0) : {TN}
  %ga = check.generate.fill value(0.0) : {TN}
  %qb = check.generate.fill value(7.0) : {TN}
  %gb = check.generate.fill value(7.0) : {TN}
  kernel.launch @g_token_info[%t](%t, %spans, %meta, %info) : [index](index, index, {MT}, {TI})
  kernel.launch @g_gemm_f16_store_m256_qgs[%rows, %n2](%rows, %k, %n2, %x16, %sa, %w, %qa, %ga) : {TG}
  kernel.launch @g_scale_head_rows[%rows](%rows, %t, %spans, %meta, %info, %sb) : [index](index, index, index, {MT}, {TI}, {T2})
  kernel.launch @g_gemm_f16_store_m256_qgs[%rows, %n2](%rows, %k, %n2, %x16, %sb, %w, %qb, %gb) : {TG}
{keep("%qa", "%eq")}{keep("%ga", "%eg")}  check.expect.equal actual(%sb) expected(%esb) : {T2}
  check.expect.equal actual(%qb) expected(%eq) : {TN}
  check.expect.equal actual(%gb) expected(%eg) : {TN}
  check.return
}}
"""
    cases.append(case)
    cases.append(negtwin(case, ('path("lrq_head.npy")', 'path("lrq_head_neg.npy")')))


if not KS and 'export("g_scale_head_rows")' in (_pkg_llm_text() or ""):
    kt_section(["g_scale_head_rows", "g_token_info", "g_gemm_f16_store_m256", "g_gemm_f16_acc_m256", "g_gemm_f16_swiglu_m256_f16o",
                "g_gemm_f16_store_m256_qgs"], _lastrows_cases)

# 6. MoE (gen_moe.py) on real tensors, one layer per expert-down format: the decode chain (router -> top-k ->
# gate/up -> down -> combine, plus the prefill router with padding tokens) and the prefill chain (prefill router ->
# bucket by expert -> grouped WMMA gate/up GEMM -> tile row scale -> grouped down GEMM -> combine of the sorted rows),
# both with the shared experts' output already in y (scaled by the Qwen shared-expert gate when the model has one).
if cfg.get("moe") and os.environ.get("MOE_TESTS", "1") == "1":
    M = cfg["moe"]; E_, KU, FE = M["experts"], M["used"], M["ffn"]; R = int(os.environ["MOE_R"]) if os.environ.get("MOE_R") else 8   # gen_llm._moe_rows_per_workgroup's rule:
    while not os.environ.get("MOE_R") and R > 2 and KU * FE // R < 3000 and FE % (R // 2) == 0 and H % (R // 2) == 0:
        R //= 2
    SHG, ACC = bool(M.get("shared_gate")), bool(M.get("shared_ffn"))
    # Gemma 4: gate and up fused in one tensor (each expert's gate rows, then its up rows), GEGLU, and a per-expert
    # output scale folded into the combine weights (g_moe_wscale, gemma4 example)
    FUSED, DSC = bool(M.get("gate_up_fused")), bool(M.get("down_scale"))
    GN, UN = ("ffn_gate_up_exps.weight",) * 2 if FUSED else ("ffn_gate_exps.weight", "ffn_up_exps.weight")
    def deq3(name):
        tt = T[name]; return dequantize(np.asarray(tt.data), tt.tensor_type).reshape(E_, int(tt.shape[1]), int(tt.shape[0]))
    def f32w(name):   # f32 or bf16 tensor -> (f32 values, the raw array the kernel reads)
        tt = T[name]; bf = tt.tensor_type.name == "BF16"
        v = (np.asarray(tt.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32) if bf else np.asarray(tt.data, np.float32)
        return v.reshape(-1), (np.asarray(tt.data).view(np.int8).reshape(-1) if bf else v.reshape(-1).astype(np.float32))
    def route_ref(hx, Wr, bias):
        logit = hx.astype(np.float64) @ Wr.T.astype(np.float64)
        if M["gating"] == 3:   # SOFTMAX_WEIGHT: the router bias is part of the logits; weights = softmax over the k picked
            logit = logit + bias; prob = logit
        elif M["gating"] == 2:
            prob = 1 / (1 + np.exp(-logit))
        else:
            ex = np.exp(logit - logit.max(-1, keepdims=True)); prob = ex / ex.sum(-1, keepdims=True)
        sel = prob + (bias if M["gating"] != 3 else 0)
        ids = np.argsort(-sel, -1, kind="stable")[:, :KU].astype(np.int32)
        wts = np.take_along_axis(prob, ids, -1)
        if M["gating"] == 3:
            wts = np.exp(wts - wts.max(-1, keepdims=True)); wts = wts / wts.sum(-1, keepdims=True)
        if M["norm_weights"]:
            wts = wts / np.maximum(wts.sum(-1, keepdims=True), 6.103515625e-05)
        wts = wts * M.get("scale", 1.0)
        ss = np.sort(sel, -1)[:, ::-1]
        rel = (ss[:, KU - 1] - ss[:, KU]) / np.maximum(np.abs(ss[:, KU - 1]), 1e-30)   # k-th vs (k+1)-th, relative
        return ids, wts, rel
    def clear_tokens(t):
        """t random rows whose k-th and (k+1)-th scores differ by > 0.2 %: f32 kernels pick the same experts as the
        f64 reference (softmax over 256 experts leaves near-ties in many random rows)."""
        hx = rng.standard_normal((40 * t, H)).astype(np.float32)
        _, _, rel = route_ref(hx, Wr, bias)
        keep = np.flatnonzero(rel > 2e-3)[:t]
        assert len(keep) == t, f"only {len(keep)} of {40 * t} random rows have a clear top-{KU}"
        return hx[keep]
    EB = bool(M.get("expert_bias")); OAI = M.get("act") == "swiglu_oai"
    def f16_rows(x):   # g_row_scale_f16: each row scaled by a power of two into F16 range, rounded to F16, scaled back
        e = np.clip(np.frexp(np.abs(x).max(-1, keepdims=True))[1] - 1 - 13, 0, 100).astype(np.float64)
        return (x * 2.0 ** -e).astype(np.float16).astype(np.float64) * 2.0 ** e
    def experts_ref(hx, ids, wts, Wg, Wu, Wd, bg=None, bu=None, bd=None, f16=False, q8=False):
        """f16: the prefill GEMMs' activation precision (hidden rows and expert activations rounded to F16 by the row
        scale kernels), so the reference differs from the kernels only by summation order, not by the rounding the
        design chooses (a cancelling sum of large expert outputs otherwise shows that rounding as an error)."""
        y = np.zeros((len(hx), H))
        if f16: hx = f16_rows(hx.astype(np.float64))
        if q8: hx = q8_ref(hx.astype(np.float32)).astype(np.float64)   # int8 expert matvecs (gen_llm MOE_Q8): h and the gate/up output are Q8_1-rounded
        for i in range(len(hx)):
            for k in range(KU):
                e = ids[i, k]; g = Wg[e] @ hx[i]; u = Wu[e] @ hx[i]
                if EB: g, u = g + bg[e], u + bu[e]
                if OAI:   # ggml_swiglu_oai: x = min(g, limit), y = clamp(u, -limit, limit), x sigmoid(alpha x) (y + 1)
                    lim, al = M.get("swiglu_limit", 7.0), M.get("swiglu_alpha", 1.702)
                    xg = np.minimum(g, lim); a = xg / (1 + np.exp(-al * xg)) * (np.clip(u, -lim, lim) + 1)
                else:
                    a = ffn_act(g) * u
                if f16: a = f16_rows(a)
                if q8: a = q8_ref(a.astype(np.float32)[None])[0].astype(np.float64)
                y[i] += wts[i, k] * (Wd[e] @ a + (bd[e] if EB else 0))
        return y
    done = set()
    for li in range(M["leading_dense"], cfg["layers"]):
        b = f"blk.{li}."; fd = T[b + "ffn_down_exps.weight"].tensor_type.name.lower(); fg = T[b + GN].tensor_type.name.lower()
        fu = T[b + UN].tensor_type.name.lower(); gun = (fg if fg == fu else f"{fg}_{fu}") + ("_fused" if FUSED else "")   # gate+up formats (gen_moe)
        if (fd, gun) in done: continue
        done.add((fd, gun))
        MQ = (ACT_Q8 and os.environ.get("MOE_Q8", "1") == "1" and fg == fu and fg in IQ_FMTS and fd in IQ_FMTS
              and H // 32 <= 1024 and FE // 32 <= 1024 and not EB)   # gen_llm.moe_iq
        # gen_llm.moe_iq also needs the router input as the experts' input (gemma4's experts read %h2): the package says which it built
        MQ = MQ and (_pkg_llm_text() is None or f'"g_moe_gu_{gun}_q8_k{H}_' in _pkg_llm_text())
        Wr, wr_raw = f32w(b + "ffn_gate_inp.weight"); Wr = Wr.reshape(E_, H)
        bias = (np.asarray(T[b + "exp_probs_b.bias"].data, np.float32) if M["probs_bias"] else
                np.asarray(T[b + "ffn_gate_inp.bias"].data, np.float32) if M.get("router_bias") else np.zeros(E_, np.float32))
        ebias = {p: np.asarray(T[f"{b}ffn_{p}_exps.bias"].data, np.float32).reshape(E_, -1) for p in ("gate", "up", "down")} if EB else {}
        Wg, Wu, Wd = deq3(b + GN), deq3(b + UN), deq3(b + "ffn_down_exps.weight")
        if FUSED:
            Wg, Wu = Wg[:, :FE], Wu[:, FE:]
        dsc = np.asarray(T[b + "ffn_down_exps.scale"].data, np.float32).reshape(-1) if DSC else np.ones(E_, np.float32)
        if SHG:
            Wsg, wsg_raw = f32w(b + "ffn_gate_inp_shexp.weight"); sty = T[b + "ffn_gate_inp_shexp.weight"].tensor_type.name.lower()
        tag = f"m{li}"
        for n, a in ([(tag + "_wr", wr_raw), (tag + "_b", bias), (tag + "_wg", raw(b + GN)),
                      (tag + "_wu", raw(b + UN)), (tag + "_wd", raw(b + "ffn_down_exps.weight"))] + ([(tag + "_wsg", wsg_raw)] if SHG else [])
                     + ([(tag + "_dsc", dsc)] if DSC else []) + [(f"{tag}_b{p[0]}", v.reshape(-1)) for p, v in ebias.items()]):
            save(n, a)
        routed_scale = {}   # sfx -> mean |expected y| of the chain
        def chain(t, sfx):
            """Inputs + reference of a t-token chain: h, y0 (shared output in y), ids/wts, the expected y."""
            hx = clear_tokens(t)
            ids, wts, rel = route_ref(hx, Wr, bias)
            # The prefill chain starts from y = 0 (the decode chain and the combine test cover the shared-expert sum): the routed
            # experts' output alone is then the whole expected y, and the check below is relative to its size. With the
            # shared output in y (0.1 per element) the tolerance was 100x the routed output's mean (3e-5 on Flint):
            # a chain that dropped every expert row passed.
            y0 = (rng.standard_normal((t, H)) * 0.1).astype(np.float32) if ACC and sfx != "_p" else np.zeros((t, H), np.float32)
            sgv = 1 / (1 + np.exp(-(hx.astype(np.float64) @ Wsg.astype(np.float64)))) if SHG else np.ones(t)
            wts_s = wts * dsc[ids]   # the combine weights after g_moe_wscale (DSC)
            yref = sgv[:, None] * y0 + experts_ref(hx, ids, wts_s, Wg, Wu, Wd, ebias.get("gate"), ebias.get("up"), ebias.get("down"), f16=sfx == "_p", q8=MQ and sfx == "")
            for n, a in [("_h", hx), ("_y0", y0), ("_ids", ids), ("_wts", wts.astype(np.float32)), ("_y", yref.astype(np.float32)),
                         ("_sg", sgv.astype(np.float32))] + ([("_wts_s", wts_s.astype(np.float32))] if DSC else []):
                save(tag + sfx + n, a)
            routed_scale[sfx] = float(np.abs(yref).mean())
            print(f"moe test layer {li}{sfx}: t={t} ids[0] {ids[0].tolist()} min relative score gap k/k+1 {rel.min():.3g}")
            return ids, wts
        wr_t, wsg_t = ty(wr_raw), (ty(wsg_raw) if SHG else "")
        gt, dt_ = ty(raw(b + GN)), ty(raw(b + "ffn_down_exps.weight"))
        ut = ty(raw(b + UN))
        EW = "%ewts_s" if DSC else "%ewts"   # the routed weights after wsc
        # DSC: g_moe_wscale scales the routed weights by the experts' down scales before the experts run
        wsc = lambda t: f"""  kernel.launch @g_moe_wscale[%t](%t, %ids, %wts, %dsc) : [index](index, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>, tensor<{E_}xf32>)
""" if DSC else ""
        def gudn(t):
            """The decode expert matvecs of the chain: f32 activations, or (MQ) g_quant_q8 then the int8 kernels."""
            if not MQ:
                return f"""  kernel.launch @g_moe_gu_{gun}_k{H}_r{R}[%nFE, %ta](%nFE, %ta, %ids, %h, %wg, %wu{GUB}, %act) : [index, index](index, index, tensor<{t}x{KU}xi32>, tensor<{t}x{H}xf32>, {gt}, {ut}{GUBT}, tensor<{t * KU}x{FE}xf32>)
  kernel.launch @g_moe_dn_{fd}_k{FE}_r{R}[%nH, %ta](%nH, %ta, %ids, %act, %wd{DNB}, %ys) : [index, index](index, index, tensor<{t}x{KU}xi32>, tensor<{t * KU}x{FE}xf32>, {dt_}{DNBT}, tensor<{t * KU}x{H}xf32>)
"""
            return f"""  %hq = check.generate.fill value(0) : tensor<{t}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h, %hq) : [index, index](index, index, tensor<{t}x{H}xf32>, tensor<{t}x{2 * H}xi8>)
  kernel.launch @g_moe_gu_{gun}_q8_k{H}_r{R}[%nFE, %ta](%nFE, %ta, %ids, %hq, %wg, %wu, %act) : [index, index](index, index, tensor<{t}x{KU}xi32>, tensor<{t}x{2 * H}xi8>, {gt}, {ut}, tensor<{t * KU}x{FE}xf32>)
  %actq = check.generate.fill value(0) : tensor<{t * KU}x{2 * FE}xi8>
  kernel.launch @g_quant_q8[%ta, %nFE](%ta, %nFE, %act, %actq) : [index, index](index, index, tensor<{t * KU}x{FE}xf32>, tensor<{t * KU}x{2 * FE}xi8>)
  kernel.launch @g_moe_dn_{fd}_q8_k{FE}_r{R}[%nH, %ta](%nH, %ta, %ids, %actq, %wd, %ys) : [index, index](index, index, tensor<{t}x{KU}xi32>, tensor<{t * KU}x{2 * FE}xi8>, {dt_}, tensor<{t * KU}x{H}xf32>)
"""
        def common(t, sfx):
            return f"""  %t = check.literal value({t}) : index
  %ta = check.literal value({t * KU}) : index
  %nFE = check.literal value({FE}) : index
  %nH = check.literal value({H}) : index
  %h = check.file.read.npy path("{tag}{sfx}_h.npy") : tensor<{t}x{H}xf32>
  %wr = check.file.read.npy path("{tag}_wr.npy") : {wr_t}
  %b = check.file.read.npy path("{tag}_b.npy") : tensor<{E_}xf32>
  %eids = check.file.read.npy path("{tag}{sfx}_ids.npy") : tensor<{t}x{KU}xi32>
  %ewts = check.file.read.npy path("{tag}{sfx}_wts.npy") : tensor<{t}x{KU}xf32>
""" + (f"""  %ewts_s = check.file.read.npy path("{tag}{sfx}_wts_s.npy") : tensor<{t}x{KU}xf32>
  %dsc = check.file.read.npy path("{tag}_dsc.npy") : tensor<{E_}xf32>
""" if DSC else "") + f"""  %wg = check.file.read.npy path("{tag}_wg.npy") : {gt}
  %wu = check.file.read.npy path("{tag}_wu.npy") : {ut}
  %wd = check.file.read.npy path("{tag}_wd.npy") : {dt_}
  %ey = check.file.read.npy path("{tag}{sfx}_y.npy") : tensor<{t}x{H}xf32>
  %y = check.file.read.npy path("{tag}{sfx}_y0.npy") : tensor<{t}x{H}xf32>
  %ids = check.generate.fill value(0) : tensor<{t}x{KU}xi32>
  %wts = check.generate.fill value(0.0) : tensor<{t}x{KU}xf32>
""" + "".join(f"""  %b{p} = check.file.read.npy path("{tag}_b{p}.npy") : tensor<{E_ * (H if p == "d" else FE)}xf32>
""" for p in ("g", "u", "d") if EB) + (f"""  %wsg = check.file.read.npy path("{tag}_wsg.npy") : {wsg_t}
  %esg = check.file.read.npy path("{tag}{sfx}_sg.npy") : tensor<{t}xf32>
  %sg = check.generate.fill value(0.0) : tensor<{t}xf32>
  kernel.launch @g_moe_shared_gate_{sty}[%t](%t, %h, %wsg, %sg) : [index](index, tensor<{t}x{H}xf32>, {wsg_t}, tensor<{t}xf32>)
  check.expect.close actual(%sg) expected(%esg) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}xf32>
""" if SHG else "")
        SGA, SGT = ("%sg, ", f"tensor<{t}xf32>, ") if SHG else ("", "")
        GUB, GUBT = (", %bg, %bu", f", tensor<{E_ * FE}xf32>, tensor<{E_ * FE}xf32>") if EB else ("", "")
        DNB, DNBT = (", %bd", f", tensor<{E_ * H}xf32>") if EB else ("", "")
        # decode chain: 6 tokens (> the prefill router's tokens per workgroup: a full group plus a partial one)
        t = 6; ids, wts = chain(t, "")
        SGT = f"tensor<{t}xf32>, " if SHG else ""
        info_l = np.zeros((t, 4), np.int32); info_l[:, 2] = 1; info_l[2, 2] = 0; info_l[4:, 2] = 0
        save(tag + "_info", info_l); save(tag + "_ids_l", np.where(np.arange(t)[:, None] >= 4, 0, ids).astype(np.int32))
        save(tag + "_wts_l", np.where(np.arange(t)[:, None] >= 4, 0, wts).astype(np.float32))
        cases.append(f"""check.case public @moe_chain_{li} {{
{common(t, "")}  %act = check.generate.fill value(0.0) : tensor<{t * KU}x{FE}xf32>
  %ys = check.generate.fill value(0.0) : tensor<{t * KU}x{H}xf32>
  kernel.launch @g_moe_route[%t](%t, %h, %wr, %b, %ids, %wts) : [index](index, tensor<{t}x{H}xf32>, {wr_t}, tensor<{E_}xf32>, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>)
  %ids_tr = check.generate.fill value(0) : tensor<{t}x{KU}xi32>
  %wts_tr = check.generate.fill value(0.0) : tensor<{t}x{KU}xf32>
  kernel.launch @g_moe_route_tr[%t](%t, %h, %wr, %b, %ids_tr, %wts_tr) : [index](index, tensor<{t}x{H}xf32>, {wr_t}, tensor<{E_}xf32>, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>)
  %info_l = check.file.read.npy path("{tag}_info.npy") : tensor<{t}x4xi32>
  %eids_l = check.file.read.npy path("{tag}_ids_l.npy") : tensor<{t}x{KU}xi32>
  %ewts_l = check.file.read.npy path("{tag}_wts_l.npy") : tensor<{t}x{KU}xf32>
  %ids_l = check.generate.fill value(0) : tensor<{t}x{KU}xi32>
  %wts_l = check.generate.fill value(0.0) : tensor<{t}x{KU}xf32>
  kernel.launch @g_moe_route_tr_live[%t](%t, %h, %wr, %b, %ids_l, %wts_l, %info_l) : [index](index, tensor<{t}x{H}xf32>, {wr_t}, tensor<{E_}xf32>, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>, tensor<{t}x4xi32>)
  check.expect.equal actual(%ids_l) expected(%eids_l) : tensor<{t}x{KU}xi32>
  check.expect.close actual(%wts_l) expected(%ewts_l) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}x{KU}xf32>
{wsc(t)}{gudn(t)}
  kernel.launch @g_moe_combine[%t](%t, %ys, %wts, {SGA}%y) : [index](index, tensor<{t * KU}x{H}xf32>, tensor<{t}x{KU}xf32>, {SGT}tensor<{t}x{H}xf32>)
  check.expect.equal actual(%ids) expected(%eids) : tensor<{t}x{KU}xi32>
  check.expect.equal actual(%ids_tr) expected(%eids) : tensor<{t}x{KU}xi32>
  check.expect.close actual(%wts_tr) expected(%ewts) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}x{KU}xf32>
  check.expect.close actual(%wts) expected({EW}) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}x{KU}xf32>
  check.expect.close actual(%y) expected(%ey) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
        # prefill chain: 70 live tokens (two 64-row GEMM tiles' worth of rows per busy expert, partial tiles)
        t = 70; chain(t, "_p")
        SGT = f"tensor<{t}xf32>, " if SHG else ""
        ta = t * KU; mt = ta // 64 + E_; mr = mt * 64
        save(tag + "_p_info", np.tile(np.array([0, 0, 1, 0], np.int32), (t, 1)))
        cases.append(f"""check.case public @moe_prefill_{li} {{
{common(t, "_p")}  %info = check.file.read.npy path("{tag}_p_info.npy") : tensor<{t}x4xi32>
  %max_tiles = check.literal value({mt}) : index
  %max_rows = check.literal value({mr}) : index
  %s_h = check.generate.fill value(0.0) : tensor<{t}x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<{t}x{H}xf16>
  %tile_info = check.generate.fill value(0) : tensor<{mt}x2xi32>
  %rowmap = check.generate.fill value(0) : tensor<{mr}xi32>
  %pos = check.generate.fill value(0) : tensor<{ta}xi32>
  %act_sorted = check.generate.fill value(0.0) : tensor<{mr}x{FE}xf32>
  %s_rows = check.generate.fill value(0.0) : tensor<{mr}x2xf32>
  %act16 = check.generate.fill value(0.0) : tensor<{mr}x{FE}xf16>
  %ys_sorted = check.generate.fill value(0.0) : tensor<{mr}x{H}xf32>
  kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, tensor<{t}x{H}xf32>, tensor<{t}x2xf32>, tensor<{t}x{H}xf16>)
  kernel.launch @g_moe_route_tr_live[%t](%t, %h, %wr, %b, %ids, %wts, %info) : [index](index, tensor<{t}x{H}xf32>, {wr_t}, tensor<{E_}xf32>, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>, tensor<{t}x4xi32>)
{wsc(t)}  kernel.launch @g_moe_bucket[%t](%t, %max_tiles, %info, %ids, %tile_info, %rowmap, %pos) : [index](index, index, tensor<{t}x4xi32>, tensor<{t}x{KU}xi32>, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{ta}xi32>)
  kernel.launch @g_moe_ggu_{gun}_k{H}[%max_rows, %nFE](%max_rows, %nH, %nFE, %t, %tile_info, %rowmap, %h16, %s_h, %wg, %wu{GUB}, %act_sorted) : [index, index](index, index, index, index, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{t}x{H}xf16>, tensor<{t}x2xf32>, {gt}, {ut}{GUBT}, tensor<{mr}x{FE}xf32>)
  kernel.launch @g_row_scale_f16_tiles[%max_rows](%max_rows, %nFE, %act_sorted, %s_rows, %act16, %tile_info) : [index](index, index, tensor<{mr}x{FE}xf32>, tensor<{mr}x2xf32>, tensor<{mr}x{FE}xf16>, tensor<{mt}x2xi32>)
  kernel.launch @g_moe_gdn_{fd}_k{FE}[%max_rows, %nH](%max_rows, %nFE, %nH, %max_rows, %tile_info, %rowmap, %act16, %s_rows, %wd{DNB}, %ys_sorted) : [index, index](index, index, index, index, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{mr}x{FE}xf16>, tensor<{mr}x2xf32>, {dt_}{DNBT}, tensor<{mr}x{H}xf32>)
  kernel.launch @g_moe_combine_sorted[%t](%t, %max_rows, %ys_sorted, %pos, %wts, {SGA}%y) : [index](index, index, tensor<{mr}x{H}xf32>, tensor<{ta}xi32>, tensor<{t}x{KU}xf32>, {SGT}tensor<{t}x{H}xf32>)
  check.expect.equal actual(%ids) expected(%eids) : tensor<{t}x{KU}xi32>
  check.expect.close actual(%wts) expected({EW}) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}x{KU}xf32>
  check.expect.close actual(%y) expected(%ey) atol({0.05 * routed_scale["_p"]:.3g}) rtol(5.0e-2) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
    # g_row_scale_f16_tiles: g_row_scale_f16 over bucketed expert rows; rows of an unused tile (expert -1) untouched
    rt_x = (rng.standard_normal((128, FE)) * np.where(np.arange(128) % 3 == 0, 1e3, 1e-2)[:, None]).astype(np.float32)
    rt_e = np.clip(np.frexp(np.abs(rt_x).max(1))[1] - 1 - 13, 0, 100)
    rt_s = np.stack([2.0 ** -rt_e, 2.0 ** rt_e], 1).astype(np.float32); rt_s[64:] = 0
    rt_h = (rt_x * rt_s[:, :1]).astype(np.float16)
    save("rt_x", rt_x); save("rt_s", rt_s); save("rt_h", rt_h); save("rt_ti", np.array([[3, 64], [-1, 0]], np.int32))
    cases.append(f"""check.case public @row_scale_f16_tiles {{
  %rows = check.literal value(128) : index
  %k = check.literal value({FE}) : index
  %x = check.file.read.npy path("rt_x.npy") : tensor<128x{FE}xf32>
  %ti = check.file.read.npy path("rt_ti.npy") : tensor<2x2xi32>
  %es = check.file.read.npy path("rt_s.npy") : tensor<128x2xf32>
  %eh = check.file.read.npy path("rt_h.npy") : tensor<128x{FE}xf16>
  %s = check.generate.fill value(0.0) : tensor<128x2xf32>
  %h = check.generate.fill value(0.0) : tensor<128x{FE}xf16>
  kernel.launch @g_row_scale_f16_tiles[%rows](%rows, %k, %x, %s, %h, %ti) : [index](index, index, tensor<128x{FE}xf32>, tensor<128x2xf32>, tensor<128x{FE}xf16>, tensor<2x2xi32>)
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<128x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(0.0) rtol(1.0e-3) nan(different) : tensor<128x{FE}xf16>
  check.return
}}
""")
    # g_moe_combine_sorted alone: padding tokens (every pos -1) and single dead assignments read no expert row
    t, cr = 37, 512
    c_pos = rng.permutation(cr)[:t * KU].astype(np.int32).reshape(t, KU); c_pos[[0, 9]] = -1; c_pos[12, KU - 1] = -1
    c_w, c_sg = rng.random((t, KU)).astype(np.float32), rng.random(t).astype(np.float32)
    c_ys, c_y0 = rng.standard_normal((cr, H)).astype(np.float32), rng.standard_normal((t, H)).astype(np.float32)
    c_e = (c_w[..., None] * np.where(c_pos[..., None] >= 0, c_ys[np.maximum(c_pos, 0)], 0.0)).sum(1)
    c_e += ((c_sg[:, None] if SHG else 1) * c_y0) if ACC else 0
    for n, a in (("pos", c_pos.reshape(-1)), ("w", c_w), ("sg", c_sg), ("ys", c_ys), ("y0", c_y0), ("e", c_e.astype(np.float32))):
        save("cs_" + n, a)
    YT = f"tensor<{t}x{H}xf32>"
    cases.append(f"""check.case public @moe_combine_sorted {{
  %t = check.literal value({t}) : index
  %rows = check.literal value({cr}) : index
  %pos = check.file.read.npy path("cs_pos.npy") : tensor<{t * KU}xi32>
  %wts = check.file.read.npy path("cs_w.npy") : tensor<{t}x{KU}xf32>
  %sg = check.file.read.npy path("cs_sg.npy") : tensor<{t}xf32>
  %ys = check.file.read.npy path("cs_ys.npy") : tensor<{cr}x{H}xf32>
  %e = check.file.read.npy path("cs_e.npy") : {YT}
  %y = {f'check.file.read.npy path("cs_y0.npy") : {YT}' if ACC else f"check.generate.fill value(3.0) : {YT}"}
  kernel.launch @g_moe_combine_sorted[%t](%t, %rows, %ys, %pos, %wts, {"%sg, " if SHG else ""}%y) : [index](index, index, tensor<{cr}x{H}xf32>, tensor<{t * KU}xi32>, tensor<{t}x{KU}xf32>, {f"tensor<{t}xf32>, " if SHG else ""}{YT})
  check.expect.close actual(%y) expected(%e) atol(1.0e-4) rtol(1.0e-4) nan(different) : {YT}
  check.return
}}
""")
import re
def add_partial(c):   # gen_llm.py launches the partial tiles' kernel after every flash launch (the flash_prefill* and f2n_eq* cases pick their kernels)
    if re.match(r"\s*check\.case public @(flash_prefill|f2n_eq)", c):
        return c
    return re.sub(r"^( *)kernel\.launch @g_attention_flash2\[(.*)$", r"\g<0>\n\1kernel.launch @g_attention_flash2_partial[\2", c, flags=re.M)
cases = [add_partial(c) for c in cases]
# FLASH2_N's bit-identity cases (@f2n_eq*) compare the package's flash kernels with KTEST_F2N_REF's kt_f2nref_ twins on one epoch:
# both sides must launch the same kernels, or the comparison judges the launch list, not the rewrite. Recurrence: HRX-like E1044 /
# q555: add_partial gave the candidate side a g_attention_flash2_partial launch its reference lacked, so f2n_eq was red on every
# package (the partial wrote the 3-token head rows the case expects 0 on both sides) and its negcontrol's red proved nothing.
def f2n_sides(c):
    ks = [k for k in re.findall(r"^\s*kernel\.launch @(\w+)\[", c, flags=re.M) if not k.endswith("_list")]
    return (sorted(k for k in ks if not k.startswith("kt_f2nref_")), sorted(k[len("kt_f2nref_"):] for k in ks if k.startswith("kt_f2nref_")))
for c in cases:
    if re.match(r"\s*check\.case public @f2n_eq", c):
        _cs, _rs = f2n_sides(c)
        assert _cs and _cs == _rs, f"f2n case launches differ by side: package {_cs} vs reference {_rs} (E1044)"
# 7. The grouped MoE GEMMs alone (g_moe_ggu_* gate/up with a gathered A, g_moe_gdn_* down on sorted rows), launched with a
# hand-made tile table: a full 64-row tile, a partial one, an unused tile (expert -1) and a 5-row tile, three experts, on the
# real expert tensors. Needed where a kit has no prefill router in its tests (lfm2moe) and cheap everywhere else; plain
# experts only (the fused / bias / swiglu_oai variants are covered by the chain's moe_prefill case). Tolerance: the Q4_K
# dequant runs in F16 (code * scale + min, cancelling), so silu(g) * u of a 20x input is good to a few percent of the mean |act|
# (identical on gfx11 and gfx12, DevLab runs 43522159314 / 43525204171); a wrong fragment layout is off by 100 %.
if cfg.get("moe") and os.environ.get("MOE_TESTS", "1") == "1" and os.environ.get("MOE_GEMM_TESTS", "1") == "1" \
        and not cfg["moe"].get("gate_up_fused") and not cfg["moe"].get("expert_bias") and cfg["moe"].get("act") != "swiglu_oai":
    M7 = cfg["moe"]; E7, KU7, FE7 = M7["experts"], M7["used"], M7["ffn"]
    def exp_deq(name, e):
        tt = T[name]; return dequantize(np.asarray(tt.data)[e], tt.tensor_type).reshape(int(tt.shape[1]), int(tt.shape[0])).astype(np.float64)
    seen7 = set()
    for li in range(M7["leading_dense"], cfg["layers"]):
        b = f"blk.{li}."; fd = T[b + "ffn_down_exps.weight"].tensor_type.name.lower()
        fg = T[b + "ffn_gate_exps.weight"].tensor_type.name.lower(); fu = T[b + "ffn_up_exps.weight"].tensor_type.name.lower()
        gun = fg if fg == fu else f"{fg}_{fu}"
        if (fd, gun) in seen7: continue
        seen7.add((fd, gun))
        tg = f"mg{li}"
        ex = [0, E7 // 2, E7 - 1]; mt = 4; mr = mt * 64; t7 = 40; ta7 = t7 * KU7
        counts = [64, 37, 0, 5]; tile_exp = [ex[0], ex[1], -1, ex[2]]
        tile_info = np.array([[e, c] for e, c in zip(tile_exp, counts)], np.int32)
        rowmap = np.full(mr, -1, np.int32)
        for ti, c in enumerate(counts):
            rowmap[ti * 64:ti * 64 + c] = rng.integers(0, ta7, c)
        live = rowmap >= 0
        tile_of = np.repeat(np.arange(mt), 64)
        # gate/up: x16 rows (token), scale pairs [2^-e, 2^e] per token; out[r] = act(Wg x) * (Wu x), x rounded to F16
        xs = (rng.standard_normal((t7, H)) * rng.choice([0.05, 1.0, 20.0], (t7, 1))).astype(np.float32)
        ee = np.clip(np.frexp(np.abs(xs).max(-1))[1] - 1 - 13, 0, 100).astype(np.float64)
        sc = np.stack([2.0 ** -ee, 2.0 ** ee], 1).astype(np.float32); x16 = (xs * sc[:, :1]).astype(np.float16)
        wgs = {e: exp_deq(b + "ffn_gate_exps.weight", e) for e in ex}; wus = {e: exp_deq(b + "ffn_up_exps.weight", e) for e in ex}
        wds = {e: exp_deq(b + "ffn_down_exps.weight", e) for e in ex}
        act_ref = np.zeros((mr, FE7)); ys_ref = np.zeros((mr, H))
        act_in = np.zeros((mr, FE7), np.float32)
        for r in np.flatnonzero(live):
            e = tile_exp[tile_of[r]]; tok = rowmap[r] // KU7
            xr = x16[tok].astype(np.float64)
            si = float(sc[tok, 1]); act_ref[r] = ffn_act((wgs[e] @ xr) * si) * ((wus[e] @ xr) * si)   # both GEMM outputs times the row's inverse scale
            act_in[r] = rng.standard_normal(FE7) * rng.choice([0.05, 1.0, 20.0])
        er = np.clip(np.frexp(np.abs(act_in).max(-1))[1] - 1 - 13, 0, 100).astype(np.float64)
        sr = np.stack([2.0 ** -er, 2.0 ** er], 1).astype(np.float32); sr[~live] = 0
        a16 = (act_in * sr[:, :1]).astype(np.float16)
        for r in np.flatnonzero(live):
            e = tile_exp[tile_of[r]]
            ys_ref[r] = (wds[e] @ a16[r].astype(np.float64)) * sr[r, 1].astype(np.float64)
        for n, a in [("_ti", tile_info), ("_rm", rowmap), ("_x", x16), ("_s", sc), ("_act", act_ref.astype(np.float32)), ("_a16", a16),
                     ("_sr", sr), ("_ys", ys_ref.astype(np.float32))]:
            save(tg + n, a)
        for n, a in [("_wg", raw(b + "ffn_gate_exps.weight")), ("_wu", raw(b + "ffn_up_exps.weight")), ("_wd", raw(b + "ffn_down_exps.weight"))]:
            save(tg + n, a)
        gt7, ut7, dt7 = ty(raw(b + "ffn_gate_exps.weight")), ty(raw(b + "ffn_up_exps.weight")), ty(raw(b + "ffn_down_exps.weight"))
        cases.append(f"""check.case public @moe_gemm_{li} {{
  %max_rows = check.literal value({mr}) : index
  %nFE = check.literal value({FE7}) : index
  %nH = check.literal value({H}) : index
  %t = check.literal value({t7}) : index
  %ti = check.file.read.npy path("{tg}_ti.npy") : tensor<{mt}x2xi32>
  %rm = check.file.read.npy path("{tg}_rm.npy") : tensor<{mr}xi32>
  %x = check.file.read.npy path("{tg}_x.npy") : tensor<{t7}x{H}xf16>
  %s = check.file.read.npy path("{tg}_s.npy") : tensor<{t7}x2xf32>
  %wg = check.file.read.npy path("{tg}_wg.npy") : {gt7}
  %wu = check.file.read.npy path("{tg}_wu.npy") : {ut7}
  %wd = check.file.read.npy path("{tg}_wd.npy") : {dt7}
  %eact = check.file.read.npy path("{tg}_act.npy") : tensor<{mr}x{FE7}xf32>
  %a16 = check.file.read.npy path("{tg}_a16.npy") : tensor<{mr}x{FE7}xf16>
  %sr = check.file.read.npy path("{tg}_sr.npy") : tensor<{mr}x2xf32>
  %eys = check.file.read.npy path("{tg}_ys.npy") : tensor<{mr}x{H}xf32>
  %act = check.generate.fill value(0.0) : tensor<{mr}x{FE7}xf32>
  %ys = check.generate.fill value(0.0) : tensor<{mr}x{H}xf32>
  kernel.launch @g_moe_ggu_{gun}_k{H}[%max_rows, %nFE](%max_rows, %nH, %nFE, %t, %ti, %rm, %x, %s, %wg, %wu, %act) : [index, index](index, index, index, index, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{t7}x{H}xf16>, tensor<{t7}x2xf32>, {gt7}, {ut7}, tensor<{mr}x{FE7}xf32>)
  kernel.launch @g_moe_gdn_{fd}_k{FE7}[%max_rows, %nH](%max_rows, %nFE, %nH, %max_rows, %ti, %rm, %a16, %sr, %wd, %ys) : [index, index](index, index, index, index, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{mr}x{FE7}xf16>, tensor<{mr}x2xf32>, {dt7}, tensor<{mr}x{H}xf32>)
  check.expect.close actual(%act) expected(%eact) atol({0.15 * float(np.abs(act_ref).mean()):.3g}) rtol(5.0e-2) nan(different) : tensor<{mr}x{FE7}xf32>
  check.expect.close actual(%ys) expected(%eys) atol({0.05 * float(np.abs(ys_ref).mean()):.3g}) rtol(5.0e-2) nan(different) : tensor<{mr}x{H}xf32>
  check.return
}}
""")
        print(f"moe_gemm layer {li}: {gun}/{fd}, mean |act| {np.abs(act_ref).mean():.3g}, mean |ys| {np.abs(ys_ref).mean():.3g}")
# decode.verify.fuse (gen_pstep.py): every g_pmv_* kernel of this build on synthetic split planes (MXFP4 nibbles "pairs" order + E8M0
# scales), float64 references over llama.cpp's q8_1 activations of the kernel's own producer (f32 rows, silu(f) * u, rmsnorm(x) * w).
# The persistent ones get rows for at least two row groups per workgroup; the accumulate store adds into a random y.
_FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
def _pmv_planes(n, K):
    nib = rng.integers(0, 256, (n, K // 2), dtype=np.uint8); e = rng.integers(118, 125, (n, K // 32), dtype=np.uint8)
    v = np.empty((n, K), np.float32); v[:, 0::2] = _FP4[nib & 15]; v[:, 1::2] = _FP4[nib >> 4]
    return nib.view(np.int8).reshape(-1), e.view(np.int8).reshape(-1), v * np.repeat(np.exp2(e.astype(np.float32) - 127), 32, 1)
_nq_mv = re.search(r'^kernel\.def export\("(g_mv_mxfp4s_k%d_t4_q8_r\d+)"\)' % H, _pkg_llm_text() or "", re.M)
if "export(\"g_post_add_norm_q8\")" in (_pkg_llm_text() or "") and _nq_mv:   # norm_q8: x += y, h = rmsnorm(x) * w, h's int8 rows read back through a matvec
    tag, t = "g_post_add_norm_q8", 4
    x0 = rng.standard_normal((t, H)).astype(np.float32); y0 = rng.standard_normal((t, H)).astype(np.float32); nw = rng.uniform(0.5, 1.5, H).astype(np.float32)
    xs_ = (x0 + y0).astype(np.float32); hh = norm(xs_.astype(np.float64), nw.astype(np.float64)).astype(np.float32)
    wq, ws, wv = _pmv_planes(64, H)
    ref = q8_ref(hh).astype(np.float64) @ wv.T.astype(np.float64)
    for n_, a_ in (("x", x0), ("y", y0), ("nw", nw), ("w", wq), ("ws", ws), ("xe", xs_), ("he", hh), ("e", ref.astype(np.float32))):
        save(f"{tag}_{n_}", a_)
    cases.append(f"""check.case public @pmv_{tag} {{
  %t = check.literal value({t}) : index
  %nd = check.literal value(64) : index
  %acc = check.literal value(0) : i32
  %x = check.file.read.npy path("{tag}_x.npy") : {ty(x0)}
  %y = check.file.read.npy path("{tag}_y.npy") : {ty(y0)}
  %nw = check.file.read.npy path("{tag}_nw.npy") : {ty(nw)}
  %w = check.file.read.npy path("{tag}_w.npy") : {ty(wq)}
  %ws = check.file.read.npy path("{tag}_ws.npy") : {ty(ws)}
  %xe = check.file.read.npy path("{tag}_xe.npy") : {ty(x0)}
  %he = check.file.read.npy path("{tag}_he.npy") : {ty(x0)}
  %e = check.file.read.npy path("{tag}_e.npy") : tensor<{t}x64xf32>
  %h = check.generate.fill value(0.0) : {ty(x0)}
  %hq = check.generate.fill value(0) : tensor<{t}x{2 * H}xi8>
  %o = check.generate.fill value(0.0) : tensor<{t}x64xf32>
  kernel.launch @g_post_add_norm_q8[%t](%t, %y, %nw, %x, %nw, %h, %hq) : [index](index, {ty(y0)}, {ty(nw)}, {ty(x0)}, {ty(nw)}, {ty(x0)}, tensor<{t}x{2 * H}xi8>)
  kernel.launch @{_nq_mv.group(1)}[%nd, %t](%nd, %t, %acc, %hq, %w, %ws, %o) : [index, index](index, index, i32, tensor<{t}x{2 * H}xi8>, {ty(wq)}, {ty(ws)}, tensor<{t}x64xf32>)
  check.expect.close actual(%x) expected(%xe) atol(1.0e-6) rtol(1.0e-6) nan(different) : {ty(x0)}
  check.expect.close actual(%h) expected(%he) atol(1.0e-5) rtol(1.0e-5) nan(different) : {ty(x0)}
  check.expect.close actual(%o) expected(%e) atol({2e-3 * float(np.abs(ref).mean()):.3g}) rtol(2.0e-3) nan(different) : tensor<{t}x64xf32>
  check.return
}}
""")
for _pk in sorted(set(re.findall(r'^kernel\.def export\("(g_pmv_mxfp4s_[^"]+)"\)', _pkg_llm_text() or "", re.M))):
    _sw = re.match(r"g_pmv_mxfp4s_k(\d+)_t4_swq_r32$", _pk)
    _dn = _sw and re.search(r'^kernel\.def export\("(g_mv_mxfp4s_k%d_t4_q8_r(\d+))"\)' % cfg["ffn"], _pkg_llm_text(), re.M)
    if _sw and _dn:   # gate + up + silu + q8 (swiglu_q8) of the full FFN width, read back through the package's down matvec (64 rows)
        K, FF, t, tag = int(_sw.group(1)), cfg["ffn"], 4, _pk
        x = rng.standard_normal((t, K)).astype(np.float32)
        gq, gs, gv = _pmv_planes(FF, K); uq, us, uv = _pmv_planes(FF, K); dq, ds, dv = _pmv_planes(64, FF)
        xq = q8_ref(x).astype(np.float64); g = xq @ gv.T.astype(np.float64); u = xq @ uv.T.astype(np.float64)
        a = (g / (1 + np.exp(-g)) * u).astype(np.float32)
        ref = q8_ref(a).astype(np.float64) @ dv.T.astype(np.float64)
        for n_, a_ in (("x", x), ("g", gq), ("gs", gs), ("u", uq), ("us", us), ("d", dq), ("ds", ds), ("e", ref.astype(np.float32))):
            save(f"{tag}_{n_}", a_)
        tol = 5e-3 * float(np.abs(ref).mean())
        cases.append(f"""check.case public @pmv_{tag} {{
  %t = check.literal value({t}) : index
  %k = check.literal value({K}) : index
  %nf = check.literal value({FF}) : index
  %nd = check.literal value(64) : index
  %acc = check.literal value(0) : i32
  %x = check.file.read.npy path("{tag}_x.npy") : {ty(x)}
  %g = check.file.read.npy path("{tag}_g.npy") : {ty(gq)}
  %gs = check.file.read.npy path("{tag}_gs.npy") : {ty(gs)}
  %u = check.file.read.npy path("{tag}_u.npy") : {ty(uq)}
  %us = check.file.read.npy path("{tag}_us.npy") : {ty(us)}
  %d = check.file.read.npy path("{tag}_d.npy") : {ty(dq)}
  %ds = check.file.read.npy path("{tag}_ds.npy") : {ty(ds)}
  %e = check.file.read.npy path("{tag}_e.npy") : tensor<{t}x64xf32>
  %xq = check.generate.fill value(0) : tensor<{t}x{2 * K}xi8>
  %fq = check.generate.fill value(0) : tensor<{t}x{2 * FF}xi8>
  %y = check.generate.fill value(0.0) : tensor<{t}x64xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, {ty(x)}, tensor<{t}x{2 * K}xi8>)
  kernel.launch @{_pk}[%nf, %t](%nf, %t, %acc, %xq, %g, %gs, %u, %us, %fq) : [index, index](index, index, i32, tensor<{t}x{2 * K}xi8>, {ty(gq)}, {ty(gs)}, {ty(uq)}, {ty(us)}, tensor<{t}x{2 * FF}xi8>)
  kernel.launch @{_dn.group(1)}[%nd, %t](%nd, %t, %acc, %fq, %d, %ds, %y) : [index, index](index, index, i32, tensor<{t}x{2 * FF}xi8>, {ty(dq)}, {ty(ds)}, tensor<{t}x64xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3g}) rtol(5.0e-3) nan(different) : tensor<{t}x64xf32>
  check.return
}}
""")
        continue
    _m = re.match(r"g_pmv_mxfp4s_k(\d+)_t4_(f32|silu|norm|q8)_r(\d+)(?:_m(\d+))?(_h)?(?:_p(\d+))?$", _pk)
    if not _m or _m.group(2) == "q8":
        continue
    K, mode, R, mats, hout, G = int(_m.group(1)), _m.group(2), int(_m.group(3)), int(_m.group(4) or 1), bool(_m.group(5)), int(_m.group(6) or 0)
    tag, t = _pk, 4
    x = rng.standard_normal((t, K)).astype(np.float32)
    if mode == "silu":
        u = rng.standard_normal((t, K)).astype(np.float32)
        a = (x.astype(np.float64) / (1 + np.exp(-x.astype(np.float64))) * u).astype(np.float32)
    elif mode == "norm":
        nw = rng.uniform(0.5, 1.5, K).astype(np.float32)
        hh = norm(x.astype(np.float64), nw.astype(np.float64)).astype(np.float32); a = hh
    else:
        a = x
    aq = q8_ref(a).astype(np.float64)
    decl, args, tys, outs, chk = [], [], [], [], []
    nrow = [R * (G + 3 if G else 37) // (1 if i == 0 else 2) // R * R for i in range(mats)]   # the first matrix spans past G row groups
    for i, n in enumerate(nrow):
        s_ = "" if i == 0 else str(i + 1)
        wq, ws, wv = _pmv_planes(n, K)
        y0 = rng.standard_normal((t, n)).astype(np.float32) if i == 0 else np.zeros((t, n), np.float32)
        ref = y0.astype(np.float64) + aq @ wv.T.astype(np.float64)
        save(f"{tag}_w{s_}", wq); save(f"{tag}_ws{s_}", ws); save(f"{tag}_y0{s_}", y0); save(f"{tag}_e{s_}", ref.astype(np.float32))
        decl.append(f'  %n{s_} = check.literal value({n}) : index\n  %w{s_} = check.file.read.npy path("{tag}_w{s_}.npy") : {ty(wq)}\n'
                    f'  %ws{s_} = check.file.read.npy path("{tag}_ws{s_}.npy") : {ty(ws)}\n  %y{s_} = check.file.read.npy path("{tag}_y0{s_}.npy") : tensor<{t}x{n}xf32>\n'
                    f'  %e{s_} = check.file.read.npy path("{tag}_e{s_}.npy") : tensor<{t}x{n}xf32>\n')
        args.append(f"%w{s_}, %ws{s_}"); tys.append(f"{ty(wq)}, {ty(ws)}"); outs.append((f"%y{s_}", f"tensor<{t}x{n}xf32>"))
        tol = 2e-3 * float(np.abs(ref).mean())
        chk.append(f"  check.expect.close actual(%y{s_}) expected(%e{s_}) atol({tol:.3g}) rtol(2.0e-3) nan(different) : tensor<{t}x{n}xf32>\n")
    save(f"{tag}_x", x)
    xin = [("%x", ty(x))]
    if mode == "silu":
        save(f"{tag}_u", u); decl.append(f'  %u = check.file.read.npy path("{tag}_u.npy") : {ty(u)}\n'); xin.append(("%u", ty(u)))
    if mode == "norm":
        save(f"{tag}_nw", nw); decl.append(f'  %nw = check.file.read.npy path("{tag}_nw.npy") : {ty(nw)}\n'); xin.append(("%nw", ty(nw)))
    if hout:
        save(f"{tag}_he", hh); decl.append(f'  %he = check.file.read.npy path("{tag}_he.npy") : {ty(hh)}\n  %h = check.generate.fill value(0.0) : {ty(hh)}\n')
        outs.append(("%h", ty(hh))); chk.append(f"  check.expect.close actual(%h) expected(%he) atol(1.0e-5) rtol(1.0e-5) nan(different) : {ty(hh)}\n")
    ns = ", ".join(f"%n{'' if i == 0 else i + 1}" for i in range(mats))
    idx = ", ".join(["index"] * (mats + 1))
    cases.append(f"""check.case public @pmv_{tag} {{
  %t = check.literal value({t}) : index
  %acc = check.literal value(1) : i32
  %x = check.file.read.npy path("{tag}_x.npy") : {ty(x)}
{"".join(decl)}  kernel.launch @{_pk}[{ns}, %t]({ns}, %t, %acc, {", ".join(v for v, _ in xin)}, {", ".join(args)}, {", ".join(v for v, _ in outs)}) : [{idx}]({idx}, i32, {", ".join(tt for _, tt in xin)}, {", ".join(tys)}, {", ".join(tt for _, tt in outs)})
{"".join(chk)}  check.return
}}
""")
# 8. Coverage: every matvec the package launches gets a case, not only the variant of the first tensor of each (format, K) above.
# The launched kernels come from the package's llm.loom (commands, templates, funcs); a g_mv_* kernel no case launches yet gets
# one on a tensor of its format and K (trunk or MTP block) whose output width the generator's rows-per-workgroup rule maps to
# the kernel's _r suffix (gen_llm.mv_name / mv_rows), against numpy (f32 activations, or llama.cpp's Q8_1 rounding for _q8).
MV_NAME = re.compile(r"^g_mv_(?P<fmt>[a-z0-9]+(?:_[a-z0-9]+)??)_k(?P<K>\d+)(?P<kind>_swiglu|_pair)?(?:_t(?P<tg>\d+))?(?P<q8>_q8)?(?:_r(?P<R>\d+))?$")


def pkg_launched():
    """The kernels the package's programs launch (a K / K_rdna4 pair once, as K), or an empty set without a package."""
    t = _pkg_llm_text()
    if not t:
        return set()
    names = set()
    for d in re.split(r"(?m)^(?=\S+\.(?:def|decl) )", t):
        if d.startswith(("command.def", "command.program.def", "template.def", "func.def")):   # both SDK spellings (0.1.0 / 0.2.0)
            names |= set(re.findall(r"kernel\.launch @([\w.]+)", d))
    return {k[:-6] if k.endswith("_rdna4") and k[:-6] in names else k for k in names}


def real_cases():
    """The cases that are not negative controls (a _negcontrol case must fail: it neither covers a kernel nor is a template to clone)."""
    return [c for c in cases if "_negcontrol" not in c.split("{", 1)[0]]


def cases_launched():
    """The kernels launched by cases whose every kernel the package defines (ktest_select skips the others)."""
    t = _pkg_llm_text() or ""
    defined = set(re.findall(r'^kernel\.def\b[^\n]*?\s@([\w.]+)\(', t, re.M)) | set(re.findall(r'^kernel\.def\b[^\n]*?\bexport\("([^"]+)"\)', t, re.M))
    defined |= set(re.findall(r'^kernel\.def\b[^\n]*?\s@([\w.]+)\(', "\n".join(cases), re.M))   # test helper kernels (kt_ copies)
    got = set()
    for c in real_cases():   # a kernel launched only by a negative control is not tested
        used = set(re.findall(r"kernel\.launch @([\w.]+)", c))
        if not t or used <= defined:
            got |= {k[3:] if k.startswith("kt_") else k for k in used}   # a kt_ copy's case tests the kernel it copies
    return got


_COVER_SRC = []


def cover_sources():
    """(tensor source, layers) the coverage matvecs look in: the model (trunk + MTP block), then a drafter GGUF of the package (DFlash,
    the Gemma 4 assistant: cfg drafter / draft / assistant "gguf", as given or next to the config) with every layer."""
    if not _COVER_SRC:
        _COVER_SRC.append(({"T": T, "raw": raw, "deq": deq, "split": split_w}, KT_LAYERS))
        for key in ("drafter", "draft", "assistant"):
            g = (cfg.get(key) or {}).get("gguf") if isinstance(cfg.get(key), dict) else None
            if not g:
                continue
            g = g if os.path.exists(g) else os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), g)
            if not os.path.exists(g):
                continue
            DTT = {t_.name: t_ for t_ in GGUFReader(g).tensors}
            _COVER_SRC.append(({"T": DTT, "raw": lambda nm, D=DTT: np.asarray(D[nm].data).view(np.int8).reshape(-1),
                                "deq": lambda nm, D=DTT: dequantize(np.asarray(D[nm].data), D[nm].tensor_type).reshape(int(D[nm].shape[1]), int(D[nm].shape[0])),
                                "split": lambda nm, tag, key="w": ("", "", "")},
                               sorted({int(n_.split(".")[1]) for n_ in DTT if n_.startswith("blk.")})))
            break
    return _COVER_SRC


def mv_cover_pick(m, want_n=None):
    """(tensor source, tensor, its pair tensor or None, output width) of a model tensor whose shape the rows rule maps to
    matvec MV_NAME match M (else one of its format and K: the fallback), or None. WANT_N: only a tensor of that output width
    (no fallback)."""
    fmt, K, kind, q8 = m["fmt"], int(m["K"]), m["kind"] or "", bool(m["q8"])
    tg = int(m["tg"] or 1)
    R = int(m["R"] or 16)
    sw = {"": 0, "_swiglu": 1, "_pair": 2}[kind]

    def rule(n):
        return iq_r(n, K, tg, sw, fmt=fmt) if q8 else pick_r(n, K, tg)
    pairs = {"_swiglu": (("ffn_gate", "ffn_up"),), "_pair": (("attn_q", "attn_gate"), ("attn_k", "attn_v"))}
    pick = fallback = None
    for src, layers in cover_sources():
        TT = src["T"]
        cands = []
        for li in layers:
            pre = f"blk.{li}."
            if sw:
                for a_, b_ in pairs[kind]:
                    an, bn = pre + a_ + ".weight", pre + b_ + ".weight"
                    if an in TT and bn in TT and TT[an].tensor_type == TT[bn].tensor_type and tuple(TT[an].shape) == tuple(TT[bn].shape):
                        cands.append((an, bn))
            else:
                cands += [(nm, None) for nm in TT if nm.startswith(pre) and nm.endswith(".weight")]
        if not sw:
            cands += [(nm, None) for nm in TT if nm.endswith(".weight") and not nm.startswith("blk.")]
        for an, bn in cands:
            t_ = TT[an]
            if t_.tensor_type.name.lower() != fmt or len(t_.shape) != 2 or int(t_.shape[0]) != K:
                continue
            n = int(t_.shape[1])
            if want_n is not None and n != want_n:
                continue
            if rule(n) == R:
                pick = (src, an, bn, n)
                break
            fallback = fallback or (src, an, bn, n)
        if pick:
            break
    return pick or (fallback if want_n is None else None)   # a launch whose width is symbolic (gen_llm NVAL, e.g. the GDN heads) keeps the default rows


def mv_cover_case(kern, m, crng):
    """A case for matvec KERN (MV_NAME match M) on a model tensor whose shape the rows rule maps to it, or None."""
    K, q8 = int(m["K"]), bool(m["q8"])
    tg = int(m["tg"] or 1)
    sw = {"": 0, "_swiglu": 1, "_pair": 2}[m["kind"] or ""]
    pick = mv_cover_pick(m)
    if pick is None:
        return None
    src, an, bn, n = pick
    sraw, sdeq, ssplit = src["raw"], src["deq"], src["split"]
    tag = f"cov_{kern}"
    xs = crng.standard_normal((tg, K)).astype(np.float32)
    xa = q8_ref(xs).astype(np.float64) if q8 else xs.astype(np.float64)
    Wa = sdeq(an).astype(np.float64)
    save(tag + "_x", xs); save(tag + "_wa", sraw(an))
    wt = ty(sraw(an)); sd, sa, st = ssplit(an, tag, "wa")
    decl = f'  %wa = check.file.read.npy path("{tag}_wa.npy") : {wt}\n' + sd
    wargs, wtys = "%wa" + sa, wt + st
    if sw == 1:
        Wb = sdeq(bn).astype(np.float64)
        ys = [ffn_act(xa @ Wa.T) * (xa @ Wb.T)]
    elif sw == 2:
        Wb = sdeq(bn).astype(np.float64)
        ys = [xa @ Wa.T, xa @ Wb.T]
    else:
        ys = [xa @ Wa.T]
    if sw:
        save(tag + "_wb", sraw(bn)); bt = ty(sraw(bn)); sd2, sa2, st2 = ssplit(bn, tag, "wb")
        decl += f'  %wb = check.file.read.npy path("{tag}_wb.npy") : {bt}\n' + sd2
        wargs += ", %wb" + sa2; wtys += ", " + bt + st2
    yt = f"tensor<{tg}x{n}xf32>"
    outs = []
    for i, y in enumerate(ys):
        save(f"{tag}_e{i}", y.astype(np.float32))
        decl += f'  %e{i} = check.file.read.npy path("{tag}_e{i}.npy") : {yt}\n  %y{i} = check.generate.fill value(0.0) : {yt}\n'
        outs.append(f"%y{i}")
    xt = f"tensor<{tg}x{2 * K}xi8>" if q8 else f"tensor<{tg}x{K}xf32>"
    quant = (f"  %xq = check.generate.fill value(0) : {xt}\n"
             f"  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, {xt})\n") if q8 else ""
    xv = "%xq" if q8 else "%x"
    tol = "atol(3.0e-3) rtol(3.0e-3)" if sw == 1 else "atol(2.0e-3) rtol(2.0e-3)"
    checks = "".join(f"  check.expect.close actual(%y{i}) expected(%e{i}) {tol} nan(different) : {yt}\n" for i in range(len(ys)))
    return f"""check.case public @{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({K}) : index
  %acc = check.literal value(0) : i32
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
{decl}{quant}  kernel.launch @{kern}[%n, %t](%n, %t, %acc, {xv}, {wargs}, {", ".join(outs)}) : [index, index](index, index, i32, {xt}, {wtys}, {", ".join([yt] * len(ys))})
{checks}  check.return
}}
"""


if True:   # coverage: a case for every kernel the package launches
    _crng = np.random.default_rng(11)
    def _cover(_k, _m):
        _c = mv_cover_case(_k, _m, _crng)
        if _c:
            cases.append(_c)
        else:
            print(f"coverage: no {_m['fmt']} tensor with K={_m['K']} maps to {_k}")
    for _k in sorted(pkg_launched() - cases_launched()):
        _m = MV_NAME.match(_k)
        if not _m or (_m["q8"] and _m["fmt"] not in IQ_FMTS):
            continue
        kt_section((_k, "g_quant_q8") if _m["q8"] else (_k,), lambda: _cover(_k, _m))
    import ktest_spec  # noqa: E402  speculative-decoding bookkeeping (token info, spec rows / acceptance, the MTP drafter's kernels)
    cases += ktest_spec.cases(_pkg_llm_text(), save, np.random.default_rng(13), KS)
    import ktest_couple  # noqa: E402  coupled / sampled drafts (HRX-like draft-1129): chain vs target draw, the verifier's record form, rejection rows
    cases += ktest_couple.cases(_pkg_llm_text(), save, np.random.default_rng(1129), KS, cfg)
    _todo = pkg_launched() - cases_launched()
    _brng = np.random.default_rng(17)
    import ktest_more  # noqa: E402  norms, MoE router / combine / inputs, the Gemma 4 assistant's kernels, read off the package's kernels
    cases += ktest_more.cases(_pkg_llm_text(), save, np.random.default_rng(19), KS)
    if "g_row_scale_f16_live" in _todo or "g_row_scale_f16_live_lv" in _todo:
        # g_row_scale_f16_live: g_row_scale_f16 (the GEMM A operand) whose padding rows (info word 2 = 0) get scale 0 and a zero f16 row
        _rk = cfg["ffn"] if isinstance(cfg.get("ffn"), int) else H
        _rx = (_brng.standard_normal((4, _rk)) * np.array([[1e-3], [1.0], [3e5], [2.0]])).astype(np.float32)
        for _sfx, _live in (("", np.array([1, 0, 1, 1], np.int32)), ("_all", np.ones(4, np.int32))):   # _all: the K_lv clone's reference
            _ri = np.zeros((4, 4), np.int32); _ri[:, 2] = _live
            _re = np.clip(np.frexp(np.abs(_rx).max(1))[1] - 1 - 13, 0, 100)
            _rs = (np.stack([2.0 ** -_re, 2.0 ** _re], 1) * _live[:, None]).astype(np.float32)
            for _n, _a in [("rsl_x", _rx), (f"rsl_i{_sfx}", _ri), (f"rsl_s{_sfx}", _rs), (f"rsl_h{_sfx}", pfpad((_rx * _rs[:, :1]).astype(np.float16), 0))]:
                save(_n, _a)
            cases.append(f"""check.case public @row_scale_f16_live{_sfx} {{
  %rows = check.literal value(4) : index
  %k = check.literal value({_rk}) : index
  %info = check.file.read.npy path("rsl_i{_sfx}{KS}.npy") : tensor<4x4xi32>
  %x = check.file.read.npy path("rsl_x{KS}.npy") : tensor<4x{_rk}xf32>
  %es = check.file.read.npy path("rsl_s{_sfx}{KS}.npy") : tensor<4x2xf32>
  %eh = check.file.read.npy path("rsl_h{_sfx}{KS}.npy") : tensor<4x{_rk + _PFPAD}xf16>
  %s = check.generate.fill value(0.0) : tensor<4x2xf32>
  %h = check.generate.fill value(0.0) : tensor<4x{_rk + _PFPAD}xf16>
  kernel.launch @g_row_scale_f16_live[%rows](%rows, %info, %k, %x, %s, %h) : [index](index, tensor<4x4xi32>, index, tensor<4x{_rk}xf32>, tensor<4x2xf32>, tensor<4x{_rk + _PFPAD}xf16>)
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<4x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(0.0) rtol(1.0e-3) nan(different) : tensor<4x{_rk + _PFPAD}xf16>
  check.return
}}
""")
    import ktest_variants  # noqa: E402  K_lv variants from their direct kernels' cases; kt_ copies of kernels a case root cannot run
    _lib = _pkg_llm_text() or ""
    _todo = pkg_launched() - cases_launched()
    _helpers = ""
    if ("g_silu_mul" in _todo or "g_silu_mul_lv" in _todo) and _lib:
        # SwiGLU g_silu_mul (f = silu(f) * u in place) proves its vector bound only for the program's constant width: a kt_ copy with it
        _FW = max(cfg["ffn"]) if isinstance(cfg["ffn"], list) else cfg["ffn"]
        _copies = [ktest_variants.width_copy(_lib, k, _FW) for k in ("g_silu_mul", "g_silu_mul_lv") if k in _todo]
        if all(_copies) and "g_silu_mul" in _todo:
            _helpers = "".join(_copies)
            cases += _copies
            _f = (2 * _brng.standard_normal((3, _FW))).astype(np.float32); _u = _brng.standard_normal((3, _FW)).astype(np.float32)
            save("smc_f", _f); save("smc_u", _u); save("smc_y", (ffn_act(_f.astype(np.float64)) * _u).astype(np.float32))
            cases.append(f"""check.case public @silu_mul_const {{
  %t = check.literal value(3) : index
  %n = check.literal value({_FW}) : index
  %f = check.file.read.npy path("smc_f{KS}.npy") : tensor<3x{_FW}xf32>
  %u = check.file.read.npy path("smc_u{KS}.npy") : tensor<3x{_FW}xf32>
  %e = check.file.read.npy path("smc_y{KS}.npy") : tensor<3x{_FW}xf32>
  kernel.launch @kt_g_silu_mul[%t](%t, %n, %f, %u) : [index](index, index, tensor<3x{_FW}xf32>, tensor<3x{_FW}xf32>)
  check.expect.close actual(%f) expected(%e) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{_FW}xf32>
  check.return
}}
""")
    # SWMIX_EPI (gen_llm.lin_up_silu, HRX-like static-1127/swmix): g_mv_<fmt>_k<K>_silu[_t<TG>]_q8 is the up matvec of a mixed-format
    # FFN whose store writes silu(gate) * up over the gate rows. Recurrence it guards: a fused epilogue that rounds differently from
    # the switch-off chain (gate matvec, up matvec, g_silu_mul), which changes served tokens. @swmix_<kernel>: on a layer whose up has
    # the kernel's format and whose gate differs, the gate rows (the gate's own int8 kernel) through the fused up kernel must equal
    # the switch-off chain bit for bit (atol 0), at the kernel's token count and, for 4+ token kernels, one below it (dead tokens).
    _SWM = re.compile(r"^g_mv_(?P<fmt>[a-z0-9_]+?)_k(?P<K>\d+)_silu(?:_t(?P<tg>\d+))?_q8(?:_r(?P<R>\d+))?$")
    _swrng = np.random.default_rng(1127)
    _swk = sorted(k for k in pkg_launched() if _SWM.match(k))
    _swsaved = set()
    def _swpick(_k):
        """(layer, gate tensor, up tensor, rows n, K, tokens, gate kernel, plain up kernel) of fused up kernel _k (gen_llm.mv_name's rule)."""
        _m = _SWM.match(_k); fu, K, tg = _m["fmt"], int(_m["K"]), int(_m["tg"] or 1)
        li = next((i for i in range(cfg["layers"]) if f"blk.{i}.ffn_up.weight" in T and f"blk.{i}.ffn_gate.weight" in T
                   and T[f"blk.{i}.ffn_up.weight"].tensor_type.name.lower() == fu and int(T[f"blk.{i}.ffn_up.weight"].shape[0]) == K
                   and T[f"blk.{i}.ffn_gate.weight"].tensor_type.name.lower() not in (fu,) + tuple(SPLIT)
                   and T[f"blk.{i}.ffn_gate.weight"].tensor_type.name.lower() in IQ_FMTS), None)
        assert li is not None, f"swmix: no mixed-format layer with a {fu} up of K={K} for {_k}"
        gn, un = f"blk.{li}.ffn_gate.weight", f"blk.{li}.ffn_up.weight"
        fg, n = T[gn].tensor_type.name.lower(), int(T[un].shape[1])
        def nm(f, sfx):   # gen_llm.mv_name for an int8 kernel: rows from iq_r with the single-weight rule
            R = iq_r(n, K, tg, False, fmt=f)
            return f"g_mv_{f}_k{K}{sfx}" + (f"_t{tg}" if tg > 1 else "") + "_q8" + (f"_r{R}" if R != 16 else "")
        kg, ku = nm(fg, ""), nm(fu, "")
        assert nm(fu, "_silu") == _k, f"swmix: {_k} is not the rows rule's name ({nm(fu, '_silu')})"
        assert {kg, ku} <= set(kt_defined() or {kg, ku}), f"swmix: the reference kernels {kg} / {ku} are not in the package"
        return li, gn, un, n, K, tg, kg, ku
    def _swmix(_k, li, gn, un, n, K, tg, kg, ku):
        global _helpers
        if "@kt_g_silu_mul(" not in _helpers:
            _hc = ktest_variants.width_copy(_lib, "g_silu_mul", n)
            assert _hc, "swmix: no kt_ copy of g_silu_mul"
            _helpers += _hc; cases.append(_hc)
        if li not in _swsaved:
            save(f"swm_g{li}", raw(gn)); save(f"swm_u{li}", raw(un)); _swsaved.add(li)
        gt, ut = ty(raw(gn)), ty(raw(un))
        for t in sorted({tg, tg - 1} - {0}) if tg >= 4 else [tg]:
            tag = f"swm_{_k}_{t}"
            save(tag + "_x", _swrng.standard_normal((t, K)).astype(np.float32))
            wsig = lambda wt: f"[index, index](index, index, i32, tensor<{t}x{2 * K}xi8>, {wt}, tensor<{t}x{n}xf32>)"
            cases.append(f"""check.case public @swmix_{_k}{'' if t == tg else '_dead'} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({t}) : index
  %k = check.literal value({K}) : index
  %acc = check.literal value(0) : i32
  %wg = check.file.read.npy path("swm_g{li}{KS}.npy") : {gt}
  %wu = check.file.read.npy path("swm_u{li}{KS}.npy") : {ut}
  %x = check.file.read.npy path("{tag}_x{KS}.npy") : tensor<{t}x{K}xf32>
  %xq = check.generate.fill value(0) : tensor<{t}x{2 * K}xi8>
  %f = check.generate.fill value(0.0) : tensor<{t}x{n}xf32>
  %u = check.generate.fill value(0.0) : tensor<{t}x{n}xf32>
  %f2 = check.generate.fill value(0.0) : tensor<{t}x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{t}x{K}xf32>, tensor<{t}x{2 * K}xi8>)
  kernel.launch @{kg}[%n, %t](%n, %t, %acc, %xq, %wg, %f) : {wsig(gt)}
  kernel.launch @{ku}[%n, %t](%n, %t, %acc, %xq, %wu, %u) : {wsig(ut)}
  kernel.launch @kt_g_silu_mul[%t](%t, %n, %f, %u) : [index](index, index, tensor<{t}x{n}xf32>, tensor<{t}x{n}xf32>)
  kernel.launch @{kg}[%n, %t](%n, %t, %acc, %xq, %wg, %f2) : {wsig(gt)}
  kernel.launch @{_k}[%n, %t](%n, %t, %acc, %xq, %wu, %f2) : {wsig(ut)}
  check.expect.close actual(%f2) expected(%f) atol(0.0) rtol(0.0) nan(different) : tensor<{t}x{n}xf32>
  check.return
}}
""")
    for _k in _swk:
        _sp = _swpick(_k)
        kt_section((_k, _sp[6], _sp[7], "g_quant_q8", "g_silu_mul"), lambda: _swmix(_k, *_sp))
    cases += ktest_variants.listed_cases(real_cases(), _lib, pkg_launched() - cases_launched(), save, KS)
    cases += ktest_variants.clones(real_cases(), _lib + _helpers, pkg_launched() - cases_launched(), save, KS, lambda f: np.load(os.path.join(out, f)))
    for _k in sorted(pkg_launched() - cases_launched()):
        print(f"coverage: no case launches {_k}")


# Width equality, 16 tokens vs 8 + 8 (HRX-like E439 / q177, q178). Recurrence it guards: concurrent decode not bit-identical to
# solo. Two decoding streams make one 16-token verify epoch and run the t16 kernels (g_mv_*_t16_q8[_r32], g_head_mv_t16_q8[_p40])
# where one stream alone runs the t8 ones, so a t16 kernel that reduces a row in another order than its t8 sibling changes a
# served token. @weq_<t16 kernel>: one 16-row input as a concurrent epoch serves it (g_quant_q8 over 16 rows, the t16 kernel)
# and as two solo epochs do (each 8-row half quantized and launched alone, rows 0-7 and 8-15, the t8 kernel the rows rule
# gives that width: a t16 _r32 kernel meets its 16-row t8 sibling); every row equal at atol 0 (test_copy_rows takes the 16-row
# output's halves). Section 2's t16 == t1 cases launch the 1-token kernel over the 16-row quantization of section 2's
# tensors; these follow the served launches and also reach the kernels those tensors miss (swiglu, drafter widths, the
# proposal head). @weq_g_post_add_norm_rs: 16 rows vs 8 + 8 (gen_llm launches it at >= 17 tokens, the GEMM path). Each case
# has a _negcontrol twin: half b's input with one element moved by 1.0, so half b's comparison must FAIL (a blind comparison:
# a kernel that does not write, a buffer compared with itself). Own generator; appended after the coverage cases, so no other
# case's inputs or selection move.
def width_eq_cases():
    lib = _pkg_llm_text() or ""
    copy_rows = globals().get("COPY_ROWS")   # the flash section's test helper
    if not lib or not copy_rows:
        print("width_eq: no package llm.loom or no test_copy_rows (FLASH_TESTS=0): no weq_ cases")
        return
    exp = set(re.findall(r'^kernel\.def\b[^\n]*?\bexport\("([^"]+)"\)', lib, re.M))
    if not any('export("test_copy_rows")' in c for c in cases):
        cases.append(copy_rows)
    wr = np.random.default_rng(4390)
    wdecl = {}

    def weight(src, nm, key):   # (decl, launch args, launch types) of tensor NM as %KEY, its files saved once per tensor
        k_ = (id(src), nm, key)
        if k_ not in wdecl:
            f = f"weq_{len(wdecl)}"; a = src["raw"](nm); save(f + "_w", a)
            sd, sa, st = src["split"](nm, f, key)
            wdecl[k_] = (f'  %{key} = check.file.read.npy path("{f}_w.npy") : {ty(a)}\n' + sd, f"%{key}" + sa, ty(a) + st)
        return wdecl[k_]

    def halves(tag, a, neg_row):   # saves TAG_{x,xa,xb,xbn}: 16 rows, the halves, half b with element (NEG_ROW, 0) moved by 1.0
        save(tag + "_x", a); save(tag + "_xa", a[:8]); save(tag + "_xb", a[8:])
        n_ = a[8:].copy(); n_[neg_row, 0] += 1.0; save(tag + "_xbn", n_)

    def copy_cmp(v, wd, t16, t8, eq="close"):   # %v's rows 0-7 / 8-15 vs %va / %vb at atol 0
        out_ = f"  %wd_{v} = check.literal value({wd}) : index\n"
        for hh, s in (("a", 0), ("b", 8)):
            out_ += (f"  %{v}_{hh} = check.generate.fill value(0{'' if eq == 'equal' else '.0'}) : {t8}\n"
                     f"  kernel.launch @test_copy_rows[%t8](%t8, %wd_{v}, %s{s}, %t16, %{v}, %{v}_{hh}) : [index](index, index, index, index, {t16}, {t8})\n"
                     + (f"  check.expect.equal actual(%{v}_{hh}) expected(%{v}{hh}) : {t8}\n" if eq == "equal" else
                        f"  check.expect.close actual(%{v}_{hh}) expected(%{v}{hh}) atol(0.0) rtol(0.0) nan(different) : {t8}\n"))
        return out_

    def add(name, body, tag):
        cases.append(f"check.case public @{name} {{\n  %t16 = check.literal value(16) : index\n  %t8 = check.literal value(8) : index\n"
                     f"  %s0 = check.literal value(0) : index\n  %s8 = check.literal value(8) : index\n{body}  check.return\n}}\n")
        cases.append(negtwin(cases[-1], (f'path("{tag}_xb.npy")', f'path("{tag}_xbn.npy")')))

    # matvecs: every exported t16 kernel with a t8 sibling of its format, K and kind
    for k16 in sorted(exp):
        m = MV_NAME.match(k16)
        if not m or m["tg"] != "16" or (m["kind"] or "") not in ("", "_swiglu") or (m["q8"] and m["fmt"] not in IQ_FMTS):
            continue
        fmt, K, kind, q8 = m["fmt"], int(m["K"]), m["kind"] or "", bool(m["q8"])
        sw = 1 if kind else 0
        pick = mv_cover_pick(m)
        if pick is None:
            print(f"width_eq: no {fmt} tensor with K={K} for {k16}")
            continue
        # MV_ROWS_TABLE (HRX-like E800): each 8-token width the table sets also meets the t16 kernel at that width (its t8 kernel's
        # rows come from the table, the t16's from the rule): the exactness claim of a table row, at atol 0, on its own width.
        # Recurrence it guards: a rows choice that changes a row's summation order (concurrent verify != solo, EXACT vs live).
        widths = [pick] + [p_ for p_ in (mv_cover_pick(m, want_n=w_) for (f_, K_, s_, t_, w_) in sorted(mv_rows.TABLE)
                                        if q8 and (f_, K_, s_, t_) == (fmt, K, sw, 8) and w_ != pick[3]) if p_]
        for pick in widths:
            src, an, bn, n = pick
            R8 = iq_r(n, K, 8, sw, fmt=fmt) if q8 else pick_r(n, K, 8)
            k8 = f"g_mv_{fmt}_k{K}{kind}_t8" + ("_q8" if q8 else "") + (f"_r{R8}" if R8 != 16 else "")
            if k8 not in exp or n % 16:
                print(f"width_eq: {k16}: no t8 sibling {k8} exported (width {n})")
                continue
            tag = f"weq_{k16}" + (f"_n{n}" if pick is not widths[0] else "")
            halves(tag, wr.standard_normal((16, K)).astype(np.float32), 3)
            decl, wargs, wtys = weight(src, an, "wa")
            if bn:
                d2, a2, t2 = weight(src, bn, "wb"); decl += d2; wargs += ", " + a2; wtys += ", " + t2
            X = lambda r: f"tensor<{r}x{K}xf32>"
            XQ = (lambda r: f"tensor<{r}x{2 * K}xi8>") if q8 else X
            Y = lambda r: f"tensor<{r}x{n}xf32>"
            body = f"  %n = check.literal value({n}) : index\n  %k = check.literal value({K}) : index\n  %acc = check.literal value(0) : i32\n" + decl
            for v, r in (("", 16), ("a", 8), ("b", 8)):
                tv = "%t16" if r == 16 else "%t8"
                body += (f'  %x{v} = check.file.read.npy path("{tag}_x{v}.npy") : {X(r)}\n  %y{v} = check.generate.fill value(0.0) : {Y(r)}\n'
                         + (f"  %xq{v} = check.generate.fill value(0) : {XQ(r)}\n"
                            f"  kernel.launch @g_quant_q8[{tv}, %k]({tv}, %k, %x{v}, %xq{v}) : [index, index](index, index, {X(r)}, {XQ(r)})\n" if q8 else "")
                         + f"  kernel.launch @{k16 if r == 16 else k8}[%n, {tv}](%n, {tv}, %acc, %x{'q' if q8 else ''}{v}, {wargs}, %y{v}) : "
                           f"[index, index](index, index, i32, {XQ(r)}, {wtys}, {Y(r)})\n")
            add(tag, body + copy_cmp("y", n, Y(16), Y(8)), tag)

    # the int8 head: 16 spans (one token each) vs 8 + 8; logits and argmax partials. _p40: the proposal head's Q4_0 copy of
    # the whole head (g_prep_<fmt>_q4_0 at load), made here from the head's own bytes
    if HEAD_Q8 or VHEAD:
        CHH = (cfg["vocab"] + 127) // 128
        for suf in ("", "_p40"):
            k16, k8 = f"g_head_mv_t16_q8{suf}", f"g_head_mv_t8_q8{suf}"
            if k16 not in exp or k8 not in exp:
                continue
            if suf:
                nb = cfg["vocab"] * H // 32
                pk = f"g_prep_{HEAD_FMT}_q4_0"
                vm = re.search(rf"kernel\.launch @{k16}\[[^\n]*view<(\d+)xi8>", lib)
                pm = re.search(rf'export\("{pk}"\)[^\n]*\n(?:[^\n]*\n)*?\}} launch\(([^)]*)\)', lib)
                if VHEAD or not vm or int(vm.group(1)) != nb * 18 or not pm or pm.group(1).count("%") not in (4, 6):
                    print(f"width_eq: {k16}: not a whole-head Q4_0 copy from {pk}; no case")
                    continue
                w4t = f"tensor<{nb * 18}xi8>"
                wpre = (f"  %b4 = check.literal value({nb}) : index\n  %o4 = check.literal value(0) : i64\n  %w4 = check.generate.fill value(0) : {w4t}\n"
                        + (f"  %sp4 = check.literal value({nb}) : i64\n  kernel.launch @{pk}[%b4](%b4, %o4, %sp4, %o4, %w4, %w) : [index](index, i64, i64, i64, {w4t}, {hwt})\n"
                           if pm.group(1).count("%") == 6 else f"  kernel.launch @{pk}[%b4](%b4, %o4, %w4, %w) : [index](index, i64, {w4t}, {hwt})\n"))
                warg, wty = "%w4", w4t
            else:
                wpre = VQ_PREP.replace("{hwt}", hwt) if VHEAD else ""
                warg, wty = ("%wq", f"tensor<{VQB}xi8>") if VHEAD else ("%w", hwt)
            tag = f"weq_{k16}"
            halves(tag, wr.standard_normal((16, H)).astype(np.float32), 5)
            for S in (16, 8):
                hm = np.zeros(4 + 9 * S, np.int32); hm[0] = S
                for j in range(S):
                    hm[4 + 9 * j + 0] = 1; hm[4 + 9 * j + 4] = j; hm[4 + 9 * j + 6] = 1
                save(f"weq_hm{S}", hm)
            MT = lambda r: f"tensor<{4 + 9 * r}xi32>"
            HT, HQ = (lambda r: f"tensor<{r}x{H}xf32>"), (lambda r: f"tensor<{r}x{2 * H}xi8>")
            PT, LT = (lambda r: f"tensor<{r * CHH * 2}xi32>"), (lambda r: f"tensor<{r * CHH * 128}xf32>")
            body = (f"  %hk = check.literal value({H}) : index\n  %w = check.file.read.npy path(\"hd_w.npy\") : {hwt}\n" + wpre
                    + "".join(f'  %m{r} = check.file.read.npy path("weq_hm{r}.npy") : {MT(r)}\n' for r in (16, 8)))
            for v, r in (("", 16), ("a", 8), ("b", 8)):
                tv = "%t16" if r == 16 else "%t8"
                body += (f'  %x{v} = check.file.read.npy path("{tag}_x{v}.npy") : {HT(r)}\n  %xq{v} = check.generate.fill value(0) : {HQ(r)}\n'
                         f"  kernel.launch @g_quant_q8[{tv}, %hk]({tv}, %hk, %x{v}, %xq{v}) : [index, index](index, index, {HT(r)}, {HQ(r)})\n"
                         f"  %p{v} = check.generate.fill value(0) : {PT(r)}\n  %l{v} = check.generate.fill value(0.0) : {LT(r)}\n"
                         f"  kernel.launch @{k16 if r == 16 else k8}[{tv}]({tv}, {tv}, %m{r}, %xq{v}, {warg}, %p{v}, %l{v}) : "
                         f"[index](index, index, {MT(r)}, {HQ(r)}, {wty}, {PT(r)}, {LT(r)})\n")
            add(tag, body + copy_cmp("l", CHH * 128, LT(16), LT(8)) + copy_cmp("p", CHH * 2, PT(16), PT(8), "equal"), tag)

    # g_post_add_norm_rs (x += y or post-normed y; h = rmsnorm(x) * w_next; the f16 row scale): x, h and the scales per row.
    # The f16 rows (f16(h x scale) of the compared h and scale) are written but not compared (test_copy_rows copies F32 rows).
    pk = "g_post_add_norm_rs"
    sig = "%tokens_arg: index, %y: buffer, %w_post: buffer, %x: buffer, %w_next: buffer, %h: buffer, %scales: buffer, %h16: buffer"
    pd = re.search(rf'export\("{pk}"\)(?:[^\n]*\n)*?\}} launch\(([^)]*)\)(?:[^\n]*\n)*?[^\n]*view<\[%tokens\]x(\d+)x(\d+)xf16>', lib)
    if pd and pd.group(1) == sig:
        W16 = int(pd.group(2)) * int(pd.group(3))
        tag = "weq_pan"
        halves(tag, (wr.standard_normal((16, H)) * 3).astype(np.float32), 2)   # y
        px = (wr.standard_normal((16, H)) * 10).astype(np.float32)
        save(tag + "_px", px); save(tag + "_pxa", px[:8]); save(tag + "_pxb", px[8:])
        save(tag + "_wp", (1 + 0.1 * wr.standard_normal(H)).astype(np.float32)); save(tag + "_wn", wr.standard_normal(H).astype(np.float32))
        R_ = lambda r, w=H: f"tensor<{r}x{w}xf32>"
        body = (f'  %wp = check.file.read.npy path("{tag}_wp.npy") : tensor<{H}xf32>\n  %wn = check.file.read.npy path("{tag}_wn.npy") : tensor<{H}xf32>\n')
        for v, r in (("", 16), ("a", 8), ("b", 8)):
            tv = "%t16" if r == 16 else "%t8"
            body += (f'  %x{v} = check.file.read.npy path("{tag}_x{v}.npy") : {R_(r)}\n  %z{v} = check.file.read.npy path("{tag}_px{v}.npy") : {R_(r)}\n'
                     f"  %h{v} = check.generate.fill value(0.0) : {R_(r)}\n  %s{v} = check.generate.fill value(0.0) : {R_(r, 2)}\n"
                     f"  %q{v} = check.generate.fill value(0.0) : tensor<{r}x{W16}xf16>\n"
                     f"  kernel.launch @{pk}[{tv}]({tv}, %x{v}, %wp, %z{v}, %wn, %h{v}, %s{v}, %q{v}) : "
                     f"[index](index, {R_(r)}, tensor<{H}xf32>, {R_(r)}, tensor<{H}xf32>, {R_(r)}, {R_(r, 2)}, tensor<{r}x{W16}xf16>)\n")
        add("weq_g_post_add_norm_rs", body + copy_cmp("z", H, R_(16), R_(8)) + copy_cmp("h", H, R_(16), R_(8)) + copy_cmp("s", 2, R_(16, 2), R_(8, 2)), tag)
    elif f'export("{pk}")' in lib:
        print(f"width_eq: {pk}: launch signature or f16 row width not recognized; no case")


def split_vzero_cases():
    """KV8_SPLIT_VZERO's red / green (HRX-like E441 / E444). Recurrence: g_attention_split and g16_attention_split_listed
    select only the SCORE of a key past the token's range; the V of the 1-15 unwritten slots after the token's last key in its
    16-key page block was still loaded and multiplied by p = +0, so NaN / Inf bytes there reached the output (0 x NaN = NaN).
    stale_kv_flash_nan / _inf caught it only through an 8-token run (E441); no case launched the served prefill fallback
    (g16_attention_split_listed) or a decode / verify token below 2,048 visible keys whose last key is a page's first slot
    (stale_kv_vsplit's split tokens end on a fully written page, E444). Each case: the clean run (E88's 0x3C fill) vs numpy,
    every SKV_POISON fill == clean at atol 0, and a _nan_negcontrol (NaN in one WRITTEN V slot that all of row 0's live tokens
    read: the output must change, or the comparison is blind). Own generators: no other case's inputs move.
      @stale_kv_split_listed_<fill>: an epoch of 16 tokens, row 0 at 76-80 and row 1 at 30-33 (runs < 9: every token is the
        listed fallback's; 80 and 32 are first slots of a page) and 7 dead padding tokens, as served: g_attention_fallback_list,
        then ktn_ copies of g16_attention_split_listed and g16_attention_combine_listed over its list (the package's kernels
        with the count as an index; ktn_ is not counted as their test, so the listed_cases clones stay as they are).
      @stale_kv_split_decode_<fill>: the decode / verify branch as served (g_attention_split, g_attention_vsplit when the package
        has it, g_attention_combine), 4 rows below 2,048 visible keys: decode at 64 and 1040 (page-first), a 4-token verify span
        400-403 (400 page-first), decode at 100 (mid-page), 25 dead padding tokens.
    The rows share physical pages for their full (written) pages and own the page of their last position; spare pages are
    unwritten. Expected: FAIL on kernels without the guard (pkg-e379), PASS with it (KV8, or KV8_SPLIT_VZERO=1 on f16 KV)."""
    def layout(last, spare, seed):
        R = len(last); r_ = np.random.default_rng(seed)
        nsh = max(p // 16 for p in last); npg = nsh + R + spare; blocks = nsh + 2
        perm = r_.permutation(npg); shared, own, spr = perm[:nsh], perm[nsh:nsh + R], perm[nsh + R:]
        maps = np.zeros((R, blocks), np.int32)
        for r, p in enumerate(last):
            lp = p // 16; maps[r, :lp] = shared[:lp]; maps[r, lp] = own[r]; maps[r, lp + 1:] = spr[r % spare]
        phys = lambda r, pos: maps[r, np.asarray(pos) // 16] * 16 + np.asarray(pos) % 16
        written = np.zeros(npg * 16, bool)
        for r, p in enumerate(last):
            written[phys(r, np.arange(p + 1))] = True
        orig = np.zeros(10 * R + R * blocks, np.int32)
        for r in range(R):
            orig[r * 10 + 8] = (10 * R + r * blocks) * 4
        orig[10 * R:] = maps.reshape(-1)
        planes = (r_.standard_normal((2, npg * 16, KVH, D)) * 0.5).astype(np.float16)
        return planes, written, phys, orig, blocks * 16, npg * 16, r_

    def reference(q, info, phys, seen, gate):
        G_ = QH // KVH; att = np.zeros(q.shape)
        for i in np.flatnonzero(info[:, 2]):
            ks = phys(info[i, 0], np.arange(info[i, 1] + 1))
            for hh in range(QH):
                k_, v_ = seen[0, ks, hh // G_].astype(np.float64), seen[1, ks, hh // G_].astype(np.float64)
                sc = k_ @ q[i, hh].astype(np.float64) / np.sqrt(D); pr = np.exp(sc - sc.max())
                att[i, hh] = pr @ v_ / pr.sum()
        return (att.reshape(len(q), -1) * gate_mul(gate)).astype(np.float32)

    def emit(name, pfx, NT, ctx, pool, RT, AR, run, extra=""):
        OT, IT = f"tensor<{NT}x{QH * D}xf32>", f"tensor<{NT}x4xi32>"
        for fill in SKV_POISON:
            cases.append(f"""check.case public @{name}_{fill} {{
  %t = check.literal value({NT}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %q = check.file.read.npy path("{pfx}_q.npy") : {OT}
  %g = check.file.read.npy path("{pfx}_g.npy") : {OT}
  %info = check.file.read.npy path("{pfx}_info.npy") : {IT}
  %orig = check.file.read.npy path("{pfx}_orig.npy") : {RT}
  %eo = check.file.read.npy path("{pfx}_o.npy") : {OT}
{extra}""" + run("C", "clean") + run("P", fill) +
                f"  check.expect.close actual(%oC) expected(%eo) atol(5.0e-3) rtol(5.0e-3) nan(different) : {OT}\n"
                f"  check.expect.close actual(%oP) expected(%oC) atol(0.0) rtol(0.0) nan(different) : {OT}\n  check.return\n}}\n")
            if fill == "nan":
                nan_case = cases[-1]
        cases.append(negtwin(nan_case, (f'path("{pfx}_arena_nan.npy")', f'path("{pfx}_arena_neg.npy")')))

    def save_all(pfx, arenas, **arrays):
        for nn, a in list(arrays.items()) + [(f"arena_{k}", a) for k, a in arenas.items()]:
            save(f"{pfx}_{nn}", a)

    lib = _pkg_llm_text() or ""
    # (a) the served prefill fallback: g16_attention_split_listed (16 splits) + its combine, over g_attention_fallback_list's list
    import ktest_variants as _vz_kv
    cps = {k: _vz_kv.listed_copy(lib, k) for k in ("g16_attention_split_listed", "g16_attention_combine_listed")}
    if all(cps.values()):
        for k, c in cps.items():
            assert c.count(f"kt_{k}") == 2, f"split_vzero: copy of {k} not recognized"
            cases.append(c.replace(f"kt_{k}", f"ktn_{k}"))
        planes, written, phys, orig, ctx, pool, r_ = layout([80, 33], 3, 4441)
        arenas, seen = skv_arenas(planes, written, int(phys(0, 50)))   # negcontrol: V of row 0's key 50 (read by 76-80)
        NT, S = 16, 16
        info = np.zeros((NT, 4), np.int32)
        info[:5, :3] = [(0, 76 + i, 1) for i in range(5)]; info[5:9, :3] = [(1, 30 + i, 1) for i in range(4)]
        assert not flash_covered(info).any(), "stale_kv_split_listed: a token the flash kernels take"
        q = np.zeros((NT, QH, D), np.float32); q[:9] = r_.standard_normal((9, QH, D)).astype(np.float32)
        g = np.full((NT, QH * D), 30.0, np.float32)
        save_all("svz_l", arenas, q=q.reshape(NT, -1), g=g, info=info, orig=orig, o=reference(q, info, phys, seen, g))
        OT, IT, LT, RT, AR = f"tensor<{NT}x{QH * D}xf32>", f"tensor<{NT}x4xi32>", f"tensor<{NT}xi32>", f"tensor<{len(orig)}xi32>", kv_arena_ty(pool)
        PA, PM = f"tensor<{NT * QH * S * D}xf32>", f"tensor<{NT * QH * S * 2}xf32>"

        def run_l(x, fill):
            return (f'  %arena{x} = check.file.read.npy path("svz_l_arena_{fill}.npy") : {AR}\n'
                    f"  %pacc{x} = check.generate.fill value(0.0) : {PA}\n  %pml{x} = check.generate.fill value(0.0) : {PM}\n"
                    f"  %o{x} = check.generate.fill value(0.0) : {OT}\n" + list_launch("%t", NT, "%info", x) +
                    f"  kernel.launch @ktn_g16_attention_split_listed[%t](%t, %flist{x}, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena{x}, %pacc{x}, %pml{x}) : [index](index, {LT}, index, i32, index, index, {OT}, {IT}, {RT}, {AR}, {PA}, {PM})\n"
                    f"  kernel.launch @ktn_g16_attention_combine_listed[%t](%t, %flist{x}, %sliding, %info, %pacc{x}, %pml{x}, %g, %o{x}) : [index](index, {LT}, i32, {IT}, {PA}, {PM}, {OT}, {OT})\n")
        emit("stale_kv_split_listed", "svz_l", NT, ctx, pool, RT, AR, run_l)
    else:
        print("split_vzero: the package has no g16_attention_split_listed / g16_attention_combine_listed; no listed case")
    # (b) decode / verify below 2,048 visible keys: the program's decode branch (split, vsplit, combine)
    planes, written, phys, orig, ctx, pool, r_ = layout([64, 1040, 403, 100], 3, 4442)
    arenas, seen = skv_arenas(planes, written, int(phys(0, 10)))   # negcontrol: V of row 0's key 10 (read by its token at 64)
    NT, S = 32, 64
    info = np.zeros((NT, 4), np.int32)
    info[:7, :3] = [(0, 64, 1), (1, 1040, 1)] + [(2, 400 + i, 1) for i in range(4)] + [(3, 100, 1)]
    q = np.zeros((NT, QH, D), np.float32); q[:7] = r_.standard_normal((7, QH, D)).astype(np.float32)
    g = np.full((NT, QH * D), 30.0, np.float32)
    tl = np.zeros(NT, np.int32)   # vsplit's old tile list (unread by the self-listing kernel; the program passes %info)
    save_all("svz_d", arenas, q=q.reshape(NT, -1), g=g, info=info, orig=orig, tiles=tl, o=reference(q, info, phys, seen, g))
    OT, IT, TT, RT, AR = f"tensor<{NT}x{QH * D}xf32>", f"tensor<{NT}x4xi32>", f"tensor<{NT}xi32>", f"tensor<{len(orig)}xi32>", kv_arena_ty(pool)
    PA, PM = f"tensor<{NT * QH * S * D}xf32>", f"tensor<{NT * QH * S * 2}xf32>"
    vs = 'export("g_attention_vsplit")' in lib

    def run_d(x, fill):
        return (f'  %arena{x} = check.file.read.npy path("svz_d_arena_{fill}.npy") : {AR}\n'
                f"  %pacc{x} = check.generate.fill value(0.0) : {PA}\n  %pml{x} = check.generate.fill value(0.0) : {PM}\n"
                f"  %o{x} = check.generate.fill value(0.0) : {OT}\n"
                f"  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena{x}, %pacc{x}, %pml{x}) : [index](index, index, i32, index, index, {OT}, {IT}, {RT}, {AR}, {PA}, {PM})\n"
                + (f"  kernel.launch @g_attention_vsplit[%t](%t, %layer, %sliding, %ctx, %pool, %q, %pml{x}, %info, %tiles, %orig, %arena{x}, %pacc{x}) : [index](index, index, i32, index, index, {OT}, {PM}, {IT}, {TT}, {RT}, {AR}, {PA})\n" if vs else "")
                + f"  kernel.launch @g_attention_combine[%t](%t, %sliding, %info, %pacc{x}, %pml{x}, %g, %o{x}) : [index](index, i32, {IT}, {PA}, {PM}, {OT}, {OT})\n")
    emit("stale_kv_split_decode", "svz_d", NT, ctx, pool, RT, AR, run_d,
         f'  %tiles = check.file.read.npy path("svz_d_tiles.npy") : {TT}\n' if vs else "")


if not KS and os.environ.get("SPLIT_VZERO_TESTS", "1") == "1":
    split_vzero_cases()   # HRX-like E441 / E444: unwritten slots after a token's last key in the split kernels' last block


if not KS and os.environ.get("WIDTH_EQ_TESTS", "1") == "1":
    width_eq_cases()
if flash2_deep_from(cfg):   # gen_llm.py launches the deep pairs' kernel after every one-tile prefill flash launch
    cases = [re.sub(r"^( *)kernel\.launch @g_attention_flash2\[(.*)$", r"\g<0>\n\1kernel.launch @g_attention_flash2_deep[\2", c,
                    flags=re.M) for c in cases] + DEEP_CASES   # these launch the two kernels as they test them
# Layers with fewer query heads (cfg layer_heads) run gen_llm.py's _h<heads> attention kernels: this script's attention
# chain and flash cases at that head count, from a child run whose kernels, cases and files take the suffix.
if KS:
    cases = [re.sub(r"check\.case public @(\w+) \{", rf"check.case public @\1{KS} {{", re.sub(
        r"@(g_qk_rope_store|g_attention_split|g_attention_combine|g_gate_heads|g_attention_flash2(?:_deep|_partial)?)\[", rf"@\1{KS}[", c))
        .replace('.npy")', f'{KS}.npy")') for c in cases if re.match(r"\s*check\.case public @(attention_chain|attention_span|flash_prefill)", c)]
for h in sorted(set(cfg.get("layer_heads") or []) - {QH}):
    hc = os.path.join(out, f"cfg_h{h}.json"); json.dump(dict(cfg, heads=h, layer_heads=None), open(hc, "w"))
    import subprocess
    subprocess.run([sys.executable, os.path.abspath(__file__), hc, out], check=True,
                   env=dict(os.environ, KTEST_HEADS_SFX=f"_h{h}", GEMM_TESTS="0", DRAFTER_TESTS="0", MOE_TESTS="0"))
    cases.append(open(os.path.join(out, f"cases_h{h}.loom-test")).read())
    os.remove(hc); os.remove(os.path.join(out, f"cases_h{h}.loom-test"))
# Known defects (run_kernel_tests.sh reads known_defects.json beside the cases): a tagged case may fail on an expectation ('KNOWN-FAIL
# (id)') without failing the run; one that passes fails the run ('KNOWN-DEFECT NOW PASSES'), so a tag cannot outlive its defect.
# E444 (HRX-like E441 / E444): the split kernels multiply the V of unwritten slots after a token's last key by p = +0; the poison
# fills that are non-finite after dequant (nan, inf; negzero stays finite and passes) fail on a package built without the guard
# (KV8: always on since the switch census 11-25; f16 KV: KV8_SPLIT_VZERO=1) and are required with it (the generator runs with the
# package's switches, common/ktest.sh). Negative controls are never tagged (the runner keeps their must-fail rule anyway).
KNOWN_DEFECTS = {"E444": ("" if os.environ.get("KV8", "0") == "1" or os.environ.get("KV8_SPLIT_VZERO", "0") == "1" else
                          "stale_kv_flash_nan stale_kv_flash_inf stale_kv_split_listed_nan stale_kv_split_listed_inf "
                          "stale_kv_split_decode_nan stale_kv_split_decode_inf").split()}
text = "\n".join(cases)
_total = len(re.findall(r"(?m)^check\.case public @", text))
if KT_ONLY is not None:
    print(f"selected generation: skipped {len(KT_SKIPPED)} sections (" + "; ".join(",".join(sorted(k)) for k in KT_SKIPPED[:3])
          + (" ..." if len(KT_SKIPPED) > 3 else "") + ")")
    text, _lines = ktest_select.finish_selection(text, KT_ONLY, kt_defined(), child=bool(KS))   # exit 3: refused (full suite)
    print("\n".join(_lines))
    cases = [text]
if not KS:
    _have = set(re.findall(r"(?m)^check\.case public @(\w+) \{", "\n".join(cases)))
    json.dump({n: ref for ref, ns in KNOWN_DEFECTS.items() for n in ns if n in _have},
              open(os.path.join(out, "known_defects.json"), "w"), indent=1, sort_keys=True)
# hrx-loom 0.1.0: float comparison is check.expect.approximate with the actual and expected types.
text = re.sub(r"check\.expect\.close (actual\(.*\)) : (.*)$", r"check.expect.approximate \1 : \2, \2", "\n".join(cases), flags=re.M)
open(os.path.join(out, f"cases{KS}.loom-test"), "w", newline="\n").write(text)
if not KS:   # the scope run_kernel_tests.sh prints ('ktest scope: ...'; a go-live verdict needs full: HRX-like ktest_verdict.sh)
    ktest_select.write_scope(out, len(re.findall(r"(?m)^check\.case public @", text)), _total)   # scope from os.environ (section switches)
if KT_ONLY is not None and not KS:   # the inputs of the cases left out (the sections that ran anyway wrote them)
    _used = set(re.findall(r'path\("([^"]+)"\)', text))
    _drop = [f for f in os.listdir(out) if f.endswith(".npy") and f not in _used]
    for f in _drop:
        os.remove(os.path.join(out, f))
    print(f"selected generation: removed {len(_drop)} input files no kept case reads")
print("wrote", len(re.findall(r"(?m)^check\.case public @", text)), "cases")
