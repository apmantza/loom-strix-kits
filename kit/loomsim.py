"""A small simulator of Loom kernel text for the kit's static value tests (HRX-like E275): runs a kernel's launch body for each workgroup
with all its lanes at once (numpy arrays over the lanes), in float32, so a generated kernel can be compared with a reference without a
GPU (loom-run has no CPU device here). It covers the ops the kit's scalar / per-lane kernels use, and refuses anything else (an unknown
line raises): a kernel it cannot run is not silently passed.

Semantics: lanes execute statement by statement together, so a barrier is a no-op (no lane runs ahead); scf.if masks stores and
yields; scf.for runs while any active lane is inside its own bounds (bounds may differ per lane); subgroup ops act on 32-lane groups,
workgroup reductions on all lanes; LDS (buffer.alloca<workgroup>) is per workgroup. Values: f32 math in float32, index math in int64.
Transcendentals use numpy (exp, log, tanh, sqrt, logistic), so results equal the GPU's only to the <afn> functions' error: compare
with a tolerance unless the kernel uses only + - * / (then float32 results are bit-exact for a fixed operation order).

usage: run(text, buffers, scalars, grid, wg_size) where buffers maps launch buffer names to numpy arrays (modified in place),
scalars maps launch index / scalar argument names to ints, grid is (x, y, z) workgroups, wg_size the lanes per workgroup."""
import re

import numpy as np

f32 = np.float32
TY = {"f32": np.float32, "f16": np.float16, "i32": np.int32, "i8": np.int8, "i64": np.int64, "bf16": np.uint16}   # bf16 kept as raw words


def _blocks(lines):
    """nest the lines into (head, body, else_body) blocks by braces"""
    out, i = [], 0

    def parse(i):
        items = []
        while i < len(lines):
            ln = lines[i]
            if ln == "}" or ln.startswith("} else"):
                return items, i
            if ln.endswith("{"):
                body, i = parse(i + 1)
                els = None
                if lines[i].startswith("} else"):
                    els, i = parse(i + 1)
                items.append((ln, body, els))
                i += 1
            else:
                items.append(ln)
                i += 1
        return items, i
    out, _ = parse(0)
    return out


def _dims(spec, env):
    parts = spec.split("x")
    dims, ty = [], parts[-1]
    for p in parts[:-1]:
        dims.append(int(env[p[2:-1]][0]) if p.startswith("[%") else int(p))
    return dims, ty


def _i32(a):
    """wrap to signed 32 bits (i32 arithmetic on the int64 lane arrays)"""
    a = np.asarray(a, np.int64) & 0xFFFFFFFF
    return np.where(a >= 1 << 31, a - (1 << 32), a)


def _funcs(text):
    """{name: (argument names, body tree)} of the `func.def inline` functions in TEXT (a kernel calls them by name)."""
    out = {}
    for m in re.finditer(r"(?ms)^func\.def inline @(\w+)\((.*?)\) -> \(.*?\) \{\n(.*?)^\}", text):
        args = [a.split(":")[0].strip()[1:] for a in m.group(2).split(",") if a.strip()]
        out[m.group(1)] = (args, _blocks([ln.strip() for ln in m.group(3).splitlines() if ln.strip() and not ln.strip().startswith("//")]))
    return out


class AccessError(Exception):
    """an active lane accessed a view outside its buffer (run(..., check_access=True))"""


class Sim:
    def __init__(self, text, buffers, scalars, wg_size, funcs="", check_access=False):
        launch = text[text.index("} launch(") + len("} launch("):]
        sig, body = launch.split(") {", 1)
        self.args = [a.split(":")[0].strip()[1:] for a in sig.split(",") if a.strip()]
        body = body[:body.rindex("kernel.return")]
        self.tree = _blocks([ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("//")])
        self.buffers, self.scalars, self.N = buffers, scalars, wg_size
        self.funcs, self.alias = _funcs(funcs), {}
        self.check_access = check_access

    def bounds(self, name, arr, flat, mask, n=1):
        """check_access (Loom's --sanitizer=access, on the simulator): an active lane's access outside its view's buffer raises.
        Without it, loads clip into the buffer (a value test, not a bounds test)."""
        if self.check_access:
            bad = mask & ((flat < 0) | (flat + n > arr.size))
            if bad.any():
                i = int(np.nonzero(bad)[0][0])
                raise AccessError(f"loomsim access: view %{name} element {int(flat[i])} (+{n}) outside its buffer's {arr.size} "
                                  f"elements, workgroup {self.wg}, lane {i}")

    def run(self, grid):
        for z in range(grid[2]):
            for y in range(grid[1]):
                for x in range(grid[0]):
                    env = {a: np.full(self.N, self.scalars[a]) for a in self.args if a in self.scalars}
                    self.wg, self.lds, self.views = (x, y, z), {}, {}
                    self.block(self.tree, env, np.ones(self.N, bool))

    # -- helpers --
    def val(self, env, tok):
        tok = tok.strip()
        if tok.startswith("%"):
            return env[tok[1:]]
        return np.full(self.N, int(tok))

    def mem(self, name, idx, env):
        """(flat array, flat index per lane) of view `name` at index tokens idx"""
        buf, dims, off = self.views[name]
        flat = np.zeros(self.N, np.int64)
        for d, t in zip(dims, idx):
            flat = flat * d + self.val(env, t)
        return buf, flat + off

    def block(self, items, env, mask):
        for it in items:
            if isinstance(it, tuple):
                self.compound(it, env, mask)
            else:
                self.stmt(it, env, mask)

    def compound(self, it, env, mask):
        head, body, els = it
        m = re.match(r"(?:(%[\w, %]+) = )?scf\.if %(\w+)", head)
        if m:
            c = env[m.group(2)].astype(bool)
            res = [r.strip()[1:] for r in m.group(1).split(",")] if m.group(1) else []
            # a branch no active lane takes is not run (its calls may need inputs the other lanes never provide)
            y1 = self.block_yield(body, env, mask & c) if (mask & c).any() or els is None and res else None
            y0 = self.block_yield(els, env, mask & ~c) if els is not None and ((mask & ~c).any() or y1 is None) else None
            y1 = y0 if y1 is None else y1
            y0 = y1 if y0 is None else y0
            for k, r in enumerate(res):
                env[r] = np.where(c if y1[k].ndim == 1 else c[:, None], y1[k], y0[k])
            return
        m = re.match(r"(?:(%[\w, %]+) = )?scf\.for %(\w+) = \[%(\w+) to %(\w+) step %(\w+)\]\s*(?:\((.*)\) -> \(.*\))?\s*\{$", head)
        if m:
            res = [r.strip()[1:] for r in m.group(1).split(",")] if m.group(1) else []
            iv, lo, hi, st = m.group(2), env[m.group(3)].copy(), env[m.group(4)], env[m.group(5)]
            carried = []
            if m.group(6):
                for a in m.group(6).split(","):
                    n, init = a.split("=")
                    carried.append(n.strip()[1:])
                    env[n.strip()[1:]] = env[init.split(":")[0].strip()[1:]].copy()
            cur = lo
            while True:
                act = mask & (cur < hi)
                if not act.any():
                    break
                env[iv] = cur.copy()
                ys = self.block_yield(body, env, act)
                for k, n in enumerate(carried):
                    env[n] = np.where(act if ys[k].ndim == 1 else act[:, None], ys[k], env[n])
                cur = np.where(act, cur + st, cur)
            for k, r in enumerate(res):
                env[r] = env[carried[k]]
            return
        raise SystemExit(f"loomsim: unknown block {head!r}")

    def block_yield(self, items, env, mask):
        ys = []
        for it in items:
            if isinstance(it, str) and it.startswith("scf.yield"):
                ys = [env[t.strip().split(":")[0].strip()[1:]] for t in it[len("scf.yield"):].split(":")[0].split(",")]
            elif isinstance(it, tuple):
                self.compound(it, env, mask)
            else:
                self.stmt(it, env, mask)
        return ys

    def stmt(self, ln, env, mask):
        N = self.N
        if ln.startswith("kernel.barrier"):
            return
        m = re.match(r"%(\w+) = buffer\.view %(\w+)\[%(\w+)\] : buffer -> view<(.+)>$", ln)
        if m:
            dims, ty = _dims(m.group(4), env)
            b = self.alias.get(m.group(2), m.group(2))
            src = self.lds[b] if b in self.lds else self.buffers[b]
            off = int(env[m.group(3)][0]) if m.group(3) in env else 0
            arr = src.view(TY[ty]).reshape(-1) if src.dtype != TY[ty] else src.reshape(-1)
            self.views[m.group(1)] = (arr, dims, off // np.dtype(TY[ty]).itemsize)
            return
        m = re.match(r"%(\w+) = buffer\.alloca<workgroup> align\(\d+\) %(\w+) : buffer$", ln)
        if m:
            self.lds[m.group(1)] = np.zeros(int(env[m.group(2)][0]), np.uint8)
            return
        m = re.match(r"%(\w+) = index\.constant (-?\d+) : (index|offset)$", ln)
        if m:
            env[m.group(1)] = np.full(N, int(m.group(2)))
            return
        m = re.match(r"%(\w+) = index\.(add|sub|mul|div|rem|min|max) %(\w+), %(\w+) : index$", ln)
        if m:
            a, b = env[m.group(3)], env[m.group(4)]
            op = m.group(2)
            env[m.group(1)] = {"add": a + b, "sub": a - b, "mul": a * b, "min": np.minimum(a, b), "max": np.maximum(a, b),
                               "div": a // np.maximum(b, 1), "rem": a % np.maximum(b, 1)}[op]
            return
        m = re.match(r"%(\w+) = index\.scale %(\w+), %(\w+) : index, offset -> offset$", ln)
        if m:
            env[m.group(1)] = env[m.group(2)] * env[m.group(3)]
            return
        m = re.match(r"%(\w+) = index\.assume %(\w+) ", ln)
        if m:
            env[m.group(1)] = env[m.group(2)]
            return
        m = re.match(r"%(\w+) = index\.cmp (ult|eq|ne|ule),? %(\w+), %(\w+) : index$", ln)
        if m:
            a, b = env[m.group(3)], env[m.group(4)]
            env[m.group(1)] = {"ult": a < b, "eq": a == b, "ne": a != b, "ule": a <= b}[m.group(2)]
            return
        m = re.match(r"%(\w+) = kernel\.(workgroup\.id<(\w)>|workitem\.id<x>|subgroup\.id|subgroup\.lane\.id) : index$", ln)
        if m:
            k = m.group(2)
            lanes = np.arange(N)
            env[m.group(1)] = (np.full(N, self.wg["xyz".index(m.group(3))]) if k.startswith("workgroup") else lanes if k == "workitem.id<x>"
                               else lanes // 32 if k == "subgroup.id" else lanes % 32)
            return
        m = re.match(r"%(\w+) = scalar\.constant (\S+) : (f32|i32|i8)$", ln)
        if m:
            env[m.group(1)] = np.full(N, f32(float(m.group(2)))) if m.group(3) == "f32" else np.full(N, int(m.group(2)))
            return
        m = re.match(r"%(\w+) = vector\.splatf (\S+) : vector<(\d+)xf32>$", ln)
        if m:
            env[m.group(1)] = np.full((N, int(m.group(3))), f32(float(m.group(2))))
            return
        m = re.match(r"%(\w+) = scalar\.(mulf|addf|subf|divf|maxnumf|minnumf) %(\w+), %(\w+) : f32$", ln)
        if m:
            a, b = env[m.group(3)].astype(f32), env[m.group(4)].astype(f32)
            op = m.group(2)
            with np.errstate(all="ignore"):
                env[m.group(1)] = {"mulf": a * b, "addf": a + b, "subf": a - b, "divf": a / b,
                                   "maxnumf": np.fmax(a, b), "minnumf": np.fmin(a, b)}[op].astype(f32)
            return
        m = re.match(r"%(\w+) = scalar\.fmaf %(\w+), %(\w+), %(\w+) : f32$", ln)
        if m:
            a, b, c = (env[m.group(k)].astype(np.float64) for k in (2, 3, 4))
            env[m.group(1)] = (a * b + c).astype(f32)                        # one rounding, as a fused multiply-add
            return
        m = re.match(r"%(\w+) = scalar\.(sqrtf|rsqrtf|expf<afn>|logf<afn>|logisticf<afn>|tanhf<afn>|siluf<afn>|softplusf<afn>) %(\w+) : f32$", ln)
        if m:
            a = env[m.group(3)].astype(np.float64)
            op = m.group(2).split("<")[0]
            with np.errstate(all="ignore"):
                r = {"sqrtf": np.sqrt(a), "rsqrtf": 1 / np.sqrt(a), "expf": np.exp(a), "logf": np.log(a), "tanhf": np.tanh(a),
                     "logisticf": 1 / (1 + np.exp(-a)), "siluf": a / (1 + np.exp(-a)), "softplusf": np.logaddexp(0, a)}[op]
            env[m.group(1)] = r.astype(f32)
            return
        m = re.match(r"%(\w+) = scalar\.extsi %(\w+) : i8 to i32$", ln)
        if m:
            env[m.group(1)] = env[m.group(2)].astype(np.int8).astype(np.int64)
            return
        m = re.match(r"%(\w+) = vector\.sitofp %(\w+) : vector<(\d+)xi8> to vector<\d+xf32>$", ln)
        if m:
            env[m.group(1)] = env[m.group(2)].astype(np.int8).astype(np.float32)
            return
        m = re.match(r"%(\w+) = scalar\.sitofp %(\w+) : i32 to f32$", ln)
        if m:
            env[m.group(1)] = env[m.group(2)].astype(f32)
            return
        m = re.match(r"%(\w+) = scf\.select %(\w+), %(\w+), %(\w+) : f32$", ln)
        if m:
            env[m.group(1)] = np.where(env[m.group(2)].astype(bool), env[m.group(3)], env[m.group(4)]).astype(f32)
            return
        m = re.match(r"%(\w+) = kernel\.subgroup\.reduce<(addf|maxnumf)> %(\w+)(?: \{cluster_size = (\d+)\})? : f32$", ln)
        if m:
            c = int(m.group(4) or 32)
            v = env[m.group(3)].astype(np.float64).reshape(-1, c)
            r = v.sum(1) if m.group(2) == "addf" else v.max(1)
            env[m.group(1)] = np.repeat(r, c).astype(f32)
            return
        m = re.match(r"%(\w+) = kernel\.workgroup\.reduce<(addf|maxnumf)> %(\w+) : f32$", ln)
        if m:
            v = env[m.group(3)].astype(np.float64)
            env[m.group(1)] = np.full(N, v.sum() if m.group(2) == "addf" else v.max(), f32)
            return
        m = re.match(r"%(\w+) = view\.load %(\w+)\[([^\]]+)\] : view<[^>]+> -> \w+$", ln)
        if m:
            arr, flat = self.mem(m.group(2), m.group(3).split(","), env)
            self.bounds(m.group(2), arr, flat, mask)
            safe = np.where(mask, flat, 0)
            env[m.group(1)] = arr[np.clip(safe, 0, arr.size - 1)].copy()
            return
        m = re.match(r"view\.store %(\w+), %(\w+)\[([^\]]+)\] : ", ln)
        if m:
            arr, flat = self.mem(m.group(2), m.group(3).split(","), env)
            self.bounds(m.group(2), arr, flat, mask)
            v = env[m.group(1)]
            for i in np.nonzero(mask)[0]:
                arr[flat[i]] = v[i]
            return
        m = re.match(r"%(\w+) = vector\.load %(\w+)\[([^\]]+)\] : view<[^>]+> -> vector<(\d+)x\w+>$", ln)
        if m:
            arr, flat = self.mem(m.group(2), m.group(3).split(","), env)
            n = int(m.group(4))
            self.bounds(m.group(2), arr, flat, mask, n)
            safe = np.where(mask, flat, 0)
            env[m.group(1)] = arr[np.clip(safe[:, None] + np.arange(n), 0, arr.size - 1)].copy()
            return
        m = re.match(r"%(\w+) = vector\.(mulf|addf|subf) %(\w+), %(\w+) : vector<\d+xf32>$", ln)
        if m:
            a, b = env[m.group(3)].astype(f32), env[m.group(4)].astype(f32)
            env[m.group(1)] = {"mulf": a * b, "addf": a + b, "subf": a - b}[m.group(2)].astype(f32)
            return
        m = re.match(r"%(\w+) = vector\.splat %(\w+) : vector<(\d+)xf32>$", ln)
        if m:
            env[m.group(1)] = np.repeat(env[m.group(2)].astype(f32)[:, None], int(m.group(3)), 1)
            return
        m = re.match(r"vector\.store %(\w+), %(\w+)\[([^\]]+)\] : vector<(\d+)x\w+>, ", ln)
        if m:
            arr, flat = self.mem(m.group(2), m.group(3).split(","), env)
            v, n = env[m.group(1)], int(m.group(4))
            self.bounds(m.group(2), arr, flat, mask, n)
            for i in np.nonzero(mask)[0]:
                arr[flat[i]:flat[i] + n] = v[i]
            return
        m = re.match(r"%(\w+), %(\w+) = kernel\.subgroup\.shuffle<xor> %(\w+), %(\w+), %(\w+) : f32, i32, i32$", ln)
        if m:
            v, x = env[m.group(3)], env[m.group(4)]
            lanes = np.arange(self.N)
            env[m.group(1)] = v[(lanes & ~31) | ((lanes & 31) ^ x)].astype(f32)
            env[m.group(2)] = np.zeros(self.N, np.int64)
            return
        m = re.match(r"%(\w+) = vector\.extf %(\w+) : vector<(\d+)x(bf16|f16)> to vector<\d+xf32>$", ln)
        if m:
            v = env[m.group(2)]
            env[m.group(1)] = ((v.astype(np.uint32) << 16).view(np.float32) if m.group(4) == "bf16" else v.astype(np.float32)).copy()
            return
        m = re.match(r"%(\w+) = vector\.slice %(\w+)\[(\d+)\] : vector<\d+x\w+> -> vector<(\d+)x\w+>$", ln)
        if m:
            o, n = int(m.group(3)), int(m.group(4))
            env[m.group(1)] = env[m.group(2)][:, o:o + n].copy()
            return
        m = re.match(r"%(\w+) = vector\.dotf<[^>]*> %(\w+), %(\w+), %(\w+) : vector<\d+xf32>, vector<\d+xf32>, f32$", ln)
        if m:
            a, b = env[m.group(2)].astype(np.float64), env[m.group(3)].astype(np.float64)
            env[m.group(1)] = ((a * b).sum(1) + env[m.group(4)]).astype(f32)
            return
        # -- integer, comparison, select, cast and reduction ops (i32 wraps to 32 bits; i1 as bool; index / offset as int64)
        m = re.match(r"%(\w+) = scalar\.constant (true|false) : i1$", ln)
        if m:
            env[m.group(1)] = np.full(N, m.group(2) == "true")
            return
        m = re.match(r"%(\w+) = scalar\.(muli|addi|subi|xori|andi|ori|shrui|shli|minsi|maxsi) %(\w+), %(\w+) : (i32|i1)$", ln)
        if m:
            a, b, op = env[m.group(3)], env[m.group(4)], m.group(2)
            if m.group(5) == "i1":
                a, b = a.astype(bool), b.astype(bool)
                env[m.group(1)] = {"xori": a ^ b, "andi": a & b, "ori": a | b}[op]
                return
            a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
            ua, ub = a & 0xFFFFFFFF, b & 0xFFFFFFFF
            r = {"muli": ua * ub, "addi": a + b, "subi": a - b, "xori": ua ^ ub, "andi": ua & ub, "ori": ua | ub,
                 "shrui": ua >> (ub & 31), "shli": ua << (ub & 31), "minsi": np.minimum(_i32(a), _i32(b)),
                 "maxsi": np.maximum(_i32(a), _i32(b))}[op]
            env[m.group(1)] = _i32(r)
            return
        m = re.match(r"%(\w+) = scalar\.cmpi (eq|ne|sgt|slt|sge|sle),? %(\w+), %(\w+) : i32$", ln)
        if m:
            a, b = _i32(env[m.group(3)]), _i32(env[m.group(4)])
            env[m.group(1)] = {"eq": a == b, "ne": a != b, "sgt": a > b, "slt": a < b, "sge": a >= b, "sle": a <= b}[m.group(2)]
            return
        m = re.match(r"%(\w+) = scalar\.cmpf (ogt|olt|oeq|ole|oge|one),? %(\w+), %(\w+) : f32$", ln)
        if m:
            a, b = env[m.group(3)].astype(f32), env[m.group(4)].astype(f32)
            with np.errstate(invalid="ignore"):
                env[m.group(1)] = {"ogt": a > b, "olt": a < b, "oeq": a == b, "ole": a <= b, "oge": a >= b,
                                   "one": (a != b) & ~np.isnan(a) & ~np.isnan(b)}[m.group(2)]
            return
        m = re.match(r"%(\w+) = scf\.select %(\w+), %(\w+), %(\w+) : (i32|i1|index)$", ln)
        if m:
            env[m.group(1)] = np.where(env[m.group(2)].astype(bool), env[m.group(3)], env[m.group(4)])
            return
        m = re.match(r"%(\w+) = scalar\.assume %(\w+) \[.*\] : (i32|i64)$", ln)
        if m:
            env[m.group(1)] = env[m.group(2)]
            return
        m = re.match(r"%(\w+) = index\.cast %(\w+) : (i32|i64|index) to (index|i32|offset)$", ln)
        if m:
            v = np.asarray(env[m.group(2)], np.int64)
            env[m.group(1)] = _i32(v) if m.group(4) == "i32" else v
            return
        m = re.match(r"%(\w+) = scalar\.bitcast %(\w+) : (i32|f32) to (f32|i32)$", ln)
        if m:
            v = env[m.group(2)]
            env[m.group(1)] = (_i32(v).astype(np.int32).view(np.float32).copy() if m.group(4) == "f32"
                               else np.asarray(v, f32).view(np.int32).astype(np.int64))
            return
        m = re.match(r"%(\w+) = scalar\.uitofp %(\w+) : i32 to f32$", ln)
        if m:
            env[m.group(1)] = (np.asarray(env[m.group(2)], np.int64) & 0xFFFFFFFF).astype(f32)
            return
        m = re.match(r"%(\w+) = kernel\.workgroup\.reduce<(minsi|maxsi)> %(\w+) : i32$", ln)
        if m:
            v = _i32(env[m.group(3)])
            env[m.group(1)] = np.full(N, v.min() if m.group(2) == "minsi" else v.max())
            return
        m = re.match(r"%(\w+) = index\.(add|sub) %(\w+), %(\w+) : offset$", ln)
        if m:
            a, b = env[m.group(3)], env[m.group(4)]
            env[m.group(1)] = a + b if m.group(2) == "add" else a - b
            return
        m = re.match(r"%(\w+) = index\.madd %(\w+), %(\w+), %(\w+) : index$", ln)
        if m:
            env[m.group(1)] = env[m.group(2)] * env[m.group(3)] + env[m.group(4)]
            return
        m = re.match(r"%(\w+) = index\.cmp (uge|ugt),? %(\w+), %(\w+) : index$", ln)
        if m:
            a, b = env[m.group(3)], env[m.group(4)]
            env[m.group(1)] = a >= b if m.group(2) == "uge" else a > b
            return
        m = re.match(r"((?:%\w+, )*%\w+) = func\.call @(\w+)\(([^)]*)\) : ", ln)
        if m:
            fargs, tree = self.funcs[m.group(2)]
            fenv, saved = {}, dict(self.alias)
            for fa, ca in zip(fargs, [a.strip()[1:] for a in m.group(3).split(",")]):
                if ca in env:
                    fenv[fa] = env[ca]
                else:   # a buffer argument
                    self.alias[fa] = self.alias.get(ca, ca)
            rets = self.func_body(tree, fenv, mask)
            self.alias = saved
            for r, v in zip([r.strip()[1:] for r in m.group(1).split(",")], rets):
                env[r] = v
            return
        raise SystemExit(f"loomsim: unknown line {ln!r}")

    def func_body(self, items, env, mask):
        for it in items:
            if isinstance(it, str) and it.startswith("func.return"):
                return [env[t.strip().split(":")[0].strip()[1:]] for t in it[len("func.return"):].split(":")[0].split(",")]
            if isinstance(it, tuple):
                self.compound(it, env, mask)
            else:
                self.stmt(it, env, mask)
        raise SystemExit("loomsim: a function without func.return")


def run(text, buffers, scalars, grid, wg_size, funcs="", check_access=False):
    """FUNCS: module text holding the `func.def inline` functions the kernel calls (e.g. a package's whole llm.loom).
    CHECK_ACCESS: raise AccessError on an active lane's out-of-bounds view access (Sim.bounds)."""
    Sim(text, buffers, scalars, wg_size, funcs, check_access).run(grid)
