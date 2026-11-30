#!/usr/bin/env python3
"""MV_ROWS_TABLE=path (HRX-like E800 / mvrows-1129, open A/B): per-shape rows per workgroup of the 8-token int8 decode matvecs,
read by mv_rows.iq_r, the one rule gen_llm.py (names and emits the kernels) and make_kernel_tests.py (names the kernels its
cases launch) share. Each row names the recurrence it guards:
- refusals: a table line the loader does not recognize must stop the build (gates fail closed), above all rows that do not
  divide the width: the kernel assumes multiple_of(n, R) and launches n / R workgroups, so a remainder is rows never written;
  a duplicate key (which line wins would be an accident of order); 64 KiB of partials exceeded (a compile failure later, far
  from its cause); a kind the rule does not cover (pair kernels keep their own rule);
- scope: a line changes exactly its (format, K, kind, tokens, width) and nothing else: the q270 harness measured shapes, not
  kernel names, and one kernel name serves several widths (the K5120 up kernel at 17,408 / 12,288 / 10,240 / 6,144 / 1,024);
- agreement: a table in effect with a caller that does not name the weight format is refused (generator and kernel tests
  would otherwise name different kernels and the case SKIPs silently, the defect mv_rows exists for);
- reach: a line no launch matches is refused by gen_llm (a drafter width gen_llm cannot resolve, or a typo, would otherwise
  read as applied);
- unset: the program is byte-identical to the switch-off build; set: the program differs from it only in the matched launches'
  kernel names (+ _r<R>) and the kernel definitions they add or retire (an independent inverse restores the unset text).
usage: python3 test_mv_rows.py (exit 1 on a failure; the program rows run gen_llm.py twice, CPU-heavy: run through cpu_gate)."""
import os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "..", "kits", "qwen38-27b", "config.json")
fails = 0


def case(what, ok, detail=""):
    global fails
    print(("ok  " if ok else "FAIL") + "  " + what + (f"  [{detail}]" if not ok and detail != "" else ""))
    fails += not ok


def env_for(table=None):
    env = dict(os.environ, LLM_CONFIG=CFG)
    env.pop("MV_ROWS_TABLE", None)
    if table:
        env["MV_ROWS_TABLE"] = table
    return env


def py(code, table=None, *args):
    r = subprocess.run([sys.executable, "-c", code] + list(args), capture_output=True, text=True, env=env_for(table), cwd=HERE)
    return r.returncode, r.stdout, r.stderr


def write(d, name, text):
    p = os.path.join(d, name)
    open(p, "w").write(text)
    return p


PROBE = r"""
import mv_rows as m
print("table", sorted(m.TABLE.items()))
print("hit", m.iq_r(17408, 5120, 8, True, fmt="q5_k"))
print("other_width", m.iq_r(10240, 5120, 8, True, fmt="q5_k"))
print("other_fmt", m.iq_r(17408, 5120, 8, True, fmt="iq4_xs"))
print("other_tokens", m.iq_r(17408, 5120, 16, True, fmt="q5_k"))
print("other_kind", m.iq_r(17408, 5120, 8, False, fmt="q5_k"))
print("pair", m.iq_r(17408, 5120, 8, 2, fmt="q5_k"))
print("unused", m.unused_rows())
"""
NOFMT = "import mv_rows as m\nprint(m.iq_r(17408, 5120, 8, True))\n"


def nval():
    """gen_llm's resolved launch widths (NVAL: '%nFF' -> 17408 ...), from the generator itself."""
    rc, out, err = py("import sys; sys.argv = ['gen_llm.py', sys.argv[1]]\nimport gen_llm as g\nprint(repr(g.NVAL))", None, CFG)
    assert rc == 0, err[-400:]
    return eval(out.strip().splitlines()[-1])


def program(out, table=None):
    r = subprocess.run([sys.executable, os.path.join(HERE, "gen_llm.py"), CFG], capture_output=True, text=True,
                       env=dict(env_for(table), LLM_OUT=out), cwd=HERE)
    text = open(os.path.join(out, "model.loom")).read() if r.returncode == 0 else ""
    return r.returncode, text, r.stderr


def defs(text):
    return {re.search(r'export\("([^"]+)"\)', b).group(1): b for b in re.split(r"(?m)^(?=kernel\.def )", text)
            if b.startswith("kernel.def") and 'export("' in b.split("\n", 1)[0]}


LAUNCH = re.compile(r"kernel\.launch @(g_mv_(\w+?)_k(\d+)(_swiglu|_silu)?_t8_q8)(_r\d+)?\[(%\w+|\d+),")


def main():
    with tempfile.TemporaryDirectory() as d:
        good = write(d, "good.tsv", "# fmt K kind tokens n rows\nq5_k 5120 swiglu 8 17408 8   # q270 swiglu\n\nq5_k 17408 single 8 5120 4\n")
        rc, out, err = py(PROBE, good)
        got = dict(l.split(" ", 1) for l in out.splitlines())
        case("a table line sets its shape's rows", rc == 0 and got.get("hit") == "8", f"{got} {err[-200:]}")
        case("... and nothing at another width, format, token count or kind (the rule's 16)",
             [got.get(k) for k in ("other_width", "other_fmt", "other_tokens", "other_kind")] == ["16", "16", "32", "16"],
             [got.get(k) for k in ("other_width", "other_fmt", "other_tokens", "other_kind")])
        case("... pair kernels keep their own rule", got.get("pair") == "16", got.get("pair"))
        case("unused_rows names the line no lookup matched", got.get("unused") == "['q5_k K17408 single t8 n5120 rows 4']", got.get("unused"))
        rc, out, err = py(NOFMT, good)
        case("a table in effect refuses a lookup without the weight format", rc == 1 and "without the weight format" in err, f"rc={rc} {err[-200:]}")
        rc, out, err = py(NOFMT, None)
        case("unset: a lookup without the format is the old rule (16)", rc == 0 and out.strip() == "16", f"rc={rc} {out} {err[-200:]}")
        bad = {"rows not dividing the width (12 of 17,408)": ("q5_k 5120 swiglu 8 17408 12", "must divide"),
               "rows above the width": ("q5_k 5120 single 8 16 32", "must divide"),
               "zero rows": ("q5_k 5120 single 8 17408 0", "must divide"),
               "five fields": ("q5_k 5120 swiglu 8 17408", "want 'fmt K kind"),
               "a pair kind": ("q5_k 5120 pair 8 17408 8", "want 'fmt K kind"),
               "a silu kind (it takes its single sibling's rows)": ("q5_k 5120 silu 8 17408 8", "want 'fmt K kind"),
               "a non-decimal width": ("q5_k 5120 single 8 0x4400 8", "want 'fmt K kind"),
               "a signed rows": ("q5_k 5120 single 8 17408 +8", "want 'fmt K kind"),
               "K not a multiple of 32": ("q5_k 5121 single 8 17408 8", "must divide"),
               "partials beyond 64 KiB": ("q5_k 32768 swiglu 16 4096 64", "64 KiB"),
               "a duplicate key": ("q5_k 5120 single 8 17408 8\nq5_k 5120 single 8 17408 4", "a second line")}
        for what, (line, msg) in bad.items():
            rc, out, err = py(PROBE, write(d, "bad.tsv", line + "\n"))
            case(f"refused: {what}", rc == 1 and msg in err and "Traceback" not in err and not out, f"rc={rc} {err.strip()[-160:]}")
        W = nval()
        prov = os.path.join(HERE, "..", "kits", "qwen38-27b", "mvrows-provisional.tsv")
        unres = write(d, "unres.tsv", "q4_k 5120 single 8 4096 8\n")   # the drafter's q width: no gen_llm launch resolves it
        progs = {}
        for name, tab in (("unset", None), ("prov", prov), ("unres", unres)):
            os.makedirs(os.path.join(d, name))
            progs[name] = program(os.path.join(d, name), tab)
        rc, base, err = progs["unset"]
        case("unset: the program builds and prints no MV_ROWS_TABLE line", rc == 0 and bool(base) and "MV_ROWS_TABLE" not in err, err[-300:])
        rc, _, err = progs["unres"]
        case("a line no launch matches stops the build, naming it", rc == 1 and "no launch matches q4_k K5120 single t8 n4096 rows 8" in err,
             f"rc={rc} {err.strip()[-200:]}")
        rc, text, err = progs["prov"]
        from mv_rows import load_table  # noqa: E402
        tab = load_table(prov)
        case("the provisional table builds and logs the lines it applied", rc == 0 and f"{len(tab)} lines applied" in err, f"rc={rc} {err[-300:]}")
        kind = {"": 0, "_silu": 0, "_swiglu": 1}
        ob, nb = LAUNCH.findall(base), LAUNCH.findall(text)
        want = [(k, f"_r{tab[(f, int(K), kind[s], 8, W.get(n, None if n.startswith('%') else int(n)))]}")
                if (f, int(K), kind[s], 8, W.get(n, None if n.startswith('%') else int(n))) in tab else (k, "")
                for k, f, K, s, r, n in ob]
        case("unset has no 8-token _r suffix (the inverse below is unambiguous)", all(r == "" for *_, r, n in ob))
        case("set: exactly the launches at a table shape take its rows, in the same order (silu takes its single sibling's)",
             len(ob) == len(nb) and want == [(k, r) for k, f, K, s, r, n in nb] and any(r for _, r in want),
             f"{len(ob)} vs {len(nb)}; first mismatch {next(((a, b[0], b[4]) for a, b in zip(want, nb) if a != (b[0], b[4])), None)}")
        inv = LAUNCH.sub(lambda m_: m_.group(0).replace(m_.group(1) + (m_.group(5) or "") + "[", m_.group(1) + "["), text)
        bo, bn = defs(base), defs(inv)
        new = sorted(set(bn) - set(bo)); gone = sorted(set(bo) - set(bn))
        strip_ = lambda t, ks: re.sub(r"(?ms)\n^kernel\.def [^\n]*export\(\"(" + "|".join(map(re.escape, ks)) + r")\"\).*?^}\n", "", t) if ks else t
        case("set: every new kernel is an 8-token _r<R> variant the table names",
             new and all(re.fullmatch(r"g_mv_\w+_t8_q8_r\d+", k) for k in new), new)
        case("set: a retired kernel is an 8-token R16 kernel the set program no longer launches",
             all(re.fullmatch(r"g_mv_\w+_t8_q8", k) and f"@{k}[" not in text for k in gone), gone)
        case("set: the inverse (drop the suffixes, the new kernels, the retired ones) is the unset program byte for byte",
             strip_(inv, new) == strip_(base, gone), "differs")
    print("all passed" if not fails else f"{fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
