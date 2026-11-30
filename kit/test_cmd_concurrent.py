#!/usr/bin/env python3
"""CMD_CONCURRENT (kit/cmd_concurrent.py; HRX-like E853 / E861): the projection groups' shape.
Recurrences it guards: a command.concurrent region around a projection's GEMM branch (on the prefill f16-scratch path q, k and v
each convert into the one %pf16a scratch: concurrent siblings would race on it, since Loom adds no dependency edge for shared
storage); a child's own launches left as siblings once Loom folds its scf.if (the prefill GDN z block's g_deq16 into
%pf16a and the GEMM reading it: caught by rw_proof on the folded @llm_advance, builtin-adopt-1130); a projection block of another shape (no matvec branch, a second top-level else) wrapped half-way instead of refused.
With a program (PROGRAM.loom, a CMD_CONCURRENT=1 package's llm.loom): every attention layer of @llm_advance and @llm_verify has
its q / k / v matvecs in one region inside the `scf.if %mm` else branch and no GEMM inside any region; every GDN layer has the
two regions {qkv, alpha, beta} and {recurrence, z}.
usage: python3 test_cmd_concurrent.py [PROGRAM.loom [ATTN_LAYERS GDN_LAYERS]]   (exit 1 on a failure)"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmd_concurrent  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def refuses(f, text):
    try:
        f()
    except SystemExit as e:
        return text in str(e)
    return False


def block(w, y):
    return (f"  scf.if %gemm {{\n    scf.if %pf_big {{\n      kernel.launch @g_deq16_q5_k[%n, %k](%n, %k, {w}, %pf16a) : [index, index](index, index, buffer, buffer)\n"
            f"      template.apply<@sel_g_gemm_f16_store>(%t, %pf16a, {y}) : (index, buffer, buffer)\n    }} else {{\n"
            f"      template.apply<@sel_g_gemm_q5_k_store>(%t, {w}, {y}) : (index, buffer, buffer)\n    }}\n  }} else {{\n"
            f"    kernel.launch @g_mv_q5_k_k5120_t8_q8[%n, %t](%n, %t, %h16q, {w}, {y}) : [index, index](index, index, buffer, buffer, buffer)\n  }}\n")


def regions(lines):
    """(start, end) line indices of each command.concurrent region (brace depth)"""
    out = []
    for i, ln in enumerate(lines):
        if ln.strip() == "command.concurrent {":
            d = 0
            for j in range(i, len(lines)):
                d += lines[j].count("{") - lines[j].count("}")
                if d == 0:
                    out.append((i, j)); break
    return out


def unit():
    q, k, v = block("%wq_3", "%qg"), block("%wk_3", "%k"), block("%wv_3", "%v")
    split = "  kernel.launch @g_split_qgate[%t](%t, %qg, %q, %gate) : [index](index, buffer, buffer, buffer)\n"
    out = cmd_concurrent.attention([q, k, v], split).split("\n")
    rs = regions(out)
    check(len(rs) == 1, "attention: one region")
    inside = out[rs[0][0]:rs[0][1] + 1] if rs else []
    check(sum("kernel.launch @g_mv_" in ln for ln in inside) == 3, "attention: the three matvecs are in the region")
    check(not any("g_deq16" in ln or "template.apply" in ln or "%pf16a" in ln for ln in inside),
          "attention: no GEMM branch launch (and no %pf16a user) inside the region")
    els = [i for i, ln in enumerate(out) if ln.strip() == "} else {"]
    check(bool(rs) and bool(els) and els[-1] < rs[0][0] and out[0].strip() == "scf.if %gemm {",
          "attention: the region sits in the `scf.if %gemm` else branch")
    check(out.index(split.rstrip("\n")) > rs[0][1] if rs else False, "attention: g_split_qgate after the region")
    flat = lambda t: sorted(ln.strip() for ln in t.split("\n") if ln.strip().startswith(("kernel.launch", "template.apply")))
    check(flat("\n".join(out)) == flat(q + k + v + split), "attention: launch multiset unchanged")
    check(refuses(lambda: cmd_concurrent.split_mm("  kernel.launch @g_x[%t](%t) : [index](index)\n"), "not `scf.if %gemm"),
          "split_mm refuses a block that is not scf.if %mm")
    noelse = "  scf.if %gemm {\n    kernel.launch @g_x[%t](%t) : [index](index)\n  }\n"
    check(refuses(lambda: cmd_concurrent.split_mm(noelse), "no top-level else"), "split_mm refuses a block with no matvec branch")
    two = q.rstrip("\n")[:-1] + "} else {\n  }\n"
    check(refuses(lambda: cmd_concurrent.split_mm(two), "two top-level else"), "split_mm refuses a second top-level else")
    g = cmd_concurrent.group(["  a\n", "  b"]).split("\n")
    check(g[:8] == ["  command.concurrent {", "  command.serial {", "  a", "  }", "  command.serial {", "  b", "  }", "  }"],
          "group: each child verbatim in its own command.serial (a folded scf.if must not make a child's own launches siblings)")


def program(path, natt, ngdn):
    text = open(path).read()
    for root in ("@llm_advance()", "@llm_verify()"):
        s = text.index(root); e = text.index("\n}\n", s)
        L = text[s:e].split("\n")
        rs = regions(L)
        kinds = []
        for a, b in rs:
            body = L[a:b + 1]
            names = tuple(sorted(set(re.findall(r"%w(qkv|z|alpha|beta|q|k|v)_\d+\b", "\n".join(body))) |
                                 ({"rec"} if any("@g_gdn_recurrence" in ln for ln in body) else set())))
            kinds.append(names)
            if names == ("k", "q", "v"):
                check(not any("template.apply" in ln or "g_deq16" in ln or "%pf16a" in ln for ln in body),
                      f"{root}: attention region at +{a} holds no GEMM-branch launch")
        n = {kk: kinds.count(kk) for kk in set(kinds)}
        check(n.get(("k", "q", "v"), 0) == natt, f"{root}: {natt} attention regions (found {n.get(('k', 'q', 'v'), 0)})")
        check(n.get(("alpha", "beta", "qkv"), 0) == ngdn, f"{root}: {ngdn} GDN {{qkv, alpha, beta}} regions")
        check(n.get(("rec", "z"), 0) == ngdn, f"{root}: {ngdn} GDN {{recurrence, z}} regions")
        check(sum(n.values()) == natt + 2 * ngdn, f"{root}: no other region ({sorted(n.items())})")


if __name__ == "__main__":
    unit()
    if len(sys.argv) > 1:
        program(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16, int(sys.argv[3]) if len(sys.argv) > 3 else 48)
    print(f"{'FAIL' if fails else 'PASS'}: {len(fails)} failures")
    sys.exit(1 if fails else 0)
