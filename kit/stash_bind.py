"""Program-level check that a buffer one command writes and another command reads is the same allocation (HRX-like E872).

DRAFT_REJECT's chain (in @llm_dflash_propose) stores the drafter's q, and the verifier head (in @llm_verify) reads it. Each kernel
names the buffer by a launch operand, the command receives it as one of its launch parameters, and control.loom's @epoch binds
each command's buffers in its runner.execute_N call. pkg-d29r's chain wrote into the drafter cache (execute_4's %draft_cache) and
its head read the target arena (execute_7's %state): every kernel test passed one array to both kernels, so only the command-level
binding showed it. This check follows both operands from the kernel launch to the @epoch argument and fails unless they meet.

Known-good forms only (fails closed on anything else, PRINCIPLES 'gates fail closed'):
- the kernel's parameter is found by name in its `kernel.def ... launch(...)` signature;
- every launch of that kernel inside the command passes, at that position, one and the same command launch parameter (a local
  value, a missing launch, or launches that disagree fail);
- that parameter is one of the command's trailing N buffers, where N is the arity of the runner call (the leading parameters are
  the stage's parameter roots, bound by prepare's @parameter and used only through command.parameter);
- the command's stage is found in prepare.loom as `%S = func.call @stage(%R, ...)` with `%R = global.load @G` and @G's bytes the
  command's name, and control.loom's @epoch submits exactly one `func.call @execute_N(%S, ...)`;
- the runner call's operand is an argument of @epoch itself (an scf.if result or any other local fails).

usage: python3 stash_bind.py PROGRAM_DIR [--writer CMD:KERNEL:PARAM:STAGE --reader CMD:KERNEL:PARAM:STAGE]
(default: kit/sampling.py STASH; pkg-d29r's own layout is --writer llm_dflash_propose:g_dfl_chain:%arena:%pstage
--reader llm_verify:g_head_select_rs:%arena:%vstage). Exit 0 when both resolve to the same @epoch argument, 1 otherwise."""
import argparse
import os
import re
import sys


class Unresolved(Exception):
    pass


def _params(sig):
    """['%a', '%b', ...] of 'launch(%a: buffer, %b: index, ...)' text (types may hold commas inside <>: split at '%')."""
    return re.findall(r"(%[\w]+)\s*:", sig)


def _operands(text):
    return [x.strip() for x in text.split(",")] if text.strip() else []


def _command(llm, name):
    m = re.search(r"^command\.def public (?:target\(@\w+\) )?@" + re.escape(name) + r"\(\) launch\(([^)]*)\) \{\n", llm, re.M)
    if not m:
        raise Unresolved(f"command @{name}: no `command.def public @{name}() launch(...)` in llm.loom")
    end = llm.find("\n}\n", m.end())
    if end < 0:
        raise Unresolved(f"command @{name}: body has no end")
    return _params(m.group(1)), llm[m.end():end]


def _kernel_param_index(llm, kernel, param):
    m = re.search(r'^kernel\.def export\("' + re.escape(kernel) + r'"\) @' + re.escape(kernel) + r"\(", llm, re.M)
    if not m:
        raise Unresolved(f"kernel @{kernel}: no definition in llm.loom")
    sig = re.compile(r"\} launch\(([^)]*)\) \{").search(llm, m.end())
    if not sig:
        raise Unresolved(f"kernel @{kernel}: no launch signature")
    names = _params(sig.group(1))
    if names.count(param) != 1:
        raise Unresolved(f"kernel @{kernel}: parameter {param} found {names.count(param)} times in {names}")
    return names.index(param)


def _stage_command(prepare, stage):
    m = re.findall(r"^\s*" + re.escape(stage) + r" = func\.call @stage\((%\w+),", prepare, re.M)
    if len(m) != 1:
        raise Unresolved(f"stage {stage}: {len(m)} `{stage} = func.call @stage(...)` lines in prepare.loom")
    g = re.findall(r"^\s*" + re.escape(m[0]) + r" = global\.load @(\w+) : buffer", prepare, re.M)
    if len(set(g)) != 1:
        raise Unresolved(f"stage {stage}: root {m[0]} is not one global.load")
    b = re.findall(r'^global\.rodata\.def @' + re.escape(g[0]) + r' = bytes\("([0-9a-f]*)"\)', prepare, re.M)
    if len(b) != 1:
        raise Unresolved(f"stage {stage}: rodata @{g[0]} not found")
    return bytes.fromhex(b[0]).decode()


def _epoch(control):
    m = re.search(r"^func\.def public @epoch\(([^)]*)\) -> \(i64\) \{\n", control, re.M)
    if not m:
        raise Unresolved("control.loom: no `func.def public @epoch(...)`")
    end = control.find("\n}\n", m.end())
    return _params(m.group(1)), control[m.end():end]


def resolve(program, cmd, kernel, param, stage):
    """(@epoch argument, how) the kernel parameter of a command launched by STAGE binds; Unresolved on any unknown form."""
    llm = open(os.path.join(program, "llm.loom")).read()
    prepare = open(os.path.join(program, "prepare.loom")).read()
    control = open(os.path.join(program, "control.loom")).read()
    named = _stage_command(prepare, stage)
    if named != cmd:
        raise Unresolved(f"stage {stage} declares @{named}, not @{cmd}")
    cparams, body = _command(llm, cmd)
    k = _kernel_param_index(llm, kernel, param)
    launches = re.findall(r"^\s*kernel\.launch @" + re.escape(kernel) + r"(?:\[[^\]]*\])?\(([^)]*)\) :", body, re.M)
    if not launches:
        raise Unresolved(f"@{cmd} launches no @{kernel}")
    ops = {(_operands(x)[k] if k < len(_operands(x)) else None) for x in launches}
    if len(ops) != 1 or None in ops:
        raise Unresolved(f"@{cmd}: the {len(launches)} launches of @{kernel} pass {sorted(map(str, ops))} as {param}")
    op = ops.pop()
    if op not in cparams:
        raise Unresolved(f"@{cmd}: @{kernel}'s {param} is {op}, a local value, not a command launch parameter")
    eparams, ebody = _epoch(control)
    calls = re.findall(r"func\.call @execute_(\d+)\(" + re.escape(stage) + r", ([^)]*)\) :", ebody)
    if len(calls) != 1:
        raise Unresolved(f"@epoch: {len(calls)} runner calls submit {stage}")
    n, args = int(calls[0][0]), _operands(calls[0][1])
    if len(args) != n:
        raise Unresolved(f"@epoch: execute_{n}({stage}, ...) passes {len(args)} buffers")
    lead = len(cparams) - n
    j = cparams.index(op)
    if lead < 0 or j < lead:
        raise Unresolved(f"@{cmd}: {op} is parameter {j}, not one of the last {n} (the runner's buffers)")
    for p in cparams[:lead]:   # leading parameters: the stage's parameter roots, used only through command.parameter
        uses = re.findall(re.escape(p) + r"\b", body)
        roots = re.findall(r"command\.parameter " + re.escape(p) + r"\b", body)
        if len(uses) != len(roots):
            raise Unresolved(f"@{cmd}: leading parameter {p} is used other than by command.parameter")
    arg = args[j - lead]
    if arg not in eparams:
        raise Unresolved(f"@epoch: execute_{n}({stage}) buffer {j - lead} is {arg}, not an @epoch argument")
    return arg, f"@{kernel} {param} -> @{cmd} {op} -> execute_{n}({stage}) buffer {j - lead} -> @epoch {arg}"


def check(program, writer, reader):
    """(ok, message). writer / reader: (command, kernel, parameter, stage)."""
    try:
        w, wh = resolve(program, *writer)
        r, rh = resolve(program, *reader)
    except (Unresolved, OSError) as e:
        return False, f"stash_bind: UNRESOLVED ({e}): the check admits known forms only"
    if w != r:
        return False, f"stash_bind: DIFFERENT allocations: writer {wh}; reader {rh}"
    return True, f"stash_bind: same allocation {w}: writer {wh}; reader {rh}"


def _spec(s):
    p = s.split(":")
    if len(p) != 4:
        raise argparse.ArgumentTypeError("CMD:KERNEL:PARAM:STAGE")
    return tuple(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("--writer", type=_spec)
    ap.add_argument("--reader", type=_spec)
    a = ap.parse_args()
    if bool(a.writer) != bool(a.reader):
        sys.exit("stash_bind: give both --writer and --reader, or neither")
    if not a.writer:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import sampling
        a.writer, a.reader = sampling.STASH["writer"], sampling.STASH["reader"]
    ok, msg = check(a.program, a.writer, a.reader)
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
