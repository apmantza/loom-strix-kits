#!/usr/bin/env python3
"""profile_req.py's prompt nonce has one width at every time, so every profiled prompt has one token count.
Recurrence: HRX-like E961 (str(time.time()) printed 1-7 decimals; digits tokenize one per token, so the 81,432-token
prompt served 81,427 in one run and q402 stopped). Evaluates the module's own `nonce = ...` assignment (found with ast,
so a comment cannot satisfy it) under a fake clock at times whose float repr has different lengths."""
import ast, os, sys, types
src = open(os.environ.get("PROFILE_REQ", os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_req.py"))).read()
node = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "nonce" for t in n.targets)]
if len(node) != 1:
    sys.exit(f"FAIL want one 'nonce = ...' assignment, found {len(node)}")
expr = compile(ast.Expression(node[0].value), "nonce", "eval")
widths = {}
for t in (1796112723.1, 1796112723.12345, 1796112723.123456, 1796112799.5, 1796112800.0):
    clock = types.SimpleNamespace(time=lambda t=t: t, time_ns=lambda t=t: int(round(t * 1e9)))
    widths[t] = len(eval(expr, {"time": clock}))
if len(set(widths.values())) != 1:
    sys.exit(f"FAIL nonce width varies with the clock: {widths}")
if set(widths.values()) != {18}:   # the width that serves the 81,432-token prompt steps expect (old typical repr, 7 decimals; E961)
    sys.exit(f"FAIL nonce width {set(widths.values())}, want 18 (the served prompt token count depends on it)")
print(f"PASS nonce width {set(widths.values()).pop()} at {len(widths)} clock values")
