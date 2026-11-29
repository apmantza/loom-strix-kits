#!/usr/bin/env python3
"""pkg_sdk.py and env.sh's lsk_loom_serve: a package is served by the venv of its own SDK pin.
Recurrence it prevents (HRX-like Loom 0.3.0 port, 11-29): one served ABBA puts a hrx-loom 0.2.0 package and a 0.3.0 package on the
port; the kit served every package from the machine VENV (0.2.0), so the 0.3.0 arm would have run 0.2.0's loom-serve and the A/B would
have compared 0.2.0 with itself, silently. Cases: each pin finds its venv (0.2.0 -> VENV, 0.3.0 -> VENV_NEXT, order VENV first); a pin
no candidate has, a package without a pin (0.1.0 by loom-setup's rule), a malformed pin, a missing llm_config.json and a venv with two
hrx-loom dist-infos all refuse (exit 1, nothing on stdout); an explicit LOOM_SERVE still serves every package (the tests' stubs).
usage: python3 test_pkg_sdk.py   (exit 1 on a failure)"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}, want {want!r}"))


def venv(root, name, *versions):
    v = os.path.join(root, name)
    for ver in versions:
        os.makedirs(os.path.join(v, "lib", "python3.12", "site-packages", f"hrx_loom-{ver}.dist-info"))
    os.makedirs(os.path.join(v, "bin"), exist_ok=True)
    return v


def pkg(root, name, sdk="absent"):
    p = os.path.join(root, name)
    os.makedirs(p)
    open(os.path.join(p, "model.json"), "w").write("{}")
    if sdk is not None:
        cfg = {"model_id": "x"} if sdk == "absent" else {"model_id": "x", "sdk": sdk}
        json.dump(cfg, open(os.path.join(p, "llm_config.json"), "w"))
    return p


def tool(p, env):
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "pkg_sdk.py"), p], capture_output=True, text=True,
                       env=dict(os.environ, **env))
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def lsk_loom_serve(p, env):
    e = {k: v for k, v in os.environ.items() if k not in ("LOOM_SERVE", "VENV", "VENV_NEXT")}
    e.update(env)
    r = subprocess.run(["bash", "-c", '. "$1"; lsk_loom_serve "$2"', "_", os.environ.get("ENV_SH", os.path.join(HERE, "env.sh")), p],
                       capture_output=True, text=True, env=e)
    return r.returncode, r.stdout.strip()


with tempfile.TemporaryDirectory() as t:
    v2, v3, vd = venv(t, "v020", "0.2.0"), venv(t, "v030", "0.3.0"), venv(t, "vdup", "0.2.0", "0.3.0")
    E = {"VENV": v2, "VENV_NEXT": v3}
    p2 = pkg(t, "pkg-a", {"hrx_loom": "0.2.0", "source": "pypi"})
    p3 = pkg(t, "pkg-b", {"hrx_loom": "0.3.0", "source": "pypi"})
    p4 = pkg(t, "pkg-c", {"hrx_loom": "0.4.0", "source": "pypi"})
    p0 = pkg(t, "pkg-nopin")
    pm = pkg(t, "pkg-bad", {"source": "pypi"})
    pn = pkg(t, "pkg-nocfg", None)
    check("0.2.0 pin -> VENV", tool(p2, E)[:2], (0, v2))
    check("0.3.0 pin -> VENV_NEXT", tool(p3, E)[:2], (0, v3))
    check("order: VENV first when both match", tool(p2, {"VENV": v2, "VENV_NEXT": v2})[:2], (0, v2))
    for name, p in (("unknown 0.4.0", p4), ("no pin (0.1.0)", p0), ("malformed pin", pm), ("no llm_config.json", pn)):
        rc, out, err = tool(p, E)
        check(f"{name} refused, nothing on stdout", (rc, out, err.startswith("pkg_sdk: ")), (1, "", True))
    check("a venv with two hrx-loom dist-infos is not a match", tool(p3, {"VENV": vd, "VENV_NEXT": ""})[:2], (1, ""))
    check("no candidates refused", tool(p2, {"VENV": "", "VENV_NEXT": ""})[:2], (1, ""))
    # env.sh: the server program each package gets
    check("lsk_loom_serve 0.2.0", lsk_loom_serve(p2, E), (0, f"{v2}/bin/loom-serve"))
    check("lsk_loom_serve 0.3.0", lsk_loom_serve(p3, E), (0, f"{v3}/bin/loom-serve"))
    check("lsk_loom_serve refuses an unknown pin", lsk_loom_serve(p4, E), (1, ""))
    check("explicit LOOM_SERVE serves every package", lsk_loom_serve(p4, dict(E, LOOM_SERVE="/x/loom-serve")), (0, "/x/loom-serve"))
print("FAILED" if fails else "all passed")
sys.exit(1 if fails else 0)
