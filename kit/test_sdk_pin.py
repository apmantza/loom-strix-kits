#!/usr/bin/env python3
"""kit_source.sdk_pin(): the SDK pin a build writes to llm_config.json "sdk" is the SDK the build ran under. Recurrence it prevents
(HRX-like Loom 0.3.0 port, 11-29): the pin was a constant 0.2.0, so a package built and checked for 0.3.0 would claim 0.2.0 and
common/pkg_sdk.py would serve it with 0.2.0's loom-serve (its A/B against live would compare 0.2.0 with itself). Cases: a 0.2.0
build keeps the exact pin every live package carries (byte-identical llm_config.json on the unchanged path); a 0.3.0 build pins
0.3.0's wheel and tag; a build with no SDK identity gets the default; an SDK outside the table stops the build.
usage: python3 test_sdk_pin.py   (exit 1 on a failure)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_source as ks  # noqa: E402
fails = 0


def case(name, ok):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name)


LIVE = {"hrx_loom": "0.2.0", "source": "pypi", "wheel_sha256": "5148f9e3a264af400ec4bae38bd7b06bf551d28cc33b7a61d67f7bcefa590438",
        "hrx_system_sha": "0cd370f2baaa0cfef47cc23007f1a109906f8a52"}   # pkg-k3c4/llm_config.json "sdk" (live, 11-29)
case("0.2.0 venv identity -> live's exact pin", ks.sdk_pin({"hrx_loom": "0.2.0", "fingerprint": "x", "verified": False}) == LIVE)
case("loom-install.json identity (0.2.0) -> live's exact pin", ks.sdk_pin({"hrx_loom": "0.2.0", "source": "pypi", "branch": "v0.2.0"}) == LIVE)
p3 = ks.sdk_pin({"hrx_loom": "0.3.0", "fingerprint": "y", "verified": False})
case("0.3.0 venv identity -> the 0.3.0 wheel and tag", p3["hrx_loom"] == "0.3.0" and p3["hrx_system_sha"].startswith("e2c41a7203")
     and p3["wheel_sha256"].startswith("6252bb0d"))
case("no SDK identity ('unknown') -> the default pin", ks.sdk_pin("unknown") == ks.SDK_PINS[ks.DEFAULT_SDK])
try:
    ks.sdk_pin({"hrx_loom": "0.4.0"}); stopped = False
except SystemExit as e:
    stopped = "0.4.0" in str(e)
case("an SDK outside the table stops the build", stopped)
p3["hrx_loom"] = "x"
case("a returned pin is a copy (the table is not mutated)", ks.SDK_PINS["0.3.0"]["hrx_loom"] == "0.3.0")
sys.exit(1 if fails else 0)
