#!/usr/bin/env python3
"""The Loom venv a package is served from: the one whose installed hrx-loom is the package's SDK pin.

A package names the SDK it was built for in llm_config.json "sdk" (kit/kit_source.py sdk_pin(); the schema of loom-setup's
sdk_pin.py, where a package without a pin means hrx-loom 0.1.0). The candidates are the machine env's venvs, VENV then VENV_NEXT
(or --venv DIR ..., in that order); the first whose hrx_loom-*.dist-info version equals the pin wins. Fails closed: no pin match,
an unreadable llm_config.json, or a venv without one hrx-loom dist-info -> exit 1 with the reason, nothing printed on stdout.
Recurrence it guards (HRX-like Loom 0.3.0 port, 11-29): one ABBA serves a 0.2.0 package and a 0.3.0 package; the kit served every
package from the one machine VENV, so the 0.3.0 package would have run under 0.2.0's loom-serve and the A/B compared nothing.

usage: pkg_sdk.py PKG [--venv DIR ...]          prints the venv directory
       pkg_sdk.py PKG --version                 prints the package's pinned hrx-loom version only"""
import argparse
import glob
import json
import os
import sys

NO_PIN = "0.1.0"   # loom-setup sdk_pin.py: a package without a pin was built before pins existed


def pinned(pkg):
    """The hrx-loom version a package pins (llm_config.json "sdk".hrx_loom; NO_PIN without a pin)."""
    with open(os.path.join(pkg, "llm_config.json"), encoding="utf-8") as f:
        sdk = json.load(f).get("sdk")
    if sdk is None:
        return NO_PIN
    if not isinstance(sdk, dict) or not isinstance(sdk.get("hrx_loom"), str) or not sdk["hrx_loom"]:
        raise ValueError(f'llm_config.json "sdk" has no hrx_loom version: {sdk!r}')
    return sdk["hrx_loom"]


def installed(venv):
    """The hrx-loom version installed in a venv (its one hrx_loom-*.dist-info), or None."""
    found = (glob.glob(os.path.join(venv, "lib", "python*", "site-packages", "hrx_loom-*.dist-info"))
             + glob.glob(os.path.join(venv, "Lib", "site-packages", "hrx_loom-*.dist-info")))
    if len(found) != 1:
        return None
    return os.path.basename(found[0])[len("hrx_loom-"):-len(".dist-info")]


def resolve(pkg, venvs):
    want = pinned(pkg)
    seen = []
    for v in venvs:
        have = installed(v)
        seen.append(f"{v}: {have or 'no single hrx-loom'}")
        if have == want:
            return v
    raise LookupError(f"{pkg} pins hrx-loom {want}; no candidate venv has it ({'; '.join(seen) or 'no candidates'})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pkg")
    ap.add_argument("--venv", action="append", help="a candidate venv (default: $VENV then $VENV_NEXT)")
    ap.add_argument("--version", action="store_true", help="print the pinned version only")
    a = ap.parse_args(argv)
    try:
        if a.version:
            print(pinned(a.pkg))
            return 0
        venvs = a.venv if a.venv else [v for v in (os.environ.get("VENV"), os.environ.get("VENV_NEXT")) if v]
        print(resolve(a.pkg, venvs))
        return 0
    except (OSError, ValueError, LookupError) as e:
        print(f"pkg_sdk: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
