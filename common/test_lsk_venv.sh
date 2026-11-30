#!/bin/bash
# lsk_load keeps a caller's VENV over the machine env's. Recurrence: HRX-like E880: q301 ran `VENV=.venv-030 common/ktest.sh` and
# lsk_load's sourcing of the machine env (VENV=.venv-020) replaced it, so its 'full ktest on Loom 0.3.0' ran 0.2.0's loom-test.
#   caller : VENV set by the caller survives lsk_load
#   unset  : with no caller VENV, the machine env's VENV applies (the normal path stays)
# usage: test_lsk_venv.sh      ENV_SH=FILE tests another copy of env.sh (mutants); exit 0 when every check passes
set -u
H=$(cd "$(dirname "$0")" && pwd); SUT=${ENV_SH:-$H/env.sh}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
printf 'VENV=/machine/venv\n' > "$T/env"
fails=0
got=$(env -u VENV LSK_ENV="$T/env" VENV=/caller/venv bash -c ". '$SUT'; lsk_load qwen38-27b >/dev/null 2>&1; echo \$VENV")
[ "$got" = /caller/venv ] && echo "ok   caller: VENV kept ($got)" || { echo "FAIL caller: VENV $got, expected /caller/venv"; fails=$((fails+1)); }
got=$(env -u VENV LSK_ENV="$T/env" bash -c ". '$SUT'; lsk_load qwen38-27b >/dev/null 2>&1; echo \$VENV")
[ "$got" = /machine/venv ] && echo "ok   unset: machine VENV applies ($got)" || { echo "FAIL unset: VENV $got, expected /machine/venv"; fails=$((fails+1)); }
[ $fails = 0 ] && echo PASS || { echo "FAIL: $fails failed"; exit 1; }
