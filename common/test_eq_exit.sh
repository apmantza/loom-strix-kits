#!/bin/bash
# eq.sh's exit status: 3 (no verdict) when a serve, save or input step fails, never 1 (DIFFERS). Recurrence: HRX-like E953
# (env.sh die() exits 1, and every step reads eq.sh's 1 as 'outputs differ': a server that did not come up was a false KILL).
set -u; C=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; f=0
ok() { if [ "$1" = "$2" ]; then echo "ok   $3 (exit $1)"; else echo "FAIL $3 (exit $1, want $2)"; f=$((f+1)); fi; }
mkdir -p "$T/lsk/common" "$T/lsk/kits/k" "$T/w/cand" "$T/w/ref"; cp "${EQ:-$C/eq.sh}" "$T/lsk/common/eq.sh"; cp "$C/env.sh" "$T/lsk/common/env.sh"
echo 'KIT_MODEL_ID=m' > "$T/lsk/kits/k/kit.env"; echo '{}' > "$T/w/cand/model.json"; echo '{}' > "$T/w/ref/model.json"
run() { (export HOME=$T LSK_ENV=/dev/null WORK=$T/w STATE=$T/w/state PYTHON=$T/py; bash "$T/lsk/common/eq.sh" k "$T/w/cand" "$1" "$T/w/out" >/dev/null 2>&1); echo $?; }
printf '#!/bin/bash\n[ "${2:-}" = --restore ] && exit 0; exit %s\n' 1 > "$T/lsk/common/serve_as.sh"; printf '#!/bin/bash\nexit 0\n' > "$T/py"; chmod +x "$T/py"
ok "$(run "$T/w/ref")" 3 "the reference server does not come up"
printf '#!/bin/bash\nexit 0\n' > "$T/lsk/common/serve_as.sh"; printf '#!/bin/bash\ncase "$*" in *--save*) exit 1;; esac; exit 0\n' > "$T/py"
ok "$(run "$T/w/ref")" 3 "saving outputs fails"
ok "$(run "$T/w/none.json")" 3 "the reference file is missing"
printf '#!/bin/bash\ncase "$*" in *--save*) echo {} > "$4"; exit 0;; esac; exit 1\n' > "$T/py"
ok "$(run "$T/w/ref")" 1 "the diff reports a difference (DIFFERS stays 1)"
printf '#!/bin/bash\ncase "$*" in *--save*) echo {} > "$4"; exit 0;; esac; exit 0\n' > "$T/py"
ok "$(run "$T/w/ref")" 0 "identical outputs (EXACT)"
[ $f = 0 ] && echo PASS || { echo "$f FAILED"; exit 1; }
