#!/bin/bash
# test_lsk_up: lsk_up must not pass while the server lists no model. Recurrence: HRX-like E904 (12-01 q320): loom-serve answered
# /v1/models with '{"object":"list","data":[]}' while the model was still loading, lsk_up passed, and the go-live step judged a
# restarted live 'up' ~10 s before it could serve a request.
set -u
D=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d); trap 'kill $SRV 2>/dev/null; rm -rf "$T"' EXIT
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
cat > "$T/srv.py" <<'PY'
import http.server, sys, os
body = open(sys.argv[2]).read().encode()
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        b = open(sys.argv[2]).read().encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()
PY
printf '{"object":"list","data":[]}' > "$T/body"
python3 "$T/srv.py" $PORT "$T/body" & SRV=$!
for i in $(seq 1 50); do curl -s -m 1 127.0.0.1:$PORT/ > /dev/null && break; sleep 0.1; done
. "$D/env.sh" > /dev/null 2>&1
fail=0
if lsk_up 3; then echo "FAIL: lsk_up passed on an empty model list"; fail=1; else echo "ok: empty model list -> not up"; fi
# HRX-like E984 (12-01): after a GPU reset loom-serve listed the model with loom.registration "failed" ("GPU queue is closed");
# lsk_up and the window's restore called live up and it served nothing for an hour. Up = a listed model whose registration is ready.
printf '{"object":"list","data":[{"object":"model","id":"Qwen/Qwen3.8-27B","loom":{"registration":"failed","error":{"code":9,"message":"GPU queue is closed"}}}]}' > "$T/body"
s0=$SECONDS; if lsk_up 20; then echo "FAIL: lsk_up passed a failed registration"; fail=1; else echo "ok: failed registration -> not up"; fi
[ $((SECONDS - s0)) -lt 10 ] && echo "ok: a failed registration returns at once" || { echo "FAIL: lsk_up waited out a failed registration"; fail=1; }
printf '{"object":"list","data":[{"object":"model","id":"Qwen/Qwen3.8-27B","loom":{"registration":"preparing"}}]}' > "$T/body"
if lsk_up 3; then echo "FAIL: lsk_up passed a registration still preparing"; fail=1; else echo "ok: preparing -> not up"; fi
printf '{"object":"list","data":[{"object":"model","id":"Qwen/Qwen3.8-27B"}]}' > "$T/body"
if lsk_up 3; then echo "FAIL: lsk_up passed a model without a registration state (fail closed)"; fail=1; else echo "ok: no registration field -> not up"; fi
printf '{"object":"list","data":[{"object":"model","id":"Qwen/Qwen3.8-27B","loom":{"kind":"text","registration": "ready"}}]}' > "$T/body"
if lsk_up 3; then echo "ok: registration ready -> up"; else echo "FAIL: lsk_up refused a ready registration"; fail=1; fi
# lsk_reg: the one registration parser (HRX-like E991 / c46: q546 and q430 each carried a copy of it beside lsk_up's own match, three
# readings of one /v1/models body that could drift apart). It prints the first listed model's state, its error when the server gives one.
reg() { printf '%s' "$1" > "$T/body"; r=$(lsk_reg 2>&1); [ "$r" = "$2" ] && echo "ok: lsk_reg $3 -> '$r'" || { echo "FAIL: lsk_reg $3 -> '$r', want '$2'"; fail=1; }; }
reg '{"object":"list","data":[]}' none "empty model list"
reg '{"object":"list","data":[{"object":"model","id":"Q","loom":{"registration":"failed","error":{"code":9,"message":"GPU queue is closed"}}}]}' \
  'failed {"code":9,"message":"GPU queue is closed"}' "failed registration (with the server's error)"
reg '{"object":"list","data":[{"object":"model","id":"Q","loom":{"registration":"preparing"}}]}' preparing "preparing"
reg '{"object":"list","data":[{"object":"model","id":"Q"}]}' - "no registration field"
reg '{"object":"list","data":[{"object":"model","id":"Q","loom":{"kind":"text","registration": "ready"}}]}' ready "ready"
reg 'not json' none "an unreadable body"
# lsk_up decides from lsk_reg, never from a parser of its own: a shadowing lsk_reg moves its verdict both ways
printf '%s' '{"object":"list","data":[{"object":"model","id":"Q","loom":{"registration":"failed"}}]}' > "$T/body"
if (lsk_reg() { echo ready; }; lsk_up 3); then echo "ok: lsk_up takes its verdict from lsk_reg (ready)"; else echo "FAIL: lsk_up ignored lsk_reg's ready"; fail=1; fi
printf '%s' '{"object":"list","data":[{"object":"model","id":"Q","loom":{"registration":"ready"}}]}' > "$T/body"
if (lsk_reg() { echo 'failed {"message":"stub"}'; }; lsk_up 3) 2> "$T/err"; then echo "FAIL: lsk_up ignored lsk_reg's failed"; fail=1
else grep -q 'registration failed: {"message":"stub"}' "$T/err" && echo "ok: lsk_up takes its verdict from lsk_reg (failed, its error on stderr)" || { echo "FAIL: lsk_up's failed line lacks lsk_reg's error ($(cat "$T/err"))"; fail=1; }; fi
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
reg '{}' none "no server on the port"
[ $fail = 0 ] && echo "test_lsk_up: PASS" || { echo "test_lsk_up: FAIL"; exit 1; }
