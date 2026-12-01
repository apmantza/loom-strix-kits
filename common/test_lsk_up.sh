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
[ $fail = 0 ] && echo "test_lsk_up: PASS" || { echo "test_lsk_up: FAIL"; exit 1; }
