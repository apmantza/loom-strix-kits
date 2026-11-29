#!/usr/bin/env python3
"""Replay a frozen agent session (freeze.py) against any OpenAI-compatible engine, turn by turn, one request at a time.

Modes
  fixed  every turn sends the RECORDED conversation up to it: byte-identical prompts on every engine (fairest
         engine-to-engine comparison). Pessimistic on caching: the engine's own previous reply is not what the next
         turn carries, so engines that only continue an exact previous request re-prefill (run1 on Loom: turns of
         55-69k new tokens where the live run had a few hundred). --every N samples turns.
  own    each turn's history uses the engine's OWN previous replies (reasoning, text, tool calls); the recorded tool
         results are attached to the engine's tool-call ids in order. Caching behaves as in a live session; outputs
         differ between engines, so compare per-token rates and the cache columns, not totals alone. Runs a contiguous
         range of turns (--every is refused).

Per turn: context, new vs cached prompt tokens (engine-reported) next to the recording, time to first token
(client-side), prefill rate, output tokens, decode rate, wall time. Summary: session wall time, prefill/decode split.

Resume audit (common/resume_audit.py): --keep-replies stores each turn's reply in its row; --history-from LOG then replays
own mode with THAT log's replies as the history (none of this run's), so a turn sent to a fresh server carries exactly the
prompt the resumed run sent.

usage: replay.py SESSION URL MODEL [--kind loom|llama|generic] [--mode fixed|own] [--turns A:B] [--every N]
                 [--exact-length] [--max-out N] [--effort LEVEL] [--label X] [--log FILE] [--keep-replies] [--history-from LOG]
"""
import argparse
import json
import os
import statistics
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engines  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import checks  # noqa: E402  loop flag (common/checks.py)
sys.path.insert(0, os.path.join(os.environ.get("LOOM_SKILLS") or sys.exit("set LOOM_SKILLS to a loom-skills checkout"), "skills/loom-benchmark/scripts"))
from bench_common import acceptance_between, server_draft_counters  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("session")
ap.add_argument("url")
ap.add_argument("model")
ap.add_argument("--kind", default="generic", choices=["loom", "llama", "generic"])
ap.add_argument("--mode", default="fixed", choices=["fixed", "own"])
ap.add_argument("--turns", default="0:")
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--exact-length", action="store_true", help="ask the engine to ignore EOS (llama.cpp) so every engine decodes the recorded length")
ap.add_argument("--effort", default=None)
ap.add_argument("--label", default="")
ap.add_argument("--log", default=None)
ap.add_argument("--sampling", default=None, help="'card' = the Qwen3.8-27B card's set (thinking: T 1.0, top_p 0.95, top_k 20; "
                "effort none: T 0.7, top_p 0.8, top_k 20; E113), or a JSON object of body fields; default greedy (temperature 0)")
ap.add_argument("--seed", type=int, default=None, help="with --sampling: per-turn seed SEED*100000+turn (same seed, same build: same text)")
ap.add_argument("--max-out", type=int, default=0, help="fixed mode: cap each turn's output at N tokens (0 = the recorded length); "
                "bounds a runaway reply (the next fixed-mode turn re-sends the recording anyway)")
ap.add_argument("--salt", default="", help="prepended to the system prompt: a second concurrent stream of the same session shares no cached prefix")
ap.add_argument("--keep-replies", action="store_true", help="store each turn's reply (reasoning, text, tool calls) in its row")
ap.add_argument("--history-from", default=None, help="own mode: the history is the replies of this --keep-replies log (one record), "
                "not this run's; a turn whose earlier turns are missing from it fails")
a = ap.parse_args()
if a.mode == "own" and a.every != 1:
    sys.exit("--mode own replays a contiguous range of turns (the history is the engine's own output): drop --every")
if a.max_out and a.mode != "fixed":
    sys.exit("--max-out caps fixed-mode turns only: an own-mode reply cut short changes the next turn's history")
if a.history_from and a.mode != "own":
    sys.exit("--history-from replaces the engine's own replies: it needs --mode own")

S = json.load(open(a.session))
msgs, turns, tools = S["messages"], S["turns"], S["tools"]
lo, _, hi = a.turns.partition(":")
sel = list(range(len(turns)))[int(lo or 0):(int(hi) if hi else None)][::a.every]
URL = a.url.rstrip("/")


def _parses(args):
    """whether a tool call's streamed arguments parse as JSON"""
    try:
        json.loads(args)
        return True
    except ValueError:
        return False


def history(k, own):
    """Messages for turn k. In own mode the assistant messages before k are replaced by the engine's replies."""
    h = [dict(m) for m in msgs[:turns[k]["upto"]]]
    if a.salt:
        h[0] = dict(h[0], content=a.salt + "\n" + h[0]["content"])
    if not own:
        return h
    out, remap = [], {}
    for i, m in enumerate(h):
        if m["role"] == "assistant" and i in own:
            mine = dict(own[i])
            rec_ids = [t["id"] for t in m.get("tool_calls") or []]
            new_ids = [t["id"] for t in mine.get("tool_calls") or []]
            if rec_ids and not new_ids:          # the engine produced no (parseable) call: keep the recorded calls
                mine["tool_calls"] = m["tool_calls"]
                new_ids = rec_ids
            for j, rid in enumerate(rec_ids):
                remap[rid] = new_ids[min(j, len(new_ids) - 1)] if new_ids else rid
            out.append(mine)
        elif m["role"] == "tool":
            out.append(dict(m, tool_call_id=remap.get(m["tool_call_id"], m["tool_call_id"])))
        else:
            out.append(m)
    return out


CARD = {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}}


def sampling_for(effort):
    """Body fields for --sampling: the card's set by reasoning state, or the given JSON object."""
    if a.sampling == "card":
        return dict(CARD["instruct" if effort == "none" else "thinking"])
    return json.loads(a.sampling)


def frozen_history(path):
    """({message index: reply}, first turn) from a --keep-replies log of one record: the history a fresh arm must re-send"""
    recs = [json.loads(x) for x in open(path) if x.strip()]
    if len(recs) != 1:
        sys.exit(f"--history-from {path}: {len(recs)} records; give the log of the one run whose history to re-send")
    rows = [r for r in recs[0]["rows"] if not r.get("error")]
    if any("reply" not in r for r in rows):
        sys.exit(f"--history-from {path}: rows without 'reply' (that run lacked --keep-replies)")
    return {turns[r["turn"]]["upto"]: r["reply"] for r in rows}, min((r["turn"] for r in recs[0]["rows"]), default=0)


def run(k, own):
    t = turns[k]
    if frozen is not None:   # every earlier turn of the frozen run must be in it, or the prompt is not the one it sent
        gap = [j for j in range(frozen_lo, k) if turns[j]["upto"] not in own]
        if gap:
            raise RuntimeError(f"--history-from lacks the replies of turns {gap[:5]}: this prompt would not be the one it sent")
    body = {"model": a.model, "messages": history(k, own), "tools": tools, "stream": True, "stream_options": {"include_usage": True}}
    # own mode: headroom over the recorded length, so a turn is not cut inside a tool call (a dropped call changes the
    # history the next turn re-sends and breaks continuation); fixed mode keeps the recorded length
    cap = max(1, t["rec_out"]) if own is None else max(2048, 2 * t["rec_out"])
    if a.max_out and own is None:
        cap = min(cap, a.max_out)
    body.update(engines.request_params(a.kind, a.effort or t["effort"], cap, a.exact_length and own is None))
    if a.sampling:
        body.update(sampling_for(body.get("reasoning_effort")))
        if a.seed is not None:
            body["seed"] = a.seed * 100000 + k
    dc0 = server_draft_counters(a.url) if a.kind == "loom" else {}   # per-turn draft acceptance (E99: same text, different speed)
    t0, t0_epoch = time.perf_counter(), time.time()   # epoch stamps: concurrent streams share one timeline (concurrency_audit.py)
    first, usage, timings = None, {}, None
    content, reasoning, calls = [], [], {}
    with requests.post(URL + "/v1/chat/completions", json=body, stream=True, timeout=7200) as r:
        if r.status_code >= 400:   # keep the server's reason (raise_for_status drops the body)
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            timings = d.get("timings") or timings
            for c in d.get("choices") or []:
                dl = c.get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content") or dl.get("tool_calls"):
                    first = first or time.perf_counter()
                content.append(dl.get("content") or "")
                reasoning.append(dl.get("reasoning_content") or "")
                for tc in dl.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["args"] += fn.get("arguments") or ""
    end = time.perf_counter()
    pt, cached = engines.cache_stats(a.kind, usage, timings)
    out = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or 0
    reply = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        reply["reasoning_content"] = "".join(reasoning)
    if calls:   # arguments re-serialized like the chat template's tojson (json.dumps defaults), as pi sends them:
        # history reuse needs the re-sent turn to render byte-identically to what the engine retained (loom-kb cfg-review)
        def canon(args):
            try:
                return json.dumps(json.loads(args))
            except ValueError:
                return args
        reply["tool_calls"] = [{"id": c["id"] or f"call_r{k}_{i}", "type": "function", "function": {"name": c["name"], "arguments": canon(c["args"])}}
                               for i, c in sorted(calls.items())]
    ttft, gen = (first or end) - t0, end - (first or end)
    row = {"turn": k, "prompt": pt, "cached": cached, "new": pt - cached, "rec_new": t["rec_new"], "rec_cached": t["rec_cached"],
           "ttft": round(ttft, 2), "prefill_tps": round((pt - cached) / ttft, 1) if ttft > 0 else None, "out": out,
           "rec_out": t["rec_out"], "gen_s": round(gen, 2), "decode_tps": round((out - 1) / gen, 1) if gen > 0 and out > 1 else None,
           "wall": round(end - t0, 2), "rec_wall": t["rec_wall_s"], "cap": cap,
           "loop": round(checks.loop_share("".join(reasoning) + "".join(content)), 3),   # >= 0.5 over >= 64 words: a degenerate repeat, not speed
           "tools": [{"name": c["name"], "json": _parses(c["args"])} for _, c in sorted(calls.items())],   # tool calls made, args valid JSON
           # send / first token / end on the epoch clock, and a hash of the reply (reasoning, text, calls): the phase split and
           # the solo-vs-concurrent exactness check of common/concurrency_audit.py (call ids left out: server-made)
           "t_send": round(t0_epoch, 3), "t_first": round(t0_epoch + ((first or end) - t0), 3), "t_end": round(t0_epoch + (end - t0), 3),
           "out_sha": checks.reply_sha(reply)}
    if a.keep_replies:
        row["reply"] = reply
    if dc0:
        dc1 = server_draft_counters(a.url)
        row["draft_acc"] = acceptance_between(dc0, dc1)
        row["draft_proposed"] = dc1.get("draft_proposed_tokens", 0) - dc0.get("draft_proposed_tokens", 0)
        # accepted drafts counted directly: Loom 0.3.0 drops draft_proposed_tokens for an ABI 1 package (HRX-like 0.3.0 port, 11-29)
        row["draft_accepted"] = dc1.get("draft_accepted_inputs", 0) - dc0.get("draft_accepted_inputs", 0)
    return row, reply


own = {} if a.mode == "own" else None
frozen, frozen_lo = None, 0
if a.history_from:
    frozen, frozen_lo = frozen_history(a.history_from)
    own = dict(frozen)
res, t_all = [], time.perf_counter()
prev = None
for k in sel:
    try:
        row, reply = run(k, own)
    except Exception as e:   # a failing turn is a row, not the end of the run (own mode then keeps the recorded reply)
        print(f"turn {k:3d} ERROR {type(e).__name__}: {str(e)[:300]}", flush=True)
        res.append({"turn": k, "error": f"{type(e).__name__}: {str(e)[:300]}", "prompt": 0, "cached": 0, "new": 0, "ttft": 0.0,
                    "out": 0, "gen_s": 0.0, "lost": None})
        prev = None
        continue
    # continuation check: the previous request's prompt + its output is what the engine retained; a live pi session
    # reuses all of it but one token (run1: 49/49 turns). lost > 64 means the history did not extend it exactly.
    row["lost"] = (prev["prompt"] + prev["out"] - row["cached"]) if prev and sel[sel.index(k) - 1] == k - 1 else None
    prev = row
    if own is not None and frozen is None:
        own[turns[k]["upto"]] = reply      # the assistant message at that index becomes the engine's reply
    res.append(row)
    print(f"turn {k:3d} ctx {row['prompt']:6d} new {row['new']:6d} (rec {row['rec_new']:6d}) ttft {row['ttft']:6.1f}s "
          f"{row['prefill_tps'] or 0:6.0f} tok/s | out {row['out']:5d}/{row['rec_out']:5d} {row['decode_tps'] or 0:5.1f} tok/s"
          f" | wall {row['wall']:6.1f}s (rec {row['rec_wall']:.1f})"
          + (f" | lost {row['lost']}" if row["lost"] is not None else "")
          + (f" | acc {row['draft_acc']}" if row.get("draft_acc") is not None else ""), flush=True)
errors = [r for r in res if r.get("error")]
res_ok = [r for r in res if not r.get("error")]
if not res_ok:
    print(f"SUMMARY {{\"errors\": {len(errors)}}}"); sys.exit(1 if errors else 0)
wall = time.perf_counter() - t_all
pre, gen = sum(r["ttft"] for r in res_ok), sum(r["gen_s"] for r in res_ok)
newt, outt = sum(r["new"] for r in res_ok), sum(r["out"] for r in res_ok)
summary = {"label": a.label, "model": a.model, "kind": a.kind, "mode": a.mode, "sampling": a.sampling, "seed": a.seed, "session": S["name"],
           "effort": a.effort, "history_from": a.history_from, "max_out": a.max_out or None, "turns": len(res_ok), "errors": len(errors),
           "session_wall_s": round(wall, 1), "prefill_s": round(pre, 1), "decode_s": round(gen, 1), "new_tokens": newt,
           "out_tokens": outt, "prefill_tps": round(newt / pre, 1) if pre else None, "decode_tps": round(outt / gen, 1) if gen else None,
           "cache_hit": round(sum(r["cached"] for r in res_ok) / max(1, sum(r["prompt"] for r in res_ok)), 3),
           "max_ctx": max(r["prompt"] for r in res_ok),
           "continuation_misses": sum(1 for r in res_ok if r.get("lost") is not None and r["lost"] > 64), "median_ttft_s": round(statistics.median(r["ttft"] for r in res_ok), 2)}
print("SUMMARY " + json.dumps(summary), flush=True)
if a.log:
    with open(a.log, "a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "summary": summary, "rows": res}) + "\n")
