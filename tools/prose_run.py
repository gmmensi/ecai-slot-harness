# SPDX-License-Identifier: Apache-2.0
"""
prose_run.py - the prose probes (eval/prose_probes_v1.yaml) against one served model, N draws.

Two-turn conversations, the model's own first answer carried into the second turn. Works against an
OpenAI-compatible server (vLLM: --api openai) or Ollama's native API (--api ollama), so the BF16 side on
Leonardo and the Q4 side on the workstation are asked the same way. Standard library and PyYAML only.

    python tools/prose_run.py --api openai --url http://127.0.0.1:8000 --model google/gemma-4-26B-A4B-it \
        --label gemma4-bf16 --out results/prose/gemma4-bf16.jsonl
    python tools/prose_run.py --api ollama --url http://127.0.0.1:11434 --model gemma4:26b \
        --label gemma4-q4 --out results/prose/gemma4-q4.jsonl

Thinking is OFF unless --think (the harness setting). Each draw has its own seed, so a draw can be re-run.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.join(HERE, "..", "eval", "prose_probes_v1.yaml")


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ask(args, messages, seed):
    t0 = time.time()
    if args.api == "openai":
        body = {"model": args.model, "messages": messages, "temperature": args.temperature,
                "max_tokens": args.max_tokens, "seed": seed, "stream": False,
                "chat_template_kwargs": {"enable_thinking": bool(args.think)}}
        r = _post(args.url.rstrip("/") + "/v1/chat/completions", body, args.timeout)
        ch = r["choices"][0]
        msg = ch["message"]
        usage = r.get("usage") or {}
        return {"answer": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "completion_tokens": usage.get("completion_tokens"), "finish": ch.get("finish_reason"),
                "wall_s": round(time.time() - t0, 2)}
    body = {"model": args.model, "messages": messages, "stream": False, "think": bool(args.think),
            "options": {"temperature": args.temperature, "num_predict": args.max_tokens, "seed": seed,
                        "num_ctx": args.num_ctx}}
    r = _post(args.url.rstrip("/") + "/api/chat", body, args.timeout)
    msg = r.get("message") or {}
    return {"answer": msg.get("content") or "", "reasoning": msg.get("thinking") or "",
            "completion_tokens": r.get("eval_count"), "finish": r.get("done_reason"),
            "wall_s": round(time.time() - t0, 2)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--api", choices=("openai", "ollama"), required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True, help="model and precision, e.g. gemma4-bf16")
    ap.add_argument("--out", required=True, help="a .jsonl file; appended to, so a stopped run resumes")
    ap.add_argument("--probes", default=PROBES)
    ap.add_argument("--langs", default="it,en")
    ap.add_argument("--topics", default="", help="comma-separated ids; default all")
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args(argv)
    with open(args.probes, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    st = spec.get("settings") or {}
    args.temperature = st.get("temperature", 0.7) if args.temperature is None else args.temperature
    args.max_tokens = st.get("max_tokens", 6000) if args.max_tokens is None else args.max_tokens
    draws = args.draws or st.get("draws", 5)
    langs = [x for x in args.langs.split(",") if x]
    wanted = {x for x in args.topics.split(",") if x}
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                done.add((d["topic"], d["lang"], d["draw"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n = 0
    with open(args.out, "a", encoding="utf-8", newline="\n") as out:
        for ti, topic in enumerate(spec["topics"]):
            if wanted and topic["id"] not in wanted:
                continue
            for lang in langs:
                for draw in range(1, draws + 1):
                    if (topic["id"], lang, draw) in done:
                        continue
                    seed = 1000 * (ti + 1) + draw
                    messages, turns = [], []
                    for i, q in enumerate(topic[lang], 1):
                        messages.append({"role": "user", "content": q})
                        r = ask(args, messages, seed)
                        messages.append({"role": "assistant", "content": r["answer"]})
                        turns.append(dict(r, turn=i, question=q))
                    row = {"label": args.label, "model": args.model, "api": args.api, "think": bool(args.think),
                           "topic": topic["id"], "lang": lang, "draw": draw, "seed": seed,
                           "temperature": args.temperature, "turns": turns,
                           "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    n += 1
                    w = sum(t["wall_s"] for t in turns)
                    print(f"{topic['id']} {lang} draw {draw}: {w:.1f} s, "
                          f"{sum((t['completion_tokens'] or 0) for t in turns)} tokens", flush=True)
    print(f"done: {n} conversation(s) written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
