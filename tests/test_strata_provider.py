# SPDX-License-Identifier: Apache-2.0
"""
The Strata provider (v3/strata_assessment_20261011.md §4, §9 step 1). No live server in any test:
the HTTP layer is a fake `urlopen` that answers with SSE lines, and the facade is exercised over a
real socket against a fake Strata provider.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from ecai_harness import policy as _policy
from ecai_harness import provenance
from ecai_harness import providers
from ecai_harness.providers import (AgentTimeout, AgentUnavailable, ChatResult, OllamaChatClient, Provider,
                                    StrataProvider, _ToolCallAssembler, make_provider, options_to_openai,
                                    to_openai_messages)

TOOLS = [{"type": "function", "function": {"name": "pnl", "parameters": {"type": "object"}}}]
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


# -- a fake HTTP layer ----------------------------------------------------------------------------
class _Resp:
    def __init__(self, lines, status=200, delay=0.0):
        self._lines, self.status, self._delay = list(lines), status, delay

    def __iter__(self):
        for ln in self._lines:
            if self._delay:
                time.sleep(self._delay)
            yield ln if isinstance(ln, bytes) else (ln + "\n").encode("utf-8")

    def read(self):
        return b"".join(self)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _sse(objs):
    out = []
    for o in objs:
        out.append("data: " + (o if isinstance(o, str) else json.dumps(o)))
        out.append("")
    return out


def _chunk(delta=None, finish=None, **extra):
    c = {"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta or {},
                                                                     "finish_reason": finish}]}
    c.update(extra)
    return c


def _install(monkeypatch, routes):
    """routes: {path: callable(request_body_dict) -> _Resp | Exception}. Records the bodies sent."""
    sent = []

    def fake_urlopen(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        host, _, rest = url.split("://", 1)[1].partition("/")
        if host not in ("s", "strata.test"):                 # anything else stays genuinely unreachable
            raise urllib.error.URLError("connection refused")
        path = "/" + rest
        body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else None
        sent.append((path, body))
        for route, fn in routes.items():
            if path.startswith(route):
                r = fn(body)
                if isinstance(r, Exception):
                    raise r
                return r
        raise urllib.error.URLError("no route " + path)

    monkeypatch.setattr(providers.urllib.request, "urlopen", fake_urlopen)
    return sent


def _http_error(code, body):
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(json.dumps(body).encode("utf-8")))


# -- translation, pure --------------------------------------------------------------------------------
def test_ollama_history_becomes_chat_completions_history_with_paired_ids():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "pnl", "arguments": {"period": "2026-08"}}},
                {"id": "call_abc", "function": {"name": "fatturato", "arguments": {}}}]},
            {"role": "tool", "tool_name": "pnl", "content": "{...}"},
            {"role": "tool", "tool_name": "fatturato", "content": "{..}"},
            {"role": "assistant", "content": "done"}]
    out = to_openai_messages(msgs)
    assert out[0] == {"role": "system", "content": "s"}
    calls = out[2]["tool_calls"]
    assert calls[0]["type"] == "function" and calls[0]["function"]["arguments"] == '{"period": "2026-08"}'
    assert calls[1]["id"] == "call_abc" and calls[1]["function"]["arguments"] == "{}"
    assert out[3] == {"role": "tool", "tool_call_id": calls[0]["id"], "content": "{...}"}
    assert out[4]["tool_call_id"] == "call_abc"
    assert "tool_name" not in json.dumps(out)
    with pytest.raises(ValueError, match="preceding tool call"):
        to_openai_messages([{"role": "tool", "tool_name": "x", "content": "y"}])


def test_options_map_and_num_ctx_is_not_a_request_parameter():
    assert options_to_openai({"temperature": 0, "num_ctx": 16384, "num_predict": 900, "seed": 7}) == \
        {"temperature": 0, "max_tokens": 900, "seed": 7}
    assert options_to_openai(None) == {} and options_to_openai({"num_predict": 0}) == {}


def test_tool_calls_are_assembled_from_deltas_and_arguments_parsed():
    a = _ToolCallAssembler()
    a.add([{"index": 0, "id": "c1", "type": "function", "function": {"name": "pnl", "arguments": ""}}])
    a.add([{"index": 0, "function": {"arguments": '{"period": '}}])
    a.add([{"index": 1, "id": "c2", "function": {"name": "fatturato", "arguments": "not json"}}])
    a.add([{"index": 0, "function": {"arguments": '"2026-08"}'}}])
    r = a.result()
    assert r[0] == {"id": "c1", "function": {"name": "pnl", "arguments": {"period": "2026-08"}}}
    assert r[1]["function"]["arguments"] == "not json"       # the loop turns a string into {"_raw": …}


def test_the_request_body_says_think_off_sends_json_schema_and_refuses_both():
    p = StrataProvider(url="http://127.0.0.1:9")
    b = p.request_body("m", [{"role": "user", "content": "q"}], tools=TOOLS, think=False,
                       options={"temperature": 0, "num_ctx": 16384, "num_predict": 900})
    assert b["reasoning_effort"] == "none" and b["tools"] == TOOLS and b["max_tokens"] == 900
    assert "num_ctx" not in json.dumps(b) and "keep_alive" not in json.dumps(b)
    assert b["stream"] is True and b["stream_options"] == {"include_usage": True}
    f = p.request_body("m", [], format=SCHEMA, think=True)
    assert "reasoning_effort" not in f and "tools" not in f
    assert f["response_format"] == {"type": "json_schema",
                                    "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA}}
    with pytest.raises(ValueError, match="format"):
        p.request_body("m", [], tools=TOOLS, format=SCHEMA)
    with pytest.raises(ValueError, match="format"):
        p.chat("m", [], tools=TOOLS, format=SCHEMA)


# -- the stream -------------------------------------------------------------------------------------------
def test_a_streamed_answer_with_a_tool_call_becomes_an_ollama_shaped_result(monkeypatch):
    lines = _sse([_chunk({"role": "assistant", "content": ""}),
                  ": keep-alive",
                  _chunk({"reasoning_content": "pensiero "}),
                  _chunk({"content": "Ecco "}), _chunk({"content": "il dato."}),
                  _chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                          "function": {"name": "pnl", "arguments": '{"period":'}}]}),
                  _chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "2026-08"}'}}]}),
                  _chunk(finish="tool_calls"),
                  _chunk(usage={"prompt_tokens": 1200, "completion_tokens": 40},
                         timings={"prompt_n": 300, "prompt_ms": 250.0, "predicted_n": 40, "predicted_ms": 800.0,
                                  "cache_n": 900}),
                  "[DONE]"])
    lines[1] = ": keep-alive"                                 # a comment line, not data
    sent = _install(monkeypatch, {"/v1/chat/completions": lambda b: _Resp(lines)})
    p = StrataProvider(url="http://strata.test")
    r = p.chat("qwen3.8-flash-next-iq3_s", [{"role": "user", "content": "q"}], tools=TOOLS,
               options={"temperature": 0, "num_predict": 900})
    assert isinstance(r, ChatResult)
    assert r.content == "Ecco il dato." and r.thinking == "pensiero "
    assert r.tool_calls == [{"id": "call_1", "function": {"name": "pnl", "arguments": {"period": "2026-08"}}}]
    assert r.done_reason == "stop"                            # Ollama's word for a turn that ends in tool calls
    assert (r.prompt_eval_count, r.eval_count) == (300, 40)   # tokens READ, not tokens held by the cache
    assert r.prompt_eval_s == 0.25 and r.eval_s == 0.8 and r.ttft_s is not None and r.wall_s >= r.ttft_s
    assert sent[0][0] == "/v1/chat/completions" and sent[0][1]["model"] == "qwen3.8-flash-next-iq3_s"


def test_length_is_kept_as_length_so_the_loop_stops_retrying_a_cut_answer(monkeypatch):
    _install(monkeypatch, {"/v1/chat/completions": lambda b: _Resp(_sse([_chunk({"content": "{"}),
                                                                         _chunk(finish="length"), "[DONE]"]))})
    r = StrataProvider(url="http://s").chat("m", [], format=SCHEMA)
    assert r.content == "{" and r.done_reason == "length"


def test_a_failed_structured_output_is_an_empty_result_the_loop_retries_once_not_an_exception(monkeypatch):
    sse_err = _sse([{"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                               "message": "schema"}}, "[DONE]"])
    _install(monkeypatch, {"/v1/chat/completions": lambda b: _Resp(sse_err)})
    r = StrataProvider(url="http://s").chat("m", [{"role": "user", "content": "q"}], format=SCHEMA)
    assert r.content == "" and r.tool_calls == [] and r.done_reason == "structured_output_failed"
    # the same failure as an HTTP 502 before any stream
    _install(monkeypatch, {"/v1/chat/completions": lambda b: _http_error(
        502, {"error": {"code": "structured_output_failed", "message": "x"}})})
    r = StrataProvider(url="http://s").chat("m", [], format=SCHEMA)
    assert r.content == "" and r.done_reason == "structured_output_failed"


def test_unreachable_missing_model_and_other_errors_degrade_as_ollama_does(monkeypatch):
    _install(monkeypatch, {"/v1/chat/completions": lambda b: urllib.error.URLError("refused")})
    with pytest.raises(AgentUnavailable, match="non raggiungibile"):
        StrataProvider(url="http://s").chat("m", [])
    _install(monkeypatch, {"/v1/chat/completions": lambda b: _http_error(404, {"error": "no such model"})})
    with pytest.raises(AgentUnavailable, match="modello non trovato"):
        StrataProvider(url="http://s").chat("m", [])
    _install(monkeypatch, {"/v1/chat/completions": lambda b: _Resp(_sse([{"error": {"code": "overloaded",
                                                                                     "message": "busy"}}, "[DONE]"]))})
    with pytest.raises(AgentUnavailable, match="overloaded"):
        StrataProvider(url="http://s").chat("m", [])


def test_a_crawling_stream_is_aborted(monkeypatch):
    _install(monkeypatch, {"/v1/chat/completions": lambda b: _Resp(_sse([_chunk({"content": "a"})] * 4), delay=0.3)})
    with pytest.raises(AgentTimeout, match="stallo"):
        StrataProvider(url="http://s", request_timeout_s=5, crawl_timeout_s=0.1).chat("m", [])


# -- reachability and what the model is -------------------------------------------------------------------
def test_health_models_and_version_read_the_server_and_say_none_when_it_is_silent(monkeypatch):
    _install(monkeypatch, {
        "/health": lambda b: _Resp([json.dumps({"status": "ok", "model": "qwen3.8-flash-next-iq3_s", "loaded": True,
                                                "max_context": 131072})]),
        "/v1/models": lambda b: _Resp([json.dumps({"object": "list", "data": [{"id": "qwen3.8-flash-next-iq3_s"}]})]),
        "/props": lambda b: _Resp([json.dumps({"build_info": "Strata 0.1.41", "model_path": "x"})])})
    p = StrataProvider(url="http://s")
    assert p.ping() and p.models() == ["qwen3.8-flash-next-iq3_s"] and p.has_model("qwen3.8-flash-next-iq3_s")
    assert p.version() == "0.1.41"
    silent = StrataProvider(url="http://127.0.0.1:9", home="/nonexistent/strata")
    assert silent.ping(timeout=0.2) is False and silent.models(timeout=0.2) == [] and silent.version(timeout=0.2) is None
    d = silent.describe("m", timeout=0.3)
    assert d["digest"] is None and d["architecture"] is None and d["capabilities"] is None and d["runtime"] == "strata"


def _fake_strata_home(tmp_path, model="qwen3.8-flash-next-iq3_s", with_done_hash=True):
    """A program folder with one config over two tiny GGUF shards, as Strata's setup lays it out."""
    home = tmp_path / "Strata"
    (home / "engine").mkdir(parents=True)
    (home / "data").mkdir()
    (home / "engine" / "BUILD.json").write_text(json.dumps({"version": "0.1.41"}), encoding="utf-8")
    models = tmp_path / "Strata-data" / "models" / "IQ3_S"
    models.mkdir(parents=True)
    shards = []
    for i in (1, 2):
        p = models / f"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{i}-of-00002.gguf"
        p.write_bytes(b"GGUF" + bytes([i]) * 1000)
        shards.append(p)
        if with_done_hash and i == 1:
            (models / (p.name + ".done")).write_text("sha256 " + hashlib.sha256(p.read_bytes()).hexdigest() + "\n")
        else:
            (models / (p.name + ".done")).write_text("2026-10-10 19:55")      # the older mark: a timestamp only
    cfg = {"exe": str(home / "engine" / "strata.exe"),
           "args": ["--pack", "x", "--native", str(shards[0]), "--ple-gguf", str(shards[1]), "--max-context", "131072"],
           "model_name": model, "port": 8080}
    (home / "strata-iq3_s.json").write_text(json.dumps(cfg), encoding="utf-8")
    (home / "strata-iq3_s.shared-settings.json").write_text("{}", encoding="utf-8")
    (home / "data" / "gguf_fingerprints.json").write_text(json.dumps({
        "qwen/IQ3_S": {"arch": "qwen4exp", "bytes": 83617662656, "files": [f"IQ3_S/{s.name}" for s in shards],
                       "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"}}), encoding="utf-8")
    return home, shards


def test_describe_reads_the_config_the_fingerprints_and_the_version_but_never_invents_a_digest(tmp_path, monkeypatch):
    _install(monkeypatch, {})                                  # every host refused at once, no socket
    home, shards = _fake_strata_home(tmp_path)
    monkeypatch.setattr(providers, "STRATA_DIGEST_STORE", tmp_path / "store.json")
    p = StrataProvider(url="http://127.0.0.1:9", home=str(home))
    d = p.describe("qwen3.8-flash-next-iq3_s", timeout=0.3)
    assert d["config"].endswith("strata-iq3_s.json") and len(d["shards"]) == 2
    assert d["quantization"] == "IQ3_S" and d["architecture"] == "qwen4exp" and d["family"] == "qwen"
    assert d["parameter_size"] == "83.6 GB" and d["engine_version"] == "0.1.41"   # BUILD.json, server silent
    assert d["digest"] is None and d["digest_source"] is None
    assert p.describe("other-model", timeout=0.3)["config"] is None


def test_fingerprint_uses_the_done_mark_hashes_the_rest_and_the_digest_dies_with_a_changed_shard(tmp_path, monkeypatch):
    _install(monkeypatch, {})                                  # every host refused at once, no socket
    home, shards = _fake_strata_home(tmp_path)
    store = tmp_path / "store.json"
    monkeypatch.setattr(providers, "STRATA_DIGEST_STORE", store)
    p = StrataProvider(url="http://127.0.0.1:9", home=str(home))
    seen = []
    d = p.fingerprint("qwen3.8-flash-next-iq3_s", progress=lambda path, n: seen.append(os.path.basename(path)))
    assert d["digest"].startswith("sha256:") and d["digest_source"] == "computed+done-mark"
    assert seen and all(s.endswith("00002-of-00002.gguf") for s in seen)       # only the shard without a hash mark
    rec = json.loads(store.read_text(encoding="utf-8"))["qwen3.8-flash-next-iq3_s"]
    assert {r["source"] for r in rec["shards"]} == {"done-mark", "computed"}
    assert rec["shards"][1]["sha256"] == hashlib.sha256(shards[1].read_bytes()).hexdigest()
    expected_lines = sorted(f"{s.name} {hashlib.sha256(s.read_bytes()).hexdigest()}" for s in shards)
    assert d["digest"] == "sha256:" + hashlib.sha256("\n".join(expected_lines).encode()).hexdigest()
    # the record is evidence only while the files are the ones hashed
    assert p.describe("qwen3.8-flash-next-iq3_s", timeout=0.3)["digest"] == d["digest"]
    shards[1].write_bytes(b"GGUF" + b"\x09" * 2000)
    assert p.describe("qwen3.8-flash-next-iq3_s", timeout=0.3)["digest"] is None
    with pytest.raises(AgentUnavailable, match="model_name"):
        p.fingerprint("nope")


def test_a_maya_deepseek_config_names_its_shards_through_the_pack(tmp_path):
    """Maya's DeepSeek config says `--pack <model>/maya-ds4`: the shards are that pack's parent folder's GGUFs."""
    model = tmp_path / "Maya-S"
    (model / "maya-ds4").mkdir(parents=True)
    shards = [model / f"DeepSeek-Maya-S-IQ2_XXS-0000{i}-of-00002.gguf" for i in (1, 2)]
    for s in shards:
        s.write_bytes(b"GGUF")
    cfg = {"args": ["--pack", str(model / "maya-ds4"), "--max-context", "131072", "--tp", "2", "--dspark", "on"]}
    assert StrataProvider.shards_of(cfg) == sorted(os.path.normpath(str(s)) for s in shards)


def test_a_maya_ik2_config_names_its_gguf_with_model(tmp_path):
    """Maya 1.1.74's `maya-ik2` (Inkling 2 Mini) says `--model <file>.gguf`: that file is the shard; the drafter
    and the vision projector beside it are not; a `--model` that is a name, not a GGUF, is no shard."""
    model = tmp_path / "Inkling-2-Mini"
    model.mkdir()
    gguf = model / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
    for f in (gguf, model / "mmproj-BF16.gguf", model / "mtp.safetensors"):
        f.write_bytes(b"GGUF")
    cfg = {"args": ["--model", str(gguf), "--max-context", "131072",
                    "--draft", str(model / "mtp.safetensors"), "--drafting", "auto"]}
    assert StrataProvider.shards_of(cfg) == [os.path.normpath(str(gguf))]
    assert StrataProvider.shards_of({"args": ["--model", "inkling-2-mini", "--port", "8080"]}) == []


def _fake_maya_home(tmp_path):
    """Project Maya's layout (mw00/project-maya 1.1.15): `maya-<x>.json` with `--glm-pack <model>/pack`, no
    `--native`, no `.done` marks, no engine/BUILD.json; the version only in `/health`."""
    home = tmp_path / "project-maya"
    home.mkdir()
    models = tmp_path / "Maya-models" / "Maya-L"
    (models / "pack").mkdir(parents=True)
    shards = []
    for i in (1, 2):
        p = models / f"GLM-5.3-Flash-Maya-L-IQ3_S-0000{i}-of-00002.gguf"
        p.write_bytes(b"GGUF" + bytes([i]) * 1000)
        shards.append(p)
    cfg = {"exe": str(home / "build" / "strata.exe"),
           "args": ["--glm-pack", str(models / "pack"), "--max-context", "131072", "--kv-streaming", "on"],
           "model_name": "glm-5.3-flash", "port": 8080}
    (home / "maya-maya-l.json").write_text(json.dumps(cfg), encoding="utf-8")
    return home, shards


def test_a_maya_served_model_is_described_fingerprinted_and_versioned_from_its_own_layout(tmp_path, monkeypatch):
    _install(monkeypatch, {
        "/health": lambda b: _Resp([json.dumps({"status": "ok", "max_context": 131072, "model": "glm-5.3-flash",
                                                "version": "1.1.15"})]),
        "/props": lambda b: _Resp([json.dumps({"model_alias": "glm-5.3-flash", "total_slots": 1})]),   # no build_info
        "/v1/status": lambda b: _Resp([json.dumps({"service": "strata", "model": "glm-5.3-flash", "engine": None})]),
    })
    home, shards = _fake_maya_home(tmp_path)
    monkeypatch.setattr(providers, "STRATA_DIGEST_STORE", tmp_path / "store.json")
    p = StrataProvider(url="http://s", home=str(home))
    d = p.describe("glm-5.3-flash", timeout=0.3)
    assert d["config"].endswith("maya-maya-l.json") and len(d["shards"]) == 2       # the model folder's GGUFs
    assert d["engine_version"] == "maya 1.1.15" and d["max_context"] == 131072
    assert d["digest"] is None                                                       # never invented
    d = p.fingerprint("glm-5.3-flash")
    expected_lines = sorted(f"{s.name} {hashlib.sha256(s.read_bytes()).hexdigest()}" for s in shards)
    assert d["digest"] == "sha256:" + hashlib.sha256(chr(10).join(expected_lines).encode()).hexdigest()
    assert d["digest_source"] == "computed"                                          # no .done marks to read
    # the Strata layout is untouched by the Maya branch
    s_home, _ = _fake_strata_home(tmp_path)
    assert StrataProvider(url="http://s", home=str(s_home)).describe("glm-5.3-flash", timeout=0.3)["config"] is None


def test_strict_provenance_refuses_an_unfingerprinted_strata_model_and_accepts_a_fingerprinted_one(tmp_path, monkeypatch):
    _install(monkeypatch, {})                                  # every host refused at once, no socket
    home, _ = _fake_strata_home(tmp_path)
    monkeypatch.setattr(providers, "STRATA_DIGEST_STORE", tmp_path / "store.json")
    p = StrataProvider(url="http://127.0.0.1:9", home=str(home), request_timeout_s=1, crawl_timeout_s=1)
    monkeypatch.setattr(p, "health", lambda timeout=3.0: None)
    with pytest.raises(provenance.ProvenanceError, match="digest"):
        provenance.collect(p, "qwen3.8-flash-next-iq3_s", strict=True)
    p.fingerprint("qwen3.8-flash-next-iq3_s")
    prov = provenance.collect(p, "qwen3.8-flash-next-iq3_s", strict=True)
    assert prov["runtime"] == "StrataProvider" and prov["runtime_version"] == "0.1.41"
    assert prov["digest"].startswith("sha256:") and prov["quantization"] == "IQ3_S"


# -- the policy and the factory --------------------------------------------------------------------------
def test_a_policy_entry_names_its_runtime_and_the_factory_builds_it():
    cfg = {"ai_models": {"agent": {"policies": {
        "qwen3.8-flash-next-iq3_s": {"runtime": "strata", "url": "http://127.0.0.1:8081", "think": False},
        "qwen3.8:27b": {"think": False},
        "bad": {"runtime": "sglang"}}}}}
    s = _policy.ModelPolicy.for_lane("interactive", cfg, model="qwen3.8-flash-next-iq3_s")
    assert s.runtime == "strata" and s.runtime_url == "http://127.0.0.1:8081"
    o = _policy.ModelPolicy.for_lane("interactive", cfg, model="qwen3.8:27b")
    assert o.runtime == "ollama" and o.runtime_url is None
    with pytest.raises(AgentUnavailable, match="runtime sconosciuto"):
        _policy.ModelPolicy.for_lane("interactive", cfg, model="bad")
    sp, op = make_provider(s), make_provider(o)
    assert isinstance(sp, StrataProvider) and sp.url == "http://127.0.0.1:8081" and isinstance(sp, Provider)
    assert isinstance(op, OllamaChatClient) and op.request_timeout_s == s.request_timeout_s
    with pytest.raises(AgentUnavailable, match="runtime sconosciuto"):
        make_provider(type("P", (), {"runtime": "sglang", "runtime_url": None,
                                      "request_timeout_s": 1, "crawl_timeout_s": 1})())


def test_the_default_policy_is_byte_identical_to_before():
    pol = _policy.ModelPolicy.for_lane("interactive", {"ai_models": {"agent": {}}})
    assert pol.runtime == "ollama" and pol.runtime_url is None
    assert isinstance(make_provider(pol), OllamaChatClient)


def test_a_run_can_think_without_touching_the_policy_entry():
    from ecai_harness import evalrun
    pol = _policy.ModelPolicy(model="m")
    evalrun.apply_run_settings(pol)
    assert (pol.think, pol.num_predict, pol.request_timeout_s) == (False, 900, 240)
    evalrun.apply_run_settings(pol, think=True, num_predict=8192, request_timeout=600)
    assert (pol.think, pol.num_predict, pol.request_timeout_s) == (True, 8192, 600)
    assert make_provider(_policy.ModelPolicy(model="m", runtime="strata", request_timeout_s=600)).request_timeout_s == 600


def test_the_reasoning_goes_back_only_when_there_is_some():
    from ecai_harness.providers import to_openai_messages
    with_it = to_openai_messages([{"role": "assistant", "content": "", "thinking": "perche"}])
    without = to_openai_messages([{"role": "assistant", "content": "x"}])
    assert with_it[0]["reasoning_content"] == "perche" and "thinking" not in with_it[0]
    assert without == [{"role": "assistant", "content": "x"}]


def test_the_cli_and_the_eval_runner_no_longer_hard_wire_ollama():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("cli.py", "evalrun.py"):
        src = open(os.path.join(here, "ecai_harness", name), encoding="utf-8").read()
        assert "OllamaChatClient(" not in src and "make_provider(policy)" in src, name
