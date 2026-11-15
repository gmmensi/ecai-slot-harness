# SPDX-License-Identifier: Apache-2.0
"""
The NVIDIA NIM provider (`providers.NimProvider`): a fake NIM over a fake HTTP layer, no live server.
What is pinned: the key only over https, the health and version endpoints of NVIDIA's API reference,
what identifies the model in a run's provenance (the active profile on a container; a stated,
weaker identity on the hosted catalogue), thinking off through the chat template, and the tool
calls streamed back as Strata's are.
"""
import io
import json
import urllib.error

import pytest

from ecai_harness import provenance, providers
from ecai_harness.policy import ModelPolicy
from ecai_harness.providers import AgentUnavailable, NimProvider

MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
PROFILE = "aeed9c5f4c7a7db6064879994008197db08f6d15db16da67cf85739f2defa939"


class _Resp:
    def __init__(self, lines=(), status=200, body=None):
        self._lines, self.status = list(lines), status
        self._body = body

    def __iter__(self):
        for ln in self._lines:
            yield (ln + "\n").encode("utf-8")

    def read(self):
        return json.dumps(self._body).encode("utf-8") if self._body is not None else b"".join(self)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _json(obj, status=200):
    r = _Resp(status=status, body=obj)
    r.read = lambda: json.dumps(obj).encode("utf-8")
    return r


def _sse(objs):
    out = []
    for o in objs:
        out += ["data: " + (o if isinstance(o, str) else json.dumps(o)), ""]
    return out


def _chunk(delta=None, finish=None, **extra):
    return dict({"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}, **extra)


@pytest.fixture
def nim(monkeypatch):
    """A fake NIM at http://nim.test and at the hosted catalogue. Records (url, headers, body)."""
    state = {"ready": 200, "routes": {}, "sent": []}

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        host, _, rest = url.split("://", 1)[1].partition("/")
        if host not in ("nim.test", "integrate.api.nvidia.com"):
            raise urllib.error.URLError("connection refused")
        path = "/" + rest
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        state["sent"].append((url, dict(req.header_items()), body))
        if path == "/v1/health/ready":
            if state["ready"] != 200:
                raise urllib.error.HTTPError(url, state["ready"], "not ready", {}, io.BytesIO(b""))
            return _json({"object": "health.response", "message": "Service is ready."})
        if path in state["routes"]:
            r = state["routes"][path](body)
            if isinstance(r, Exception):
                raise r
            return r
        raise urllib.error.HTTPError(url, 404, "not found", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(providers.urllib.request, "urlopen", fake_urlopen)
    state["routes"]["/v1/models"] = lambda b: _json({"object": "list", "data": [{"id": MODEL, "object": "model",
                                                                                "owned_by": "nvidia"}]})
    state["routes"]["/v1/version"] = lambda b: _json({"release": "2.0.10", "api": "1.0.0"})
    state["routes"]["/v1/metadata"] = lambda b: _json({"modelInfo": [{"modelUrl": "ngc://x", "shortName": MODEL}],
                                                       "activeProfile": {"id": PROFILE, "tp": "2",
                                                                         "precision": "W4A16"}})
    return state


# ---- the key ------------------------------------------------------------------------------------
def test_the_key_goes_only_over_https(monkeypatch):
    monkeypatch.setenv("NGC_API_KEY", "test-key-not-real")
    assert NimProvider(url="http://nim.test").api_key is None                    # a local container: never
    hosted = NimProvider(url=providers.NIM_HOSTED_URL)
    assert hosted.api_key == "test-key-not-real"
    assert hosted._headers()["Authorization"] == "Bearer test-key-not-real"


def test_the_key_falls_back_to_nvidia_api_key(monkeypatch):
    monkeypatch.delenv("NGC_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "other-test-key")
    assert NimProvider(url=providers.NIM_HOSTED_URL).api_key == "other-test-key"


def test_the_url_comes_from_the_environment_or_the_containers_default(monkeypatch):
    monkeypatch.delenv(providers.NIM_URL_ENV, raising=False)
    assert NimProvider().url == "http://127.0.0.1:8000"          # not localhost: ::1 first on Windows
    monkeypatch.setenv(providers.NIM_URL_ENV, "http://nim.test/")
    assert NimProvider().url == "http://nim.test"


# ---- reachability and version -------------------------------------------------------------------
def test_ready_is_the_readiness_probe(nim):
    p = NimProvider(url="http://nim.test")
    assert p.ping() and p.health() == {"status": "ready"}
    nim["ready"] = 503                                  # container up, model still loading
    assert not p.ping()


def test_the_version_is_the_nim_release(nim):
    assert NimProvider(url="http://nim.test").version() == "2.0.10"
    assert NimProvider(url=providers.NIM_HOSTED_URL).version() == "hosted"


# ---- what identifies the model in a run -------------------------------------------------------
def test_a_container_is_identified_by_its_active_profile(nim):
    d = NimProvider(url="http://nim.test").describe(MODEL)
    assert d["digest"] == f"nim-profile:{PROFILE}" and d["nim_profile"] == PROFILE
    assert d["runtime"] == "nim" and d["engine_version"] == "2.0.10"


def test_a_model_the_container_does_not_serve_has_no_identity(nim):
    assert NimProvider(url="http://nim.test").describe("nvidia/another-model")["digest"] is None


def test_the_hosted_catalogue_gets_a_weaker_identity_and_says_so(nim):
    d = NimProvider(url=providers.NIM_HOSTED_URL).describe(MODEL)
    assert d["digest"].startswith("hosted:") and "no weights digest" in d["digest_source"]


def test_a_run_on_a_container_is_identifiable(nim):
    p = NimProvider(url="http://nim.test")
    prov = provenance.collect(p, MODEL, think=False, strict=True)
    assert prov["digest"] == f"nim-profile:{PROFILE}" and prov["runtime_version"] == "2.0.10"


# ---- the request --------------------------------------------------------------------------------
def test_thinking_is_off_through_the_chat_template_and_strata_s_switch_is_not_sent():
    p = NimProvider(url="http://nim.test")
    tools = [{"type": "function", "function": {"name": "pnl_month", "parameters": {"type": "object"}}}]
    body = p.request_body(MODEL, [{"role": "user", "content": "q"}], tools=tools, think=False)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body and body["tools"] == tools
    final = p.request_body(MODEL, [{"role": "user", "content": "q"}], format={"type": "object"}, think=True)
    assert final["chat_template_kwargs"] == {"enable_thinking": True}
    assert final["response_format"]["type"] == "json_schema"


def test_a_streamed_tool_call_comes_back_assembled(nim):
    nim["routes"]["/v1/chat/completions"] = lambda b: _Resp(_sse([
        _chunk({"role": "assistant", "content": ""}),
        _chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                "function": {"name": "pnl_month", "arguments": ""}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"period": "2026-08"}'}}]}),
        _chunk(finish="tool_calls", usage={"prompt_tokens": 300, "completion_tokens": 12}),
        "[DONE]"]))
    r = NimProvider(url="http://nim.test").chat(MODEL, [{"role": "user", "content": "q"}],
                                                tools=[{"type": "function", "function": {"name": "pnl_month"}}])
    assert [c["function"]["name"] for c in r.tool_calls] == ["pnl_month"]
    assert r.tool_calls[0]["function"]["arguments"] == {"period": "2026-08"}
    assert r.prompt_eval_count == 300 and r.eval_count == 12
    sent = [b for u, h, b in nim["sent"] if u.endswith("/v1/chat/completions")][0]
    assert sent["model"] == MODEL and sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_an_unknown_model_names_nim_in_the_error(nim):
    with pytest.raises(AgentUnavailable, match="NIM"):
        NimProvider(url="http://nim.test").chat("nvidia/missing", [{"role": "user", "content": "q"}])


# ---- the policy -----------------------------------------------------------------------------------
def test_a_policy_entry_with_runtime_nim_gets_a_nim_provider():
    cfg = {"ai_models": {"enabled": True, "agent": {
        "enabled": True, "interactive_model": MODEL,
        "policies": {MODEL: {"runtime": "nim", "url": "http://nim.test", "needs_manifest": False,
                             "think": False, "num_ctx": 16384, "num_predict": 900}}}}}
    pol = ModelPolicy.for_lane("interactive", cfg)
    p = providers.make_provider(pol)
    assert isinstance(p, NimProvider) and p.url == "http://nim.test"
