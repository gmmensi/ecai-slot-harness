# SPDX-License-Identifier: Apache-2.0
"""
The vLLM provider (`providers.VllmProvider`): a fake `vllm serve` over a fake HTTP layer and a fake
Hugging Face cache in a temporary folder, no live server. What is pinned: vLLM's health and version
endpoints, what identifies the model in a run's provenance (the weight files' SHA-256, read from the
cache's blob names or computed once by `fingerprint`), the refusal when the weights cannot be
identified, thinking through the chat template, and the policy entry that selects the runtime.

The cache's links are simulated through `providers._read_link` (one hop): on Linux (Leonardo) a cached
weight file is a symlink to the repository's `blobs/<sha256>`, which huggingface_hub 2.x makes a link
again into a shared store under another key; this test must also run where symlinks cannot be made.
"""
import hashlib
import io
import json
import urllib.error
from pathlib import Path

import pytest

from ecai_harness import provenance, providers
from ecai_harness.policy import ModelPolicy
from ecai_harness.providers import AgentUnavailable, VllmProvider

MODEL = "acme-lab/tiny-instruct"
COMMIT = "c0ffee" * 6 + "abcd"
SHA_A = "a" * 64
SHA_B = "b" * 64


class _Resp:
    def __init__(self, lines=(), status=200, body=b""):
        self._lines, self.status, self._body = list(lines), status, body

    def __iter__(self):
        for ln in self._lines:
            yield (ln + "\n").encode("utf-8")

    def read(self):
        return self._body

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _json(obj):
    return _Resp(body=json.dumps(obj).encode("utf-8"))


def _sse(objs):
    out = []
    for o in objs:
        out += ["data: " + (o if isinstance(o, str) else json.dumps(o)), ""]
    return out


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A Hugging Face cache with one snapshot of MODEL: two weight shards and a config."""
    hub = tmp_path / "hf_home" / "hub"
    repo = hub / ("models--" + MODEL.replace("/", "--"))
    snap = repo / "snapshots" / COMMIT
    snap.mkdir(parents=True)
    (repo / "blobs").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(COMMIT, encoding="utf-8")
    (snap / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"],
                                                  "torch_dtype": "bfloat16"}), encoding="utf-8")
    (snap / "model-00001-of-00002.safetensors").write_bytes(b"shard one")
    (snap / "model-00002-of-00002.safetensors").write_bytes(b"shard two")
    links = {"model-00001-of-00002.safetensors": SHA_A, "model-00002-of-00002.safetensors": SHA_B}
    shared = {}                       # repo blob sha -> its key in the shared store (huggingface_hub 2.x)
    direct = {}                       # snapshot file -> shared-store key, with no repo blob in between

    def fake_read_link(p):
        """One hop: snapshot file -> repo blobs/<sha> -> (2.x) hub/blobs/<2 hex>/<key>."""
        p = Path(p)
        if p.parent == snap and p.name in direct:
            return hub / "blobs" / direct[p.name][:2] / direct[p.name]
        if p.parent == snap and p.name in links:
            return repo / "blobs" / links[p.name]
        if p.parent == repo / "blobs" and p.name in shared:
            return hub / "blobs" / shared[p.name][:2] / shared[p.name]
        return None

    monkeypatch.setattr(providers, "_read_link", fake_read_link)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setattr(providers, "VLLM_DIGEST_STORE", tmp_path / "vllm_digests.json")
    return {"hub": hub, "repo": repo, "snap": snap, "links": links, "shared": shared, "direct": direct}


@pytest.fixture
def vllm(monkeypatch):
    """A fake `vllm serve` at http://vllm.test. Records (url, body)."""
    state = {"health": 200, "routes": {}, "sent": [], "root": MODEL}

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        host, _, rest = url.split("://", 1)[1].partition("/")
        if host != "vllm.test":
            raise urllib.error.URLError("connection refused")
        path = "/" + rest
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        state["sent"].append((url, body))
        if path == "/health":
            if state["health"] != 200:
                raise urllib.error.HTTPError(url, state["health"], "unavailable", {}, io.BytesIO(b""))
            return _Resp(body=b"")                          # vLLM: 200 with an EMPTY body
        if path == "/version":
            return _json({"version": "0.32.0"})
        if path == "/v1/models":
            return _json({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "vllm",
                                                      "root": state["root"], "max_model_len": 16384}]})
        if path == "/v1/chat/completions" and body and body.get("model") != MODEL:
            raise urllib.error.HTTPError(url, 404, "not found", {},
                                         io.BytesIO(b'{"error": {"message": "The model does not exist."}}'))
        if path in state["routes"]:
            return state["routes"][path](body)
        raise urllib.error.HTTPError(url, 404, "not found", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(providers.urllib.request, "urlopen", fake_urlopen)
    return state


def _expected_digest(links):
    lines = sorted(f"{name} {sha}" for name, sha in links.items())
    return "sha256:" + hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


# ---- reachability and version -------------------------------------------------------------------
def test_the_url_comes_from_the_environment_or_the_default(monkeypatch):
    monkeypatch.delenv(providers.VLLM_URL_ENV, raising=False)
    assert VllmProvider().url == "http://127.0.0.1:8000"
    monkeypatch.setenv(providers.VLLM_URL_ENV, "http://vllm.test/")
    assert VllmProvider().url == "http://vllm.test"


def test_no_key_is_ever_sent(monkeypatch):
    monkeypatch.setenv("NGC_API_KEY", "test-key-not-real")
    p = VllmProvider(url="https://vllm.test")
    assert p.api_key is None and "Authorization" not in p._headers()


def test_health_is_a_200_with_an_empty_body(vllm):
    p = VllmProvider(url="http://vllm.test")
    assert p.ping() and p.health() == {"status": "ready"}
    vllm["health"] = 503                                    # engine still loading
    assert not p.ping()
    assert VllmProvider(url="http://elsewhere.test").health() is None


def test_the_version_is_vllm_s(vllm):
    assert VllmProvider(url="http://vllm.test").version() == "0.32.0"


# ---- what identifies the model in a run -------------------------------------------------------
def test_a_cached_model_is_identified_by_its_blob_hashes(vllm, cache):
    d = VllmProvider(url="http://vllm.test").describe(MODEL)
    assert d["digest"] == _expected_digest(cache["links"])
    assert d["digest_source"] == f"hf-blob @{COMMIT}"
    assert d["hf_repo"] == MODEL and d["hf_revision"] == COMMIT and d["max_context"] == 16384
    assert d["architecture"] == "Qwen2ForCausalLM" and d["quantization"] == "bfloat16"
    assert d["runtime"] == "vllm" and d["engine_version"] == "0.32.0"
    assert [w["file"] for w in d["weights"]] == sorted(cache["links"])


def test_a_different_blob_is_a_different_model(vllm, cache):
    before = VllmProvider(url="http://vllm.test").describe(MODEL)["digest"]
    cache["links"]["model-00002-of-00002.safetensors"] = "c" * 64
    assert VllmProvider(url="http://vllm.test").describe(MODEL)["digest"] != before


def test_the_two_level_cache_of_huggingface_hub_2_reads_the_repo_blob_not_the_shared_key(vllm, cache):
    """Leonardo, 3 Dec 2026: repo blobs/<sha256> -> hub/blobs/bb/<other key>. Following the links to the
    end found no hash and left the run unidentified; the repo blob's name IS the SHA-256."""
    cache["shared"][SHA_A] = "bb" + "5" * 62
    cache["shared"][SHA_B] = "cd" + "7" * 62
    d = VllmProvider(url="http://vllm.test").describe(MODEL)
    assert d["digest"] == _expected_digest(cache["links"]) and d["digest_source"] == f"hf-blob @{COMMIT}"


def test_a_link_straight_into_the_shared_store_is_not_taken_for_a_sha256(vllm, cache):
    cache["direct"]["model-00001-of-00002.safetensors"] = "ee" + "1" * 62
    d = VllmProvider(url="http://vllm.test").describe(MODEL)
    assert d["digest"] is None and "run fingerprint" in d["digest_source"]


def test_a_root_given_as_the_snapshot_path_is_the_same_model(vllm, cache):
    vllm["root"] = str(cache["snap"])
    d = VllmProvider(url="http://vllm.test").describe(MODEL)
    assert d["digest"] == _expected_digest(cache["links"]) and d["hf_revision"] == COMMIT


def test_a_model_the_server_does_not_serve_has_no_identity(vllm, cache):
    assert VllmProvider(url="http://vllm.test").describe("acme-lab/other")["digest"] is None


def test_weights_not_reachable_from_here_leave_no_identity_and_say_so(vllm, cache):
    vllm["root"] = "acme-lab/not-downloaded"
    d = VllmProvider(url="http://vllm.test").describe(MODEL)
    assert d["digest"] is None and "not found" in d["digest_source"]


def test_a_plain_copy_has_no_identity_until_fingerprinted(vllm, cache):
    cache["links"].pop("model-00002-of-00002.safetensors")      # a copy, not a link into blobs/
    p = VllmProvider(url="http://vllm.test")
    d = p.describe(MODEL)
    assert d["digest"] is None and "run fingerprint" in d["digest_source"]
    with pytest.raises(provenance.ProvenanceError, match="digest"):
        provenance.collect(p, MODEL, think=False, strict=True)
    d = p.fingerprint(MODEL)
    sha_two = hashlib.sha256(b"shard two").hexdigest()
    assert d["digest"] == _expected_digest({"model-00001-of-00002.safetensors": SHA_A,
                                            "model-00002-of-00002.safetensors": sha_two})
    assert d["digest_source"] == f"computed+hf-blob @{COMMIT}"


def test_a_fingerprint_goes_stale_when_the_file_changes(vllm, cache):
    cache["links"].pop("model-00002-of-00002.safetensors")
    p = VllmProvider(url="http://vllm.test")
    assert p.fingerprint(MODEL)["digest"] is not None
    (cache["snap"] / "model-00002-of-00002.safetensors").write_bytes(b"shard two, replaced")
    assert p.describe(MODEL)["digest"] is None


def test_a_run_on_vllm_is_identifiable(vllm, cache):
    prov = provenance.collect(VllmProvider(url="http://vllm.test"), MODEL, think=False, strict=True)
    assert prov["digest"] == _expected_digest(cache["links"]) and prov["runtime_version"] == "0.32.0"


# ---- the request --------------------------------------------------------------------------------
def test_thinking_goes_through_the_chat_template():
    p = VllmProvider(url="http://vllm.test")
    body = p.request_body(MODEL, [{"role": "user", "content": "q"}], think=False)
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and "reasoning_effort" not in body
    final = p.request_body(MODEL, [{"role": "user", "content": "q"}], format={"type": "object"})
    assert final["response_format"]["type"] == "json_schema"


def test_a_streamed_answer_comes_back_and_errors_name_vllm(vllm):
    vllm["routes"]["/v1/chat/completions"] = lambda b: _Resp(_sse([
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Ricavi "}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "di agosto."}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 40, "completion_tokens": 5}},
        "[DONE]"]))
    r = VllmProvider(url="http://vllm.test").chat(MODEL, [{"role": "user", "content": "q"}])
    assert r.content == "Ricavi di agosto." and r.done_reason == "stop" and r.eval_count == 5
    with pytest.raises(AgentUnavailable, match="vLLM"):
        VllmProvider(url="http://vllm.test").chat("acme-lab/missing", [{"role": "user", "content": "q"}],
                                                   tools=[{"type": "function", "function": {"name": "x"}}])


# ---- the policy -----------------------------------------------------------------------------------
def test_a_policy_entry_with_runtime_vllm_gets_a_vllm_provider():
    cfg = {"ai_models": {"enabled": True, "agent": {
        "enabled": True, "interactive_model": MODEL,
        "policies": {MODEL: {"runtime": "vllm", "url": "http://vllm.test", "needs_manifest": False,
                             "think": False, "num_ctx": 16384, "num_predict": 900}}}}}
    p = providers.make_provider(ModelPolicy.for_lane("interactive", cfg))
    assert isinstance(p, VllmProvider) and p.url == "http://vllm.test"
