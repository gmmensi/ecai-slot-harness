# SPDX-License-Identifier: Apache-2.0
"""PLAN.md steps 1.1 and 1.2 — run provenance and the provider interface. No live model."""
from __future__ import annotations

import pytest

from ecai_harness import provenance
from ecai_harness.providers import FakeOllama, OllamaChatClient, Provider, RelayProvider
from ecai_harness.transcript import Transcript


def test_a_record_has_every_field_and_nothing_else():
    prov = provenance.collect(FakeOllama([]), "fake-model", think=False)
    assert tuple(prov) == provenance.FIELDS
    assert prov["model"] == "fake-model" and prov["digest"] == "fake" and prov["think"] is False
    assert prov["runtime"] == "FakeOllama" and prov["runtime_version"] == "fake"


def test_the_backend_and_the_machine_can_be_stated_and_are_never_guessed(monkeypatch):
    monkeypatch.setenv("ECAI_GPU_BACKEND", "rocm")
    monkeypatch.setenv("ECAI_MACHINE", "px13-128")
    prov = provenance.collect(FakeOllama([]), "m")
    assert prov["gpu_backend"] == "rocm" and prov["machine"] == "px13-128"
    monkeypatch.delenv("ECAI_GPU_BACKEND")
    monkeypatch.setattr(provenance.shutil, "which", lambda name: None)
    assert provenance.gpu_backend() == "unknown"


class _NoDigest(FakeOllama):
    def describe(self, model, timeout=10.0):
        return dict(super().describe(model), digest=None)


def test_a_run_without_a_digest_is_not_recorded_as_evidence():
    assert provenance.collect(_NoDigest([]), "m")["digest"] is None          # tolerated when only reading
    with pytest.raises(provenance.ProvenanceError, match="digest"):
        provenance.collect(_NoDigest([]), "m", strict=True)


def test_an_unreachable_runtime_gives_none_not_a_value():
    client = OllamaChatClient(url="http://127.0.0.1:9", request_timeout_s=1, crawl_timeout_s=1)
    d = client.describe("qwen3.6:35b", timeout=0.5)
    assert d["digest"] is None and d["architecture"] is None and d["capabilities"] is None
    assert client.version(timeout=0.5) is None


def test_same_build_needs_the_digest_and_the_runtime_version():
    a = {"digest": "abc", "runtime_version": "0.34.3"}
    assert provenance.same_build(a, dict(a))
    assert not provenance.same_build(a, {"digest": "abc", "runtime_version": "0.32.13"})
    assert not provenance.same_build(a, {"digest": "xyz", "runtime_version": "0.34.3"})
    assert not provenance.same_build({"digest": None, "runtime_version": "x"},
                                     {"digest": None, "runtime_version": "x"})


def test_a_transcript_carries_it_and_the_august_recordings_still_load():
    tr = Transcript(question="q", state={}, provenance={"digest": "abc"})
    assert Transcript.from_dict(tr.to_dict()).provenance == {"digest": "abc"}
    old = tr.to_dict()
    del old["provenance"]                                   # the shape recorded in August
    assert Transcript.from_dict(old).provenance == {}


def test_both_clients_are_providers_and_the_relay_says_it_is_not_built():
    assert isinstance(FakeOllama([]), Provider)
    assert isinstance(OllamaChatClient(url="http://127.0.0.1:9"), Provider)
    with pytest.raises(NotImplementedError, match="step 7"):
        RelayProvider()


def test_format_and_tools_are_never_sent_together():
    tools = [{"type": "function", "function": {"name": "x", "parameters": {}}}]
    schema = {"type": "object"}
    for client in (FakeOllama([{"content": "{}"}]), OllamaChatClient(url="http://127.0.0.1:9")):
        with pytest.raises(ValueError, match="format"):
            client.chat("m", [], tools=tools, format=schema)
    fake = FakeOllama([{"content": "{}"}])
    fake.chat("m", [], format=schema)
    assert fake.requests[0]["format"] == schema and fake.requests[0]["tools"] is None


