# SPDX-License-Identifier: Apache-2.0
"""
providers.py — the model behind one interface: `chat(model, messages, tools, think, options,
keep_alive) -> ChatResult`.

Ported from branch `local-agent` (`ai_agent.py`, commit 3de498c, 18 Aug 2026). Code unchanged, with one exception: the client no longer asks the app (`utils`) for the
Ollama URL. It takes `url=`, else the environment variable `ECAI_OLLAMA_URL`, else localhost. The
package imports nothing from the v2.x application.

`OllamaChatClient` streams /api/chat with a wall timeout and a crawl detector (no chunk within
`crawl_timeout_s` aborts): the bake-off of 15 Aug saw a runner fall below 1 tok/s and hold a
request for 11 minutes. `FakeOllama` is the test double with the same interface, so no test needs
a live model.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Protocol, Tuple, runtime_checkable


@runtime_checkable
class Provider(Protocol):
    """
    What the loop needs from a model runtime, and nothing else. Implemented by `OllamaChatClient`
    and `FakeOllama`; `RelayProvider` (the tenant box reached through the cloud relay) is declared
    below and built in step 7 of PLAN.md. FreeToken (OpenAI- and Anthropic-compatible API) is a
    backup runtime that will sit behind this same interface, tested later (the product owner, 28 Sept 2026).

    `format` is a JSON schema for the final turn. It is never sent together with `tools`: on all
    three candidate models that suppressed the tool call (review of 27 Sept, 7.5).
    """
    url: str

    def ping(self, timeout: float = 3.0) -> bool: ...
    def version(self, timeout: float = 3.0) -> Optional[str]: ...
    def models(self, timeout: float = 5.0) -> List[str]: ...
    def has_model(self, name: str) -> bool: ...
    def describe(self, model: str, timeout: float = 10.0) -> Dict[str, Any]: ...
    def chat(self, model: str, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None,
             think: bool = False, options: Optional[Dict[str, Any]] = None, keep_alive: str = "15m",
             format: Optional[Dict[str, Any]] = None) -> "ChatResult": ...


class AgentUnavailable(Exception):
    """Ollama unreachable, model missing, or the model policy refused. Callers degrade to a banner."""


class AgentTimeout(Exception):
    """A request exceeded the wall timeout or crawled (no chunk within crawl_timeout_s)."""


@dataclass
class ChatResult:
    content: str = ""
    thinking: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    ttft_s: Optional[float] = None
    wall_s: float = 0.0
    prompt_eval_count: int = 0
    prompt_eval_s: float = 0.0
    eval_count: int = 0
    eval_s: float = 0.0
    load_s: float = 0.0
    done_reason: Optional[str] = None


class OllamaChatClient:
    """Thin, dependency-free client for /api/chat (streaming, tools) with timeout and crawl detection."""

    def __init__(self, url: Optional[str] = None, request_timeout_s: int = 240, crawl_timeout_s: int = 60):
        if url is None:
            url = os.environ.get("ECAI_OLLAMA_URL") or "http://localhost:11434"
        self.url = url.rstrip("/")
        self.request_timeout_s = request_timeout_s
        self.crawl_timeout_s = crawl_timeout_s

    # -- reachability -------------------------------------------------------------------------
    def ping(self, timeout: float = 3.0) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/api/version", timeout=timeout) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    def models(self, timeout: float = 5.0) -> List[str]:
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=timeout) as r:
                d = json.load(r)
            return [m.get("name", "") for m in d.get("models", [])]
        except Exception:  # noqa: BLE001
            return []

    def has_model(self, name: str) -> bool:
        return name in self.models()

    def version(self, timeout: float = 3.0) -> Optional[str]:
        try:
            with urllib.request.urlopen(f"{self.url}/api/version", timeout=timeout) as r:
                return str(json.load(r).get("version") or "") or None
        except Exception:  # noqa: BLE001
            return None

    def describe(self, model: str, timeout: float = 10.0) -> Dict[str, Any]:
        """
        What the runtime says the model IS: digest (from /api/tags), architecture, parameter
        count, experts, quantisation and capabilities (from /api/show). A field the runtime does
        not give is None, never a guess.
        """
        out: Dict[str, Any] = {"model": model, "digest": None, "family": None, "parameter_size": None,
                               "quantization": None, "architecture": None, "parameter_count": None,
                               "expert_count": None, "expert_used_count": None, "capabilities": None}
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=timeout) as r:
                for m in json.load(r).get("models", []):
                    if m.get("name") == model:
                        out["digest"] = m.get("digest")
                        break
        except Exception:  # noqa: BLE001
            pass
        try:
            req = urllib.request.Request(f"{self.url}/api/show", data=json.dumps({"model": model}).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            det, info = d.get("details") or {}, d.get("model_info") or {}
            out["family"] = det.get("family")
            out["parameter_size"] = det.get("parameter_size")
            out["quantization"] = det.get("quantization_level")
            out["architecture"] = info.get("general.architecture")
            out["parameter_count"] = info.get("general.parameter_count")
            for k, v in info.items():
                if k.endswith(".expert_count"):
                    out["expert_count"] = v
                elif k.endswith(".expert_used_count"):
                    out["expert_used_count"] = v
            out["capabilities"] = d.get("capabilities")
        except Exception:  # noqa: BLE001
            pass
        return out

    # -- chat ---------------------------------------------------------------------------------
    def chat(self, model: str, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None,
             think: bool = False, options: Optional[Dict[str, Any]] = None, keep_alive: str = "15m",
             format: Optional[Dict[str, Any]] = None) -> ChatResult:
        if tools and format is not None:
            raise ValueError("format and tools in one request: the tool call is suppressed (review 27 Sept, 7.5); "
                             "the final JSON turn is its own generation")
        body = {"model": model, "messages": messages, "stream": True, "think": think, "keep_alive": keep_alive,
                "options": options or {}}
        if tools:
            body["tools"] = tools
        if format is not None:
            body["format"] = format
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            # First byte may take a model LOAD (30-50 s on the appliance) plus a queue behind another
            # request: allow the wall timeout here; the crawl timeout applies between chunks.
            resp = urllib.request.urlopen(req, timeout=self.request_timeout_s)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:  # noqa: BLE001
                pass
            if exc.code == 404:
                raise AgentUnavailable(f"modello non trovato su Ollama: {model} {detail}") from exc
            raise AgentUnavailable(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            raise AgentUnavailable(f"Ollama non raggiungibile su {self.url}: {exc}") from exc
        try:
            return self._read_stream(resp, t0)
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

    def _read_stream(self, resp, t0: float) -> ChatResult:
        """
        Read the NDJSON stream on a helper thread; the main thread waits per chunk with
        crawl_timeout_s and for the whole request with request_timeout_s. Either overrun aborts.
        """
        q: "queue.Queue" = queue.Queue()

        def pump():
            try:
                for raw in resp:
                    q.put(raw)
                q.put(None)
            except Exception as exc:  # noqa: BLE001
                q.put(exc)

        threading.Thread(target=pump, daemon=True).start()
        r = ChatResult()
        content, thinking = [], []
        while True:
            remaining = self.request_timeout_s - (time.perf_counter() - t0)
            if remaining <= 0:
                raise AgentTimeout(f"richiesta oltre {self.request_timeout_s}s")
            try:
                item = q.get(timeout=min(self.crawl_timeout_s, remaining))
            except queue.Empty:
                raise AgentTimeout(f"nessun token per {self.crawl_timeout_s}s (runner in stallo)")
            if item is None:
                break
            if isinstance(item, Exception):
                raise AgentTimeout(f"stream interrotto: {item}")
            line = item.decode("utf-8", errors="replace").strip() if isinstance(item, bytes) else str(item).strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = chunk.get("message") or {}
            c, th, tc = msg.get("content") or "", msg.get("thinking") or "", msg.get("tool_calls") or []
            if (c or tc) and r.ttft_s is None:
                r.ttft_s = time.perf_counter() - t0
            if c:
                content.append(c)
            if th:
                thinking.append(th)
            if tc:
                r.tool_calls.extend(tc)
            if chunk.get("done"):
                r.prompt_eval_count = int(chunk.get("prompt_eval_count", 0) or 0)
                r.prompt_eval_s = (chunk.get("prompt_eval_duration", 0) or 0) / 1e9
                r.eval_count = int(chunk.get("eval_count", 0) or 0)
                r.eval_s = (chunk.get("eval_duration", 0) or 0) / 1e9
                r.load_s = (chunk.get("load_duration", 0) or 0) / 1e9
                r.done_reason = chunk.get("done_reason")
        r.content, r.thinking = "".join(content), "".join(thinking)
        r.wall_s = time.perf_counter() - t0
        if r.ttft_s is None:
            r.ttft_s = r.wall_s
        return r


class FakeOllama:
    """
    Test double with the client's interface. `script` is a list of responses in order; each is a
    dict {content, tool_calls, thinking} or an Exception to raise. Records every request in `.requests`.
    """

    def __init__(self, script: List[Any], url: str = "fake://ollama"):
        self.script = list(script)
        self.requests: List[Dict[str, Any]] = []
        self.url = url

    def ping(self, timeout: float = 3.0) -> bool:
        return True

    def models(self, timeout: float = 5.0) -> List[str]:
        return ["fake"]

    def has_model(self, name: str) -> bool:
        return True

    def version(self, timeout: float = 3.0) -> Optional[str]:
        return "fake"

    def describe(self, model: str, timeout: float = 10.0) -> Dict[str, Any]:
        return {"model": model, "digest": "fake", "family": "fake", "parameter_size": None,
                "quantization": None, "architecture": "fake", "parameter_count": None,
                "expert_count": None, "expert_used_count": None, "capabilities": ["completion", "tools"]}

    def chat(self, model, messages, tools=None, think=False, options=None, keep_alive="15m",
             format=None) -> ChatResult:
        if tools and format is not None:
            raise ValueError("format and tools in one request")
        self.requests.append({"model": model, "messages": [dict(m) for m in messages], "tools": tools,
                              "think": think, "options": options, "keep_alive": keep_alive,
                              "format": format})
        if not self.script:
            raise AssertionError("FakeOllama: script exhausted")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        r = ChatResult(content=step.get("content", ""), thinking=step.get("thinking", ""),
                       tool_calls=[{"function": {"name": tc[0], "arguments": tc[1]}} if isinstance(tc, tuple) else tc
                                   for tc in step.get("tool_calls", [])],
                       ttft_s=0.01, wall_s=0.02, prompt_eval_count=100, prompt_eval_s=0.1,
                       eval_count=step.get("eval_count", 20), eval_s=0.5, done_reason="stop")
        return r


class RelayProvider:
    """
    The tenant box reached through the cloud relay: the box connects OUTBOUND, pulls jobs, streams
    tokens back. One box, one tenant (the product owner, 28 Sept 2026). NOT BUILT: PLAN.md step 7.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("RelayProvider is not built yet (v3/harness/PLAN.md, step 7)")


# =============================================================================================
# Strata — the OpenAI-compatible local runtime (v3/strata_assessment_20261011.md §4, §9 step 1)
# =============================================================================================
#
# Strata serves ONE model on 127.0.0.1:8080 (`GET /health`, `GET /v1/models`, `GET /props`,
# `POST /v1/chat/completions`, SSE when `stream` is true). The loop speaks Ollama's shapes
# (`think`, `options`, `format`, tool results as `{"role": "tool", "tool_name": …}`, tool calls
# with `arguments` as a dict); this provider translates both ways so the loop, the eval and the
# bake-off are not changed. What has no counterpart is said, not guessed:
#   - `num_ctx` is fixed at server start (`--max-context`); it is reported by `describe()`,
#     never sent;
#   - `keep_alive` does not exist (one resident model); ignored;
#   - the final JSON turn uses `response_format: json_schema`, which Strata VALIDATES (no
#     grammar); a failure is HTTP 502 / an SSE error `structured_output_failed` with no content.
#     That comes back as a ChatResult with empty content and `done_reason` set, so the loop's
#     own single retry fires (CONTRACT, the final turn);
#   - the model digest is NOT given by the server. `describe()` reads it from the harness's
#     digest store, written by `fingerprint()` from the `.done` marks Strata's setup leaves
#     (`sha256 <hex>`, newer setups) or by hashing the GGUF shards (older ones). Until then the
#     digest is None and a strict provenance run refuses, as ground rule 1 wants.

STRATA_DEFAULT_URL = "http://127.0.0.1:8080"
STRATA_URL_ENV = "ECAI_STRATA_URL"
STRATA_HOME_ENV = "ECAI_STRATA_HOME"                      # the program folder: configs, engine/BUILD.json
STRATA_DIGEST_STORE = Path(__file__).resolve().parent / "data" / "strata_digests.json"
_STRATA_SHARD_RE = re.compile(r"^(?P<stem>.*)-(?P<i>\d{5})-of-(?P<n>\d{5})\.gguf$", re.I)
_FINISH_TO_DONE = {"stop": "stop", "tool_calls": "stop", "length": "length"}


def strata_home() -> Path:
    return Path(os.environ.get(STRATA_HOME_ENV) or (Path.home() / "Strata"))


def options_to_openai(options: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Ollama `options` → Chat Completions parameters. `num_ctx` has no request-level counterpart."""
    out: Dict[str, Any] = {}
    if not options:
        return out
    if "temperature" in options:
        out["temperature"] = options["temperature"]
    if options.get("num_predict"):
        out["max_tokens"] = int(options["num_predict"])
    for k in ("seed", "top_p", "presence_penalty", "frequency_penalty"):
        if k in options:
            out[k] = options[k]
    return out


def to_openai_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Ollama-shaped history → Chat Completions history. Assistant tool calls get an `id` (kept if
    the provider gave one) and arguments as a JSON string; each following `role: tool` message is
    paired with those ids IN ORDER, which is the order the loop appends them in.
    """
    out: List[Dict[str, Any]] = []
    pending: List[str] = []
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "assistant":
            new: Dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("thinking"):            # think on: the turn's reasoning goes back with its tool call
                new["reasoning_content"] = m["thinking"]
            calls = m.get("tool_calls") or []
            if calls:
                pending = []
                conv = []
                for j, tc in enumerate(calls):
                    fn = tc.get("function") or {}
                    cid = str(tc.get("id") or f"call_{i}_{j}")
                    args = fn.get("arguments")
                    if not isinstance(args, str):
                        args = json.dumps({} if args is None else args, ensure_ascii=False)
                    conv.append({"id": cid, "type": "function",
                                 "function": {"name": str(fn.get("name") or ""), "arguments": args}})
                    pending.append(cid)
                new["tool_calls"] = conv
            out.append(new)
        elif role == "tool":
            if not pending:
                raise ValueError("a tool result without a preceding tool call cannot be paired with an id")
            out.append({"role": "tool", "tool_call_id": pending.pop(0), "content": m.get("content") or ""})
        else:
            out.append({"role": str(role), "content": m.get("content") or ""})
    return out


class _ToolCallAssembler:
    """Tool calls arrive by `index`, the name first and the arguments piece by piece."""

    def __init__(self):
        self.calls: Dict[int, Dict[str, Any]] = {}

    def add(self, deltas: List[Dict[str, Any]]) -> None:
        for d in deltas or []:
            idx = int(d.get("index", len(self.calls)))
            slot = self.calls.setdefault(idx, {"id": None, "name": "", "args": ""})
            if d.get("id"):
                slot["id"] = str(d["id"])
            fn = d.get("function") or {}
            if fn.get("name"):
                slot["name"] = str(fn["name"])
            if fn.get("arguments"):
                slot["args"] += str(fn["arguments"])

    def result(self) -> List[Dict[str, Any]]:
        out = []
        for idx in sorted(self.calls):
            s = self.calls[idx]
            args: Any = {}
            if s["args"]:
                try:
                    args = json.loads(s["args"])
                except json.JSONDecodeError:
                    args = s["args"]                       # the loop keeps a string as {"_raw": …}
            tc: Dict[str, Any] = {"function": {"name": s["name"], "arguments": args}}
            if s["id"]:
                tc["id"] = s["id"]
            out.append(tc)
        return out


class StrataProvider:
    """Strata behind the Provider interface. Dependency-free (urllib), streaming, timeouts as Ollama's."""
    NAME = "Strata"

    def __init__(self, url: Optional[str] = None, request_timeout_s: int = 240, crawl_timeout_s: int = 60,
                 home: Optional[str] = None, api_key: Optional[str] = None):
        if url is None:
            url = os.environ.get(STRATA_URL_ENV) or STRATA_DEFAULT_URL
        self.url = url.rstrip("/")
        self.request_timeout_s = request_timeout_s
        self.crawl_timeout_s = crawl_timeout_s
        self.home = Path(home) if home else strata_home()
        self.api_key = api_key or os.environ.get("ECAI_STRATA_API_KEY")

    # -- http ---------------------------------------------------------------------------------
    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _get_json(self, path: str, timeout: float) -> Optional[Dict[str, Any]]:
        try:
            req = urllib.request.Request(f"{self.url}{path}", headers=self._headers())
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 200:
                    return None
                return json.load(r)
        except Exception:  # noqa: BLE001
            return None

    def _get_status(self, path: str, timeout: float) -> Optional[int]:
        """The HTTP status of a GET, for endpoints that answer with an empty body. None: no answer."""
        try:
            req = urllib.request.Request(f"{self.url}{path}", headers=self._headers())
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return int(r.status)
        except urllib.error.HTTPError as exc:
            return int(exc.code)
        except Exception:  # noqa: BLE001
            return None

    # -- reachability -------------------------------------------------------------------------
    def health(self, timeout: float = 3.0) -> Optional[Dict[str, Any]]:
        """`/health`: status, model, loaded, max_context. None when the server does not answer 200."""
        return self._get_json("/health", timeout)

    def ping(self, timeout: float = 3.0) -> bool:
        return self.health(timeout) is not None

    def version(self, timeout: float = 3.0) -> Optional[str]:
        """The engine version: `/props` build_info ("Strata 0.1.41"), else `/v1/status` engine,
        else the local `engine/BUILD.json`. None when none of them says."""
        props = self._get_json("/props", timeout) or {}
        bi = str(props.get("build_info") or "")
        if bi.lower().startswith("strata "):
            return bi.split(None, 1)[1].strip() or None
        status = self._get_json("/v1/status", timeout) or {}
        if status.get("engine"):
            return str(status["engine"])
        # Project Maya (mw00/project-maya, Strata's engine built for GLM-5.3-Flash) leaves `build_info`
        # and `engine` empty and names its own version in `/health`; said as "maya <version>".
        health = self._get_json("/health", timeout) or {}
        if health.get("version"):
            return f"maya {health['version']}"
        try:
            d = json.loads((self.home / "engine" / "BUILD.json").read_text(encoding="utf-8"))
            return str(d.get("version") or "") or None
        except Exception:  # noqa: BLE001
            return None

    def models(self, timeout: float = 5.0) -> List[str]:
        d = self._get_json("/v1/models", timeout) or {}
        return [str(m.get("id") or "") for m in d.get("data", []) if m.get("id")]

    def has_model(self, name: str) -> bool:
        return name in self.models()

    # -- what the model IS ----------------------------------------------------------------------
    def config_for(self, model: str) -> Optional[Dict[str, Any]]:
        """The `strata-<x>.json` (or Maya's `maya-<x>.json`) whose `model_name` is `model`, read from the program folder."""
        for p in sorted(glob.glob(str(self.home / "strata-*.json")) + glob.glob(str(self.home / "maya-*.json"))):
            if p.endswith(".shared-settings.json"):
                continue
            try:
                d = json.loads(Path(p).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if d.get("model_name") == model:
                d["_path"] = p
                return d
        return None

    @staticmethod
    def shards_of(config: Dict[str, Any]) -> List[str]:
        """Every GGUF shard the config's `--native` / `--ple-gguf` files belong to (the split's siblings included).
        A Maya config names no shard: its `--glm-pack DIR` is the pack the installer builds INSIDE the model
        folder, so the shards are that folder's GGUF files (the pack's own folder holds none).
        Maya's `maya-ik2` engine (Inkling 2 Mini, Maya 1.1.74) names the GGUF itself with `--model FILE.gguf`;
        a `--model` that is not a GGUF path is not a shard. The drafter (`--draft`) and the vision
        projector are not the model's weights and are left out."""
        args = list(config.get("args") or [])
        paths = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("--native", "--ple-gguf")
                 or (a == "--model" and args[i + 1].lower().endswith(".gguf"))]
        out: List[str] = []
        for i, a in enumerate(args[:-1]):
            if a in ("--glm-pack", "--pack"):              # (--pack: Maya's DeepSeek config, the same layout)
                out.extend(glob.glob(os.path.join(os.path.dirname(os.path.normpath(args[i + 1])), "*.gguf")))
        for p in paths:
            m = _STRATA_SHARD_RE.match(os.path.basename(p))
            if m:
                pattern = os.path.join(os.path.dirname(p), f"{m.group('stem')}-*-of-{m.group('n')}.gguf")
                out.extend(glob.glob(pattern))
            else:
                out.append(p)
        return sorted(set(os.path.normpath(x) for x in out))

    def _fingerprints(self) -> Dict[str, Any]:
        try:
            return json.loads((self.home / "data" / "gguf_fingerprints.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    @staticmethod
    def _load_store() -> Dict[str, Any]:
        try:
            return json.loads(STRATA_DIGEST_STORE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    @staticmethod
    def _stat(path: str) -> Dict[str, Any]:
        st = os.stat(path)
        return {"path": path, "size": st.st_size, "mtime": int(st.st_mtime)}

    def describe(self, model: str, timeout: float = 10.0) -> Dict[str, Any]:
        """
        Ollama's keys plus Strata's own. `digest` comes from the digest store only (see
        `fingerprint`); a shard that moved, grew or was replaced since makes it None again.
        """
        out: Dict[str, Any] = {"model": model, "digest": None, "family": None, "parameter_size": None,
                               "quantization": None, "architecture": None, "parameter_count": None,
                               "expert_count": None, "expert_used_count": None, "capabilities": None,
                               "runtime": "strata", "engine_version": self.version(timeout=min(timeout, 3.0)),
                               "max_context": None, "config": None, "shards": [], "digest_source": None}
        h = self.health(timeout=min(timeout, 3.0)) or {}
        if h.get("model") == model and h.get("max_context") is not None:
            out["max_context"] = h.get("max_context")
        cfg = self.config_for(model)
        if cfg is None:
            return out
        out["config"] = cfg.get("_path")
        out["capabilities"] = ["completion", "tools"]
        shards = self.shards_of(cfg)
        out["shards"] = shards
        if shards:
            base = os.path.basename(shards[0])
            for key, fp in self._fingerprints().items():
                if any(os.path.basename(f) == base for f in fp.get("files", [])):
                    out["family"] = key.split("/", 1)[0]
                    out["quantization"] = key.split("/", 1)[-1]
                    out["architecture"] = fp.get("arch")
                    out["parameter_size"] = f"{fp.get('bytes', 0) / 1e9:.1f} GB" if fp.get("bytes") else None
                    break
            if out["quantization"] is None:
                m = _STRATA_SHARD_RE.match(base)
                out["quantization"] = (m.group("stem").rsplit("-", 1)[-1] if m else None)
        rec = self._load_store().get(model)
        if rec and [dict(s, sha256=None, source=None) for s in rec.get("shards", [])] == \
                [dict(self._stat(p), sha256=None, source=None) for p in shards if os.path.exists(p)] and shards:
            out["digest"] = rec.get("digest")
            out["digest_source"] = rec.get("source")
        return out

    def fingerprint(self, model: str, progress=None) -> Dict[str, Any]:
        """
        Compute and store the model digest: per shard the `sha256 <hex>` of its `.done` mark when
        present, else the file's SHA-256 (84 to 111 GB: minutes, once). The model digest is the
        SHA-256 of the sorted "basename sha256" lines. Returns `describe(model)` afterwards.
        """
        cfg = self.config_for(model)
        if cfg is None:
            raise AgentUnavailable(f"nessun strata-*.json con model_name={model!r} in {self.home}")
        shards = self.shards_of(cfg)
        if not shards:
            raise AgentUnavailable(f"la configurazione {cfg.get('_path')} non indica file GGUF")
        rows = []
        sources = set()
        for p in shards:
            if not os.path.exists(p):
                raise AgentUnavailable(f"shard mancante: {p}")
            sha, source = None, None
            done = Path(p + ".done")
            if done.exists():
                txt = done.read_text(encoding="utf-8", errors="replace").strip()
                m = re.match(r"^sha256\s+([0-9a-fA-F]{64})$", txt)
                if m:
                    sha, source = m.group(1).lower(), "done-mark"
            if sha is None:
                hsh = hashlib.sha256()
                with open(p, "rb") as fh:
                    while True:
                        block = fh.read(64 * 1024 * 1024)
                        if not block:
                            break
                        hsh.update(block)
                        if progress:
                            progress(p, len(block))
                sha, source = hsh.hexdigest(), "computed"
            sources.add(source)
            rows.append(dict(self._stat(p), sha256=sha, source=source))
        lines = sorted(f"{os.path.basename(r['path'])} {r['sha256']}" for r in rows)
        digest = "sha256:" + hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
        store = self._load_store()
        store[model] = {"digest": digest, "shards": rows, "source": "+".join(sorted(sources)),
                        "config": cfg.get("_path"), "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        STRATA_DIGEST_STORE.parent.mkdir(parents=True, exist_ok=True)
        STRATA_DIGEST_STORE.write_text(json.dumps(store, indent=1, ensure_ascii=False), encoding="utf-8")
        return self.describe(model)

    # -- chat ---------------------------------------------------------------------------------
    def request_body(self, model: str, messages: List[Dict[str, Any]], tools=None, think: bool = False,
                     options=None, format=None, stream: bool = True) -> Dict[str, Any]:
        if tools and format is not None:
            raise ValueError("format and tools in one request: the tool call is suppressed (review 27 Sept, 7.5); "
                             "the final JSON turn is its own generation")
        body: Dict[str, Any] = {"model": model, "messages": to_openai_messages(messages), "stream": stream}
        body.update(options_to_openai(options))
        if not think:
            body["reasoning_effort"] = "none"
        if tools:
            body["tools"] = tools
        if format is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "answer", "strict": True, "schema": format}}
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def stream(self, model: str, messages: List[Dict[str, Any]], tools=None, think: bool = False, options=None,
               format=None) -> Iterator[Dict[str, Any]]:
        """
        Yields {"content": str} | {"thinking": str} | {"tool_calls": [...]} | {"done": ChatResult}.
        Both timeouts as the Ollama client's: the wall over the request, the crawl between chunks.
        """
        body = self.request_body(model, messages, tools, think, options, format, stream=True)
        req = urllib.request.Request(f"{self.url}/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers=self._headers())
        t0 = time.perf_counter()
        try:
            resp = urllib.request.urlopen(req, timeout=self.request_timeout_s)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:600]
            except Exception:  # noqa: BLE001
                pass
            if exc.code == 502 and "structured_output_failed" in detail:
                yield {"done": ChatResult(done_reason="structured_output_failed", wall_s=time.perf_counter() - t0,
                                          ttft_s=time.perf_counter() - t0)}
                return
            if exc.code == 404:
                raise AgentUnavailable(f"modello non trovato su {self.NAME}: {model} {detail}") from exc
            raise AgentUnavailable(f"{self.NAME} HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            raise AgentUnavailable(f"{self.NAME} non raggiungibile su {self.url}: {exc}") from exc
        try:
            yield from self._read_sse(resp, t0)
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

    def _read_sse(self, resp, t0: float) -> Iterator[Dict[str, Any]]:
        q: "queue.Queue" = queue.Queue()

        def pump():
            try:
                for raw in resp:
                    q.put(raw)
                q.put(None)
            except Exception as exc:  # noqa: BLE001
                q.put(exc)

        threading.Thread(target=pump, daemon=True).start()
        r = ChatResult()
        asm = _ToolCallAssembler()
        content: List[str] = []
        thinking: List[str] = []
        finish: Optional[str] = None
        usage: Dict[str, Any] = {}
        timings: Dict[str, Any] = {}
        while True:
            remaining = self.request_timeout_s - (time.perf_counter() - t0)
            if remaining <= 0:
                raise AgentTimeout(f"richiesta oltre {self.request_timeout_s}s")
            try:
                item = q.get(timeout=min(self.crawl_timeout_s, remaining))
            except queue.Empty:
                raise AgentTimeout(f"nessun token per {self.crawl_timeout_s}s (runner in stallo)")
            if item is None:
                break
            if isinstance(item, Exception):
                raise AgentTimeout(f"stream interrotto: {item}")
            line = item.decode("utf-8", errors="replace").strip() if isinstance(item, bytes) else str(item).strip()
            if not line or line.startswith(":"):            # keep-alive comments while the prompt is read
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            err = chunk.get("error")
            if err:
                code = str(err.get("code") or err.get("type") or "")
                if code == "structured_output_failed":
                    r.done_reason = "structured_output_failed"
                    finish = finish or "structured_output_failed"
                    continue
                raise AgentUnavailable(f"{self.NAME}: {code or 'errore'}: {err.get('message') or ''}"[:400])
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            for ch in chunk.get("choices") or []:
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                th = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tc = delta.get("tool_calls") or []
                if (c or tc) and r.ttft_s is None:
                    r.ttft_s = time.perf_counter() - t0
                if c:
                    content.append(c)
                    yield {"content": c}
                if th:
                    thinking.append(th)
                    yield {"thinking": th}
                if tc:
                    asm.add(tc)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
        r.content, r.thinking = "".join(content), "".join(thinking)
        r.tool_calls = asm.result()
        if r.tool_calls:
            yield {"tool_calls": r.tool_calls}
        r.wall_s = time.perf_counter() - t0
        if r.ttft_s is None:
            r.ttft_s = r.wall_s
        if r.done_reason is None:
            r.done_reason = _FINISH_TO_DONE.get(str(finish), finish)
        r.prompt_eval_count = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
        r.prompt_eval_s = float(timings.get("prompt_ms") or 0) / 1000.0
        r.eval_count = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
        r.eval_s = float(timings.get("predicted_ms") or 0) / 1000.0
        yield {"done": r}

    def chat(self, model: str, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None,
             think: bool = False, options: Optional[Dict[str, Any]] = None, keep_alive: str = "15m",
             format: Optional[Dict[str, Any]] = None) -> ChatResult:
        result: Optional[ChatResult] = None
        for ev in self.stream(model, messages, tools=tools, think=think, options=options, format=format):
            if "done" in ev:
                result = ev["done"]
        if result is None:                                 # the stream ended without a terminal chunk
            raise AgentTimeout("stream chiuso senza chunk finale")
        return result


# ---------------------------------------------------------------------------------------------
# NVIDIA NIM (CINECA Open Hackathon, Dec 2026): a self-hosted container or the hosted catalogue
# ---------------------------------------------------------------------------------------------
NIM_URL_ENV = "ECAI_NIM_URL"
NIM_DEFAULT_URL = "http://127.0.0.1:8000"   # the container's port; NOT "localhost": on Windows it resolves to ::1
                                           # first, which a WSL2 port forward does not answer, and every request
                                           # then waits out the 21 s TCP connect timeout (measured 15 Nov 2026)
NIM_HOSTED_URL = "https://integrate.api.nvidia.com"
NIM_KEY_ENVS = ("NGC_API_KEY", "NVIDIA_API_KEY")


def _nim_profile_id(metadata: Any) -> Optional[str]:
    """The active profile's id anywhere in `/v1/metadata` (a key holding "profile" with an id in it)."""
    if isinstance(metadata, dict):
        for k, v in metadata.items():
            if "profile" in str(k).lower():
                if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{16,}", v):
                    return v
                if isinstance(v, dict):
                    for ik in ("id", "profile_id", "profileId"):
                        if isinstance(v.get(ik), str) and v[ik]:
                            return v[ik]
            found = _nim_profile_id(v)
            if found:
                return found
    elif isinstance(metadata, list):
        for v in metadata:
            found = _nim_profile_id(v)
            if found:
                return found
    return None


class NimProvider(StrataProvider):
    """
    NVIDIA NIM for LLMs behind the Provider interface: OpenAI Chat Completions, so the streaming,
    the tool-call assembly and the timeouts are Strata's. What differs, from NVIDIA's API reference:

      health    GET /v1/health/ready (200 when the model is loaded); the hosted catalogue has none,
                so a non-empty /v1/models stands in for it there
      version   GET /v1/version (NIM release and OpenAPI version); hosted: "hosted"
      identity  GET /v1/metadata gives the ACTIVE PROFILE, whose id pins engine, precision and
                tensor-parallel size: the run's `digest` is "nim-profile:<id>". A hosted endpoint
                gives no weights digest; the run records "hosted:<sha256 of its /v1/models entry>"
                and says so in `digest_source`. Neither is a hash of the weights.
      key       read from NGC_API_KEY (else NVIDIA_API_KEY) and sent ONLY over https: a local
                container on http never receives it, and the key is never written anywhere
      thinking  off through the chat template (`chat_template_kwargs.enable_thinking`), the
                NVIDIA Nemotron convention; NOT verified on a live NIM yet: the first run says
    """
    NAME = "NIM"

    def __init__(self, url: Optional[str] = None, request_timeout_s: int = 240, crawl_timeout_s: int = 60,
                 api_key: Optional[str] = None):
        if url is None:
            url = os.environ.get(NIM_URL_ENV) or NIM_DEFAULT_URL
        super().__init__(url=url, request_timeout_s=request_timeout_s, crawl_timeout_s=crawl_timeout_s,
                         home=os.devnull, api_key=None)
        key = api_key
        if key is None:
            key = next((os.environ[e] for e in NIM_KEY_ENVS if os.environ.get(e)), None)
        self.api_key = key if (key and self.url.lower().startswith("https://")) else None

    @property
    def hosted(self) -> bool:
        return self.url.lower().startswith(NIM_HOSTED_URL)

    def health(self, timeout: float = 3.0) -> Optional[Dict[str, Any]]:
        if not self.hosted:
            return {"status": "ready"} if self._get_status("/v1/health/ready", timeout) == 200 else None
        return {"status": "ready"} if self.models(timeout=timeout) else None

    def version(self, timeout: float = 3.0) -> Optional[str]:
        if self.hosted:
            return "hosted"
        d = self._get_json("/v1/version", timeout) or {}
        for k in ("release", "version", "nim_version", "nimVersion"):
            if d.get(k):
                return str(d[k])
        return json.dumps(d, sort_keys=True) if d else None

    def describe(self, model: str, timeout: float = 10.0) -> Dict[str, Any]:
        out: Dict[str, Any] = {"model": model, "digest": None, "family": None, "parameter_size": None,
                               "quantization": None, "architecture": None, "parameter_count": None,
                               "expert_count": None, "expert_used_count": None, "capabilities": None,
                               "runtime": "nim", "engine_version": self.version(timeout=min(timeout, 3.0)),
                               "digest_source": None, "nim_profile": None}
        listing = self._get_json("/v1/models", min(timeout, 5.0)) or {}
        entry = next((m for m in listing.get("data") or [] if m.get("id") == model), None)
        if entry is None:
            return out
        if self.hosted:
            h = hashlib.sha256(json.dumps(entry, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            out["digest"] = "hosted:" + h
            out["digest_source"] = "hosted endpoint /v1/models entry (no weights digest)"
            return out
        meta = self._get_json("/v1/metadata", timeout)
        profile = _nim_profile_id(meta) if meta else None
        if profile:
            out["digest"], out["nim_profile"] = f"nim-profile:{profile}", profile
            out["digest_source"] = "/v1/metadata active profile"
        elif meta:
            h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            out["digest"] = "nim-metadata:" + h
            out["digest_source"] = "/v1/metadata (no profile id found)"
        return out

    def fingerprint(self, model: str, progress=None) -> Dict[str, Any]:
        return self.describe(model)

    def request_body(self, model: str, messages: List[Dict[str, Any]], tools=None, think: bool = False,
                     options=None, format=None, stream: bool = True) -> Dict[str, Any]:
        body = super().request_body(model, messages, tools, think, options, format, stream)
        body.pop("reasoning_effort", None)               # Strata's switch; NIM uses the chat template
        body["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        return body


# ---------------------------------------------------------------------------------------------
# vLLM (CINECA Open Hackathon, Dec 2026): `vllm serve` on Leonardo, one model per server
# ---------------------------------------------------------------------------------------------
VLLM_URL_ENV = "ECAI_VLLM_URL"
VLLM_DEFAULT_URL = "http://127.0.0.1:8000"
VLLM_DIGEST_STORE = Path(__file__).resolve().parent / "data" / "vllm_digests.json"
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _read_link(p: Path) -> Optional[Path]:
    """The next hop of a symlink, or None if `p` is not one (a seam for the tests: Windows may not make
    symlinks). ONE hop, never `realpath`: see `hf_blob_sha256`."""
    if not os.path.islink(p):
        return None
    return Path(os.path.normpath(os.path.join(os.path.dirname(p), os.readlink(p))))


def hf_blob_sha256(f: Path, max_hops: int = 8) -> Optional[str]:
    """
    The SHA-256 of a cached weight file, read from the cache's layout instead of computed. The snapshot's
    file links to the repository's `blobs/<sha256>` (the LFS oid, the true SHA-256 of the content). Since
    huggingface_hub 2.x that blob may ITSELF be a link into a shared store (`hub/blobs/<2 hex>/<key>`, a
    different key: found on Leonardo, 3 Dec 2026), so the links are followed one hop at a time and the
    first `models--*/blobs/<64 hex>` wins; following them to the end would land on the wrong name.
    """
    p = f
    for _ in range(max_hops):
        nxt = _read_link(p)
        if nxt is None:
            return None
        if nxt.parent.name == "blobs" and nxt.parent.parent.name.startswith("models--") and _HEX64.match(nxt.name):
            return nxt.name
        p = nxt
    return None


def _hf_hub_dirs() -> List[Path]:
    """The Hugging Face cache folders, in the order huggingface_hub itself reads them."""
    out = []
    if os.environ.get("HF_HUB_CACHE"):
        out.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        out.append(Path(os.environ["HF_HOME"]) / "hub")
    out.append(Path.home() / ".cache" / "huggingface" / "hub")
    return out


def hf_snapshot(root: str) -> Optional[Tuple[Path, Optional[str], Optional[str]]]:
    """
    The folder vLLM loaded the weights from: (snapshot folder, repo id, commit). `root` is what vLLM's
    `/v1/models` reports: a repo id ("org/name"), read from the cache's `refs/main`, or a local path
    (a cache snapshot, whose commit is its folder name, or any folder). None when it is not found here:
    the harness must run where the server's weights are (the same node on Leonardo).
    """
    if not root:
        return None
    p = Path(root)
    if p.is_dir():
        if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
            repo = p.parent.parent.name[len("models--"):].replace("--", "/")
            return p, repo, p.name
        return p, None, None
    if "/" not in root:
        return None
    folder = "models--" + root.replace("/", "--")
    for hub in _hf_hub_dirs():
        ref = hub / folder / "refs" / "main"
        if ref.is_file():
            commit = ref.read_text(encoding="utf-8").strip()
            snap = hub / folder / "snapshots" / commit
            if snap.is_dir():
                return snap, root, commit
    return None


class VllmProvider(NimProvider):
    """
    `vllm serve` behind the Provider interface: OpenAI Chat Completions, so the streaming, the tool-call
    assembly and the timeouts are Strata's, and thinking goes through the chat template as on NIM (vLLM
    passes `chat_template_kwargs` to the template). What differs from NIM:

      health    GET /health, 200 with an EMPTY body once the engine is up
      version   GET /version -> {"version": "0.32.0"}
      identity  vLLM names no digest. `/v1/models` gives the model's `root` (repo id or path) and
                `max_model_len`; the weights are found in the Hugging Face cache and identified by
                their blobs. In a Linux cache a weight file is a link to `blobs/<sha256>`, so the hash
                is READ, not computed; a file that is a plain copy needs `fingerprint()` once (SHA-256
                of the file, stored by path, size and mtime). The run's digest is the SHA-256 of the
                sorted "<file> <sha256>" lines of the weight files, said in `digest_source` with the
                commit. A weight file with neither leaves the digest None, so a strict run refuses.
      key       none: a local server. A server started with `--api-key` answers 401, said as such.

    Tool calls need the server started with `--enable-auto-tool-choice --tool-call-parser <parser>`
    (per model); without them vLLM refuses a request that carries tools, and the error says so.
    """
    NAME = "vLLM"

    def __init__(self, url: Optional[str] = None, request_timeout_s: int = 240, crawl_timeout_s: int = 60):
        if url is None:
            url = os.environ.get(VLLM_URL_ENV) or VLLM_DEFAULT_URL
        StrataProvider.__init__(self, url=url, request_timeout_s=request_timeout_s,
                                crawl_timeout_s=crawl_timeout_s, home=os.devnull, api_key=None)
        self.api_key = None

    @property
    def hosted(self) -> bool:
        return False

    def health(self, timeout: float = 3.0) -> Optional[Dict[str, Any]]:
        return {"status": "ready"} if self._get_status("/health", timeout) == 200 else None

    def version(self, timeout: float = 3.0) -> Optional[str]:
        d = self._get_json("/version", timeout) or {}
        return str(d["version"]) if d.get("version") else None

    def _entry(self, model: str, timeout: float) -> Optional[Dict[str, Any]]:
        listing = self._get_json("/v1/models", min(timeout, 5.0)) or {}
        return next((m for m in listing.get("data") or [] if m.get("id") == model), None)

    @staticmethod
    def _weights(snap: Path) -> List[Path]:
        return sorted(f for f in snap.rglob("*") if f.name.lower().endswith(_WEIGHT_SUFFIXES))

    @staticmethod
    def _load_store() -> Dict[str, Any]:
        try:
            return json.loads(VLLM_DIGEST_STORE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def _file_sha(self, f: Path, store: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        """(sha256, source) of one weight file: its blob's name in the cache, else the stored hash."""
        sha = hf_blob_sha256(f)
        if sha:
            return sha, "hf-blob"
        rec = store.get(str(f))
        if rec and rec.get("size") == f.stat().st_size and rec.get("mtime") == int(f.stat().st_mtime):
            return rec.get("sha256"), "computed"
        return None, None

    def describe(self, model: str, timeout: float = 10.0) -> Dict[str, Any]:
        out: Dict[str, Any] = {"model": model, "digest": None, "family": None, "parameter_size": None,
                               "quantization": None, "architecture": None, "parameter_count": None,
                               "expert_count": None, "expert_used_count": None, "capabilities": None,
                               "runtime": "vllm", "engine_version": self.version(timeout=min(timeout, 3.0)),
                               "max_context": None, "digest_source": None, "root": None,
                               "hf_repo": None, "hf_revision": None, "weights": []}
        entry = self._entry(model, timeout)
        if entry is None:
            return out
        out["max_context"] = entry.get("max_model_len")
        out["root"] = entry.get("root") or model
        found = hf_snapshot(out["root"])
        if found is None:
            out["digest_source"] = f"weights not found from here (root {out['root']!r})"
            return out
        snap, out["hf_repo"], out["hf_revision"] = found
        out["family"] = out["hf_repo"]
        try:
            cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cfg = {}
        archs = cfg.get("architectures") or []
        out["architecture"] = archs[0] if archs else cfg.get("model_type")
        q = cfg.get("quantization_config") or {}
        out["quantization"] = q.get("quant_method") or cfg.get("torch_dtype") or cfg.get("dtype")
        weights = self._weights(snap)
        if not weights:
            out["digest_source"] = f"no weight files in {snap}"
            return out
        store = self._load_store()
        rows, sources, missing = [], set(), []
        for f in weights:
            sha, source = self._file_sha(f, store)
            if sha is None:
                missing.append(f.name)
                continue
            sources.add(source)
            rows.append({"file": f.relative_to(snap).as_posix(), "size": f.stat().st_size, "sha256": sha})
        out["weights"] = rows
        out["parameter_size"] = f"{sum(f.stat().st_size for f in weights) / 1e9:.1f} GB"
        out["capabilities"] = ["completion", "tools"]
        if missing:
            out["digest_source"] = f"no hash for {len(missing)} weight file(s) (run fingerprint): {missing[:3]}"
            return out
        lines = sorted(f"{r['file']} {r['sha256']}" for r in rows)
        out["digest"] = "sha256:" + hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
        out["digest_source"] = "+".join(sorted(sources)) + (f" @{out['hf_revision']}" if out["hf_revision"] else "")
        return out

    def fingerprint(self, model: str, progress=None) -> Dict[str, Any]:
        """Hash the weight files that are plain copies (minutes for tens of GB, once); then `describe`."""
        entry = self._entry(model, 10.0)
        if entry is None:
            raise AgentUnavailable(f"il server vLLM non serve {model!r}")
        found = hf_snapshot(entry.get("root") or model)
        if found is None:
            raise AgentUnavailable(f"pesi di {model!r} non trovati da qui (root {entry.get('root')!r})")
        store = self._load_store()
        for f in self._weights(found[0]):
            if self._file_sha(f, store)[0] is not None:
                continue
            hsh = hashlib.sha256()
            with open(f, "rb") as fh:
                while True:
                    block = fh.read(64 * 1024 * 1024)
                    if not block:
                        break
                    hsh.update(block)
                    if progress:
                        progress(str(f), len(block))
            store[str(f)] = {"sha256": hsh.hexdigest(), "size": f.stat().st_size, "mtime": int(f.stat().st_mtime)}
        VLLM_DIGEST_STORE.parent.mkdir(parents=True, exist_ok=True)
        VLLM_DIGEST_STORE.write_text(json.dumps(store, indent=1, ensure_ascii=False), encoding="utf-8")
        return self.describe(model)


RUNTIMES = ("ollama", "strata", "nim", "vllm")


def make_provider(policy: Any) -> Provider:
    """
    The provider a policy asks for: `policy.runtime` ("ollama", the default, "strata", "nim" or "vllm") and
    `policy.runtime_url` (None = the runtime's environment variable, else its localhost default).
    An unknown runtime is refused, never defaulted.
    """
    runtime = str(getattr(policy, "runtime", None) or "ollama")
    url = getattr(policy, "runtime_url", None)
    kw = dict(request_timeout_s=policy.request_timeout_s, crawl_timeout_s=policy.crawl_timeout_s)
    if runtime == "ollama":
        return OllamaChatClient(url=url, **kw)
    if runtime == "strata":
        return StrataProvider(url=url, **kw)
    if runtime == "nim":
        return NimProvider(url=url, **kw)
    if runtime == "vllm":
        return VllmProvider(url=url, **kw)
    raise AgentUnavailable(f"runtime sconosciuto: {runtime!r} (ammessi: {RUNTIMES})")
