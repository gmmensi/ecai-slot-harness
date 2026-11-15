# SPDX-License-Identifier: Apache-2.0
"""
policy.py — which model may run, and with which settings. Model policy is CONFIG.

Ported from branch `local-agent` (`ai_agent.py`, commit 3de498c, 18 Aug 2026). Code unchanged, with one exception: `agent_config(None)` used to read the app's
budget.yaml itself. Here it asks `CONFIG_LOADER`, a hook the caller sets; with no hook it returns
the defaults. The package imports nothing from the v2.x application.

A model absent from `policies` is refused, with no silent default. A model listed under
`excluded_models` is refused with the reason.

⚠️ The defaults below are the ones MEASURED on 15-18 Aug 2026 (two lanes, `qwen3.6:35b`
interactive and the dense `qwen3.8:27b` async). The re-plan of 27 Sept replaces them with the
three MoE candidates on one entry bar; that change is a step of the plan, not of this port.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from .providers import AgentUnavailable

# Set by the caller that owns a configuration: a callable returning a dict shaped like budget.yaml
# ({"ai_models": {"agent": {...}}}). None = defaults only.
CONFIG_LOADER: Optional[Callable[[], Optional[dict]]] = None

DEFAULT_AGENT_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "interactive_model": "qwen3.6:35b",
    "async_model": "qwen3.8:27b",
    "max_turns": 6,
    "keep_alive": "15m",
    "request_timeout_s": 240,
    "crawl_timeout_s": 60,
    "policies": {
        "qwen3.6:35b": {"needs_manifest": True, "think": False, "num_ctx": 16384, "num_predict": 900},
        "qwen3.8:27b": {"needs_manifest": False, "think": False, "num_ctx": 16384, "num_predict": 900},
    },
    "excluded_models": [],
}
LANES = ("interactive", "async")


def agent_config(config: Optional[dict] = None) -> Dict[str, Any]:
    """The `ai_models.agent` block with defaults filled in. `config` = a budget config dict (tests)."""
    if config is None and CONFIG_LOADER is not None:
        try:
            config = CONFIG_LOADER() or {}
        except Exception:  # noqa: BLE001
            config = {}
    block = ((config or {}).get("ai_models") or {}).get("agent") or {}
    out = dict(DEFAULT_AGENT_CONFIG)
    out.update({k: v for k, v in block.items() if k != "policies"})
    policies = dict(DEFAULT_AGENT_CONFIG["policies"])
    policies.update(block.get("policies") or {})
    out["policies"] = policies
    out["excluded_models"] = list(block.get("excluded_models") or [])
    return out


@dataclass
class ModelPolicy:
    model: str
    lane: str = "interactive"
    needs_manifest: bool = False
    think: bool = False
    num_ctx: int = 16384
    num_predict: int = 900
    keep_alive: str = "15m"
    request_timeout_s: int = 240
    crawl_timeout_s: int = 60
    max_turns: int = 6
    # The runtime the model is served by, per policy entry: "ollama" (default, the reference) or
    # "strata" (v3/strata_assessment_20261011.md, a candidate under measurement). `runtime_url`
    # None = the runtime's environment variable, else its localhost default (providers.make_provider).
    runtime: str = "ollama"
    runtime_url: Optional[str] = None

    @classmethod
    def for_lane(cls, lane: str, config: Optional[dict] = None, model: Optional[str] = None) -> "ModelPolicy":
        """
        Build the policy for a lane from config. Refuses (AgentUnavailable) a model that is not in
        `policies` — no silent default — and one that is in `excluded_models`, with the reason.
        """
        if lane not in LANES:
            raise AgentUnavailable(f"lane sconosciuta: {lane!r} (ammesse: {LANES})")
        cfg = agent_config(config)
        name = model or cfg.get(f"{lane}_model")
        if not name:
            raise AgentUnavailable(f"nessun modello configurato per la corsia {lane!r}")
        for ex in cfg.get("excluded_models") or []:
            ex_name = ex if isinstance(ex, str) else str(ex)
            if ex_name == name:
                raise AgentUnavailable(
                    f"modello {name!r} ESCLUSO dalla policy (ai_models.agent.excluded_models) — "
                    "vedi tools/agent_bakeoff/BAKEOFF-2026-08-15.md")
        pol = (cfg.get("policies") or {}).get(name)
        if pol is None:
            raise AgentUnavailable(
                f"modello {name!r} non presente in ai_models.agent.policies: aggiungere una voce "
                "(needs_manifest/think/num_ctx/num_predict) dopo averlo misurato con il bake-off")
        from .providers import RUNTIMES
        runtime = str(pol.get("runtime") or "ollama")
        if runtime not in RUNTIMES:
            raise AgentUnavailable(f"runtime sconosciuto per {name!r}: {runtime!r} (ammessi: {RUNTIMES})")
        return cls(model=name, lane=lane,
                   needs_manifest=bool(pol.get("needs_manifest", False)),
                   think=bool(pol.get("think", False)),
                   num_ctx=int(pol.get("num_ctx", 16384)),
                   num_predict=int(pol.get("num_predict", 900)),
                   keep_alive=str(cfg.get("keep_alive", "15m")),
                   request_timeout_s=int(cfg.get("request_timeout_s", 240)),
                   crawl_timeout_s=int(cfg.get("crawl_timeout_s", 60)),
                   max_turns=int(cfg.get("max_turns", 6)),
                   runtime=runtime,
                   runtime_url=(str(pol["url"]) if pol.get("url") else None))
