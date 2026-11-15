# SPDX-License-Identifier: Apache-2.0
"""
transcript.py — the record of one user turn: every model call, every tool call, the final text.
JSON-serialisable, so a transcript is printed, rendered as the trace, replayed by the tests and
scored by the eval.

Ported from branch `local-agent` (`ai_agent.py`, commit 3de498c, 18 Aug 2026). Code unchanged.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CallRecord:
    turn: int
    name: str
    args: Dict[str, Any]
    problems: List[Dict[str, str]] = field(default_factory=list)
    refused: bool = False
    error_code: Optional[str] = None
    result_chars: int = 0
    result_preview: str = ""          # first 300 chars of the JSON the model saw
    seconds: float = 0.0


@dataclass
class TurnRecord:
    index: int
    ttft_s: Optional[float] = None
    wall_s: float = 0.0
    prompt_eval_count: int = 0
    prompt_eval_s: float = 0.0
    eval_count: int = 0
    eval_s: float = 0.0
    n_tool_calls: int = 0
    content_chars: int = 0
    thinking_chars: int = 0
    done_reason: Optional[str] = None


@dataclass
class Transcript:
    question: str
    state: Dict[str, Any]
    model: str = ""
    lane: str = ""
    started_at: str = ""
    turns: List[TurnRecord] = field(default_factory=list)
    calls: List[CallRecord] = field(default_factory=list)
    tool_results: List[Dict[str, Any]] = field(default_factory=list)   # what the guard verifies against
    final: str = ""                    # the model's final text, verbatim
    final_annotated: str = ""          # after ai_guard (annotate mode) — what the UI shows
    guard_audit: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None        # None | disabled | disabled_mid_loop | unavailable | timeout | max_turns | policy
    error_detail: str = ""
    wall_s: float = 0.0
    messages: List[Dict[str, Any]] = field(default_factory=list)      # the full exchange, for replay
    # where and on what this turn ran (provenance.collect). Empty on the recordings of August 2026.
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Transcript":
        d = dict(d)
        d["turns"] = [TurnRecord(**t) for t in d.get("turns", [])]
        d["calls"] = [CallRecord(**c) for c in d.get("calls", [])]
        return cls(**d)

    @property
    def tool_names(self) -> List[str]:
        return [c.name for c in self.calls]

    @property
    def decode_tok_s(self) -> Optional[float]:
        e = sum(t.eval_count for t in self.turns)
        s = sum(t.eval_s for t in self.turns)
        return round(e / s, 1) if s else None
