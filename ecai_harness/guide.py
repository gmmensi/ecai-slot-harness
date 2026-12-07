# SPDX-License-Identifier: Apache-2.0
"""
guide.py — Giulia's three tools (CONTRACT.md, sections 9 and 10). None returns a figure.

    guide_section(id)    one curated section of the operator's guide, by id
    what_can_i_ask()     the sections that exist, and what Nicola and Lorenzo do
    hand_over(to, why)   she asks for a colleague; the loop makes the hand-over

Giulia never describes what the guide does not contain: with no section for a question, she says
so. She names the optional modules AS OPTIONS. Whether the tenant has one comes from the
capability registry, passed here as `capabilities`; while that registry is not built it is None,
and the section says the answer is not known rather than guess it.

The guide is data: `data/guide_it.yaml`. Pure: imports nothing from the v2.x application.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional

import yaml

from .personas import ANNA, LORENZO, NICOLA, PERSONAS, colleagues
from .toolbox import ToolSpec

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "guide_it.yaml")


def load(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    with open(path or DEFAULT_PATH, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    out = {}
    for sid, s in (data.get("sections") or {}).items():
        if not (s or {}).get("title") or not (s or {}).get("text"):
            raise ValueError(f"guida: la sezione {sid!r} vuole un titolo e un testo")
        out[str(sid)] = dict(s)
    return out


def tools(capabilities: Optional[Iterable[str]] = None, path: Optional[str] = None) -> List[ToolSpec]:
    caps = None if capabilities is None else set(capabilities)
    # A section that `requires` a capability exists only for a tenant that has it (Anna, the Vendite
    # module): without the registry (None) it is hidden, so a tenant without the module sees nothing new.
    guide = {sid: s for sid, s in load(path).items() if not s.get("requires") or (caps and s["requires"] in caps)}
    team = colleagues(caps)

    def _module(s: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not s.get("module"):
            return None
        optional = bool(s.get("optional"))
        return {"nome": s["module"], "opzionale": optional,
                "stato": s.get("status", "disponibile"),          # disponibile | in preparazione
                # None = not known: the capability registry is not built yet
                "attivo": (True if not optional else (None if caps is None else s.get("capability") in caps))}

    def guide_section(id: str) -> Dict[str, Any]:  # noqa: A002 — the argument's name is the contract's
        s = guide.get(id)
        if s is None:
            return {"section": "guide", "id": id, "found": False, "known_ids": sorted(guide),
                    "notes": ["Nessuna sezione della guida con questo identificativo."]}
        out = {"section": "guide", "id": id, "found": True, "title": s["title"], "text": s["text"].strip(),
               "slots": {}, "rows": [], "notes": []}
        module = _module(s)
        if module is not None:
            out["module"] = module
        return out

    def what_can_i_ask() -> Dict[str, Any]:
        return {"section": "guide_index", "slots": {}, "rows": [], "notes": [],
                "sections": [{"id": sid, "title": s["title"]} for sid, s in guide.items()],
                "colleagues": [{"name": PERSONAS[k].name, "field": PERSONAS[k].field} for k in team]}

    def hand_over(to: str, reason: str = "") -> Dict[str, Any]:
        return {"section": "hand_over", "to": to, "reason": reason, "slots": {}, "rows": [], "notes": []}

    return [
        ToolSpec("guide_section", guide_section, "Una sezione della guida dell'operatore, per identificativo.",
                 {"id": {"type": "string", "enum": sorted(guide), "description": "Identificativo della sezione"}},
                 ("id",)),
        ToolSpec("what_can_i_ask", what_can_i_ask,
                 "Le sezioni della guida disponibili e che cosa seguono Nicola e Lorenzo."
                 if ANNA not in team else "Le sezioni della guida disponibili e che cosa seguono Nicola, Lorenzo e Anna."),
        ToolSpec("hand_over", hand_over,
                 "Passa la conversazione a un collega: nicola (inserimento) o lorenzo (analisi)."
                 if ANNA not in team else
                 "Passa la conversazione a un collega: nicola (inserimento), lorenzo (analisi) o anna (vendite).",
                 {"to": {"type": "string", "enum": list(team), "description": "Il collega"},
                  "reason": {"type": "string", "description": "Perché, in una frase"}},
                 ("to",)),
    ]
