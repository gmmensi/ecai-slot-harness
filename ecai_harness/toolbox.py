# SPDX-License-Identifier: Apache-2.0
"""
toolbox.py — tools as data: a name, one line of description, a schema, a function that returns a
SECTION (CONTRACT.md, section 3).

    {"section": "pnl_month", "period": "2026-03", "basis": "competenza", "complete": true,
     "slots": {"pnl.vp@2026-03": 187654.32, "pnl.var_rimanenze@2026-03": null},
     "rows": [], "notes": [], "missing": []}

`null` means not measured and is printed as a dash. A slot is never 0 for want of data. Client
text travels in `rows`, capped, and is never a slot.

The three rules of the August registry hold: every tool is READ-ONLY, a bad call is REFUSED with a
structured error and never answered with an empty result, and results are CAPPED. One rule is
new: a call on a period the question did not name is refused (section 8).

Pure: imports nothing from the v2.x application. `sections.py` fills a toolbox from the engine;
the tests fill one with plain functions.
"""
from __future__ import annotations

import numbers
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import periods as _periods
from . import slots

ROW_CAP = 40
TEXT_CAP = 200
MAX_TOOLS_PER_SCREEN = 9          # the measured limit of qwen3.6:35b (CONTRACT.md section 9)
ROW_TEXT_FIELDS = ("counterparty", "description", "notes", "match_pattern", "text", "title")


@dataclass
class ToolSpec:
    name: str
    fn: Callable[..., Dict[str, Any]]
    description: str                                   # ONE line: it is what the model reads
    properties: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    required: Tuple[str, ...] = ()
    period_args: Tuple[str, ...] = ()                  # arguments checked against the question
    key_args: Tuple[str, ...] = ()                     # arguments that are a slot KEY: its period is checked

    def schema(self) -> Dict[str, Any]:
        """The schema as sent to the model: type, description, enum. Limits stay on our side."""
        props = {}
        for k, v in self.properties.items():
            lean = {"type": v.get("type", "string"), "description": v.get("description", "")}
            if "enum" in v:
                lean["enum"] = list(v["enum"])
            props[k] = lean
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": props, "required": list(self.required)}}}


def section(name: str, period: Optional[str], basis: str = "competenza",
            slots_: Optional[Dict[str, Any]] = None, rows: Optional[List[Dict[str, Any]]] = None,
            notes: Optional[List[str]] = None, missing: Optional[List[str]] = None,
            complete: Optional[bool] = None, **extra: Any) -> Dict[str, Any]:
    """Build a section, proving every key parses and capping the rows and their text."""
    out_slots: Dict[str, Any] = {}
    for key, value in (slots_ or {}).items():
        slots.parse_key(key)                           # raises: a tool cannot emit a bad key
        if isinstance(value, bool) or (value is not None and not isinstance(value, numbers.Real)):
            raise TypeError(f"slot {key}: un valore è un numero o null, non {type(value).__name__}")
        if value is not None and float(value) != float(value):
            value = None                               # NaN is not a measurement
        out_slots[key] = None if value is None else round(float(value), 2)
    capped = []
    for r in (rows or [])[:ROW_CAP]:
        capped.append({k: (v if not isinstance(v, str) or len(v) <= TEXT_CAP else v[:TEXT_CAP - 1] + "…")
                       for k, v in r.items()})
    out = {"section": name, "period": period, "basis": basis, "slots": out_slots, "rows": capped,
           "notes": list(notes or []), "missing": list(missing or [])}
    if complete is not None:
        out["complete"] = bool(complete)
    if rows and len(rows) > ROW_CAP:
        out["rows_total"] = len(rows)
        out["notes"].append(f"Mostrate le prime {ROW_CAP} righe di {len(rows)}.")
    out.update(extra)
    return out


N_MONTH_OPEN = "Il mese non è ancora chiuso, pertanto non si possono dare indicazioni."
N_OPEN_MONTHS = "Mesi non chiusi nel periodo richiesto: {months}."


def month_open_section(name: str, period: Optional[str], open_: List[str], n_months: int = 1,
                       **extra: Any) -> Dict[str, Any]:
    """
    The refusal of a period with a month that is not closed (the product owner, 6 Dec 2026, D7): no slot, the product owner's sentence,
    and, for a period longer than a month, the months that are not closed. The same for every persona.
    """
    notes = [N_MONTH_OPEN]
    if open_ and n_months > 1:
        notes.append(N_OPEN_MONTHS.format(months=", ".join(slots.period_name(p) for p in open_)))
    return section(name, period, notes=notes, complete=False, refused="month_open", **extra)


def row_texts(result: Dict[str, Any]) -> List[str]:
    """The client text of a section: what an answer may quote, and what is never an instruction."""
    out = []
    for r in result.get("rows") or []:
        for k in ROW_TEXT_FIELDS:
            if isinstance(r.get(k), str) and r[k]:
                out.append(r[k])
    return out


class Toolbox:
    def __init__(self, specs: List[ToolSpec]):
        self.specs: Dict[str, ToolSpec] = {}
        for s in specs:
            if s.name in self.specs:
                raise ValueError(f"strumento duplicato: {s.name}")
            if "\n" in s.description:
                raise ValueError(f"{s.name}: la descrizione è UNA riga")
            self.specs[s.name] = s

    def names(self) -> List[str]:
        return list(self.specs)

    def subset(self, names) -> "Toolbox":
        """The tools of one screen, in the order given. A name that is not built is an error."""
        missing = [n for n in names if n not in self.specs]
        if missing:
            raise KeyError(f"strumenti non costruiti: {missing}")
        if len(names) > MAX_TOOLS_PER_SCREEN:
            raise ValueError(f"più di {MAX_TOOLS_PER_SCREEN} strumenti in uno schermo: {len(names)}")
        return Toolbox([self.specs[n] for n in names])

    def schemas(self) -> List[Dict[str, Any]]:
        return [s.schema() for s in self.specs.values()]

    def manifest(self) -> str:
        """The tool list as text for the system prompt: one line per tool, optional arguments marked."""
        lines = []
        for s in self.specs.values():
            args = ", ".join(k if k in s.required else f"{k}?" for k in s.properties)
            lines.append(f"- {s.name}({args}): {s.description}")
        return "\n".join(lines)

    # -- validation: refuse, never guess ------------------------------------------------------
    def validate(self, name: str, args: Any) -> List[Dict[str, str]]:
        spec = self.specs.get(name)
        if spec is None:
            return [{"code": "UNKNOWN_TOOL", "arg": "", "detail": f"strumento sconosciuto: {name!r}"}]
        if not isinstance(args, dict):
            return [{"code": "ARGS_NOT_OBJECT", "arg": "", "detail": "gli argomenti devono essere un oggetto JSON"}]
        problems: List[Dict[str, str]] = []
        for k in args:
            if k not in spec.properties:
                problems.append({"code": "UNKNOWN_ARG", "arg": k,
                                 "detail": f"argomento non previsto: {k!r}; ammessi: {sorted(spec.properties)}"})
        for k in spec.required:
            if k not in args or args[k] in (None, ""):
                problems.append({"code": "MISSING_REQUIRED", "arg": k, "detail": f"argomento obbligatorio mancante: {k!r}"})
        for k, v in args.items():
            p = spec.properties.get(k)
            if p is None or v is None:
                continue
            typ = p.get("type", "string")
            if typ == "integer":
                if isinstance(v, bool) or not isinstance(v, int):
                    if not (isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip())) \
                            and not (isinstance(v, float) and v.is_integer()):
                        problems.append({"code": "TYPE_BAD", "arg": k, "detail": f"{k!r} atteso intero"})
                        continue
                    v = int(v)
                lo, hi = p.get("minimum"), p.get("maximum")
                if (lo is not None and v < lo) or (hi is not None and v > hi):
                    problems.append({"code": "BAD_RANGE", "arg": k, "detail": f"{k!r}={v} fuori da [{lo}, {hi}]"})
            elif typ == "string":
                if not isinstance(v, str):
                    problems.append({"code": "TYPE_BAD", "arg": k, "detail": f"{k!r} atteso stringa"})
                    continue
                if "enum" in p and v not in p["enum"]:
                    problems.append({"code": "BAD_ENUM", "arg": k,
                                     "detail": f"{k!r}={v!r} non ammesso; valori ammessi: {list(p['enum'])}"})
                if p.get("pattern") and not re.fullmatch(p["pattern"], v):
                    problems.append({"code": "BAD_FORMAT", "arg": k,
                                     "detail": f"{k!r}={v!r} non ha il formato atteso ({p.get('description', '')})"})
        return problems

    def run(self, name: str, args: Any, question: str = "", state_period: Optional[str] = None,
            fallback_period=None) -> Dict[str, Any]:
        """
        Validate, check the period, execute. A refusable problem returns `{"error": ...}` and the
        function is NOT called. An unexpected failure is a named error too, never an exception
        into the loop and never an empty result.
        """
        problems = self.validate(name, args)
        if problems:
            return {"error": {"code": "INVALID_CALL", "tool": name, "problems": problems,
                              "hint": "Corregga gli argomenti secondo lo schema e richiami lo strumento; "
                                      "non deduca un risultato da questo errore."}}
        spec = self.specs[name]
        clean = {}
        for k, v in (args or {}).items():
            p = spec.properties[k]
            if p.get("type") == "integer" and not isinstance(v, int) and v is not None:
                v = int(v)
            clean[k] = v
        requested = [str(clean[k]) for k in spec.period_args if clean.get(k)]
        cumulative = {str(clean[k]) for k in spec.period_args if clean.get(k) and k == "upto_period"}
        for k in spec.key_args:
            if clean.get(k):
                try:
                    requested.append(slots.parse_key(str(clean[k])).period)
                except slots.InvalidKey as exc:
                    return {"error": {"code": "INVALID_CALL", "tool": name,
                                      "problems": [{"code": "BAD_KEY", "arg": k, "detail": str(exc)}],
                                      "hint": "Usi una chiave restituita da uno strumento, così com'è scritta."}}
        if state_period is not None:
            for period in requested:
                refusal = (_periods.check_after_state(period, state_period, cumulative=period in cumulative)
                           or _periods.check(period, question, state_period, fallback=fallback_period))
                if refusal is not None:
                    refusal["error"]["tool"] = name
                    return refusal
        try:
            result = spec.fn(**clean)
        except Exception as exc:  # noqa: BLE001 — surfaced as data, never as a crash of the loop
            return {"error": {"code": "TOOL_FAILED", "tool": name,
                              "detail": f"{type(exc).__name__}: {exc}"[:TEXT_CAP],
                              "hint": "Lo strumento non ha risposto: lo dica esplicitamente, non stimi."}}
        if not isinstance(result, dict):
            return {"error": {"code": "TOOL_FAILED", "tool": name, "detail": "lo strumento non ha restituito una sezione"}}
        return result
