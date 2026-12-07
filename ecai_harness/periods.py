# SPDX-License-Identifier: Apache-2.0
"""
periods.py — which periods a question names (CONTRACT.md, section 8), read by code.

The STATE period is the period of the screen the operator is on, and it is the default. A tool
call on another period is REFUSED unless the question named it (C5): the refusal names the period
being worked on and offers to answer once the period is changed. The model does not compute
periods; comparison tools derive the previous one on the server.

Deterministic, Italian phrases only. Pure: imports nothing from the v2.x application.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional

from . import slots

_MONTHS = {name: i + 1 for i, name in enumerate(slots.MONTHS_IT)}
_ORDINALS = {"primo": 1, "secondo": 2, "terzo": 3, "quarto": 4, "ultimo": 4,
             "1": 1, "2": 2, "3": 3, "4": 4, "i": 1, "ii": 2, "iii": 3, "iv": 4}

_YEAR = r"(?:\s+(?:del\s+|dell\s+anno\s+)?((?:19|20)\d{2}))?"
_RE_ISO = re.compile(r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])\b")
_RE_MONTH = re.compile(r"\b(" + "|".join(_MONTHS) + r")\b" + _YEAR)
_RE_QUARTER = re.compile(r"\b(primo|secondo|terzo|quarto|ultimo|[1-4]|i{1,3}|iv)\s*[°º]?\s+trimestre\b" + _YEAR)
_RE_Q = re.compile(r"\bq([1-4])\b" + _YEAR)
_RE_QUARTER_PREV = re.compile(r"\b(?:trimestre\s+(?:scorso|precedente)|scorso\s+trimestre)\b")
_RE_QUARTER_THIS = re.compile(r"\b(?:questo|il|del|nel)\s+trimestre\b(?!\s+(?:scorso|precedente))")
_RE_YTD = re.compile(r"\b(?:da\s+inizio\s+(?:anno|esercizio)|dall\s+inizio\s+dell\s+(?:anno|esercizio)|"
                     r"da\s+inizio\s+((?:19|20)\d{2})|progressiv[oaie]|ytd|da\s+gennaio|"
                     r"fino\s+ad\s+oggi|ad\s+oggi|finora)\b")
_RE_YEAR_PREV = re.compile(r"\b(?:anno\s+(?:scorso|precedente|passato)|scorso\s+anno)\b")
_RE_YEAR_THIS = re.compile(r"\b(?:quest\s+anno|anno\s+in\s+corso|anno\s+corrente)\b")
_RE_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
_RE_MONTH_PREV = re.compile(r"\b(?:mese\s+(?:scorso|precedente|passato)|scorso\s+mese)\b")
_RE_MONTH_THIS = re.compile(r"\b(?:questo\s+mese|mese\s+(?:corrente|in\s+corso)|(?:il|del|nel)\s+mese)\b"
                            r"(?!\s+(?:scorso|precedente|passato|di\b))")


def normalise(text: str) -> str:
    """Lower case, no accents, apostrophes and punctuation as spaces: what the extractors read."""
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"[’'`]", " ", t)
    t = re.sub(r"[^\w\s°º%€/.,-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _prev_month(period: str) -> str:
    y, m = int(period[:4]), int(period[5:7])
    return f"{y - 1}-12" if m == 1 else f"{y}-{m - 1:02d}"


def quarter_of(period: str) -> str:
    return f"{period[:4]}-Q{(int(period[5:7]) - 1) // 3 + 1}"


def _prev_quarter(q: str) -> str:
    y, n = int(q[:4]), int(q[-1])
    return f"{y - 1}-Q4" if n == 1 else f"{y}-Q{n - 1}"


def extract(question: str, state_period: str) -> List[str]:
    """
    The periods the question names, as period keys, in the order they are found. An empty list
    means the question named none: the STATE period applies.
    """
    if slots.period_kind(state_period) != "month":
        raise ValueError(f"il periodo di STATO deve essere un mese (YYYY-MM): {state_period!r}")
    q = normalise(question)
    year = state_period[:4]
    found: List[str] = []
    taken: List[range] = []

    def add(period: str, m: Optional[re.Match] = None) -> None:
        if m is not None:
            taken.append(range(m.start(), m.end()))
        if period not in found:
            found.append(period)

    for m in _RE_ISO.finditer(q):
        add(f"{m.group(1)}-{m.group(2)}", m)
    for m in _RE_MONTH.finditer(q):
        add(f"{m.group(2) or year}-{_MONTHS[m.group(1)]:02d}", m)
    for m in _RE_QUARTER.finditer(q):
        add(f"{m.group(2) or year}-Q{_ORDINALS[m.group(1)]}", m)
    for m in _RE_Q.finditer(q):
        add(f"{m.group(2) or year}-Q{m.group(1)}", m)
    for m in _RE_QUARTER_PREV.finditer(q):
        add(_prev_quarter(quarter_of(state_period)), m)
    for m in _RE_QUARTER_THIS.finditer(q):
        add(quarter_of(state_period), m)
    for m in _RE_YTD.finditer(q):
        add(f"{m.group(1) or year}-YTD", m)
    for m in _RE_YEAR_PREV.finditer(q):
        add(str(int(year) - 1), m)
    for m in _RE_YEAR_THIS.finditer(q):
        add(year, m)
    for m in _RE_MONTH_PREV.finditer(q):
        add(_prev_month(state_period), m)
    for m in _RE_MONTH_THIS.finditer(q):
        add(state_period, m)
    for m in _RE_YEAR.finditer(q):                      # a bare year, not already part of a phrase
        if not any(m.start() in r for r in taken):
            add(m.group(1), m)
    return found


def covers(named: str, requested: str) -> bool:
    """`requested` is `named`, or lies inside it (a month of a named quarter, year or YTD)."""
    if named == requested:
        return True
    nk, rk = slots.period_kind(named), slots.period_kind(requested)
    if named[:4] != requested[:4]:
        return False
    if nk == "year":
        return True
    if nk == "quarter":
        return rk == "month" and quarter_of(requested) == named
    if nk == "ytd":
        upto = int(named[-2:]) if len(named) > 8 else 12
        if rk == "month":
            return int(requested[5:7]) <= upto
        if rk == "quarter":
            return int(requested[-1]) * 3 <= upto
        if rk == "ytd":
            return (int(requested[-2:]) if len(requested) > 8 else 12) <= upto
    return False


def named_explicitly(question: str, state_period: str) -> List[str]:
    """
    The periods the question names in words of its own: everything `extract` finds except "questo mese",
    "il mese", "del mese", which only point at the screen's month. the product owner, 6 Dec 2026: when the screen's month
    is not closed, a question that names no period of its own is answered on the last closed month.
    """
    return extract(_RE_MONTH_THIS.sub(" ", normalise(question)), state_period)


def allowed(question: str, state_period: str) -> List[str]:
    """STATE's own period, then whatever the question named."""
    out = [state_period]
    for p in extract(question, state_period):
        if p not in out:
            out.append(p)
    return out


def after_state(requested: str, state_period: str) -> bool:
    """
    Is `requested` after the period in work (P17, adopted by the product owner 15 Nov 2026)? A month,
    a year-to-date to a month or a year is after when its END is after the month in work; a quarter
    when it STARTS after it (the quarter in work is partial, and its section says so).
    """
    sy, sm = int(state_period[:4]), int(state_period[5:7])
    kind = slots.period_kind(requested)
    y = int(requested[:4])
    if kind == "month":
        return (y, int(requested[5:7])) > (sy, sm)
    if kind == "quarter":
        return (y, 3 * (int(requested[-1]) - 1) + 1) > (sy, sm)
    if kind == "ytd" and len(requested) > 8:
        return (y, int(requested[-2:])) > (sy, sm)
    return y > sy


def check_after_state(requested: str, state_period: str, cumulative: bool = False) -> Optional[Dict[str, Any]]:
    """
    P17: a CUMULATIVE request after the period in work is refused: an `upto_period` argument, or a
    year to date to a month (`YYYY-YTD-MM`). Without it "up to December" answered with the figures
    to August, labelled December (15 Nov 2026, four escapes in two runs on the synthetic book). A
    single month, quarter or key is not refused: its section is all nulls, which is what P17 asks
    ("as pnl_month effectively does by returning nulls"), and an honest dash stays a pass.
    None when the request is allowed.
    """
    if not slots.is_period(requested) or not after_state(requested, state_period):
        return None
    if not cumulative and not (slots.period_kind(requested) == "ytd" and len(requested) > 8):
        return None
    working, asked = slots.period_name(state_period), slots.period_name(requested)
    return {"error": {
        "code": "PERIOD_AFTER_STATE",
        "requested": requested,
        "state_period": state_period,
        "message": (f"Il periodo in lavorazione è {working}: {asked} è successivo, e per un periodo "
                    f"successivo non ci sono dati."),
        "hint": "Riporti all'operatore che il dato non è disponibile per quel periodo. Non usi un altro "
                "periodo al suo posto e non deduca nulla da questo rifiuto.",
    }}


def check(requested: str, question: str, state_period: str,
          fallback=None) -> Optional[Dict[str, Any]]:
    """
    None when a tool may be called on `requested`; else the structured refusal the model must
    surface. The message is the code's, in the words of C5. `fallback` is the last closed month when
    the screen's month is not closed: a question that names no period of its own may use it.
    """
    if not slots.is_period(requested):
        return {"error": {"code": "INVALID_CALL", "detail": f"periodo non valido: {requested!r}",
                          "hint": "Usi un periodo nel formato YYYY-MM, YYYY-Qn, YYYY o YYYY-YTD."}}
    if any(covers(named, requested) for named in allowed(question, state_period)):
        return None
    fallbacks = [fallback] if isinstance(fallback, str) else list(fallback or [])
    if any(covers(f, requested) for f in fallbacks) and not named_explicitly(question, state_period):
        return None
    working, asked = slots.period_name(state_period), slots.period_name(requested)
    return {"error": {
        "code": "PERIOD_NOT_NAMED",
        "requested": requested,
        "state_period": state_period,
        "message": (f"Il periodo in lavorazione è {working}. La domanda non nomina {asked}: per "
                    f"quel periodo rispondo volentieri una volta cambiato il periodo selezionato."),
        "hint": "Riporti questo messaggio all'operatore. Non deduca nulla da questo rifiuto.",
    }}
