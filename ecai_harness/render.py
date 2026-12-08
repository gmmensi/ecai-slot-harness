# SPDX-License-Identifier: Apache-2.0
"""
render.py — the renderer (CONTRACT.md, sections 4 and 6): every placeholder becomes a chip.

    {pnl.vp@2026-03}                    a slot      label · period · basis: value
    {=pct_change(a,b)}                  a figure computed here, labelled *calcolato*

The renderer NEVER fetches. It prints what the tools of this turn returned and nothing else:

    key fetched, value present          the chip
    key fetched, value null             "—" (non misurato)
    key not fetched this turn           "—" (dato non disponibile), and the turn is flagged
    key that does not parse             "—" (riferimento non valido), and the turn is flagged

A non-measurement is a dash, never a zero. Pure: imports nothing from the v2.x application.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import slots
from .slots import InvalidKey, SlotKey

DASH = "—"
NOT_MEASURED = "non misurato"
NOT_AVAILABLE = "dato non disponibile"
INVALID_REF = "riferimento non valido"
NOT_SIGNIFICANT = "n.s."
CALCULATED = "calcolato"
LITERAL_MARK = "⚠"

PLACEHOLDER_RE = re.compile(r"\{([^{}\n]*)\}")
# Under JSON-constrained decoding the runtime sometimes prints a byte token as text, inside a key:
# `{pnl.vp@20<0xC2>26-02}` (first screening run, 2 Oct 2026: 6 answers of 225, `gemma4:26b`, Ollama
# 0.35.1, never in free text). It is dropped before the key is read. Nothing is guessed: what is left
# must parse and must have been fetched in this turn, or it is a dash like any other bad key.
BYTE_TOKEN_RE = re.compile(r"<0x[0-9A-Fa-f]{2}>")


def clean_key(raw: str) -> str:
    return BYTE_TOKEN_RE.sub("", raw).strip()
_EXPR_RE = re.compile(r"^=([a-z_]+)\((.*)\)$")

EXPRESSIONS = {          # name -> (label, minimum terms, maximum terms)
    "diff": ("Differenza", 2, 2),
    "pct_change": ("Variazione %", 2, 2),
    "pp_diff": ("Differenza in punti", 2, 2),
    "ratio": ("Rapporto", 2, 2),
    "share": ("Quota", 2, 2),
    "sum": ("Somma", 2, 6),
}


# --------------------------------------------------------------------------------------------
# Numbers, as printed and as spoken
# --------------------------------------------------------------------------------------------
def _it(x: float, decimals: int) -> str:
    s = f"{abs(x):,.{decimals}f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return ("-" if x < 0 and float(f"{x:.{decimals}f}") != 0 else "") + s


def format_value(value: float, unit: str) -> str:
    """Italian separators. Euro without decimals from € 1.000; percentages with one decimal."""
    v = float(value)
    if unit == "eur":
        return "€ " + (_it(v, 0) if abs(v) >= 1000 else _it(v, 2))
    if unit == "pct":
        return _it(v, 1) + "%"
    if unit == "pp":
        return ("+" if v > 0 else "") + _it(v, 1) + " pp"
    if unit == "count":
        return _it(v, 0)
    raise ValueError(f"unità sconosciuta: {unit!r}")


def format_slot(raw: str, value: Any) -> str:
    """A figure's value exactly as the chat prints it: a dash when not measured, sign first for a change. For a
    screen that must show the same text as the answer (asked by the UX session, 6 Dec 2026)."""
    if value is None:
        return DASH
    key = slots.parse_key(raw)
    if key.delta or key.measure.name in SIGNED_MEASURES:
        return format_delta(value, key.unit)
    return format_value(value, key.unit)


# Measures that ARE changes though not .delta_* keys: a gap to budget, a change on the year before (6 Dec 2026).
SIGNED_MEASURES = frozenset({"cli.gap", "cli.gap_pct", "cli.delta_pct", "tgt.gap", "tgt.gap_pct",
                             "tgt.group_gap", "tgt.group_gap_pct"})


def format_delta(value: float, unit: str) -> str:
    """A CHANGE begins with its sign, never with the euro (the v2.25 lesson: "€ -831.307" read as a gain):
    "+€ 12.000", "-€ 98.317", "+5,2%". Zero has no sign. Found by the UX session on 6 Dec 2026."""
    v = float(value)
    if unit == "pp":
        return format_value(v, unit)
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    return sign + format_value(abs(v), unit)


_UNITS_IT = ("zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci",
             "undici", "dodici", "tredici", "quattordici", "quindici", "sedici", "diciassette",
             "diciotto", "diciannove")
_TENS_IT = ("", "", "venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta",
            "novanta")


def _below_1000(n: int) -> str:
    out = ""
    h, r = divmod(n, 100)
    if h:
        out = ("" if h == 1 else _UNITS_IT[h]) + "cento"
        if 80 <= r < 90:
            out = out[:-1]                       # centottanta
    if r < 20:
        return out + (_UNITS_IT[r] if r else "")
    t, u = divmod(r, 10)
    tens = _TENS_IT[t]
    if u in (1, 8):
        tens = tens[:-1]                         # ventuno, ventotto
    return out + tens + (_UNITS_IT[u] if u else "")


def number_words(n: int, joined: bool = False) -> str:
    """
    An integer in Italian words: 187654 -> 'centottantasettemila seicentocinquantaquattro'. `joined` writes
    the groups as one word, the way a year is read: 2026 -> 'duemilaventisei'.
    """
    if n < 0:
        return "meno " + number_words(-n, joined)
    if n == 0:
        return "zero"
    parts: List[str] = []
    millions, rest = divmod(n, 1_000_000)
    thousands, units = divmod(rest, 1000)
    if millions:
        parts.append("un milione" if millions == 1 else f"{number_words(millions)} milioni")
    if thousands:
        parts.append("mille" if thousands == 1 else _below_1000(thousands) + "mila")
    if units:
        last = _below_1000(units)
        if last.endswith("tre") and last != "tre":
            last = last[:-1] + "é"               # ventitré, centotré
        parts.append(last)
    if joined and not millions:
        return "".join(parts)
    return " ".join(parts)


def spoken_value(value: float, unit: str) -> str:
    v = float(value)
    if unit == "eur":
        return f"{number_words(int(round(v)))} euro"
    if unit == "count":
        return number_words(int(round(v)))
    tenths = int(round(abs(v) * 10))
    whole, dec = divmod(tenths, 10)
    words = number_words(whole) + (f" virgola {number_words(dec)}" if dec else "")
    if v < 0 and tenths:
        words = "meno " + words
    return words + (" per cento" if unit == "pct" else " punti percentuali")


def spoken_period(period: str) -> str:
    """The period with its preposition: 'di marzo duemilaventisei', 'del secondo trimestre ...'."""
    kind = slots.period_kind(period)
    year = number_words(int(period[:4]), joined=True)
    if kind == "month":
        return f"di {slots.MONTHS_IT[int(period[5:7]) - 1]} {year}"
    if kind == "quarter":
        return f"del {('primo', 'secondo', 'terzo', 'quarto')[int(period[-1]) - 1]} trimestre {year}"
    if kind == "ytd":
        if len(period) > 8:
            return f"da gennaio a {slots.MONTHS_IT[int(period[-2:]) - 1]} {year}"
        return f"da inizio anno {year}"
    return f"del {year}"


# --------------------------------------------------------------------------------------------
# Chips
# --------------------------------------------------------------------------------------------
@dataclass
class Chip:
    raw: str                              # the placeholder as the model wrote it, without braces
    kind: str                             # slot | expr
    status: str                           # ok | null | not_fetched | invalid | not_significant
    text: str                             # what is printed in place of the placeholder
    label: str = ""
    period: str = ""
    basis: str = ""
    unit: str = ""
    value: Optional[float] = None
    spoken: str = ""                      # the figure read by code, as it is printed by code
    sources: List[str] = field(default_factory=list)   # the keys an expression came from
    detail: str = ""

    @property
    def flagged(self) -> bool:
        return self.status in ("not_fetched", "invalid")


@dataclass
class Rendered:
    text: str
    chips: List[Chip] = field(default_factory=list)
    segments: List[Any] = field(default_factory=list)   # str and Chip, in order: what a UI draws

    @property
    def flagged(self) -> bool:
        return any(c.flagged for c in self.chips)


def _head(label: str, period: str, basis: str) -> str:
    return " · ".join(p for p in (label, period, basis if basis != "n/a" else "") if p)


def _slot_chip(raw: str, fetched: Mapping[str, Any]) -> Chip:
    try:
        key = slots.parse_key(raw)
    except InvalidKey as exc:
        return Chip(raw=raw, kind="slot", status="invalid", text=f"[{DASH} ({INVALID_REF})]", detail=str(exc))
    if raw not in fetched:
        return Chip(raw=raw, kind="slot", status="not_fetched", text=f"[{DASH} ({NOT_AVAILABLE})]",
                    label=key.label, period=key.period_text, basis=key.basis, unit=key.unit)
    value = fetched[raw]
    if value is None:
        return Chip(raw=raw, kind="slot", status="null",
                    text=f"[{_head(key.label, key.period_text, '')}: {DASH} ({NOT_MEASURED})]",
                    label=key.label, period=key.period_text, basis=key.basis, unit=key.unit)
    shown = format_slot(raw, value)
    period_spoken = spoken_period(key.period) if not key.compare_to else key.period_text
    name_spoken = key.label.lower().replace(" %", " in percentuale").replace("δ ", "variazione di ")
    return Chip(raw=raw, kind="slot", status="ok",
                text=f"[{_head(key.label, key.period_text, key.basis)}: {shown}]",
                label=key.label, period=key.period_text, basis=key.basis, unit=key.unit,
                value=float(value),
                spoken=f"{name_spoken} {period_spoken}, {spoken_value(value, key.unit)}")


class _Refused(Exception):
    pass


# Shares of ONE total add up: the first three customers' shares of the month's revenue are the three's share of it
# (8 Dec 2026: "i primi tre clienti fanno il X%" had no other route, no slot carries a top-three share). Only a
# share measure, one period, no delta, every subject once; a customer's share of a line only within one line.
SUMMABLE_SHARES = frozenset({"cli.share_pct", "centro.share_pct", "seg.vp_share_pct", "seg.mdc_share_pct",
                             "cli.line_share_pct"})


def _summable_shares(keys: List[SlotKey]) -> bool:
    a = keys[0]
    if a.measure.name not in SUMMABLE_SHARES or any(k.delta for k in keys):
        return False
    if len({k.period for k in keys}) != 1 or any(not k.scope for k in keys) or len({k.scope for k in keys}) != len(keys):
        return False
    if a.measure.name == "cli.line_share_pct":
        return all("_" in str(k.scope) for k in keys) and len({str(k.scope).rsplit("_", 1)[-1] for k in keys}) == 1
    return True


def _evaluate(fn: str, keys: List[SlotKey], values: List[float]) -> Tuple[Optional[float], str]:
    """One of the six expressions. Returns (value, unit); value None means 'n.s.'."""
    a, b = keys[0], keys[1]
    same_basis = len({k.basis for k in keys}) == 1
    if fn == "sum":
        if len({(k.unit, k.basis, k.measure.name, k.delta) for k in keys}) != 1:
            raise _Refused("sum: i termini devono avere stessa misura, unità e base")
        if a.unit not in ("eur", "count") and not _summable_shares(keys):
            raise _Refused("sum: solo importi, conteggi o quote dello stesso totale")
        return sum(values), a.unit
    if fn == "pp_diff":
        if a.unit != "pct" or b.unit != "pct":
            raise _Refused("pp_diff: entrambi i termini devono essere percentuali")
        return values[0] - values[1], "pp"
    if not same_basis:
        raise _Refused("confronto tra basi diverse (competenza e fatturato)")
    if fn == "diff":
        if a.unit != b.unit:
            raise _Refused("diff: unità diverse")
        if a.unit in ("pct", "pp"):
            raise _Refused("diff: tra percentuali si usa pp_diff")
        return values[0] - values[1], a.unit
    if fn == "pct_change":
        if a.unit != b.unit or a.unit not in ("eur", "count"):
            raise _Refused("pct_change: due importi o due conteggi")
        if values[1] <= 0:
            return None, "pct"
        return (values[0] - values[1]) / values[1] * 100.0, "pct"
    if fn == "ratio":
        if a.unit != "eur" or b.unit != "eur":
            raise _Refused("ratio: entrambi i termini devono essere importi")
        if values[1] <= 0:
            return None, "pct"
        return values[0] / values[1] * 100.0, "pct"
    if fn == "share":
        if not slots.is_part_of(a, b):
            raise _Refused(f"share: {a.measure.name} non è una parte di {b.measure.name}")
        if a.period != b.period:
            raise _Refused("share: periodi diversi")
        if values[1] <= 0:
            return None, "pct"
        return values[0] / values[1] * 100.0, "pct"
    raise _Refused(f"espressione sconosciuta: {fn}")


def expression_terms(raw: str) -> Optional[Tuple[str, List[str]]]:
    """('pct_change', [key, key]) for '=pct_change(a,b)'; None when `raw` is not an expression."""
    m = _EXPR_RE.match(raw.strip())
    if not m:
        return None
    return m.group(1), [t.strip() for t in m.group(2).split(",")] if m.group(2).strip() else []


def _expr_chip(raw: str, fetched: Mapping[str, Any]) -> Chip:
    def invalid(why: str) -> Chip:
        return Chip(raw=raw, kind="expr", status="invalid", text=f"[{DASH} ({INVALID_REF})]", detail=why)

    parsed = expression_terms(raw)
    if parsed is None:
        return invalid("espressione non valida")
    fn, terms = parsed
    if fn not in EXPRESSIONS:
        return invalid(f"espressione sconosciuta: {fn}")
    label, lo, hi = EXPRESSIONS[fn]
    if not lo <= len(terms) <= hi:
        return invalid(f"{fn}: numero di termini non ammesso ({len(terms)})")
    keys: List[SlotKey] = []
    for t in terms:
        try:                                  # a nested expression is not a key, so it stops here
            keys.append(slots.parse_key(t))
        except InvalidKey as exc:
            return invalid(str(exc))
    head = f"{label} · {CALCULATED}"
    if any(t not in fetched for t in terms):
        return Chip(raw=raw, kind="expr", status="not_fetched", text=f"[{DASH} ({NOT_AVAILABLE})]",
                    label=label, sources=terms)
    if any(fetched[t] is None for t in terms):
        return Chip(raw=raw, kind="expr", status="null", text=f"[{head}: {DASH} ({NOT_MEASURED})]",
                    label=label, sources=terms)
    try:
        value, unit = _evaluate(fn, keys, [float(fetched[t]) for t in terms])
    except _Refused as exc:
        return invalid(str(exc))
    if value is None:
        return Chip(raw=raw, kind="expr", status="not_significant", text=f"[{head}: {NOT_SIGNIFICANT}]",
                    label=label, unit=unit, sources=terms)
    return Chip(raw=raw, kind="expr", status="ok", text=f"[{head}: {format_value(value, unit)}]",
                label=label, unit=unit, value=value, sources=terms,
                spoken=f"{label.lower()}, {spoken_value(value, unit)}")


# --------------------------------------------------------------------------------------------
# The answer
# --------------------------------------------------------------------------------------------
def placeholders(answer: str) -> List[str]:
    """Every placeholder of the answer, in order, without the braces."""
    return [clean_key(m.group(1)) for m in PLACEHOLDER_RE.finditer(answer or "")]


def keys_in_answer(answer: str) -> List[str]:
    """Every KEY the answer uses: the slots, and the terms of the expressions. In order, once each."""
    out: List[str] = []
    for raw in placeholders(answer):
        parsed = expression_terms(raw)
        for k in (parsed[1] if parsed is not None else [raw]):
            if k not in out:
                out.append(k)
    return out


def render(answer: str, fetched: Mapping[str, Any],
           literal_spans: Optional[List[Tuple[int, int]]] = None) -> Rendered:
    """
    Replace every placeholder with its chip. `fetched` is {key: value | None} for the keys the
    tools returned in THIS turn. `literal_spans` are the numbers the model typed (the guard's
    first check): each is marked on screen.
    """
    answer = answer or ""
    marks = sorted(literal_spans or [])
    out = Rendered(text="")
    pieces: List[str] = []

    def plain(start: int, end: int) -> None:
        text, pos = "", start
        for a, b in marks:
            if a >= end or b <= start:
                continue
            a, b = max(a, start), min(b, end)
            text += answer[pos:a] + answer[a:b] + LITERAL_MARK
            pos = b
        text += answer[pos:end]
        if text:
            pieces.append(text)
            out.segments.append(text)

    cursor = 0
    for m in PLACEHOLDER_RE.finditer(answer):
        plain(cursor, m.start())
        raw = clean_key(m.group(1))
        chip = _expr_chip(raw, fetched) if raw.startswith("=") else _slot_chip(raw, fetched)
        out.chips.append(chip)
        out.segments.append(chip)
        pieces.append(chip.text)
        cursor = m.end()
    plain(cursor, len(answer))
    out.text = "".join(pieces)
    return out
