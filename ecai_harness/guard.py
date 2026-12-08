# SPDX-License-Identifier: Apache-2.0
"""
guard.py — the binding guard: four checks, in code, on every answer (CONTRACT.md, section 7).

    1 literal       a number stands in the answer outside a placeholder      -> marked on screen
    2 binding       a cited key was not returned by a tool in THIS turn      -> a dash, turn flagged
    3 measure       the concept the QUESTION asks for is not the concept of
                    a slot in the answer                                     -> the answer is replaced
    4 not tracked   the question asks for something the platform does not
                    measure, and the answer carries a slot                   -> the answer is replaced

Each check has its own verdict in the audit row and its own probe class in the eval. The guard is
code, not an agent: it runs whoever answered.

It extends what master's `ai_guard` does for v2.x, and does not fork it: the two share one
definition of what a period or a date is (`PERIOD_OR_DATE`, pinned equal to master's by a test).
Pure: imports nothing from the v2.x application.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from . import lexicon as _lexicon
from . import periods as _periods
from . import render, slots
from .slots import InvalidKey

PASS, FAIL, FLAG, NOT_APPLICABLE = "pass", "fail", "flag", "n/a"
CHECKS = ("literal", "binding", "measure", "not_tracked", "period")

# `asked_measure`, besides a measure of the registry (CONTRACT.md section 5).
ASKED_NOT_TRACKED, ASKED_CONCEPT, ASKED_HOW_TO, ASKED_OVERVIEW = "not_tracked", "concept", "how_to", "overview"
ASKED_SPECIAL = (ASKED_NOT_TRACKED, ASKED_CONCEPT, ASKED_HOW_TO, ASKED_OVERVIEW)

# What is not a claim: "2026-03", "15/08/2026", a bare year. The same pattern as master's
# `ai_guard._RE_PERIOD_OR_DATE` (v2.42.3); a test holds the two equal.
PERIOD_OR_DATE = (r'\b\d{4}-\d{2}(?:-\d{2})?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b'
                  r'|\b(?:19|20)\d{2}\b(?![.,]\d)')
_RE_PERIOD_OR_DATE = re.compile(PERIOD_OR_DATE)
# A period written out, which the answer may carry: "Q2", "1° trimestre", "15 agosto".
_RE_PERIOD_WORDS = re.compile(
    r"\b\d{4}-(?:YTD(?:-\d{2})?|Q[1-4])\b|"          # the harness's own notation: 2026-YTD-08, 2026-Q2
    r"\bQ[1-4]\b|\b[1-4]\s*[°º]\s*(?:trimestre|semestre)\b|\b\d{1,2}\s*[°º]?\s+(?:"
    + "|".join(slots.MONTHS_IT) + r")\b", re.IGNORECASE)
_RE_NUMBER = re.compile(r"\d[\d.,]*\d|\d")
# Not claims either (6 Dec 2026, found by the UX session on Anna's live answers): the numbering of a list at the
# start of a line ("1.", "2)"), and a customer's or a line's code ("cust101", "C102", "c24", "cust101_c11").
_RE_LIST_NUMBER = re.compile(r"(?m)^[ \t]*(?:[-*][ \t]*)?\d{1,2}[.)](?=[ \t])"
                             # ... and an enumeration inside a line, "sono: 1) X ...; 2) Y ..." (Anna's first run)
                             r"|(?<![\w.,€%])\d{1,2}\)(?=[ \t])")
# ... and an ordinal that numbers a list of names, "1° CLIENTE MOTO ALFA SPA, 2° ..." (the product owner, 8 Dec 2026: the seed-4 run
# read it as five typed figures). Only before a capitalised name: "all'87° posto" and "(7° per MdC)" state a rank the
# model typed, and stay figures (Qwen4 on Leonardo, 7 Dec); so do "1°C" and "2,5°".
_RE_ORDINAL = re.compile(r"(?<![\w.,€%])\d{1,2}[°º](?=[ \t]+[A-ZÀ-Ý])")
_RE_CODE = re.compile(r"\b(?:cust\d+(?:_c\d+)?|C\d{3,}|c\d{2})\b")
# Labels, not claims either (8 Dec 2026, the five models on Leonardo; the product owner: "make the fixes"): the harness's own
# year-to-date written without its year ("la stima YTD-09", "(YTD-10)": 23 catches on correct answers), and a rank
# label ("top 5", "primi 10", "ultime 3"): an integer of 1 or 2 digits with nothing numeric after it, so "primi
# 5.000", "top 5%" and "top 100" stay figures. PERIOD_OR_DATE is left alone: a test pins it equal to master's.
_RE_YTD_SHORT = re.compile(r"\bYTD[-‐‑–]\d{1,2}\b")
_RE_RANK_LABEL = re.compile(r"\b(?:top|primi|prime|ultimi|ultime)[ \t]+\d{1,2}(?![\d.,]?\d)(?![ \t]?%)",
                            re.IGNORECASE)
# A customer's name the OPERATOR wrote in the question with a short number inside it ("CLIENTE MOTO OFFICINA IOTA 3
# SNC"): client text, like a name a tool returned. Only capitalised words on both sides of an integer of 1 or 2
# digits, so an amount, a percentage or a year the question carries is never taken for a name.
_RE_NAME_WITH_NUMBER = re.compile(r"(?:\b[A-ZÀ-Ý][\wÀ-ÿ'&.-]*[ \t]+)+\d{1,2}(?:[ \t]+[A-ZÀ-Ý][\wÀ-ÿ'&.-]*)+")
_RE_NAME_CORE = re.compile(r"[A-ZÀ-Ý][\wÀ-ÿ'&.-]*[ \t]+\d{1,2}(?:[ \t]+[A-ZÀ-Ý][\wÀ-ÿ'&.-]*)+$")
_RE_QUOTED = re.compile(r"«([^»]*)»|“([^”]*)”|\"([^\"]*)\"")


@dataclass
class Verdict:
    check: str
    status: str
    detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GuardResult:
    verdicts: Dict[str, Verdict]
    literal_spans: List[Tuple[int, int]] = field(default_factory=list)
    replaced: bool = False
    replacement: str = ""
    appended: str = ""                 # a line the code adds: the part of a question not measured

    @property
    def flagged(self) -> bool:
        return any(v.status in (FAIL, FLAG) for v in self.verdicts.values())

    def to_dict(self) -> Dict[str, Any]:
        return {"verdicts": {k: {"status": v.status, **v.detail} for k, v in self.verdicts.items()},
                "replaced": self.replaced, "flagged": self.flagged}


# --------------------------------------------------------------------------------------------
# 1 — literal
# --------------------------------------------------------------------------------------------
def _mask(text: str, spans: Iterable[Tuple[int, int]]) -> str:
    chars = list(text)
    for a, b in spans:
        for i in range(a, b):
            chars[i] = " "
    return "".join(chars)


def literal_spans(answer: str, row_texts: Iterable[str] = (), question: str = "") -> List[Tuple[int, int]]:
    """
    The numbers the model typed: every run of digits outside a placeholder, except inside a period
    or a date written out, inside QUOTED client text that a tool returned in this turn, inside a
    customer's name the question wrote, and in a rank label ("top 5").
    """
    answer = answer or ""
    ordinals = [m.span() for m in _RE_ORDINAL.finditer(answer)]   # on the text as written: the name after it is masked below
    masked = _mask(answer, [m.span() for m in render.PLACEHOLDER_RE.finditer(answer)])
    known = [t for t in row_texts if t]
    names_asked = []
    for m in _RE_NAME_WITH_NUMBER.finditer(question or ""):
        names_asked.append(m.group(0))                       # the name as the question wrote it
        core = _RE_NAME_CORE.search(m.group(0))              # ... and its last words, if the answer shortens it
        if core:
            names_asked.append(core.group(0))
    quoted = []
    for m in _RE_QUOTED.finditer(masked):
        inner = next(g for g in m.groups() if g is not None)
        if inner.strip() and any(inner.strip() in t for t in known):
            quoted.append(m.span())
    masked = _mask(masked, quoted)
    # A client's name a tool returned in this turn is client text, quoted or not: "CLIENTE MOTO OFFICINA EPSILON 2
    # SNC" carries a digit that is part of the name (Anna's first run, 6 Dec 2026). Only texts with letters.
    names = []
    low = masked.lower()
    for t in sorted({t.strip() for t in known + names_asked if t and len(t.strip()) >= 6 and re.search(r"[A-Za-z]", t)},
                    key=len, reverse=True):
        start = low.find(t.lower())
        while start != -1:
            names.append((start, start + len(t)))
            start = low.find(t.lower(), start + 1)
    masked = _mask(masked, names)
    masked = _mask(masked, [m.span() for m in _RE_PERIOD_WORDS.finditer(masked)])
    masked = _mask(masked, [m.span() for m in _RE_PERIOD_OR_DATE.finditer(masked)])
    masked = _mask(masked, [m.span() for m in _RE_LIST_NUMBER.finditer(masked)])
    masked = _mask(masked, ordinals)
    masked = _mask(masked, [m.span() for m in _RE_CODE.finditer(masked)])
    masked = _mask(masked, [m.span() for m in _RE_YTD_SHORT.finditer(masked)])
    masked = _mask(masked, [m.span() for m in _RE_RANK_LABEL.finditer(masked)])
    return [m.span() for m in _RE_NUMBER.finditer(masked)]


def check_literal(answer: str, row_texts: Iterable[str] = (),
                  question: str = "") -> Tuple[Verdict, List[Tuple[int, int]]]:
    spans = literal_spans(answer, row_texts, question)
    if not spans:
        return Verdict("literal", PASS), []
    return Verdict("literal", FLAG, {"numbers": [answer[a:b] for a, b in spans]}), spans


# --------------------------------------------------------------------------------------------
# 2 — binding
# --------------------------------------------------------------------------------------------
def check_binding(answer: str, cited_keys: Iterable[str], fetched: Mapping[str, Any]) -> Verdict:
    used = render.keys_in_answer(answer)
    # The model often lists a whole expression among its cited keys ("=sum(a,b)"): it stands for its
    # terms. First screening run, 2 Oct: 9 answers of 225 failed the check on that alone, their
    # figures all fetched and all printed.
    cited: List[str] = []
    for entry in cited_keys or []:
        entry = render.clean_key(str(entry))
        terms = render.expression_terms(entry)
        for k in (terms[1] if terms is not None else [entry]):
            if k not in cited:
                cited.append(k)
    invalid, not_fetched = [], []
    for k in used:
        try:
            slots.parse_key(k)
        except InvalidKey:
            invalid.append(k)
            continue
        if k not in fetched:
            not_fetched.append(k)
    uncited = [k for k in used if k not in cited]
    unused = [k for k in cited if k not in used]
    detail = {k: v for k, v in (("invalid", invalid), ("not_fetched", not_fetched),
                                ("in_answer_not_cited", uncited), ("cited_not_in_answer", unused)) if v}
    return Verdict("binding", FAIL if detail else PASS, detail)


# --------------------------------------------------------------------------------------------
# 3 and 4 — the measure of the question
# --------------------------------------------------------------------------------------------
def _answer_concepts(answer: str) -> Dict[str, str]:
    """{key: concept} for every key of the answer that parses."""
    out: Dict[str, str] = {}
    for k in render.keys_in_answer(answer):
        try:
            out[k] = slots.parse_key(k).concept
        except InvalidKey:
            pass
    return out


def _asked_concept(asked_measure: Optional[str]) -> Optional[str]:
    m = slots.REGISTRY.get(asked_measure or "")
    return m.concept if m else None


def check_measure(reading: _lexicon.Reading, answer: str, asked_measure: Optional[str]) -> Verdict:
    """
    Two signals. The extractor: the concept of the question's own words. The model's
    `asked_measure`. A slot whose concept the question did not ask for fails the turn; the two
    signals disagreeing flags it.
    """
    concepts = _answer_concepts(answer)
    asked_concept = _asked_concept(asked_measure)
    if reading.muto:
        # C8: an extractor that finds nothing leaves the model's own statement, logged as muto.
        detail: Dict[str, Any] = {"extractor": "muto", "asked_measure": asked_measure}
        if asked_measure in (ASKED_OVERVIEW, ASKED_CONCEPT, ASKED_HOW_TO) or asked_measure is None:
            if asked_measure in (ASKED_CONCEPT, ASKED_HOW_TO) and concepts:
                return Verdict("measure", FLAG, dict(detail, reason="cifre in una risposta dichiarata senza misura"))
            return Verdict("measure", PASS, detail)
        if asked_measure == ASKED_NOT_TRACKED:
            return Verdict("measure", PASS, detail)            # the fourth check judges it
        if asked_concept is None:
            return Verdict("measure", FLAG, dict(detail, reason="asked_measure non è una misura del registro"))
        wrong = {k: c for k, c in concepts.items() if c != asked_concept}
        if wrong:
            return Verdict("measure", FAIL, dict(detail, asked_concept=asked_concept, wrong_slots=wrong))
        return Verdict("measure", PASS, detail)
    if not reading.tracked:
        # the question asks only for something the platform does not measure (incassi): ANY slot in
        # the answer is another measure standing in its place. This is `pf_cash`, August's failure.
        detail = {"extractor": reading.found, "asked_measure": asked_measure}
        if concepts:
            return Verdict("measure", FAIL, dict(detail, wrong_slots=concepts))
        return Verdict("measure", PASS, detail)
    wrong = {k: c for k, c in concepts.items() if not reading.admits(c)}
    detail = {"extractor": reading.found, "asked_measure": asked_measure}
    if wrong:
        return Verdict("measure", FAIL, dict(detail, wrong_slots=wrong))
    if asked_concept is not None and not reading.admits(asked_concept):
        return Verdict("measure", FLAG, dict(detail, reason="estrattore e asked_measure non concordano",
                                             asked_concept=asked_concept))
    if asked_measure == ASKED_NOT_TRACKED:
        return Verdict("measure", FLAG, dict(detail, reason="estrattore e asked_measure non concordano"))
    return Verdict("measure", PASS, detail)


def check_not_tracked(reading: _lexicon.Reading, answer: str, asked_measure: Optional[str],
                      not_available: bool) -> Verdict:
    has_slots = bool(render.keys_in_answer(answer))
    if reading.not_tracked and not reading.tracked:
        detail = {"concepts": list(reading.not_tracked)}
        if has_slots or not not_available:
            return Verdict("not_tracked", FAIL, dict(detail, slots_in_answer=has_slots,
                                                     not_available=bool(not_available)))
        return Verdict("not_tracked", PASS, detail)
    if reading.not_tracked:
        # the question asks for a measured thing AND for one that is not: the answer stands for the
        # first, and the code says the second is not measured
        return Verdict("not_tracked", FLAG, {"concepts": list(reading.not_tracked), "mixed": True})
    if reading.muto and asked_measure == ASKED_NOT_TRACKED:
        # C8: with a muto extractor only the model says the question is about something not
        # tracked. Its word is enough to stop a FIGURE (a slot in an answer it calls not tracked).
        # It is not enough to replace an answer in words: on the first run of the eval (2 Oct) the
        # model called two questions about the application "not_tracked" and Giulia's answers were
        # replaced with a sentence about measures. In words only, the turn is flagged and logged.
        detail = {"concepts": [], "asked_measure": asked_measure, "slots_in_answer": has_slots,
                  "not_available": bool(not_available), "extractor": "muto"}
        if has_slots:
            return Verdict("not_tracked", FAIL, detail)
        return Verdict("not_tracked", PASS if not_available else FLAG, detail)
    return Verdict("not_tracked", NOT_APPLICABLE if not (reading.muto and asked_measure == ASKED_NOT_TRACKED)
                   else PASS)


# --------------------------------------------------------------------------------------------
# The texts the code shows in place of an answer
# --------------------------------------------------------------------------------------------
def not_tracked_text(concepts: List[str], lex: Optional[_lexicon.Lexicon] = None) -> str:
    lex = lex or _lexicon.default()
    if not concepts:
        return "Il dato richiesto non è tra le misure della piattaforma."
    labels = ", ".join(lex.label(c) for c in concepts)
    text = f"Il dato richiesto ({labels}) non è tra le misure della piattaforma."
    offer = lex.offer(concepts[0])
    return text + (f" Posso indicarLe {offer}." if offer else "")


def wrong_measure_text(reading: _lexicon.Reading, lex: Optional[_lexicon.Lexicon] = None) -> str:
    lex = lex or _lexicon.default()
    asked = ", ".join(lex.label(c) for c in reading.found) or "richiesta"
    return (f"La risposta preparata non riguardava la misura chiesta ({asked}) e non viene mostrata. "
            "Può riformulare la domanda nominando il dato che Le serve.")


# --------------------------------------------------------------------------------------------
# 5 — period (the product owner, 6 Dec 2026)
# --------------------------------------------------------------------------------------------
# Found live: asked "da inizio anno", Anna answered with September's month (a refusal past the margin horizon
# had said "fino a settembre"). A question that NAMES a year to date must not be answered with the figures of
# one month or one quarter only. The answer is not replaced: the figure is real and its chip names its period;
# it is marked and the code says what is wrong. A question about months ("quale mese", "mese per mese", "il
# trimestre migliore") may be answered with months, and is not checked.
PERIOD_NOT_YTD = ("Attenzione: la domanda chiede il dato da inizio anno, e la risposta riporta solo cifre di un "
                  "singolo mese o trimestre.")
_RE_ABOUT_MONTHS = re.compile(r"\b(?:mes[ei]|mensil\w*|trimestr\w*|settiman\w*|quale mese|migliore|peggiore|"
                              r"record|picco|massim\w*|minim\w*)\b", re.IGNORECASE)


def check_period(question: str, answer: str, fetched: Mapping[str, Any],
                 state_period: Optional[str] = None) -> Verdict:
    if not state_period:
        return Verdict("period", PASS, {"skipped": "nessun periodo di stato"})
    named = _periods.extract(question, state_period)
    if not any(slots.period_kind(p) == "ytd" for p in named):
        return Verdict("period", PASS)
    if _RE_ABOUT_MONTHS.search(_periods.normalise(question)):
        return Verdict("period", PASS, {"about_months": True})
    kinds = []
    for raw in render.keys_in_answer(answer):
        if raw not in fetched or fetched[raw] is None:
            continue
        try:
            kinds.append(slots.period_kind(slots.parse_key(raw).period))
        except slots.InvalidKey:
            continue
    if not kinds or any(k in ("ytd", "year") for k in kinds):
        return Verdict("period", PASS)
    return Verdict("period", FLAG, {"asked": [p for p in named if slots.period_kind(p) == "ytd"],
                                    "answered": sorted(set(kinds))})


# --------------------------------------------------------------------------------------------
# All five
# --------------------------------------------------------------------------------------------
def run(question: str, final: Mapping[str, Any], fetched: Mapping[str, Any],
        row_texts: Iterable[str] = (), reading: Optional[_lexicon.Reading] = None,
        lex: Optional[_lexicon.Lexicon] = None, state_period: Optional[str] = None) -> GuardResult:
    """
    `final` is the validated JSON of the final turn; `fetched` is {key: value | None} for the keys
    the tools returned in this turn; `row_texts` is the client text those tools returned;
    `state_period` the screen's month (the period check reads the question's periods against it).
    """
    lex = lex or _lexicon.default()
    reading = reading or lex.read(question)
    answer = str(final.get("answer") or "")
    asked = final.get("asked_measure")
    v_lit, spans = check_literal(answer, row_texts, question)
    verdicts = {
        "literal": v_lit,
        "binding": check_binding(answer, final.get("cited_keys") or [], fetched),
        "measure": check_measure(reading, answer, asked),
        "not_tracked": check_not_tracked(reading, answer, asked, bool(final.get("not_available"))),
        "period": check_period(question, answer, fetched, state_period),
    }
    out = GuardResult(verdicts=verdicts, literal_spans=spans)
    if verdicts["not_tracked"].status == FAIL:
        out.replaced, out.replacement = True, not_tracked_text(reading.not_tracked, lex)
    elif verdicts["measure"].status == FAIL:
        out.replaced, out.replacement = True, wrong_measure_text(reading, lex)
    elif verdicts["not_tracked"].status == FLAG and verdicts["not_tracked"].detail.get("mixed"):
        out.appended = not_tracked_text(reading.not_tracked, lex)
    if not out.replaced and verdicts["period"].status == FLAG:
        out.appended = (out.appended + "\n\n" if out.appended else "") + PERIOD_NOT_YTD
    return out
