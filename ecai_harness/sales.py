# SPDX-License-Identifier: Apache-2.0
"""
sales.py — the sales side, read as sections with slots: Anna's tools (docs/hackathon/ACME_BETA_DESIGN_20261206.md).

The books of the sales side are two files a company's management system gives: the SALES EXPORT (every
invoice and credit note, document by document, with the customer and the product line) and the SALES PLAN
(the lines, the customers and their kind, the budget by customer, line and month, the targets). A
`SalesBook` reads them; the tools below turn them into sections, as `sections.py` does for the P&L.

Three rules are in code, not in a prompt:

    an open month         a period with any month that is not CLOSED returns no figure: "il mese non è ancora
                          chiuso, pertanto non si possono dare indicazioni" (the product owner, 6 Dec, D7). Closed is the
                          P&L's own word: the month's sources are complete (`Book.period_completeness`).
    an ambiguous customer a name that matches more than one customer returns the candidates and no figure
    an estimate          the margin per customer is ESTIMATED (customer's revenue by line × the line's margin %
                          from January): its own measure, `cli.mdc_est`, never `seg.mdc`

Pure: reads two files and the Book; imports nothing from the v2.x application.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from . import book as _bk
from . import slots
from .toolbox import N_MONTH_OPEN, N_OPEN_MONTHS, ToolSpec, month_open_section, section  # noqa: F401

N_NO_DATA = "Nessun dato caricato per questo periodo: i valori sono non misurati, non zeri."
N_NO_SALES = "Il modulo vendite non è attivo per questa azienda: clienti e target non sono misurati."
N_CUSTOMER_UNKNOWN = "Nessun cliente corrisponde a {q!r}."
N_CUSTOMER_AMBIGUOUS = "Più clienti corrispondono a {q!r}: indichi quale (codice o ragione sociale completa)."
N_LINE_UNKNOWN = "Nessuna linea corrisponde a {q!r}."
N_INVOICED_IS_EARNED = ("Ricavi dalle fatture per cliente e linea: per questa azienda il fatturato coincide con i "
                        "ricavi di competenza (fattura alla consegna, nessun acconto).")
N_ESTIMATE = ("MdC stimato: ricavi del cliente per linea moltiplicati per il margine % di ciascuna linea da inizio "
              "anno. È una stima dal mix acquistato, non un margine misurato per cliente.")
N_ESTIMATE_LINE_UNMEASURED = "Linea {label}: margine non misurato, esclusa dalla stima ({share:.0f}% dei ricavi del cliente)."
N_PRIOR_ABSENT = "Stesso periodo dell'anno precedente non disponibile: il confronto non si calcola."
N_BUDGET_PRORATA = "Budget del periodo: la somma dei mesi del piano compresi nel periodo."
N_TARGET_NONE = "Nessuna fattura nel periodo: il realizzato è zero, misurato."
N_NOT_IN_PLAN = "Cliente non presente nel budget: lo scostamento non si calcola."
N_CREDIT_NOTE = "Il periodo comprende note di credito: il ricavo del cliente può essere negativo."
N_AGAINST_KIND = "Si confrontano periodi dello stesso tipo: due mesi, due trimestri, due progressivi o due anni."
N_RANK_EST = ("Classifica per MdC stimato: i clienti con ricavi nel periodo, ordinati per margine stimato in euro.")
N_GROUP = "Clienti target nel loro insieme: somma dei target, contro la somma dei loro budget del periodo."
N_CHANGES_RULE = ("Nuovi: nessuna fattura nello stesso periodo dell'anno precedente. Persi: fatture nell'anno "
                  "precedente e nessuna negli ultimi tre mesi del periodo. In calo: almeno il 20% in meno, su "
                  "almeno 20.000 euro dell'anno precedente.")

_MONTH_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_PERIOD_RE = re.compile(r"^(\d{4})(?:-(?:(0[1-9]|1[0-2])|Q([1-4])|(YTD)(?:-(0[1-9]|1[0-2]))?))?$")
MONTHS_IT = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto",
             "settembre", "ottobre", "novembre", "dicembre")


def customer_scope(code: str) -> str:
    """A customer's code as a slot scope: C101 -> cust101."""
    return "cust" + re.sub(r"\D", "", code)


def _norm(text: str) -> List[str]:
    return [t for t in re.sub(r"[^A-Z0-9 ]", " ", (text or "").upper()).split() if t]


def export_files(directory: str) -> List[str]:
    """The sales export of a company folder: one file per year (`sales_export_2025.csv`, ...), in year order.
    A folder written before 7 Dec 2026 (ACME_BETA seed 0) holds the single `sales_export.csv`."""
    per_year = sorted(glob.glob(os.path.join(directory, "sales_export_*.csv")))
    if per_year:
        return per_year
    single = os.path.join(directory, "sales_export.csv")
    if os.path.exists(single):
        return [single]
    raise FileNotFoundError(f"no sales export in {directory}")


def read_export_rows(directory: str) -> List[Dict[str, str]]:
    """Every row of the sales export, the years in order."""
    rows: List[Dict[str, str]] = []
    for path in export_files(directory):
        with open(path, encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


class SalesBook:
    """The sales export and the sales plan of one company."""

    def __init__(self, export_rows: List[Dict[str, str]], plan: Dict[str, Any]):
        self.plan = plan
        self.lines = list(plan.get("lines") or [])
        self.line_segment = {l["name"]: l["segment"] for l in self.lines}
        self.line_code = {l["name"]: l["code"] for l in self.lines}
        self.customers = {c["code"]: c for c in plan.get("customers") or []}
        self.targets = {t["code"]: t for t in plan.get("targets") or []}
        self.core_threshold = float(plan.get("core_threshold") or 0.0)
        self.rev: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.credit_notes = set()
        for r in export_rows:
            p = r["data_documento"][:7]
            self.rev[(r["codice_cliente"], p)][r["linea"]] += float(r["importo"])
            if r.get("tipo_documento") == "NC":
                self.credit_notes.add((r["codice_cliente"], p))
        self.budget: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for b in plan.get("budget") or []:
            self.budget[(b["code"], b["period"])][b["line"]] += float(b["budget"])

    @classmethod
    def load(cls, directory: str) -> "SalesBook":
        rows = read_export_rows(directory)
        with open(os.path.join(directory, "sales_plan.json"), encoding="utf-8") as f:
            plan = json.load(f)
        return cls(rows, plan)

    # -- reads -----------------------------------------------------------------------------------
    def revenue(self, code: str, months: List[str]) -> float:
        return sum(v for p in months for v in self.rev.get((code, p), {}).values())

    def revenue_by_line(self, code: str, months: List[str]) -> Dict[str, float]:
        out: Dict[str, float] = defaultdict(float)
        for p in months:
            for line, v in self.rev.get((code, p), {}).items():
                out[line] += v
        return dict(out)

    def all_revenue(self, months: List[str]) -> Dict[str, float]:
        out: Dict[str, float] = defaultdict(float)
        ms = set(months)
        for (code, p), lines in self.rev.items():
            if p in ms:
                out[code] += sum(lines.values())
        return dict(out)

    def budget_of(self, code: str, months: List[str]) -> Optional[float]:
        rows = [self.budget.get((code, p)) for p in months]
        if not any(code == c for (c, _) in self.budget):
            return None
        return sum(sum(r.values()) for r in rows if r)

    def has_credit_note(self, codes, months) -> bool:
        return any((c, p) in self.credit_notes for c in codes for p in months)

    def resolve(self, text: str) -> Tuple[Optional[str], List[str]]:
        """(code, []) when one customer matches; (None, candidates) otherwise."""
        q = (text or "").strip()
        if not q:
            return None, []
        m = re.match(r"^(?:cust|c)?\s*(\d{3,})$", q, re.I)
        if m:
            code = "C" + m.group(1)
            return (code, []) if code in self.customers else (None, [])
        up = " ".join(_norm(q))
        exact = [c for c, v in self.customers.items() if " ".join(_norm(v["name"])) == up]
        if len(exact) == 1:
            return exact[0], []
        tokens = set(_norm(q)) - {"CLIENTE", "SRL", "SPA", "SNC", "SAS"}
        if not tokens:
            return None, []
        hits = [c for c, v in self.customers.items() if tokens <= set(_norm(v["name"]))]
        if len(hits) == 1:
            return hits[0], []
        # A name complete but for the word "CLIENTE" is that customer, not an ambiguity (6 Dec 2026, Anna's second
        # run: "MOTO OFFICINA THETA SNC" was answered as ambiguous against THETA 2 ... 6 SNC).
        whole = set(_norm(q)) - {"CLIENTE"}
        full = [c for c in hits if set(_norm(self.customers[c]["name"])) - {"CLIENTE"} == whole]
        if len(full) == 1:
            return full[0], []
        return None, sorted(hits)

    def resolve_line(self, text: str) -> Optional[str]:
        q = set(_norm(text))
        for l in self.lines:
            if (text or "").strip() in (l["code"], l["name"]) or ("c" + l["code"]) == (text or "").strip():
                return l["name"]
        hits = [l["name"] for l in self.lines if q and q <= set(_norm(l["name"]))]
        return hits[0] if len(hits) == 1 else None


_SALES: Optional[SalesBook] = None


def set_sales_book(sb: Optional[SalesBook]) -> None:
    global _SALES
    _SALES = sb


def get_sales_book() -> Optional[SalesBook]:
    return _SALES


# ---- periods -----------------------------------------------------------------------------------
def months_of(period: str) -> List[str]:
    m = _PERIOD_RE.match(period or "")
    if not m:
        raise ValueError(f"periodo non valido: {period!r}")
    year, month, quarter, ytd, ytd_m = m.groups()
    y = int(year)
    if month:
        return [f"{y}-{month}"]
    if quarter:
        q = int(quarter)
        return [f"{y}-{k:02d}" for k in range(3 * q - 2, 3 * q + 1)]
    if ytd:
        last = int(ytd_m) if ytd_m else _last_closed(y)
        return [f"{y}-{k:02d}" for k in range(1, last + 1)]
    return [f"{y}-{k:02d}" for k in range(1, 13)]


def _closed(p: str) -> bool:
    return _bk.month_status(p) == _bk.MONTH_CLOSED


def _last_closed(year: int) -> int:
    last = 0
    for k in range(1, 13):
        if _closed(f"{year}-{k:02d}"):
            last = k
    return last


def _month_words(p: str) -> str:
    return f"{MONTHS_IT[int(p[5:7]) - 1]} {p[:4]}"


def _prior(months: List[str]) -> List[str]:
    return [f"{int(p[:4]) - 1}-{p[5:]}" for p in months]


def _guard(name: str, period: str) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """(refusal, months): a refusal section when the sales side is off or a month is not closed."""
    if _SALES is None:
        return section(name, period, notes=[N_NO_SALES], complete=False, refused="no_sales"), []
    months = months_of(period)
    status = {p: _bk.month_status(p) for p in months}
    open_ = [p for p in months if status[p] == _bk.MONTH_OPEN]
    if not months or open_:
        return month_open_section(name, period, open_, len(months)), []
    if any(v != _bk.MONTH_CLOSED for v in status.values()):
        return section(name, period, notes=[N_NO_DATA], complete=False, refused="no_data"), []
    return None, months


def _customer(name: str, period: str, query: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    code, candidates = _SALES.resolve(query)
    if code:
        return None, code
    if candidates:
        rows = [{"customer": customer_scope(c), "title": _SALES.customers[c]["name"]} for c in candidates]
        return section(name, period, rows=rows, notes=[N_CUSTOMER_AMBIGUOUS.format(q=query)], complete=False,
                       refused="customer_ambiguous"), None
    return section(name, period, notes=[N_CUSTOMER_UNKNOWN.format(q=query)], complete=False,
                   refused="customer_unknown"), None


def _row(code: str) -> Dict[str, Any]:
    c = _SALES.customers[code]
    return {"customer": customer_scope(code), "title": c["name"], "kind": c.get("kind_label")}


def _pct(a: float, b: float) -> Optional[float]:
    return (a / b * 100.0) if b else None


def _ranks(totals: Dict[str, float]) -> Dict[str, int]:
    ordered = sorted(((v, c) for c, v in totals.items() if v > 0), key=lambda x: (-x[0], x[1]))
    return {c: i for i, (_, c) in enumerate(ordered, start=1)}


def _prior_closed(months: List[str]) -> bool:
    return all(_closed(p) for p in _prior(months))


# ---- the tools ---------------------------------------------------------------------------------
def _resolved(period: str, months: List[str]) -> str:
    """the product owner, 6 Dec 2026: a year to date with no month is keyed by the month it stops at (Anna: the last closed
    month; the MdC stimato: the margin horizon), so the key and its period text say where it stops."""
    if re.fullmatch(r"\d{4}-YTD", period) and months:
        return f"{period[:4]}-YTD-{months[-1][5:7]}"
    return period


def _same_period_year_before(period: str) -> str:
    kind = slots.period_kind(period)
    y = int(period[:4]) - 1
    return str(y) if kind == "year" else f"{y}{period[4:]}"


def _by_line(months: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = defaultdict(float)
    ms = set(months)
    for (_, p), lines in _SALES.rev.items():
        if p in ms:
            for line, v in lines.items():
                out[line] += v
    return dict(out)


def t_revenue_by_line(period: str, against: Optional[str] = None, detail: str = "segmento") -> Dict[str, Any]:
    """
    The company's revenue in a period, by line (the segments; with detail='linea', the product lines), its
    share of each, and the comparison: with the same period of the year before unless `against` names another
    period of the same kind (July against June). Both periods must be closed.
    """
    refusal, months = _guard("revenue_by_line", period)
    if refusal:
        return refusal
    period = _resolved(period, months)
    notes = [N_INVOICED_IS_EARNED]
    if against is not None:
        if slots.period_kind(against) != slots.period_kind(period):
            return section("revenue_by_line", period, notes=[N_AGAINST_KIND], complete=False, refused="against_kind")
        refusal, before = _guard("revenue_by_line", against)
        if refusal:
            return dict(refusal, period=period, against=against)
    else:
        against = _same_period_year_before(period)
        before = months_of(against)
        if not all(_closed(p) for p in before):
            notes.append(N_PRIOR_ABSENT)
            against, before = None, []
    by_level = "line" if detail == "linea" else "segment"

    def group(lines: Dict[str, float]) -> Dict[str, float]:
        if by_level == "line":
            return {"c" + _SALES.line_code[k]: v for k, v in lines.items()}
        out: Dict[str, float] = defaultdict(float)
        for k, v in lines.items():
            out[_SALES.line_segment[k]] += v
        return dict(out)

    now = group(_by_line(months))
    prev = group(_by_line(before)) if against else {}
    measure, share = ("centro.vp", "centro.share_pct") if by_level == "line" else ("seg.vp", "seg.vp_share_pct")
    out: Dict[str, Any] = {}
    total = sum(now.values())
    out[slots.make_key("pnl.ricavi_a1", period)] = total
    if against:
        total_b = sum(prev.values())
        out[slots.make_key("pnl.ricavi_a1", against)] = total_b
        out[slots.make_key("pnl.ricavi_a1", period, delta="delta_eur", compare_to=against)] = total - total_b
        out[slots.make_key("pnl.ricavi_a1", period, delta="delta_pct", compare_to=against)] = \
            _pct(total - total_b, total_b) if total_b > 0 else None
    rows = []
    if by_level == "line":
        order = sorted(now, key=lambda c: (-now[c], c))
        names = {"c" + l["code"]: l["name"] for l in _SALES.lines}
        segment_of = {"c" + l["code"]: l["segment"] for l in _SALES.lines}
    else:
        order = sorted(now, key=lambda k: (-now[k], k))
    for sc in order:
        v = now[sc]
        out[slots.make_key(measure, period, sc)] = v
        out[slots.make_key(share, period, sc)] = _pct(v, total)
        if against:
            b = prev.get(sc, 0.0)
            out[slots.make_key(measure, against, sc)] = b
            out[slots.make_key(measure, period, sc, delta="delta_eur", compare_to=against)] = v - b
            out[slots.make_key(measure, period, sc, delta="delta_pct", compare_to=against)] = \
                _pct(v - b, b) if b > 0 else None
        if by_level == "line":
            rows.append({"centro": sc, "title": names[sc], "segment": segment_of[sc]})
        else:
            rows.append({"segment": sc, "title": _bk.get_book().segment_label(sc)})
    if _SALES.has_credit_note(list(_SALES.customers), months):
        notes.append(N_CREDIT_NOTE)
    return section("revenue_by_line", period, slots_=out, rows=rows, notes=notes, months=months, against=against,
                   detail=detail)


def t_customer_revenue(customer: str, period: str) -> Dict[str, Any]:
    refusal, months = _guard("customer_revenue", period)
    if refusal:
        return refusal
    period = _resolved(period, months)
    refusal, code = _customer("customer_revenue", period, customer)
    if refusal:
        return refusal
    sc = customer_scope(code)
    totals = _SALES.all_revenue(months)
    v = totals.get(code, 0.0)
    out = {slots.make_key("cli.vp", period, sc): v,
           slots.make_key("cli.share_pct", period, sc): _pct(v, sum(totals.values())),
           slots.make_key("cli.rank", period, sc): _ranks(totals).get(code)}
    notes = [N_INVOICED_IS_EARNED]
    if _prior_closed(months):
        py = _SALES.revenue(code, _prior(months))
        out[slots.make_key("cli.vp_py", period, sc)] = py
        out[slots.make_key("cli.delta_pct", period, sc)] = _pct(v - py, py) if py > 0 else None
    else:
        notes.append(N_PRIOR_ABSENT)
    if _SALES.has_credit_note([code], months):
        notes.append(N_CREDIT_NOTE)
    return section("customer_revenue", period, slots_=out, rows=[_row(code)], notes=notes, months=months)


def t_top_customers(period: str, n: int = 10) -> Dict[str, Any]:
    refusal, months = _guard("top_customers", period)
    if refusal:
        return refusal
    period = _resolved(period, months)
    n = max(1, min(int(n or 10), 40))
    totals = _SALES.all_revenue(months)
    grand = sum(totals.values())
    ranks = _ranks(totals)
    top = sorted(ranks, key=ranks.get)[:n]
    out: Dict[str, Any] = {}
    rows = []
    for code in top:
        sc = customer_scope(code)
        out[slots.make_key("cli.vp", period, sc)] = totals[code]
        out[slots.make_key("cli.share_pct", period, sc)] = _pct(totals[code], grand)
        out[slots.make_key("cli.rank", period, sc)] = ranks[code]
        rows.append(_row(code))
    values = sorted((v for v in totals.values() if v > 0), reverse=True)
    out[slots.make_key("conc.top5_pct", period)] = _pct(sum(values[:5]), grand)
    out[slots.make_key("conc.top10_pct", period)] = _pct(sum(values[:10]), grand)
    out[slots.make_key("conc.count_active", period)] = len(values)
    return section("top_customers", period, slots_=out, rows=rows, notes=[N_INVOICED_IS_EARNED], months=months)


def t_customer_detail(customer: str, period: str) -> Dict[str, Any]:
    refusal, months = _guard("customer_detail", period)
    if refusal:
        return refusal
    period = _resolved(period, months)
    refusal, code = _customer("customer_detail", period, customer)
    if refusal:
        return refusal
    sc = customer_scope(code)
    by_line = _SALES.revenue_by_line(code, months)
    out = {slots.make_key("cli.vp", period, sc): sum(by_line.values())}
    rows = [_row(code)]
    for line, v in sorted(by_line.items(), key=lambda x: -x[1]):
        lsc = f"{sc}_c{_SALES.line_code[line]}"
        out[slots.make_key("cli.line_vp", period, lsc)] = v
        rows.append({"line": "c" + _SALES.line_code[line], "title": line})
    for p in months:
        out[slots.make_key("cli.vp", p, sc)] = _SALES.revenue(code, [p])
    notes = [N_INVOICED_IS_EARNED]
    if _SALES.has_credit_note([code], months):
        notes.append(N_CREDIT_NOTE)
    return section("customer_detail", period, slots_=out, rows=rows, notes=notes, months=months)


def t_customer_budget(customer: str, period: str) -> Dict[str, Any]:
    refusal, months = _guard("customer_budget", period)
    if refusal:
        return refusal
    period = _resolved(period, months)
    refusal, code = _customer("customer_budget", period, customer)
    if refusal:
        return refusal
    sc = customer_scope(code)
    v = _SALES.revenue(code, months)
    b = _SALES.budget_of(code, months)
    out = {slots.make_key("cli.vp", period, sc): v, slots.make_key("cli.budget", period, sc): b}
    notes = [N_BUDGET_PRORATA]
    if b is None:
        notes.append(N_NOT_IN_PLAN)
    else:
        out[slots.make_key("cli.gap", period, sc)] = v - b
        out[slots.make_key("cli.gap_pct", period, sc)] = _pct(v - b, b)
    return section("customer_budget", period, slots_=out, rows=[_row(code)], notes=notes, months=months)


def t_targets_status(period: str) -> Dict[str, Any]:
    refusal, months = _guard("targets_status", period)
    if refusal:
        return refusal
    period = _resolved(period, months)
    out: Dict[str, Any] = {}
    rows, notes = [], [N_BUDGET_PRORATA]
    ahead = behind = none = 0
    for code, t in sorted(_SALES.targets.items()):
        sc = customer_scope(code)
        v = _SALES.revenue(code, months)
        b = _SALES.budget_of(code, months) or 0.0
        out[slots.make_key("tgt.year_budget", period, sc)] = float(t["target_2026"])
        out[slots.make_key("tgt.budget", period, sc)] = b
        out[slots.make_key("tgt.actual", period, sc)] = v
        out[slots.make_key("tgt.gap", period, sc)] = v - b
        out[slots.make_key("tgt.gap_pct", period, sc)] = _pct(v - b, b)
        row = _row(code)
        row.update({"potential": t.get("potential"), "lines": ", ".join(t.get("lines") or [])})
        rows.append(row)
        if v == 0:
            none += 1
        elif v >= b:
            ahead += 1
        else:
            behind += 1
    if none:
        notes.append(N_TARGET_NONE)
    g_actual = sum(_SALES.revenue(c, months) for c in _SALES.targets)
    g_budget = sum(_SALES.budget_of(c, months) or 0.0 for c in _SALES.targets)
    out[slots.make_key("tgt.group_actual", period)] = g_actual
    out[slots.make_key("tgt.group_budget", period)] = g_budget
    out[slots.make_key("tgt.group_gap", period)] = g_actual - g_budget
    out[slots.make_key("tgt.group_gap_pct", period)] = _pct(g_actual - g_budget, g_budget)
    notes.append(N_GROUP)
    out[slots.make_key("tgt.count_ahead", period)] = ahead
    out[slots.make_key("tgt.count_behind", period)] = behind
    out[slots.make_key("tgt.count_none", period)] = none
    out[slots.make_key("tgt.count_total", period)] = ahead + behind + none
    return section("targets_status", period, slots_=out, rows=rows, notes=notes, months=months)


def t_customer_changes(period: str) -> Dict[str, Any]:
    refusal, months = _guard("customer_changes", period)
    if refusal:
        return refusal
    period = _resolved(period, months)
    if not _prior_closed(months):
        return section("customer_changes", period, notes=[N_PRIOR_ABSENT], complete=False, months=months)
    now, before = _SALES.all_revenue(months), _SALES.all_revenue(_prior(months))
    last3 = _SALES.all_revenue(months[-3:])
    new = sorted(c for c, v in now.items() if v > 0 and before.get(c, 0) <= 0)
    lost = sorted(c for c, v in before.items() if v > 0 and last3.get(c, 0) <= 0)
    falling = sorted(c for c, v in before.items() if v >= 20_000 and c not in lost
                     and now.get(c, 0) <= 0.8 * v)
    out: Dict[str, Any] = {slots.make_key("conc.count_new", period): len(new),
                           slots.make_key("conc.count_lost", period): len(lost),
                           slots.make_key("conc.count_falling", period): len(falling)}
    rows = []
    for kind, codes in (("nuovo", new), ("perso", lost), ("in calo", falling)):
        for c in codes:
            sc = customer_scope(c)
            out[slots.make_key("cli.vp", period, sc)] = now.get(c, 0.0)
            out[slots.make_key("cli.vp_py", period, sc)] = before.get(c, 0.0)
            if before.get(c, 0) > 0:
                out[slots.make_key("cli.delta_pct", period, sc)] = _pct(now.get(c, 0.0) - before[c], before[c])
            row = _row(c)
            row["change"] = kind
            rows.append(row)
    return section("customer_changes", period, slots_=out, rows=rows, notes=[N_CHANGES_RULE], months=months)


def t_line_by_customer(line: str, period: str, n: int = 10) -> Dict[str, Any]:
    refusal, months = _guard("line_by_customer", period)
    if refusal:
        return refusal
    period = _resolved(period, months)
    name = _SALES.resolve_line(line)
    if not name:
        return section("line_by_customer", period, notes=[N_LINE_UNKNOWN.format(q=line)], complete=False,
                       refused="line_unknown")
    lc = _SALES.line_code[name]
    per = {c: _SALES.revenue_by_line(c, months).get(name, 0.0) for c in _SALES.customers}
    total = sum(per.values())
    top = [c for c, v in sorted(per.items(), key=lambda x: (-x[1], x[0])) if v > 0][:max(1, min(int(n or 10), 40))]
    out: Dict[str, Any] = {}
    rows = [{"line": "c" + lc, "title": name}]
    for c in top:
        lsc = f"{customer_scope(c)}_c{lc}"
        out[slots.make_key("cli.line_vp", period, lsc)] = per[c]
        out[slots.make_key("cli.line_share_pct", period, lsc)] = _pct(per[c], total)
        rows.append(_row(c))
    return section("line_by_customer", period, slots_=out, rows=rows, notes=[N_INVOICED_IS_EARNED], months=months)


def _segment_pcts(months: List[str]) -> Dict[str, Any]:
    year = int(months[-1][:4])
    return {s["key"]: s for s in (_bk.get_book().segment_margin(year, months[-1]).get("segments") or [])}


def _estimate(code: str, months: List[str], seg: Dict[str, Any]) -> Tuple[float, float, float, List[str]]:
    """(revenue, estimated margin, revenue covered by a measured line margin, notes) for one customer."""
    by_line = _SALES.revenue_by_line(code, months)
    v = sum(by_line.values())
    est, covered, notes = 0.0, 0.0, []
    for line, amount in sorted(by_line.items()):
        s = seg.get(_SALES.line_segment.get(line))
        if not s or s.get("pct") is None:
            notes.append(N_ESTIMATE_LINE_UNMEASURED.format(label=line, share=_pct(amount, v) or 0.0))
            continue
        est += amount * float(s["pct"]) / 100.0
        covered += amount
    return v, est, covered, notes


def t_customer_margin_est(period: str, customer: Optional[str] = None, n: int = 10) -> Dict[str, Any]:
    """One customer's MdC stimato; with no customer, the customers ranked by it (the first `n`)."""
    refusal, months = _guard("customer_margin_est", period)
    if refusal:
        return refusal
    if re.fullmatch(r"\d{4}-YTD", period):            # a year to date with no month stops at the horizon, like the P&L
        months = [m for m in months if m not in _bk.beyond_horizon(months)]
        if not months:
            return section("customer_margin_est", period, notes=[N_NO_DATA], complete=False, refused="no_data")
    period = _resolved(period, months)
    beyond = _bk.beyond_horizon(months)              # the line margins stop at the inventory horizon
    if beyond:
        horizon = _bk.inventory_horizon(int(beyond[0][:4]))
        return section("customer_margin_est", period, notes=[_bk.not_adjusted_note(beyond, horizon),
                                                             _bk.offer_note(horizon)],
                       complete=False, refused="not_adjusted", horizon=horizon, offer=_bk.offer_period(horizon))
    seg = _segment_pcts(months)
    if customer:
        refusal, code = _customer("customer_margin_est", period, customer)
        if refusal:
            return refusal
        sc = customer_scope(code)
        v, est, covered, extra = _estimate(code, months, seg)
        out = {slots.make_key("cli.vp", period, sc): v,
               slots.make_key("cli.mdc_est", period, sc): est if covered else None,
               slots.make_key("cli.mdc_est_pct", period, sc): _pct(est, covered) if covered else None}
        return section("customer_margin_est", period, slots_=out, rows=[_row(code)], notes=[N_ESTIMATE] + extra,
                       months=months)
    totals = _SALES.all_revenue(months)
    scored = []
    for code, v in totals.items():
        if v <= 0:
            continue
        v, est, covered, _ = _estimate(code, months, seg)
        if covered:
            scored.append((est, code, v, covered))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out: Dict[str, Any] = {}
    rows = []
    for rank, (est, code, v, covered) in enumerate(scored[:max(1, min(int(n or 10), 40))], start=1):
        sc = customer_scope(code)
        out[slots.make_key("cli.mdc_est_rank", period, sc)] = rank
        out[slots.make_key("cli.mdc_est", period, sc)] = est
        out[slots.make_key("cli.mdc_est_pct", period, sc)] = _pct(est, covered)
        out[slots.make_key("cli.vp", period, sc)] = v
        rows.append(_row(code))
    return section("customer_margin_est", period, slots_=out, rows=rows, notes=[N_ESTIMATE, N_RANK_EST],
                   months=months)


# ---- the tool specs ------------------------------------------------------------------------------
P_PERIOD = {"type": "string", "pattern": r"\d{4}-(0[1-9]|1[0-2])|\d{4}-Q[1-4]|\d{4}-YTD(-(0[1-9]|1[0-2]))?|\d{4}",
            "description": "Mese (YYYY-MM), trimestre (YYYY-Qn), da inizio anno (YYYY-YTD-MM) o anno (YYYY)"}
P_CUSTOMER = {"type": "string", "description": "Codice (C123) o ragione sociale del cliente"}
P_N = {"type": "integer", "description": "Quanti clienti, al massimo 40"}

P_AGAINST = dict(P_PERIOD, description="Periodo di confronto, dello stesso tipo; senza: lo stesso periodo dell'anno prima")
P_DETAIL = {"type": "string", "enum": ["segmento", "linea"], "description": "segmento (default) o linea di prodotto"}

# Anna's tools on the Vendite screen (CONTRACT_AMENDMENT_ANNA §9, revised 6 Dec): seven, eight with hand_over.
SALES_TOOLS = [
    ToolSpec("revenue_by_line", t_revenue_by_line,
             "Ricavi dell'azienda nel periodo per segmento o linea, con le quote e il confronto con un altro periodo.",
             {"period": P_PERIOD, "against": P_AGAINST, "detail": P_DETAIL}, ("period",), ("period", "against")),
    ToolSpec("customer_revenue", t_customer_revenue,
             "Ricavi di un cliente nel periodo, quota sul totale, posizione e confronto con l'anno prima.",
             {"customer": P_CUSTOMER, "period": P_PERIOD}, ("customer", "period"), ("period",)),
    ToolSpec("top_customers", t_top_customers, "I primi clienti per ricavi nel periodo, con quota e concentrazione.",
             {"period": P_PERIOD, "n": P_N}, ("period",), ("period",)),
    ToolSpec("customer_detail", t_customer_detail, "Un cliente per linea di prodotto e mese per mese nel periodo.",
             {"customer": P_CUSTOMER, "period": P_PERIOD}, ("customer", "period"), ("period",)),
    ToolSpec("targets_status", t_targets_status,
             "I clienti target, uno per uno e nel loro insieme: budget, realizzato e scostamento nel periodo.",
             {"period": P_PERIOD}, ("period",), ("period",)),
    ToolSpec("line_by_customer", t_line_by_customer, "I clienti di una linea di prodotto nel periodo, con la quota di ciascuno.",
             {"line": {"type": "string", "description": "Codice (c11) o nome della linea"}, "period": P_PERIOD, "n": P_N},
             ("line", "period"), ("period",)),
    ToolSpec("customer_margin_est", t_customer_margin_est,
             "MdC stimato dal mix di linee acquistato, di un cliente o, senza cliente, la classifica: una stima.",
             {"period": P_PERIOD, "customer": P_CUSTOMER, "n": P_N}, ("period",), ("period",)),
]

# Built and tested, not in the tool set: budget by customer is for later, and new or lost customers are not a
# tool of their own (the product owner, 6 Dec: a customer with no sales in a month is a zero in its figures).
SALES_TOOLS_LATER = [
    ToolSpec("customer_budget", t_customer_budget, "Ricavi di un cliente contro il suo budget nel periodo.",
             {"customer": P_CUSTOMER, "period": P_PERIOD}, ("customer", "period"), ("period",)),
    ToolSpec("customer_changes", t_customer_changes, "Clienti nuovi, persi e in calo rispetto allo stesso periodo dell'anno prima.",
             {"period": P_PERIOD}, ("period",), ("period",)),
]
