# SPDX-License-Identifier: Apache-2.0
"""
slots.py — slot keys and the measure registry (CONTRACT.md, section 2).

Under the contract the model never writes a figure: it writes the NAME of a figure, a key, and the
code prints the figure with its label. This module is the grammar of those names and the one table
that says what each measure is: its label, its unit, its basis, its level and its concept.

    key      := measure "@" period [ "#" scope ]
    measure  := family "." name [ "." delta ]     pnl.vp   seg.mdc_pct   pnl.vp.delta_eur
    period   := YYYY-MM | YYYY-Qn | YYYY | YYYY-YTD[-MM]      (a delta: period "~" period)
    scope    := a segment key | a centro code | a register | a source | a row id

Pure: imports nothing from the v2.x application.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

UNITS = ("eur", "pct", "pp", "count")
BASES = ("competenza", "fatturato", "n/a")
LEVELS = ("company", "segment", "centro", "customer")

MONTHS_SHORT_IT = ("gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic")
MONTHS_IT = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto",
             "settembre", "ottobre", "novembre", "dicembre")


class InvalidKey(ValueError):
    """A key that does not parse is not a key."""


@dataclass(frozen=True)
class Measure:
    name: str                       # "pnl.vp"
    label_it: str
    label_en: str
    unit: str
    basis: str
    level: str
    concept: str                    # what the measure check compares with the question (section 7)
    scope: str = "none"             # none | segment | centro | register | source | row | hypothesis | customer | customer_line
    scope_optional: bool = False
    part_of: Optional[str] = None   # the measure this one is a part of: what `share` may divide by
    capability: str = "base"


def _m(name, label_it, label_en, unit, concept, basis="competenza", level="company", **kw) -> Measure:
    return Measure(name=name, label_it=label_it, label_en=label_en, unit=unit, basis=basis,
                   level=level, concept=concept, **kw)


# The measure registry: first release, BASE module (CONTRACT.md section 2). One table.
_MEASURES = [
    _m("pnl.vp", "Valore della produzione", "Value of production", "eur", "revenue_earned"),
    _m("pnl.ricavi_a1", "Ricavi (A1)", "Revenue (A1)", "eur", "revenue_earned", part_of="pnl.vp"),
    _m("pnl.var_rimanenze", "Variazione delle rimanenze", "Change in inventories", "eur", "inventory",
       part_of="pnl.vp"),
    _m("pnl.cd", "Costi diretti", "Direct costs", "eur", "cost"),
    _m("pnl.mdc", "Margine di contribuzione", "Contribution margin", "eur", "margin"),
    _m("pnl.mdc_pct", "Margine di contribuzione %", "Contribution margin %", "pct", "margin"),
    _m("pnl.cii", "Costi industriali indiretti", "Indirect industrial costs", "eur", "cost"),
    _m("pnl.mil", "Margine industriale lordo", "Gross industrial margin", "eur", "margin"),
    _m("pnl.gc", "Costi commerciali", "Selling costs", "eur", "cost"),
    _m("pnl.gam", "Costi amministrativi", "Administrative costs", "eur", "cost"),
    _m("pnl.ebit", "EBIT", "EBIT", "eur", "result"),
    _m("pnl.ebit_pct", "EBIT %", "EBIT %", "pct", "result"),
    _m("pnl.ebitda", "EBITDA", "EBITDA", "eur", "result"),
    _m("pnl.dep", "Ammortamenti", "Depreciation and amortisation", "eur", "cost"),
    # per line: cumulative from January, by the engine's own rule (CONTRACT.md section 14, F2)
    _m("seg.vp", "Ricavi della linea", "Revenue of the line", "eur", "revenue_earned",
       level="segment", scope="segment", part_of="pnl.ricavi_a1"),
    _m("seg.vp_share_pct", "Quota dei ricavi", "Share of revenue", "pct", "revenue_earned",
       level="segment", scope="segment"),
    _m("seg.cd", "Costi diretti della linea", "Direct costs of the line", "eur", "cost",
       level="segment", scope="segment"),
    _m("seg.mdc", "Margine di contribuzione della linea", "Contribution margin of the line", "eur",
       "margin", level="segment", scope="segment"),
    _m("seg.mdc_pct", "Margine di contribuzione % della linea", "Contribution margin % of the line",
       "pct", "margin", level="segment", scope="segment"),
    _m("seg.mdc_share_pct", "Quota del margine", "Share of margin", "pct", "margin",
       level="segment", scope="segment"),
    # per centro: revenue only
    _m("centro.vp", "Ricavi del centro", "Revenue of the centro", "eur", "revenue_earned",
       level="centro", scope="centro", part_of="pnl.ricavi_a1"),
    _m("centro.share_pct", "Quota dei ricavi del centro", "Share of revenue of the centro", "pct",
       "revenue_earned", level="centro", scope="centro"),
    # invoiced, from the registers: never called VP
    _m("fatt.emesse", "Fatturato emesso", "Invoices issued", "eur", "revenue_invoiced", basis="fatturato"),
    _m("fatt.ricevute", "Fatture ricevute", "Invoices received", "eur", "cost", basis="fatturato"),
    # what left EBIT, by bucket
    _m("out.capex", "Investimenti", "Capital expenditure", "eur", "out_of_ebit", basis="fatturato"),
    _m("out.ric_plur", "Ricavi pluriennali", "Deferred revenue", "eur", "out_of_ebit", basis="fatturato"),
    _m("out.altri", "Altri costi - no EBIT", "Other costs - not in EBIT", "eur", "out_of_ebit",
       basis="fatturato"),
    _m("out.altri_ric", "Altri ricavi - no EBIT", "Other income - not in EBIT", "eur", "out_of_ebit",
       basis="fatturato"),
    # the review
    _m("count.rows_total", "Righe da rivedere", "Rows to review", "count", "progress", basis="n/a",
       scope="register", scope_optional=True),
    _m("count.decided", "Righe decise", "Rows decided", "count", "progress", basis="n/a",
       scope="register", scope_optional=True),
    _m("count.pending", "Righe in sospeso", "Rows pending", "count", "progress", basis="n/a",
       scope="register", scope_optional=True),
    _m("count.excluded_not_reviewed", "Righe escluse dalla revisione", "Rows excluded from review",
       "count", "progress", basis="n/a", scope="register", scope_optional=True),
    _m("count.rules_learned", "Regole apprese", "Rules learned", "count", "progress", basis="n/a",
       scope="register", scope_optional=True),
    _m("count.decided_after_commit", "Decisioni dopo l'ultima conferma", "Decisions after the last commit",
       "count", "progress", basis="n/a"),
    # how the classifier treated the rows: four bands that add up to the rows ingested
    _m("count.class_exact", "Righe con regola esatta", "Rows with an exact rule", "count", "progress",
       basis="n/a", scope="register", scope_optional=True),
    _m("count.class_high", "Righe con proposta ad alta confidenza", "Rows with a high-confidence proposal",
       "count", "progress", basis="n/a", scope="register", scope_optional=True),
    _m("count.class_low", "Righe con proposta a bassa confidenza", "Rows with a low-confidence proposal",
       "count", "progress", basis="n/a", scope="register", scope_optional=True),
    _m("count.class_none", "Righe senza proposta", "Rows with no proposal", "count", "progress",
       basis="n/a", scope="register", scope_optional=True),
    # provenance: every additive measure, by source
    _m("contrib.ricavi", "Ricavi, contributo della fonte", "Revenue, by source", "eur",
       "revenue_earned", scope="source"),
    _m("contrib.var_rimanenze", "Variazione delle rimanenze, contributo della fonte",
       "Change in inventories, by source", "eur", "inventory", scope="source"),
    _m("contrib.cd", "Costi diretti, contributo della fonte", "Direct costs, by source", "eur", "cost",
       scope="source"),
    _m("contrib.cii", "Costi industriali indiretti, contributo della fonte",
       "Indirect industrial costs, by source", "eur", "cost", scope="source"),
    _m("contrib.gc", "Costi commerciali, contributo della fonte", "Selling costs, by source", "eur",
       "cost", scope="source"),
    _m("contrib.gam", "Costi amministrativi, contributo della fonte", "Administrative costs, by source",
       "eur", "cost", scope="source"),
    # break-even: the hypothesis is the scope, and it is in the label
    # MONTHLY: the VP a month needs for EBIT = 0 (overheads at their monthly run-rate over the margin). The
    # label says so: found by the UX session on 6 Dec 2026 beside a nine-month VP.
    _m("be.revenue_break_even", "Ricavi mensili di pareggio", "Monthly break-even revenue", "eur", "break_even",
       scope="hypothesis"),
    # a row of client data: its amount is a slot, its text is not
    _m("row.amount", "Importo della riga", "Amount of the row", "eur", "progress", basis="fatturato",
       scope="row"),
]


# The SALES module (capability "sales"; ACME_BETA, docs/hackathon/ACME_BETA_DESIGN_20261206.md): Anna's figures.
# A tenant without the sales side never sees these measures. The customer is the scope (cust101); a customer's
# line is `cust101_c11`. The margin per customer is an ESTIMATE and a measure of its own, never `seg.mdc`.
def _s(name, label_it, label_en, unit, concept, level="customer", **kw) -> Measure:
    return Measure(name=name, label_it=label_it, label_en=label_en, unit=unit, basis="competenza", level=level,
                   concept=concept, capability="sales", **kw)


_MEASURES += [
    _s("cli.vp", "Ricavi del cliente", "Revenue of the customer", "eur", "revenue_earned", scope="customer"),
    _s("cli.share_pct", "Quota del cliente sui ricavi", "Customer's share of revenue", "pct", "revenue_earned",
       scope="customer"),
    _s("cli.rank", "Posizione del cliente per ricavi", "Customer's rank by revenue", "count", "revenue_earned",
       scope="customer"),
    _s("cli.vp_py", "Ricavi del cliente, anno precedente", "Revenue of the customer, prior year", "eur",
       "revenue_earned", scope="customer"),
    _s("cli.delta_pct", "Variazione dei ricavi del cliente sull'anno precedente", "Change on the prior year", "pct",
       "revenue_earned", scope="customer"),
    _s("cli.line_vp", "Ricavi del cliente sulla linea", "Revenue of the customer on the line", "eur",
       "revenue_earned", scope="customer_line"),
    _s("cli.line_share_pct", "Quota del cliente sulla linea", "Customer's share of the line", "pct",
       "revenue_earned", scope="customer_line"),
    _s("cli.budget", "Budget del cliente", "Budget of the customer", "eur", "sales_budget", scope="customer"),
    _s("cli.gap", "Scostamento dal budget del cliente", "Gap to the customer's budget", "eur", "sales_budget",
       scope="customer"),
    _s("cli.gap_pct", "Scostamento % dal budget del cliente", "Gap to budget %", "pct", "sales_budget",
       scope="customer"),
    _s("cli.mdc_est", "MdC stimato", "Estimated contribution margin", "eur", "customer_margin", scope="customer"),
    _s("cli.mdc_est_pct", "MdC stimato %", "Estimated contribution margin %", "pct", "customer_margin",
       scope="customer"),
    _s("cli.mdc_est_rank", "Posizione del cliente per MdC stimato", "Customer's rank by estimated margin", "count",
       "customer_margin", scope="customer"),
    _s("tgt.year_budget", "Obiettivo annuo del target", "Target's annual objective", "eur", "sales_target",
       scope="customer"),
    _s("tgt.budget", "Budget del target nel periodo", "Target's budget for the period", "eur", "sales_target",
       scope="customer"),
    _s("tgt.actual", "Realizzato del target", "Target's actual", "eur", "sales_target", scope="customer"),
    _s("tgt.gap", "Scostamento del target", "Target's gap", "eur", "sales_target", scope="customer"),
    _s("tgt.gap_pct", "Scostamento % del target", "Target's gap %", "pct", "sales_target", scope="customer"),
    _s("tgt.count_ahead", "Target avanti sul piano", "Targets ahead of plan", "count", "sales_target", "company"),
    _s("tgt.count_behind", "Target indietro sul piano", "Targets behind plan", "count", "sales_target", "company"),
    _s("tgt.count_none", "Target senza fatture", "Targets with no invoice", "count", "sales_target", "company"),
    # how many targets there are, so "su 5 clienti target" has a slot to cite (8 Dec 2026, the five-model reading)
    _s("tgt.count_total", "Clienti target", "Target customers", "count", "sales_target", "company"),
    # the target group as a whole, against its budget (the product owner's question, 6 Dec)
    _s("tgt.group_actual", "Realizzato dei clienti target", "Target group's actual", "eur", "sales_target", "company"),
    _s("tgt.group_budget", "Budget dei clienti target nel periodo", "Target group's budget for the period", "eur",
       "sales_target", "company"),
    _s("tgt.group_gap", "Scostamento dei clienti target", "Target group's gap", "eur", "sales_target", "company"),
    _s("tgt.group_gap_pct", "Scostamento % dei clienti target", "Target group's gap %", "pct", "sales_target",
       "company"),
    _s("conc.top5_pct", "Quota dei primi 5 clienti", "Share of the top 5 customers", "pct", "revenue_earned",
       "company"),
    _s("conc.top10_pct", "Quota dei primi 10 clienti", "Share of the top 10 customers", "pct", "revenue_earned",
       "company"),
    _s("conc.count_active", "Clienti attivi", "Active customers", "count", "sales_customers", "company"),
    _s("conc.count_new", "Clienti nuovi", "New customers", "count", "sales_customers", "company"),
    _s("conc.count_lost", "Clienti persi", "Lost customers", "count", "sales_customers", "company"),
    _s("conc.count_falling", "Clienti in calo", "Falling customers", "count", "sales_customers", "company"),
]
REGISTRY: Dict[str, Measure] = {m.name: m for m in _MEASURES}

DELTAS = {"delta_eur": "eur", "delta_pct": "pct", "delta_pp": "pp"}
HYPOTHESES = {"cumulative": "al margine cumulato dell'anno", "last": "al margine dell'ultimo periodo"}
REGISTERS = ("ricevute", "emesse")

_SCOPE_RE = {
    "segment": re.compile(r"^_[A-Z0-9_]+$"),
    "centro": re.compile(r"^c\d+$"),
    "register": re.compile(r"^(?:ricevute|emesse)$"),
    "source": re.compile(r"^[a-z][a-z0-9_]*$"),
    "row": re.compile(r"^t\d+$"),
    "hypothesis": re.compile(r"^(?:cumulative|last)$"),
    "customer": re.compile(r"^cust\d+$"),
    "customer_line": re.compile(r"^cust\d+_c\d+$"),
}
_MEASURE_RE = re.compile(r"^[a-z]+\.[a-z0-9_]+(?:\.[a-z_]+)?$")
_PERIOD_RE = re.compile(r"^(\d{4})(?:-(?:(0[1-9]|1[0-2])|Q([1-4])|(YTD)(?:-(0[1-9]|1[0-2]))?))?$")


def is_period(text: str) -> bool:
    return bool(_PERIOD_RE.match(text or ""))


def period_kind(period: str) -> str:
    """month | quarter | year | ytd."""
    m = _PERIOD_RE.match(period or "")
    if not m:
        raise InvalidKey(f"periodo non valido: {period!r}")
    if m.group(2):
        return "month"
    if m.group(3):
        return "quarter"
    if m.group(4):
        return "ytd"
    return "year"


def period_label(period: str) -> str:
    """The period as it is printed on a chip: 'mar 2026', 'Q2 2026', '2026', 'gen-lug 2026'."""
    m = _PERIOD_RE.match(period or "")
    if not m:
        raise InvalidKey(f"periodo non valido: {period!r}")
    year = m.group(1)
    if m.group(2):
        return f"{MONTHS_SHORT_IT[int(m.group(2)) - 1]} {year}"
    if m.group(3):
        return f"Q{m.group(3)} {year}"
    if m.group(4):
        if m.group(5) == "01":
            return f"gen {year}"
        if m.group(5):
            return f"gen–{MONTHS_SHORT_IT[int(m.group(5)) - 1]} {year}"
        return f"da inizio {year}"
    return year


def period_name(period: str) -> str:
    """The period in full words, for a sentence: 'agosto 2026', 'secondo trimestre 2026'."""
    kind, year = period_kind(period), period[:4]
    if kind == "month":
        return f"{MONTHS_IT[int(period[5:7]) - 1]} {year}"
    if kind == "quarter":
        return f"{('primo', 'secondo', 'terzo', 'quarto')[int(period[-1]) - 1]} trimestre {year}"
    if kind == "ytd":
        if len(period) > 8:
            return f"gennaio–{MONTHS_IT[int(period[-2:]) - 1]} {year}"
        return f"l'anno {year} da inizio anno"
    return f"l'anno {year}"


@dataclass(frozen=True)
class SlotKey:
    raw: str
    measure: Measure
    period: str
    scope: Optional[str] = None
    delta: Optional[str] = None          # None | delta_eur | delta_pct | delta_pp
    compare_to: Optional[str] = None     # the period a delta is measured against

    @property
    def unit(self) -> str:
        return DELTAS[self.delta] if self.delta else self.measure.unit

    @property
    def basis(self) -> str:
        return self.measure.basis

    @property
    def concept(self) -> str:
        return self.measure.concept

    @property
    def label(self) -> str:
        """The registry's label, with the delta sign and the scope where the scope is not a name."""
        base = self.measure.label_it
        if self.measure.scope == "hypothesis" and self.scope:
            base = f"{base} ({HYPOTHESES[self.scope]})"
        elif self.measure.scope == "register" and self.scope:
            base = f"{base} ({self.scope})"
        elif self.measure.scope == "source" and self.scope:
            base = f"{base} ({self.scope})"
        return f"Δ {base}" if self.delta else base

    @property
    def period_text(self) -> str:
        if self.compare_to:
            return f"{period_label(self.period)} su {period_label(self.compare_to)}"
        return period_label(self.period)


def parse_key(raw: str) -> SlotKey:
    """Parse a key or raise `InvalidKey`. Nothing is repaired by guessing."""
    if not isinstance(raw, str) or not raw or raw != raw.strip() or " " in raw:
        raise InvalidKey(f"chiave non valida: {raw!r}")
    try:
        raw.encode("ascii")
    except UnicodeEncodeError:
        raise InvalidKey(f"chiave non ASCII: {raw!r}") from None
    if raw.count("@") != 1:
        raise InvalidKey(f"manca il periodo (misura@periodo): {raw!r}")
    name, rest = raw.split("@")
    period, _, scope = rest.partition("#")
    if "#" in rest and not scope:
        raise InvalidKey(f"ambito vuoto: {raw!r}")
    if not _MEASURE_RE.match(name):
        raise InvalidKey(f"misura non valida: {name!r}")
    delta = None
    parts = name.split(".")
    if len(parts) == 3:
        delta = parts[2]
        if delta not in DELTAS:
            raise InvalidKey(f"suffisso non previsto: {delta!r}")
        name = ".".join(parts[:2])
    measure = REGISTRY.get(name)
    if measure is None:
        raise InvalidKey(f"misura sconosciuta: {name!r}")
    compare_to = None
    if "~" in period:
        if not delta:
            raise InvalidKey(f"due periodi senza una misura di variazione: {raw!r}")
        period, _, compare_to = period.partition("~")
        if not is_period(compare_to):
            raise InvalidKey(f"periodo non valido: {compare_to!r}")
    elif delta:
        raise InvalidKey(f"una variazione vuole due periodi (periodo~periodo): {raw!r}")
    if not is_period(period):
        raise InvalidKey(f"periodo non valido: {period!r}")
    if delta:
        if DELTAS[delta] == "pp" and measure.unit != "pct":
            raise InvalidKey(f"{delta} si applica solo a una percentuale: {raw!r}")
        if DELTAS[delta] != "pp" and measure.unit == "pct":
            raise InvalidKey(f"la variazione di una percentuale è in punti (delta_pp): {raw!r}")
    if measure.scope == "none":
        if scope:
            raise InvalidKey(f"{name} non ha un ambito: {raw!r}")
    else:
        if not scope:
            if not measure.scope_optional:
                raise InvalidKey(f"{name} vuole un ambito ({measure.scope}): {raw!r}")
        elif not _SCOPE_RE[measure.scope].match(scope):
            raise InvalidKey(f"ambito non valido per {name} ({measure.scope}): {scope!r}")
    return SlotKey(raw=raw, measure=measure, period=period, scope=scope or None, delta=delta,
                   compare_to=compare_to)


def make_key(measure: str, period: str, scope: Optional[str] = None, delta: Optional[str] = None,
             compare_to: Optional[str] = None) -> str:
    """Build a key and prove it parses: a tool cannot emit a key the renderer would refuse."""
    raw = measure + (f".{delta}" if delta else "") + "@" + period
    if compare_to:
        raw += "~" + compare_to
    if scope:
        raw += "#" + scope
    return parse_key(raw).raw


def is_part_of(part: SlotKey, whole: SlotKey) -> bool:
    """`part` is a part of `whole` by the registry, directly or through one more step."""
    seen, name = set(), part.measure.part_of
    while name and name not in seen:
        if name == whole.measure.name:
            return True
        seen.add(name)
        name = REGISTRY[name].part_of
    return False


def measure_names() -> Tuple[str, ...]:
    return tuple(REGISTRY)
