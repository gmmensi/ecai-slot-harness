# SPDX-License-Identifier: Apache-2.0
"""
sections.py — a company's books, read as sections with slots (CONTRACT.md, sections 3 and 9).

It reads the books only through a `book.Book` (the period P&L, the quarter and year-to-date folds,
the margin per line, completeness, decision progress, ...) and imports no backend: the private
repository's Book is the v2.x engine (`engine_book`), the public one's is synthetic. Every figure is
the Book's; nothing is re-measured. What this layer adds is the KEY of each figure and the rule that
a non-measurement is `null`:

    a period with nothing loaded          every slot null, and a note
    a month with no depreciation loaded   pnl.dep and pnl.ebitda null (EBITDA would equal EBIT only
                                          because nothing was loaded)
    a rate over a zero base               null
    a line with no cost ledger            seg.cd, seg.mdc, seg.mdc_pct ABSENT, and a note

Notes are written here, in Italian, from a closed list. The model may quote a note.
"""
from __future__ import annotations

import re

from typing import Any, Dict, List, Optional, Tuple

from . import book as _bk
from . import guide as _guide
from . import periods as _periods
from . import personas as _personas
from . import slots
from .book import ClientConfigNotFound  # noqa: F401  (re-exported: callers catch it from here)
from .toolbox import ToolSpec, Toolbox, month_open_section, section


def _b() -> _bk.Book:
    return _bk.get_book()


# ---- the closed list of notes ---------------------------------------------------------------
N_NO_DATA = "Nessun dato caricato per questo periodo: i valori sono non misurati, non zeri."
N_INCOMPLETE = "Periodo non completo: margini e risultato sono provvisori finché mancano le fonti indicate."
N_NO_DEP = "Ammortamenti non caricati: EBITDA e ammortamenti non sono misurati."
N_ADJUSTMENT = ("Il periodo contiene la rettifica delle rimanenze: il margine di un solo mese con la rettifica "
                "non è una lettura mensile, si legge sul trimestre o da inizio anno.")
N_PURCHASE_BASIS = ("Nessuna rettifica delle rimanenze nel periodo: il margine è su base acquisti.")
N_PARTIAL_QUARTER = "Trimestre parziale: {n} mesi su 3 caricati."
N_SEG_CUMULATIVE = ("Il margine per linea si legge cumulato da gennaio, mai per un mese solo: un mese di acquisti "
                    "contro ricavi per competenza non è un margine mensile.")
N_SEG_NOT_MEASURED = "Linea {label}: costo diretto non misurato (nessun mastrino costi per la linea); il margine non si calcola."
N_UNATTRIBUTED = "Una parte dei ricavi o dei costi non è attribuita a nessuna linea."
N_SHARE_NOT_SIGNIFICANT = ("Quota del margine non significativa: almeno una linea ha margine negativo, "
                           "o il margine totale non è positivo.")
N_LEGACY = ("Il periodo contiene una riga di provenienza sconosciuta (legacy): una fonte indicata come mancante "
            "potrebbe già esserci dentro. Non ricaricare senza verificare.")
N_EMESSE = ("Base per competenza: le righe del registro emesse non si revisionano e sono escluse dal conteggio.")
N_YTD_RANGE = "Da gennaio {a} {month} {year}."
N_YTD_GAP = "Mesi caricati ma non completi, esclusi dal progressivo: {months}."
N_YTD_HORIZON = ("Mesi chiusi ma senza rettifica delle rimanenze, esclusi dal progressivo del margine: {months}.")
N_BE_NOT_COMPUTABLE = "Pareggio non calcolabile: il margine del periodo non è positivo."
N_BE_QUARTER = "La seconda lettura usa il margine del trimestre, perché l'ultimo mese contiene la rettifica delle rimanenze."
N_PROPOSAL = ("Proposta del classificatore a regole: la decisione spetta all'operatore, con i controlli della pagina.")
N_NO_RULE = "Nessuna regola corrisponde: nessuna proposta."
N_RULES_GLOBAL = "Le regole apprese valgono per tutti i periodi, non per il solo mese."
N_NO_RULES = "Nessuna regola appresa corrisponde."
N_IN_LEDGERS = ("Fornitore presente nei mastrini dei costi diretti: la proposta è COSTI DIRETTI e l'importo lo "
                "decide il mastrino, non la fattura.")
N_NOT_IN_LEDGERS = "Fornitore non presente nei mastrini dei costi diretti dell'anno."
N_TWO_SEGMENTS = "Il fornitore compare in più di una linea: la linea non è univoca."
N_CENTRO_REVENUE_ONLY = "Per centro si misurano solo i ricavi, cumulati da gennaio: costi e margine non si misurano per centro."
N_CENTRO_NO_CODE = "Centro senza codice in configurazione: il suo importo non è citabile ({centro})."
N_CENTRO_REVIEW = "Una parte dei ricavi per centro è ancora da attribuire."
N_FATTURATO = ("Fatturato dai registri IVA: imponibile delle fatture, al netto delle note di credito. Non è il "
               "valore della produzione e non si confronta con esso.")
N_FATTURATO_NON_OP = "Il fatturato comprende voci fuori dall'EBIT."
N_ALL_DONE = "Tutti i passi del mese sono completi."
N_NOT_REGISTERED = "Il file caricato e chi lo ha caricato non sono registrati dal motore: non disponibili."
N_EXPLAIN_SCOPE = ("La provenienza è disponibile per le misure del conto economico di un mese; per questa chiave "
                   "non è disponibile.")
FORMULAS = {
    "pnl.vp": "Valore della produzione = ricavi (A1) + variazione delle rimanenze.",
    "pnl.cd": "Costi diretti = costi diretti delle fonti, più la rettifica delle rimanenze dal lato dei costi.",
    "pnl.mdc": "Margine di contribuzione = valore della produzione − costi diretti.",
    "pnl.mdc_pct": "Margine di contribuzione % = margine di contribuzione / valore della produzione.",
    "pnl.mil": "Margine industriale lordo = margine di contribuzione − costi industriali indiretti.",
    "pnl.ebit": "EBIT = margine industriale lordo − costi commerciali − costi amministrativi.",
    "pnl.ebit_pct": "EBIT % = EBIT / valore della produzione.",
    "pnl.ebitda": "EBITDA = EBIT + ammortamenti.",
}
STATUS_DONE, STATUS_TODO, STATUS_OPTIONAL, STATUS_RECONFIRM, STATUS_NOT_REQUIRED = (
    "fatto", "da fare", "facoltativo", "da riconfermare", "non richiesto")

MONTH_RE = r"\d{4}-(0[1-9]|1[0-2])"
P_MONTH = {"type": "string", "pattern": MONTH_RE, "description": "Mese, formato YYYY-MM"}
P_QUARTER = {"type": "string", "pattern": r"\d{4}-Q[1-4]", "description": "Trimestre, formato YYYY-Qn"}
P_YTD = {"type": "string", "pattern": r"\d{4}-YTD(-(0[1-9]|1[0-2]))?",
         "description": "Da inizio anno: YYYY-YTD (fino all'ultimo mese chiuso) o YYYY-YTD-MM"}
P_MONTH_OR_QUARTER = {"type": "string", "pattern": MONTH_RE + r"|\d{4}-Q[1-4]",
                      "description": "Mese (YYYY-MM) o trimestre (YYYY-Qn)"}

PNL_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("pnl.vp", "vp"), ("pnl.ricavi_a1", "revenue_actual"), ("pnl.cd", "direct_cost"), ("pnl.mdc", "mdc"),
    ("pnl.cii", "cii"), ("pnl.mil", "mil"), ("pnl.gc", "gc"), ("pnl.gam", "gam"), ("pnl.ebit", "ebit"))


def source_name(source: str) -> str:
    """The display name of a feed, as the pages show it."""
    return _b().source_label(source) or source


def client_config_found() -> bool:
    return _b().config_found()


def require_client_config() -> None:
    """
    The Book refuses to answer when its configuration is not where it reads it from (the v2.x
    engine reads the client's YAMLs from the working directory and falls back to defaults in
    silence: K9). Anything that runs a Book for a real answer calls this first.
    """
    _b().require_config()


def engine_categories() -> List[Tuple[str, str]]:
    """The book's categories, with their labels: the prompt's category line is built from here."""
    return list(_b().categories())


def build_state(period_key: str, screen: str = "other", client: Optional[str] = None,
                strict: bool = True) -> Dict[str, Any]:
    """
    The state the loop re-injects at every turn: identity, not figures. `strict` refuses to build
    it when the client's configuration is not in the working directory.
    """
    if strict:
        require_client_config()
    state: Dict[str, Any] = {"period_key": period_key, "fiscal_year": int(period_key[:4]), "screen": screen}
    try:                                                   # D7 (the product owner, 6 Dec 2026): an open month gives no figure
        state["period_closed"] = _bk.month_status(period_key) == _bk.MONTH_CLOSED
        state["last_closed"] = None if state["period_closed"] else _bk.last_closed_month(period_key)
    except Exception:  # noqa: BLE001
        state["period_closed"], state["last_closed"] = True, None
    try:                                                   # the margin horizon (the product owner, 6 Dec 2026)
        state["margin_horizon"] = _bk.inventory_horizon(int(period_key[:4]))
    except Exception:  # noqa: BLE001
        state["margin_horizon"] = None
    # Periods a question that names none of its own may use besides the screen's: the last closed month
    # when the screen's is open, and the margin horizon when it is earlier than the month the figures run to.
    # the product owner, 6 Dec 2026: a question that names no period is answered on the YEAR TO DATE, to the last closed month for
    # the top line (Anna) and to the last adjusted month for the P&L (Lorenzo); "del mese" / "questo mese" on the last
    # closed month when the screen's month is not closed.
    revenue_upto = period_key if state["period_closed"] else state["last_closed"]
    margin_upto = revenue_upto
    if revenue_upto and state["margin_horizon"] and state["margin_horizon"][:4] == revenue_upto[:4] \
            and state["margin_horizon"] < revenue_upto:
        margin_upto = state["margin_horizon"]
    ytd = lambda p: f"{p[:4]}-YTD-{p[5:7]}"  # noqa: E731
    state["ytd_default"] = {"revenue": ytd(revenue_upto) if revenue_upto else None,
                            "margin": ytd(margin_upto) if margin_upto else None}
    fallback: List[str] = []
    for p in (state["ytd_default"]["revenue"], state["ytd_default"]["margin"],
              f"{(revenue_upto or period_key)[:4]}-YTD" if revenue_upto else None,
              state["last_closed"], margin_upto if margin_upto != revenue_upto else None):
        if p and p not in fallback:
            fallback.append(p)
    state["fallback_periods"] = fallback
    try:
        basis = _b().revenue_basis()
        state["revenue_basis"] = {"accrual": "competenza", "invoiced": "fatturato"}.get(basis, str(basis))
    except Exception:  # noqa: BLE001
        state["revenue_basis"] = "sconosciuta"
    try:
        state["segments"] = [(s["key"], s["label"]) for s in _b().segments()]
    except Exception:  # noqa: BLE001
        state["segments"] = []
    state["categories"] = engine_categories()
    # The product lines of a tenant with the sales module, for Anna (6 Dec 2026: she knew the five segments and not
    # the eleven lines, and declined "Acc. Perni e assi" as unknown). Codes as the scopes of centro.vp: c11, c24.
    try:
        from . import sales as _sales
        sb = _sales.get_sales_book()
        state["product_lines"] = [("c" + l["code"], l["name"]) for l in sb.lines] if sb is not None else []
    except Exception:  # noqa: BLE001
        state["product_lines"] = []
    if client is None:
        try:
            client = _b().client_name()
        except Exception:  # noqa: BLE001
            client = None
    state["client"] = client
    return state


# --------------------------------------------------------------------------------------------
# An open month gives no figure (the product owner, 6 Dec 2026, D7, applied to Lorenzo the same day): "il mese non
# è ancora chiuso, pertanto non si possono dare indicazioni". A period with any month loaded and not
# closed, or not started in a year that has data, returns no slot. A year before the first one loaded
# is not open: its figures are not measured, as before. Nicola's close tools (completeness, checklist,
# next step, contributions, the decisions) are not guarded: he helps to close the month.
# --------------------------------------------------------------------------------------------
def period_months(period: str) -> List[str]:
    """The months a period covers. `YYYY-YTD` alone covers none here: it already stops at the last closed month."""
    kind, y = slots.period_kind(period), int(period[:4])
    if kind == "month":
        return [period]
    if kind == "quarter":
        q = int(period[-1])
        return [f"{y}-{k:02d}" for k in range(3 * q - 2, 3 * q + 1)]
    if kind == "ytd":
        return [f"{y}-{k:02d}" for k in range(1, int(period[-2:]) + 1)] if len(period) > 8 else []
    return [f"{y}-{k:02d}" for k in range(1, 13)]


def _open_refusal(name: str, period: str, *periods: str, **extra: Any) -> Optional[Dict[str, Any]]:
    months: List[str] = []
    for p in periods or (period,):
        months += [m for m in period_months(p) if m not in months]
    open_ = _bk.open_months(months)
    return month_open_section(name, period, open_, len(months), **extra) if open_ else None


def _horizon_refusal(name: str, period: str, *periods: str, **extra: Any) -> Optional[Dict[str, Any]]:
    """The margin horizon (the product owner, 6 Dec): a P&L period running past the last month with an inventory
    adjustment gives no figure, the months named and the horizon offered."""
    months: List[str] = []
    for p in periods or (period,):
        months += [m for m in period_months(p) if m not in months]
    beyond = _bk.beyond_horizon(months)
    if not beyond:
        return None
    horizon = _bk.inventory_horizon(int(beyond[0][:4]))
    return section(name, period, notes=[_bk.not_adjusted_note(beyond, horizon), _bk.offer_note(horizon)],
                   complete=False, refused="not_adjusted", horizon=horizon, offer=_bk.offer_period(horizon), **extra)


def _pnl_refusal(name: str, period: str, *periods: str, **extra: Any) -> Optional[Dict[str, Any]]:
    """An open month first (D7), then the margin horizon."""
    return _open_refusal(name, period, *periods, **extra) or _horizon_refusal(name, period, *periods, **extra)


def _last_closed_in_year(year: int) -> Optional[str]:
    p = _bk.last_closed_month(f"{year}-12")
    return p if p and int(p[:4]) == year else None


# --------------------------------------------------------------------------------------------
# The P&L of a period, as slots
# --------------------------------------------------------------------------------------------
def _pnl_slots(d: Dict[str, Any], period: str) -> Dict[str, Any]:
    """`d` is the engine's P&L of a month, or the fold of a quarter or of the year: same fields."""
    k = lambda name: slots.make_key(name, period)  # noqa: E731
    if not d.get("has_data", True):
        out = {k(name): None for name, _ in PNL_FIELDS}
        for name in ("pnl.var_rimanenze", "pnl.mdc_pct", "pnl.ebit_pct", "pnl.ebitda", "pnl.dep"):
            out[k(name)] = None
        return out
    out = {k(name): d.get(field) for name, field in PNL_FIELDS}
    vp = float(d.get("vp") or 0.0)
    adjusted = bool(d.get("vp_adjustment") or d.get("cost_adjustment"))
    out[k("pnl.var_rimanenze")] = d.get("vp_adjustment") if adjusted else None
    out[k("pnl.mdc_pct")] = d.get("mdc_pct") if vp else None
    out[k("pnl.ebit_pct")] = d.get("ebit_pct") if vp else None
    has_dep = bool(d.get("has_depreciation"))
    out[k("pnl.dep")] = d.get("depreciation") if has_dep else None
    out[k("pnl.ebitda")] = d.get("ebitda") if has_dep else None
    return out


def _pnl_notes(d: Dict[str, Any], monthly: bool) -> List[str]:
    if not d.get("has_data", True):
        return [N_NO_DATA]
    notes = []
    if not d.get("complete", True):
        notes.append(N_INCOMPLETE)
    if not d.get("has_depreciation"):
        notes.append(N_NO_DEP)
    adjusted = bool(d.get("vp_adjustment") or d.get("cost_adjustment"))
    if adjusted and monthly:
        notes.append(N_ADJUSTMENT)
    if not adjusted:
        notes.append(N_PURCHASE_BASIS)
    return notes


def _missing(d: Dict[str, Any]) -> List[str]:
    return [source_name(s) for s in d.get("missing_required") or []]


def t_pnl_month(period: str) -> Dict[str, Any]:
    refusal = _pnl_refusal("pnl_month", period)
    if refusal:
        return refusal
    d = _b().period_pnl(period)
    return section("pnl_month", period, slots_=_pnl_slots(d, period), notes=_pnl_notes(d, monthly=True),
                   missing=_missing(d), complete=bool(d.get("has_data")) and bool(d.get("complete")))


def _quarter(qkey: str) -> Optional[Dict[str, Any]]:
    for q in _b().quarters(int(qkey[:4])):
        if q["period_key"] == qkey:
            return q
    return None


def t_pnl_quarter(quarter: str) -> Dict[str, Any]:
    refusal = _pnl_refusal("pnl_quarter", quarter)
    if refusal:
        return refusal
    q = _quarter(quarter)
    if q is None:
        return section("pnl_quarter", quarter, slots_=_pnl_slots({"has_data": False}, quarter),
                       notes=[N_NO_DATA], complete=False)
    notes = _pnl_notes(q, monthly=False)
    if q.get("partial"):
        notes.insert(0, N_PARTIAL_QUARTER.format(n=q.get("n_months")))
    return section("pnl_quarter", quarter, slots_=_pnl_slots(q, quarter), notes=notes, missing=_missing(q),
                   complete=bool(q.get("complete")) and not q.get("partial"), months=q.get("months"))


def _ytd(period: str) -> Tuple[Dict[str, Any], List[str]]:
    """
    The year to date for a YTD key. `YYYY-YTD` alone runs to the last CLOSED month, where closed
    means loaded and complete (the v2.42.1 rule); `YYYY-YTD-MM` runs to that month.
    """
    year, notes = int(period[:4]), []
    through = f"{year}-{period[-2:]}" if len(period) > 8 else None
    ytd = _b().ytd_pnl(year, through)
    if through is None and ytd.get("months"):
        incomplete = {p for p, _ in ytd.get("incomplete_periods") or []}
        closed = [m["period_key"] for m in ytd["months"] if m["period_key"] not in incomplete]
        if closed and closed[-1] != ytd["months"][-1]["period_key"]:
            ytd = _b().ytd_pnl(year, closed[-1])
        elif not closed:
            ytd = dict(ytd, months=[], has_data=False)
        left_out = sorted(incomplete - {m["period_key"] for m in ytd.get("months") or []})
        if left_out:
            notes.append(N_YTD_GAP.format(months=", ".join(slots.period_label(p) for p in left_out)))
        horizon = _bk.inventory_horizon(year)
        kept = [m["period_key"] for m in ytd.get("months") or []]
        if horizon and kept and kept[-1] > horizon:
            past = [p for p in kept if p > horizon]
            ytd = _b().ytd_pnl(year, horizon)
            notes.append(N_YTD_HORIZON.format(months=", ".join(slots.period_label(p) for p in past)))
    months = ytd.get("months") or []
    ytd = dict(ytd, has_data=bool(months))
    if months:
        last = months[-1]["period_key"]
        month = slots.MONTHS_IT[int(last[5:7]) - 1]
        notes.insert(0, N_YTD_RANGE.format(a="ad" if month[0] in "aeiou" else "a", month=month, year=year))
    return ytd, notes


def _resolved(period: str, months) -> str:
    """the product owner, 6 Dec 2026: "the year stops for Anna at the last completed month, for Lorenzo at the last inventory
    adjustment month". A year to date with no month is keyed by the month it stops at, so the key and its period
    text ("gen–set 2026") say where it stops, and a screen can show the same figure."""
    if re.fullmatch(r"\d{4}-YTD", period) and months:
        last = months[-1] if isinstance(months[-1], str) else months[-1]["period_key"]
        return f"{period[:4]}-YTD-{last[5:7]}"
    return period


def t_pnl_ytd(period: str) -> Dict[str, Any]:
    refusal = _pnl_refusal("pnl_ytd", period)
    if refusal:
        return refusal
    ytd, notes = _ytd(period)
    period = _resolved(period, ytd.get("months") or [])
    missing = sorted({source_name(s) for _, srcs in ytd.get("incomplete_periods") or [] for s in srcs})
    return section("pnl_ytd", period, slots_=_pnl_slots(ytd, period), notes=notes + _pnl_notes(ytd, monthly=False),
                   missing=missing, complete=bool(ytd.get("has_data")) and bool(ytd.get("complete")),
                   months=[m["period_key"] for m in ytd.get("months") or []])


def _period_pnl(period: str) -> Dict[str, Any]:
    if slots.period_kind(period) == "month":
        return _b().period_pnl(period)
    return _quarter(period) or {"has_data": False}


def t_compare_periods(period: str, against: Optional[str] = None) -> Dict[str, Any]:
    """Two months or two quarters. With no `against`, the one before: the model does not compute periods."""
    kind = slots.period_kind(period)
    if against is None:
        against = _periods._prev_month(period) if kind == "month" else _periods._prev_quarter(period)
    if slots.period_kind(against) != kind:
        return {"error": {"code": "INVALID_CALL", "tool": "compare_periods",
                          "detail": "si confrontano due mesi oppure due trimestri",
                          "hint": "Usi due periodi dello stesso tipo."}}
    refusal = _pnl_refusal("compare_periods", period, period, against, against=against)
    if refusal:
        return refusal
    a, b = _period_pnl(period), _period_pnl(against)
    sa, sb = _pnl_slots(a, period), _pnl_slots(b, against)
    out = {**sa, **sb}
    for name in [n for n, _ in PNL_FIELDS] + ["pnl.ebitda"]:
        va, vb = sa[slots.make_key(name, period)], sb[slots.make_key(name, against)]
        measured = va is not None and vb is not None
        out[slots.make_key(name, period, delta="delta_eur", compare_to=against)] = (va - vb) if measured else None
        out[slots.make_key(name, period, delta="delta_pct", compare_to=against)] = \
            ((va - vb) / vb * 100.0) if measured and vb > 0 else None
    for name in ("pnl.mdc_pct", "pnl.ebit_pct"):
        va, vb = sa[slots.make_key(name, period)], sb[slots.make_key(name, against)]
        out[slots.make_key(name, period, delta="delta_pp", compare_to=against)] = \
            (va - vb) if va is not None and vb is not None else None
    monthly = kind == "month"
    notes = [f"{slots.period_label(p)}: {n}" for p, d in ((period, a), (against, b)) for n in _pnl_notes(d, monthly)]
    return section("compare_periods", period, slots_=out, notes=notes, against=against,
                   complete=all(bool(d.get("has_data", True)) and bool(d.get("complete", True)) for d in (a, b)))


def t_segment_margin(upto_period: str) -> Dict[str, Any]:
    year = int(upto_period[:4])
    period = f"{year}-YTD-{upto_period[5:7]}"
    refusal = _pnl_refusal("segment_margin", period)
    if refusal:
        return refusal
    d = _b().segment_margin(year, upto_period)
    totals = d.get("totals") or {}
    out: Dict[str, Any] = {}
    notes, rows = [N_SEG_CUMULATIVE], []
    total_vp, total_mdc = float(totals.get("vp") or 0.0), totals.get("mdc")
    measured = [x for x in d.get("segments") or [] if x.get("cd") is not None]
    shares_ok = bool(total_mdc and total_mdc > 0 and all(float(x.get("mdc") or 0.0) >= 0 for x in measured))
    for s in d.get("segments") or []:
        key, label = s["key"], _b().segment_label(s["key"])
        rows.append({"segment": key, "title": label})
        out[slots.make_key("seg.vp", period, key)] = s.get("vp")
        out[slots.make_key("seg.vp_share_pct", period, key)] = \
            (float(s.get("vp") or 0.0) / total_vp * 100.0) if total_vp > 0 else None
        if s.get("cd") is None:
            notes.append(N_SEG_NOT_MEASURED.format(label=label))     # absent, not null: it does not apply
            continue
        out[slots.make_key("seg.cd", period, key)] = s.get("cd")
        out[slots.make_key("seg.mdc", period, key)] = s.get("mdc")
        out[slots.make_key("seg.mdc_pct", period, key)] = s.get("pct")
        out[slots.make_key("seg.mdc_share_pct", period, key)] = \
            (float(s["mdc"]) / float(total_mdc) * 100.0) if shares_ok and s.get("mdc") is not None else None
    if measured and not shares_ok:
        notes.append(N_SHARE_NOT_SIGNIFICANT)
    if d.get("unattributed"):
        notes.append(N_UNATTRIBUTED)
    if not d.get("inventory_measured"):
        notes.append(N_PURCHASE_BASIS)
    return section("segment_margin", period, slots_=out, rows=rows, notes=notes, months=d.get("periods"))


def t_period_completeness(period: str) -> Dict[str, Any]:
    d = _b().period_completeness(period)
    notes = [N_LEGACY] if d.get("has_legacy") else []
    return section("period_completeness", period, basis="n/a", notes=notes, complete=bool(d.get("complete")),
                   missing=[source_name(s) for s in d.get("missing_required") or []],
                   present=[source_name(s) for s in d.get("present") or []])


def t_decision_progress(period: str) -> Dict[str, Any]:
    d = _b().decision_progress(period)
    out = {slots.make_key("count.rows_total", period): d.get("total"),
           slots.make_key("count.decided", period): d.get("decided"),
           slots.make_key("count.pending", period): d.get("pending"),
           slots.make_key("count.excluded_not_reviewed", period): d.get("excluded_not_reviewed")}
    notes = [N_EMESSE] if d.get("excluded_not_reviewed") else []
    return section("decision_progress", period, basis="n/a", slots_=out, notes=notes)


PENDING_ROW_CAP = 30


def t_pending_rows(period: str, register: str = "ricevute") -> Dict[str, Any]:
    df = _b().pending_transactions(period, register)
    n = 0 if df is None else int(len(df))
    out: Dict[str, Any] = {slots.make_key("count.pending", period, register): n}
    labels = dict(engine_categories())
    notes: List[str] = []
    rows: List[Dict[str, Any]] = []
    reviewed = True
    if register == "emesse":
        try:
            reviewed = bool(_b().emesse_need_review())
        except Exception:  # noqa: BLE001
            reviewed = True
    if not reviewed:
        # work that does not exist is not listed: the count stays, the rows do not (17 Aug)
        notes.append(N_EMESSE)
    elif n:
        for _, r in df.head(PENDING_ROW_CAP).iterrows():
            tid = f"t{int(r['transaction_id'])}"
            amount = r.get("taxable_amount")
            out[slots.make_key("row.amount", period, tid)] = None if amount is None or amount != amount else float(amount)
            code = r.get("classified_category")
            code = code if isinstance(code, str) and code else None
            rows.append({"row": tid, "document_date": None if r.get("document_date") is None else str(r.get("document_date")),
                         "counterparty": "" if r.get("counterparty") is None else str(r.get("counterparty")),
                         "proposed_category": code, "proposed_category_label": labels.get(code) if code else None})
        if n > PENDING_ROW_CAP:
            notes.append(f"Mostrate le prime {PENDING_ROW_CAP} righe di {n}.")
    return section("pending_rows", period, basis="fatturato", slots_=out, rows=rows, notes=notes,
                   register=register, review_required=reviewed)


CONTRIB_FIELDS = (("contrib.ricavi", "revenue_actual"), ("contrib.var_rimanenze", "vp_adjustment"),
                  ("contrib.cd", "direct_cost_actual"), ("contrib.cii", "cii_actual"),
                  ("contrib.gc", "gc_actual"), ("contrib.gam", "gam_actual"))


def t_contributions(period: str) -> Dict[str, Any]:
    df = _b().actual_contributions(period)
    if df is None or df.empty:
        return section("contributions", period, notes=[N_NO_DATA], complete=False)
    if "in_pnl" in df.columns:
        df = df[df["in_pnl"].fillna(1).astype(int) == 1]
    out: Dict[str, Any] = {}
    rows = []
    for source, g in df.groupby(df["source"].astype(str)):
        rows.append({"source": source, "title": source_name(source)})
        for name, col in CONTRIB_FIELDS:
            if col in g.columns:
                total = float(g[col].fillna(0).sum())
                if total:                                   # a feed that does not write a measure has no slot for it
                    out[slots.make_key(name, period, source)] = total
    return section("contributions", period, slots_=out, rows=rows)


def t_out_of_ebit(period: str) -> Dict[str, Any]:
    refusal = _open_refusal("out_of_ebit", period)
    if refusal:
        return refusal
    year = int(period[:4])
    through = f"{year}-{period[-2:]}" if len(period) > 8 else _last_closed_in_year(year)
    if through:
        period = _resolved(period, [through])
    d = _b().non_operating_summary(year, through)
    out = {slots.make_key(name, period): d.get(code) for name, code in
           (("out.capex", "CAPEX"), ("out.ric_plur", "RIC_PLUR"), ("out.altri", "ALTRI"), ("out.altri_ric", "ALTRI_RIC"))}
    return section("out_of_ebit", period, basis="fatturato", slots_=out, rows_count=d.get("rows"))


def t_break_even(period: str) -> Dict[str, Any]:
    refusal = _pnl_refusal("break_even", period)
    if refusal:
        return refusal
    ytd, notes = _ytd(period)
    period = _resolved(period, ytd.get("months") or [])
    be = _b().break_even(ytd)
    out = {slots.make_key("be.revenue_break_even", period, "cumulative"): None,
           slots.make_key("be.revenue_break_even", period, "last"): None}
    if be.get("computable"):
        out[slots.make_key("be.revenue_break_even", period, "cumulative")] = be.get("be_vp_cumulative_margin")
        out[slots.make_key("be.revenue_break_even", period, "last")] = be.get("be_vp_last_margin")
        if be.get("last_scope") == "quarter":
            notes.append(N_BE_QUARTER)
    else:
        notes.append(N_NO_DATA if be.get("why") == "no_data" else N_BE_NOT_COMPUTABLE)
    return section("break_even", period, slots_=out, notes=notes)


# --------------------------------------------------------------------------------------------
# The decisions: how the classifier treated the rows, a proposal, the rules, the ledger's suppliers
# --------------------------------------------------------------------------------------------
CLASS_BANDS = (("count.class_exact", "exact"), ("count.class_high", "high"), ("count.class_low", "low"),
               ("count.class_none", "unclassified"))


def t_classification_breakdown(period: str, register: Optional[str] = None) -> Dict[str, Any]:
    d = _b().classification_breakdown(period, register or None)
    out: Dict[str, Any] = {}
    for reg, counts in d.items():
        if reg == "total":
            if register:
                continue                              # the one register asked for is the total
            scope = None
        elif reg in slots.REGISTERS:
            scope = reg
        else:
            continue
        for name, band in CLASS_BANDS:
            out[slots.make_key(name, period, scope)] = counts.get(band, 0)
    return section("classification_breakdown", period, basis="n/a", slots_=out, register=register)


def _confidence_band(method: Any, confidence: Any) -> str:
    """The confidence as a word: a number here would be a figure the model has to type."""
    try:
        c = float(confidence or 0.0)
    except (TypeError, ValueError):
        c = 0.0
    if str(method or "") == "unclassified" or c <= 0:
        return "nessuna"
    if c >= 1.0:
        return "regola esatta"
    return "alta" if c >= _b().high_confidence() else "bassa"


def t_propose_category(counterparty: str, register: str, period: str, description: Optional[str] = None,
                       document_number: Optional[str] = None) -> Dict[str, Any]:
    """The proposal the review grid would make: the same tiers, the ledger's suppliers included."""
    tx = {"register_type": register, "counterparty": counterparty, "description": description or "",
          "document_number": document_number or ""}
    res = _b().classify(tx, int(period[:4])) or {}
    code = res.get("classified_category") or None
    band = _confidence_band(res.get("classification_method"), res.get("classification_confidence"))
    row = {"counterparty": counterparty, "register": register, "proposed_category": code,
           "proposed_category_label": dict(engine_categories()).get(code) if code else None,
           "proposed_subcategory": res.get("classified_subcategory") or None,
           "proposed_segment": res.get("classified_sbu") or None,
           "method": res.get("classification_method") or "unclassified", "confidence": band}
    return section("propose_category", period, basis="n/a", rows=[row],
                   notes=[N_PROPOSAL if code else N_NO_RULE], proposed=bool(code))


RULE_ROW_CAP = 30


def t_mapping_rules(period: str, counterparty: Optional[str] = None) -> Dict[str, Any]:
    rules = _b().mapping_rules(active_only=True) or []
    if counterparty:
        needle = _b().normalize_counterparty(counterparty).upper()
        first = needle.split()[0] if needle.split() else needle
        rules = [r for r in rules
                 if first and (first in str(r.get("match_pattern") or "").upper()
                               or (str(r.get("match_pattern") or "").upper().split() or [""])[0] in needle)]
    labels = dict(engine_categories())
    rows = [{"match_pattern": str(r.get("match_pattern") or ""), "rule_type": r.get("rule_type"),
             "category": r.get("target_category"), "category_label": labels.get(r.get("target_category")),
             "subcategory": r.get("target_subcategory"), "segment": r.get("target_sbu")}
            for r in rules[:RULE_ROW_CAP]]
    notes = [N_RULES_GLOBAL] if rules else [N_NO_RULES]
    if len(rules) > RULE_ROW_CAP:
        notes.append(f"Mostrate le prime {RULE_ROW_CAP} regole di {len(rules)}.")
    return section("mapping_rules", period, basis="n/a", rows=rows, notes=notes,
                   slots_={slots.make_key("count.rules_learned", period): len(rules)},
                   counterparty_filter=counterparty)


def t_ledger_supplier(counterparty: str, period: str) -> Dict[str, Any]:
    lookup = _b().ledger_suppliers(int(period[:4]))
    key = _b().ledger_supplier_key(counterparty)
    found = bool(key) and key in lookup
    segment = lookup.get(key) if found else None
    if segment and ("/" in segment or "," in segment):
        segment = None                                  # one document across two lines: not one line
    notes = [N_IN_LEDGERS if found else N_NOT_IN_LEDGERS]
    if found and segment is None:
        notes.append(N_TWO_SEGMENTS)
    row = {"counterparty": counterparty, "in_ledgers": found, "segment": segment,
           "title": _b().segment_label(segment) if segment else None}
    return section("ledger_supplier", str(int(period[:4])), basis="n/a", rows=[row], notes=notes)


# --------------------------------------------------------------------------------------------
# Revenue per centro, and what was invoiced
# --------------------------------------------------------------------------------------------
def centro_codes() -> Dict[str, str]:
    """{centro name: 'c51'} from the client's `centro_sbu_mappings` (code -> name). Empty without it."""
    raw = _b().centro_mappings() or {}
    out: Dict[str, str] = {}
    for code, name in raw.items():
        code = str(code).strip()
        if code.isdigit() and str(name) not in out:
            out[str(name)] = f"c{int(code)}"
    return out


def t_centro_revenue(upto_period: str) -> Dict[str, Any]:
    year = int(upto_period[:4])
    period = f"{year}-YTD-{upto_period[5:7]}"
    refusal = _open_refusal("centro_revenue", period)
    if refusal:
        return refusal
    d = _b().centro_revenue(year, upto_period)
    notes = [N_CENTRO_REVENUE_ONLY]
    if not d.get("has_data"):
        return section("centro_revenue", period, notes=[N_NO_DATA], complete=False)
    codes = centro_codes()
    out: Dict[str, Any] = {}
    rows = []
    for r in d.get("rows") or []:
        code = codes.get(str(r["centro"]))
        rows.append({"centro": code, "title": str(r["centro"]),
                     "segment": r.get("segment"), "segment_title": _b().segment_label(r.get("segment")) if r.get("segment") else None})
        if code is None:
            notes.append(N_CENTRO_NO_CODE.format(centro=r["centro"]))
            continue
        out[slots.make_key("centro.vp", period, code)] = r.get("amount")
        out[slots.make_key("centro.share_pct", period, code)] = r.get("share_pct") if d.get("total") else None
    if d.get("total_needs_review"):
        notes.append(N_CENTRO_REVIEW)
    return section("centro_revenue", period, slots_=out, rows=rows, notes=notes, months=d.get("periods"))


def t_fatturato(period: str) -> Dict[str, Any]:
    """A month, or the year to date: `YYYY-YTD-MM` to that month, `YYYY-YTD` every month in the registers."""
    refusal = _open_refusal("fatturato", period)
    if refusal:
        return refusal
    year = int(period[:4])
    df = _b().invoiced_totals(year)
    kind = slots.period_kind(period)
    if df is not None and not df.empty:
        if kind == "month":
            df = df[df["period_key"] == period]
        elif len(period) > 8:
            df = df[df["period_key"] <= f"{year}-{period[-2:]}"]
        else:                                          # YYYY-YTD alone: to the last closed month
            last = _last_closed_in_year(year)
            df = df[df["period_key"] <= last] if last else df.iloc[0:0]
            if last:
                period = _resolved(period, [last])
    out = {slots.make_key("fatt.emesse", period): None, slots.make_key("fatt.ricevute", period): None}
    notes = [N_FATTURATO]
    months: List[str] = []
    if df is None or df.empty:
        notes.insert(0, N_NO_DATA)
    else:
        months = sorted(df["period_key"].unique())
        for reg in slots.REGISTERS:
            part = df[df["register_type"] == reg]
            if not part.empty:
                out[slots.make_key(f"fatt.{reg}", period)] = float(part["gross"].sum())
        if abs(float(df["gross"].sum()) - float(df["operating"].sum())) >= 0.01:
            notes.append(N_FATTURATO_NON_OP)
    return section("fatturato", period, basis="fatturato", slots_=out, notes=notes, months=list(months))


# --------------------------------------------------------------------------------------------
# The close, computed by the engine: it works with the model off (PLAN.md step 8)
# --------------------------------------------------------------------------------------------
# Feeds the code derives, or that have a step of their own: not something the operator uploads.
NOT_AN_UPLOAD = frozenset({_bk.SOURCE_REGISTERS_RESIDUAL, _bk.SOURCE_MANUAL_ADJ, _bk.SOURCE_LEGACY,
                           _bk.SOURCE_REGISTERS_REVENUE})


def _checklist(period: str) -> Dict[str, Any]:
    comp = _b().period_completeness(period)
    present = set(comp.get("present") or [])
    sources = _b().ingestion_sources()
    steps: List[Dict[str, Any]] = []

    def add(key: str, title: str, status: str, detail: str = "") -> None:
        steps.append({"step": len(steps) + 1, "key": key, "title": title, "status": status, "text": detail})

    prog = _b().decision_progress(period)
    registers_expected = _bk.SOURCE_REGISTERS in sources
    for name, d in sources.items():
        if name in NOT_AN_UPLOAD:
            continue
        if name == _bk.SOURCE_REGISTERS:
            # its contribution exists only after the commit: the upload is done when rows are in
            add("source:registers", f"Caricare: {source_name(name)}",
                STATUS_DONE if prog.get("total_ingested") else STATUS_TODO)
            continue
        if name in present:
            status = STATUS_DONE
        else:
            status = STATUS_TODO if d.get("required") else STATUS_OPTIONAL
        add(f"source:{name}", f"Caricare: {source_name(name)}", status)

    out = {slots.make_key("count.pending", period): prog.get("pending"),
           slots.make_key("count.decided", period): prog.get("decided"),
           slots.make_key("count.rows_total", period): prog.get("total")}
    if not registers_expected and not prog.get("total_ingested"):
        add("review", "Rivedere le righe dei registri", STATUS_NOT_REQUIRED)
        add("commit", "Confermare i registri", STATUS_NOT_REQUIRED)
    else:
        if not prog.get("total_ingested"):
            add("review", "Rivedere le righe dei registri", STATUS_TODO, "I registri del mese non sono ancora stati letti.")
        else:
            add("review", "Rivedere le righe dei registri", STATUS_DONE if not prog.get("pending") else STATUS_TODO)
        dac = _b().decisions_after_commit(period)
        out[slots.make_key("count.decided_after_commit", period)] = dac.get("count") if dac.get("committed") else None
        if not dac.get("committed"):
            add("commit", "Confermare i registri", STATUS_TODO)
        elif dac.get("count"):
            add("commit", "Confermare i registri", STATUS_RECONFIRM,
                "Ci sono decisioni prese dopo l'ultima conferma: i consuntivi non le contengono ancora.")
        else:
            add("commit", "Confermare i registri", STATUS_DONE)

    if _b().inventory_expected(period):
        add("inventory", "Registrare la rettifica delle rimanenze",
            STATUS_DONE if _bk.SOURCE_MANUAL_ADJ in present else STATUS_TODO)
    else:
        add("inventory", "Registrare la rettifica delle rimanenze", STATUS_NOT_REQUIRED)

    open_steps = [s for s in steps if s["status"] in (STATUS_TODO, STATUS_RECONFIRM)]
    notes = [N_LEGACY] if comp.get("has_legacy") else []
    return {"steps": steps, "open": open_steps, "slots": out, "notes": notes,
            "complete": bool(comp.get("complete")) and not open_steps,
            "missing": [source_name(s) for s in comp.get("missing_required") or []]}


def t_close_checklist(period: str) -> Dict[str, Any]:
    c = _checklist(period)
    return section("close_checklist", period, basis="n/a", slots_=c["slots"], rows=c["steps"],
                   notes=c["notes"] + ([N_ALL_DONE] if not c["open"] else []),
                   missing=c["missing"], complete=c["complete"])


def t_next_step(period: str) -> Dict[str, Any]:
    c = _checklist(period)
    rows = c["open"][:1]
    return section("next_step", period, basis="n/a", slots_=c["slots"], rows=rows,
                   notes=c["notes"] + ([N_ALL_DONE] if not rows else []),
                   missing=c["missing"], complete=c["complete"], steps_open=len(c["open"]))


# pnl measure -> the contribution columns it is the sum of, and the slot that names each one
EXPLAIN = {
    "pnl.ricavi_a1": (("contrib.ricavi", "revenue_actual"),),
    "pnl.var_rimanenze": (("contrib.var_rimanenze", "vp_adjustment"),),
    "pnl.vp": (("contrib.ricavi", "revenue_actual"), ("contrib.var_rimanenze", "vp_adjustment")),
    "pnl.cd": (("contrib.cd", "direct_cost_actual"),),
    "pnl.cii": (("contrib.cii", "cii_actual"),),
    "pnl.gc": (("contrib.gc", "gc_actual"),),
    "pnl.gam": (("contrib.gam", "gam_actual"),),
}
EXPLAIN_COMPONENTS = {
    "pnl.mdc": ("pnl.vp", "pnl.cd"), "pnl.mdc_pct": ("pnl.mdc", "pnl.vp"), "pnl.mil": ("pnl.mdc", "pnl.cii"),
    "pnl.ebit": ("pnl.mil", "pnl.gc", "pnl.gam"), "pnl.ebit_pct": ("pnl.ebit", "pnl.vp"),
    "pnl.ebitda": ("pnl.ebit", "pnl.dep"),
}


def _loaded_on(stamp: Any) -> Optional[str]:
    """The day a feed was loaded, as a date and nothing more."""
    text = str(stamp or "")
    return f"{text[8:10]}/{text[5:7]}/{text[0:4]}" if len(text) >= 10 and text[4] == "-" else None


def t_explain_figure(key: str) -> Dict[str, Any]:
    """Where a figure of the month comes from: which feeds wrote it, and when each was loaded."""
    k = slots.parse_key(key)
    name, period = k.measure.name, k.period
    if not k.delta and slots.is_period(period):
        refusal = _pnl_refusal("explain_figure", period, key=key, explained=False)
        if refusal:
            return refusal
    if k.delta or slots.period_kind(period) != "month" or (name not in EXPLAIN and name not in EXPLAIN_COMPONENTS
                                                           and name != "pnl.dep"):
        return section("explain_figure", period, notes=[N_EXPLAIN_SCOPE], key=key, explained=False)
    pnl = _pnl_slots(_b().period_pnl(period), period)
    out: Dict[str, Any] = {key: pnl.get(key)}
    notes: List[str] = []
    rows: List[Dict[str, Any]] = []
    if name in EXPLAIN_COMPONENTS:
        for comp in EXPLAIN_COMPONENTS[name]:
            ck = slots.make_key(comp, period)
            out[ck] = pnl.get(ck)
        notes.append(FORMULAS[name])
        return section("explain_figure", period, slots_=out, notes=notes, key=key, explained=True)
    if name in FORMULAS:
        notes.append(FORMULAS[name])
    df = _b().actual_contributions(period)
    if df is not None and not df.empty and "in_pnl" in df.columns:
        df = df[df["in_pnl"].fillna(1).astype(int) == 1]
    if name == "pnl.dep":
        df = df[df["source"].astype(str) == _bk.SOURCE_DEPRECIATION] if df is not None and not df.empty else df
        pairs = (("contrib.cd", "direct_cost_actual"), ("contrib.cii", "cii_actual"), ("contrib.gc", "gc_actual"),
                 ("contrib.gam", "gam_actual"))
    else:
        pairs = EXPLAIN[name]
    if df is None or df.empty:
        return section("explain_figure", period, slots_=out, notes=[N_NO_DATA], key=key, explained=False)
    for source, g in df.groupby(df["source"].astype(str)):
        wrote = False
        for slot_name, col in pairs:
            total = float(g[col].fillna(0).sum()) if col in g.columns else 0.0
            if total:
                out[slots.make_key(slot_name, period, source)] = total
                wrote = True
        if wrote:
            stamp = g["ingestion_date"].max() if "ingestion_date" in g.columns else None
            rows.append({"source": source, "title": source_name(source), "loaded_on": _loaded_on(stamp),
                         "file": None, "loaded_by": None})
    notes.append(N_NOT_REGISTERED)
    return section("explain_figure", period, slots_=out, rows=rows, notes=notes, key=key, explained=True)


# --------------------------------------------------------------------------------------------
# The registry. ONE line per tool: it is load-bearing (measured 15 Aug on the long descriptions).
# --------------------------------------------------------------------------------------------
REGISTER_PARAM = {"type": "string", "enum": list(slots.REGISTERS), "description": "ricevute (acquisti) o emesse (vendite)"}

ENGINE_TOOLS: List[ToolSpec] = [
    ToolSpec("pnl_month", t_pnl_month, "Conto economico del mese: VP, costi diretti, MdC, CII, MIL, GC, GAM, EBIT, EBITDA.",
             {"period": P_MONTH}, ("period",), ("period",)),
    ToolSpec("pnl_ytd", t_pnl_ytd, "Conto economico da inizio anno, fino all'ultimo mese chiuso o a un mese indicato.",
             {"period": P_YTD}, ("period",), ("period",)),
    ToolSpec("pnl_quarter", t_pnl_quarter, "Conto economico del trimestre, somma dei suoi mesi.",
             {"quarter": P_QUARTER}, ("quarter",), ("quarter",)),
    ToolSpec("compare_periods", t_compare_periods,
             "Confronto tra due mesi o due trimestri, con le variazioni; senza 'against' usa il periodo precedente.",
             {"period": P_MONTH_OR_QUARTER, "against": P_MONTH_OR_QUARTER}, ("period",), ("period", "against")),
    ToolSpec("segment_margin", t_segment_margin,
             "Ricavi e margine di contribuzione per linea, cumulati da gennaio fino al mese indicato.",
             {"upto_period": P_MONTH}, ("upto_period",), ("upto_period",)),
    ToolSpec("break_even", t_break_even, "Ricavi mensili di pareggio, in due letture, da inizio anno.",
             {"period": P_YTD}, ("period",), ("period",)),
    ToolSpec("out_of_ebit", t_out_of_ebit, "Ciò che è uscito dall'EBIT da inizio anno, per voce: investimenti, ricavi pluriennali, altri.",
             {"period": P_YTD}, ("period",), ("period",)),
    ToolSpec("period_completeness", t_period_completeness, "Se il mese è completo e quali fonti mancano.",
             {"period": P_MONTH}, ("period",), ("period",)),
    ToolSpec("contributions", t_contributions, "Da quali fonti vengono i consuntivi del mese, misura per misura.",
             {"period": P_MONTH}, ("period",), ("period",)),
    ToolSpec("decision_progress", t_decision_progress, "Stato della revisione delle righe del mese: da rivedere, decise, in sospeso.",
             {"period": P_MONTH}, ("period",), ("period",)),
    ToolSpec("pending_rows", t_pending_rows, "Le righe del registro ancora in sospeso nel mese, con la categoria proposta.",
             {"period": P_MONTH, "register": REGISTER_PARAM}, ("period",), ("period",)),
    ToolSpec("classification_breakdown", t_classification_breakdown,
             "Come il classificatore ha trattato le righe del mese: regola esatta, confidenza alta, bassa, nessuna proposta.",
             {"period": P_MONTH, "register": REGISTER_PARAM}, ("period",), ("period",)),
    ToolSpec("propose_category", t_propose_category,
             "Propone categoria e linea per una controparte, con le regole apprese; decide l'operatore.",
             {"counterparty": {"type": "string", "description": "Ragione sociale della controparte"},
              "register": REGISTER_PARAM, "period": P_MONTH,
              "description": {"type": "string", "description": "Descrizione della riga, facoltativa"},
              "document_number": {"type": "string", "description": "Numero del documento, facoltativo"}},
             ("counterparty", "register", "period"), ("period",)),
    ToolSpec("mapping_rules", t_mapping_rules, "Le regole di classificazione apprese, filtrabili per controparte.",
             {"period": P_MONTH, "counterparty": {"type": "string", "description": "Filtro facoltativo sulla controparte"}},
             ("period",), ("period",)),
    ToolSpec("ledger_supplier", t_ledger_supplier,
             "Se un fornitore è nei mastrini dei costi diretti dell'anno, e in quale linea.",
             {"counterparty": {"type": "string", "description": "Ragione sociale del fornitore"}, "period": P_MONTH},
             ("counterparty", "period"), ("period",)),
    ToolSpec("centro_revenue", t_centro_revenue, "Ricavi per centro, cumulati da gennaio fino al mese indicato, con la quota di ciascuno.",
             {"upto_period": P_MONTH}, ("upto_period",), ("upto_period",)),
    ToolSpec("fatturato", t_fatturato, "Fatturato dai registri IVA, emesso e ricevuto: di un mese o da inizio anno.",
             {"period": {"type": "string", "pattern": MONTH_RE + r"|\d{4}-YTD(-(0[1-9]|1[0-2]))?",
                         "description": "Mese (YYYY-MM) o da inizio anno (YYYY-YTD, YYYY-YTD-MM)"}},
             ("period",), ("period",)),
    ToolSpec("close_checklist", t_close_checklist, "I passi della chiusura del mese, ciascuno con il suo stato.",
             {"period": P_MONTH}, ("period",), ("period",)),
    ToolSpec("next_step", t_next_step, "Il prossimo passo da fare per chiudere il mese.",
             {"period": P_MONTH}, ("period",), ("period",)),
    ToolSpec("explain_figure", t_explain_figure, "Da dove viene una cifra del mese: quali fonti l'hanno scritta e quando.",
             {"key": {"type": "string", "description": "La chiave della cifra, es. pnl.cd@2026-07"}},
             ("key",), (), ("key",)),
]

# In the contract's tool sets (section 9) and not built. A test holds this list to the contract.
NOT_BUILT = {
    "last_upload_result": ("F5: the engine does not keep why an upload was refused, nor which file was "
                           "loaded and by whom. It needs a v2.x change, which is the product owner's decision"),
}


def toolbox(capabilities=None) -> Toolbox:
    """Every tool that is built: the engine's and Giulia's, and Anna's where the sales module is on."""
    from . import sales as _sales
    extra = list(_sales.SALES_TOOLS) if _personas.has_sales(capabilities) else []
    return Toolbox(list(ENGINE_TOOLS) + extra + _guide.tools(capabilities))


def toolbox_for(persona: str, screen: str, capabilities=None) -> Toolbox:
    """The tools of one persona on one screen: the contract's set, limited to what is built."""
    box = toolbox(capabilities)
    return box.subset(_personas.tool_names(persona, screen, box.names()))


def toolbox_for_tenant(capabilities=None):
    """A `toolbox_for(persona, screen)` bound to a tenant's modules, for `loop.Conversation`."""
    caps = tuple(capabilities or ())
    return lambda persona, screen: toolbox_for(persona, screen, caps)
