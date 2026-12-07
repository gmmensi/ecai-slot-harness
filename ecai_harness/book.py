# SPDX-License-Identifier: Apache-2.0
"""
book.py — what the sections read, behind one interface (PUBLIC_REPO_PLAN_20261112.md, step 2).

`sections.py` turns a company's books into sections with slots. It reads them only through a
`Book`: the period P&L, the quarter and year-to-date folds, the margin per line, completeness,
the review progress, the register rows, the feeds' contributions, what left EBIT, break-even, the
classifier, the learned rules, the cost ledgers' suppliers, revenue per centro, what was invoiced,
and the close's own facts. The Book returns the shapes the sections were written against; the
sections add the key of each figure and the rule that a non-measurement is `null`, never `0`.

Two implementations exist. The private repository keeps `EngineBook`, over the v2.x engine, so
the harness it measures does not change; the public repository ships a synthetic one, generated
from a seed. Nothing here imports either.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable

# ---- the feeds a period's actuals are written by (the names the engine stores) ------------------
SOURCE_REGISTERS = "registers"
SOURCE_REGISTERS_RESIDUAL = "registers_residual"
SOURCE_REGISTERS_REVENUE = "registers_revenue"
SOURCE_MANUAL_ADJ = "manual_adjustment"
SOURCE_LEGACY = "legacy"
SOURCE_DEPRECIATION = "depreciation"


class ClientConfigNotFound(Exception):
    """The book cannot answer for real: its configuration is not where it reads it from."""


@runtime_checkable
class Book(Protocol):
    """
    The reads the sections make. A DataFrame is a pandas DataFrame, possibly empty or None, with
    the columns the sections name. A non-measurement is `None` in the dicts, never `0`.
    """

    # identity, configuration, labels
    def config_found(self) -> bool: ...
    def require_config(self) -> None: ...               # raises ClientConfigNotFound
    def revenue_basis(self) -> str: ...                 # "accrual" | "invoiced"
    def segments(self) -> List[Dict[str, Any]]: ...     # [{"key", "label"}]
    def segment_label(self, key: str) -> str: ...
    def client_name(self) -> Optional[str]: ...
    def categories(self) -> List[Tuple[str, str]]: ...  # [(code, label)]
    def source_label(self, source: str) -> Optional[str]: ...

    # the P&L
    def period_pnl(self, period: str) -> Dict[str, Any]: ...
    def ytd_pnl(self, year: int, through: Optional[str] = None) -> Dict[str, Any]: ...
    def quarters(self, year: int) -> List[Dict[str, Any]]: ...
    def segment_margin(self, year: int, upto_period: str) -> Dict[str, Any]: ...
    def break_even(self, ytd: Dict[str, Any]) -> Dict[str, Any]: ...
    def non_operating_summary(self, year: int, through: Optional[str] = None) -> Dict[str, Any]: ...

    # the month's close
    def period_completeness(self, period: str) -> Dict[str, Any]: ...
    def decision_progress(self, period: str) -> Dict[str, Any]: ...
    def decisions_after_commit(self, period: str) -> Dict[str, Any]: ...
    def ingestion_sources(self) -> Dict[str, Dict[str, Any]]: ...
    def inventory_expected(self, period: str) -> bool: ...
    def actual_contributions(self, period: str) -> Any: ...            # DataFrame

    # the register rows and their decisions
    def pending_transactions(self, period: str, register: str) -> Any: ...   # DataFrame
    def emesse_need_review(self) -> bool: ...
    def classification_breakdown(self, period: str, register: Optional[str] = None) -> Dict[str, Dict[str, int]]: ...
    def high_confidence(self) -> float: ...
    def classify(self, tx: Dict[str, Any], year: int) -> Dict[str, Any]: ...
    def mapping_rules(self, active_only: bool = True) -> List[Dict[str, Any]]: ...
    def normalize_counterparty(self, name: str) -> str: ...
    def ledger_supplier_key(self, name: str) -> str: ...
    def ledger_suppliers(self, year: int) -> Dict[str, str]: ...

    # revenue per centro, and what was invoiced
    def centro_mappings(self) -> Dict[Any, Any]: ...                   # {code: centro name}
    def centro_revenue(self, year: int, upto_period: str) -> Dict[str, Any]: ...
    def invoiced_totals(self, year: int) -> Any: ...                   # DataFrame


_BOOK: Optional[Book] = None
_DEFAULT: Optional[Callable[[], Book]] = None


def set_book(book: Optional[Book]) -> None:
    """The Book the sections read from now on; `None` goes back to the default."""
    global _BOOK
    _BOOK = book


def set_default(factory: Optional[Callable[[], Book]]) -> None:
    """How to build the Book when none was set (one per repository)."""
    global _DEFAULT
    _DEFAULT = factory


def get_book() -> Book:
    global _BOOK
    if _BOOK is None:
        if _DEFAULT is None:
            raise RuntimeError("no Book configured: call book.set_book() first")
        _BOOK = _DEFAULT()
    return _BOOK


# --------------------------------------------------------------------------------------------
# An open month (the product owner, 6 Dec 2026, D7): "il mese non è ancora chiuso, pertanto non si possono dare
# indicazioni". For analysis an open month is as if it were not there; Nicola still helps to close it.
# --------------------------------------------------------------------------------------------
MONTH_CLOSED, MONTH_OPEN, MONTH_NONE = "closed", "open", "none"


def _completeness(period: str) -> Optional[dict]:
    try:
        return get_book().period_completeness(period)
    except Exception:  # noqa: BLE001  (a month the book cannot read has nothing in it)
        return None


def month_status(period: str) -> str:
    """
    `closed`: every required source loaded (the P&L's own completeness). `none`: nothing loaded in the
    year up to this month, so there is no history to be open in (a year before the first one loaded: its
    figures are not measured, as before). `open`: anything else, a month half loaded or not started in a
    year that has data. A month with registers parsed and nothing committed is open, not empty.
    """
    c = _completeness(period)
    if c and c.get("complete"):
        return MONTH_CLOSED
    year, month = int(period[:4]), int(period[5:7])
    for k in range(1, month + 1):
        ck = _completeness(f"{year}-{k:02d}")
        if ck and (ck.get("complete") or ck.get("present")):
            return MONTH_OPEN
    return MONTH_NONE


def open_months(months) -> list:
    return [p for p in months if month_status(p) == MONTH_OPEN]


def last_closed_month(upto: str) -> Optional[str]:
    """The last closed month at or before `upto`, in its year or the one before. None if there is none."""
    year, month = int(upto[:4]), int(upto[5:7])
    for y, m0 in ((year, month), (year - 1, 12)):
        for k in range(m0, 0, -1):
            p = f"{y}-{k:02d}"
            if month_status(p) == MONTH_CLOSED:
                return p
    return None


# --------------------------------------------------------------------------------------------
# The margin horizon (the product owner, 6 Dec 2026): the P&L (VP, costs, MdC, MIL, EBIT, EBITDA, margin per line,
# break-even, MdC stimato) is read up to the last month that carries an INVENTORY ADJUSTMENT. After it the
# margin is on a purchase basis and not yet final: the adjustment is booked at quarter end. Revenue (A1),
# invoiced revenue and the sales side run to the last closed month: the adjustment does not touch them.
# The horizon moves by itself when the next adjustment is booked. A year with no adjustment at all (a
# company that books none, or a year before its first) has no horizon: its P&L says it is on a purchase basis.
# --------------------------------------------------------------------------------------------
N_NOT_ADJUSTED = ("Il margine di {months} non è ancora definitivo: le rimanenze si rettificano a fine trimestre. "
                  "Posso darle il dato fino a {last}, l'ultimo mese con le rimanenze rettificate.")


def _adjusted(period: str) -> bool:
    try:
        d = get_book().period_pnl(period)
    except Exception:  # noqa: BLE001  (a month the book cannot read carries no adjustment)
        return False
    return bool(d and d.get("has_data", True) and (d.get("vp_adjustment") or d.get("cost_adjustment")))


def inventory_horizon(year: int) -> Optional[str]:
    """The last month of `year` that carries an inventory adjustment, or None if none does."""
    last = None
    for k in range(1, 13):
        p = f"{year}-{k:02d}"
        if _adjusted(p):
            last = p
    return last


def beyond_horizon(months) -> list:
    """The months after their year's inventory horizon (a year with no horizon has none beyond it)."""
    out, cache = [], {}
    for p in months:
        y = int(p[:4])
        if y not in cache:
            cache[y] = inventory_horizon(y)
        if cache[y] and p > cache[y]:
            out.append(p)
    return out


def month_word(period: str) -> str:
    names = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre",
             "ottobre", "novembre", "dicembre")
    return names[int(period[5:7]) - 1]


def words_and(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " e " + items[-1]


N_OFFER = ("Il dato fino a {last} è il periodo {key} ({span}), da inizio anno: non il solo mese di {last}.")


def not_adjusted_note(beyond, horizon: str) -> str:
    return N_NOT_ADJUSTED.format(months=words_and([month_word(p) for p in beyond]), last=month_word(horizon))


def offer_period(horizon: str) -> str:
    """The period a refusal past the horizon offers: the year to date to the horizon, never the month alone
    (6 Dec 2026: "fino a settembre" was read as the month of September)."""
    return f"{horizon[:4]}-YTD-{horizon[5:7]}"


def offer_note(horizon: str) -> str:
    return N_OFFER.format(last=month_word(horizon), key=offer_period(horizon),
                          span=f"gennaio–{month_word(horizon)} {horizon[:4]}")
