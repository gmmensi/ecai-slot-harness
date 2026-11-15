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
