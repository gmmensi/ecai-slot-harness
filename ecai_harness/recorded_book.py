# SPDX-License-Identifier: Apache-2.0
"""
recorded_book.py — a Book recorded once and replayed (PUBLIC_REPO_PLAN_20261112.md, step 3).

`RecordingBook` wraps any Book and keeps every read it answers: the method, its arguments with
the defaults filled in, and the answer. `RecordedBook` replays such a recording, so the sections
run on exactly the figures the recorded Book computed, with no backend behind them.

The public repository ships recordings of a synthetic company (ACME S.r.l., fictitious), made by
the v2.x engine on a scratch database: the figures are the engine's, and nothing else is needed to
read them back. A read that was never recorded raises `BookMiss`, except for the few reads whose
answer is a pure function of a typed name (see `RecordedBook._fallback`), which answer by a stated
approximation and are counted in `misses`.
"""
from __future__ import annotations

import inspect
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from . import book as _bk

FORMAT = "ecai-recorded-book/1"
METHODS: Tuple[str, ...] = tuple(sorted(n for n, v in vars(_bk.Book).items()
                                        if callable(v) and not n.startswith("_")))


class BookMiss(KeyError):
    """A read the recording does not hold."""


# ---- plain values: what a recording stores, and what a key is made of -----------------------
def plain(obj: Any) -> Any:
    """Numpy and pandas values as Python ones, tuples as lists, a DataFrame as a tagged table."""
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        pd = None
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if pd is not None and isinstance(obj, pd.DataFrame):
        return {"__df__": {"columns": [str(c) for c in obj.columns],
                           "dtypes": {str(c): str(t) for c, t in obj.dtypes.items()},
                           "data": [[plain(v) for v in row] for row in obj.itertuples(index=False, name=None)]}}
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        seq = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
        return [plain(v) for v in seq]
    if hasattr(obj, "item") and callable(obj.item):           # numpy scalar
        try:
            return plain(obj.item())
        except (TypeError, ValueError):
            pass
    if hasattr(obj, "isoformat"):                               # datetime, date, pandas Timestamp
        try:
            if pd is not None and obj is pd.NaT:
                return None
        except TypeError:
            pass
        return obj.isoformat()
    return str(obj)


def unplain(obj: Any) -> Any:
    """The inverse of `plain` for tables: a tagged table becomes a DataFrame again."""
    if isinstance(obj, dict):
        if set(obj) == {"__df__"}:
            import pandas as pd
            t = obj["__df__"]
            df = pd.DataFrame(t["data"], columns=t["columns"])
            for col, dtype in (t.get("dtypes") or {}).items():
                if col in df.columns and dtype != "object" and not df.empty:
                    try:
                        df[col] = df[col].astype(dtype)
                    except (TypeError, ValueError):
                        pass
            return df
        return {k: unplain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unplain(v) for v in obj]
    return obj


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=True, separators=(",", ":"))


def call_key(method: str, args: tuple, kwargs: dict) -> str:
    """One string per read: the method and its arguments bound to the Book's signature, defaults filled."""
    sig = inspect.signature(getattr(_bk.Book, method))
    bound = sig.bind(None, *args, **kwargs)
    bound.apply_defaults()
    params = {k: plain(v) for k, v in bound.arguments.items() if k != "self"}
    return method + " " + _dumps(params)


# ---- recording -------------------------------------------------------------------------------
class RecordingBook:
    """Answers through `inner` and keeps every read. Exceptions are recorded as such."""

    def __init__(self, inner: Any):
        self._inner = inner
        self.calls: Dict[str, Dict[str, Any]] = {}

    def __getattr__(self, name: str):
        if name not in METHODS:
            raise AttributeError(name)
        target = getattr(self._inner, name)

        def call(*args, **kwargs):
            key = call_key(name, args, kwargs)
            try:
                result = target(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                self.calls[key] = {"raises": type(exc).__name__, "message": str(exc)}
                raise
            self.calls[key] = {"value": plain(result)}
            return result
        return call

    def recording(self, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {"format": FORMAT, "meta": dict(meta or {}), "calls": dict(sorted(self.calls.items()))}


def save_recording(rec: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, ensure_ascii=False, allow_nan=True, indent=0, sort_keys=False)
        f.write("\n")


# ---- replay ----------------------------------------------------------------------------------
_EXC = {"ClientConfigNotFound": _bk.ClientConfigNotFound}


def _alnum_upper(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", " ".join(str(name or "").split()).upper())


class RecordedBook:
    """A Book that answers from a recording. Every method of `book.Book` is here."""

    def __init__(self, recording: Dict[str, Any]):
        if recording.get("format") != FORMAT:
            raise ValueError(f"not a recorded book: format {recording.get('format')!r}, expected {FORMAT!r}")
        self.meta: Dict[str, Any] = dict(recording.get("meta") or {})
        self._calls: Dict[str, Dict[str, Any]] = recording["calls"]
        self.misses: List[str] = []

    @classmethod
    def load(cls, path: str) -> "RecordedBook":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def _answer(self, method: str, *args, **kwargs) -> Any:
        key = call_key(method, args, kwargs)
        entry = self._calls.get(key)
        if entry is None:
            found, value = self._fallback(method, args, kwargs)
            if found:
                self.misses.append(key)
                return value
            raise BookMiss(key)
        if "raises" in entry:
            raise _EXC.get(entry["raises"], RuntimeError)(entry.get("message", ""))
        return unplain(entry["value"])

    def _fallback(self, method: str, args: tuple, kwargs: dict) -> Tuple[bool, Any]:
        """
        The reads whose argument is a name the model typed. Stated approximations, not the engine:
          normalize_counterparty  spaces collapsed, upper case
          ledger_supplier_key     upper case, A-Z0-9 only
          classify                the same counterparty and register with no description and no
                                  document number, if recorded; else no proposal
          segment_label           the key without its underscore, title-cased (the engine's own default)
          source_label            none (the feed's name is shown)
        """
        bound = inspect.signature(getattr(_bk.Book, method)).bind(None, *args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        if method == "normalize_counterparty":
            return True, " ".join(str(a["name"] or "").split()).upper()
        if method == "ledger_supplier_key":
            return True, _alnum_upper(a["name"])
        if method == "segment_label":
            return True, str(a["key"]).lstrip("_").title()
        if method == "source_label":
            return True, None
        if method == "classify":
            tx = dict(a["tx"] or {})
            bare = {"register_type": tx.get("register_type"), "counterparty": tx.get("counterparty"),
                    "description": "", "document_number": ""}
            entry = self._calls.get(call_key("classify", (bare, a["year"]), {}))
            if entry is not None and "value" in entry:
                return True, unplain(entry["value"])
            return True, {}
        return False, None

    # a few answers whose Python type the sections rely on
    def categories(self) -> List[Tuple[str, str]]:
        return [tuple(x) for x in self._answer("categories")]


def _replay_method(name: str):
    def method(self, *args, **kwargs):
        return self._answer(name, *args, **kwargs)
    method.__name__ = name
    method.__doc__ = f"Replays `{name}` from the recording."
    return method


# Real methods, not `__getattr__`: `isinstance(x, Book)` looks them up statically.
for _name in METHODS:
    if _name not in RecordedBook.__dict__:
        setattr(RecordedBook, _name, _replay_method(_name))
