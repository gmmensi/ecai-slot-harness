# SPDX-License-Identifier: Apache-2.0
"""
lexicon.py — the words of the QUESTION, read by code (CONTRACT.md, section 7).

In August the model was asked how much cash had been collected, answered with revenue, and the
guard ticked the figure: the number was real, the measure was wrong. So the measure a question
asks for is read here, from the question's own words, before the model says anything. The guard
compares it with the measure of every slot in the answer.

The table of words is data: `data/lexicon_it.yaml`. It grows from real questions.

Pure: imports nothing from the v2.x application.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import yaml

from .periods import normalise

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lexicon_it.yaml")
ALL = "*"


@dataclass(frozen=True)
class Concept:
    name: str
    label: str
    tracked: bool = True
    words: Tuple[str, ...] = ()
    all_of: Tuple[Tuple[str, ...], ...] = ()
    allows: Tuple[str, ...] = ()            # the concepts admitted in an answer; ("*",) = all
    replaces: Tuple[str, ...] = ()
    offer: str = ""
    persona: Optional[str] = None


@dataclass
class Reading:
    """What the question asks for, by its own words."""
    question: str
    found: List[str] = field(default_factory=list)            # the entries that matched, in order
    allowed: FrozenSet[str] = frozenset()                     # measured concepts an answer may carry
    any_measure: bool = False                                 # an overview: every measured concept
    not_tracked: List[str] = field(default_factory=list)      # asked for, and not measured
    words: Dict[str, List[str]] = field(default_factory=dict)
    routing: Dict[str, List[str]] = field(default_factory=dict)   # persona -> the words that named it
    personas: List[str] = field(default_factory=list)         # personas of the concepts found

    @property
    def muto(self) -> bool:
        """The extractor found no concept: the model's own `asked_measure` is used, and logged."""
        return not self.found

    @property
    def tracked(self) -> bool:
        return bool(self.allowed) or self.any_measure

    def admits(self, concept: str) -> bool:
        return self.any_measure or concept in self.allowed

    def to_dict(self) -> Dict[str, Any]:
        return {"found": list(self.found), "allowed": sorted(self.allowed), "any_measure": self.any_measure,
                "not_tracked": list(self.not_tracked), "words": dict(self.words), "muto": self.muto,
                "routing": dict(self.routing)}


class Lexicon:
    def __init__(self, data: Dict[str, Any]):
        self.version = data.get("version")
        self.concepts: Dict[str, Concept] = {}
        for name, e in (data.get("concepts") or {}).items():
            e = e or {}
            allows = e.get("allows")
            if allows is None:
                allows = [name]
            elif isinstance(allows, str):
                allows = [allows]
            for key in ("words", "all_of", "replaces"):
                if e.get(key) is not None and not isinstance(e[key], list):
                    raise ValueError(f"lexicon: {name}.{key} deve essere una lista")
            if not e.get("words") and not e.get("all_of"):
                raise ValueError(f"lexicon: {name} non ha parole")
            self.concepts[name] = Concept(
                name=name, label=str(e.get("label") or name), tracked=bool(e.get("tracked", True)),
                words=tuple(normalise(w) for w in e.get("words") or []),
                all_of=tuple(tuple(normalise(w) for w in group) for group in e.get("all_of") or []),
                allows=tuple(allows), replaces=tuple(e.get("replaces") or []),
                offer=str(e.get("offer") or ""), persona=e.get("persona"))
        for c in self.concepts.values():
            for other in tuple(a for a in c.allows if a != ALL) + c.replaces:
                if other not in self.concepts:
                    raise ValueError(f"lexicon: {c.name} nomina un concetto sconosciuto: {other!r}")
        self.routing: Dict[str, Tuple[str, ...]] = {
            who: tuple(normalise(w) for w in (e or {}).get("words") or [])
            for who, e in (data.get("routing") or {}).items()}

    @classmethod
    def load(cls, path: Optional[str] = None) -> "Lexicon":
        with open(path or DEFAULT_PATH, encoding="utf-8") as fh:
            return cls(yaml.safe_load(fh) or {})

    @staticmethod
    def _hits(text: str, words) -> List[str]:
        return [w for w in words if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", text)]

    def read(self, question: str) -> Reading:
        text = normalise(question)
        r = Reading(question=question)
        replaced: set = set()
        for c in self.concepts.values():
            hits = self._hits(text, c.words)
            if c.all_of:
                groups = [self._hits(text, g) for g in c.all_of]
                if all(groups):
                    hits = hits + [w for g in groups for w in g]
                elif not c.words:
                    hits = []
            if not hits:
                continue
            r.found.append(c.name)
            r.words[c.name] = hits
            replaced.update(c.replaces)
        r.found = [n for n in r.found if n not in replaced]
        allowed: set = set()
        for name in r.found:
            c = self.concepts[name]
            if not c.tracked:
                r.not_tracked.append(name)
                continue
            if ALL in c.allows:
                r.any_measure = True
            else:
                allowed.update(c.allows)
            if c.persona and c.persona not in r.personas:
                r.personas.append(c.persona)
        r.allowed = frozenset(allowed)
        if r.not_tracked and r.any_measure:
            # "l'andamento degli incassi": the general word describes the thing that is not measured.
            # It does not open the answer to every measure.
            r.any_measure = False
            r.found = [n for n in r.found if ALL not in self.concepts[n].allows]
        for who, words in self.routing.items():
            hits = self._hits(text, words)
            if hits:
                r.routing[who] = hits
        return r

    def label(self, concept: str) -> str:
        c = self.concepts.get(concept)
        return c.label if c else concept

    def offer(self, concept: str) -> str:
        c = self.concepts.get(concept)
        return c.offer if c else ""


_DEFAULT: Optional[Lexicon] = None


def default() -> Lexicon:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Lexicon.load()
    return _DEFAULT


SALES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lexicon_sales_it.yaml")
_WITH: Dict[Tuple[str, ...], Lexicon] = {}


def for_capabilities(capabilities=None) -> Lexicon:
    """The base lexicon, with the overlay of each module the tenant has ("sales": lexicon_sales_it.yaml).
    A concept of the overlay replaces the base concept of the same name; the others are added."""
    caps = tuple(sorted(c for c in (capabilities or ()) if c == "sales"))
    if not caps:
        return default()
    if caps not in _WITH:
        with open(DEFAULT_PATH, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        with open(SALES_PATH, encoding="utf-8") as fh:
            extra = yaml.safe_load(fh) or {}
        data = dict(data)
        data["concepts"] = dict(data.get("concepts") or {}, **(extra.get("concepts") or {}))
        _WITH[caps] = Lexicon(data)
    return _WITH[caps]


def read(question: str) -> Reading:
    return default().read(question)
