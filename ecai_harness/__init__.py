# SPDX-License-Identifier: Apache-2.0
"""
ecai_harness — a slot-based harness that keeps a local model's figures bound to values computed by
code, and an eval that scores what it lets through (see README.md and DESIGN.md).

    sections     a company's books, read as sections whose every figure has a KEY
    book         the interface the sections read through; recorded_book replays a recording
    slots, render, guard, loop, personas, prompt, toolbox, lexicon, periods, guide
                 the contract: keys, the renderer, the four checks, one question end to end
    evalsets, evalscore, evalrun
                 the probe sets, the scorer, the runner
    providers, policy, provenance, transcript
                 the model behind one interface, which model may run, where a run was made

The books in this repository are those of ACME S.r.l., a FICTITIOUS company: recorded once by the
engine that computed them (`synthetic/`), replayed here with no backend. They are the default Book.
"""
import os as _os

from . import book as _book

SEED0 = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "synthetic", "acme_seed0", "book.json"))


def _acme_seed0():
    from .recorded_book import RecordedBook
    return RecordedBook.load(SEED0)


_book.set_default(_acme_seed0)
