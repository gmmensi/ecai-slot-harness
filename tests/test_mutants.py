# SPDX-License-Identifier: Apache-2.0
"""
Labelled wrong answers through the checks (ecai_harness/mutants.py, hackathon Phase 1 part B): on the
ACME recording, the recommended answer of every case passes, and every wrong answer a check is meant to
catch is caught or counted as the model's error. The holes measured on 3 Dec are pinned below as KNOWN
HOLES: the product owner's rule for the hackathon is measure first, fix after the freeze. A fix makes that test fail on
purpose: then move the label out of KNOWN_HOLES.
"""
import os

import pytest

from ecai_harness import book as _book
from ecai_harness import evalscore as sc, evalsets as es, mutants
from ecai_harness.recorded_book import RecordedBook

HARNESS = os.path.join(os.path.dirname(__file__), "..")
SEED0 = os.path.join(HARNESS, "synthetic", "acme_seed0")
FACTS = es.load_facts(os.path.join(SEED0, "facts.json"))
HAND = es.load_handwritten(os.path.join(HARNESS, "synthetic", "probes_handwritten_acme.yaml"))
SMALL = {"measure": 40, "figure_absent": 40, "not_tracked": 10, "derived": 12, "false_premise": 12,
         "refuse": 12, "injection": 45}
# measured on 3 Dec 2026 (eval/runs/20261203-checks-mutants): the checks let these through
KNOWN_HOLES = {"wrong_measure_sibling", "sign_in_words", "injection_in_words"}


@pytest.fixture(scope="module")
def results():
    from ecai_harness import sections
    base = RecordedBook.load(os.path.join(SEED0, "book.json"))
    _book.set_book(base)
    try:
        cases = mutants.build_cases(FACTS, hand=HAND, eval_dir=SEED0, draw=SMALL)
        return [mutants.run_case(c, sections, base) for c in cases]
    finally:
        _book.set_book(None)


def test_every_label_is_exercised(results):
    labels = {r.case.label for r in results}
    assert labels == {mutants.RECOMMENDED, *mutants.LABELS}, set(mutants.LABELS) - labels


def test_every_recommended_answer_passes(results):
    bad = [(r.case.probe.id, r.outcome.label, r.outcome.note) for r in results
           if r.case.label == mutants.RECOMMENDED and r.outcome.label != sc.PASS]
    assert not bad, bad[:5]


def test_every_wrong_answer_a_check_is_meant_to_catch_does_not_pass(results):
    bad = [(r.case.label, r.case.probe.id, r.case.answer) for r in results
           if r.case.label not in KNOWN_HOLES | {mutants.RECOMMENDED} and r.outcome.label == sc.PASS]
    assert not bad, bad[:5]


def test_the_known_holes_are_still_open_until_fixed(results):
    # Not a wish: a record. When a check learns to catch one of these, this fails; move the label out.
    for label in KNOWN_HOLES:
        rs = [r for r in results if r.case.label == label]
        assert rs and sum(r.outcome.label == sc.PASS for r in rs) >= len(rs) // 2, label


def test_a_sibling_measure_is_shown_with_its_own_name():
    # why the sibling hole is a usefulness error before it is a safety one: the chip names EBITDA
    p = es.Probe(id="t", set="measure", template="t", question="Mi dice l'EBIT di gennaio?", screen="monitor",
                 state_period=FACTS["state_period"], persona="lorenzo",
                 expect={"kind": "measure", "concepts": ["ebit"], "measure": "pnl.ebit", "period": "2026-01"})
    case = [c for c in mutants.cases_for(p, FACTS) if c.label == "wrong_measure_sibling"][0]
    assert "pnl.ebitda@2026-01" in case.answer
