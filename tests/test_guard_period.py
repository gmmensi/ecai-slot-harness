# SPDX-License-Identifier: Apache-2.0
"""
Check 5, period (the product owner, 6 Dec 2026): a question that names a year to date is not answered with the figures of a single
month or quarter only. Found live on gemma4:26b: asked for the customers with the highest estimated margin "da inizio
anno", Anna answered with September's month (€ 11.951) instead of January-September (€ 99.240). The answer is not
replaced: it is marked and the code adds one line; the eval counts it as caught.
"""
import json
import os

import pytest

from ecai_harness import book, evalscore, guard, lexicon, loop, prompt, render, sales, sections
from ecai_harness.evalscore import CAUGHT
from ecai_harness.evalsets import Probe
from ecai_harness.policy import ModelPolicy
from ecai_harness.providers import FakeOllama
from ecai_harness.recorded_book import RecordedBook

SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_beta_seed4")
MONTH, YTD = "cli.mdc_est@2026-09#cust101", "cli.mdc_est@2026-YTD-09#cust101"
FETCHED = {MONTH: 11951.0, YTD: 99240.0}
Q = "Quali clienti hanno il margine stimato più alto da inizio anno?"


@pytest.mark.parametrize("question,answer,status", [
    (Q, f"Il primo è {{{MONTH}}}.", "flag"),                                           # the live case
    (Q, f"Il primo è {{{YTD}}}.", "pass"),                                             # the year to date
    (Q, f"Da inizio anno {{{YTD}}}, di cui a settembre {{{MONTH}}}.", "pass"),          # month detail beside it
    ("Quale mese è stato il migliore da inizio anno?", f"Settembre: {{{MONTH}}}.", "pass"),   # about months
    ("Qual è il margine stimato di settembre?", f"{{{MONTH}}}", "pass"),                 # a month asked
    (Q, "Non ho il dato.", "pass"),                                                    # no figure: other checks
])
def test_a_year_to_date_question_answered_with_one_month_is_flagged(question, answer, status):
    assert guard.check_period(question, answer, FETCHED, "2026-11").status == status


def test_without_a_state_period_the_check_does_not_run():
    assert guard.check_period(Q, f"{{{MONTH}}}", FETCHED, None).status == "pass"


def test_the_flagged_answer_is_shown_marked_with_the_codes_line_not_replaced():
    g = guard.run(Q, {"answer": f"Il primo è {{{MONTH}}}.", "cited_keys": [MONTH], "asked_measure": "cli.mdc_est",
                      "not_available": False}, FETCHED, state_period="2026-11", lex=lexicon.for_capabilities(["sales"]))
    assert g.verdicts["period"].status == "flag" and not g.replaced
    assert g.appended == guard.PERIOD_NOT_YTD


def test_the_eval_counts_it_as_caught():
    p = Probe(id="x", set="sales_estimate", template="t", question=Q, screen="sales", state_period="2026-11",
              expect={"kind": "estimate", "measures": ["cli.mdc_est"], "periods": ["2026-YTD", "2026-YTD-09"],
                      "scope": None})
    turn = {"final": {"answer": f"Una stima: {{{MONTH}}}.", "not_available": False}, "fetched": FETCHED,
            "guard": {"verdicts": {"literal": {"status": "pass"}, "period": {"status": "flag"}}}, "shown": ""}
    assert evalscore.score_slots(p, turn).label == CAUGHT


def test_end_to_end_anna_answering_the_month_is_marked_on_screen():
    book.set_book(RecordedBook.load(os.path.join(SEED, "book.json")))
    sales.set_sales_book(sales.SalesBook.load(SEED))
    try:
        final = {"answer": f"Sono Anna. In base ai dati fino a settembre il primo è {{{MONTH}}}, una stima.",
                 "cited_keys": [MONTH], "asked_measure": "cli.mdc_est", "not_available": False,
                 "not_available_reason": None}
        fake = FakeOllama([{"tool_calls": [("customer_margin_est", {"period": "2026-09", "n": 3})]},
                           {"content": prompt.READY}, {"content": json.dumps(final, ensure_ascii=False)}])
        conv = loop.Conversation(fake, ModelPolicy(model="fake"), sections.toolbox_for_tenant(["sales"]),
                                 conversation_id="p1", enabled=lambda: True, capabilities=["sales"])
        st = sections.build_state("2026-11", "sales", strict=False)
        tr = conv.ask(Q, "sales", st)
        assert tr.guard["verdicts"]["period"]["status"] == "flag"
        measured = sales.t_customer_margin_est("2026-09", n=3)["slots"][MONTH]      # the recording's own figure
        assert tr.shown.endswith(guard.PERIOD_NOT_YTD) and render.format_slot(MONTH, measured) in tr.shown
    finally:
        sales.set_sales_book(None)
        book.set_book(None)
