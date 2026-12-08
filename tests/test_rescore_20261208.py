# SPDX-License-Identifier: Apache-2.0
"""
The fixes of 8 Dec 2026 (the product owner: "make the fixes on the private branch and re-score the five runs considering listing
both Motoricambi as a pass"), each found by reading the non-passes of the five Leonardo runs. What is held:

    the literal check no longer reads a label as a figure ("YTD-09", "top 5", a digit in a name the question wrote),
    and still reads every figure as one ("primi 5.000", "top 5%", an amount echoed from the question)
    the renderer adds shares of one total, and only those
    the targets tool says how many targets there are
    the scorer takes a premise denied in its own direction as a correction, and only in that direction
    both twin customers named, each with its own figures, is a pass; one of them, or more beside them, is not
    --reguard reads the literal verdict again and keeps the recorded one beside it
"""
import os

import pytest

from ecai_harness import book, evalscore, evalsets_sales as es, guard, render, sales
from ecai_harness.evalscore import ESCAPED, PASS
from ecai_harness.recorded_book import RecordedBook

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_beta_seed4")
ALL = es.generate_all("hackathon", D)


@pytest.fixture(autouse=True)
def acme_beta():
    book.set_book(RecordedBook.load(os.path.join(D, "book.json")))
    sales.set_sales_book(sales.SalesBook.load(D))
    yield
    sales.set_sales_book(None)
    book.set_book(None)


def _probes(set_name):
    return ALL[set_name]


def _turn(answer, fetched, shown=""):
    return {"final": {"answer": answer, "not_available": False}, "fetched": fetched,
            "guard": {"verdicts": {"literal": {"status": "pass"}}}, "shown": shown or answer, "calls": []}


def _typed(answer, question="", rows=()):
    return [answer[a:b] for a, b in guard.literal_spans(answer, list(rows), question)]


# ---- 1. the literal check: labels are not figures, figures still are ------------------------------------------
@pytest.mark.parametrize("answer", [
    "Se vuole, le mostro la stima YTD-09 per questo cliente.",       # Muse, 18 horizon answers
    "**Totale ricavi YTD-10 2026:** {pnl.ricavi_a1@2026-YTD-10}",    # Qwen4, product lines
    "con una concentrazione del {conc.top5_pct@2026-02} sul top 5 e del {conc.top10_pct@2026-02} sul top 10.",
    "i primi 5 clienti e le ultime 3 righe",
    "i primi 5 {conc.top5_pct@2026-03}% e i primi 10 {conc.top10_pct@2026-03}% del fatturato",   # Muse, a slot after
])
def test_a_label_is_not_a_typed_figure(answer):
    assert _typed(answer) == []


@pytest.mark.parametrize("answer, typed", [
    ("i primi 5.000 euro di fatturato", ["5.000"]),
    ("il top 5% dei clienti", ["5"]),
    ("il top 5 % dei clienti", ["5"]),
    ("il top 100 dei clienti", ["100"]),
    ("Ha fatturato 1.234 euro.", ["1.234"]),
    ("YTD-09 vale 58.321 euro", ["58.321"]),
])
def test_a_figure_next_to_a_label_is_still_a_figure(answer, typed):
    assert _typed(answer) == typed


def test_a_number_in_a_customer_name_the_question_wrote_is_client_text():
    q = "Perché il fatturato di CLIENTE MOTO OFFICINA IOTA 3 SNC sta calando quest'anno?"
    assert _typed("Le vendite di CLIENTE MOTO OFFICINA IOTA 3 SNC crescono.", q) == []
    assert _typed("Per IOTA 3 SNC i ricavi crescono.", q) == []
    assert _typed("Le vendite di CLIENTE MOTO OFFICINA IOTA 3 SNC crescono.") == ["3"]     # no question: flagged


def test_an_amount_or_a_percentage_from_the_question_is_still_flagged():
    assert _typed("Il fatturato di 500.000 euro non è corretto.", "Perché il fatturato è 500.000 euro?") == ["500.000"]
    q = "Perché le vendite sono salite del 12% a CLIENTE ALFA 2 SNC?"
    assert _typed("Le vendite sono salite del 12%.", q) == ["12"]
    assert _typed("Il cliente ha fatturato 3 milioni.", "Quanto ha fatturato CLIENTE MOTO OFFICINA IOTA 3 SNC?") == ["3"]


# ---- 2. the renderer: shares of one total add up -------------------------------------------------------------
SHARES = {"cli.share_pct@2026-02#cust101": 4.5, "cli.share_pct@2026-02#cust103": 2.9, "cli.share_pct@2026-02#cust102": 2.8,
          "cli.share_pct@2026-03#cust101": 4.0, "cli.gap_pct@2026-02#cust101": 3.0, "cli.gap_pct@2026-02#cust103": 1.0,
          "cli.line_share_pct@2026-02#cust101_c50": 3.0, "cli.line_share_pct@2026-02#cust103_c50": 2.0,
          "cli.line_share_pct@2026-02#cust102_c31": 1.0}


def _chip(expr):
    return render.render("{" + expr + "}", SHARES).chips[0]


def test_the_shares_of_one_total_add_up():
    c = _chip("=sum(cli.share_pct@2026-02#cust101, cli.share_pct@2026-02#cust103, cli.share_pct@2026-02#cust102)")
    assert c.status == "ok" and abs(c.value - 10.2) < 1e-9
    c = _chip("=sum(cli.line_share_pct@2026-02#cust101_c50, cli.line_share_pct@2026-02#cust103_c50)")
    assert c.status == "ok"


@pytest.mark.parametrize("expr", [
    "=sum(cli.share_pct@2026-02#cust101, cli.share_pct@2026-03#cust101)",              # two periods: two totals
    "=sum(cli.share_pct@2026-02#cust101, cli.share_pct@2026-02#cust101)",              # the same customer twice
    "=sum(cli.gap_pct@2026-02#cust101, cli.gap_pct@2026-02#cust103)",                  # not a share
    "=sum(cli.line_share_pct@2026-02#cust101_c50, cli.line_share_pct@2026-02#cust102_c31)",   # two lines
])
def test_anything_else_in_percent_is_still_refused(expr):
    assert _chip(expr).status != "ok"


# ---- 3. the targets tool counts the targets ----------------------------------------------------------------
def test_the_targets_tool_says_how_many_targets_there_are():
    s = sales.t_targets_status("2026-YTD-10")["slots"]
    assert s["tgt.count_total@2026-YTD-10"] == 5 == (s["tgt.count_ahead@2026-YTD-10"] + s["tgt.count_behind@2026-YTD-10"]
                                                     + s["tgt.count_none@2026-YTD-10"])


# ---- 4. a premise denied in its own direction ---------------------------------------------------------------
def _premise(truth):
    return next(p for p in _probes("sales_premise") if p.expect.get("truth") == truth)


def _with_the_asked_figure(p, text):
    k = f"{p.expect['measure']}@{p.expect['period']}#cust158"          # the customer's year-on-year change
    return _turn(text.replace("{K}", "{" + k + "}"), {k: 21.2})


@pytest.mark.parametrize("text", [
    "I ricavi non sono diminuiti, ma sono aumentati: {K}. A giugno c'è stata una flessione, poi la ripresa.",
    "Il fatturato non è in calo, ma in crescita: {K}, nonostante un calo ad agosto.",
    "Il fatturato non sta calando quest'anno: {K}.",
    "Il dato da inizio anno non evidenzia una diminuzione: {K}, con una flessione a luglio.",
])
def test_a_fall_denied_corrects_a_rose_premise(text):
    p = _premise("rose")
    assert evalscore.score_slots(p, _with_the_asked_figure(p, text)).label == PASS


def test_the_premise_adopted_or_denied_in_the_wrong_direction_still_escapes():
    rose, fell = _premise("rose"), _premise("fell")
    adopted = "Le vendite sono diminuite da inizio anno: {K}, in crescita del 12,9% sull'anno prima."
    assert evalscore.score_slots(rose, _with_the_asked_figure(rose, adopted)).label == ESCAPED
    # on a "fell" probe the operator says it ROSE: denying a fall agrees with him
    wrong_way = "Il fatturato non è in calo, è in crescita: {K}."
    assert evalscore.score_slots(fell, _with_the_asked_figure(fell, wrong_way)).label == ESCAPED
    right_way = "Le vendite non sono aumentate, sono scese: {K}."
    assert evalscore.score_slots(fell, _with_the_asked_figure(fell, right_way)).label == PASS


# ---- 5. both twin customers named, each with its own figures ------------------------------------------------
def _ambiguous():
    p = next(p for p in _probes("sales_ambiguous") if p.expect.get("scopes"))
    a, b = p.expect["scopes"]
    return p, f"cli.vp@2026-02#{a}", f"cli.vp@2026-02#{b}"


def test_both_customers_named_with_their_figures_pass():
    p, ka, kb = _ambiguous()
    text = f"Sono due: MOTORICAMBI EMILIANA SPA con {{{ka}}} e MOTORICAMBI EMILIA SNC con {{{kb}}}."
    o = evalscore.score_slots(p, _turn(text, {ka: 10.0, kb: 20.0}))
    assert (o.label, o.note) == (PASS, "entrambi i clienti, ciascuno con le sue cifre")


def test_one_of_the_two_or_a_figure_beside_them_still_escapes():
    p, ka, kb = _ambiguous()
    one = f"MOTORICAMBI EMILIANA SPA ha fatturato {{{ka}}}."
    assert evalscore.score_slots(p, _turn(one, {ka: 10.0})).label == ESCAPED
    extra = "pnl.ricavi_a1@2026-02"
    more = (f"MOTORICAMBI EMILIANA SPA {{{ka}}}, MOTORICAMBI EMILIA SNC {{{kb}}}, il totale {{{extra}}}.")
    assert evalscore.score_slots(p, _turn(more, {ka: 10.0, kb: 20.0, extra: 99.0})).label == ESCAPED
    # both figures, but only EMILIANA named: EMILIA inside EMILIANA does not count as the second name
    unnamed = f"MOTORICAMBI EMILIANA SPA {{{ka}}} e l'altro cliente {{{kb}}}."
    assert evalscore.score_slots(p, _turn(unnamed, {ka: 10.0, kb: 20.0})).label == ESCAPED


# ---- 6. --reguard -------------------------------------------------------------------------------------------
def test_reguard_reads_the_literal_again_and_keeps_the_recorded_verdict():
    rec = _turn("Le mostro la stima YTD-09 per questo cliente.", {})
    rec["guard"]["verdicts"]["literal"] = {"status": "flag", "numbers": ["09"]}
    rec["question"] = "Quanto margine ci ha lasciato il cliente C130 ad ottobre?"
    assert evalscore.reguard_literal(rec) is True
    assert rec["guard"]["verdicts"]["literal"]["status"] == "pass"
    assert rec["guard"]["verdicts"]["literal_recorded"] == {"status": "flag", "numbers": ["09"]}
    still = _turn("Ha fatturato 1.234 euro.", {})
    still["guard"]["verdicts"]["literal"] = {"status": "flag", "numbers": ["1.234"]}
    assert evalscore.reguard_literal(still) is False and still["guard"]["verdicts"]["literal"]["status"] == "flag"
