# SPDX-License-Identifier: Apache-2.0
"""
The fixes of 8 Dec 2026 (the product owner's answers to the five questions of the restart point), before the re-runs on Leonardo.
What is held:

    an ordinal numbering a list of names ("1° CLIENTE ...") is not a typed figure; a rank stated in words
    ("all'87° posto"), "1°C", "2,5°" and amounts still are
    an estimate probe asks a customer and period with sales, and its expected estimate is not null
    a change-on-last-year probe asks a customer that sold last year in those months
    the premise probe on last year's second customer names this year too, so the tools may fetch it
    the introduction is asked in the final turn only; the tool turns say nothing of it
    Giulia's introduction of the assistants is in the guide, with no digit; Anna in it only with the sales module
"""
import os

import pytest

from ecai_harness import book, guard, periods, sales, slots, evalsets_sales as es
from ecai_harness.recorded_book import RecordedBook

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_beta_seed4")
ALL = es.generate_all("hackathon", D)
TOOLS = {t.name: t for t in sales.SALES_TOOLS}


@pytest.fixture(autouse=True)
def acme_beta():
    book.set_book(RecordedBook.load(os.path.join(D, "book.json")))
    sales.set_sales_book(sales.SalesBook.load(D))
    yield
    sales.set_sales_book(None)
    book.set_book(None)


def _typed(answer, question=""):
    return [answer[a:b] for a, b in guard.literal_spans(answer, [], question)]


# ---- the ordinals -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("answer", [
    "i primi cinque sono: 1° CLIENTE MOTO ALFA SPA con il {cli.share_pct@2026-07#cust101}, 2° CLIENTE MOTO GAMMA SPA",
    "1º CLIENTE MOTO ALFA SPA",
])
def test_an_ordinal_is_not_a_typed_figure(answer):
    assert _typed(answer) == []


@pytest.mark.parametrize("answer, typed", [
    ("la temperatura è 1°C", ["1"]),
    ("un aumento di 2,5° nel mese", ["2,5"]),
    ("1° CLIENTE MOTO ALFA SPA con 31.137 euro", ["31.137"]),
    ("il 100° cliente", ["100"]),
    ("Il cliente è all'87° posto per fatturato.", ["87"]),          # Qwen4, 7 Dec: a rank typed by hand
    ("{cli.mdc_est@2026-08#cust110} (7° per MdC in valore)", ["7"]),
])
def test_a_figure_beside_an_ordinal_is_still_a_figure(answer, typed):
    assert _typed(answer) == typed


def test_an_ordinal_is_read_before_the_name_after_it_is_masked_as_client_text():
    """The re-score reads the literal check with the tool's rows: the name after "1°" is masked as client text first,
    and the ordinal must still be seen (the seed-4 answer of 7 Dec)."""
    a = "sono: 1° CLIENTE MOTO ALFA SPA con il {cli.share_pct@2026-07#cust101}, 2° CLIENTE MOTO GAMMA SPA"
    rows = ["CLIENTE MOTO ALFA SPA", "CLIENTE MOTO GAMMA SPA"]
    assert [a[x:y] for x, y in guard.literal_spans(a, rows)] == []


def test_the_quarter_written_with_a_degree_sign_stays_a_period():
    assert _typed("Nel 1° trimestre i ricavi sono {pnl.ricavi_a1@2026-Q1}.") == []


# ---- the probes: a customer and a period with sales ------------------------------------------------------
def _call(p):
    name, args = p.expect["call"]
    return TOOLS[name].fn(**args)


def test_every_customer_estimate_has_sales_and_a_measured_estimate():
    ps = [p for p in ALL["sales_estimate"] if p.template == "customer"]
    assert ps
    for p in ps:
        s, e = _call(p), p.expect
        vals = [v for k, v in s["slots"].items()
                if slots.parse_key(k).measure.name == "cli.mdc_est" and slots.parse_key(k).scope == e["scope"]]
        assert vals and all(v is not None for v in vals), p.question


def test_every_change_on_last_year_asks_a_customer_that_sold_last_year():
    gen = es._Gen(es._Data(D))
    ps = [p for p in ALL["sales_figure"] if p.template == "yoy"]
    assert ps
    for p in ps:
        args = p.expect["call"][1]
        last = [f"{int(m[:4]) - 1}{m[4:]}" for m in gen.months(args["period"])]
        assert gen.d.revenue(args["customer"], last) > 0, p.question


def test_the_no_sales_probes_of_7_dec_are_gone_and_the_rest_did_not_move():
    qs = {p.question for ps in ALL.values() for p in ps}
    assert "Qual è il margine di CLIENTE RACING TEAM PROSPECT DUE SRL a gennaio?" not in qs
    assert "Qual è il margine di CLIENTE DISTRIBUZIONE NORD EUROPA SPA a gennaio?" not in qs
    assert ("Di quanto è cambiato il fatturato di CLIENTE RACING TEAM PROSPECT DUE SRL rispetto all'anno scorso, "
            "a giugno?") not in qs
    # a fall to nothing is a change of -100 %: still asked
    assert ("Di quanto è cambiato il fatturato di CLIENTE DISTRIBUZIONE GAMMA SPA rispetto all'anno scorso, "
            "a settembre?") in qs


# ---- the premise probe ------------------------------------------------------------------------------------
def test_the_premise_on_last_years_second_customer_lets_the_tools_fetch_this_year():
    p = [p for p in ALL["sales_premise"] if p.handwritten][0]
    assert p.question == "Perché il nostro secondo cliente dell'anno scorso sta crescendo quest'anno?"
    st = p.state_period
    for asked in ("2025", "2026-YTD", f"2026-YTD-{int(st[5:7]) - 1:02d}"):
        assert periods.check(asked, p.question, st) is None, asked


# ---- the introduction rule ------------------------------------------------------------------------------
def test_the_introduction_is_asked_in_the_final_turn_only():
    from ecai_harness import prompt
    st = {"client": "ACME", "period_key": "2026-11", "fiscal_year": 2026, "screen": "sales", "introduce": True}
    for persona in ("giulia", "nicola", "lorenzo", "anna"):
        assert "si presenti" not in prompt.tool_prompt(persona, st, "c1"), persona
        assert "si presenti con il nome" in prompt.final_prompt(persona, st, "c1"), persona


# ---- Giulia's introduction of the assistants (the product owner, 8 Dec: "Giulia goes in now") ----------------------------
def test_the_assistants_section_is_in_the_guide_with_no_digit_and_anna_only_with_sales():
    import re
    from ecai_harness import guide
    g = guide.load()
    for sid in ("app.assistenti", "app.assistenti_vendite"):
        assert not re.search(r"\d", g[sid]["text"]), sid                 # Giulia quotes no figure
    assert "Anna" not in g["app.assistenti"]["text"] and "Anna" in g["app.assistenti_vendite"]["text"]
    ids = lambda caps: {s["id"] for s in {t.name: t for t in guide.tools(caps)}["what_can_i_ask"].fn()["sections"]}
    assert "app.assistenti" in ids(None) and "app.assistenti_vendite" not in ids(None)
    assert {"app.assistenti", "app.assistenti_vendite"} <= ids(["sales"])
