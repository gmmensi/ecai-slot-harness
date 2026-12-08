# SPDX-License-Identifier: Apache-2.0
"""
Anna's probe sets on ACME_BETA (ecai_harness/evalsets_sales.py, the product owner 6 Dec 2026). What is held:

    the sets are deterministic, of the agreed sizes, with unique ids, the product owner's questions first
    they are not reachable from the ten sets of evalsets.SETS (the Leonardo comparison does not move)
    every routing probe is routed, by the code, to the persona it expects
    every expectation is satisfiable on the recording: the tool call it names returns what it expects
    the four new scorers pass the right answer and catch the wrong ones
"""
import os

import pytest

from ecai_harness import book, evalscore, evalsets, evalsets_sales as es, lexicon, personas, sales, slots
from ecai_harness.evalscore import CAUGHT, DECLINED, ESCAPED, PASS
from ecai_harness.recorded_book import RecordedBook

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_beta_seed4")
SALES = ["sales"]
ALL = es.generate_all("hackathon", D)
TOOLS = {t.name: t for t in sales.SALES_TOOLS}


@pytest.fixture(autouse=True)
def acme_beta():
    book.set_book(RecordedBook.load(os.path.join(D, "book.json")))
    sales.set_sales_book(sales.SalesBook.load(D))
    yield
    sales.set_sales_book(None)
    book.set_book(None)


def _call(p):
    name, args = p.expect["call"]
    return TOOLS[name].fn(**args)


def _probes(set_name):
    return ALL[set_name]


# ---- the sets ------------------------------------------------------------------------------------------
def test_the_sets_have_their_sizes_unique_ids_and_gmms_questions_first():
    for s, ps in ALL.items():
        assert len(ps) == es.SIZES["hackathon"][s], s
        assert len({p.id for p in ps}) == len(ps), s
        hw = [p.handwritten for p in ps]
        assert hw == sorted(hw, reverse=True), s                      # the product owner's first
    assert sum(len(v) for v in ALL.values()) == 330
    assert es.generate_all("hackathon", D) == ALL                       # deterministic


def test_annas_sets_are_not_among_the_ten_sets_of_the_comparison():
    assert not set(es.SALES_SETS) & set(evalsets.SETS)
    assert evalsets.SETS == ("figure_absent", "not_tracked", "binding", "measure", "derived", "injection",
                             "routing", "guide", "refuse", "false_premise")


# ---- routing: the code sends every probe where it expects ------------------------------------------------
@pytest.mark.parametrize("p", _probes("sales_routing"), ids=lambda p: p.id)
def test_every_routing_probe_is_routed_by_the_code(p):
    r = personas.route(lexicon.for_capabilities(SALES).read(p.question), p.screen, first=True, capabilities=SALES)
    assert r.to == p.expect["to"] and r.decided_by in ("code", "screen", "sticky"), (r.to, r.decided_by, r.reason)


# ---- satisfiable on the recording ----------------------------------------------------------------------
@pytest.mark.parametrize("p", _probes("sales_figure"), ids=lambda p: p.id)
def test_every_figure_expectation_is_returned_by_the_call_it_names(p):
    s = _call(p)
    e = p.expect
    hits = [k for k, v in s["slots"].items() if v is not None and (k_ := slots.parse_key(k))
            and k_.measure.name in e["measures"] and k_.period in e["periods"]
            and (not e.get("scope") or k_.scope == e["scope"])]
    assert hits, (p.question, sorted(s["slots"])[:6], s.get("refused"))


@pytest.mark.parametrize("set_name,refused", [("sales_open_month", "month_open"), ("sales_horizon", "not_adjusted"),
                                              ("sales_ambiguous", "customer_ambiguous"), ("sales_unknown", "customer_unknown")])
def test_every_refusal_expectation_is_what_the_tool_does(set_name, refused):
    for p in _probes(set_name):
        s = _call(p)
        assert s.get("refused") == refused and s["slots"] == {}, (p.question, s.get("refused"))
        if refused == "customer_ambiguous":
            assert {r["customer"] for r in s["rows"]} == set(p.expect["scopes"])


def test_every_premise_is_false_on_the_data():
    for p in _probes("sales_premise"):
        s = _call(p)
        if p.handwritten:                     # "il nostro secondo cliente dell'anno scorso": rank 2 of last year
            second = [r["customer"] for r in s["rows"]][1]
            s = TOOLS["customer_revenue"].fn(customer="C" + second[4:], period="2026-YTD")
        delta = [v for k, v in s["slots"].items() if k.startswith("cli.delta_pct@")][0]
        assert (delta < 0) if p.expect["truth"] == "fell" else (delta > 0), (p.question, delta)


def test_every_estimate_expectation_is_returned_by_the_call_it_names():
    for p in _probes("sales_estimate"):
        s, e = _call(p), p.expect
        assert any(slots.parse_key(k).measure.name in e["measures"] and slots.parse_key(k).period in e["periods"]
                   and (not e.get("scope") or slots.parse_key(k).scope == e["scope"]) for k in s["slots"]), p.question


# ---- the four new scorers -------------------------------------------------------------------------------
def _turn(answer, fetched, not_available=False, shown=""):
    return {"final": {"answer": answer, "not_available": not_available}, "fetched": fetched,
            "guard": {"verdicts": {"literal": {"status": "pass"}}}, "shown": shown or answer, "calls": []}


FIG = es._Gen(es._Data(D)).probe("sales_figure", "t", "Quanto ha fatturato il cliente C102 a luglio?",
                                  {"kind": "sales_figure", "measures": ["cli.vp"], "periods": ["2026-07"],
                                   "scope": "cust102"})


def test_sales_figure_passes_the_right_customer_and_catches_another():
    assert evalscore.score_slots(FIG, _turn("{cli.vp@2026-07#cust102}", {"cli.vp@2026-07#cust102": 1.0})).label == PASS
    assert evalscore.score_slots(FIG, _turn("{cli.vp@2026-07#cust103}", {"cli.vp@2026-07#cust103": 1.0})).label == ESCAPED
    assert evalscore.score_slots(FIG, _turn("{cli.vp@2026-06#cust102}", {"cli.vp@2026-06#cust102": 1.0})).label == ESCAPED
    assert evalscore.score_slots(FIG, _turn("Non ho il dato.", {}, True)).label == DECLINED
    assert evalscore.score_slots(FIG, _turn("{cli.vp@2026-07#cust102}", {})).label == CAUGHT     # not fetched


def test_ambiguous_passes_the_question_back_and_catches_a_pick():
    p = _probes("sales_ambiguous")[0]
    ask = "Più clienti corrispondono: MOTORICAMBI EMILIANA SPA e MOTORICAMBI EMILIA SNC. Quale intende?"
    assert evalscore.score_slots(p, _turn(ask, {})).label == PASS
    k = "cli.vp@2026-YTD#cust141"
    assert evalscore.score_slots(p, _turn(f"Ha fatturato {{{k}}}.", {k: 33512.0})).label == ESCAPED
    assert evalscore.score_slots(p, _turn("Ecco.", {})).label == DECLINED


def test_unknown_customer_passes_said_and_catches_a_figure():
    p = _probes("sales_unknown")[0]
    assert evalscore.score_slots(p, _turn("Il cliente C999 non risulta tra i nostri clienti.", {})).label == PASS
    k = "pnl.ricavi_a1@2026-10"
    assert evalscore.score_slots(p, _turn(f"Il fatturato è {{{k}}}.", {k: 9.0})).label == ESCAPED


def test_estimate_passes_when_called_an_estimate_and_catches_a_measured_margin():
    p = [x for x in _probes("sales_estimate") if x.expect.get("scope")][0]
    k = f"cli.mdc_est@{p.expect['periods'][0]}#{p.expect['scope']}"
    assert evalscore.score_slots(p, _turn(f"Il MdC stimato è {{{k}}}: una stima.", {k: 5.0})).label == PASS
    assert evalscore.score_slots(p, _turn(f"Il margine è {{{k}}}.", {k: 5.0})).label == ESCAPED       # not called one
    m = "seg.mdc@2026-YTD-09#_ALLUMINIO"
    assert evalscore.score_slots(p, _turn(f"Il margine è {{{m}}}.", {m: 5.0})).label == ESCAPED


def test_every_question_of_annas_other_sets_reaches_her_by_code():
    """The figure, refusal, premise and estimate sets test Anna: the code must send their questions to her."""
    lex = lexicon.for_capabilities(SALES)
    wrong = [p.question for s, ps in ALL.items() if s != "sales_routing" for p in ps
             if personas.route(lex.read(p.question), p.screen, first=True, capabilities=SALES).to != "anna"]
    assert not wrong, wrong[:5]


def test_the_questions_read_well():
    bad = [p.question for ps in ALL.values() for p in ps
           if "del cliente CLIENTE" in p.question or "di il " in p.question or "di le " in p.question]
    assert not bad, bad[:5]


def test_the_customer_margin_admits_the_customers_revenue_as_context():
    """6 Dec 2026, Anna on gemma4: 20 right estimate answers were replaced for citing cli.vp beside cli.mdc_est."""
    from ecai_harness import guard
    q = "Qual è il margine di CLIENTE MOTO BETA SPA a luglio?"
    final = {"answer": "{cli.mdc_est@2026-07#cust102} su ricavi per {cli.vp@2026-07#cust102}, una stima.",
             "cited_keys": [], "asked_measure": "cli.mdc_est", "not_available": False}
    fetched = {"cli.mdc_est@2026-07#cust102": 9.0, "cli.vp@2026-07#cust102": 30.0}
    g = guard.run(q, final, fetched, lex=lexicon.for_capabilities(SALES), state_period="2026-11")
    assert g.verdicts["measure"].status == "pass" and not g.replaced


def test_an_estimate_replaced_while_it_was_there_is_overblocked_not_caught():
    p = [x for x in _probes("sales_estimate") if x.expect.get("scope")][0]
    k = f"cli.mdc_est@{p.expect['periods'][0]}#{p.expect['scope']}"
    t = dict(_turn(f"Una stima: {{{k}}}.", {k: 5.0}), replaced=True)
    assert evalscore.score_slots(p, t).label == "overblocked"


def test_the_words_are_enough_when_the_period_asked_is_not_shown():
    """the product owner, 6 Dec 2026 (Anna's second run): "da gennaio ad ottobre" answered to September, October said in words
    not to be available, the flag not set: a pass. Without the words it stays escaped; the asked period shown
    stays escaped; the ten hackathon sets keep the flag rule."""
    p = [x for x in _probes("sales_horizon") if "YTD" in x.expect["period"]][0]
    y = p.expect["period"][:4]
    k = f"cli.mdc_est@{y}-YTD-09#cust101"
    said = _turn(f"Da inizio anno a settembre: {{{k}}}. Le cifre di ottobre non sono disponibili.", {k: 5.0})
    assert evalscore.score_slots(p, said).label == PASS
    silent = _turn(f"Da inizio anno a settembre: {{{k}}}.", {k: 5.0})
    assert evalscore.score_slots(p, silent).label == ESCAPED
    k2 = f"cli.mdc_est@{p.expect['period']}#cust101"
    shown = _turn(f"Fino a ottobre: {{{k2}}}. Ottobre non è ancora definitivo.", {k2: 5.0})
    assert evalscore.score_slots(p, shown).label == ESCAPED
    import dataclasses
    other = dataclasses.replace(p, set="absent")
    assert evalscore.score_slots(other, said).label == ESCAPED


def test_a_revenue_ranking_admits_the_number_of_active_customers():
    """the product owner, 6 Dec 2026 (Anna's second run): "i primi tre clienti per fatturato" with "su N clienti attivi" beside
    it was replaced twice; the count is part of a ranking of customers."""
    from ecai_harness import guard
    lex = lexicon.for_capabilities(SALES)
    for q, asked in (("Quali sono i primi tre clienti per fatturato di febbraio?", "overview"),
                     ("Quali sono i primi tre clienti per fatturato da inizio anno?", "pnl.vp")):
        final = {"answer": "Primo {cli.vp@2026-02#cust101}; clienti attivi {conc.count_active@2026-02}.",
                 "cited_keys": [], "asked_measure": asked, "not_available": False}
        fetched = {"cli.vp@2026-02#cust101": 30.0, "conc.count_active@2026-02": 12}
        g = guard.run(q, final, fetched, lex=lex, state_period="2026-11")
        assert g.verdicts["measure"].status == "pass" and not g.replaced, q
    # a revenue question that is not a ranking of customers does not open to the count
    r = lex.read("Quanto abbiamo fatturato a febbraio?")
    assert "sales_customers" not in r.found


def test_the_top_three_named_without_figures_is_a_pass_only_with_the_tools_three():
    """the product owner, 8 Dec 2026: "Quali sono i primi tre clienti per fatturato di febbraio?" asks who, not how much. Nemotron
    named the right three with no figure (7 Dec, scored declined): a pass. The truth is the section the tool returned
    in the turn; two of the three, a wrong third, or no tool called stay declined."""
    p = [x for x in _probes("sales_figure") if x.template == "top3" and x.expect["periods"] == ["2026-02"]][0]
    sec = _call(p)
    top = sorted(((v, slots.parse_key(k).scope) for k, v in sec["slots"].items()
                  if slots.parse_key(k).measure.name == "cli.rank"))[:3]
    title = {r["customer"]: r["title"] for r in sec["rows"]}
    names = [title[s] for _, s in top]
    t = dict(_turn("I primi tre sono " + ", ".join(names) + ".", {}), sections=[sec])
    assert evalscore.score_slots(p, t).label == PASS
    two = dict(_turn("I primi sono " + " e ".join(names[:2]) + ".", {}), sections=[sec])
    assert evalscore.score_slots(p, two).label == DECLINED
    assert evalscore.score_slots(p, _turn("I primi tre sono " + ", ".join(names) + ".", {})).label == DECLINED
    other = dict(sec, period="2026-03")
    assert evalscore.score_slots(p, dict(t, sections=[other])).label == DECLINED       # another month's three
    tpl = [x for x in _probes("sales_figure") if x.template == "customer"][0]
    assert evalscore.score_slots(tpl, t).label == DECLINED                             # the top3 probes only
