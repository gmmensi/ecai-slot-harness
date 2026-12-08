# SPDX-License-Identifier: Apache-2.0
"""
Anna, the fourth persona (the product owner, 6 Dec 2026; docs/hackathon/CONTRACT_AMENDMENT_ANNA_20261206.md), on ACME_BETA S.r.l.
(fictitious). What is held:

    without the sales module nothing changes: no Anna in the routing, the guide, the hand-over, the toolbox,
        Giulia's routing prompt or its schema (so ACME and the Leonardo comparison see exactly what they saw)
    with it, the top line is Anna's and the margin down Lorenzo's, decided by the code; a hand-over is one line
    her tool set is the amendment's seven, under the measured limit of nine
    end to end, with a scripted model: she answers from her tools and the guard passes her keys
"""
import json
import os

import pytest

from ecai_harness import book, guide, lexicon, loop, personas, prompt, render, sales, sections
from ecai_harness.policy import ModelPolicy
from ecai_harness.providers import FakeOllama
from ecai_harness.recorded_book import RecordedBook

SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_beta_seed4")
SALES = ["sales"]


@pytest.fixture(autouse=True)
def acme_beta():
    book.set_book(RecordedBook.load(os.path.join(SEED, "book.json")))
    sales.set_sales_book(sales.SalesBook.load(SEED))
    yield
    sales.set_sales_book(None)
    book.set_book(None)


def _route(question, screen, current=None, caps=None):
    return personas.route(lexicon.for_capabilities(caps).read(question), screen, current=current, capabilities=caps)


# ---- without the sales module: nothing changes ----------------------------------------------------------
@pytest.mark.parametrize("caps", [None, []])
def test_without_the_sales_module_anna_does_not_exist_for_the_tenant(caps):
    assert personas.colleagues(caps) == ("nicola", "lorenzo")
    assert _route("Quanto abbiamo fatturato a luglio rispetto a giugno?", "monitor", caps=caps).to == "lorenzo"
    assert personas.in_charge("sales", caps) == "giulia"
    names = sections.toolbox(caps).names()
    assert not set(names) & {t.name for t in sales.SALES_TOOLS}
    g = {t.name: t for t in guide.tools(caps)}
    assert [c["name"] for c in g["what_can_i_ask"].fn()["colleagues"]] == ["Nicola", "Lorenzo"]
    assert g["hand_over"].properties["to"]["enum"] == ["nicola", "lorenzo"]
    assert not {"colleghi.anna", "modulo.vendite"} & set(g["guide_section"].properties["id"]["enum"])
    assert "anna" not in prompt.route_prompt("c1", caps)
    assert prompt.route_schema(caps) == prompt.ROUTE_SCHEMA
    assert prompt.ROUTE_SCHEMA["properties"]["to"]["enum"] == ["giulia", "nicola", "lorenzo"]


def test_giulia_cannot_route_to_anna_for_a_tenant_without_her():
    r = personas.routed_by_giulia({"to": "anna", "reason": "vendite"},
                                  personas.Route(to="giulia", decided_by="giulia", reason="", from_="giulia"))
    assert r.to == "giulia" and not r.handover


# ---- with the sales module: who answers ------------------------------------------------------------------
@pytest.mark.parametrize("question,screen,current,to", [
    ("Quanto abbiamo fatturato a luglio rispetto a giugno?", "monitor", None, "anna"),     # the top line
    ("Quali sono i nostri clienti principali da inizio anno?", "other", None, "anna"),
    ("Come stanno andando i clienti target?", "sales", None, "anna"),
    ("Qual è il margine di contribuzione da inizio anno?", "sales", None, "lorenzo"),       # the margin down
    ("Qual è stato l'EBITDA da inizio anno?", "sales", None, "lorenzo"),
    ("Quali clienti hanno il margine stimato più alto?", "monitor", "lorenzo", "anna"),      # MdC stimato is hers
    ("Ricavi e margine di luglio?", "monitor", "lorenzo", "lorenzo"),                        # both: stays
    ("Ricavi e margine di luglio?", "sales", "anna", "anna"),
    ("Ricavi e margine di luglio?", "other", "giulia", "lorenzo"),
    ("Cosa manca per chiudere il mese?", "sales", "anna", "nicola"),                          # the close: Nicola
])
def test_with_the_sales_module_the_top_line_is_annas_and_the_margin_down_lorenzos(question, screen, current, to):
    assert _route(question, screen, current, SALES).to == to


def test_the_hand_over_to_anna_is_one_line_said_by_the_one_who_hands_over():
    r = _route("Quali clienti hanno il margine stimato più alto?", "monitor", "lorenzo", SALES)
    assert r.handover and r.from_ == "lorenzo"
    assert r.line == "La metto in contatto con Anna, che segue i clienti e le vendite."


def test_her_tools_are_the_amendments_seven_under_the_measured_limit():
    names = sections.toolbox_for("anna", "sales", SALES).names()
    assert names == ["revenue_by_line", "customer_revenue", "top_customers", "customer_detail",
                     "targets_status", "line_by_customer", "customer_margin_est"]
    from ecai_harness.toolbox import MAX_TOOLS_PER_SCREEN
    assert len(names) <= MAX_TOOLS_PER_SCREEN
    assert "pnl_month" not in names and "hand_over" not in names


def test_giulia_knows_her_with_the_sales_module():
    g = {t.name: t for t in guide.tools(SALES)}
    assert [c["name"] for c in g["what_can_i_ask"].fn()["colleagues"]] == ["Nicola", "Lorenzo", "Anna"]
    assert g["hand_over"].properties["to"]["enum"] == ["nicola", "lorenzo", "anna"]
    s = g["guide_section"].fn(id="colleghi.anna")
    assert s["found"] and "Anna" in s["text"]
    assert g["guide_section"].fn(id="modulo.vendite")["module"]["attivo"] is True
    assert "anna" in prompt.route_prompt("c1", SALES)
    assert prompt.route_schema(SALES)["properties"]["to"]["enum"] == ["giulia", "nicola", "lorenzo", "anna"]


def test_her_prompt_carries_her_name_voice_and_the_margin_horizon():
    st = sections.build_state("2026-11", "sales", strict=False)
    head = "\n".join(prompt._head("anna", dict(st, introduce=True), "c1"))
    assert "Lei è Anna, l'assistente per le vendite" in head and "chiama ogni stima una stima" in head
    final = " ".join(prompt._head("anna", dict(st, introduce=True), "c1", final=True))
    assert "si presenti con il nome (Anna)" in final
    assert "si presenti" not in head                     # the tool turns: the name goes in the final answer (8 Dec)
    assert "2026-10 (ultimo mese chiuso)" in head and "non è ancora chiuso" in head


# ---- end to end, a scripted model ------------------------------------------------------------------------
READY = {"content": prompt.READY}


def _final(answer, asked):
    return {"content": json.dumps({"answer": answer, "cited_keys": render.keys_in_answer(answer), "asked_measure": asked,
                                   "not_available": False, "not_available_reason": None}, ensure_ascii=False)}


def _conversation(script):
    fake = FakeOllama(script)
    conv = loop.Conversation(fake, ModelPolicy(model="fake"), sections.toolbox_for_tenant(SALES),
                             conversation_id="anna1", enabled=lambda: True, capabilities=SALES)
    return conv, fake


def test_anna_answers_from_her_tools_and_the_guard_passes_her_keys():
    top = sales.t_top_customers("2026-YTD-10", n=3)
    first = top["rows"][0]["customer"]
    key = f"cli.vp@2026-YTD-10#{first}"
    conv, fake = _conversation([{"tool_calls": [("top_customers", {"period": "2026-YTD-10", "n": 3})]}, READY,
                                _final(f"Sono Anna. Da inizio anno il primo cliente ha fatturato {{{key}}}.", "cli.vp")])
    st = sections.build_state("2026-11", "sales", strict=False)
    tr = conv.ask("Quali sono i nostri clienti principali da inizio anno?", "sales", st)
    assert tr.persona == "anna" and tr.route["decided_by"] == "code"
    sent = [t["function"]["name"] for t in fake.requests[0]["tools"]]
    assert sent == [t.name for t in sales.SALES_TOOLS]
    assert render.format_value(top["slots"][key], "eur") in tr.shown
    assert "⚠" not in tr.shown and "dato non disponibile" not in tr.shown


def test_lorenzo_hands_the_margin_per_customer_to_anna_in_one_line():
    est = sales.t_customer_margin_est("2026-YTD-09", n=1)
    key = [k for k in est["slots"] if k.startswith("cli.mdc_est@")][0]
    conv, _ = _conversation([{"tool_calls": [("customer_margin_est", {"period": "2026-YTD-09", "n": 1})]}, READY,
                             _final(f"Sono Anna. Il margine stimato più alto è {{{key}}}, una stima.", "cli.mdc_est")])
    conv.current = "lorenzo"
    st = sections.build_state("2026-11", "monitor", strict=False)
    tr = conv.ask("Quali clienti hanno il margine stimato più alto da inizio anno?", "monitor", st)
    assert tr.persona == "anna" and tr.route["from"] == "lorenzo"
    assert tr.shown.startswith("La metto in contatto con Anna, che segue i clienti e le vendite.\n\nSono Anna.")
    assert "⚠" not in tr.shown


# --- the product owner, 6 Dec night: the three proposals from Anna's first run --------------------------------------------------
def test_an_enumeration_inside_a_line_is_not_a_typed_figure():
    from ecai_harness import guard
    t = "Sono: 1) CLIENTE MOTO ALFA SPA con {cli.vp@2026-10#cust101}; 2) CLIENTE PERFORMANCE ALFA SRL."
    assert guard.literal_spans(t) == []
    assert guard.literal_spans("Ha fatturato 2) 1.234 euro") != []          # a figure after it is still a figure


def test_a_customer_name_a_tool_returned_is_client_text_even_with_a_digit():
    from ecai_harness import guard
    t = "Il cliente CLIENTE MOTO OFFICINA EPSILON 2 SNC cresce."
    assert guard.literal_spans(t) != []                                        # no tool returned it: flagged
    assert guard.literal_spans(t, ["CLIENTE MOTO OFFICINA EPSILON 2 SNC"]) == []


def test_annas_instructions_list_the_product_lines_and_nobody_elses():
    import os
    from ecai_harness import book, prompt, sales, sections
    from ecai_harness.recorded_book import RecordedBook
    seed = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_beta_seed4")
    book.set_book(RecordedBook.load(os.path.join(seed, "book.json")))
    sales.set_sales_book(sales.SalesBook.load(seed))
    try:
        st = sections.build_state("2026-11", "sales", strict=False)
        assert len(st["product_lines"]) == 11
        anna = prompt.tool_prompt("anna", st, "c1")
        lorenzo = prompt.tool_prompt("lorenzo", st, "c1")
        assert "Linee di prodotto" in anna and "Acc. Perni e assi" in anna
        assert "Linee di prodotto" not in lorenzo
    finally:
        sales.set_sales_book(None)
        book.set_book(None)
