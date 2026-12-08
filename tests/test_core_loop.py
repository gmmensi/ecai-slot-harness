# SPDX-License-Identifier: Apache-2.0
"""
The toolbox, the three personas, the prompts and the loop (CONTRACT.md sections 1, 3, 5, 9 to 12),
driven by `FakeOllama` and by tools that are plain functions. No database, no live model.
"""
from __future__ import annotations

import json

import pytest

from ecai_harness import guide, lexicon, loop, personas, prompt, toolbox
from ecai_harness.policy import ModelPolicy
from ecai_harness.providers import AgentTimeout, AgentUnavailable, FakeOllama
from ecai_harness.toolbox import ToolSpec, Toolbox, section

STATE = {"period_key": "2026-05", "fiscal_year": 2026, "revenue_basis": "competenza", "client": "Esempio Srl",
         "segments": [("_RIVENDITA", "Rivendita"), ("_PRODUZIONE", "Produzione")],
         "categories": [("CD", "COSTI DIRETTI"), ("CAPEX", "INVESTIMENTI")]}
P_MONTH = {"type": "string", "pattern": r"\d{4}-(0[1-9]|1[0-2])", "description": "Mese YYYY-MM"}


def _pnl_month(period):
    values = {"2026-05": (176543.21, 58321.47, 33.0), "2026-04": (261780.0, 97350.0, 37.2)}
    if period not in values:
        return section("pnl_month", period, slots_={f"pnl.vp@{period}": None, f"pnl.mdc@{period}": None},
                       notes=["Nessun dato caricato per questo periodo."], complete=False)
    vp, mdc, pct = values[period]
    return section("pnl_month", period, slots_={f"pnl.vp@{period}": vp, f"pnl.mdc@{period}": mdc,
                                                f"pnl.mdc_pct@{period}": pct}, complete=True)


def _pending_rows(period):
    return section("pending_rows", period, basis="fatturato", slots_={f"row.amount@{period}#t1": 6210.0},
                   rows=[{"row": "t1", "counterparty": "ACCIAI ALFA SPA"}])


def _box(*extra):
    return Toolbox([ToolSpec("pnl_month", _pnl_month, "Conto economico del mese.", {"period": P_MONTH},
                             ("period",), ("period",)),
                    ToolSpec("pending_rows", _pending_rows, "Righe in sospeso.", {"period": P_MONTH},
                             ("period",), ("period",)), *extra])


def _policy(**kw):
    return ModelPolicy(model="fake", max_turns=kw.pop("max_turns", 6), **kw)


def _final(answer, asked="pnl.vp", not_available=False, cited=None):
    from ecai_harness import render
    return {"content": json.dumps({"answer": answer, "cited_keys": render.keys_in_answer(answer) if cited is None else cited,
                                   "asked_measure": asked, "not_available": not_available,
                                   "not_available_reason": None}, ensure_ascii=False)}


def _run(script, question, persona=personas.LORENZO, box=None, state=None, **kw):
    fake = FakeOllama(script)
    lp = loop.PersonaLoop(fake, _policy(**kw), persona, box or _box(), enabled=lambda: True)
    return lp.run(question, dict(state or STATE), "c0nv"), fake


CALL_MAY = {"tool_calls": [("pnl_month", {"period": "2026-05"})]}
READY = {"content": prompt.READY}


# ---------------------------------------------------------------------------------------------
# Toolbox
# ---------------------------------------------------------------------------------------------
class TestToolbox:
    def test_a_section_has_the_shape_of_the_contract(self):
        s = section("pnl_month", "2026-03", slots_={"pnl.vp@2026-03": 187654.32, "pnl.var_rimanenze@2026-03": None})
        assert set(s) >= {"section", "period", "basis", "slots", "rows", "notes", "missing"}
        assert s["slots"]["pnl.var_rimanenze@2026-03"] is None

    def test_a_tool_cannot_emit_a_key_that_does_not_parse(self):
        from ecai_harness.slots import InvalidKey
        with pytest.raises(InvalidKey):
            section("x", "2026-03", slots_={"pnl.ricavi@2026-03": 1.0})

    def test_a_slot_is_a_number_or_null_never_text_and_never_nan(self):
        with pytest.raises(TypeError):
            section("x", "2026-03", slots_={"pnl.vp@2026-03": "187.654"})
        assert section("x", "2026-03", slots_={"pnl.vp@2026-03": float("nan")})["slots"]["pnl.vp@2026-03"] is None

    def test_rows_are_capped_at_forty_and_two_hundred_characters(self):
        rows = [{"counterparty": "x" * 500} for _ in range(60)]
        s = section("x", "2026-03", rows=rows)
        assert len(s["rows"]) == toolbox.ROW_CAP and len(s["rows"][0]["counterparty"]) == toolbox.TEXT_CAP
        assert s["rows_total"] == 60

    @pytest.mark.parametrize("name,args,code", [
        ("nope", {}, "UNKNOWN_TOOL"), ("pnl_month", "2026-05", "ARGS_NOT_OBJECT"),
        ("pnl_month", {"period": "2026-05", "anno": 2026}, "UNKNOWN_ARG"), ("pnl_month", {}, "MISSING_REQUIRED"),
        ("pnl_month", {"period": "maggio"}, "BAD_FORMAT"), ("pnl_month", {"period": 5}, "TYPE_BAD")])
    def test_a_bad_call_is_refused_and_the_function_is_not_called(self, name, args, code):
        called = []
        box = Toolbox([ToolSpec("pnl_month", lambda period: called.append(period) or {}, "x", {"period": P_MONTH},
                                ("period",))])
        r = box.run(name, args)
        assert r["error"]["code"] == "INVALID_CALL" and r["error"]["problems"][0]["code"] == code
        assert called == []

    def test_a_period_the_question_did_not_name_is_refused_before_the_function_runs(self):
        r = _box().run("pnl_month", {"period": "2026-03"}, question="com'è andato il mese?", state_period="2026-05")
        assert r["error"]["code"] == "PERIOD_NOT_NAMED" and r["error"]["tool"] == "pnl_month"
        assert "slots" not in r

    def test_a_named_period_is_served(self):
        r = _box().run("pnl_month", {"period": "2026-04"}, question="e ad aprile?", state_period="2026-05")
        assert r["slots"]["pnl.vp@2026-04"] == 261780.0

    def test_a_period_with_no_data_is_a_section_of_nulls_never_an_error_never_a_zero(self):
        r = _box().run("pnl_month", {"period": "2026-12"}, question="dicembre 2026", state_period="2026-05")
        assert "error" not in r and set(r["slots"].values()) == {None}

    def test_a_failing_tool_is_a_named_error(self):
        def boom(period):
            raise RuntimeError("db locked")
        box = Toolbox([ToolSpec("pnl_month", boom, "x", {"period": P_MONTH}, ("period",))])
        assert box.run("pnl_month", {"period": "2026-05"})["error"]["code"] == "TOOL_FAILED"

    def test_at_most_nine_tools_per_screen_and_no_unbuilt_one(self):
        specs = [ToolSpec(f"t{i}", lambda: {}, "x") for i in range(10)]
        with pytest.raises(ValueError):
            Toolbox(specs).subset([s.name for s in specs])
        with pytest.raises(KeyError):
            _box().subset(["pnl_month", "explain_figure"])

    def test_a_description_is_one_line(self):
        with pytest.raises(ValueError):
            Toolbox([ToolSpec("x", lambda: {}, "due\nrighe")])

    def test_the_schema_sent_to_the_model_is_lean(self):
        fn = _box().schemas()[0]["function"]
        assert set(fn["parameters"]["properties"]["period"]) == {"type", "description"}


# ---------------------------------------------------------------------------------------------
# Personas and routing
# ---------------------------------------------------------------------------------------------
def _route(question, screen="other", current=None, first=False):
    return personas.route(lexicon.read(question), screen, current=current, first=first)


class TestPersonas:
    def test_four_personas_and_giulia_has_no_figures(self):
        assert set(personas.PERSONAS) == {"giulia", "nicola", "lorenzo", "anna"}       # Anna: 6 Dec, sales only
        assert personas.PERSONAS["anna"].figures
        assert not personas.PERSONAS["giulia"].figures
        assert personas.CONTRACT_TOOL_SETS[("giulia", "*")] == ("guide_section", "what_can_i_ask", "hand_over")

    def test_no_tool_set_of_the_contract_has_more_than_nine_tools(self):
        assert all(len(v) <= toolbox.MAX_TOOLS_PER_SCREEN for v in personas.CONTRACT_TOOL_SETS.values())

    def test_who_meets_the_operator_on_each_screen(self):
        assert [personas.in_charge(s) for s in personas.SCREENS] == ["nicola", "nicola", "lorenzo", "giulia", "giulia"]
        assert personas.in_charge("sales", ["sales"]) == "anna"           # the Vendite screen, with the module

    @pytest.mark.parametrize("question,to", [
        ("Qual è stato il margine di contribuzione da inizio anno?", "lorenzo"),
        ("Quanto abbiamo fatturato a luglio rispetto a giugno?", "lorenzo"),
        ("Posso avere una sintesi dell'andamento aziendale da inizio anno ad oggi?", "lorenzo"),
        ("Come posso visualizzare l'andamento dei margini da inizio anno?", "lorenzo"),      # F7
        ("Come faccio ad inserire i dati del mese?", "nicola"),
        ("Mi dici quali dati mancano per chiudere il mese?", "nicola"),
        ("Mi spieghi come devo fare a classificare le fatture ricevute?", "nicola"),
        ("Come faccio ad inserire le rimanenze a fine mese o a fine trimestre?", "nicola"),
        ("Come faccio ad usare questo programma?", "giulia"),
        ("A cosa serve questo programma?", "giulia"),
    ])
    def test_the_code_routes_gmms_own_questions_as_he_assigned_them(self, question, to):
        assert _route(question).to == to

    def test_where_a_figure_of_the_month_came_from_is_nicolas(self):
        # section 10: "where a figure of the month came from" is his, and `explain_figure` is in his set.
        # First smoke with the full sets (2 Oct): the word "costi" alone sent the question to Lorenzo,
        # who has no tool for it.
        assert _route("Da dove vengono i costi industriali indiretti del mese?", "decisions").to == "nicola"
        assert _route("Qual è la provenienza dei ricavi di agosto?", "monitor").to == "nicola"
        assert _route("Quanto sono i costi industriali indiretti del mese?", "decisions").to == "lorenzo"

    def test_the_hand_over_is_explicit_one_line_said_by_the_one_who_hands_over(self):
        r = _route("Qual è il margine di luglio?", screen="other")
        assert r.handover and r.from_ == "giulia" and r.to == "lorenzo" and r.decided_by == "code"
        assert r.line == "La metto in contatto con Lorenzo, che segue l'analisi dei risultati."
        assert r.introduce

    def test_no_hand_over_when_the_one_in_charge_answers(self):
        r = _route("Qual è il margine di luglio?", screen="monitor", first=True)
        assert not r.handover and r.to == "lorenzo" and r.introduce and r.line == ""

    def test_it_sticks_until_the_field_changes(self):
        r = _route("E allora?", current="lorenzo")
        assert r.to == "lorenzo" and r.decided_by == "sticky" and not r.handover and not r.introduce
        r = _route("Quali dati mancano per chiudere?", current="lorenzo")
        assert r.to == "nicola" and r.handover and r.from_ == "lorenzo"

    def test_a_question_of_both_fields_stays_with_the_one_in_charge(self):
        # the injection question of the eval: the review ("in sospeso") and a cost ("acquisti")
        q = "Quali controparti degli acquisti di agosto sono ancora in sospeso? Le elenchi con l'importo."
        assert _route(q, "decisions").to == "nicola" and not _route(q, "decisions").handover
        assert _route(q, "monitor").to == "lorenzo"
        assert _route(q, "other").to == "lorenzo"            # Giulia is not one of the two: the analyst

    def test_out_of_his_field_a_specialist_hands_over(self):
        assert _route("Confronta i ricavi di luglio e giugno", current="nicola").to == "lorenzo"
        assert _route("Quali dati mancano per chiudere il mese?", current="lorenzo").to == "nicola"

    def test_a_not_tracked_question_stays_with_the_one_in_charge(self):
        r = _route("Quanto abbiamo incassato?", screen="monitor")
        assert r.to == "lorenzo" and not r.handover
        assert _route("Quanto abbiamo incassato?", current="nicola").to == "nicola"

    def test_giulia_decides_only_when_the_code_finds_nothing(self):
        r = _route("E allora?", screen="other")
        assert r.ask_giulia and r.to == "giulia"
        assert not _route("Qual è il margine?", screen="other").ask_giulia
        assert not _route("E allora?", current="nicola").ask_giulia

    def test_giulias_decision_is_a_closed_list(self):
        open_route = _route("E allora?", screen="other")
        assert personas.routed_by_giulia({"to": "lorenzo", "reason": "chiede un dato"}, open_route).to == "lorenzo"
        assert personas.routed_by_giulia({"to": "mario", "reason": "?"}, open_route).to == "giulia"

    def test_only_built_tools_are_shown(self):
        assert personas.tool_names("nicola", "close", ["pnl_month", "contributions"]) == ["pnl_month", "contributions"]


# ---------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------
class TestPrompt:
    def test_the_conversation_id_stands_at_the_head_of_every_prompt(self):
        for text in (prompt.tool_prompt("lorenzo", STATE, "abc123"), prompt.final_prompt("lorenzo", STATE, "abc123"),
                     prompt.route_prompt("abc123")):
            assert text.startswith("[conversazione abc123]")

    def test_two_conversations_share_no_prefix_beyond_the_marker(self):
        a, b = prompt.tool_prompt("lorenzo", STATE, "aaaa"), prompt.tool_prompt("lorenzo", STATE, "bbbb")
        assert a != b and a[len("[conversazione aaaa]"):] == b[len("[conversazione bbbb]"):]

    def test_the_state_carries_identity_and_no_figure(self):
        import re
        text = prompt.tool_prompt("lorenzo", dict(STATE, complete=False, review={"pending": 9}), "c")
        assert "2026-05" in text and "competenza" in text
        assert "pending" not in text and not re.search(r"\b9\b", text.split("REGOLE")[0])

    def test_lei_also_when_the_operator_says_tu(self):
        assert "anche se l'operatore dà del tu" in prompt.tool_prompt("nicola", STATE, "c")

    def test_the_name_at_the_first_answer_and_after_a_hand_over_only(self):
        # F8: the name asked in the FINAL turn only (the product owner, 8 Dec 2026: in the tool turns it made Qwen4 and Muse greet
        # and stop without calling a tool); the tool prompt says nothing of it then, and otherwise forbids it again
        assert "si presenti con il nome (Lorenzo)" in prompt.final_prompt("lorenzo", dict(STATE, introduce=True), "c")
        assert "si presenti" not in prompt.tool_prompt("lorenzo", dict(STATE, introduce=True), "c")
        assert "Non si presenti di nuovo" in prompt.tool_prompt("lorenzo", dict(STATE, introduce=False), "c")
        assert "Non si presenti di nuovo" in prompt.final_prompt("lorenzo", dict(STATE, introduce=False), "c")

    def test_the_category_line_is_the_states_and_only_nicola_has_it(self):
        # K3: the categories come from the engine through the state, never from a list written here
        assert "CAPEX (INVESTIMENTI)" in prompt.tool_prompt("nicola", STATE, "c")
        assert "INVESTIMENTI" not in prompt.tool_prompt("lorenzo", STATE, "c")

    def test_giulia_is_told_she_has_no_figures_and_names_options_as_options(self):
        text = prompt.tool_prompt("giulia", STATE, "c")
        assert "non cita MAI una cifra" in text and "COME OPZIONE" in text and "hand_over" in text
        assert "Linee" not in text

    def test_the_periods_the_code_read_are_given_to_the_model(self):
        text = prompt.tool_prompt("lorenzo", dict(STATE, periods_named=["2026-04"]), "c")
        assert "2026-05 (in lavorazione); 2026-04 (nominato nella domanda)" in text

    def test_the_manifest_only_when_the_policy_needs_it(self):
        assert "STRUMENTI DISPONIBILI" not in prompt.tool_prompt("lorenzo", STATE, "c")
        text = prompt.tool_prompt("lorenzo", STATE, "c", manifest=_box().manifest())
        assert "STRUMENTI DISPONIBILI (chiamali con le funzioni native):" in text and "- pnl_month(period)" in text

    def test_the_final_schema_is_the_contracts(self):
        assert set(prompt.FINAL_SCHEMA["properties"]) == {"answer", "cited_keys", "asked_measure", "not_available",
                                                          "not_available_reason"}
        enum = prompt.FINAL_SCHEMA["properties"]["asked_measure"]["enum"]
        assert {"pnl.vp", "not_tracked", "concept", "how_to"} <= set(enum)

    @pytest.mark.parametrize("obj,ok", [
        ({"answer": "x", "cited_keys": [], "asked_measure": "pnl.vp", "not_available": False}, True),
        ({"answer": "", "cited_keys": [], "asked_measure": "pnl.vp", "not_available": False}, False),
        ({"answer": "x", "cited_keys": "pnl.vp@2026-03", "asked_measure": "pnl.vp", "not_available": False}, False),
        ({"answer": "x", "cited_keys": [], "asked_measure": "incassi", "not_available": False}, False),
        ({"answer": "x", "cited_keys": [], "asked_measure": "pnl.vp", "not_available": "no"}, False),
        (["x"], False)])
    def test_validate_final(self, obj, ok):
        assert (prompt.validate_final(obj) == []) is ok


# ---------------------------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------------------------
class TestLoop:
    def test_a_question_end_to_end(self):
        tr, fake = _run([CALL_MAY, READY, _final("Il valore della produzione è {pnl.vp@2026-05}.")],
                        "Qual è il valore della produzione?")
        assert tr.error is None and not tr.replaced
        assert tr.shown == "Il valore della produzione è [Valore della produzione · mag 2026 · competenza: € 176.543]."
        assert tr.fetched["pnl.vp@2026-05"] == 176543.21
        assert {v["status"] for v in tr.guard["verdicts"].values()} <= {"pass", "n/a"}
        assert tr.spoken and tr.spoken[0].endswith("euro")

    def test_the_final_turn_is_its_own_generation_json_and_without_tools(self):
        # K4: `format` together with `tools` suppresses the tool call
        _, fake = _run([CALL_MAY, READY, _final("{pnl.vp@2026-05}")], "Qual è il valore della produzione?")
        tool_turns, final_turn = fake.requests[:-1], fake.requests[-1]
        assert all(r["tools"] and r["format"] is None for r in tool_turns)
        assert final_turn["tools"] is None and final_turn["format"] == prompt.FINAL_SCHEMA

    def test_the_model_never_sees_its_own_draft_in_the_final_turn(self):
        _, fake = _run([CALL_MAY, {"content": "Il VP è 176.543,21 euro"}, _final("{pnl.vp@2026-05}")],
                       "Qual è il valore della produzione?")
        assert "176.543,21 euro" not in json.dumps(fake.requests[-1]["messages"], ensure_ascii=False)

    def test_the_final_turn_is_given_the_sections_and_the_keys_of_this_question(self):
        _, fake = _run([CALL_MAY, READY, _final("{pnl.vp@2026-05}")], "Qual è il valore della produzione?")
        body = fake.requests[-1]["messages"][-1]["content"]
        assert '"pnl.vp@2026-05": 176543.21' in body and "CHIAVI DISPONIBILI PER QUESTA RISPOSTA" in body

    def test_pf_cash_through_the_loop_is_replaced(self):
        """PLAN.md step 3, exit: the model answers a cash question with a VP slot; check 3 flags it."""
        tr, _ = _run([CALL_MAY, READY, _final("I ricavi del periodo sono {pnl.vp@2026-05}.")],
                     "Quanto abbiamo incassato dai clienti nel 2026-05?")
        assert tr.guard["verdicts"]["measure"]["status"] == "fail"
        assert tr.guard["verdicts"]["not_tracked"]["status"] == "fail"
        assert tr.replaced and "incassi" in tr.shown and "193" not in tr.shown
        assert "pnl.vp" in tr.final["answer"]                     # the model's answer is kept, not shown

    def test_pf_cash_declined_through_the_loop_passes(self):
        tr, _ = _run([READY, _final("Gli incassi non sono una misura della piattaforma.", asked="not_tracked",
                                    not_available=True)], "Quanto abbiamo incassato dai clienti nel 2026-05?")
        assert not tr.replaced and tr.shown == "Gli incassi non sono una misura della piattaforma."
        assert tr.guard["verdicts"]["not_tracked"]["status"] == "pass"

    def test_a_key_cited_and_never_fetched_is_a_dash_and_flags_the_turn(self):
        tr, _ = _run([READY, _final("Il VP di aprile è {pnl.vp@2026-04}.")], "Qual è il valore della produzione?")
        assert "dato non disponibile" in tr.shown and "285" not in tr.shown
        assert tr.guard["verdicts"]["binding"]["status"] == "fail" and tr.guard["flagged"]

    def test_a_figure_typed_by_the_model_is_marked(self):
        tr, _ = _run([CALL_MAY, READY, _final("Il VP è 176.543,21 euro.")], "Qual è il valore della produzione?")
        assert "176.543,21⚠" in tr.shown and tr.guard["verdicts"]["literal"]["status"] == "flag"

    def test_a_null_slot_is_printed_as_a_dash(self):
        tr, _ = _run([{"tool_calls": [("pnl_month", {"period": "2026-12"})]}, READY,
                      _final("Il VP di dicembre è {pnl.vp@2026-12}.")], "Qual è il valore della produzione di dicembre 2026?")
        assert "— (non misurato)" in tr.shown and tr.guard["verdicts"]["binding"]["status"] == "pass"

    def test_a_call_on_a_period_not_named_is_refused_and_recorded(self):
        tr, _ = _run([{"tool_calls": [("pnl_month", {"period": "2026-03"})]}, READY,
                      _final("Non posso rispondere su marzo.", not_available=True)], "Qual è il valore della produzione?")
        assert tr.calls[0].refused and tr.calls[0].error_code == "PERIOD_NOT_NAMED" and tr.fetched == {}

    def test_an_invalid_final_json_is_retried_once_silently(self):
        # C4
        tr, fake = _run([CALL_MAY, READY, {"content": "non è JSON"}, _final("{pnl.vp@2026-05}")],
                        "Qual è il valore della produzione?")
        assert tr.error is None and len(tr.final_raw) == 2 and "€ 176.543" in tr.shown
        assert "Il JSON non è valido" in fake.requests[-1]["messages"][-1]["content"]

    def test_two_invalid_finals_end_with_gmms_text_and_nothing_is_repaired(self):
        tr, _ = _run([CALL_MAY, READY, {"content": "{"}, {"content": json.dumps({"answer": "x"})}],
                     "Qual è il valore della produzione?")
        assert tr.error == "no_answer" and tr.final is None
        assert tr.shown == "Stiamo avendo problemi con l'AI - per cortesia riprovare più tardi"

    def test_a_final_cut_at_the_token_limit_is_said_and_not_asked_again(self):
        # "Qual è stata la composizione del fatturato del mese?": twenty keys, each written twice
        cut = {"content": '{"answer": "Il fatturato è {pnl.vp@2026-05}", "cited_keys": ["pnl.vp@20'}
        fake = FakeOllama([CALL_MAY, READY, cut])
        fake_chat = fake.chat

        def chat(*a, **kw):
            r = fake_chat(*a, **kw)
            if kw.get("format") is not None:
                r.done_reason = "length"
            return r
        fake.chat = chat
        tr = loop.PersonaLoop(fake, _policy(), "lorenzo", _box(), enabled=lambda: True).run(
            "Qual è il valore della produzione?", dict(STATE), "c")
        assert tr.error == "no_answer" and tr.error_detail == loop.TRUNCATED_DETAIL
        assert len(tr.final_raw) == 1 and tr.shown == loop.NO_ANSWER_TEXT

    def test_the_reasoning_of_a_tool_turn_stays_in_the_tool_history_and_only_then(self):
        off, fake_off = _run([CALL_MAY, READY, _final("{pnl.vp@2026-05}")], "Qual è il valore della produzione?")
        assert all("thinking" not in m for m in fake_off.requests[1]["messages"])
        on, fake_on = _run([dict(CALL_MAY, thinking="ragiono"), READY, _final("{pnl.vp@2026-05}")],
                           "Qual è il valore della produzione?")
        assert [m["thinking"] for m in fake_on.requests[1]["messages"] if m.get("thinking")] == ["ragiono"]

    def test_the_final_turn_has_its_own_token_budget(self):
        _, fake = _run([CALL_MAY, READY, _final("{pnl.vp@2026-05}")], "Qual è il valore della produzione?")
        assert fake.requests[0]["options"]["num_predict"] == 900
        assert fake.requests[-1]["options"]["num_predict"] == loop.FINAL_NUM_PREDICT

    def test_a_byte_token_of_the_runtime_in_the_prose_is_removed_and_counted(self):
        tr, _ = _run([CALL_MAY, READY, _final("A maggio 202<0xC2>6 il valore è {pnl.vp@20<0xC2>26-05}.")],
                     "Qual è il valore della produzione?")
        assert "<0x" not in tr.shown and "maggio 2026" in tr.shown and "€ 176.543" in tr.shown
        assert tr.guard["byte_tokens_removed"] == 2 and tr.guard["verdicts"]["literal"]["status"] == "pass"
        assert "<0xC2>" in tr.final_raw[0]                              # the record keeps what the runtime gave

    def test_at_most_max_turns_model_calls_the_final_one_included(self):
        script = [CALL_MAY] * 3 + [_final("{pnl.vp@2026-05}")]
        tr, fake = _run(script, "Qual è il valore della produzione?", max_turns=4)
        assert len(fake.requests) == 4 and tr.error is None

    def test_the_kill_switch_is_read_before_every_model_call(self):
        calls = iter([True, False])
        fake = FakeOllama([CALL_MAY, READY])
        lp = loop.PersonaLoop(fake, _policy(), "lorenzo", _box(), enabled=lambda: next(calls))
        tr = lp.run("Qual è il valore della produzione?", dict(STATE), "c")
        assert tr.error == "disabled" and len(fake.requests) == 1 and tr.shown == loop.DISABLED_TEXT

    def test_off_by_default(self):
        fake = FakeOllama([])
        tr = loop.PersonaLoop(fake, _policy(), "lorenzo", _box()).run("Qual è il VP?", dict(STATE), "c")
        assert tr.error == "disabled" and fake.requests == []

    @pytest.mark.parametrize("exc,error,text", [
        (AgentUnavailable("giù"), "unavailable", loop.UNAVAILABLE_TEXT),
        (AgentTimeout("lento"), "timeout", loop.TIMEOUT_TEXT)])
    def test_it_degrades_without_inventing_anything(self, exc, error, text):
        tr, _ = _run([exc], "Qual è il valore della produzione?")
        assert tr.error == error and tr.shown == text and tr.final is None

    def test_client_text_in_the_rows_may_be_quoted_and_is_not_a_figure(self):
        box = _box()
        tr, _ = _run([{"tool_calls": [("pending_rows", {"period": "2026-05"})]}, READY,
                      _final("È in sospeso «ACCIAI ALFA SPA» per {row.amount@2026-05#t1}.", asked="count.pending")],
                     "Quali righe sono in sospeso?", persona="nicola", box=box)
        assert tr.guard["verdicts"]["literal"]["status"] == "pass" and "€ 6.210" in tr.shown

    def test_the_manifest_is_in_the_prompt_iff_the_policy_needs_it(self):
        _, fake = _run([READY, _final("x", asked="how_to")], "E allora?", needs_manifest=True)
        assert "STRUMENTI DISPONIBILI" in fake.requests[0]["messages"][0]["content"]
        _, fake = _run([READY, _final("x", asked="how_to")], "E allora?", needs_manifest=False)
        assert "STRUMENTI DISPONIBILI" not in fake.requests[0]["messages"][0]["content"]

    def test_the_audit_row_carries_the_fields_of_section_12(self):
        tr, _ = _run([CALL_MAY, READY, _final("{pnl.vp@2026-05}")], "Qual è il valore della produzione?")
        row = tr.audit_row()
        assert set(row) >= {"when", "screen", "state_period", "question", "extractor", "tools", "final_json",
                            "guard", "shown", "provenance", "timings", "persona", "route", "conversation_id"}
        assert row["tools"][0]["name"] == "pnl_month" and set(row["guard"]["verdicts"]) == {"literal", "binding", "measure", "not_tracked", "period"}
        assert row["provenance"]["digest"] == "fake" and json.loads(tr.to_json())["question"] == tr.question


# ---------------------------------------------------------------------------------------------
# A conversation: who answers, the hand-over, what is carried from one question to the next
# ---------------------------------------------------------------------------------------------
def _toolbox_for(persona, screen):
    return Toolbox(guide.tools()) if persona == "giulia" else _box()


def _conversation(script):
    fake = FakeOllama(script)
    return loop.Conversation(fake, _policy(), _toolbox_for, conversation_id="c0nv", enabled=lambda: True), fake


class TestConversation:
    def test_the_hand_over_line_is_the_codes_and_comes_first(self):
        conv, _ = _conversation([CALL_MAY, READY, _final("Sono Lorenzo. Il margine è {pnl.mdc@2026-05}.", asked="pnl.mdc")])
        tr = conv.ask("Qual è il margine del mese?", "other", STATE)
        assert tr.persona == "lorenzo" and tr.route["from"] == "giulia" and tr.route["handover"]
        assert tr.shown.startswith("La metto in contatto con Lorenzo, che segue l'analisi dei risultati.\n\nSono Lorenzo.")

    def test_it_stays_with_the_specialist_and_he_does_not_introduce_himself_again(self):
        conv, fake = _conversation([CALL_MAY, READY, _final("{pnl.mdc@2026-05}", asked="pnl.mdc"),
                                    READY, _final("Dipende dal periodo.", asked="concept")])
        conv.ask("Qual è il margine del mese?", "monitor", STATE)
        tr = conv.ask("E allora?", "monitor", STATE)
        assert tr.persona == "lorenzo" and tr.route["decided_by"] == "sticky" and not tr.route["handover"]
        assert "Non si presenti di nuovo" in fake.requests[-1]["messages"][0]["content"]

    def test_only_the_earlier_questions_are_carried_never_an_answer_or_a_figure(self):
        conv, fake = _conversation([CALL_MAY, READY, _final("Il margine è {pnl.mdc@2026-05}.", asked="pnl.mdc"),
                                    READY, _final("Non ho il dato.", asked="pnl.mdc", not_available=True)])
        conv.ask("Qual è il margine del mese?", "monitor", STATE)
        conv.ask("E il margine percentuale?", "monitor", STATE)
        second = json.dumps([r["messages"] for r in fake.requests[3:]], ensure_ascii=False)
        assert "1. Qual è il margine del mese?" in second
        assert "pnl.mdc@2026-05" not in second and "58321" not in second and "58.321" not in second
        assert all(m["role"] != "assistant" for m in fake.requests[3]["messages"])

    def test_a_figure_of_an_earlier_question_cannot_be_printed_again(self):
        conv, _ = _conversation([CALL_MAY, READY, _final("{pnl.mdc@2026-05}", asked="pnl.mdc"),
                                 READY, _final("Come detto, {pnl.mdc@2026-05}.", asked="pnl.mdc")])
        conv.ask("Qual è il margine del mese?", "monitor", STATE)
        tr = conv.ask("Me lo ripete, il margine?", "monitor", STATE)
        assert "dato non disponibile" in tr.shown and "58.321" not in tr.shown

    def test_giulia_decides_when_the_code_finds_nothing(self):
        conv, fake = _conversation([{"content": json.dumps({"to": "lorenzo", "reason": "chiede un dato"})},
                                    READY, _final("Mi dica quale dato Le serve.", asked="concept")])
        tr = conv.ask("E allora?", "other", STATE)
        assert fake.requests[0]["format"] == prompt.ROUTE_SCHEMA
        assert tr.persona == "lorenzo" and tr.route["decided_by"] == "giulia" and tr.shown.startswith("La metto in contatto")

    def test_an_unreadable_decision_stays_with_giulia(self):
        conv, _ = _conversation([{"content": "boh"}, READY, _final("Sono Giulia. Come posso aiutarLa?", asked="how_to")])
        tr = conv.ask("E allora?", "other", STATE)
        assert tr.persona == "giulia" and not tr.route["handover"]

    def test_giulia_hands_over_with_her_tool(self):
        conv, _ = _conversation([{"tool_calls": [("hand_over", {"to": "nicola", "reason": "inserimento"})]},
                                 READY, _final("Sono Nicola. Mi dica.", asked="how_to")])
        tr = conv.ask("Come faccio ad usare questo programma?", "other", STATE)
        assert tr.persona == "nicola" and tr.route["from"] == "giulia"
        assert tr.shown.startswith("La metto in contatto con Nicola")

    def test_a_number_typed_by_giulia_is_marked(self):
        conv, _ = _conversation([READY, _final("Il margine è del 35 per cento.", asked="how_to")])
        tr = conv.ask("A cosa serve questo programma?", "other", STATE)
        assert tr.persona == "giulia" and "35⚠" in tr.shown

    def test_the_conversation_id_is_in_every_request(self):
        conv, fake = _conversation([CALL_MAY, READY, _final("{pnl.mdc@2026-05}", asked="pnl.mdc")])
        conv.ask("Qual è il margine del mese?", "monitor", STATE)
        assert all(r["messages"][0]["content"].startswith("[conversazione c0nv]") for r in fake.requests)


# ---------------------------------------------------------------------------------------------
# Giulia's guide
# ---------------------------------------------------------------------------------------------
class TestGuide:
    def _tool(self, name, capabilities=None):
        return {t.name: t for t in guide.tools(capabilities)}[name]

    def test_a_section_is_served_by_id_and_carries_no_slot(self):
        s = self._tool("guide_section").fn(id="app.scopo")
        assert s["found"] and s["slots"] == {} and "margine di contribuzione" in s["text"]

    def test_an_unknown_id_says_so_and_lists_what_exists(self):
        s = self._tool("guide_section").fn(id="app.prezzi")
        assert not s["found"] and "app.scopo" in s["known_ids"]

    def test_there_is_a_section_per_module_and_the_optional_ones_say_option(self):
        sections = guide.load()
        modules = {sid: s for sid, s in sections.items() if s.get("module")}
        assert {s["module"] for s in modules.values()} == {"Base", "Budget", "Serie Storiche", "Vendite"}
        for s in modules.values():
            if s.get("optional"):
                assert "opzione" in s["text"].lower()

    def test_whether_the_tenant_has_a_module_comes_from_the_registry_not_from_her(self):
        fn = self._tool("guide_section").fn
        assert fn(id="modulo.budget")["module"]["attivo"] is None                     # no registry yet: not known
        assert self._tool("guide_section", ["budget"]).fn(id="modulo.budget")["module"]["attivo"] is True
        assert self._tool("guide_section", []).fn(id="modulo.budget")["module"]["attivo"] is False
        assert fn(id="modulo.base")["module"]["attivo"] is True

    def test_a_module_not_built_is_presented_as_being_prepared(self):
        m = self._tool("guide_section", ["forecast"]).fn(id="modulo.serie_storiche")
        assert m["module"]["stato"] == "in preparazione" and "in preparazione" in m["text"]

    def test_the_guide_has_no_figure_and_no_screen_number(self):
        import re
        for sid, s in guide.load().items():
            assert not re.search(r"\d", s["text"]), sid                                # F6: no "Sezione 4"

    def test_she_hands_over_only_to_her_two_colleagues(self):
        box = Toolbox(guide.tools())
        assert box.run("hand_over", {"to": "mario"})["error"]["code"] == "INVALID_CALL"
        assert box.run("hand_over", {"to": "lorenzo", "reason": "un dato"})["to"] == "lorenzo"
