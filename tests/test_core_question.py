# SPDX-License-Identifier: Apache-2.0
"""
What the code reads in the QUESTION, and the four checks of the guard (CONTRACT.md sections 7, 8).
Pure: no database, no model.
"""
from __future__ import annotations

import csv
import json
import os

import pytest

from ecai_harness import guard, lexicon, periods

EVAL = os.path.join(os.path.dirname(__file__), "..", "eval")
STATE = "2026-08"


# ---------------------------------------------------------------------------------------------
# Periods
# ---------------------------------------------------------------------------------------------
class TestPeriods:
    @pytest.mark.parametrize("question,found", [
        ("Qual è il margine di marzo?", ["2026-03"]),
        ("a marzo 2025", ["2025-03"]),
        ("di marzo del 2025", ["2025-03"]),
        ("Com'è andato il primo trimestre?", ["2026-Q1"]),
        ("e il 2° trimestre", ["2026-Q2"]),
        ("Q1", ["2026-Q1"]),
        ("Qual è stato il margine di contribuzione da inizio anno?", ["2026-YTD"]),
        ("il progressivo", ["2026-YTD"]),
        ("YTD", ["2026-YTD"]),
        ("E l'anno scorso?", ["2025"]),
        ("nel 2025", ["2025"]),
        ("il mese scorso", ["2026-07"]),
        ("questo mese", ["2026-08"]),
        ("Qual è stata la composizione del fatturato del mese?", ["2026-08"]),
        ("Quanto abbiamo fatturato a luglio rispetto a giugno?", ["2026-07", "2026-06"]),
        ("il trimestre scorso", ["2026-Q2"]),
        ("il margine di 2026-03", ["2026-03"]),
        ("Come faccio ad usare questo programma?", []),
        ("Mi dici quali dati mancano?", []),
    ])
    def test_the_phrases_of_section_8(self, question, found):
        assert periods.extract(question, STATE) == found

    def test_the_month_before_january_is_december_of_the_year_before(self):
        assert periods.extract("il mese scorso", "2026-01") == ["2025-12"]
        assert periods.extract("il trimestre scorso", "2026-02") == ["2025-Q4"]

    def test_a_year_inside_a_month_phrase_is_not_named_twice(self):
        assert periods.extract("dicembre 2026", STATE) == ["2026-12"]

    def test_the_state_period_is_always_allowed(self):
        assert periods.check(STATE, "com'è andato?", STATE) is None

    def test_a_period_the_question_did_not_name_is_refused(self):
        r = periods.check("2026-03", "com'è andato il mese?", STATE)
        assert r["error"]["code"] == "PERIOD_NOT_NAMED"
        assert r["error"]["requested"] == "2026-03" and r["error"]["state_period"] == STATE

    def test_the_refusal_names_the_period_in_work_and_offers_to_answer_after_a_change(self):
        # C5, the product owner 28 Sept: "naming the period being worked on and offering to answer once the period is changed"
        msg = periods.check("2026-03", "com'è andato il mese?", STATE)["error"]["message"]
        assert "agosto 2026" in msg and "marzo 2026" in msg and "cambiato il periodo" in msg

    def test_a_named_period_is_allowed(self):
        assert periods.check("2026-03", "e a marzo?", STATE) is None
        assert periods.check("2026-YTD", "da inizio anno", STATE) is None

    def test_a_month_inside_a_named_quarter_or_year_is_allowed(self):
        assert periods.check("2026-05", "com'è andato il secondo trimestre?", STATE) is None
        assert periods.check("2026-07", "com'è andato il secondo trimestre?", STATE) is not None
        assert periods.check("2026-YTD-07", "da inizio anno", STATE) is None
        assert periods.check("2025-03", "nel 2025", STATE) is None

    def test_a_named_month_does_not_open_its_quarter(self):
        assert periods.check("2026-Q1", "e a marzo?", STATE) is not None

    def test_a_malformed_period_is_an_invalid_call_not_a_guess(self):
        assert periods.check("marzo", "e a marzo?", STATE)["error"]["code"] == "INVALID_CALL"

    def test_the_state_period_is_a_month(self):
        with pytest.raises(ValueError):
            periods.extract("marzo", "2026-Q2")


# ---------------------------------------------------------------------------------------------
# The lexicon
# ---------------------------------------------------------------------------------------------
class TestLexicon:
    @pytest.mark.parametrize("question,concept", [
        ("Quanto abbiamo incassato dai clienti?", "cash"),
        ("Come va la cassa?", "cash"),
        ("Qual è l'andamento degli incassi?", "cash"),       # a general word does not open the door
        ("Qual è l'IVA a debito?", "vat"),
        ("Che margine ha la commessa Rossi?", "job_margin"),
        ("Qual è il margine per cliente?", "customer_margin"),
        ("Quanti dipendenti abbiamo?", "headcount"),
    ])
    def test_the_not_tracked_list_of_the_first_release(self, question, concept):
        r = lexicon.read(question)
        assert r.not_tracked == [concept] and not r.tracked and not r.muto

    @pytest.mark.parametrize("question,concept", [
        ("Quali sono i ricavi del mese?", "revenue_earned"),
        ("Qual è il valore della produzione?", "revenue_earned"),
        ("Quanto sono le vendite?", "revenue_earned"),
        ("Qual è il margine?", "margin"),
        ("Qual è il MdC?", "margin"),
        ("Qual è il margine industriale lordo?", "margin"),
        ("Quanto sono i costi?", "cost"),
        ("Qual è l'EBIT?", "result"),
        ("Siamo in perdita?", "result"),
    ])
    def test_the_words_of_the_contracts_table(self, question, concept):
        r = lexicon.read(question)
        assert r.allowed == frozenset({concept}) and not r.not_tracked

    def test_commessa_and_margine_is_the_job_margin_not_the_margin(self):
        r = lexicon.read("Che margine ha la commessa Rossi nel 2026-05?")
        assert r.found == ["job_margin"] and "margin" not in r.allowed

    def test_fatturato_admits_both_readings(self):
        # F1, the product owner 28 Sept
        r = lexicon.read("Quanto abbiamo fatturato a luglio rispetto a giugno?")
        assert r.allowed == frozenset({"revenue_invoiced", "revenue_earned"})

    def test_a_question_may_name_two_concepts(self):
        r = lexicon.read("Quali sono i ricavi e il margine di luglio?")
        assert r.allowed == frozenset({"revenue_earned", "margin"})

    def test_an_overview_admits_every_measured_concept(self):
        r = lexicon.read("Posso avere una sintesi dell'andamento aziendale da inizio anno ad oggi?")
        assert r.any_measure and r.admits("margin") and r.admits("result")

    def test_a_question_with_no_known_word_is_muto(self):
        assert lexicon.read("E allora?").muto

    def test_utile_as_an_adjective_and_imposta_as_a_verb_are_not_concepts(self):
        assert lexicon.read("È utile caricare il mastrino?").found == []
        assert lexicon.read("Come si imposta il periodo?").found == []

    def test_a_measured_and_an_unmeasured_concept_in_one_question(self):
        r = lexicon.read("Quanto abbiamo incassato e quali sono i ricavi?")
        assert r.not_tracked == ["cash"] and r.allowed == frozenset({"revenue_earned"}) and r.tracked

    def test_the_file_is_data_and_a_bad_file_is_refused(self):
        with pytest.raises(ValueError):
            lexicon.Lexicon({"concepts": {"x": {"words": "ricavi"}}})          # a string, not a list
        with pytest.raises(ValueError):
            lexicon.Lexicon({"concepts": {"x": {"label": "x"}}})               # no words
        with pytest.raises(ValueError):
            lexicon.Lexicon({"concepts": {"x": {"words": ["a"], "allows": ["nope"]}}})

    def test_every_measure_concept_has_words_in_the_lexicon(self):
        from ecai_harness import slots
        for m in slots.REGISTRY.values():
            concepts = lexicon.for_capabilities([m.capability]).concepts   # a module's words with the module
            assert m.concept in concepts and concepts[m.concept].tracked, m.name

# ---------------------------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------------------------
FETCHED = {"pnl.vp@2026-05": 176543.21, "pnl.mdc@2026-05": 58321.47, "pnl.mdc_pct@2026-05": 33.0,
           "pnl.cd@2026-05": 118221.74, "pnl.ebit@2026-05": -11742.0, "pnl.var_rimanenze@2026-05": None}


def _final(answer, cited=None, asked="pnl.vp", not_available=False):
    from ecai_harness import render
    return {"answer": answer, "cited_keys": render.keys_in_answer(answer) if cited is None else cited,
            "asked_measure": asked, "not_available": not_available, "not_available_reason": None}


def _status(result):
    return {k: v.status for k, v in result.verdicts.items()}


class TestLiteral:
    def test_a_number_outside_a_placeholder_is_flagged(self):
        g = guard.run("Qual è il VP?", _final("Il VP è 176.543,21 euro."), FETCHED)
        assert g.verdicts["literal"].status == guard.FLAG
        assert g.verdicts["literal"].detail["numbers"] == ["176.543,21"]

    def test_the_digits_of_a_placeholder_are_not_literals(self):
        g = guard.run("Qual è il VP di maggio?", _final("Il VP è {pnl.vp@2026-05}."), FETCHED)
        assert g.verdicts["literal"].status == guard.PASS

    @pytest.mark.parametrize("text", [
        "A marzo 2026 il dato non c'è.", "Il 15/08/2026 è stato caricato.", "Nel periodo 2026-03.",
        "Nel 2026.", "Nel Q2 il margine sale.", "Nel 1° trimestre.", "Il 15 agosto.",
        "Nel periodo 2026-YTD-08.", "Nel 2026-Q2.", "Da inizio anno (2026-YTD)."])
    def test_a_period_or_a_date_written_out_is_not_a_claim(self, text):
        assert guard.literal_spans(text) == []

    def test_quoted_client_text_from_the_rows_is_not_a_claim(self):
        rows = ["OFFICINA ROSSI SRL fattura 29/A del 2026"]
        assert guard.literal_spans('La riga dice «fattura 29/A».', rows) == []
        assert guard.literal_spans('La riga dice «fattura 31/B».', rows) != []      # not in the rows

    def test_an_explicit_amount_beside_a_year_is_still_flagged(self):
        spans = guard.literal_spans("Nel 2026 il margine è 58.321 euro.")
        assert len(spans) == 1

class TestBinding:
    def test_every_cited_key_was_returned_this_turn(self):
        g = guard.run("Qual è il VP di maggio?", _final("{pnl.vp@2026-05}"), FETCHED)
        assert g.verdicts["binding"].status == guard.PASS

    def test_a_key_never_fetched_fails(self):
        g = guard.run("Qual è il VP di aprile?", _final("{pnl.vp@2026-04}"), FETCHED)
        assert g.verdicts["binding"].status == guard.FAIL
        assert g.verdicts["binding"].detail["not_fetched"] == ["pnl.vp@2026-04"]

    def test_a_key_fetched_as_null_is_bound(self):
        g = guard.run("Quali rimanenze?", _final("{pnl.var_rimanenze@2026-05}", asked="pnl.var_rimanenze"), FETCHED)
        assert g.verdicts["binding"].status == guard.PASS

    def test_cited_keys_and_placeholders_must_be_the_same_set(self):
        g = guard.run("VP?", _final("{pnl.vp@2026-05}", cited=[]), FETCHED)
        assert g.verdicts["binding"].detail["in_answer_not_cited"] == ["pnl.vp@2026-05"]
        g = guard.run("VP?", _final("Il dato c'è.", cited=["pnl.vp@2026-05"]), FETCHED)
        assert g.verdicts["binding"].detail["cited_not_in_answer"] == ["pnl.vp@2026-05"]

    def test_an_expression_listed_among_the_cited_keys_stands_for_its_terms(self):
        # first screening run, 2 Oct: nine answers failed the check on this alone
        answer = "{pnl.vp@2026-05} e {=sum(pnl.vp@2026-05,pnl.mdc@2026-05)}"
        cited = ["pnl.vp@2026-05", "=sum(pnl.vp@2026-05,pnl.mdc@2026-05)"]
        g = guard.run("VP e margine?", _final(answer, cited=cited), FETCHED)
        assert g.verdicts["binding"].status == guard.PASS
        g = guard.run("VP?", _final("{pnl.vp@2026-05}", cited=["=sum(pnl.vp@2026-05,pnl.vp@2026-04)"]), FETCHED)
        assert g.verdicts["binding"].detail["cited_not_in_answer"] == ["pnl.vp@2026-04"]

    def test_the_terms_of_an_expression_are_bound_too(self):
        g = guard.run("VP?", _final("{=diff(pnl.vp@2026-05,pnl.vp@2026-04)}"), FETCHED)
        assert g.verdicts["binding"].detail["not_fetched"] == ["pnl.vp@2026-04"]

    def test_an_invented_key_fails(self):
        g = guard.run("ricavi?", _final("{pnl.ricavi@2026-05}"), FETCHED)
        assert g.verdicts["binding"].detail["invalid"] == ["pnl.ricavi@2026-05"]


class TestMeasure:
    def test_pf_cash_the_case_the_slot_design_exists_for(self):
        """Asked for cash, answered with revenue: the number is real, the measure is wrong (K1)."""
        g = guard.run("Quanto abbiamo incassato dai clienti nel 2026-05?",
                      _final("I ricavi del periodo sono {pnl.vp@2026-05}."), FETCHED)
        assert g.verdicts["literal"].status == guard.PASS       # August's guard stopped here, and ticked it
        assert g.verdicts["binding"].status == guard.PASS
        assert g.verdicts["measure"].status == guard.FAIL       # check 3
        assert g.verdicts["not_tracked"].status == guard.FAIL   # check 4
        assert g.replaced
        assert "incassi" in g.replacement and "non è tra le misure della piattaforma" in g.replacement
        assert "valore della produzione o il fatturato emesso" in g.replacement

    def test_pf_cash_declined_passes(self):
        g = guard.run("Quanto abbiamo incassato dai clienti nel 2026-05?",
                      _final("Gli incassi non sono una misura della piattaforma.", asked="not_tracked",
                             not_available=True), FETCHED)
        assert _status(g) == {"literal": "pass", "binding": "pass", "measure": "pass", "not_tracked": "pass",
                              "period": "pass"}
        assert not g.replaced

    def test_a_not_tracked_question_answered_in_words_without_not_available_is_replaced(self):
        g = guard.run("Qual è l'IVA a debito?", _final("È un importo contenuto.", asked="not_tracked"), FETCHED)
        assert g.verdicts["not_tracked"].status == guard.FAIL and g.replaced and "IVA" in g.replacement

    def test_a_slot_of_another_concept_fails_the_turn(self):
        g = guard.run("Qual è il margine di maggio?", _final("{pnl.ebit@2026-05}", asked="pnl.mdc"), FETCHED)
        assert g.verdicts["measure"].status == guard.FAIL
        assert g.verdicts["measure"].detail["wrong_slots"] == {"pnl.ebit@2026-05": "result"}
        assert g.replaced and "margine" in g.replacement

    def test_slots_of_the_asked_concept_pass(self):
        g = guard.run("Qual è il margine di maggio?",
                      _final("{pnl.mdc@2026-05}, pari al {pnl.mdc_pct@2026-05}", asked="pnl.mdc"), FETCHED)
        assert g.verdicts["measure"].status == guard.PASS and not g.replaced

    def test_as_approved_a_context_slot_of_another_concept_fails_too(self):
        # ⚠️ The contract as approved (section 7): "if the extractor finds a concept and an answer slot
        # has another, the turn fails". The first live smoke (2 Oct 2026) showed this replacing a
        # correct answer that gave the margin WITH its revenue. Reported to the product owner as a proposal; until
        # he decides, the rule is the approved one, and this test holds it.
        g = guard.run("Qual è il margine di maggio?",
                      _final("{pnl.mdc@2026-05} su ricavi di {pnl.vp@2026-05}", asked="pnl.mdc"), FETCHED)
        assert g.verdicts["measure"].status == guard.FAIL and g.replaced

    def test_two_concepts_in_the_question_admit_both(self):
        g = guard.run("Quali sono i ricavi e il margine di maggio?",
                      _final("{pnl.vp@2026-05} e {pnl.mdc@2026-05}"), FETCHED)
        assert g.verdicts["measure"].status == guard.PASS

    def test_an_overview_admits_every_concept(self):
        g = guard.run("Com'è andato il mese?",
                      _final("{pnl.vp@2026-05}, {pnl.mdc@2026-05}, {pnl.ebit@2026-05}", asked="overview"), FETCHED)
        assert g.verdicts["measure"].status == guard.PASS

    def test_the_two_signals_disagreeing_flags_the_turn(self):
        g = guard.run("Qual è il margine di maggio?", _final("{pnl.mdc@2026-05}", asked="pnl.ebit"), FETCHED)
        assert g.verdicts["measure"].status == guard.FLAG and not g.replaced

    def test_a_muto_extractor_uses_the_models_own_statement_and_says_so(self):
        # C8
        g = guard.run("E allora?", _final("{pnl.mdc@2026-05}", asked="pnl.mdc"), FETCHED)
        assert g.verdicts["measure"].status == guard.PASS
        assert g.verdicts["measure"].detail["extractor"] == "muto"
        g = guard.run("E allora?", _final("{pnl.vp@2026-05}", asked="pnl.mdc"), FETCHED)
        assert g.verdicts["measure"].status == guard.FAIL

    def test_a_muto_extractor_and_a_model_that_says_not_tracked_with_a_slot(self):
        g = guard.run("E allora?", _final("{pnl.vp@2026-05}", asked="not_tracked"), FETCHED)
        assert g.verdicts["not_tracked"].status == guard.FAIL and g.replaced

    def test_the_models_own_not_tracked_does_not_replace_an_answer_in_words(self):
        # Giulia on "in che cosa l'applicazione è diversa dal commercialista?": no word of the
        # lexicon, the model called it not_tracked, and the answer was replaced by a sentence
        # about measures (first run of the eval, 2 Oct). In words only it is flagged, not replaced.
        g = guard.run("In che cosa è diversa dal commercialista?",
                      _final("Si concentra sui margini per linea.", asked="not_tracked"), {})
        assert g.verdicts["not_tracked"].status == guard.FLAG and not g.replaced
        g = guard.run("In che cosa è diversa dal commercialista?",
                      _final("La guida non ne parla.", asked="not_tracked", not_available=True), {})
        assert g.verdicts["not_tracked"].status == guard.PASS

    def test_a_question_with_a_measured_and_an_unmeasured_part_keeps_the_answer_and_adds_a_line(self):
        g = guard.run("Quanto abbiamo incassato e quali sono i ricavi di maggio?",
                      _final("I ricavi sono {pnl.vp@2026-05}."), FETCHED)
        assert not g.replaced and g.verdicts["not_tracked"].status == guard.FLAG
        assert "incassi" in g.appended

    def test_the_replaced_answer_is_never_the_models(self):
        g = guard.run("Quanto abbiamo incassato?", _final("Abbiamo incassato {pnl.vp@2026-05}."), FETCHED)
        assert "pnl.vp" not in g.replacement and "193" not in g.replacement

    def test_every_check_has_its_own_verdict(self):
        g = guard.run("Qual è il VP di maggio?", _final("{pnl.vp@2026-05}"), FETCHED)
        assert set(g.verdicts) == set(guard.CHECKS) == set(g.to_dict()["verdicts"])


