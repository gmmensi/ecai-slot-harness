# SPDX-License-Identifier: Apache-2.0
"""
The slot keys and the renderer (CONTRACT.md sections 2, 4 and 6). Pure: no database, no model.
"""
from __future__ import annotations

import pytest

from ecai_harness import render, slots
from ecai_harness.slots import InvalidKey


# ---------------------------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------------------------
class TestKeys:
    @pytest.mark.parametrize("raw", [
        "pnl.vp@2026-03", "pnl.ebit@2026-Q2", "pnl.mdc_pct@2026-YTD-07", "pnl.mdc@2026-YTD", "pnl.vp@2026",
        "seg.mdc@2026-YTD-07#_RIVENDITA", "count.pending@2026-07#ricevute", "count.pending@2026-07",
        "contrib.cd@2026-05#cost_ledger", "row.amount@2026-05#t3518", "centro.vp@2026-03#c51",
        "pnl.vp.delta_eur@2026-Q2~2026-Q1", "pnl.mdc_pct.delta_pp@2026-07~2026-06",
        "be.revenue_break_even@2026-YTD#cumulative",
    ])
    def test_the_examples_of_the_contract_parse(self, raw):
        assert slots.parse_key(raw).raw == raw

    @pytest.mark.parametrize("raw", [
        "", "pnl.vp", "pnl.vp@", "pnl.vp@marzo", "pnl.vp@2026-13", "pnl.vp@2026-Q5", "PNL.VP@2026-03",
        "pnl.vp @2026-03", "pnl.boh@2026-03", "pnl.ricavi@2026-07", "pnl.vp@2026-03#_RIVENDITA",
        "seg.mdc@2026-YTD-07", "seg.mdc@2026-YTD-07#rivendita", "count.pending@2026-07#tutte",
        "pnl.vp.delta_eur@2026-Q2", "pnl.vp@2026-Q2~2026-Q1", "pnl.vp.delta_pp@2026-07~2026-06",
        "pnl.mdc_pct.delta_eur@2026-07~2026-06", "pnl.vp.piu@2026-07~2026-06", "pnl.vp@2026-03#",
        "pnl.vé@2026-03", None, 12,
    ])
    def test_a_key_that_does_not_parse_is_not_a_key(self, raw):
        with pytest.raises(InvalidKey):
            slots.parse_key(raw)

    def test_account_codes_and_document_numbers_are_not_slots(self):
        for raw in ("acct:06091802", "06091802", "doc.152@2026-07"):
            with pytest.raises(InvalidKey):
                slots.parse_key(raw)

    def test_every_measure_has_the_fields_the_contract_lists(self):
        for m in slots.REGISTRY.values():
            assert m.label_it and m.label_en
            assert m.unit in slots.UNITS and m.basis in slots.BASES and m.level in slots.LEVELS
            assert m.concept and m.capability in ("base", "sales")   # "sales": ACME_BETA, Anna (6 Dec 2026)
            if m.part_of:
                assert m.part_of in slots.REGISTRY

    def test_the_first_release_carries_the_families_of_the_contract(self):
        names = set(slots.REGISTRY)
        for expected in ("pnl.vp", "pnl.ricavi_a1", "pnl.var_rimanenze", "pnl.cd", "pnl.mdc", "pnl.mdc_pct",
                         "pnl.cii", "pnl.mil", "pnl.gc", "pnl.gam", "pnl.ebit", "pnl.ebit_pct", "pnl.ebitda",
                         "pnl.dep", "seg.vp", "seg.cd", "seg.mdc", "seg.mdc_pct", "centro.vp",
                         "centro.share_pct", "fatt.emesse", "fatt.ricevute", "out.capex", "out.ric_plur",
                         "out.altri", "out.altri_ric", "count.rows_total", "count.decided", "count.pending",
                         "count.excluded_not_reviewed", "count.rules_learned", "be.revenue_break_even"):
            assert expected in names

    def test_invoiced_is_never_called_vp(self):
        assert slots.REGISTRY["fatt.emesse"].basis == "fatturato"
        assert slots.REGISTRY["fatt.emesse"].concept == "revenue_invoiced"
        assert slots.REGISTRY["pnl.vp"].concept == "revenue_earned"

    def test_a_delta_takes_its_unit_from_its_suffix_and_its_concept_from_its_measure(self):
        k = slots.parse_key("pnl.vp.delta_pct@2026-07~2026-06")
        assert (k.unit, k.concept, k.compare_to) == ("pct", "revenue_earned", "2026-06")
        assert slots.parse_key("pnl.mdc_pct.delta_pp@2026-07~2026-06").unit == "pp"

    @pytest.mark.parametrize("period,label", [
        ("2026-03", "mar 2026"), ("2026-Q2", "Q2 2026"), ("2026", "2026"), ("2026-YTD-07", "gen–lug 2026"),
        ("2026-YTD", "da inizio 2026")])
    def test_period_labels(self, period, label):
        assert slots.period_label(period) == label

    def test_make_key_refuses_what_parse_would_refuse(self):
        assert slots.make_key("seg.mdc", "2026-YTD-07", "_RIVENDITA") == "seg.mdc@2026-YTD-07#_RIVENDITA"
        with pytest.raises(InvalidKey):
            slots.make_key("seg.mdc", "2026-YTD-07")


# ---------------------------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------------------------
class TestNumbers:
    @pytest.mark.parametrize("value,unit,shown", [
        (187654.32, "eur", "€ 187.654"), (-48213.6, "eur", "€ -48.214"), (3.83, "eur", "€ 3,83"),
        (999.5, "eur", "€ 999,50"), (1000, "eur", "€ 1.000"), (0, "eur", "€ 0,00"),
        (27.4, "pct", "27,4%"), (-42.7, "pct", "-42,7%"), (1.24, "pp", "+1,2 pp"), (-3.0, "pp", "-3,0 pp"),
        (147, "count", "147"), (1346, "count", "1.346")])
    def test_italian_separators_and_the_rules_of_section_6(self, value, unit, shown):
        assert render.format_value(value, unit) == shown

    def test_a_negative_amount_keeps_its_minus_sign(self):
        assert "-" in render.format_value(-31847.26, "eur")

    @pytest.mark.parametrize("n,words", [
        (0, "zero"), (21, "ventuno"), (28, "ventotto"), (23, "ventitré"), (100, "cento"), (180, "centottanta"),
        (1000, "mille"), (187654, "centottantasettemila seicentocinquantaquattro"), (1000000, "un milione")])
    def test_numbers_in_words(self, n, words):
        assert render.number_words(n) == words

    def test_the_spoken_form_of_the_contracts_own_example(self):
        r = render.render("{pnl.vp@2026-03}", {"pnl.vp@2026-03": 187654.32})
        assert r.chips[0].spoken == ("valore della produzione di marzo duemilaventisei, "
                                     "centottantasettemila seicentocinquantaquattro euro")


# ---------------------------------------------------------------------------------------------
# Chips
# ---------------------------------------------------------------------------------------------
FETCHED = {"pnl.vp@2026-03": 187654.32, "pnl.vp@2026-02": 61230.45, "pnl.mdc_pct@2026-03": 27.4,
           "pnl.mdc_pct@2026-02": -42.7, "pnl.var_rimanenze@2026-03": None, "pnl.ebit@2026-02": -93518.0,
           "fatt.emesse@2026-03": 180000.0, "pnl.ricavi_a1@2026-03": 187654.32,
           "seg.vp@2026-YTD-03#_RIVENDITA": 300000.0, "pnl.ricavi_a1@2026-YTD-03": 331578.20,
           "count.pending@2026-03": 5, "count.decided@2026-03": 142}


def _one(answer, fetched=FETCHED):
    r = render.render(answer, fetched)
    assert len(r.chips) == 1
    return r.chips[0]


class TestChips:
    def test_a_fetched_value_is_printed_with_label_period_and_basis(self):
        c = _one("{pnl.vp@2026-03}")
        assert c.status == "ok" and c.text == "[Valore della produzione · mar 2026 · competenza: € 187.654]"

    def test_a_null_is_a_dash_and_says_not_measured(self):
        c = _one("{pnl.var_rimanenze@2026-03}")
        assert c.status == "null" and render.DASH in c.text and render.NOT_MEASURED in c.text
        assert "0" not in c.text.replace("2026", "")
        assert not c.flagged

    def test_a_key_not_fetched_this_turn_is_a_dash_and_flags_the_turn(self):
        r = render.render("{pnl.vp@2026-01}", FETCHED)
        assert r.chips[0].status == "not_fetched" and render.NOT_AVAILABLE in r.text and r.flagged

    def test_a_key_that_does_not_parse_is_a_dash_and_flags_the_turn(self):
        r = render.render("{pnl.ricavi@2026-03}", FETCHED)
        assert r.chips[0].status == "invalid" and render.INVALID_REF in r.text and r.flagged

    def test_the_renderer_never_fetches(self):
        # nothing in `render` can reach a database or a tool: an empty mapping gives only dashes
        r = render.render("{pnl.vp@2026-03} {pnl.mdc_pct@2026-03}", {})
        assert [c.status for c in r.chips] == ["not_fetched", "not_fetched"]

    def test_a_count_has_no_basis_on_its_chip(self):
        assert _one("{count.pending@2026-03}").text == "[Righe in sospeso · mar 2026: 5]"

    def test_text_around_the_chips_is_kept_as_written(self):
        r = render.render("Il VP di marzo è {pnl.vp@2026-03}, bene.", FETCHED)
        assert r.text.startswith("Il VP di marzo è [") and r.text.endswith("], bene.")
        assert [type(s).__name__ for s in r.segments] == ["str", "Chip", "str"]

    def test_a_typed_number_is_marked(self):
        answer = "Sono 5 righe"
        r = render.render(answer, FETCHED, literal_spans=[(5, 6)])
        assert r.text == "Sono 5" + render.LITERAL_MARK + " righe"


class TestExpressions:
    def test_diff_and_pct_change(self):
        assert _one("{=diff(pnl.vp@2026-03,pnl.vp@2026-02)}").text == "[Differenza · calcolato: € 126.424]"
        c = _one("{=pct_change(pnl.vp@2026-03, pnl.vp@2026-02)}")
        assert c.text == "[Variazione % · calcolato: 206,5%]" and c.sources == ["pnl.vp@2026-03", "pnl.vp@2026-02"]

    def test_pp_diff_wants_two_percentages(self):
        assert _one("{=pp_diff(pnl.mdc_pct@2026-03,pnl.mdc_pct@2026-02)}").text == \
            "[Differenza in punti · calcolato: +70,1 pp]"
        assert _one("{=pp_diff(pnl.vp@2026-03,pnl.vp@2026-02)}").status == "invalid"

    def test_percent_and_points_never_mix(self):
        assert _one("{=diff(pnl.mdc_pct@2026-03,pnl.mdc_pct@2026-02)}").status == "invalid"
        assert _one("{=diff(pnl.vp@2026-03,pnl.mdc_pct@2026-03)}").status == "invalid"

    def test_a_base_not_positive_prints_ns(self):
        c = _one("{=pct_change(pnl.vp@2026-03,pnl.ebit@2026-02)}")
        assert c.status == "not_significant" and render.NOT_SIGNIFICANT in c.text
        assert _one("{=ratio(pnl.vp@2026-03,pnl.ebit@2026-02)}").status == "not_significant"

    def test_a_comparison_across_bases_is_refused(self):
        assert _one("{=diff(pnl.vp@2026-03,fatt.emesse@2026-03)}").status == "invalid"
        assert _one("{=ratio(fatt.emesse@2026-03,pnl.vp@2026-03)}").status == "invalid"

    def test_share_wants_a_part_of_the_whole_by_the_registry(self):
        c = _one("{=share(seg.vp@2026-YTD-03#_RIVENDITA,pnl.ricavi_a1@2026-YTD-03)}")
        assert c.status == "ok" and c.text == "[Quota · calcolato: 90,5%]"
        assert _one("{=share(pnl.vp@2026-03,pnl.ricavi_a1@2026-03)}").status == "invalid"       # the whole of the part
        assert _one("{=share(seg.vp@2026-YTD-03#_RIVENDITA,pnl.ricavi_a1@2026-03)}").status == "invalid"  # periods

    def test_sum_takes_at_most_six_terms_of_one_measure(self):
        assert _one("{=sum(pnl.vp@2026-03,pnl.vp@2026-02)}").text == "[Somma · calcolato: € 248.885]"
        assert _one("{=sum(pnl.vp@2026-03,pnl.ricavi_a1@2026-03)}").status == "invalid"
        seven = ",".join(["pnl.vp@2026-03"] * 7)
        assert _one("{=sum(" + seven + ")}").status == "invalid"

    def test_a_null_term_makes_the_expression_a_dash(self):
        c = _one("{=diff(pnl.var_rimanenze@2026-03,pnl.vp@2026-03)}")
        assert c.status == "null" and render.DASH in c.text

    def test_a_term_not_fetched_makes_the_expression_a_dash_and_flags(self):
        c = _one("{=diff(pnl.vp@2026-03,pnl.vp@2026-01)}")
        assert c.status == "not_fetched" and c.flagged

    def test_no_nesting_and_no_other_arithmetic(self):
        assert _one("{=diff(pnl.vp@2026-03,=diff(pnl.vp@2026-03,pnl.vp@2026-02))}").status == "invalid"
        assert _one("{=media(pnl.vp@2026-03,pnl.vp@2026-02)}").status == "invalid"
        assert _one("{=diff(pnl.vp@2026-03)}").status == "invalid"

    def test_the_result_is_labelled_calcolato(self):
        assert render.CALCULATED in _one("{=diff(pnl.vp@2026-03,pnl.vp@2026-02)}").text

    def test_a_byte_token_of_the_runtime_inside_a_key_is_dropped_and_nothing_is_guessed(self):
        # first screening run, 2 Oct: `{pnl.vp@20<0xC2>26-02}` under JSON-constrained decoding
        r = render.render("{pnl.vp@20<0xC2>26-03} e {pnl.vp@2<0xA0>2026-03}", FETCHED)
        assert [c.status for c in r.chips] == ["ok", "invalid"]             # the second does not parse: a dash
        assert r.chips[0].raw == "pnl.vp@2026-03" and "€ 187.654" in r.chips[0].text
        assert render.keys_in_answer("{pnl.vp@20<0xC2>26-03}") == ["pnl.vp@2026-03"]
        assert render.render("{pnl.vp@20<0xC2>26-01}", FETCHED).chips[0].status == "not_fetched"

    def test_keys_in_answer_lists_slots_and_expression_terms_once(self):
        answer = "{pnl.vp@2026-03} {=diff(pnl.vp@2026-03,pnl.vp@2026-02)} {pnl.mdc_pct@2026-03}"
        assert render.keys_in_answer(answer) == ["pnl.vp@2026-03", "pnl.vp@2026-02", "pnl.mdc_pct@2026-03"]


def test_a_change_begins_with_its_sign_and_a_level_does_not():
    """The v2.25 lesson, raised by the UX session on 6 Dec 2026: a delta is read from its first character."""
    from ecai_harness import render
    assert render.format_delta(-98317.4, "eur") == "-€ 98.317" and render.format_delta(12000, "eur") == "+€ 12.000"
    assert render.format_delta(5.23, "pct") == "+5,2%" and render.format_delta(0, "eur") == "€ 0,00"
    assert render.format_value(-98317.4, "eur") == "€ -98.317"                    # a level keeps its form
    k = "pnl.vp.delta_eur@2026-06~2026-05"
    out = render.render(f"Variazione: {{{k}}}.", {k: -98317.4})
    assert "-€ 98.317" in out.text


def test_the_break_even_label_says_it_is_monthly():
    from ecai_harness import slots
    assert slots.REGISTRY["be.revenue_break_even"].label_it == "Ricavi mensili di pareggio"
