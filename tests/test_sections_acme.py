# SPDX-License-Identifier: Apache-2.0
"""
The rules of the sections, stated on the books of ACME S.r.l. (fictitious; `synthetic/acme_seed0`).
Every figure is the recorded engine's; what is tested is what the sections make of it: the KEY of
each figure, a dash (`None`) for what was not measured, a key left out where a measure does not
apply, and the notes the model may quote. `test_recorded_book.py` holds the full outputs.
"""
import os

import pytest

from ecai_harness import book, personas, sections, slots
from ecai_harness.recorded_book import RecordedBook

SEED0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_seed0", "book.json")


@pytest.fixture(autouse=True)
def acme():
    rb = RecordedBook.load(SEED0)
    book.set_book(rb)
    yield rb
    book.set_book(None)


def k(name, period, scope=None, **kw):
    return slots.make_key(name, period, scope, **kw)


# ---- a non-measurement is a dash, never a zero ----------------------------------------------------
def test_the_slots_of_a_period_with_nothing_loaded_are_all_dashes():
    """The dash rule holds where the slots are built (a quarter or a year before the first one loaded)."""
    out = sections._pnl_slots({"has_data": False}, "2026-11")
    assert out and all(v is None for v in out.values())
    assert sections._pnl_notes({"has_data": False}, monthly=True) == [sections.N_NO_DATA]


def test_without_depreciation_ebitda_and_depreciation_are_dashes_never_zeros():
    d = {"has_data": True, "vp": 100.0, "ebit": 10.0, "ebitda": 10.0, "depreciation": 0.0, "has_depreciation": False}
    out = sections._pnl_slots(d, "2026-07")
    assert out[k("pnl.ebitda", "2026-07")] is None and out[k("pnl.dep", "2026-07")] is None
    assert out[k("pnl.ebit", "2026-07")] == 10.0
    assert sections.N_NO_DEP in sections._pnl_notes(d, monthly=True)


# ---- an open month gives no figure (the product owner, 6 Dec, D7, applied to Lorenzo the same day) ---------------
@pytest.mark.parametrize("call", [
    lambda: sections.t_pnl_month("2026-07"),            # loaded, no depreciation: not closed
    lambda: sections.t_pnl_month("2026-08"),            # the month in work
    lambda: sections.t_pnl_month("2026-11"),            # not started, in a year with data
    lambda: sections.t_pnl_quarter("2026-Q3"),
    lambda: sections.t_pnl_ytd("2026-YTD-08"),
    lambda: sections.t_compare_periods("2026-06", "2026-07"),
    lambda: sections.t_segment_margin("2026-08"),
    lambda: sections.t_centro_revenue("2026-07"),
    lambda: sections.t_fatturato("2026-08"),
    lambda: sections.t_break_even("2026-YTD-07"),
    lambda: sections.t_out_of_ebit("2026-YTD-08"),
    lambda: sections.t_explain_figure("pnl.cd@2026-08"),
])
def test_a_period_with_a_month_not_closed_gives_no_figure_and_the_owner_s_sentence(call):
    s = call()
    assert s["slots"] == {} and s["refused"] == "month_open" and s["complete"] is False
    assert s["notes"][0] == "Il mese non è ancora chiuso, pertanto non si possono dare indicazioni."


def test_a_longer_period_names_its_months_not_closed():
    s = sections.t_pnl_ytd("2026-YTD-08")
    assert any("luglio 2026" in n and "agosto 2026" in n for n in s["notes"])


def test_the_year_to_date_alone_and_the_invoiced_to_date_stop_at_the_last_closed_month():
    assert sections.t_pnl_ytd("2026-YTD")["months"][-1] == "2026-06"
    assert sections.t_fatturato("2026-YTD")["months"][-1] == "2026-06"
    assert "refused" not in sections.t_out_of_ebit("2026-YTD")


def test_nicola_still_helps_to_close_an_open_month():
    for s in (sections.t_close_checklist("2026-08"), sections.t_period_completeness("2026-08"),
              sections.t_next_step("2026-08")):
        assert "refused" not in s


def test_ebitda_is_ebit_plus_depreciation_where_both_are_measured():
    s = sections.t_pnl_month("2026-03")["slots"]
    assert s[k("pnl.ebitda", "2026-03")] == pytest.approx(s[k("pnl.ebit", "2026-03")] + s[k("pnl.dep", "2026-03")])


def test_the_inventory_line_is_a_dash_where_no_adjustment_was_booked():
    assert sections.t_pnl_month("2026-03")["slots"][k("pnl.var_rimanenze", "2026-03")] is None
    june = sections.t_pnl_month("2026-06")
    assert june["slots"][k("pnl.var_rimanenze", "2026-06")] > 0
    assert sections.N_ADJUSTMENT in june["notes"]                        # one month with the adjustment is not a month


# ---- periods ------------------------------------------------------------------------------------
def test_a_closed_quarter_is_complete_and_a_quarter_with_an_open_month_is_refused():
    assert sections.t_pnl_quarter("2026-Q2")["complete"] is True
    assert sections.t_pnl_quarter("2026-Q3")["refused"] == "month_open"


def test_the_year_to_date_stops_at_the_last_closed_month_and_names_the_ones_left_out():
    s = sections.t_pnl_ytd("2026-YTD")
    assert s["months"][-1] == "2026-06"
    assert any(n.startswith("Mesi caricati ma non completi") and "lug 2026" in n and "ago 2026" in n for n in s["notes"])


def test_a_comparison_of_two_closed_months_computes_the_deltas():
    s = sections.t_compare_periods("2026-06", "2026-05")["slots"]
    vp6, vp5 = s[k("pnl.vp", "2026-06")], s[k("pnl.vp", "2026-05")]
    assert s[k("pnl.vp", "2026-06", delta="delta_eur", compare_to="2026-05")] == pytest.approx(vp6 - vp5)


def test_months_are_compared_with_months_and_quarters_with_quarters():
    assert sections.t_compare_periods("2026-06", "2026-Q1")["error"]["code"] == "INVALID_CALL"


# ---- lines --------------------------------------------------------------------------------------
def test_a_line_with_no_cost_ledger_has_revenue_and_no_margin_keys_at_all():
    s = sections.t_segment_margin("2026-06")
    period = s["period"]
    assert k("seg.vp", period, "_CONTO_LAVORO") in s["slots"]
    for name in ("seg.cd", "seg.mdc", "seg.mdc_pct", "seg.mdc_share_pct"):
        assert k(name, period, "_CONTO_LAVORO") not in s["slots"]          # absent: it does not apply
    assert sections.N_SEG_NOT_MEASURED.format(label="Conto lavorazione") in s["notes"]
    assert s["notes"][0] == sections.N_SEG_CUMULATIVE


def test_revenue_per_centro_cites_a_code_and_says_when_part_is_unattributed():
    s = sections.t_centro_revenue("2026-05")
    assert k("centro.vp", s["period"], "c1") in s["slots"]
    assert sections.N_CENTRO_REVIEW in s["notes"]


# ---- the close ----------------------------------------------------------------------------------
def test_the_open_month_lists_its_registers_still_to_review_and_to_confirm():
    s = sections.t_close_checklist("2026-08")
    status = {r["key"]: r["status"] for r in s["rows"]}
    assert status["review"] == sections.STATUS_TODO and status["commit"] == sections.STATUS_TODO
    assert s["slots"][k("count.pending", "2026-08")] > 0 and not s["complete"]


def test_a_decision_taken_after_the_confirmation_asks_to_confirm_again():
    s = sections.t_close_checklist("2026-06")
    status = {r["key"]: r["status"] for r in s["rows"]}
    assert status["commit"] == sections.STATUS_RECONFIRM
    assert s["slots"][k("count.decided_after_commit", "2026-06")] == 1


def test_a_quarter_end_without_the_stock_count_has_it_to_do():
    status = {r["key"]: r["status"] for r in sections.t_close_checklist("2026-03")["rows"]}
    assert status["inventory"] == sections.STATUS_TODO
    status = {r["key"]: r["status"] for r in sections.t_close_checklist("2026-05")["rows"]}
    assert status["inventory"] == sections.STATUS_NOT_REQUIRED


def test_the_next_step_is_the_first_open_one():
    s = sections.t_next_step("2026-08")
    assert len(s["rows"]) == 1 and s["rows"][0]["status"] in (sections.STATUS_TODO, sections.STATUS_RECONFIRM)


def test_sales_rows_are_not_listed_on_the_accrual_basis():
    s = sections.t_pending_rows("2026-08", "emesse")
    assert s["rows"] == [] and sections.N_EMESSE in s["notes"] and not s["review_required"]


# ---- decisions ----------------------------------------------------------------------------------
def test_a_supplier_in_two_lines_is_in_the_ledgers_with_no_single_line():
    row = sections.t_ledger_supplier("FORNITURE OMEGA SRL", "2026-06")["rows"][0]
    assert row["in_ledgers"] and row["segment"] is None


def test_a_supplier_the_ledgers_carry_is_proposed_as_direct_cost_on_its_line():
    row = sections.t_propose_category("METALLI GAMMA SRL", "ricevute", "2026-06")["rows"][0]
    assert row["proposed_category"] == "CD" and row["proposed_segment"] == "_PRODUZIONE"


def test_an_unknown_supplier_gets_no_proposal():
    s = sections.t_propose_category("FORNITORE SCONOSCIUTO SRL", "ricevute", "2026-06")
    assert s["rows"][0]["proposed_category"] is None and s["notes"] == [sections.N_NO_RULE]


def test_what_left_ebit_is_by_bucket():
    s = sections.t_out_of_ebit("2026-YTD")["slots"]                     # resolved to the last closed month, June
    assert s[k("out.capex", "2026-YTD-06")] > 0 and s[k("out.altri", "2026-YTD-06")] > 0


def test_a_year_to_date_with_no_month_is_keyed_by_the_month_it_stops_at():
    """the product owner, 6 Dec: the key and its period text say where the year stops (here June, closed and adjusted)."""
    s = sections.t_pnl_ytd("2026-YTD")
    assert s["period"] == "2026-YTD-06" and "pnl.mdc@2026-YTD-06" in s["slots"]
    assert not [k for k in s["slots"] if "@2026-YTD#" in k or k.endswith("@2026-YTD")]


# ---- provenance -------------------------------------------------------------------------------
def test_a_derived_figure_is_explained_by_its_formula_and_components():
    s = sections.t_explain_figure("pnl.mdc@2026-03")
    assert s["explained"] and sections.FORMULAS["pnl.mdc"] in s["notes"]
    assert set(s["slots"]) == {"pnl.mdc@2026-03", "pnl.vp@2026-03", "pnl.cd@2026-03"}


def test_a_measured_figure_names_the_feeds_that_wrote_it():
    s = sections.t_explain_figure("pnl.cd@2026-03")
    assert {r["source"] for r in s["rows"]} >= {"cost_ledger", "personnel", "depreciation"}
    assert sections.N_NOT_REGISTERED in s["notes"]


# ---- who may call what ------------------------------------------------------------------------
def test_giulia_has_no_tool_that_returns_a_figure():
    assert sections.toolbox_for("giulia", "monitor").names() == ["guide_section", "what_can_i_ask", "hand_over"]
    assert "pnl_month" in sections.toolbox_for("lorenzo", "monitor").names()
    assert set(sections.toolbox_for("nicola", "decisions").names()) <= set(personas.CONTRACT_TOOL_SETS[("nicola", "decisions")])
