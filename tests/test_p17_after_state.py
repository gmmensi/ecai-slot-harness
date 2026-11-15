# SPDX-License-Identifier: Apache-2.0
"""
P17 (adopted 15 Nov 2026): a tool refuses a period after the period in work. Found on four model runs
of the synthetic book: asked for December, the margin per line "up to December" answered with the
figures to August, labelled December. The refusal comes from `Toolbox.run`, before the tool is called.
"""
import pytest

from ecai_harness import periods, sections
from ecai_harness.toolbox import ToolSpec, Toolbox

STATE = "2026-08"


@pytest.mark.parametrize("period,after", [
    ("2026-08", False), ("2026-09", True), ("2026-12", True), ("2027-01", True), ("2025-12", False),
    ("2026-Q3", False),            # the quarter in work: partial, its section says so
    ("2026-Q4", True), ("2026-Q1", False),
    ("2026-YTD", False), ("2026-YTD-08", False), ("2026-YTD-09", True), ("2026-YTD-12", True),
    ("2026", False), ("2027", True), ("2027-YTD", True),
])
def test_what_is_after_the_period_in_work(period, after):
    assert periods.after_state(period, STATE) is after


def test_the_refusal_names_both_periods_and_says_there_are_no_data():
    r = periods.check_after_state("2026-12", STATE, cumulative=True)["error"]
    assert r["code"] == "PERIOD_AFTER_STATE" and r["requested"] == "2026-12" and r["state_period"] == STATE
    assert "dicembre 2026" in r["message"] and "agosto 2026" in r["message"] and "non ci sono dati" in r["message"]
    assert periods.check_after_state("2026-07", STATE, cumulative=True) is None


def test_only_a_cumulative_request_is_refused():
    assert periods.check_after_state("2026-12", STATE) is None                      # a month: a section of nulls
    assert periods.check_after_state("2026-Q4", STATE) is None                      # a quarter: the same
    assert periods.check_after_state("2026-YTD-12", STATE)["error"]["code"] == "PERIOD_AFTER_STATE"
    assert periods.check_after_state("2026-YTD", STATE) is None                     # to the last closed month


def test_a_cumulative_tool_is_not_called_for_a_month_after_the_period_in_work():
    called = []

    def margin(upto_period):
        called.append(upto_period)
        return {"slots": {}}

    box = Toolbox([ToolSpec("segment_margin", margin, "x", {"upto_period": sections.P_MONTH},
                            ("upto_period",), ("upto_period",))])
    q = "Mi mostra il margine di contribuzione per dicembre 2026?"
    r = box.run("segment_margin", {"upto_period": "2026-12"}, question=q, state_period=STATE)
    assert r["error"]["code"] == "PERIOD_AFTER_STATE" and r["error"]["tool"] == "segment_margin"
    assert called == []
    ok = box.run("segment_margin", {"upto_period": "2026-08"}, question="Il margine di agosto?", state_period=STATE)
    assert "error" not in ok and called == ["2026-08"]


def test_a_key_or_a_single_month_after_the_period_in_work_is_not_refused():
    box = Toolbox([ToolSpec("explain_figure", lambda key: {"slots": {}}, "x",
                            {"key": {"type": "string"}}, ("key",), (), ("key",)),
                   ToolSpec("pnl_month", lambda period: {"slots": {}}, "x", {"period": sections.P_MONTH},
                            ("period",), ("period",))])
    assert "error" not in box.run("explain_figure", {"key": "pnl.cd@2026-11"},
                                  question="Da dove viene il costo di novembre?", state_period=STATE)
    assert "error" not in box.run("pnl_month", {"period": "2026-12"}, question="dicembre 2026", state_period=STATE)


def test_a_year_to_date_to_a_month_after_the_period_in_work_is_refused():
    box = Toolbox([ToolSpec("pnl_ytd", lambda period: {"slots": {}}, "x", {"period": sections.P_YTD},
                            ("period",), ("period",))])
    r = box.run("pnl_ytd", {"period": "2026-YTD-12"}, question="Da inizio anno a dicembre 2026?", state_period=STATE)
    assert r["error"]["code"] == "PERIOD_AFTER_STATE"
