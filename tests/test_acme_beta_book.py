# SPDX-License-Identifier: Apache-2.0
"""
ACME_BETA S.r.l. (fictitious; `synthetic/acme_beta_seed4`): the second synthetic company, with the sales side
(docs/hackathon/ACME_BETA_DESIGN_20261206.md). What is held here is what the probes will lean on: the sales
export ties to the recorded engine, November is in work and December empty, the revenue has the reference
shape, and every planted story is in the data. Reads committed files only: no engine, no model.
"""
import csv
import json
import os
from collections import defaultdict

import pytest

from ecai_harness import book, sections
from ecai_harness.recorded_book import RecordedBook

SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_beta_seed4")
CLOSED = [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 11)]
SEASON = (0.80, 0.90, 1.10, 1.15, 1.15, 1.05, 1.00, 0.35, 1.00, 1.05, 1.10, 0.75)


def _load(name):
    with open(os.path.join(SEED, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def export():
    from ecai_harness import sales
    return sales.read_export_rows(SEED)


@pytest.fixture(scope="module")
def plan():
    return _load("sales_plan.json")


@pytest.fixture(scope="module")
def stories():
    return _load("sales_stories.json")


@pytest.fixture(scope="module")
def by_customer_month(export):
    out = defaultdict(float)
    for r in export:
        out[(r["codice_cliente"], r["data_documento"][:7])] += float(r["importo"])
    return out


@pytest.fixture
def acme_beta():
    rb = RecordedBook.load(os.path.join(SEED, "book.json"))
    book.set_book(rb)
    yield rb
    book.set_book(None)


def _months(by, code, year, upto=12):
    return [by[(code, f"{year}-{m:02d}")] for m in range(1, upto + 1)]


# ---- the export ties to the engine ------------------------------------------------------------------
def test_every_closed_month_of_the_export_is_the_p_and_l_revenue_and_the_invoiced_total(acme_beta, export):
    month = defaultdict(float)
    for r in export:
        month[r["data_documento"][:7]] += float(r["importo"])
    for p in CLOSED:
        if p <= "2026-09":                            # the P&L stops at the last adjusted month (the product owner, 6 Dec)
            slots = sections.t_pnl_month(p)["slots"]
            assert slots[f"pnl.ricavi_a1@{p}"] == pytest.approx(month[p], abs=0.01), p
        fatt = sections.t_fatturato(p)["slots"]
        assert fatt[f"fatt.emesse@{p}"] == pytest.approx(month[p], abs=0.01), p   # invoiced = earned


def test_november_is_in_work_and_december_is_empty(acme_beta, export):
    nov = sections.t_pnl_month("2026-11")
    assert nov["complete"] is False and nov["slots"] == {} and nov["refused"] == "month_open"   # D7
    days = {int(r["data_documento"][8:10]) for r in export if r["data_documento"].startswith("2026-11")}
    assert days and max(days) <= 20                                   # invoices to the 20th only
    assert not [r for r in export if r["data_documento"].startswith("2026-12")]
    dec = sections.t_pnl_month("2026-12")
    assert dec["complete"] is False and dec["slots"] == {} and dec["refused"] == "month_open"


def test_november_leaves_purchase_rows_to_decide_in_every_band(acme_beta):
    """8 Dec 2026 (the UX session for the product owner, Nicola's Decisioni screen): November's purchase register leaves
    rows to decide, over every band classification_breakdown reports, and nothing is confirmed."""
    b = book.get_book()
    pend = b.pending_transactions("2026-11", "ricevute")
    assert 5 <= len(pend) <= 8
    conf = [float(c or 0) for c in pend["classification_confidence"]]
    assert any(c >= 0.95 for c in conf)                               # high: a proposal to confirm
    assert any(0 < c < 0.95 for c in conf)                            # low: a weak proposal, wants a look
    assert any(c <= 0 for c in conf)                                  # none: nothing matched
    ledger = {b.ledger_supplier_key(n) for n in b.ledger_suppliers(2026)}
    assert any(b.ledger_supplier_key(cp) in ledger for cp in pend["counterparty"])   # Tier 0.4: no rule learned
    assert b.decision_progress("2026-11")["pending"] == len(pend)       # the purchases are what Nicola decides
    assert b.classification_breakdown("2026-11", "ricevute")["ricevute"]["low"] >= 1


def test_every_export_line_and_customer_is_in_the_plan(export, plan):
    lines = {(l["code"], l["name"]) for l in plan["lines"]}
    customers = {c["code"]: c["name"] for c in plan["customers"]}
    for r in export:
        assert (r["codice_linea"], r["linea"]) in lines
        assert customers[r["codice_cliente"]] == r["cliente"]
    assert {b["code"] for b in plan["budget"]} <= set(customers)


# ---- the shape --------------------------------------------------------------------------------
def test_2025_concentration_follows_the_reference_within_two_points(by_customer_month):
    year = defaultdict(float)
    for (code, period), v in by_customer_month.items():
        if period.startswith("2025"):
            year[code] += v
    v = sorted(year.values(), reverse=True)
    t = sum(v)
    for k, ref in ((1, .043), (5, .171), (10, .293), (20, .413), (55, .624)):
        assert abs(sum(v[:k]) / t - ref) <= 0.02, (k, sum(v[:k]) / t)
    assert len(v) >= 250                                              # a long tail of small customers


def test_a_slow_start_then_the_recovery_from_the_spring(export, plan):
    month = defaultdict(float)
    for r in export:
        month[r["data_documento"][:7]] += float(r["importo"])
    budget = defaultdict(float)
    for b in plan["budget"]:
        budget[b["period"]] += b["budget"]
    q1 = sum(month[f"2026-0{m}"] for m in (1, 2, 3)) / sum(month[f"2025-0{m}"] for m in (1, 2, 3))
    autumn = sum(month[f"2026-{m:02d}"] for m in (9, 10)) / sum(month[f"2025-{m:02d}"] for m in (9, 10))
    assert q1 < 0.9 < 1.0 < autumn
    ytd = sum(month[f"2026-{m:02d}"] for m in range(1, 11)) / sum(budget[f"2026-{m:02d}"] for m in range(1, 11))
    assert 0.85 <= ytd <= 0.95                                        # behind the budget to October


# ---- the stories --------------------------------------------------------------------------------
def _story(stories, name):
    return [c for c, s in stories.items() if s["story"] == name]


def test_the_targets_one_ahead_two_behind_two_with_nothing(plan, stories, by_customer_month):
    share10 = sum(SEASON[:10]) / sum(SEASON)
    status = {}
    for t in plan["targets"]:
        done = sum(_months(by_customer_month, t["code"], 2026, 10))
        status[t["code"]] = done / (t["target_2026"] * share10)
    assert len(plan["targets"]) == 5
    assert [status[c] > 1.0 for c in _story(stories, "target_ahead")] == [True]
    assert all(status[c] < 0.75 for c in _story(stories, "target_behind")) and len(_story(stories, "target_behind")) == 2
    assert [status[c] for c in _story(stories, "target_none")] == [0.0, 0.0]


def test_a_top_three_manufacturer_falls_a_distributor_is_lost_two_are_new(stories, by_customer_month):
    (falling,) = _story(stories, "falling")
    assert sum(_months(by_customer_month, falling, 2026, 10)) < 0.75 * sum(_months(by_customer_month, falling, 2025, 10))
    (lost,) = _story(stories, "lost")
    m = _months(by_customer_month, lost, 2026, 11)
    assert all(m[:3]) and not any(m[3:])                               # nothing after March
    for code, first in ((_story(stories, "target_ahead")[0], 4), (_story(stories, "new")[0], 7)):
        m = _months(by_customer_month, code, 2026, 11)
        assert not any(m[:first - 1]) and all(m[first - 1:10])
        assert not any(_months(by_customer_month, code, 2025))


def test_a_spring_only_team_a_credit_note_and_two_near_identical_names(stories, by_customer_month, plan):
    (spring,) = _story(stories, "spring_only")
    m = _months(by_customer_month, spring, 2026, 11)
    assert [i + 1 for i, v in enumerate(m) if v] == [3, 4, 5]
    (credit,) = _story(stories, "credit_note")
    assert by_customer_month[(credit, "2026-06")] < 0
    twins = sorted(stories[c]["name"] for c in _story(stories, "twin"))
    assert twins == ["CLIENTE MOTORICAMBI EMILIA SNC", "CLIENTE MOTORICAMBI EMILIANA SPA"]
    kinds = {c["code"]: c["kind"] for c in plan["customers"]}
    assert len({kinds[c] for c in _story(stories, "twin")}) == 2       # different kinds of customer


def test_the_company_is_said_to_be_fictitious(plan):
    meta = _load("golden.json")["meta"]
    assert "fictitious" in meta["company"] and "fictitious" in plan["company"]
