# SPDX-License-Identifier: Apache-2.0
"""
Anna's tools (`ecai_harness/sales.py`) on ACME_BETA S.r.l. (fictitious; `synthetic/acme_beta_seed4`). What is
held: an open month gives no figure (the product owner, 6 Dec, D7), an ambiguous customer gives no figure, the margin per
customer is an estimate of its own, and each tool finds the story the data was built with. No engine, no model.
"""
import json
import os

import pytest

from ecai_harness import book, lexicon, sales, slots
from ecai_harness.recorded_book import RecordedBook

SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_beta_seed4")
with open(os.path.join(SEED, "sales_stories.json"), encoding="utf-8") as _f:
    _STORIES = json.load(_f)


def story(name, story_kind=None) -> str:
    """The code of a planted customer, by its name or its story (codes move with the seed; names and stories don't)."""
    hits = [k for k, v in _STORIES.items() if (v["name"] == name if story_kind is None else v["story"] == story_kind)]
    assert len(hits) == 1, (name, story_kind, hits)
    return hits[0]


EMILIA = story("CLIENTE MOTORICAMBI EMILIA SNC")
EMILIANA = story("CLIENTE MOTORICAMBI EMILIANA SPA")
ACME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_seed0", "book.json")
YTD = "2026-YTD-10"


@pytest.fixture(scope="module")
def sb():
    return sales.SalesBook.load(SEED)


@pytest.fixture(autouse=True)
def acme_beta(sb):
    book.set_book(RecordedBook.load(os.path.join(SEED, "book.json")))
    sales.set_sales_book(sb)
    yield
    sales.set_sales_book(None)
    book.set_book(None)


def _keys_are_sales(section):
    for k in section["slots"]:
        assert slots.parse_key(k).measure.capability == "sales", k


# ---- the open month: no figure, the product owner's sentence ------------------------------------------------------
@pytest.mark.parametrize("tool,args", [
    (sales.t_customer_revenue, {"customer": "C102", "period": "2026-11"}),
    (sales.t_top_customers, {"period": "2026-11"}),
    (sales.t_targets_status, {"period": "2026-12"}),
    (sales.t_customer_margin_est, {"customer": "C102", "period": "2026-Q4"}),
    (sales.t_revenue_by_line, {"period": "2026-11"}),
    (sales.t_customer_changes, {"period": "2026-YTD-11"}),
])
def test_a_period_with_a_month_not_closed_gives_no_figure(tool, args):
    s = tool(**args)
    assert s["slots"] == {} and s["refused"] == "month_open" and s["complete"] is False
    assert s["notes"][0] == "Il mese non è ancora chiuso, pertanto non si possono dare indicazioni."


def test_the_open_months_of_a_longer_period_are_named():
    s = sales.t_top_customers("2026-YTD-11")
    assert any("novembre 2026" in n for n in s["notes"])


def test_the_year_to_date_without_a_month_stops_at_the_last_closed_month():
    assert sales.months_of("2026-YTD")[-1] == "2026-10"


# ---- the customer: resolved by code or name; ambiguous gives no figure ----------------------------
def test_two_near_identical_names_need_the_full_one(sb):
    s = sales.t_customer_revenue("Motoricambi", YTD)
    assert s["refused"] == "customer_ambiguous" and s["slots"] == {} and len(s["rows"]) == 2
    assert sales.t_customer_revenue("Motoricambi Emilia", YTD)["rows"][0]["customer"] == sales.customer_scope(EMILIA)
    assert sales.t_customer_revenue("motoricambi emiliana spa", YTD)["rows"][0]["customer"] == sales.customer_scope(EMILIANA)
    assert sales.t_customer_revenue(EMILIANA, YTD)["rows"][0]["customer"] == sales.customer_scope(EMILIANA)
    assert sales.t_customer_revenue("Nessuno al mondo", YTD)["refused"] == "customer_unknown"


# ---- the stories --------------------------------------------------------------------------------
def test_the_top_customers_follow_the_reference_concentration():
    s = sales.t_top_customers("2025", n=10)
    _keys_are_sales(s)
    assert s["slots"]["cli.rank@2025#" + s["rows"][0]["customer"]] == 1
    assert 27 <= s["slots"]["conc.top10_pct@2025"] <= 31


def test_the_falling_manufacturer_and_the_comparison_with_last_year():
    s = sales.t_customer_revenue("C102", YTD)
    _keys_are_sales(s)
    assert s["slots"]["cli.delta_pct@2026-YTD-10#cust102"] < -25


def test_the_targets_one_ahead_two_behind_two_with_nothing():
    s = sales.t_targets_status(YTD)
    _keys_are_sales(s)
    assert (s["slots"]["tgt.count_ahead@2026-YTD-10"], s["slots"]["tgt.count_behind@2026-YTD-10"],
            s["slots"]["tgt.count_none@2026-YTD-10"]) == (1, 2, 2)
    assert s["slots"]["tgt.actual@2026-YTD-10#cust363"] == 0                       # measured, not a dash


def test_new_lost_and_falling_customers():
    s = sales.t_customer_changes(YTD)
    kind = {r["customer"]: r["change"] for r in s["rows"]}
    assert kind["cust361"] == kind["cust362"] == "nuovo"
    assert kind[sales.customer_scope(story(None, "lost"))] == "perso" and kind["cust102"] == "in calo"


def test_a_customer_against_its_budget_and_a_customer_not_in_the_plan():
    s = sales.t_customer_budget("C102", YTD)
    assert s["slots"]["cli.gap@2026-YTD-10#cust102"] < 0
    s = sales.t_customer_budget("C362", YTD)                                      # new in July: no budget
    assert s["slots"]["cli.budget@2026-YTD-10#cust362"] is None
    assert "cli.gap@2026-YTD-10#cust362" not in s["slots"]


def test_the_margin_per_customer_is_an_estimate_between_the_line_margins():
    seg = book.get_book().segment_margin(2026, "2026-09")["segments"]
    lo, hi = min(x["pct"] for x in seg), max(x["pct"] for x in seg)
    s = sales.t_customer_margin_est("2026-YTD-09", "C102")
    _keys_are_sales(s)
    assert lo <= s["slots"]["cli.mdc_est_pct@2026-YTD-09#cust102"] <= hi
    assert s["notes"][0].startswith("MdC stimato")
    assert not [k for k in s["slots"] if k.startswith(("seg.", "pnl."))]


def test_a_customer_by_line_and_month_and_a_line_by_customer():
    s = sales.t_customer_detail(story(None, "spring_only"), "2026-YTD-10")         # the spring-only team
    months = {k.split("@")[1].split("#")[0]: v for k, v in s["slots"].items() if k.startswith("cli.vp@2026-0")
              or k.startswith("cli.vp@2026-1")}
    assert [p for p, v in sorted(months.items()) if v] == ["2026-03", "2026-04", "2026-05"]
    s = sales.t_line_by_customer("Viteria titanio", YTD)
    assert s["rows"][0]["line"] == "c24" and any(k.startswith("cli.line_share_pct") for k in s["slots"])


def test_a_company_without_the_sales_side_gets_no_figure():
    sales.set_sales_book(None)
    book.set_book(RecordedBook.load(ACME))
    s = sales.t_top_customers("2026-07")
    assert s["slots"] == {} and s["refused"] == "no_sales"


# ---- the vocabulary: only a sales tenant has it -----------------------------------------------------
def test_margin_per_customer_is_not_tracked_without_the_sales_side_and_estimated_with_it():
    q = "Qual è il margine per cliente da inizio anno?"
    assert "customer_margin" in lexicon.default().read(q).not_tracked
    r = lexicon.for_capabilities(["sales"]).read(q)
    assert not r.not_tracked and "customer_margin" in r.allowed
    assert lexicon.for_capabilities(None) is lexicon.default()


@pytest.mark.parametrize("q", ["Quanto abbiamo fatturato a luglio rispetto a giugno?",
                               "Qual è stato l'andamento complessivo delle vendite nel mese di luglio?",
                               "Quali sono i ricavi di aprile?"])
def test_with_the_sales_side_anna_owns_the_top_line_and_lorenzo_keeps_it_without(q):
    """the product owner, 6 Dec: with the sales module every revenue question is Anna's; without it, Lorenzo's as before."""
    assert lexicon.for_capabilities(["sales"]).read(q).personas == ["anna"]
    assert "anna" not in lexicon.default().read(q).personas
    assert "lorenzo" in lexicon.default().read(q).personas


def test_with_the_sales_side_the_margin_stays_with_lorenzo():
    assert lexicon.for_capabilities(["sales"]).read("Qual è il margine di contribuzione di luglio?").personas == ["lorenzo"]


@pytest.mark.parametrize("q", ["Come stanno andando le diverse linee di prodotto da inizio anno?",
                               "Descrivi l'andamento delle vendite della linea Viteria titanio nel periodo marzo - giugno."])
def test_the_andamento_of_sales_is_anna_s_and_the_andamento_alone_is_lorenzo_s(q):
    s = lexicon.for_capabilities(["sales"])
    assert s.read(q).personas == ["anna"]
    assert s.read("Com'è andato il primo semestre?").personas == ["lorenzo"]


# ---- the tools added on 6 Dec (amendment §9, revised) -------------------------------------------------
def test_revenue_by_line_ties_to_the_p_and_l_and_compares_with_the_year_before():
    from ecai_harness import sections
    q9 = sales.t_revenue_by_line("2026-YTD-09")         # the P&L reaches September, the last adjusted month
    assert q9["slots"]["pnl.ricavi_a1@2026-YTD-09"] == pytest.approx(
        sections.t_pnl_ytd("2026-YTD-09")["slots"]["pnl.ricavi_a1@2026-YTD-09"], abs=0.01)
    s = sales.t_revenue_by_line(YTD)                   # revenue runs to the last closed month, October
    total = s["slots"]["pnl.ricavi_a1@2026-YTD-10"]
    segs = {k: v for k, v in s["slots"].items() if k.startswith("seg.vp@2026-YTD-10#")}
    assert len(segs) == 5 and sum(segs.values()) == pytest.approx(total, abs=0.01)
    assert s["against"] == "2025-YTD-10" and "pnl.ricavi_a1.delta_pct@2026-YTD-10~2025-YTD-10" in s["slots"]


def test_revenue_by_line_one_month_against_another_and_by_product_line():
    s = sales.t_revenue_by_line("2026-07", against="2026-06")
    assert s["against"] == "2026-06" and "pnl.ricavi_a1.delta_eur@2026-07~2026-06" in s["slots"]
    lines = sales.t_revenue_by_line("2026-07", detail="linea")
    cv = {k: v for k, v in lines["slots"].items() if k.startswith("centro.vp@2026-07#")}
    assert len(cv) == 11 and sum(cv.values()) == pytest.approx(lines["slots"]["pnl.ricavi_a1@2026-07"], abs=0.01)


def test_revenue_by_line_refuses_an_open_month_on_either_side_and_mixed_kinds():
    assert sales.t_revenue_by_line("2026-10", against="2026-11")["refused"] == "month_open"
    assert sales.t_revenue_by_line("2026-07", against="2026-Q2")["refused"] == "against_kind"


def test_the_target_group_against_its_budget():
    s = sales.t_targets_status(YTD)["slots"]
    actual = sum(v for k, v in s.items() if k.startswith("tgt.actual@"))
    assert s["tgt.group_actual@2026-YTD-10"] == pytest.approx(actual)
    assert s["tgt.group_gap@2026-YTD-10"] == pytest.approx(s["tgt.group_actual@2026-YTD-10"] - s["tgt.group_budget@2026-YTD-10"])


def test_the_customers_ranked_by_mdc_stimato():
    s = sales.t_customer_margin_est("2026-YTD-09", n=5)
    _keys_are_sales(s)
    ranks = {k.split("#")[1]: v for k, v in s["slots"].items() if k.startswith("cli.mdc_est_rank@")}
    est = {k.split("#")[1]: v for k, v in s["slots"].items() if k.startswith("cli.mdc_est@")}
    assert sorted(ranks.values()) == [1, 2, 3, 4, 5]
    first = min(ranks, key=ranks.get)
    assert est[first] == max(est.values())
    assert s["notes"][0].startswith("MdC stimato")


def test_anna_s_tool_set_is_seven_plus_the_hand_over_and_fits_the_measured_limit():
    from ecai_harness.toolbox import MAX_TOOLS_PER_SCREEN, Toolbox
    names = [t.name for t in sales.SALES_TOOLS]
    assert names == ["revenue_by_line", "customer_revenue", "top_customers", "customer_detail", "targets_status",
                     "line_by_customer", "customer_margin_est"]
    assert len(names) + 1 <= MAX_TOOLS_PER_SCREEN
    Toolbox(sales.SALES_TOOLS + sales.SALES_TOOLS_LATER)          # one-line descriptions, no duplicate


# ---- the screen's month not closed: a question with no period of its own goes to the last closed month ---
def test_the_state_of_an_open_month_carries_the_last_closed_one():
    from ecai_harness import prompt, sections
    st = sections.build_state("2026-11", "monitor", strict=False)
    assert st["period_closed"] is False and st["last_closed"] == "2026-10"
    text = "\n".join(prompt._head("lorenzo", st, "c1"))
    assert "2026-10 (ultimo mese chiuso)" in text and "non è ancora chiuso" in text
    closed = sections.build_state("2026-10", "monitor", strict=False)
    assert closed["period_closed"] is True
    text = "\n".join(prompt._head("lorenzo", closed, "c1"))
    assert "(ultimo mese chiuso)" not in text and "non è chiuso" not in text
    assert "fino a 2026-09, l'ultimo mese con le rimanenze rettificate" in text      # the margin horizon


# ---- the margin horizon (the product owner, 6 Dec): the P&L stops at the last month with an inventory adjustment ------
def test_after_the_last_adjusted_month_the_margin_is_refused_with_the_owner_s_sentence_and_revenue_is_not():
    from ecai_harness import sections
    assert book.inventory_horizon(2026) == "2026-09"
    for s in (sections.t_pnl_month("2026-10"), sections.t_pnl_ytd("2026-YTD-10"),
              sections.t_compare_periods("2026-10", "2026-09"), sections.t_segment_margin("2026-10"),
              sales.t_customer_margin_est("2026-YTD-10", "C102")):
        assert s["slots"] == {} and s["refused"] == "not_adjusted", s["section"]
        assert s["notes"][0] == ("Il margine di ottobre non è ancora definitivo: le rimanenze si rettificano a fine "
                                 "trimestre. Posso darle il dato fino a settembre, l'ultimo mese con le rimanenze "
                                 "rettificate.")
    assert "refused" not in sales.t_customer_revenue("C102", "2026-10")        # revenue: the last closed month
    assert "refused" not in sales.t_revenue_by_line("2026-10")
    assert "refused" not in sections.t_fatturato("2026-10")
    assert sections.t_pnl_ytd("2026-YTD")["months"][-1] == "2026-09"            # the year to date stops there


def test_a_question_with_no_month_may_fall_back_to_the_margin_horizon():
    from ecai_harness import periods, sections
    st = sections.build_state("2026-10", "monitor", strict=False)
    assert st["margin_horizon"] == "2026-09"
    assert st["fallback_periods"] == ["2026-YTD-10", "2026-YTD-09", "2026-YTD", "2026-09"]   # the year to date first
    q = "Qual è stato il margine di contribuzione del mese?"
    assert periods.check("2026-09", q, "2026-10", fallback=st["fallback_periods"]) is None
    assert periods.check("2026-09", "Margine di ottobre?", "2026-10", fallback=st["fallback_periods"]) is not None


def test_a_question_with_no_period_of_its_own_may_use_the_last_closed_month():
    from ecai_harness import periods
    q_none = "Qual è stata la composizione del fatturato del mese?"
    q_named = "Quanto abbiamo fatturato a novembre?"
    assert periods.named_explicitly(q_none, "2026-11") == []
    assert periods.named_explicitly(q_named, "2026-11") == ["2026-11"]
    assert periods.check("2026-10", q_none, "2026-11", fallback="2026-10") is None
    assert periods.check("2026-10", q_none, "2026-11")["error"]["code"] == "PERIOD_NOT_NAMED"   # no fallback: as before
    assert periods.check("2026-10", q_named, "2026-11", fallback="2026-10")["error"]["code"] == "PERIOD_NOT_NAMED"



# ---- the fix package of 6 Dec evening -------------------------------------------------------------------
def test_annas_year_to_date_with_no_month_stops_at_the_last_closed_month_in_its_key():
    s = sales.t_top_customers("2026-YTD", n=3)
    assert s["period"] == "2026-YTD-10" and all("@2026-YTD-10" in k for k in s["slots"])
    m = sales.t_customer_margin_est("2026-YTD", n=3)                              # the estimate: the horizon
    assert m["period"] == "2026-YTD-09" and all("@2026-YTD-09" in k for k in m["slots"])


def test_the_refusal_past_the_horizon_offers_the_year_to_date_not_the_month():
    s = sales.t_customer_margin_est("2026-10", "C101")
    assert s["refused"] == "not_adjusted" and s["offer"] == "2026-YTD-09"
    assert s["notes"][1] == ("Il dato fino a settembre è il periodo 2026-YTD-09 (gennaio–settembre 2026), da inizio "
                             "anno: non il solo mese di settembre.")


def test_a_question_naming_no_period_may_use_the_year_to_date():
    from ecai_harness import periods, sections
    st = sections.build_state("2026-11", "sales", strict=False)
    assert st["fallback_periods"] == ["2026-YTD-10", "2026-YTD-09", "2026-YTD", "2026-10", "2026-09"]
    q = "Quali clienti target sono indietro rispetto al budget?"
    for p in ("2026-YTD-10", "2026-YTD", "2026-10"):
        assert periods.check(p, q, "2026-11", fallback=st["fallback_periods"]) is None, p


def test_gaps_and_changes_on_the_year_before_render_sign_first():
    from ecai_harness import render
    for key, v, want in (("tgt.gap@2026-YTD-10#cust130", -25386.0, "-€ 25.386"),
                         ("tgt.gap_pct@2026-YTD-10#cust361", 17.3, "+17,3%"),
                         ("cli.delta_pct@2026-YTD-10#cust102", -28.7, "-28,7%")):
        assert want in render.render("{" + key + "}", {key: v}).text, key


def test_the_literal_check_does_not_flag_list_numbers_or_customer_codes():
    from ecai_harness import guard
    text = "\n".join(["I primi clienti:", "1. {cli.vp@2026-YTD-10#cust101}", "2. il cliente C102 (cust102)",
                      "3. linea c24"])
    assert guard.literal_spans(text) == []
    assert guard.literal_spans("Ha fatturato 1.234 euro.") != []                 # a typed figure still is one



def test_a_question_with_no_period_is_answered_on_the_year_to_date_each_persona_to_its_stop():
    """the product owner, 6 Dec evening: no period named -> the year to date (Anna: last closed month; Lorenzo: last adjusted month);
    'del mese' -> the last closed month."""
    from ecai_harness import prompt, sections
    st = sections.build_state("2026-11", "sales", strict=False)
    assert st["ytd_default"] == {"revenue": "2026-YTD-10", "margin": "2026-YTD-09"}
    anna = " ".join(prompt._head("anna", st, "c1"))
    lorenzo = " ".join(prompt._head("lorenzo", st, "c1"))
    assert "risponda sul progressivo da inizio anno, 2026-YTD-10" in anna
    assert "risponda sul progressivo da inizio anno, 2026-YTD-09" in lorenzo
    assert "«del mese» o «questo mese», usi 2026-10" in anna


def test_format_slot_is_the_text_the_chat_prints():
    from ecai_harness import render
    for key, v in (("tgt.gap@2026-YTD-10#cust130", -25386.0), ("pnl.vp@2026-06", 250000.0),
                   ("pnl.vp.delta_eur@2026-07~2026-06", -12345.6), ("cli.vp@2026-10#cust101", None)):
        assert render.format_slot(key, v) in render.render("{" + key + "}", {key: v}).text, key
    assert render.format_slot("cli.vp@2026-10#cust101", None) == render.DASH


def test_a_full_name_without_the_word_cliente_is_that_customer_not_an_ambiguity():
    """6 Dec 2026, Anna's second run: 'MOTO OFFICINA THETA SNC' came back ambiguous against THETA 2 ... 6 SNC."""
    import os
    from ecai_harness import sales
    sb = sales.SalesBook.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic",
                                           "acme_beta_seed4"))
    code, cands = sb.resolve("MOTO OFFICINA THETA SNC")
    assert code is not None and not cands and sb.customers[code]["name"] == "CLIENTE MOTO OFFICINA THETA SNC"
    assert sb.resolve("CLIENTE MOTO OFFICINA THETA SNC")[0] == code
    assert sb.resolve("MOTO OFFICINA THETA")[0] is None                       # a partial name stays ambiguous
    assert sb.resolve("Motoricambi")[0] is None
