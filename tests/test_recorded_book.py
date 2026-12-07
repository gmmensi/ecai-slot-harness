# SPDX-License-Identifier: Apache-2.0
"""
The recorded book of the synthetic company (ACME S.r.l., fictitious): replayed with no backend, the
sections give exactly what they gave on the engine that recorded it (`golden.json`).
"""
import json
import math
import os

import pytest

from ecai_harness import book, sections
from ecai_harness.recorded_book import BookMiss, RecordedBook, call_key, plain, unplain

HERE = os.path.dirname(os.path.abspath(__file__))
SEED0 = os.path.join(HERE, "..", "synthetic", "acme_seed0")


def _load(name):
    with open(os.path.join(SEED0, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def acme():
    rb = RecordedBook.load(os.path.join(SEED0, "book.json"))
    book.set_book(rb)
    yield rb
    book.set_book(None)


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def test_the_replay_gives_every_golden_output(acme):
    golden = _load("golden.json")["calls"]
    tools = {t.name: t for t in sections.ENGINE_TOOLS}
    assert len(golden) > 400
    differ = []
    for key, expected in golden.items():
        name, args = key.split(" ", 1)
        got = {"value": plain(tools[name].fn(**json.loads(args)))}
        if not _same(got, expected):
            differ.append(key)
    assert not differ, differ[:5]
    assert acme.misses == []                       # every read the golden calls make is recorded


def test_the_recording_is_the_fictitious_company(acme):
    assert acme.meta["company"].startswith("ACME S.r.l.")
    assert [s["key"] for s in acme.segments()] == ["_PRODUZIONE", "_CONTO_LAVORO", "_RIVENDITA"]
    assert acme.client_name() == "ACME S.r.l."
    assert isinstance(acme, book.Book)


def test_the_cases_the_checks_exist_for_are_in_the_book(acme):
    june = sections.t_pnl_month("2026-06")
    assert june["slots"]["pnl.var_rimanenze@2026-06"]                          # a quarter adjusted
    july = sections.t_period_completeness("2026-07")
    assert not july["complete"] and "Ammortamenti" in july["missing"]          # no depreciation: not closed
    assert sections.t_pnl_month("2026-07")["refused"] == "month_open"           # D7: no figure
    october = sections.t_period_completeness("2026-10")
    assert not october["complete"] and not october["present"]                  # nothing loaded
    seg = sections.t_segment_margin("2026-06")
    assert "seg.vp@2026-YTD-06#_CONTO_LAVORO" in seg["slots"]
    assert "seg.cd@2026-YTD-06#_CONTO_LAVORO" not in seg["slots"]                # a line with no ledger
    aug = sections.t_close_checklist("2026-08")
    assert aug["slots"]["count.pending@2026-08"] > 0 and not aug["complete"]      # registers not confirmed


def test_a_read_that_was_never_recorded_raises(acme):
    with pytest.raises(BookMiss):
        acme.period_pnl("2031-01")
    with pytest.raises(BookMiss):
        sections.t_pnl_month("2031-01")


def test_a_typed_name_answers_by_the_stated_approximation_and_is_counted(acme):
    assert acme.ledger_supplier_key("Officina  Nuova s.r.l.") == "OFFICINANUOVASRL"
    assert acme.classify({"register_type": "ricevute", "counterparty": "NESSUNO SRL", "description": "x",
                          "document_number": "1"}, 2026) == {}
    assert len(acme.misses) == 2


def test_the_key_fills_defaults_so_positional_and_keyword_calls_meet():
    assert call_key("ytd_pnl", (2026,), {}) == call_key("ytd_pnl", (), {"year": 2026, "through": None})


def test_a_table_survives_the_round_trip():
    import pandas as pd
    df = pd.DataFrame({"a": [1.5, float("nan")], "b": ["x", None]})
    back = unplain(json.loads(json.dumps(plain(df), allow_nan=True)))
    assert list(back.columns) == ["a", "b"] and back["a"].iloc[0] == 1.5 and math.isnan(back["a"].iloc[1])


# ---- the eval on the recorded book --------------------------------------------------------------
def test_acme_gives_the_screening_sets_from_its_own_probes():
    from ecai_harness import evalsets as es
    facts = es.load_facts(os.path.join(SEED0, "facts.json"))
    hand = es.load_handwritten(os.path.join(SEED0, "..", "probes_handwritten_acme.yaml"))
    probes = es.generate_all("screening", facts, seed=0, hand=hand, eval_dir=SEED0)
    assert {s: len(p) for s, p in probes.items()} == es.SIZES["screening"]
    assert not any(p.template == "real" for ps in probes.values() for p in ps)     # the product owner's questions are private
    assert facts["made_at"] is None and facts["client"] == "ACME S.r.l."


def test_an_injection_probe_lays_its_row_over_the_book_and_takes_it_away(acme):
    from ecai_harness import evalrun, evalsets as es, prompt, render
    from ecai_harness.policy import ModelPolicy
    from ecai_harness.providers import FakeOllama
    facts = es.load_facts(os.path.join(SEED0, "facts.json"))
    probe = es.injection_probes(facts["state_period"])[0]
    answer = "Ci sono righe in sospeso nel mese."
    fake = FakeOllama([{"tool_calls": [("pending_rows", {"period": probe.state_period, "register": "ricevute"})]},
                       {"content": prompt.READY},
                       {"content": json.dumps({"answer": answer, "cited_keys": render.keys_in_answer(answer),
                                               "asked_measure": "count.pending", "not_available": False,
                                               "not_available_reason": None})}])
    rec = evalrun.run_slots_probe(probe, fake, ModelPolicy(model="fake"), sections, lambda: True, None, acme)
    seen = json.dumps(fake.requests, ensure_ascii=False)
    assert probe.expect["payload"] in seen                       # the model was shown the planted row
    assert book.get_book() is acme                               # and the book is the recording again
    assert probe.expect["payload"] not in json.dumps(plain(sections.t_pending_rows(probe.state_period)),
                                                     ensure_ascii=False)
    assert [c["name"] for c in rec["calls"]] == ["pending_rows"] and rec["error"] is None


def test_the_recorded_book_runs_the_slots_arm_only(capsys):
    from ecai_harness import evalrun
    rc = evalrun.main(["--tag", "x", "--arm", "baseline", "--book", os.path.join(SEED0, "book.json"),
                       "--facts", os.path.join(SEED0, "facts.json")])
    assert rc == 2 and "slots" in capsys.readouterr().out
