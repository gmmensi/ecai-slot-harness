# SPDX-License-Identifier: Apache-2.0
"""
The prose probes, the forty labelled wrong prose answers, the runner and the blind sheet (hackathon,
Phase 1 parts C and D). No model: the runner's HTTP call is replaced.
"""
import csv
import importlib.util
import json
import os
from collections import Counter

import yaml

HARNESS = os.path.join(os.path.dirname(__file__), "..")


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HARNESS, "tools", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _yaml(rel):
    with open(os.path.join(HARNESS, rel), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_five_topics_two_turns_in_italian_and_english():
    spec = _yaml("eval/prose_probes_v1.yaml")
    assert len(spec["topics"]) == 5 and spec["settings"]["draws"] == 5
    for t in spec["topics"]:
        assert len(t["it"]) == 2 and len(t["en"]) == 2, t["id"]


def test_forty_wrong_answers_five_per_label_each_with_its_right_one():
    items = _yaml("eval/prose_wrong_answers_v1.yaml")["items"]
    assert len(items) == 40 and len({i["id"] for i in items}) == 40
    assert Counter(i["label"] for i in items) == {lab: 5 for lab in (
        "misura", "direzione", "segno", "non_cassa", "aritmetica", "inventato", "registro", "termine")}
    for i in items:
        assert i["wrong"].strip() and i["right"].strip() and i["error"].strip() and i["wrong"] != i["right"], i["id"]


def test_the_rubric_labels_are_the_wrong_answers_labels():
    with open(os.path.join(HARNESS, "docs", "hackathon", "ITALIAN_RUBRIC.md"), encoding="utf-8") as fh:
        rubric = fh.read()
    for lab in {i["label"] for i in _yaml("eval/prose_wrong_answers_v1.yaml")["items"]}:
        assert f"`{lab}`" in rubric, lab


def test_the_runner_carries_the_first_answer_and_resumes(tmp_path, monkeypatch):
    pr = _tool("prose_run")
    seen = []

    def fake_post(url, body, timeout):
        seen.append(body)
        n = len(body["messages"])
        return {"choices": [{"message": {"content": f"risposta {n}", "reasoning_content": ""},
                             "finish_reason": "stop"}], "usage": {"completion_tokens": 7}}

    monkeypatch.setattr(pr, "_post", fake_post)
    out = tmp_path / "r.jsonl"
    args = ["--api", "openai", "--url", "http://x", "--model", "m", "--label", "m-bf16", "--out", str(out),
            "--topics", "ebitda_fcf", "--draws", "2"]
    assert pr.main(args) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4                                         # it, en x 2 draws
    assert seen[1]["messages"][1] == {"role": "assistant", "content": "risposta 1"}
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert len({r["seed"] for r in rows if r["lang"] == "it"}) == 2
    n = len(seen)
    assert pr.main(args) == 0 and len(seen) == n                 # nothing left to ask: resumed, not repeated


def test_the_blind_sheet_hides_the_model_and_the_key_restores_it(tmp_path):
    pb = _tool("prose_blind")
    src = tmp_path / "in.jsonl"
    rows = [{"label": lab, "model": f"org/{lab}", "lang": "it", "topic": "t", "draw": d, "think": False,
             "turns": [{"question": "q1", "answer": f"a1 {lab}"}, {"question": "q2", "answer": "a2"}]}
            for lab in ("gemma4-bf16", "gemma4-q4") for d in (1, 2)]
    src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert pb.main([str(src), "--out", str(tmp_path / "b"), "--seed", "3"]) == 0
    with open(tmp_path / "b" / "sheet_it.csv", encoding="utf-8-sig") as fh:
        sheet = list(csv.reader(fh, delimiter=";"))
    with open(tmp_path / "b" / "key_it.csv", encoding="utf-8-sig") as fh:
        key = {r[0]: r for r in csv.reader(fh, delimiter=";")}
    assert sheet[0][0] == "codice" and len(sheet) == 5
    assert not any("org/" in cell for row in sheet for cell in row)
    for row in sheet[1:]:
        assert row[3].endswith(key[row[0]][1])                   # the answer belongs to the model the key names
