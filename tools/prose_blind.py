# SPDX-License-Identifier: Apache-2.0
"""
prose_blind.py - the blind reading sheet for the prose probes (docs/hackathon/ITALIAN_RUBRIC.md).

Reads the .jsonl files tools/prose_run.py wrote (one per model and precision), shuffles every
conversation of the chosen language under a random code, and writes:

    <out>/sheet_<lang>.csv   what a reader sees: code, topic, the two questions and answers, empty
                             columns for the five scores and the error labels (one copy per reader)
    <out>/key_<lang>.csv     code -> label, model, draw: kept away from the readers until both are done

The order and the codes come from --seed, so the same inputs give the same sheet.

    python tools/prose_blind.py results/prose/*.jsonl --lang it --out results/prose/blind --seed 7
"""
import argparse
import csv
import json
import os
import random
import sys

CRITERIA = ("concetti", "aritmetica", "terminologia", "registro_lei", "scorrevolezza")
HEADER = ["codice", "argomento", "domanda_1", "risposta_1", "domanda_2", "risposta_2",
          *[f"voto_{c}" for c in CRITERIA], "errori_etichette", "note"]


def load(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def build(rows, lang, seed):
    rows = [r for r in rows if r["lang"] == lang]
    rng = random.Random(seed)
    rng.shuffle(rows)
    codes = rng.sample(range(1000, 10000), len(rows))
    sheet, key = [], []
    for code, r in zip(codes, rows):
        t = r["turns"] + [{"question": "", "answer": ""}] * (2 - len(r["turns"]))
        sheet.append([f"R{code}", r["topic"], t[0]["question"], t[0]["answer"], t[1]["question"], t[1]["answer"],
                      *[""] * len(CRITERIA), "", ""])
        key.append([f"R{code}", r["label"], r["model"], r["draw"], r.get("think", False)])
    return sheet, key


def main(argv=None):
    ap = argparse.ArgumentParser(description="Blind reading sheet for the prose probes.")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--lang", default="it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    sheet, key = build(load(args.inputs), args.lang, args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"sheet_{args.lang}.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";")          # ; and a BOM: Excel in Italian opens it as it is
        w.writerow(HEADER)
        w.writerows(sheet)
    with open(os.path.join(args.out, f"key_{args.lang}.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["codice", "label", "model", "draw", "think"])
        w.writerows(key)
    print(f"{len(sheet)} conversations, sheet and key in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
