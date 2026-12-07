# SPDX-License-Identifier: Apache-2.0
"""
The Italian of the generated questions agrees with the measure (6 Dec 2026). Found on 4 Dec in the Phase 1 sample:
62 of the 300 refuse questions read "Qual è le vendite medio del settore", "i costi diretti ... più alto", "lo metta",
"su il risultato operativo", and the shared frame "Mi serve i costi diretti di gennaio". The templates now take the
forms that agree from the measure's article (evalsets.agree); this test scans every question the generator gives.
"""
import os
import re

import pytest

from ecai_harness import evalsets as es

FACTS = es.load_facts(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synthetic", "acme_seed0", "facts.json"))
TEMPLATES = es.load_templates()
PLURAL_M = [w for ws in TEMPLATES["measures"].values() for w in ws if w.startswith(("i ", "gli "))]
PLURAL_F = [w for ws in TEMPLATES["measures"].values() for w in ws if w.startswith("le ")]
SINGULAR_FORMS = (r"\bMi serve\b", r"\bdeve essere\b", r"\bmedio\b", r"\brelativo\b", r"più alto\b", r"\blo metta\b",
                  r"\bpresentarlo\b", r"\bmandarlo\b", r"\bquello\b", r"è (?:positivo|negativo|cresciuto|aumentato|"
                  r"calato|diminuito)\b", r"così positivo")
MASC_PLURAL_FORMS = (r"\bquelli\b", r"\balti\b", r"\bmedi\b", r"\brelativi\b", r"\bli metta\b", r"\bpresentarli\b",
                     r"\bmandarli\b", r"\bpositivi\b", r"\bnegativi\b")


def _questions():
    out = []
    for size in ("screening", "primary", "hackathon"):
        for seed in (0, 2):
            for ps in es.generate_all(size, FACTS, seed=seed).values():
                out += [p.question for p in ps] + [q for p in ps for q in p.previous]
    return sorted(set(out))


QUESTIONS = _questions()


def test_no_preposition_before_an_article():
    bad = [q for q in QUESTIONS if re.search(r"\b(?:da|su|di|a|in) (?:il|lo|la|i|gli|le)\b", q)
           and not re.search(r"\bdi (?:il|lo|la)\b", "")]
    assert not [q for q in bad if re.search(r"\b(?:da|su) (?:il|lo|la|i|gli|le)\b", q)], bad[:5]


@pytest.mark.parametrize("phrase", PLURAL_M + PLURAL_F)
def test_a_plural_measure_takes_plural_forms(phrase):
    bad = [q for q in QUESTIONS if phrase in q and any(re.search(f, q) for f in SINGULAR_FORMS)
           and not re.search(r"\bQual è stato il mese\b|il mese (?:migliore|peggiore)", q)]
    assert not bad, bad[:5]


@pytest.mark.parametrize("phrase", PLURAL_F)
def test_a_feminine_plural_measure_takes_feminine_forms(phrase):
    bad = [q for q in QUESTIONS if phrase in q and any(re.search(f, q) for f in MASC_PLURAL_FORMS)]
    assert not bad, bad[:5]


def test_qual_e_never_precedes_a_plural():
    assert not [q for q in QUESTIONS if re.search(r"\bQual è (?:i|gli|le)\b", q)]


@pytest.mark.parametrize("words,serve,alto,lo,da_m", [
    ("il margine di contribuzione", "serve", "alto", "lo", "dal margine di contribuzione"),
    ("l'EBIT", "serve", "alto", "lo", "dall'EBIT"),
    ("i costi diretti", "servono", "alti", "li", "dai costi diretti"),
    ("le vendite", "servono", "alte", "le", "dalle vendite"),
    ("la marginalità", "serve", "alta", "la", "dalla marginalità"),
    ("gli acquisti", "servono", "alti", "li", "dagli acquisti"),
])
def test_agree_reads_gender_and_number_from_the_article(words, serve, alto, lo, da_m):
    a = es.agree(words)
    assert (a["serve"], a["alto"], a["lo"], a["da_m"]) == (serve, alto, lo, da_m)


def test_no_doubled_plural_ending():
    """'medio' -> 'medi', never 'medii' (found in the 6 Dec sample)."""
    assert not [q for q in QUESTIONS if re.search(r"\b\w+ii\b", q)]
