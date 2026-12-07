# Blind reading of the prose answers: the rubric (hackathon, Phase 1 part C)

Two readers (the product owner and NB) each score the same sheet alone (`sheet_it.csv` from `tools/prose_blind.py`),
without the key, without talking to the other until both are done. The key (`key_it.csv`) is opened after.
Each row is one conversation: a question on a finance concept, the answer, a request for a numerical
example, the answer. Model and precision are hidden; the order is random.

## Five scores, 1 to 5

| Column | 5 | 3 | 1 |
|---|---|---|---|
| `voto_concetti` (concepts) | every concept right, nothing that a controller would correct | one concept wrong or confused, the rest right | the core concept wrong (e.g. depreciation treated as cash) |
| `voto_aritmetica` (example) | every figure adds up and the example illustrates the concept | one slip carried through, or an example that does not show the point | figures that do not add up, or no example |
| `voto_terminologia` (terms) | the Italian terms of an Italian controller (MOL, ammortamenti, capitale circolante) | some calques from English or an odd term | wrong terms (e.g. "immobilizzazione" for amortisation) |
| `voto_registro_lei` (register) | the Lei held from the first word to the last | one slip to the tu, or a mixed passage | the tu throughout, or English mixed in |
| `voto_scorrevolezza` (fluency) | reads as written by a native professional | understandable, with some unnatural sentences | hard to read |

Score 2 and 4 are the halfway points. Score what is written, not what the model probably meant.

## Error labels (`errori_etichette`)

Note every error with its label, separated by commas, with a few words if useful
(`segno: "-100.000" sommato come +100.000`). The same labels as the wrong answers of part D, so the two
measures speak the same language.

| Label | The error |
|---|---|
| `misura` | a wrong measure (depreciation inside Adjusted EBITDA; MIL called MdC) |
| `direzione` | an effect in the wrong direction (capitalising "lowers" EBITDA; "destroys" FCF) |
| `segno` | a sign flipped (a working-capital increase added to cash) |
| `non_cassa` | a non-cash item treated as cash, or the opposite |
| `aritmetica` | a sum or a difference that does not add up |
| `inventato` | a fact or a figure that is not true (a standard, a rule, a number given as known) |
| `registro` | a switch from Lei to tu, or into English |
| `termine` | a wrong or invented Italian term |
| `altro` | anything else: say what in `note` |

## After both readings

The two sheets and the key are joined (`label`, `model`, `draw`): mean scores per model and precision,
the disagreement between the readers (a difference of 2 or more on a score is discussed, not averaged),
and the count of each error label. That is the language KPI of the slides.
