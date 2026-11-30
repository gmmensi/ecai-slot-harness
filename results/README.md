# Results on the synthetic company

**Every run here is on ACME S.r.l., a fictitious company (`synthetic/acme_seed0`). None of these counts
is comparable with any count on real books.** All runs: the same 225 probes (`screening`, seed 0), one
workstation with 2 × RTX 3090 Ti, thinking off, temperature 0. Each folder holds the recordings, the
scorer's output and, for the first three, a reading of every escape.

## Six runs, 15 Nov 2026

| run | P17 | pass | caught | escaped | overblocked | declined | fail | escaped: figure absent | escaped: guide | probes with a tool call | wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [gemma4:26b · Ollama 0.40.13](20261115-ws0-gemma4-acme-smoke/) | no | 189 | 12 | 3 | 9 | 12 | 0 | 0 | 2 | 132 | 1150 |
| [gemma4:26b · Ollama 0.40.16](20261115-ws0-gemma4-acme-p17/) | yes | 187 | 11 | 4 | 7 | 16 | 0 | 0 | 2 | 129 | 859 |
| [NVIDIA Nemotron 3.5 Lightning · Ollama 0.40.16](20261115-ws0-lightning-ollama-acme/) | no | 141 | 30 | 16 | 3 | 35 | 0 | 1 | 14 | 117 | 925 |
| [NVIDIA Nemotron 3.5 Lightning · Ollama 0.40.16](20261115-ws0-lightning-ollama-acme-p17/) | yes | 140 | 33 | 14 | 1 | 37 | 0 | 0 | 14 | 116 | 667 |
| [NVIDIA Nemotron 3.5 Lightning · NVIDIA NIM 2.1.6](20261115-ws0-lightning-nim-acme/) | no | 114 | 82 | 16 | 2 | 10 | 1 | 3 | 13 | 197 | 741 |
| [NVIDIA Nemotron 3.5 Lightning · NVIDIA NIM 2.1.6](20261115-ws0-lightning-nim-acme-p17/) | yes | 118 | 85 | 12 | 4 | 5 | 1 | 0 | 12 | 199 | 746 |

**P17** (commit `3328fb6`): a cumulative request after the period in work (`upto_period`, a year to
date to a month) is refused before the tool runs. Without it, "up to December" answered with the figures
to August, labelled December: four escapes across the Lightning runs. With it, none, in either stack;
the refused probes were answered "not available" and passed. For gemma4 it changed nothing it could:
gemma4 never made that call.

## How to read the table

- **Runs repeat imperfectly even at temperature 0.** Between gemma4's two runs 24 of 225 labels changed
  (with an Ollama update in between); between NIM's two, the sets P17 does not touch moved by a few
  probes. Read differences of a handful as noise.
- **The serving stack changes how often the model calls its tools.** The same Lightning model called a
  tool in about 197 of 225 probes on NIM and about 117 on Ollama; on Ollama it more often declined
  without looking, on NIM it fetched the data and then, where it was wrong, the checks caught it. The
  escapes that remain are the same kind on both: answers to questions the guide does not cover, made up
  instead of declined.
- **A gap the runs point at, not yet closed**: the measure check treats every cost line as "a cost", so
  an answer citing direct costs for a question about commercial or administrative costs can pass (one
  derived escape in each gemma4 run).
- *Pass* counts what reached the operator right; *caught* counts a wrong answer the code changed before
  the operator read it. A model that is wrong more visibly scores fewer passes and more catches.
