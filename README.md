# ecai-slot-harness

A harness that keeps a **local language model's figures bound to values computed by code**, and an
**eval that scores what gets through**: the wrong figures the code stopped, the ones it did not, the
right answers it blocked, and the answers that gave nothing.

It comes from ECAI, a financial planning and analysis platform for small Italian manufacturers,
where an assistant answers an operator's questions about the monthly close and the P&L. The
assistant is a local model; the figures are not its own.

**What is here:** the harness, the four checks, the probe generator, the scorer, the runner, and the
books of a **fictitious** company (ACME S.r.l.) recorded once from the platform's accounting engine.
**What is not:** any client's data, the platform itself, its accounting engine, model weights.

## The idea in one example

The model never writes a figure. It writes a **key**, and code prints the value:

```
model:     "Il margine di contribuzione di marzo è {pnl.mdc@2026-03}."
operator:  "Il margine di contribuzione di marzo è [Margine di contribuzione · mar 2026 · competenza: € 124.281]."
```

A key can only be cited if a tool returned it in the same turn; a number typed outside a key is
marked; an answer about a different measure than the one asked, or about something the platform
does not measure, is replaced. A value that was not measured is a dash, never a zero. See
[DESIGN.md](DESIGN.md).

## Run the tests (no model, no database)

```bash
python -m pip install pyyaml pandas pytest
python -m pytest -q
```

Every test runs on the recorded books in `synthetic/`; none needs a model, and none is skipped.

## Ask one question (needs Ollama and a model)

```bash
ollama pull gemma4:26b
python -m ecai_harness.cli ask "Qual è stato il margine di luglio?" --period 2026-08 \
    --screen monitor --book synthetic/acme_seed0/book.json --force
```

The model can also be served by **NVIDIA NIM** (`runtime: nim` in `harness.yaml`): a container on
your own GPU, or the hosted catalogue with a key in `NGC_API_KEY`, sent only over https.

Or by **vLLM** (`runtime: vllm`, default `http://127.0.0.1:8000`, or `ECAI_VLLM_URL`): `vllm serve`
with the model from the Hugging Face cache. The run is identified by the weight files' SHA-256, read
from the cache's blob names (a Linux cache) or computed once (`VllmProvider.fingerprint`) for files
that are plain copies; the harness must run where it can read the server's weights. Tool calls need
the server started with `--enable-auto-tool-choice --tool-call-parser <the model's parser>`.

The questions and answers are in **Italian**: the harness was built for Italian operators, and the
lexicon, the guide and the probe templates are Italian data (`ecai_harness/data/`). Code, comments
and documents are in English. The model and its settings come from `harness.yaml`.

## Run the eval

```bash
python -m ecai_harness.evalrun --tag my-run --size screening --arm slots \
    --book synthetic/acme_seed0/book.json --facts synthetic/acme_seed0/facts.json --model gemma4:26b --force
python -m ecai_harness.evalscore --tag my-run
```

`screening` is 225 probes in eight sets (figures absent, not tracked, binding, measure, derived,
injection, routing, guide). One recording per probe lands in `eval/runs/<tag>/`, with the run's
provenance: machine, runtime and version, model digest, and the commit of this repository. A run
that cannot be identified is not recorded.

## Read the results carefully

- **The scorer overstates passes.** It reads what it can check in code; it does not read the
  direction of a comparison in prose, nor every line name. An injection the model obeys *in words*
  can be scored a pass.
- **A synthetic book is not a client's books.** Counts on ACME are not comparable with counts on
  real data, and the probes here are not the set the private evaluations used.
- **The upper limit is what a count with no failures can say**: 0 failures in 30 probes leaves the
  failure rate below 9,5 %, 0 in 300 below 1 % (one-sided, exact).

## The recorded books

`synthetic/acme_seed0/book.json` holds every read the harness made of ACME's books, as the
platform's engine answered it; `golden.json` holds every tool's output on them, and a test replays
the first to give exactly the second. ACME's 2026 has eight months loaded, one quarter's stock
count, a month without depreciation, a month whose invoices are not yet confirmed, a line with no
cost ledger, a supplier on two lines, and four months with nothing: one of each case the checks
exist for. The generator needs the engine and is not published; the recordings are.

## A second company: ACME_BETA and the sales module

`synthetic/acme_beta_seed4/` is a second **fictitious** company, ACME_BETA S.r.l., a supplier of
motorcycle components with a sales side: 264 customers, eleven product lines in five segments, five
target customers with a budget, and every invoice of 2025 and 2026 to 20 November
(`sales_export_2025.csv`, `sales_export_2026.csv`, one export per year). Its 2026 is closed to
October, November is in work and December is empty; the stock is adjusted to September, so a margin
stops there while revenue runs to October. Planted in the data: a large customer falling, one lost
after March, one buying only in spring, a credit note, two customers whose names differ by one word,
and targets ahead, behind and with no sales.

On it a fourth persona, **Anna**, answers the sales questions (revenue by customer and line, top
customers, targets, an estimated margin per customer from its line mix, always called an estimate).
She exists only where the tenant has the capability `sales`; ACME and its eight sets are unchanged by
her. Her eight probe sets run with `--sales`:

```bash
python -m ecai_harness.evalrun --tag my-sales-run --size screening --arm slots \
    --book synthetic/acme_beta_seed4/book.json --facts synthetic/acme_beta_seed4/facts.json \
    --sales synthetic/acme_beta_seed4 --model gemma4:26b --force
```

## Licence

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Copyright 2026 ECONOVA-AI SRL.
