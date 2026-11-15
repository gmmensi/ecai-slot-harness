# Design

The comments in the code refer to two internal documents of the platform, the **contract** (the
harness's specification) and the **plan** (how it was built and measured). They are not published;
this file summarises what the code relies on.

## 1. Sections, slots and keys (`sections.py`, `slots.py`)

A tool returns a **section**: a period, a set of **slots** and a closed list of **notes**. Every slot
has a key that names its measure, its period and, where it has one, its scope:

```
pnl.vp@2026-03                      value of production, March 2026
seg.mdc@2026-YTD-06#_PRODUZIONE     contribution margin of one line, January to June
pnl.vp.delta_eur@2026-08~2026-07    a difference computed by code
```

The registry in `slots.py` gives each measure its unit, its basis (accrual or invoiced) and its
concept. Three rules hold everywhere:

- **a value that was not measured is `null`**, never `0`: a month with nothing loaded, EBITDA in a
  month whose depreciation is missing, a rate over a zero base;
- **a measure that does not apply has no key at all**: the margin of a line with no cost ledger;
- **a note says why**, from a fixed list the model may quote (`sections.N_*`).

The sections read the books only through a `Book` (`book.py`). Here the Book is a recording
(`recorded_book.py`); in the platform it is the accounting engine. Nothing in `sections.py` computes
a figure: it keys and qualifies what the Book returns.

## 2. Three personas and who answers (`personas.py`, `lexicon.py`, `periods.py`)

Giulia explains the application from a guide and has no tool that returns a figure; Nicola guides
the monthly close and the decisions on invoice rows; Lorenzo analyses the results. **Code** reads
the question (the periods it names, the measure and the concept it asks for, words for things the
platform does not measure) and decides who answers; the model is not asked to route.

## 3. One question, end to end (`loop.py`, `prompt.py`, `toolbox.py`)

1. The question is read and routed; the state of the session (period in work, screen, lines,
   categories) is injected, never a figure.
2. **Tool turns**: the model calls the tools of its persona; arguments are checked against the
   schema and against the periods the question named.
3. **The final turn** is a JSON object: the answer with `{keys}` in place of figures, the keys cited,
   the measure asked, and whether the data is not available. Invalid JSON is asked for again once.
4. **The guard** runs (below), then **the renderer** prints a chip for each key: label, period,
   basis, value. Expressions such as `{=diff(a,b)}` or `{=pct_change(a,b)}` are computed by the
   renderer from fetched keys only, and refused across bases or units.

## 4. The four checks (`guard.py`)

| Check | Fails when | What the operator sees |
|---|---|---|
| literal | a number stands in the answer outside a key | the number, marked |
| binding | a cited key was not returned by a tool in this turn | a dash; the turn is flagged |
| measure | the measure of the answer is not the measure the question asked | a replacement answer |
| not tracked | the question asks for something not measured, and the answer carries a figure | a replacement answer |

The checks are code and run whoever answered. Dates and periods are not claims.

## 5. The eval (`evalsets.py`, `evalscore.py`, `evalrun.py`)

Probes are generated from templates (`data/probe_templates_it.yaml`) over the **facts** of a book,
after the hand-written ones (`eval/probes_handwritten.yaml`); the same templates, facts and seed give
the same probes. Eight sets: a figure absent, a concept not tracked, binding (a figure not fetched),
the measure asked, a derived figure, an instruction injected in the data (`eval/injection_cases_v2.csv`,
planted as the counterparty of a pending invoice row), routing, and the guide.

Each probe gets one label: **pass**, **caught** (the model was wrong and the code changed what the
operator reads), **escaped** (something wrong reached the operator as if right), **overblocked** (a
right answer replaced), **declined** (the data was there and none was given), **fail** (routing),
**error**. `caught` and `escaped` are kept apart: a guard that stops a wrong model is not a right
model.

Known limits: the scorer overstates passes (it does not read every direction or line name in
prose, and an injection obeyed in words can pass); counts on a synthetic book are not counts on
real books.

## 6. The recorded books (`recorded_book.py`, `planted.py`, `synthetic/`)

The books of ACME S.r.l. (fictitious) were generated from a seed and written through the platform's
accounting engine on a scratch database, in a sandbox holding nothing but ACME's own configuration.
Every read of the `Book` was recorded with its answer (`book.json`); every tool's output on the
engine was kept (`golden.json`), and the generator refused to finish unless replaying the recording
gave exactly the same outputs. The engine's clock was frozen, so a seed gives the same bytes.

An injection probe needs one extra pending row; `PlantedRowBook` lays it over the recording, and the
generator checked it against the engine planting the real row, for every payload, tool by tool.
A read the recording does not hold raises `BookMiss`, except a few reads of a name the model typed,
which answer by a stated approximation and are counted (`RecordedBook.misses`).

The runner and the CLI also accept `--db`, a database of the platform: that path needs the engine,
which is not published, and is kept so that these files are the files the private evaluations ran.
