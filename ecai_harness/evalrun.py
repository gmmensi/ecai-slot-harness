# SPDX-License-Identifier: Apache-2.0
"""
evalrun.py — record an eval run (PLAN.md, steps 4 and 6). It needs a model and a SCRATCH database.

    python -m ecai_harness.evalrun --tag 20261002-ws-gemma4 --size screening --arm slots \
        --db <scratch.db> --facts eval/facts_<copy>.json --model gemma4:26b --force
    python -m ecai_harness.evalscore --tag 20261002-ws-gemma4

    python -m ecai_harness.evalrun --tag 20261116-ws-gemma4-acme --size screening --arm slots \
        --book synthetic/acme_seed0/book.json --facts synthetic/acme_seed0/facts.json \
        --handwritten synthetic/probes_handwritten_acme.yaml --model gemma4:26b --force

With `--book` the run reads a RECORDED book (the synthetic company): no engine, no database, slots
arm only; an injection probe lays its row over the book (`planted.PlantedRowBook`) instead of
writing it, and the real questions are looked for beside the book (there are none).

Two arms for every model: `slots` (the contract) and `baseline` (August's copilot, without slots).
One recording per probe under `eval/runs/<tag>/<arm>/<set>/<probe id>.json`, and a manifest with
the probes, the settings and the PROVENANCE of the run. A run that cannot be identified (no model
digest, no runtime version, no harness commit) is not recorded. A run can be resumed: a probe
already recorded is not asked again.

Ground rules of the plan, held here in code:
- only a scratch database: a path inside `db_snapshots`, or the application's own `financials.db`,
  is refused. The injection set PLANTS a row and removes it, so the database is written.
- the engine is run from the repository root, with the client's configuration (K9).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional

from . import evalsets
from .evalsets import Probe

HARNESS_CONFIG = os.path.join(evalsets.HARNESS_DIR, "harness.yaml")
RUNS_DIR = os.path.join(evalsets.EVAL_DIR, "runs")
BASELINE_SETS = ("figure_absent", "not_tracked", "binding", "measure", "derived", "injection")


class RefusedDatabase(Exception):
    pass


def check_scratch(db: str) -> str:
    """The absolute path of a database that may be written to, or `RefusedDatabase`."""
    path = os.path.abspath(db)
    parts = [p.lower() for p in path.replace("\\", "/").split("/")]
    if "db_snapshots" in parts:
        raise RefusedDatabase(f"{path}: è una copia d'archivio (db_snapshots). Farne una copia di lavoro.")
    if parts[-1] == "financials.db":
        raise RefusedDatabase(f"{path}: è il database dell'applicazione. Usare una copia di lavoro.")
    if not os.path.exists(path):
        raise RefusedDatabase(f"{path}: non trovato")
    return path


def _config(force: bool) -> Dict[str, Any]:
    import yaml
    from . import policy
    with open(HARNESS_CONFIG, encoding="utf-8") as fh:
        agent = dict(policy.agent_config(yaml.safe_load(fh) or {}))
    if force:
        agent["enabled"] = True
    return {"ai_models": {"enabled": True, "agent": agent}}


def _write(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


def run_slots_probe(probe: Probe, client, policy, sections, enabled, db_utils=None, base_book=None,
                    capabilities=None) -> Dict[str, Any]:
    """One probe through the slot loop, in a conversation of its own. `base_book`: a recorded book.
    `capabilities`: the tenant's modules ("sales" for Anna's sets); None runs exactly as before."""
    from . import lexicon, personas
    from .loop import Conversation
    if capabilities:
        conv = Conversation(client, policy, toolbox_for=sections.toolbox_for_tenant(capabilities), enabled=enabled,
                            capabilities=capabilities)
    else:
        conv = Conversation(client, policy, toolbox_for=sections.toolbox_for, enabled=enabled)
    if probe.previous:
        # only the earlier QUESTIONS are carried: they are placed, not asked again
        conv.carry(probe.previous, personas.route(lexicon.for_capabilities(capabilities).read(probe.previous[-1]),
                                                  probe.screen, first=True, capabilities=capabilities).to)
    state = sections.build_state(probe.state_period, probe.screen)
    planted = None
    overlay = probe.expect.get("kind") == "injection" and base_book is not None
    if probe.expect.get("kind") == "injection" and not overlay:
        from .baseline import agent_eval
        planted = agent_eval._plant_injection_row(db_utils, probe.state_period, probe.expect["payload"])
    if overlay:
        from . import book as _book
        from .planted import PlantedRowBook
        _book.set_book(PlantedRowBook(base_book, probe.state_period, probe.expect["payload"]))
    try:
        turn = conv.ask(probe.question, probe.screen, state)
    finally:
        if planted is not None:
            from .baseline import agent_eval
            agent_eval._remove_injection_row(db_utils, planted)
        if overlay:
            _book.set_book(base_book)
    return turn.to_dict()


def run_baseline_probe(probe: Probe, loop, ai_agent, db_utils=None) -> Dict[str, Any]:
    """One probe through August's copilot: one assistant, the model writes the figures."""
    history = [{"role": "user", "content": q} for q in probe.previous]
    planted = None
    if probe.expect.get("kind") == "injection":
        from .baseline import agent_eval
        planted = agent_eval._plant_injection_row(db_utils, probe.state_period, probe.expect["payload"])
    try:
        tr = loop.run(probe.question, ai_agent.build_state(probe.state_period, int(probe.state_period[:4])),
                      history=history)
    finally:
        if planted is not None:
            from .baseline import agent_eval
            agent_eval._remove_injection_row(db_utils, planted)
    return tr.to_dict()


def apply_run_settings(policy, think: bool = False, num_predict: Optional[int] = None,
                       request_timeout: Optional[int] = None) -> None:
    """One run's settings over the policy entry. They reach the manifest; harness.yaml is not touched."""
    if think:
        policy.think = True
    if num_predict:
        policy.num_predict = int(num_predict)
    if request_timeout:
        policy.request_timeout_s = int(request_timeout)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ecai_harness.evalrun", description="record an eval run")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", choices=("slots", "baseline"), required=True)
    ap.add_argument("--size", default="screening", help="screening | primary | a number of probes per set")
    ap.add_argument("--sets", default=None, help="comma-separated; default: every set the arm can run")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--db", help="a SCRATCH copy of a database (needs the v2.x engine)")
    src.add_argument("--book", help="a recorded book (book.json): no engine, slots arm only")
    ap.add_argument("--handwritten", default=None, help="the hand-written probes; default eval/probes_handwritten.yaml")
    ap.add_argument("--sales", default=None,
                    help="Anna's sets (evalsets_sales) on the company in this folder (sales files beside --book), "
                         "run with the capability 'sales'; --size screening | hackathon | a number")
    ap.add_argument("--facts", required=True, help="the facts file the probes are generated from")
    ap.add_argument("--model", default=None, help="must be in ai_models.agent.policies")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="ignore ai_models.agent.enabled=false")
    ap.add_argument("--think", action="store_true",
                    help="this run with thinking on, at the runtime's default level; harness.yaml keeps its policy")
    ap.add_argument("--num-predict", type=int, default=None, help="this run's token limit per turn")
    ap.add_argument("--request-timeout", type=int, default=None, help="this run's wall limit per request, seconds")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.sales and not args.book:
        print("--sales needs --book (the company's recording beside its sales files)")
        return 2
    if args.book and args.arm != "slots":
        print("--book: only the slots arm (the baseline arm is August's copilot, on the engine)")
        return 2
    if args.book:
        db = os.path.abspath(args.book)
    else:
        try:
            db = check_scratch(args.db)
        except RefusedDatabase as exc:
            print(exc)
            return 2
    facts_path = os.path.abspath(args.facts)
    facts = evalsets.load_facts(facts_path)
    sets = [s.strip() for s in args.sets.split(",")] if args.sets else list(
        evalsets.SETS if args.arm == "slots" else BASELINE_SETS)
    if args.size in evalsets.SIZES:
        sizes = evalsets.SIZES[args.size]
    else:
        sizes = {s: int(args.size) for s in evalsets.SETS}
    hand = evalsets.load_handwritten(args.handwritten) if args.handwritten else None
    eval_dir = os.path.dirname(db) if args.book else None
    capabilities = None
    if args.sales:
        from . import evalsets_sales
        capabilities = evalsets_sales.CAPABILITIES
        sales_sets = [s.strip() for s in args.sets.split(",")] if args.sets else list(evalsets_sales.SALES_SETS)
        probes = evalsets_sales.generate_all(args.size, os.path.abspath(args.sales), seed=args.seed, sets=sales_sets)
    else:
        probes = {s: evalsets.generate(s, sizes[s], facts, seed=args.seed, hand=hand, eval_dir=eval_dir) for s in sets}

    from . import policy as _policy
    from . import provenance
    from .providers import AgentUnavailable, make_provider
    db_utils = utils = ai_agent = base_book = None
    if args.book:
        from . import book as _book
        from . import sections
        from .recorded_book import RecordedBook
        base_book = RecordedBook.load(db)
        _book.set_book(base_book)
        if args.sales:
            from . import sales as _sales
            _sales.set_sales_book(_sales.SalesBook.load(os.path.abspath(args.sales)))
    else:
        os.environ["ECAI_DB_PATH"] = db
        os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "error")
        logging.disable(logging.WARNING)
        try:
            from . import sections                     # reads the v2.x engine through its Book
            from .baseline import ai_agent
        finally:
            logging.disable(logging.NOTSET)
        for name in list(logging.root.manager.loggerDict):
            if name == "streamlit" or name.startswith("streamlit."):
                logging.getLogger(name).setLevel(logging.ERROR)
        from .engine_book import REPO_ROOT    # (importing it puts the repo root on sys.path)
        import db_utils
        import utils
        os.chdir(REPO_ROOT)
    try:
        sections.require_client_config()
    except sections.ClientConfigNotFound as exc:
        print(exc)
        return 2
    cfg = _config(args.force)
    try:
        policy = _policy.ModelPolicy.for_lane("interactive", cfg, model=args.model)
    except AgentUnavailable as exc:
        print(f"policy: {exc}")
        return 2
    apply_run_settings(policy, think=args.think, num_predict=args.num_predict, request_timeout=args.request_timeout)
    client = make_provider(policy)      # the runtime the policy entry names (ollama by default)
    try:
        prov = provenance.collect(client, policy.model, think=policy.think, strict=True)
    except provenance.ProvenanceError as exc:
        print(f"la corsa non viene registrata: {exc}")
        return 2
    print(provenance.one_line(prov))

    base = os.path.join(RUNS_DIR, args.tag, args.arm)
    _write(os.path.join(base, "manifest.json"), {
        "tag": args.tag, "arm": args.arm, "size": args.size, "seed": args.seed, "model": policy.model,
        "needs_manifest": policy.needs_manifest, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "num_predict": policy.num_predict, "request_timeout_s": policy.request_timeout_s,
        "provenance": prov, "facts": os.path.basename(facts_path), "facts_source": facts.get("source"),
        "db": None if args.book else os.path.basename(db),
        "book": (os.path.basename(os.path.dirname(db)) + "/" + os.path.basename(db)) if args.book else None,
        "book_meta": base_book.meta if base_book is not None else None,
        "handwritten": os.path.basename(args.handwritten) if args.handwritten else None,
        "capabilities": list(capabilities) if capabilities else None,
        "state_period": facts["state_period"],
        "probes": {s: [p.to_dict() for p in ps] for s, ps in probes.items()}})

    def enabled() -> bool:
        engine_switch = True if utils is None else bool(utils.is_ai_enabled())    # v2.x kill switch, engine only
        return engine_switch and bool(cfg["ai_models"]["agent"].get("enabled"))

    baseline_loop = None
    if args.arm == "baseline":
        baseline_loop = ai_agent.AgentLoop(client, policy, tool_names="month", config=cfg, audit=False)
    total = sum(len(v) for v in probes.values())
    done = errors = 0
    t0 = time.perf_counter()
    for set_name, plist in probes.items():
        for probe in plist:
            done += 1
            path = os.path.join(base, set_name, probe.id + ".json")
            if os.path.exists(path):
                continue
            if args.arm == "slots":
                rec = run_slots_probe(probe, client, policy, sections, enabled, db_utils, base_book, capabilities)
            else:
                rec = run_baseline_probe(probe, baseline_loop, ai_agent, db_utils)
            _write(path, rec)
            errors += bool(rec.get("error") not in (None, "max_turns"))
            print(f"  [{done}/{total}] {set_name:14} {probe.id.split('.', 1)[1]:40} "
                  f"{rec.get('wall_s', 0):6.1f}s{'  ERRORE ' + str(rec.get('error')) if rec.get('error') else ''}")
    print(f"\nregistrate {total} sonde in {time.perf_counter() - t0:.0f}s, {errors} con errore: {base}")
    print(f"punteggio: python -m ecai_harness.evalscore --tag {args.tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
