# SPDX-License-Identifier: Apache-2.0
"""
cli.py — one question through the slot loop, from a terminal. A smoke, not a measurement: the
recorded evidence is the eval's (PLAN.md step 4).

    python -m ecai_harness.cli ask "Qual è stato il margine di luglio?" --period 2026-08 \
        --screen monitor --db <scratch.db> --force

Run from `v3/harness/`. The command moves to the repository root before it touches the engine,
because the engine reads the client's YAMLs from the working directory (`sections.require_client_config`).
`--db` must be a SCRATCH copy: never the live database (PLAN.md, ground rule 6). With `--book` the
question runs on a RECORDED book instead (the synthetic company): no engine, no database.

    python -m ecai_harness.cli ask "Qual è stato il margine di luglio?" --period 2026-08         --screen monitor --book synthetic/acme_seed0/book.json --force
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

HARNESS_CONFIG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "harness.yaml"))


def _harness_config() -> dict:
    import yaml
    with open(HARNESS_CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ECAI harness — una domanda nel ciclo a slot (sola lettura)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("ask", help="una domanda, con le tre persone e la guardia")
    pa.add_argument("question", nargs="+", help="una o più domande, nella stessa conversazione")
    pa.add_argument("--period", required=True, help="il periodo in lavorazione, YYYY-MM")
    pa.add_argument("--screen", choices=("close", "decisions", "monitor", "other"), default="other")
    src = pa.add_mutually_exclusive_group(required=True)
    src.add_argument("--db", help="copia di lavoro del database (imposta ECAI_DB_PATH; serve il motore v2.x)")
    src.add_argument("--book", help="un libro registrato (book.json): nessun motore, nessun database")
    pa.add_argument("--model", default=None, help="deve essere in ai_models.agent.policies")
    pa.add_argument("--force", action="store_true", help="ignora ai_models.agent.enabled=false (solo CLI)")
    pa.add_argument("--json", default=None, help="scrive qui le trascrizioni JSON")
    pa.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    db = os.path.abspath(args.db or args.book)
    out_json = os.path.abspath(args.json) if args.json else None
    if not os.path.exists(db):
        print(f"{'libro' if args.book else 'database'} non trovato: {db}")
        return 2
    if not args.book:
        os.environ["ECAI_DB_PATH"] = db
    os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "error")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import logging
    logging.disable(logging.WARNING)
    try:
        from . import sections                       # reads the books through a Book
    finally:
        logging.disable(logging.NOTSET)
    for name in list(logging.root.manager.loggerDict):
        if name == "streamlit" or name.startswith("streamlit."):
            logging.getLogger(name).setLevel(logging.ERROR)
    from . import policy as _policy
    from . import provenance
    from .loop import Conversation
    from .providers import AgentUnavailable, make_provider

    if args.book:
        from . import book as _book
        from .recorded_book import RecordedBook
        _book.set_book(RecordedBook.load(db))
    else:
        from .engine_book import REPO_ROOT
        os.chdir(REPO_ROOT)
    try:
        sections.require_client_config()
    except sections.ClientConfigNotFound as exc:
        print(exc)
        return 2

    cfg = _harness_config()
    agent = dict(_policy.agent_config(cfg))
    if args.force:
        agent["enabled"] = True
    cfg = {"ai_models": {"enabled": True, "agent": agent}}
    try:
        policy = _policy.ModelPolicy.for_lane("interactive", cfg, model=args.model)
    except AgentUnavailable as exc:
        print(f"policy: {exc}")
        return 2

    def enabled() -> bool:
        if args.book:                       # no engine: the v2.x kill switch does not exist here
            return bool(agent.get("enabled"))
        import utils
        return bool(utils.is_ai_enabled()) and bool(agent.get("enabled"))

    client = make_provider(policy)      # the runtime the policy entry names (ollama by default)
    conv = Conversation(client, policy, toolbox_for=sections.toolbox_for, enabled=enabled)
    print(provenance.one_line(provenance.collect(client, policy.model, think=policy.think)))
    print(f"[conversazione {conv.id} · schermo {args.screen} · periodo {args.period} · "
          f"{'libro' if args.book else 'db'} {db}]")
    records = []
    for question in args.question:
        state = sections.build_state(args.period, args.screen)
        tr = conv.ask(question, args.screen, state)
        records.append(tr.to_dict())
        print(f"\n> {question}")
        print(f"[{tr.persona} · {tr.route.get('decided_by')}: {tr.route.get('reason')}]")
        for c in tr.calls:
            flag = " RIFIUTATA" if c.refused else (f" {c.error_code}" if c.error_code else "")
            print(f"  ↳ {c.name}({json.dumps(c.args, ensure_ascii=False)}){flag} → {c.result_chars} caratteri")
        if tr.error:
            print(f"  ! {tr.error}: {tr.error_detail}")
        print("\n" + (tr.shown or "(nessuna risposta)"))
        verdicts = (tr.guard or {}).get("verdicts") or {}
        if verdicts:
            print("\n[guardia: " + " · ".join(f"{k} {v.get('status')}" for k, v in verdicts.items())
                  + (" · RISPOSTA SOSTITUITA" if tr.replaced else "") + "]")
        print(f"[{len(tr.turns)} chiamate al modello · {tr.wall_s}s]")
        if args.verbose:
            print("--- JSON finale ---")
            for raw in tr.final_raw:
                print(raw)
            print("--- estrattore ---")
            print(json.dumps(dict(tr.reading, periods=tr.periods_named), ensure_ascii=False))
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=1)
        print(f"\n[trascrizioni salvate: {out_json}]")
    return 0 if all(r["error"] is None for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
