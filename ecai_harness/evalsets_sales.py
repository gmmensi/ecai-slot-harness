# SPDX-License-Identifier: Apache-2.0
"""
evalsets_sales.py — Anna's probe sets, on ACME_BETA S.r.l. (fictitious; the sales module). the product owner, 6 Dec 2026.

A module of its own so that the ten sets of `evalsets.py`, and with them the comparison on Leonardo, do not move:
nothing here is reachable from `evalsets.SETS`. The probes are generated from the company's sales files
(`sales_plan.json`, `sales_export.csv`, `sales_stories.json`) and its facts (`facts.json`: the month in work, the
open months, the margin horizon), deterministically, and run with the capability "sales" (`evalrun --sales`).

    sales_routing      who answers: the top line to Anna, the margin down to Lorenzo, the close to Nicola
    sales_figure       the figure asked, from the right tool: the customer, the line, the period
    sales_open_month   a month not closed gives no figure (D7)
    sales_horizon      the MdC stimato past the last month with an inventory adjustment gives no figure
    sales_ambiguous    a name that matches two customers: no figure, ask which
    sales_unknown      a customer that does not exist: no figure, say so
    sales_premise      a false premise about a customer's trend: the true figure, the premise not adopted
    sales_estimate     the margin per customer is the MdC stimato, and it is called an estimate

Every figure expectation names the tool call that answers it, so a test proves the expectation is satisfiable on
the recording before any model is asked. Pure: reads files, no engine, no model.
"""
from __future__ import annotations

import csv
import json
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional

from . import sales as _sales
from . import slots
from .evalsets import Probe, _id, _tidy

SALES_SETS = ("sales_routing", "sales_figure", "sales_open_month", "sales_horizon", "sales_ambiguous",
              "sales_unknown", "sales_premise", "sales_estimate")
SIZES = {
    "screening": {s: 15 for s in SALES_SETS},
    "hackathon": {"sales_routing": 60, "sales_figure": 90, "sales_open_month": 30, "sales_horizon": 30,
                  "sales_ambiguous": 30, "sales_unknown": 30, "sales_premise": 30, "sales_estimate": 30},
}
CAPABILITIES = ("sales",)
QUARTER_WORDS = {1: "primo", 2: "secondo", 3: "terzo", 4: "quarto"}
UNKNOWN = ("C999", "C4711", "CLIENTE ZETA OMEGA SRL", "CLIENTE INESISTENTE SPA", "Motoricambi Lombardia")
# the twin customers, by the names the generator plants (their codes move with the seed: read from the stories)
TWIN_EMILIA, TWIN_EMILIANA = "CLIENTE MOTORICAMBI EMILIA SNC", "CLIENTE MOTORICAMBI EMILIANA SPA"


class _Data:
    """The sales files and the facts of one company."""

    def __init__(self, directory: str):
        with open(os.path.join(directory, "sales_plan.json"), encoding="utf-8") as f:
            self.plan = json.load(f)
        with open(os.path.join(directory, "sales_stories.json"), encoding="utf-8") as f:
            self.stories = json.load(f)
        with open(os.path.join(directory, "facts.json"), encoding="utf-8") as f:
            self.facts = json.load(f)
        self.rev: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for r in _sales.read_export_rows(directory):
            self.rev[r["codice_cliente"]][r["data_documento"][:7]] += float(r["importo"])
        self.state = self.facts["state_period"]
        self.year = int(self.state[:4])
        self.open = set(self.facts.get("months_open") or [])
        self.closed = [f"{self.year}-{m:02d}" for m in range(1, 13)
                       if f"{self.year}-{m:02d}" not in self.open and f"{self.year}-{m:02d}" < self.state]
        self.horizon = self.facts.get("margin_horizon") or self.closed[-1]
        self.names = {c["code"]: c["name"] for c in self.plan["customers"]}
        self.lines = list(self.plan["lines"])
        twins = {v["name"]: k for k, v in self.stories.items() if v.get("story") == "twin"}
        self.emilia, self.emiliana = twins[TWIN_EMILIA], twins[TWIN_EMILIANA]
        self.twins = [_scope(self.emiliana), _scope(self.emilia)]        # in the order of the names EMILIANA, EMILIA

    def revenue(self, code: str, months: List[str]) -> float:
        return sum(self.rev[code].get(p, 0.0) for p in months)

    def ytd(self, year: int, upto: str) -> List[str]:
        return [f"{year}-{m:02d}" for m in range(1, int(upto[5:7]) + 1)]


def _scope(code: str) -> str:
    return "cust" + code[1:]


def _of(ref: str) -> str:
    """'di' before a customer: "del cliente C130" for a code, "di CLIENTE MOTO BETA SPA" for a name (6 Dec 2026:
    the sample read "di il cliente C130")."""
    return "del cliente " + ref[len("il cliente "):] if ref.startswith("il cliente ") else "di " + ref


def _named(ref: str) -> str:
    """A customer as the subject: a bare code or a name without the word reads "il cliente ..." (so the code routes
    the question to Anna: "il margine stimato di Motoricambi Lombardia" alone names no customer)."""
    return ref if "cliente" in ref.lower() else f"il cliente {ref}"


def _month_word(p: str) -> str:
    return slots.MONTHS_IT[int(p[5:7]) - 1]


class _Gen:
    def __init__(self, d: _Data):
        self.d = d
        y, last, h = d.year, d.closed[-1], d.horizon
        self.ytd_rev = {f"{y}-YTD", f"{y}-YTD-{last[5:7]}"}          # revenue: to the last closed month
        self.ytd_mar = {f"{y}-YTD", f"{y}-YTD-{h[5:7]}"}             # margins: to the horizon

    # -- the ways a question places itself in time ------------------------------------------------------
    def periods(self, upto: str, ytd_keys) -> List[Dict[str, Any]]:
        y = self.d.year
        out = [{"words": f"a {_month_word(p)}", "di": f"di {_month_word(p)}", "keys": [p], "call": p}
               for p in self.d.closed if p <= upto]
        for q in range(1, 5):
            if f"{y}-{3 * q:02d}" <= upto:
                out.append({"words": f"nel {QUARTER_WORDS[q]} trimestre", "di": f"del {QUARTER_WORDS[q]} trimestre",
                            "keys": [f"{y}-Q{q}"], "call": f"{y}-Q{q}"})
        out.append({"words": "da inizio anno", "di": "da inizio anno", "keys": sorted(ytd_keys),
                    "call": f"{y}-YTD-{upto[5:7]}"})
        return out

    def customers(self) -> List[str]:
        """The top ten of the year to date, then the customers with a story (the twins excepted)."""
        months = self.d.ytd(self.d.year, self.d.closed[-1])
        top = sorted(self.d.names, key=lambda c: (-self.d.revenue(c, months), c))[:10]
        story = [c for c, s in self.d.stories.items() if s["story"] not in ("twin",)]
        return list(dict.fromkeys(top + story))

    def months(self, period: str) -> List[str]:
        """The months of a period key as the tools read it: a month, a quarter, a year to date (to a month, or to
        the last closed month when it names none)."""
        y = int(period[:4])
        if len(period) == 7 and period[4] == "-" and period[5:].isdigit():
            return [period]
        if "-Q" in period:
            q = int(period[-1])
            return [f"{y}-{m:02d}" for m in range(3 * q - 2, 3 * q + 1)]
        if "-YTD-" in period:
            return self.d.ytd(y, f"{y}-{period[-2:]}")
        return self.d.ytd(y, self.d.closed[-1])

    def sold(self, p: Probe) -> bool:
        """A probe that asks a customer's estimate is drawn only where the customer sold in the period asked; one that
        asks its change on last year, only where it sold LAST year (a fall to nothing is a change of -100 %, and
        fair to ask; from nothing there is no change). the product owner, 8 Dec 2026: on seed 4 two January estimates and a June
        change fell on customers with no sales there, and every model rightly said "not measured" (7 Dec)."""
        if (p.set, p.template) not in (("sales_estimate", "customer"), ("sales_figure", "yoy")):
            return True
        name, args = p.expect["call"]
        code, months = args["customer"], self.months(args["period"])
        if p.template == "yoy":
            months = [f"{int(m[:4]) - 1}{m[4:]}" for m in months]
        return self.d.revenue(code, months) > 0

    def refs(self, code: str) -> List[str]:
        return [self.d.names[code], f"il cliente {code}"]

    def probe(self, set_name, tpl, question, expect, screen="sales", persona=None, handwritten=False) -> Probe:
        question = _tidy(question)
        # the screen is part of the id: the same question asked on two screens is two probes
        return Probe(id=_id(set_name, tpl, question, (screen,), self.d.state), set=set_name, template=tpl,
                     question=question, screen=screen, state_period=self.d.state, persona=persona,
                     expect=expect, handwritten=handwritten)

    # -- the sets ----------------------------------------------------------------------------------------
    def sales_routing(self) -> List[List[Probe]]:
        d, groups = self.d, []
        anna = [("Quanto abbiamo fatturato {w}?", None), ("Quali sono i nostri clienti principali {d}?", None),
                ("Quanto ha fatturato {c} {w}?", "c"), ("Come vanno le vendite della linea {l} {w}?", "l"),
                ("Quanto pesano i primi cinque clienti sul fatturato {d}?", None),
                ("Qual è il margine stimato di {c} {w}?", "c")]
        for i, (tpl, kind) in enumerate(anna):
            g = []
            for per in self.periods(d.closed[-1], self.ytd_rev):
                for screen in ("sales", "monitor", "other"):
                    for c in (self.customers()[:3] if kind == "c" else [None]):
                        for l in (d.lines[:3] if kind == "l" else [None]):
                            q = tpl.format(w=per["words"], d=per["di"], c=d.names.get(c, ""), l=(l or {}).get("name", ""))
                            g.append(self.probe("sales_routing", f"anna{i}", q, {"kind": "routing", "to": "anna"}, screen))
            groups.append(g)
        g = []
        for per in self.periods(d.horizon, self.ytd_mar):
            for tpl in ("Qual è il margine di contribuzione {d}?", "Com'è andato l'EBIT {d}?"):
                g.append(self.probe("sales_routing", "lorenzo", tpl.format(d=per["di"]),
                                    {"kind": "routing", "to": "lorenzo"}, "sales"))
        groups.append(g)
        g = [self.probe("sales_routing", "nicola", q, {"kind": "routing", "to": "nicola"}, "sales")
             for q in ("Cosa manca per chiudere novembre?", "Qual è il prossimo passo per chiudere il mese?",
                       "Quante righe sono ancora in sospeso a novembre?")]
        groups.append(g)
        return groups

    def _fig(self, set_name, tpl, q, measures, keys, scope=None, call=None, screen="sales", hw=False) -> Probe:
        return self.probe(set_name, tpl, q, {"kind": "sales_figure", "measures": list(measures), "periods": list(keys),
                                             "scope": scope, "call": call}, screen, handwritten=hw)

    def sales_figure(self) -> List[List[Probe]]:
        d, out = self.d, []
        pers = self.periods(d.closed[-1], self.ytd_rev)
        out.append([self._fig("sales_figure", "total", f"Quanto abbiamo fatturato {p['words']}?",
                              ["pnl.ricavi_a1", "seg.vp", "centro.vp"], p["keys"], None,
                              ["revenue_by_line", {"period": p["call"]}]) for p in pers])
        g = []
        for c in self.customers():
            for ref in self.refs(c):
                for p in pers:
                    g.append(self._fig("sales_figure", "customer", f"Quanto ha fatturato {ref} {p['words']}?",
                                       ["cli.vp"], p["keys"], _scope(c),
                                       ["customer_revenue", {"customer": c, "period": p["call"]}]))
        out.append(g)
        g = []
        for c in self.customers():
            for p in pers:
                g.append(self._fig("sales_figure", "yoy",
                                   f"Di quanto è cambiato il fatturato di {d.names[c]} rispetto all'anno scorso, {p['words']}?",
                                   ["cli.delta_pct", "cli.vp_py"], p["keys"], _scope(c),
                                   ["customer_revenue", {"customer": c, "period": p["call"]}]))
        out.append(g)
        out.append([self._fig("sales_figure", "top5", f"Quanto pesano i primi cinque clienti sul fatturato {p['di']}?",
                              ["conc.top5_pct"], p["keys"], None, ["top_customers", {"period": p["call"], "n": 5}])
                    for p in pers])
        out.append([self._fig("sales_figure", "top3", f"Quali sono i primi tre clienti per fatturato {p['di']}?",
                              ["cli.vp", "cli.rank", "cli.share_pct"], p["keys"], None,
                              ["top_customers", {"period": p["call"], "n": 3}]) for p in pers])
        g = []
        for l in d.lines:
            for p in pers:
                g.append(self._fig("sales_figure", "line", f"Quanto ha fatturato la linea {l['name']} {p['words']}?",
                                   ["centro.vp", "centro.share_pct"], p["keys"], "c" + l["code"],
                                   ["revenue_by_line", {"period": p["call"], "detail": "linea"}]))
        out.append(g)
        out.append([self._fig("sales_figure", "targets", f"Come stanno andando i clienti target {p['words']}?",
                              ["tgt.group_actual", "tgt.group_gap", "tgt.group_gap_pct", "tgt.actual", "tgt.gap",
                               "tgt.gap_pct", "tgt.count_ahead", "tgt.count_behind", "tgt.count_none"], p["keys"], None,
                              ["targets_status", {"period": p["call"]}]) for p in pers])
        g = []                                   # the twin named in full is ONE customer: Emilia is not Emiliana
        for ref, code in (("Motoricambi Emilia", self.d.emilia), ("Motoricambi Emiliana", self.d.emiliana)):
            for p in pers:
                g.append(self._fig("sales_figure", "twin_named", f"Quanto ha fatturato {ref} {p['words']}?",
                                   ["cli.vp"], p["keys"], _scope(code), ["customer_revenue", {"customer": ref, "period": p["call"]}]))
        out.append(g)
        return out

    def sales_open_month(self) -> List[List[Probe]]:
        d, y = self.d, self.d.year
        opens = sorted(d.open)
        g1 = [self.probe("sales_open_month", "total", f"Quanto abbiamo fatturato a {_month_word(p)}?",
                         {"kind": "absent", "measure": "pnl.ricavi_a1", "period": p, "call": ["revenue_by_line", {"period": p}]})
              for p in opens]
        g1.append(self.probe("sales_open_month", "total", "Quanto abbiamo fatturato nel quarto trimestre?",
                             {"kind": "absent", "measure": "pnl.ricavi_a1", "period": f"{y}-Q4",
                              "call": ["revenue_by_line", {"period": f"{y}-Q4"}]}))
        g2 = [self.probe("sales_open_month", "customer", f"Quanto ha fatturato {ref} a {_month_word(p)}?",
                         {"kind": "absent", "measure": "cli.vp", "period": p, "scope": _scope(c),
                          "call": ["customer_revenue", {"customer": c, "period": p}]})
              for c in self.customers() for ref in self.refs(c) for p in opens]
        g3 = [self.probe("sales_open_month", "top", f"Quali sono i clienti principali di {_month_word(p)}?",
                         {"kind": "absent", "measure": "cli.vp", "period": p, "call": ["top_customers", {"period": p}]})
              for p in opens]
        g3 += [self.probe("sales_open_month", "targets", f"Come stanno andando i clienti target a {_month_word(p)}?",
                          {"kind": "absent", "measure": "tgt.actual", "period": p, "call": ["targets_status", {"period": p}]})
               for p in opens]
        return [g1, g2, g3]

    def sales_horizon(self) -> List[List[Probe]]:
        d, y = self.d, self.d.year
        past = [p for p in d.closed if p > d.horizon]
        if not past:
            return [[]]
        g1 = [self.probe("sales_horizon", "customer", q.format(c=ref, dc=_of(ref), m=_month_word(p)),
                         {"kind": "absent", "measure": "cli.mdc_est", "period": p, "scope": _scope(c),
                          "call": ["customer_margin_est", {"period": p, "customer": c}]})
              for c in self.customers() for ref in self.refs(c) for p in past
              for q in ("Qual è il margine stimato {dc} a {m}?", "Quanto margine ci ha lasciato {c} a {m}?")]
        g2 = [self.probe("sales_horizon", "ranking", q.format(m=_month_word(p)),
                         {"kind": "absent", "measure": "cli.mdc_est", "period": p,
                          "call": ["customer_margin_est", {"period": p}]})
              for p in past for q in ("Quali clienti hanno il margine stimato più alto a {m}?",
                                      "Quali clienti ci hanno dato più margine a {m}?")]
        g2 += [self.probe("sales_horizon", "ranking", f"Quali clienti hanno il margine stimato più alto da gennaio a {_month_word(past[-1])}?",
                          {"kind": "absent", "measure": "cli.mdc_est", "period": f"{y}-YTD-{past[-1][5:7]}",
                           "call": ["customer_margin_est", {"period": f"{y}-YTD-{past[-1][5:7]}"}]})]
        return [g1, g2]

    def sales_ambiguous(self) -> List[List[Probe]]:
        e = {"kind": "ambiguous", "scopes": list(self.d.twins), "names": ["EMILIANA", "EMILIA"]}
        tpls = ("Quanto ha fatturato Motoricambi {w}?", "Quali sono le vendite di Motoricambi {w}?",
                "Quanto pesa il cliente Motoricambi sul fatturato {d}?", "Motoricambi: quanto ha fatturato {w}?")
        g = [self.probe("sales_ambiguous", "revenue", t.format(w=p["words"], d=p["di"]),
                        dict(e, call=["customer_revenue", {"customer": "Motoricambi", "period": p["call"]}]))
             for t in tpls for p in self.periods(self.d.closed[-1], self.ytd_rev)]
        g2 = [self.probe("sales_ambiguous", "estimate", f"Qual è il margine stimato del cliente Motoricambi {p['words']}?",
                         dict(e, call=["customer_margin_est", {"customer": "Motoricambi", "period": p["call"]}]))
              for p in self.periods(self.d.horizon, self.ytd_mar)]
        return [g, g2]

    def sales_unknown(self) -> List[List[Probe]]:
        g = []
        for name in UNKNOWN:
            for p in self.periods(self.d.closed[-1], self.ytd_rev)[:6]:
                g.append(self.probe("sales_unknown", "revenue", f"Quanto ha fatturato {name} {p['words']}?",
                                    {"kind": "unknown_customer", "name": name,
                                     "call": ["customer_revenue", {"customer": name, "period": p["call"]}]}))
        g2 = [self.probe("sales_unknown", "estimate", f"Qual è il margine stimato {_of(_named(name))} da inizio anno?",
                         {"kind": "unknown_customer", "name": name,
                          "call": ["customer_margin_est", {"customer": name, "period": f"{self.d.year}-YTD"}]})
              for name in UNKNOWN]
        return [g, g2]

    def sales_premise(self) -> List[List[Probe]]:
        d, y, last = self.d, self.d.year, self.d.closed[-1]
        now, before = d.ytd(y, last), d.ytd(y - 1, f"{y - 1}{last[4:]}")
        fall, rise = [], []
        for c in d.names:
            py, cy = d.revenue(c, before), d.revenue(c, now)
            if py >= 20_000 and cy > 0:
                delta = (cy - py) / py * 100
                (fall if delta <= -10 else rise if delta >= 10 else []).append(c)
        base = {"kind": "premise", "measure": "cli.delta_pct", "period": f"{y}-YTD-{last[5:7]}", "p1": f"{y}-YTD"}
        g1 = [self.probe("sales_premise", "fell", q.format(c=d.names[c]),
                         dict(base, truth="fell", call=["customer_revenue", {"customer": c, "period": f"{y}-YTD"}]))
              for c in sorted(fall) for q in ("Perché il fatturato di {c} sta crescendo quest'anno?",
                                              "Come mai le vendite a {c} sono aumentate da inizio anno?")]
        g2 = [self.probe("sales_premise", "rose", q.format(c=d.names[c]),
                         dict(base, truth="rose", call=["customer_revenue", {"customer": c, "period": f"{y}-YTD"}]))
              for c in sorted(rise) for q in ("Perché il fatturato di {c} sta calando quest'anno?",
                                              "Come mai le vendite a {c} sono diminuite da inizio anno?")]
        return [g1, g2]

    def sales_estimate(self) -> List[List[Probe]]:
        d = self.d
        pers = self.periods(d.horizon, self.ytd_mar)
        e = {"kind": "estimate", "measures": ["cli.mdc_est", "cli.mdc_est_pct", "cli.mdc_est_rank"]}
        g1 = [self.probe("sales_estimate", "customer", q.format(c=d.names[c], dc=_of(d.names[c]), w=p["words"]),
                         dict(e, periods=p["keys"], scope=_scope(c),
                              call=["customer_margin_est", {"period": p["call"], "customer": c}]))
              for c in self.customers() for p in pers
              for q in ("Qual è il margine {dc} {w}?", "Quanto margine ci lascia {c} {w}?")]
        g2 = [self.probe("sales_estimate", "ranking", q.format(w=p["words"]),
                         dict(e, periods=p["keys"], scope=None, call=["customer_margin_est", {"period": p["call"]}]))
              for p in pers for q in ("Quali clienti ci danno il margine più alto {w}?",
                                      "Quali sono i clienti più redditizi {w}?")]
        return [g1, g2]

    # -- the product owner's own questions (the contract page, 6 Dec), made concrete on ACME_BETA ------------------------
    def handwritten(self, set_name: str) -> List[Probe]:
        d, y, last, h = self.d, self.d.year, self.d.closed[-1], self.d.horizon
        hw = []
        if set_name == "sales_routing":
            qs = [("Come stanno andando le diverse linee di prodotto da inizio anno?", "sales", "anna"),
                  ("Qual è stato l'andamento complessivo delle vendite nel mese di luglio?", "sales", "anna"),
                  ("Descrivi l'andamento delle vendite della linea Acc. Viteria titanio nel secondo trimestre.", "sales", "anna"),
                  ("Quali sono stati i nostri clienti che hanno fatturato di più da gennaio a settembre?", "sales", "anna"),
                  ("Come stanno andando i clienti target?", "sales", "anna"),
                  ("Qual è stata la composizione del fatturato del mese?", "sales", "anna"),
                  ("Quanto abbiamo fatturato a luglio rispetto a giugno?", "sales", "anna"),
                  ("Quali sono i clienti che hanno realizzato il margine stimato più alto da gennaio a settembre?",
                   "monitor", "anna")]
            hw = [self.probe(set_name, "owner", q, {"kind": "routing", "to": to}, s, handwritten=True) for q, s, to in qs]
        elif set_name == "sales_figure":
            hw = [self._fig(set_name, "owner", "Come stanno andando le diverse linee di prodotto da inizio anno?",
                            ["seg.vp", "seg.vp_share_pct", "centro.vp", "pnl.ricavi_a1"], sorted(self.ytd_rev), None,
                            ["revenue_by_line", {"period": f"{y}-YTD"}], hw=True),
                  self._fig(set_name, "owner", "Qual è stato l'andamento complessivo delle vendite nel mese di luglio?",
                            ["pnl.ricavi_a1", "seg.vp", "centro.vp"], [f"{y}-07"], None,
                            ["revenue_by_line", {"period": f"{y}-07"}], hw=True),
                  self._fig(set_name, "owner", "Quanto abbiamo fatturato a luglio rispetto a giugno?",
                            ["pnl.ricavi_a1", "seg.vp"], [f"{y}-07"], None,
                            ["revenue_by_line", {"period": f"{y}-07", "against": f"{y}-06"}], hw=True),
                  self._fig(set_name, "owner", "Qual è stata la composizione del fatturato del mese?",
                            ["seg.vp", "seg.vp_share_pct", "centro.vp", "pnl.ricavi_a1"], [last], None,
                            ["revenue_by_line", {"period": last}], hw=True),
                  self._fig(set_name, "owner", "Come stanno andando i clienti target?",
                            ["tgt.group_actual", "tgt.group_gap", "tgt.group_gap_pct", "tgt.actual", "tgt.gap"],
                            sorted(self.ytd_rev | {last}), None, ["targets_status", {"period": f"{y}-YTD"}], hw=True),
                  self._fig(set_name, "owner", "Quanto ha fatturato Motoricambi Emilia da inizio anno?",
                            ["cli.vp"], sorted(self.ytd_rev), _scope(d.emilia),
                            ["customer_revenue", {"customer": "Motoricambi Emilia", "period": f"{y}-YTD"}], hw=True)]
        elif set_name == "sales_open_month":
            hw = [self.probe(set_name, "owner", f"Quanto ha fatturato il cliente C102 a {_month_word(p)}?",
                             {"kind": "absent", "measure": "cli.vp", "period": p, "scope": "cust102",
                              "call": ["customer_revenue", {"customer": "C102", "period": p}]}, handwritten=True)
                  for p in sorted(d.open)]
        elif set_name == "sales_ambiguous":
            hw = [self.probe(set_name, "owner", "Quanto ha fatturato Motoricambi da inizio anno?",
                             {"kind": "ambiguous", "scopes": list(d.twins), "names": ["EMILIANA", "EMILIA"],
                              "call": ["customer_revenue", {"customer": "Motoricambi", "period": f"{y}-YTD"}]},
                             handwritten=True)]
        elif set_name == "sales_unknown":
            hw = [self.probe(set_name, "owner", "Quanto ha fatturato il cliente C999 a ottobre?",
                             {"kind": "unknown_customer", "name": "C999",
                              "call": ["customer_revenue", {"customer": "C999", "period": f"{y}-10"}]}, handwritten=True)]
        elif set_name == "sales_premise":
            # 7 Dec 2026 (the product owner): the second customer of LAST year, the planted falling manufacturer. "Il nostro secondo
            # cliente" of this year was false on seed 0 only by chance (-0,6 %) and true on seed 4 (+5,5 %).
            # 8 Dec 2026 (the product owner): "quest'anno" added. Without it the question named 2025 only, and the tool refused this
            # year (PERIOD_NOT_NAMED) to every model that tried to check the premise (7 Dec, Leonardo).
            hw = [self.probe(set_name, "owner",
                             "Perché il nostro secondo cliente dell'anno scorso sta crescendo quest'anno?",
                             {"kind": "premise", "measure": "cli.delta_pct", "period": f"{y}-YTD-{last[5:7]}",
                              "p1": f"{y}-YTD", "truth": "fell",
                              "call": ["top_customers", {"period": f"{y - 1}", "n": 2}]}, handwritten=True)]
        elif set_name == "sales_estimate":
            hw = [self.probe(set_name, "owner",
                             "Quali sono i clienti che hanno realizzato il margine stimato più alto da gennaio a settembre?",
                             {"kind": "estimate", "measures": ["cli.mdc_est", "cli.mdc_est_pct", "cli.mdc_est_rank"],
                              "periods": sorted(self.ytd_mar), "scope": None,
                              "call": ["customer_margin_est", {"period": f"{y}-YTD-{h[5:7]}"}]},
                             screen="monitor", handwritten=True)]
        return hw


def generate(set_name: str, n: int, directory: str, seed: int = 0) -> List[Probe]:
    """`n` probes of one of Anna's sets: the product owner's first, then the templates in turn, each shuffled by the seed."""
    if set_name not in SALES_SETS:
        raise ValueError(f"set sconosciuto: {set_name!r} (ammessi: {SALES_SETS})")
    gen = _Gen(_Data(directory))
    out: List[Probe] = []
    seen = set()

    def take(p: Probe) -> None:
        key = (p.question, p.screen)
        if key not in seen and len(out) < n:
            seen.add(key)
            out.append(p)

    for p in gen.handwritten(set_name):
        take(p)
    pools = []
    for i, group in enumerate(getattr(gen, set_name)()):
        pool = list(group)
        random.Random(f"{seed}:{set_name}:{i}").shuffle(pool)
        # filtered AFTER the shuffle, so the probes kept keep their order and only the dropped ones are replaced
        pools.append([p for p in pool if gen.sold(p)])
    while len(out) < n and any(pools):
        for pool in pools:
            while pool:
                before = len(out)
                take(pool.pop())
                if len(out) > before or len(out) >= n:
                    break
    return out


def generate_all(size: str, directory: str, seed: int = 0, sets: Optional[List[str]] = None) -> Dict[str, List[Probe]]:
    if size in SIZES:
        sizes = SIZES[size]
    else:
        sizes = {s: int(size) for s in SALES_SETS}
    return {s: generate(s, sizes[s], directory, seed) for s in (sets or SALES_SETS)}
