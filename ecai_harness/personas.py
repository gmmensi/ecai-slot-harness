# SPDX-License-Identifier: Apache-2.0
"""
personas.py — Giulia, Nicola, Lorenzo (CONTRACT.md, section 10; the product owner, 28 Sept 2026) and Anna (the product owner, 6 Dec 2026;
docs/hackathon/CONTRACT_AMENDMENT_ANNA_20261206.md).

One loop, one model, four configurations. A persona is a name, a voice and a tool set. The guard
is code and runs on every answer, whoever gave it: there is no compliance agent.

    Giulia    the chaperon: explains the app, names the optional modules, hands over.
              She has NO tool that returns a figure.
    Nicola    the input: the close and the decisions.
    Lorenzo   the analyst: from the margin down.
    Anna      sales, ONLY where the sales module is on (capability "sales"): the top line, customers,
              targets, MdC stimato. Without the module she does not exist for the tenant: the code never
              routes to her, Giulia does not name her, her tools are not built into the toolbox.

Who answers is decided by CODE first: the screen, and the words of the question. Giulia decides
only when the code finds nothing. Once with a specialist the conversation stays with him until the
field of the question changes. The hand-over is EXPLICIT (C9): one line, said by the one who hands
over.

Pure: imports nothing from the v2.x application.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .lexicon import Reading

GIULIA, NICOLA, LORENZO, ANNA = "giulia", "nicola", "lorenzo", "anna"
SCREENS = ("close", "decisions", "monitor", "sales", "other")
SALES = "sales"                                   # the capability that brings Anna


def has_sales(capabilities) -> bool:
    return SALES in set(capabilities or ())


def colleagues(capabilities=None) -> Tuple[str, ...]:
    """The specialists a tenant has: Anna only with the sales module."""
    return (NICOLA, LORENZO, ANNA) if has_sales(capabilities) else (NICOLA, LORENZO)


@dataclass(frozen=True)
class Persona:
    key: str
    name: str
    role: str                 # one line, in the system prompt
    field: str                # what the hand-over line says he or she follows
    voice: str                # how he or she speaks: part of the system prompt
    figures: bool             # False: no tool returns a figure, and none may be quoted


PERSONAS: Dict[str, Persona] = {
    GIULIA: Persona(
        key=GIULIA, name="Giulia",
        role="l'assistente che accoglie l'operatore, spiega a cosa serve e come funziona l'applicazione, "
             "indica i moduli disponibili e mette in contatto con i colleghi",
        field="conosce l'applicazione nel suo insieme",
        voice="Tono accogliente, semplice, frasi brevi. Chiude offrendo il passo successivo.",
        figures=False),
    NICOLA: Persona(
        key=NICOLA, name="Nicola",
        role="l'assistente per l'inserimento dei dati: la chiusura del mese e le decisioni sulle righe",
        field="segue l'inserimento dei dati e la chiusura del mese",
        voice="Tono breve e procedurale, un passo alla volta. Chiude offrendo il passo successivo.",
        figures=True),
    LORENZO: Persona(
        key=LORENZO, name="Lorenzo",
        role="l'analista: spiega le cifre, confronta i periodi, legge i margini per linea",
        field="segue l'analisi dei risultati",
        voice="Tono esplicativo. Annuncia che controlla, poi dà ogni cifra in una frase completa con il suo "
              "periodo. Chiude offrendo un approfondimento.",
        figures=True),
    ANNA: Persona(
        key=ANNA, name="Anna",
        role="l'assistente per le vendite: i ricavi per mese, per linea e per cliente, i clienti principali, "
             "i clienti target e il margine di contribuzione stimato per cliente",
        field="segue i clienti e le vendite",
        voice="Tono commerciale e concreto: chi, quanto, rispetto a che cosa. Dà il periodo di ogni cifra e "
              "chiama ogni stima una stima. Chiude offrendo il dettaglio per cliente o per linea.",
        figures=True),
}

# The tool sets of the contract (section 9), at most nine per screen. `last_upload_result` is F5.
CONTRACT_TOOL_SETS: Dict[Tuple[str, str], Tuple[str, ...]] = {
    (NICOLA, "close"): ("close_checklist", "next_step", "period_completeness", "pnl_month",
                        "contributions", "explain_figure", "last_upload_result"),
    (NICOLA, "decisions"): ("decision_progress", "pending_rows", "classification_breakdown",
                            "propose_category", "mapping_rules", "ledger_supplier"),
    (LORENZO, "monitor"): ("pnl_month", "pnl_ytd", "pnl_quarter", "compare_periods", "segment_margin",
                           "centro_revenue", "fatturato", "break_even", "out_of_ebit"),
    (GIULIA, "*"): ("guide_section", "what_can_i_ask", "hand_over"),
    # Amendment §9, revised 6 Dec: seven tools; the hand-over is made by the code, as for Lorenzo.
    (ANNA, "sales"): ("revenue_by_line", "customer_revenue", "top_customers", "customer_detail",
                      "targets_status", "line_by_customer", "customer_margin_est"),
}

SCREEN_PERSONA = {"close": NICOLA, "decisions": NICOLA, "monitor": LORENZO, "sales": ANNA, "other": GIULIA}


def in_charge(screen: str, capabilities=None) -> str:
    """The persona the operator meets on a screen. The Vendite screen without the sales module is Giulia's."""
    who = SCREEN_PERSONA.get(screen, GIULIA)
    return GIULIA if who == ANNA and not has_sales(capabilities) else who


def contract_tools(persona: str, screen: str) -> Tuple[str, ...]:
    """The contract's tool set for a persona on a screen. Off his own screens, his first set."""
    if persona == GIULIA:
        return CONTRACT_TOOL_SETS[(GIULIA, "*")]
    if persona == LORENZO:
        return CONTRACT_TOOL_SETS[(LORENZO, "monitor")]
    if persona == ANNA:
        return CONTRACT_TOOL_SETS[(ANNA, "sales")]
    return CONTRACT_TOOL_SETS[(NICOLA, "decisions" if screen == "decisions" else "close")]


def tool_names(persona: str, screen: str, built: List[str]) -> List[str]:
    """The contract's set, limited to what is built. What is not built is not shown to the model."""
    return [n for n in contract_tools(persona, screen) if n in built]


@dataclass
class Route:
    to: str
    decided_by: str            # code | sticky | screen | giulia
    reason: str
    from_: Optional[str] = None
    handover: bool = False
    line: str = ""             # the one line of the hand-over, said by the one who hands over
    introduce: bool = False    # F8: the name at the first answer and after a hand-over
    ask_giulia: bool = False   # the code found nothing: Giulia decides, one short generation

    def to_dict(self) -> Dict[str, object]:
        return {"to": self.to, "from": self.from_, "decided_by": self.decided_by, "reason": self.reason,
                "handover": self.handover, "introduce": self.introduce}


def handover_line(to: str) -> str:
    p = PERSONAS[to]
    if to == GIULIA:
        return f"La riporto a {p.name}, che {p.field}."
    return f"La metto in contatto con {p.name}, che {p.field}."


def _by_code(reading: Reading, here: Optional[str] = None) -> Tuple[Optional[str], str]:
    """Who the words of the question ask for, or None. `here` is who the conversation is with."""
    if reading.not_tracked and not reading.tracked:
        return None, "misura non tracciata: risponde chi è in carica"
    if NICOLA in reading.routing:
        return NICOLA, "parole dell'inserimento: " + ", ".join(reading.routing[NICOLA])
    if ANNA in reading.personas:
        # Only the sales vocabulary names Anna, and it is loaded only with the sales module. The top line is
        # hers, the margin down Lorenzo's (the product owner, 6 Dec): a question naming both stays with whichever of the
        # two is in charge, otherwise goes to Lorenzo, whose P&L carries revenue too.
        words = [w for c in reading.found for w in reading.words.get(c, [])]
        if LORENZO in reading.personas:
            if here in (ANNA, LORENZO):
                return here, "parole di vendite e di analisi: resta a chi è in carica"
            return LORENZO, "parole di vendite e di analisi: " + ", ".join(words)
        return ANNA, "parole delle vendite: " + ", ".join(words)
    if NICOLA in reading.personas and LORENZO in reading.personas and here in (NICOLA, LORENZO):
        # "quali controparti degli acquisti sono in sospeso?" names the review and a cost: it stays
        # with the one in charge. First screening run, 2 Oct: asked on the decisions screen it went
        # to Lorenzo, who has no tool for the pending rows.
        return here, "parole di entrambi i campi: resta a chi è in carica"
    if LORENZO in reading.personas or LORENZO in reading.routing:
        words = [w for c in reading.found for w in reading.words.get(c, [])] + reading.routing.get(LORENZO, [])
        return LORENZO, "parole dell'analisi: " + ", ".join(words)
    if NICOLA in reading.personas:
        return NICOLA, "avanzamento della revisione"
    if GIULIA in reading.routing:
        return GIULIA, "domanda sull'applicazione: " + ", ".join(reading.routing[GIULIA])
    return None, "nessuna parola riconosciuta"


def route(reading: Reading, screen: str, current: Optional[str] = None, first: bool = False,
          capabilities=None) -> Route:
    """
    Who answers. `current` is the persona the conversation is with (None at its start: the one in
    charge of the screen). `first` is the first question of the conversation.
    """
    here = current or in_charge(screen, capabilities)
    target, why = _by_code(reading, here)
    if target is None:
        if reading.not_tracked and not reading.tracked:
            return Route(to=here, from_=here, decided_by="screen" if current is None else "sticky",
                         reason=why, introduce=first)
        if here != GIULIA:
            return Route(to=here, from_=here, decided_by="sticky", reason=why, introduce=first)
        return Route(to=GIULIA, from_=here, decided_by="giulia", reason=why, introduce=first, ask_giulia=True)
    if target == here:
        return Route(to=here, from_=here, decided_by="code", reason=why, introduce=first)
    return Route(to=target, from_=here, decided_by="code", reason=why, handover=True,
                 line=handover_line(target), introduce=True)


def routed_by_giulia(decision: Dict[str, str], route_: Route, capabilities=None) -> Route:
    """Apply Giulia's own decision (`{"to": ..., "reason": ...}`) to a route the code left open.
    A colleague the tenant does not have (Anna without the sales module) is not a decision: it stays with her."""
    to = str(decision.get("to") or "").lower()
    if to not in colleagues(capabilities):
        return Route(to=GIULIA, from_=route_.from_, decided_by="giulia",
                     reason=str(decision.get("reason") or route_.reason), introduce=route_.introduce)
    return Route(to=to, from_=route_.from_, decided_by="giulia", reason=str(decision.get("reason") or ""),
                 handover=True, line=handover_line(to), introduce=True)
