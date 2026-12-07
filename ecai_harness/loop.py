# SPDX-License-Identifier: Apache-2.0
"""
loop.py — one question, end to end (CONTRACT.md, section 1).

    question ─► measure + period extractor (code) ─► tool turns (model calls tools, code runs them)
             ─► final turn (model, JSON only, its own generation, no tools)
             ─► guard (code, four checks) ─► renderer (code prints chips) ─► screen + audit row

The model is never asked to recall a figure: the state is re-injected at every turn and carries
identity, not figures; of a conversation it is shown the operator's earlier QUESTIONS and none of
the answers; and a key that no tool returned in THIS turn is printed as a dash.

Why no answers in the history (first live smoke, 2 Oct 2026, `gemma4:26b`, one run at temperature
0): with its own earlier answers in front of it, keys in place of figures, the model stopped
calling tools from the third question of a conversation and wrote keys from memory. The guard
turned every one into a dash, so nothing wrong was shown, and nothing useful either. With the
questions alone it called a tool on every question that needed one.

`PersonaLoop` runs one persona on one question. `Conversation` decides who answers, says the
hand-over, and keeps the conversation with a specialist until the field of the question changes.

Pure: imports nothing from the v2.x application. The tools arrive as a `Toolbox`.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import guard as _guard
from . import lexicon as _lexicon
from . import periods as _periods
from . import personas as _personas
from . import policy as _policy
from . import prompt as _prompt
from . import provenance as _provenance
from . import render as _render
from .policy import ModelPolicy
from .providers import AgentTimeout, AgentUnavailable
from .toolbox import Toolbox, row_texts
from .transcript import CallRecord, TurnRecord

# C4, in the product owner's words (28 Sept 2026): shown when the final JSON does not validate twice.
NO_ANSWER_TEXT = "Stiamo avendo problemi con l'AI - per cortesia riprovare più tardi"
DISABLED_TEXT = ("Funzioni AI disattivate dalla configurazione. Nessuna chiamata al modello è stata effettuata.")
UNAVAILABLE_TEXT = ("L'assistente non è raggiungibile in questo momento. Il resto della pagina resta utilizzabile.")
TIMEOUT_TEXT = ("L'assistente non ha risposto in tempo. Riprovare; nessuna cifra è stata inventata per "
                "coprire il ritardo.")
HAND_OVER_TOOL = "hand_over"
# The final turn writes every key twice (in the answer and in `cited_keys`). At the tool turns'
# budget (900 tokens) an answer that cites twenty keys is cut in the middle of its JSON: "Qual è
# stata la composizione del fatturato del mese?", one of the product owner's own questions, ended in the
# no-answer text on both screening runs of 2 Oct. C10 sets no limit on the length of an answer for
# now, so the final turn has its own budget. What it costs in seconds is measured in step 6.2.
FINAL_NUM_PREDICT = 2400
TRUNCATED_DETAIL = "risposta finale troncata al limite di token"
HISTORY_QUESTIONS = 6          # how many earlier questions of the conversation the model is shown


def question_block(question: str, previous: List[str]) -> str:
    """The user message: the question, after the earlier questions it may refer to."""
    if not previous:
        return question
    lines = ["DOMANDE PRECEDENTI DELL'OPERATORE IN QUESTA CONVERSAZIONE (servono solo a capire a che cosa "
             "si riferisce la domanda; ogni cifra va chiesta di nuovo agli strumenti):"]
    lines += [f"{i}. {q}" for i, q in enumerate(previous[-HISTORY_QUESTIONS:], 1)]
    lines += ["", f"DOMANDA: {question}"]
    return "\n".join(lines)


def _default_enabled() -> bool:
    return bool(_policy.agent_config().get("enabled", False))


@dataclass
class SlotTurn:
    """The record of one question: what the audit row of section 12 is made from."""
    question: str
    state: Dict[str, Any]
    persona: str
    conversation_id: str
    model: str = ""
    started_at: str = ""
    reading: Dict[str, Any] = field(default_factory=dict)        # the extractor: concepts, or muto
    periods_named: List[str] = field(default_factory=list)
    route: Dict[str, Any] = field(default_factory=dict)
    turns: List[TurnRecord] = field(default_factory=list)
    calls: List[CallRecord] = field(default_factory=list)
    sections: List[Dict[str, Any]] = field(default_factory=list)  # what the tools returned, this turn
    fetched: Dict[str, Optional[float]] = field(default_factory=dict)
    final_raw: List[str] = field(default_factory=list)            # the final generations, verbatim
    final: Optional[Dict[str, Any]] = None                        # the validated JSON
    guard: Dict[str, Any] = field(default_factory=dict)
    shown: str = ""                                               # what the operator reads
    spoken: List[str] = field(default_factory=list)
    replaced: bool = False
    handover_to: Optional[str] = None                             # asked by the persona itself
    handover_reason: str = ""
    error: Optional[str] = None      # None | disabled | unavailable | timeout | no_answer
    error_detail: str = ""
    wall_s: float = 0.0
    provenance: Dict[str, Any] = field(default_factory=dict)
    messages: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)

    def audit_row(self) -> Dict[str, Any]:
        """Section 12: one row per question. The caller adds who asked; the store is not built yet."""
        return {
            "when": self.started_at, "screen": self.state.get("screen"), "state_period": self.state.get("period_key"),
            "conversation_id": self.conversation_id, "persona": self.persona, "route": self.route,
            "question": self.question,
            "extractor": dict(self.reading, periods=self.periods_named),
            "tools": [{"name": c.name, "args": c.args, "refused": c.refused, "error": c.error_code,
                       "seconds": c.seconds} for c in self.calls],
            "final_json": self.final_raw[-1] if self.final_raw else None,
            "guard": self.guard, "shown": self.shown, "error": self.error,
            "provenance": self.provenance,
            "timings": {"ttft_s": self.turns[0].ttft_s if self.turns else None, "total_s": self.wall_s},
        }


class PersonaLoop:
    def __init__(self, client, policy: ModelPolicy, persona: str, toolbox: Toolbox,
                 enabled: Optional[Callable[[], bool]] = None, lex: Optional[_lexicon.Lexicon] = None):
        if persona not in _personas.PERSONAS:
            raise ValueError(f"persona sconosciuta: {persona!r}")
        self.client = client
        self.policy = policy
        self.persona = persona
        self.toolbox = toolbox
        self.enabled = enabled or _default_enabled
        self.lex = lex or _lexicon.default()

    def _options(self) -> Dict[str, Any]:
        return {"temperature": 0, "num_ctx": self.policy.num_ctx, "num_predict": self.policy.num_predict}

    @staticmethod
    def _parse_call(tc: Dict[str, Any]):
        fn = tc.get("function") or {}
        name, args = str(fn.get("name") or ""), fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        return name, ({} if args is None else args)

    def _chat(self, tr: SlotTurn, messages, tools=None, fmt=None, num_predict: Optional[int] = None):
        """One model call, recorded. Returns None after setting the error on `tr`."""
        if not self.enabled():
            tr.error, tr.shown = "disabled", DISABLED_TEXT
            return None
        options = self._options()
        if num_predict:
            options["num_predict"] = num_predict
        try:
            r = self.client.chat(self.policy.model, messages, tools=tools, think=self.policy.think,
                                 options=options, keep_alive=self.policy.keep_alive, format=fmt)
        except AgentUnavailable as exc:
            tr.error, tr.error_detail, tr.shown = "unavailable", str(exc), UNAVAILABLE_TEXT
            return None
        except AgentTimeout as exc:
            tr.error, tr.error_detail, tr.shown = "timeout", str(exc), TIMEOUT_TEXT
            return None
        tr.turns.append(TurnRecord(index=len(tr.turns), ttft_s=r.ttft_s, wall_s=round(r.wall_s, 3),
                                   prompt_eval_count=r.prompt_eval_count, prompt_eval_s=round(r.prompt_eval_s, 3),
                                   eval_count=r.eval_count, eval_s=round(r.eval_s, 3),
                                   n_tool_calls=len(r.tool_calls), content_chars=len(r.content),
                                   thinking_chars=len(r.thinking), done_reason=r.done_reason))
        return r

    # -- the tool turns -----------------------------------------------------------------------
    def _tool_turns(self, tr: SlotTurn, previous: List[str]) -> bool:
        state, manifest = tr.state, (self.toolbox.manifest() if self.policy.needs_manifest else None)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": _prompt.tool_prompt(self.persona, state, tr.conversation_id, manifest)}]
        messages.append({"role": "user", "content": question_block(tr.question, previous)})
        tools = self.toolbox.schemas()
        # At most `max_turns` model calls per question, the final one included (August's setting).
        for turn in range(max(1, self.policy.max_turns - 1)):
            r = self._chat(tr, messages, tools=tools)
            if r is None:
                tr.messages = messages
                return False
            assistant: Dict[str, Any] = {"role": "assistant", "content": r.content}
            if r.thinking:       # think on only: a tool loop's reasoning stays in its own question's history
                assistant["thinking"] = r.thinking
            if r.tool_calls:
                assistant["tool_calls"] = r.tool_calls
            messages.append(assistant)
            if not r.tool_calls:
                break
            for tc in r.tool_calls:
                name, args = self._parse_call(tc)
                t0 = time.perf_counter()
                problems = self.toolbox.validate(name, args)
                result = self.toolbox.run(name, args, question=tr.question, state_period=state.get("period_key"),
                                          fallback_period=state.get("fallback_periods")
                                          or (None if state.get("period_closed", True) else state.get("last_closed")))
                err = (result.get("error") or {}).get("code")
                payload = json.dumps(result, ensure_ascii=False)
                tr.calls.append(CallRecord(turn=turn, name=name,
                                           args=args if isinstance(args, dict) else {"_raw": str(args)},
                                           problems=problems, refused=err in ("INVALID_CALL", "PERIOD_NOT_NAMED", "PERIOD_AFTER_STATE"),
                                           error_code=err, result_chars=len(payload), result_preview=payload[:300],
                                           seconds=round(time.perf_counter() - t0, 3)))
                tr.sections.append(result)
                if err is None:
                    tr.fetched.update(result.get("slots") or {})
                    if name == HAND_OVER_TOOL and result.get("to"):
                        tr.handover_to, tr.handover_reason = str(result["to"]), str(result.get("reason") or "")
                messages.append({"role": "tool", "tool_name": name, "content": payload})
            if tr.handover_to:
                break
        tr.messages = messages
        return True

    # -- the final turn: its own generation, JSON only ----------------------------------------
    def _final_turn(self, tr: SlotTurn, previous: List[str]) -> bool:
        body = [question_block(tr.question, previous), ""]
        if tr.sections:
            body.append("SEZIONI RESTITUITE DAGLI STRUMENTI PER QUESTA DOMANDA:")
            body += [json.dumps(s, ensure_ascii=False) for s in tr.sections]
            body += ["", "CHIAVI DISPONIBILI PER QUESTA RISPOSTA: "
                     + (", ".join(tr.fetched) if tr.fetched else "nessuna") + "."]
        else:
            body.append("Nessuno strumento è stato chiamato per questa domanda: NESSUNA chiave è disponibile, "
                        "non ne scriva.")
        body += ["", "Scriva la risposta come oggetto JSON."]
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": _prompt.final_prompt(self.persona, tr.state, tr.conversation_id)}]
        messages.append({"role": "user", "content": "\n".join(body)})
        for attempt in (1, 2):                      # C4: one silent retry, then the standard text
            r = self._chat(tr, messages, fmt=_prompt.FINAL_SCHEMA,
                           num_predict=max(self.policy.num_predict, FINAL_NUM_PREDICT))
            if r is None:
                return False
            tr.final_raw.append(r.content)
            try:
                obj = json.loads(r.content)
                problems = _prompt.validate_final(obj)
            except (json.JSONDecodeError, TypeError) as exc:
                obj, problems = None, [f"JSON non leggibile: {exc}"]
            if not problems:
                # a byte token the runtime printed as text ("202<0xC2>6") is not the model's text
                removed = len(_render.BYTE_TOKEN_RE.findall(str(obj["answer"])))
                if removed:
                    obj["answer"] = _render.BYTE_TOKEN_RE.sub("", obj["answer"])
                    tr.guard["byte_tokens_removed"] = removed
                tr.final = obj
                return True
            if r.done_reason == "length":
                # cut at the token limit: asking again gives the same cut
                problems = [TRUNCATED_DETAIL]
                break
            messages.append({"role": "assistant", "content": r.content})
            messages.append({"role": "user", "content": "Il JSON non è valido: " + "; ".join(problems)
                             + ". Riscriva l'oggetto JSON completo."})
        tr.error, tr.error_detail, tr.shown = "no_answer", "; ".join(problems), NO_ANSWER_TEXT
        return False

    # -- run ----------------------------------------------------------------------------------
    def run(self, question: str, state: Dict[str, Any], conversation_id: str,
            previous: Optional[List[str]] = None, route: Optional[Dict[str, Any]] = None) -> SlotTurn:
        t_start = time.perf_counter()
        reading = self.lex.read(question)
        tr = SlotTurn(question=question, state=dict(state), persona=self.persona, conversation_id=conversation_id,
                      model=self.policy.model, started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                      reading=reading.to_dict(), route=dict(route or {}))
        if state.get("period_key"):
            tr.periods_named = _periods.extract(question, state["period_key"])
            tr.state["periods_named"] = list(tr.periods_named)
        tr.provenance = _provenance.collect(self.client, self.policy.model, think=self.policy.think)
        previous = [str(q) for q in previous or []]

        ok = self._tool_turns(tr, previous)
        if ok and not tr.handover_to:
            ok = self._final_turn(tr, previous)
        if ok and tr.final is not None:
            texts = [t for s in tr.sections for t in row_texts(s)]
            g = _guard.run(question, tr.final, tr.fetched, texts, reading=reading, lex=self.lex,
                           state_period=state.get("period_key"))
            tr.guard = dict(g.to_dict(), **{k: v for k, v in tr.guard.items() if k == "byte_tokens_removed"})
            if g.replaced:
                tr.replaced, tr.shown = True, g.replacement
            else:
                rendered = _render.render(str(tr.final.get("answer") or ""), tr.fetched, g.literal_spans)
                tr.shown = rendered.text + (("\n\n" + g.appended) if g.appended else "")
                tr.spoken = [c.spoken for c in rendered.chips if c.spoken]
                tr.guard["chips"] = [{"raw": c.raw, "status": c.status} for c in rendered.chips]
        tr.wall_s = round(time.perf_counter() - t_start, 3)
        return tr


class Conversation:
    """
    One operator on one screen, from open to close (section 11). It has an id, which stands at the
    head of every prompt as a nonce, and nothing of it is ever sent in another conversation.
    """

    def __init__(self, client, policy: ModelPolicy, toolbox_for: Callable[[str, str], Toolbox],
                 conversation_id: Optional[str] = None, enabled: Optional[Callable[[], bool]] = None,
                 lex: Optional[_lexicon.Lexicon] = None, capabilities=None):
        self.client = client
        self.policy = policy
        self.toolbox_for = toolbox_for                 # (persona, screen) -> the tools of that screen
        self.id = conversation_id or uuid.uuid4().hex[:12]
        self.enabled = enabled or _default_enabled
        # The tenant's modules: "sales" brings Anna, her vocabulary and her tools. None = the base module only.
        self.capabilities = tuple(capabilities or ())
        self.lex = lex or _lexicon.for_capabilities(self.capabilities)
        self.current: Optional[str] = None
        self.questions: List[str] = []                 # the operator's questions: the only history
        self.turns: List[SlotTurn] = []
        self._carried = False

    def carry(self, questions: List[str], current: Optional[str]) -> None:
        """
        Place earlier questions without asking them again: a conversation carries only the
        operator's questions, so they can be put back as they were (the eval's follow-up probes).
        """
        self.questions = [str(q) for q in questions]
        self.current = current
        self._carried = bool(self.questions)

    def _giulia_decides(self, question: str) -> Dict[str, str]:
        """The code found nothing: one short generation, JSON, a closed list. A failure stays with Giulia."""
        if not self.enabled():
            return {"to": _personas.GIULIA, "reason": "AI disattivata"}
        try:
            r = self.client.chat(self.policy.model,
                                 [{"role": "system", "content": _prompt.route_prompt(self.id, self.capabilities)},
                                  {"role": "user", "content": question}],
                                 think=self.policy.think, keep_alive=self.policy.keep_alive,
                                 options={"temperature": 0, "num_ctx": self.policy.num_ctx, "num_predict": 120},
                                 format=_prompt.route_schema(self.capabilities))
            d = json.loads(r.content)
            if isinstance(d, dict) and d.get("to") in (_personas.GIULIA, *_personas.colleagues(self.capabilities)):
                return {"to": d["to"], "reason": str(d.get("reason") or "")}
        except (AgentUnavailable, AgentTimeout, json.JSONDecodeError, TypeError):
            pass
        return {"to": _personas.GIULIA, "reason": "decisione non leggibile: resta a Giulia"}

    def _run(self, persona: str, question: str, screen: str, state: Dict[str, Any], route: _personas.Route) -> SlotTurn:
        loop = PersonaLoop(self.client, self.policy, persona, self.toolbox_for(persona, screen),
                           enabled=self.enabled, lex=self.lex)
        return loop.run(question, dict(state, screen=screen, introduce=route.introduce), self.id,
                        previous=self.questions, route=route.to_dict())

    def ask(self, question: str, screen: str, state: Dict[str, Any]) -> SlotTurn:
        reading = self.lex.read(question)
        route = _personas.route(reading, screen, current=self.current,
                                first=not self.turns and not self._carried, capabilities=self.capabilities)
        if route.ask_giulia:
            route = _personas.routed_by_giulia(self._giulia_decides(question), route, self.capabilities)
        turn = self._run(route.to, question, screen, state, route)
        if turn.handover_to in _personas.colleagues(self.capabilities) and turn.handover_to != route.to:
            # the persona itself asked to hand over (Giulia's tool): the line is hers, the answer his
            second = _personas.Route(to=turn.handover_to, from_=route.to, decided_by="giulia",
                                     reason=turn.handover_reason, handover=True,
                                     line=_personas.handover_line(turn.handover_to), introduce=True)
            turn = self._run(second.to, question, screen, state, second)
            route = second
        if route.handover and route.line:
            turn.shown = route.line + "\n\n" + turn.shown
        self.current = route.to
        self.questions.append(question)
        self.turns.append(turn)
        return turn
