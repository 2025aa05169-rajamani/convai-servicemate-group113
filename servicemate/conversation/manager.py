"""Conversation manager: the single entry point for UI and eval harness. Owner: M1 (lead), all review.

It only wires components together through the interfaces in servicemate/contracts.py. Where another
member's component is still a stub (NotImplementedError), a small built-in fallback keeps the pipeline
running; each fallback is marked with the TODO of the member who replaces it.

Key safety rules enforced here (not in the prompt):
  * a change (book / cancel / reschedule) is executed only when the customer's NEXT message is an explicit
    yes (deterministic regex, not the LLM) and a pending action with a valid token exists;
  * replies about changes are built from tool results (`done_text`), never from free LLM text;
  * any other free-text reply goes through the verifier; a failed or unavailable tool is reported honestly.
"""
import json
import re
import time
from dataclasses import asdict, is_dataclass
from datetime import timedelta
from types import SimpleNamespace

from servicemate import config
from servicemate.agent.common import simple_build
from servicemate.contracts import ToolResult
from servicemate.conversation.multi_ask import (CONDITIONAL_RE, READ_INTENTS, WRITE_INTENTS as CHANGE_INTENTS,
                                                date_in, requests_in, window_in)
from servicemate.conversation.recovery import RecoveryLadder, RecoveryOutcome
from servicemate.conversation.schema import AGENT_INTENTS, REQUIRED_SLOTS, TIME_WINDOWS, MemoryCandidate, TurnParse
from servicemate.conversation.validators import APPLIANCE_SYNONYMS, TurnValidator, error_code
from servicemate.llm.gen_settings import gen_kwargs
from servicemate.prompts import PARSE_PROMPTS, customer_context, parse_system_prompt, reply_system_prompt
from servicemate.conversation.state import ConversationState, PendingAction, Stage
from servicemate.memory.long_term import keys_in_text, normalise, words
from servicemate.memory.short_term import SlidingWindow
from servicemate.tools.registry import TRANSIENT_CODES

# Required slots come from conversation/schema.py (M2), the single table shared with the validators.
SLOT_LABELS = {"appliance_id": "the appliance ID", "date": "your preferred date (YYYY-MM-DD)",
               "time_window": "a time window (morning, afternoon or evening)",
               "visit_id": "the visit ID (e.g. V-5001)"}

_APPLIANCE_ID_RE = re.compile(r"A-\d{3,}", re.I)
REFUSAL = ("I'm sorry, I can only help with appliance repair: warranty checks, booking, rescheduling or "
           "cancelling technician visits, and remembering your service preferences. Is there something like "
           "that I can help you with?")
GENERIC_ERROR = ("Sorry, something went wrong while handling that. Please try again, or ask me to check "
                 "your visit status.")

# A confirmation is a yes/no word followed only by politeness or by the action it confirms ("Yes, cancel
# it.", "No, don't save that."). Anything more ("Yes, but make it Tuesday", "Yes, book it for Friday")
# is not a plain yes: it is parsed as a new request, so a changed detail is never confirmed by accident.
_OBJ = r"(?:it|that|this|them|the (?:visit|booking|appointment|change|request))"
_VERB = (r"(?:confirm|book|cancel|reschedule|move|update|change|save|remember|store|note|keep|proceed|"
         r"go ahead|do it|go for it)")
_ACT = rf"{_VERB}(?:\s+{_OBJ})?"
_POLITE = r"(?:please|thanks|thank you|thanks a lot|that's (?:fine|ok|okay)|sounds good)"
_YES_TAIL = rf"(?:[\s,.!-]+(?:{_POLITE}|please\s+{_ACT}|{_ACT}))*[\s.!]*$"
_NO_TAIL = (rf"(?:[\s,.!-]+(?:{_POLITE}|leave it|forget it|(?:please\s+)?(?:don'?t|do not)\s+{_ACT}|"
            rf"{_VERB}\s+{_OBJ}))*[\s.!]*$")
YES_RE = re.compile(r"^\s*(?:yes|y|yeah|yep|yup|sure|ok|okay|confirm(?:ed)?|go ahead|proceed|do it|please do|"
                    r"sounds good)" + _YES_TAIL, re.I)
NO_RE = re.compile(r"^\s*(?:actually[\s,]+)?(?:no|n|nope|nah|don'?t|do not|stop|never ?mind)" + _NO_TAIL, re.I)
WRITE_INTENTS = {"book_visit", "cancel_visit", "reschedule"}   # turns that ask for a change to a booking
FORGET_RE = re.compile(r"\b(forget|delete|erase|remove)\b", re.I)   # code decides "forget", not the model
# "at my usual time", "same time as before": the customer points at their saved preferred_window.
# A time window the customer named ("morning", "evenings", "tonight", "3 pm"). The parse model fills
# time_window from memory or thin air (Colab MD-03: "tomorrow" came back as afternoon), so code checks it.
WINDOW_SAID_RE = re.compile(r"\b(?:morning|afternoon|evening|tonight|night)s?\b|\bnoon\b|\b\d{1,2}\s*[ap]\.?m\b", re.I)
NOTHING_PENDING = "There's nothing waiting for your confirmation right now."
USUAL_TIME_RE = re.compile(r"\b(?:usual|normal|regular|preferred)\s+(?:time|window|slot)\b|\bsame time\b|"
                           r"\bas (?:usual|always)\b", re.I)
# A day the customer named: any digit ("9 December", "the 14th", "2026-12-15"), a month, a weekday or a
# relative day. The parse model also fills date from thin air (Colab MD-01: "book a technician for my
# washer" came back with today's or tomorrow's date), so code checks it like time_window.
DATE_SAID_RE = re.compile(
    r"\d|\b(?:today|tonight|tomorrow|tmrw|day after|weekend|week|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:rs(?:day)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b",
    re.I)


# Validator codes (M2) -> the slot whose value was rejected: that value is not kept in the state.
# ACTIVE_VISIT_EXISTS is about the appliance: a refusal for an appliance the parse model guessed is
# dropped like the others (Colab MD-02 with prompt v1: "the machine" became the fridge, which has a visit).
_VIOLATION_SLOT = {"DATE_PAST": "date", "DATE_TOO_FAR": "date", "APPLIANCE_NOT_FOUND": "appliance_id",
                   "VISIT_NOT_FOUND": "visit_id", "CANCEL_TOO_LATE": "visit_id", "VISIT_NOT_ACTIVE": "visit_id",
                   "ACTIVE_VISIT_EXISTS": "appliance_id"}
# Intents a multi-ask message is never split from (a refusal, a memory question, a forget request).
_NOT_MULTI = {"out_of_scope", "memory_query", "forget", "confirm_yes", "confirm_no"}
# What each part of a multi-ask message is, for the agent's note ("handle only the warranty question now").
_PART = {"check_warranty": "the warranty question", "visit_status": "the visit status question",
         "book_visit": "the booking", "reschedule": "moving the visit", "cancel_visit": "the cancellation"}
_ONLY = " The message has more than one request; handle only {} now, the rest is handled separately."
# The pending tool -> the parse intent that restates it ("Okay, the morning then" after a booking proposal).
_PENDING_INTENT = {"book_visit": "book_visit", "reschedule_visit": "reschedule"}
# Proposal details kept with the pending action, so a restated request can be matched against it.
_PROPOSAL_KEYS = ("appliance_id", "visit_id", "date", "time_window", "confirm_text")

# A detail for the technician that the parse model left out (Colab RC-02: "my building's gate code is 4471").
ACCESS_CODE_RE = re.compile(r"\b(gate|door|building|entry|entrance|access|lift|alarm)\s+(?:code|pin)\b"
                            r"\D{0,20}?(\d{3,10})\b", re.I)
# Words a customer uses for a contact channel ("text me" -> sms).
_CHANNEL_WORDS = {"sms": {"sms", "text", "texts", "message", "messages"}, "phone": {"phone", "call", "ring"},
                  "call": {"phone", "call", "ring"}, "email": {"email", "mail"}, "whatsapp": {"whatsapp"}}


def said_memories(items, user_text: str) -> list:
    """The details to save (or forget) that the customer's latest message states. The parse model copies
    saved details into memory_candidates (Colab RC-02 offered to save sms and morning, already on file,
    for a gate code), so each one must appear in the message; a gate or door code it missed is added."""
    found, keep = words(user_text), []
    for c in items:
        key, value = normalise(c.key, c.value)
        if key == "preferred_window":
            ok = value in found or value + "s" in found
        elif key == "contact_channel":
            ok = bool(found & _CHANNEL_WORDS.get(value, {value}))
        else:                                                       # free text: most of its words are in the message
            content = {w for w in words(c.value) if len(w) >= 3 or w.isdigit()}
            ok = bool(content) and 2 * len(content & found) >= len(content)
        if ok:
            keep.append(c)
    m = ACCESS_CODE_RE.search(user_text)
    if m and not any(m.group(2) in c.value for c in keep):
        keep.append(MemoryCandidate(key="access_notes", value=f"{m.group(1).lower()} code {m.group(2)}",
                                    category="profile"))
    return keep


def classify_confirmation(text: str) -> str:
    """'yes' | 'no' | 'other' - deterministic, so a model can never confirm on the customer's behalf."""
    if YES_RE.match(text):
        return "yes"
    if NO_RE.match(text):
        return "no"
    return "other"


def _as_dict(obj) -> dict:
    if obj is None:
        return {}
    if is_dataclass(obj):
        return asdict(obj)
    return obj if isinstance(obj, dict) else {}


class _SafeBudget:
    """Wraps the PromptBudget (M3). Falls back to plain assembly until M3's BudgetManager exists."""

    def __init__(self, budget):
        self.budget, self.last_report = budget, None
        self.enabled = True                              # False => plain assembly, no token-budget restriction

    def build_prompt(self, parts: dict):
        if not self.enabled:
            return simple_build(parts), None
        try:
            msgs, report = self.budget.build_prompt(parts)
        except (NotImplementedError, AttributeError):   # no budget manager given (e.g. unit tests with fakes)
            return simple_build(parts), None
        self.last_report = report
        return msgs, report


class ConversationManager:
    def __init__(self, llm, repo, registry, agent, memory, budget, verifier, telemetry, prompts,
                 validator=None, baseline=None, use_baseline: bool = False, now_fn=None, short_term=None):
        self.llm, self.repo, self.registry, self.agent = llm, repo, registry, agent
        self.memory, self.verifier, self.telemetry, self.prompts = memory, verifier, telemetry, prompts
        self.baseline, self.use_baseline = baseline, use_baseline
        # M2: validators (format + business rules) and the recovery ladder (Task 2c). The default
        # validator reads M1's repo, so the parse step always runs through the same checks.
        self.validator = validator or TurnValidator(repo)
        self.ladder = RecoveryLadder(llm, self.validator, telemetry)
        self.now_fn = now_fn or getattr(registry, "now_fn", config.now)    # one clock for tools and manager
        self.pb = _SafeBudget(budget)

        self.use_improvements = True                  # True: tuned prompt (system_v2) + budget manager
        self.last_error = ""                          # last swallowed LLM error (for UI/CLI diagnostics)
        self.last_outcome: RecoveryOutcome | None = None   # recovery ladder decision for the last parse (M2)
        self._history: dict[str, list[dict]] = {}     # TODO[M3]: replace with ShortTermMemory strategies

        self.short_term = short_term or SlidingWindow(k=6)    # Task 4b: SlidingWindow or RollingSummary

        self._turn_results: list[ToolResult] = []

    # ================================================================== entry point
    def handle_turn(self, customer_id: str, session_id: str, user_text: str, case_id: str | None = None) -> dict:
        """Returns {"reply", "budget_report", "state", "route", "tool_results"}."""
        t0 = time.perf_counter()
        now = self.now_fn()
        state = ConversationState.load(self.repo, customer_id, session_id, now)
        state.turn_no += 1
        self.registry.log_ctx = {"session_id": session_id, "turn": state.turn_no, "case_id": case_id}
        self.pb.last_report, self._turn_results = None, []
        try:
            reply, route = self._route(state, user_text, now)
        except NotImplementedError:
            reply, route = "Sorry - that part of ServiceMate isn't available yet, so I haven't done anything.", \
                           "not_implemented"
        except Exception as e:  # noqa: BLE001 - never pretend success
            self.telemetry.log("turn_error", session_id=session_id, turn=state.turn_no, error=type(e).__name__)
            reply, route = GENERIC_ERROR, "error"

        report = _as_dict(self.pb.last_report)
        if any(c.get("part") == "user" for c in report.get("cuts", [])):
            reply = "Your message was very long, so I only read the first part. " + reply
        state.add_turn(user_text, reply)
        state.last_tool_results = [asdict(r) for r in self._turn_results][-3:]
        state.save(self.repo, now)
        if report:
            self.telemetry.log("budget", session_id=session_id, turn=state.turn_no, case_id=case_id, **report)
        self.telemetry.log("turn", session_id=session_id, turn=state.turn_no, case_id=case_id, route=route,
                           intent=state.intent, stage=state.stage.value,
                           latency_ms=int((time.perf_counter() - t0) * 1000),
                           customer_pseudo=self.telemetry.pseudonym(customer_id)
                           if hasattr(self.telemetry, "pseudonym") else None)
        return {"reply": reply, "budget_report": report, "state": state.model_dump(mode="json"),
                "route": route, "tool_results": [asdict(r) for r in self._turn_results]}

    # ================================================================== routing
    def _route(self, state: ConversationState, user_text: str, now) -> tuple[str, str]:
        prefix = ""
        decision = classify_confirmation(user_text)
        pending_open = state.stage == Stage.AWAITING_CONFIRM and state.pending_action is not None
        if pending_open:
            if decision == "yes":
                return self._execute_pending(state, now, user_text), "confirm_yes"
            if decision == "no":
                self._withdraw(state, clear_slots=True)
                return "Okay - I haven't made any change. Is there anything else I can help with?", "confirm_no"
        elif decision in ("yes", "no"):
            return self._nothing_pending(state), "no_pending"
        memory = self._retrieve_memory(state.customer_id, user_text)
        history = self.short_term.build(state)
        parsed = self._parse(state, user_text, history, memory, now)
        outcome = self.last_outcome
        if pending_open:
            if parsed is not None and self._restates_pending(state, parsed, user_text):
                return "Okay - " + state.pending_action.args["confirm_text"], "confirm_repeat"
            self._withdraw(state, clear_slots=False)     # customer moved on: drop the pending change
            prefix = "I've dropped the pending request - nothing was changed. "
        if parsed is None:
            msg = outcome.message if outcome and outcome.message else "Sorry, I didn't quite get that. " \
                                                                       "Could you rephrase it?"
            return prefix + msg, "parse_failed"
        assert outcome is not None                                  # a parse always comes with its outcome
        state.intent = parsed.intent
        said = self._said_slots(state, parsed.slots.model_dump(), user_text)
        rule_stands = not self._only_unsaid_violations(parsed.slots.model_dump(), said, outcome)
        if outcome.action == "refuse" and rule_stands:              # business rule (e.g. cancel < 24h)
            return prefix + (outcome.message or ""), "refuse_rule"
        rejected = {_VIOLATION_SLOT.get(error_code(e)) for e in outcome.errors} if rule_stands else set()
        for k, v in said.items():
            if v and k not in rejected:
                state.slots[k] = v                                  # known details are never asked twice
        if outcome.reason == "rule" and rule_stands:                # e.g. past date, unknown visit id
            for k in rejected - {None}:
                state.slots.pop(k, None)
            state.move_to(Stage.COLLECTING)
            return prefix + (outcome.message or ""), "clarify"
        asks = [] if parsed.intent in _NOT_MULTI or FORGET_RE.search(user_text) else requests_in(user_text)
        if asks:
            return prefix + self._multi_ask(state, parsed, asks, user_text, memory, history, now), "multi_ask"
        intent = parsed.intent
        if intent == "memory_update" and FORGET_RE.search(user_text):
            intent = "forget"                                       # model misread a forget request as a save
        elif intent == "forget" and not FORGET_RE.search(user_text):
            intent = "memory_query"     # Colab RC-08 (Phi): "What do you remember about me?" came back as forget

        if intent == "out_of_scope":
            return prefix + REFUSAL, "refuse"
        if intent in ("confirm_yes", "confirm_no"):
            return prefix + self._nothing_pending(state), "no_pending"
        if intent in ("memory_query", "memory_update", "forget"):
            return prefix + self._memory_turn(state, parsed, now, intent, user_text), "memory"
        if intent in ("faq", "chitchat"):
            return prefix + self._direct_answer(state, user_text, history, memory), "direct"
        if intent in AGENT_INTENTS:
            self._resolve_appliance(state)
            self._usual_time(state, intent, user_text)
            missing = [s for s in REQUIRED_SLOTS[intent] if not state.slots.get(s)]
            if missing:
                state.move_to(Stage.COLLECTING)
                return prefix + self._ask_for(state, intent, missing), "clarify"
            return prefix + self._run_agent(state, parsed, user_text, memory, history), "agent"
        return prefix + "Sorry, I can't help with that. I can check warranties and manage technician visits.", "fallback"

    # ================================================================== parse (M2 owns validation/recovery)
    def _parse_prompt(self, now) -> tuple[str, str]:
        """(system text, prompt version used): v1 when improvements are off, v2 when on (M2)."""
        version, fewshot = PARSE_PROMPTS["improved" if self.use_improvements else "baseline"]
        return parse_system_prompt(version, now, fewshot, override=self.prompts.get(f"system_{version}"))

    def _customer_context(self, customer_id: str) -> str:
        """The customer's appliances and visits, so the model can map "my washer" to its ID."""
        try:
            return customer_context(customer_id, self.repo.list_appliances(customer_id),
                                    self.repo.list_visits(customer_id))
        except AttributeError:                                      # minimal repos in some unit tests
            return ""

    def _parse(self, state, user_text, history, memory, now) -> TurnParse | None:
        """One parse call, then M2's validators and recovery ladder (retry -> repair -> clarify).

        Returns the parse (M4's eval harness records it); the ladder's full outcome, with the
        refuse/clarify decision and its message, is left in self.last_outcome for _route."""
        system, version = self._parse_prompt(now)
        context = self._customer_context(state.customer_id)
        parts = {"system": system, "tools": [], "memory": memory, "history": history, "scratchpad": [],
                 "state": self._summary(state) + ("\n" + context if context else ""), "user": user_text}
        messages = self.pb.build_prompt(parts)[0]
        self.last_error, self.last_outcome = "", None
        log = {"session_id": state.session_id, "turn": state.turn_no, "prompt_version": version}
        try:
            res = self.llm.chat(messages, **gen_kwargs("parse"))
            outcome = self.last_outcome = self.ladder.handle(messages, res.text, state.customer_id, now, **log)
        except Exception as e:  # noqa: BLE001 - a model failure must not end the conversation
            self.last_error = f"{type(e).__name__}: {e}"
            self.telemetry.log("parse_llm_error", session_id=state.session_id, error=self.last_error[:300])
            return None
        if outcome.parsed is None:
            self.last_error = "; ".join(str(e) for e in outcome.errors)[:300]
            self.telemetry.log("parse_failed", session_id=state.session_id, error=self.last_error[:120])
        return outcome.parsed

    # ================================================================== slot handling
    def _resolve_appliance(self, state):
        """'my washer' -> the customer's only washer; unknown values are dropped so we ask again."""
        val = state.slots.get("appliance_id")
        if not val or self.repo.get_appliance(state.customer_id, val):
            return
        same_type = [a for a in self.repo.list_appliances(state.customer_id) if a["type"].lower() == str(val).lower()]
        if len(same_type) == 1:
            state.slots["appliance_id"] = same_type[0]["appliance_id"]
        else:
            state.slots.pop("appliance_id", None)

    def _usual_time(self, state, intent: str, user_text: str):
        """'Book it at my usual time' -> the saved preferred_window. Only when the customer refers to it and
        no window was given; the change still goes through the confirmation question, which names the window."""
        if "time_window" not in REQUIRED_SLOTS[intent] or state.slots.get("time_window") \
                or not USUAL_TIME_RE.search(user_text):
            return
        try:
            rows = self.repo.list_memories(state.customer_id)
        except AttributeError:                                      # minimal repos in some unit tests
            return
        window = next((r["value"] for r in rows if r.get("key") == "preferred_window"
                       and r.get("category") != "event"), None)
        if window in TIME_WINDOWS:
            state.slots["time_window"] = window

    def _said_slots(self, state, slots: dict, user_text: str) -> dict:
        """Drop details the customer never gave (Colab MD-03 / MD-04), so they are asked, not guessed.

        date: kept only if the message names a day (a digit, month, weekday, "today", "tomorrow" ...).
        time_window: kept only if the message names a window (or a usual time, which _usual_time resolves).
        visit_id: kept if the message names it; otherwise only the customer's single booked visit (for the
        appliance mentioned, when there is one) is used - "my washer visit" is clear, "my visit" with two
        booked visits is not.
        appliance_id: kept if the message names it or its type, or the customer has one appliance (Colab MD-05:
        "Is it still under warranty?" came back as the washer of a customer with a washer and a fridge).
        A detail dropped here is not lost: one the customer gave earlier stays in the state."""
        slots = dict(slots)
        if slots.get("date") and not DATE_SAID_RE.search(user_text):
            slots["date"] = None
        if slots.get("time_window") and not (WINDOW_SAID_RE.search(user_text) or USUAL_TIME_RE.search(user_text)):
            slots["time_window"] = None
        if slots.get("appliance_id") and not self._appliance_said(state, str(slots["appliance_id"]), user_text):
            slots["appliance_id"] = None
        vid = slots.get("visit_id")
        if vid and str(vid).upper() not in user_text.upper():
            slots["visit_id"] = self._only_booked_visit(state, slots.get("appliance_id")
                                                        or state.slots.get("appliance_id"))
        return slots

    def _appliance_said(self, state, appliance_id: str, user_text: str) -> bool:
        """The customer named this appliance: its ID, or a type word ("my washing machine") that fits only it,
        or they own just one appliance. A value that is not one of their appliance IDs is left to the
        validators and _resolve_appliance."""
        if appliance_id.upper() in user_text.upper():
            return True
        try:
            app = self.repo.get_appliance(state.customer_id, appliance_id)
            owned = self.repo.list_appliances(state.customer_id)
        except AttributeError:                                      # minimal repos in some unit tests
            return True
        if app is None or len(owned) == 1:
            return True
        kind = (app.get("type") or "").lower()
        same_kind = [a for a in owned if (a.get("type") or "").lower() == kind]
        text = user_text.lower()
        return len(same_kind) == 1 and any(re.search(rf"\b{re.escape(w)}\b", text)
                                           for w in APPLIANCE_SYNONYMS.get(kind, (kind,)))

    def _restates_pending(self, state, parsed, user_text: str) -> bool:
        """The customer answered a proposal by restating it ("Okay, the morning then" after "evening isn't
        available ... morning?", Colab MS-05) instead of saying yes. Every detail they gave matches the
        proposal, and they gave a date or a window: keep it and ask again, rather than drop it."""
        p = state.pending_action
        if p is None or _PENDING_INTENT.get(p.tool) != parsed.intent or not p.args.get("confirm_text"):
            return False
        said = self._said_slots(state, parsed.slots.model_dump(), user_text)
        if not (said.get("date") or said.get("time_window")):
            return False
        return all(not said.get(k) or said[k] == p.args[k] for k in _PROPOSAL_KEYS[:-1] if p.args.get(k))

    @staticmethod
    def _only_unsaid_violations(raw: dict, said: dict, outcome) -> bool:
        """Every business-rule violation is about a detail the customer never gave (the parse model added a
        visit id to "Okay, the morning then", Colab MS-05), so it says nothing about the request. The tools
        check the same rules again on the details actually used."""
        if outcome.reason != "rule" or not outcome.errors:
            return False
        slots = [_VIOLATION_SLOT.get(error_code(e)) for e in outcome.errors]
        return all(k and raw.get(k) and said.get(k) != raw[k] for k in slots)

    def _booked_visits(self, customer_id: str) -> list[dict]:
        try:
            return [v for v in self.repo.list_visits(customer_id) if v.get("status") == "booked"]
        except AttributeError:                                      # minimal repos in some unit tests
            return []

    def _only_booked_visit(self, state, appliance_id) -> str | None:
        booked = self._booked_visits(state.customer_id)
        if appliance_id and _APPLIANCE_ID_RE.fullmatch(str(appliance_id)):
            booked = [v for v in booked if v["appliance_id"] == appliance_id]
        return booked[0]["visit_id"] if len(booked) == 1 else None

    def _nothing_pending(self, state) -> str:
        """A yes with nothing to confirm. Right after a change was made (a double "Yes.", FI-04) it repeats
        what was done, so the customer knows it went through once."""
        last = state.history[-1]["content"] if state.history and state.history[-1].get("role") == "assistant" else ""
        if last.startswith("Done - "):
            return "That's already done - " + last[len("Done - "):] + " Nothing else is waiting for your confirmation."
        return NOTHING_PENDING

    def _ask_for(self, state, intent: str, missing: list[str]) -> str:
        what = " and ".join(SLOT_LABELS[m] for m in missing)
        text = f"To go ahead I still need {what}."
        if "appliance_id" in missing:
            res = self.registry.call("get_customer_appliances", {}, customer_id=state.customer_id)
            self._turn_results.append(res)
            if res.ok:
                text += " Your registered appliances: " + "; ".join(
                    f"{a['appliance_id']} ({a['brand']} {a['type']})" for a in res.data["appliances"]) + "."
        if "visit_id" in missing and (booked := self._booked_visits(state.customer_id)):
            text += " Your booked visits: " + "; ".join(
                f"{v['visit_id']} ({v['appliance_id']}, {v['date']} {v['time_window']})" for v in booked) + "."
        return text

    # ================================================================== agent run
    def _run_agent(self, state, parsed, user_text, memory, history, note: str = "") -> str:
        intents = [parsed.intent] + [i for i in getattr(parsed, "secondary_intents", [])
                                     if i in AGENT_INTENTS and i != parsed.intent]
        if len(intents) > 1 and not note:                           # remember the rest of a multi-ask request
            state.slots["_followup"], state.slots["_followup_text"] = "+".join(intents[1:]), user_text
        agent = self.baseline if (self.use_baseline and self.baseline) else self.agent
        result = agent.run(state, SimpleNamespace(intent="+".join(intents)), self.pb, user_text=user_text,
                           history=history, memory=memory, state_summary=self._summary(state) + note)
        self._turn_results.extend(result.tool_results)

        if result.status == "awaiting_confirmation":
            tr = next(r for r in reversed(result.tool_results) if r.needs_confirmation)
            pend = self.repo.get_pending(tr.pending_token, state.customer_id)
            state.pending_action = PendingAction(tool=pend["tool"], token=tr.pending_token,
                                                 args={k: tr.data[k] for k in _PROPOSAL_KEYS if tr.data.get(k)},
                                                 expires_at=pend["expires_at"])
            state.move_to(Stage.AWAITING_CONFIRM)
            return self._not_as_asked(state, tr.data) + tr.data["confirm_text"]   # grounded text from the tool
        if result.status == "done":
            dup = next((r for r in result.tool_results if r.duplicate and r.data.get("done_text")), None)
            write = any(i in WRITE_INTENTS for i in intents)
            reply = dup.data["done_text"] if dup else self._verify(result.final_text, result.tool_results,
                                                                    write=write, memory=memory)
            state.move_to(Stage.COLLECTING if reply.rstrip().endswith("?") else Stage.IDLE)
            if state.stage == Stage.IDLE:
                self._clear_slots(state)
            return reply
        state.move_to(Stage.IDLE)                                   # failed / step limit: honest, nothing changed
        if result.status == "step_limit":
            return "I wasn't able to finish that - nothing was changed. Could you give me a bit more detail?"
        return result.final_text or "I'm sorry - I couldn't complete that. Nothing was changed."

    def _multi_ask(self, state, parsed, asks: list[str], user_text: str, memory, history, now) -> str:
        """Several requests in one message (multi_ask.requests_in), each run on its own with its own tools:
        lookups first, then at most one change proposal, then a preference to save with consent. The parse
        reported only one request in Colab MA-01..MA-04, so the agent did only that one."""
        if not state.slots.get("date") and (d := date_in(user_text, now.date())):
            state.slots["date"] = d                                 # "10 December", which the parse dropped
        if not state.slots.get("time_window") and (w := window_in(user_text)):
            state.slots["time_window"] = w
        self._resolve_appliance(state)
        if "reschedule" in asks and state.slots.get("visit_id") and not state.slots.get("appliance_id"):
            v = self.repo.get_visit(state.customer_id, state.slots["visit_id"])
            if v:                                                   # its type picks the technicians
                state.slots["appliance_id"] = v["appliance_id"]
        reads = [i for i in asks if i in READ_INTENTS]
        changes = [i for i in asks if i in CHANGE_INTENTS]
        later = bool(changes) or "memory_update" in asks
        base, replies = dict(state.slots), []
        for i in reads:
            state.slots, state.intent = dict(base), i
            missing = [s for s in REQUIRED_SLOTS[i] if not state.slots.get(s)]
            if missing:
                state.move_to(Stage.COLLECTING)
                replies.append(self._ask_for(state, i, missing))
                continue
            replies.append(self._run_agent(state, SimpleNamespace(intent=i, secondary_intents=[]), user_text,
                                           memory, history, note=_ONLY.format(_PART[i])))
        if later:
            state.slots = dict(base)
        if changes:
            change, state.intent = changes[0], changes[0]
            missing = [s for s in REQUIRED_SLOTS[change] if not state.slots.get(s)]
            if CONDITIONAL_RE.search(user_text) and self._out_of_warranty(state):
                state.move_to(Stage.COLLECTING)                     # "if it is (under warranty), book ..."
                replies.append("Since it isn't under warranty, I haven't proposed a visit (an out-of-warranty "
                               "visit has a fee). Would you still like me to book it?")
            elif missing:
                state.move_to(Stage.COLLECTING)
                replies.append(self._ask_for(state, change, missing))
            else:
                note = _ONLY.format(_PART[change]) if reads and len(changes) == 1 else ""
                replies.append(self._run_agent(state, SimpleNamespace(intent=change, secondary_intents=changes[1:]),
                                               user_text, memory, history, note=note))
        if "memory_update" in asks and said_memories(parsed.memory_candidates, user_text) \
                and state.pending_action is None:
            if not changes:
                self._clear_slots(state)                            # the lookups are answered
            replies.append(self._memory_turn(state, parsed, now, "memory_update", user_text))
        return " ".join(r for r in replies if r)

    def _out_of_warranty(self, state) -> bool:
        """This turn's warranty lookup for the appliance said it is not covered."""
        app = state.slots.get("appliance_id")
        return any(r.ok and "free_repair_eligible" in r.data and r.data.get("appliance_id") == app   # check_warranty
                   and r.data.get("in_warranty") is False for r in self._turn_results)

    @staticmethod
    def _not_as_asked(state, proposal: dict) -> str:
        """The agent proposed another date or window than the customer asked for (no free slot then). Say so
        before the question, so the change is not slipped in silently (Colab MS-05)."""
        want_date, want_window = state.slots.get("date"), state.slots.get("time_window")
        got_date, got_window = proposal.get("date"), proposal.get("time_window")
        if not got_date or ((not want_date or want_date == got_date) and (not want_window or want_window == got_window)):
            return ""
        asked = f"{want_date or got_date}" + (f" ({want_window})" if want_window else "")
        return f"{asked} isn't available. "

    # ================================================================== confirmed execution
    def _execute_pending(self, state, now, user_text: str) -> str:
        p = state.pending_action
        state.move_to(Stage.EXECUTING)
        if p.tool == "memory_save":
            for item in p.args.get("items", []):
                self.memory.upsert(state.customer_id, item["key"], item["value"],
                                   item.get("category", "preference"), consent=True)
            state.pending_action = None
            state.move_to(Stage.IDLE)
            return "Okay, I've saved that."
        res = self.registry.call(p.tool, {}, customer_id=state.customer_id, confirmed_token=p.token)
        self._turn_results.append(res)
        if res.error_code in TRANSIENT_CODES:        # outcome unknown: keep the pending action; retry is idempotent
            state.move_to(Stage.AWAITING_CONFIRM)
            return ("I couldn't complete that right now, and I can't be sure whether it went through. Reply "
                    "'yes' to try again (it will not create a duplicate) or 'no' to leave it.")
        state.pending_action = None
        state.move_to(Stage.IDLE)
        if not res.ok:
            return f"I couldn't complete that: {res.error} No further change was made."
        self._remember_visit(state, res)
        reply = res.data.get("done_text", "Done.")
        follow, follow_text = state.slots.pop("_followup", None), state.slots.pop("_followup_text", "")
        self._clear_slots(state)
        if follow and not res.duplicate:             # second part of a multi-ask request (e.g. cancel -> rebook)
            extra = self._run_agent(state, SimpleNamespace(intent=follow, secondary_intents=[]), follow_text,
                                    [], self.short_term.build(state),
                                    note=f" Already completed: {reply} Now handle only the remaining part.")
            reply += " " + extra
        return reply

    def _withdraw(self, state, clear_slots: bool):
        p = state.pending_action
        if p and p.tool != "memory_save":
            self.repo.set_pending_status(p.token, "withdrawn")
        if p and p.tool == "memory_save":                           # consent refused: keep no copy of the value
            for item in p.args.get("items", []):
                self._scrub(state, item["value"])
        state.pending_action = None
        state.move_to(Stage.IDLE)
        if clear_slots:
            self._clear_slots(state)

    @staticmethod
    def _clear_slots(state):
        state.slots = {k: v for k, v in state.slots.items() if k.startswith("_follow")}

    # ================================================================== memory (M3 owns the store)
    def _retrieve_memory(self, customer_id: str, query: str) -> list[dict]:
        try:
            return self.memory.retrieve(customer_id, query)
        except NotImplementedError:                                 # fake memory in some unit tests
            return []

    def _memory_turn(self, state, parsed, now, intent, user_text) -> str:
        cid = state.customer_id
        if intent == "memory_query":
            return self.memory.describe(cid)                        # straight from the store, no LLM guess
        items = said_memories(parsed.memory_candidates, user_text)
        if intent == "forget":
            named = keys_in_text(user_text)                         # "how I like to be contacted" -> contact_channel
            targets = [(k, "") for k in named] or [(c.key, c.value) for c in items]
            if not targets:
                return "Which saved detail would you like me to forget?"
            removed = []
            for key, value in targets:
                for row in self.memory.forget(cid, key, value) or []:
                    self._scrub(state, row["value"])
                    removed.append(row["key"].replace("_", " "))
            if not removed:
                return "I didn't have that saved, so there is nothing to forget."
            return "Done - I've forgotten your " + ", ".join(removed) + " everywhere I had stored it."
        if not items:                                               # memory_update: ask consent before saving
            return "What would you like me to remember?"
        state.pending_action = PendingAction(
            tool="memory_save", args={"items": [c.model_dump() for c in items]}, token=f"mem-{state.turn_no}",
            expires_at=(now + timedelta(minutes=15)).isoformat())
        state.move_to(Stage.AWAITING_CONFIRM)
        return "Shall I remember: " + "; ".join(f"{c.key} = {c.value}" for c in items) + "? (yes/no)"

    # ================================================================== replies
    def _direct_answer(self, state, user_text, history, memory) -> str:
        parts = {"system": reply_system_prompt(self.now_fn()),       # plain-text reply prompt, never JSON
                 "tools": [], "state": self._summary(state), "memory": memory, "history": history, "scratchpad": [], "user": user_text}
        res = self.llm.chat(self.pb.build_prompt(parts)[0], **gen_kwargs("reply"))
        return self._verify(res.text, [], memory=memory)

    def _verify(self, reply: str, tool_results: list[ToolResult], *, write: bool = True, memory=None) -> str:
        """Grounding check (M4's verifier). With improvements off it still runs and logs (enforced=False),
        so the false-success rate can be compared on/off, but the raw reply is returned.
        write=False for a turn that only asked a question, so a blocked reply doesn't talk about changes."""
        ctx = {k: v for k, v in (getattr(self.registry, "log_ctx", None) or {}).items() if v is not None}
        ok, safe = self.verifier.check_reply(reply, tool_results, enforced=self.use_improvements, write=write,
                                             memory=memory if isinstance(memory, list) else None, **ctx)
        return reply if ok or not self.use_improvements else safe

    @staticmethod
    def _summary(state) -> str:
        known = {k: v for k, v in state.slots.items() if not k.startswith("_") and v}
        pend = f"; pending={state.pending_action.tool}" if state.pending_action else ""
        return f"stage={state.stage.value}; intent={state.intent}; known_details={json.dumps(known)}{pend}"

    # ================================================================== memory helpers (M3)
    def _remember_visit(self, state, res):
        d = res.data
        if hasattr(self.memory, "remember_event") and d.get("visit_id") and not res.duplicate:
            text = f"{d['visit_id']} {d.get('status', '')} for {d.get('appliance_id', '')}"
            if d.get("date"):
                text += f" on {d['date']} ({d.get('time_window', '')})"
            self.memory.remember_event(state.customer_id, "visit_" + d["visit_id"], text.strip(), state.session_id)

    def _scrub(self, state, value: str):
        state.scrub(value)
        if hasattr(self.memory, "scrub"):
            self.memory.scrub(state.customer_id, value)
