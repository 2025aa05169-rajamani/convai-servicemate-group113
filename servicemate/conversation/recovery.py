"""Recovery ladder for failed validation (Task 2c). Owner: M2.

Entry point for the manager, after the parse LLM call:

    outcome = ladder.handle(messages, raw, customer_id, today, case_id=...)
    outcome.action  -> "proceed" | "clarify" | "refuse"
    outcome.reason  -> "ok" | "missing" (required slots unknown) | "rule" (business rule) | "unparseable"
    outcome.parsed  -> TurnParse or None;   outcome.message -> text for the user (clarify/refuse)

What happens depends on the kind of violation (see validators.py):
- model errors go up the ladder, in DEFAULT_ORDER = repair -> retry -> repair:
    rung "retry"   - send the errors back to the model (generation settings "recovery", max_retries
                     times). Only for format errors (bad JSON / schema): a missing_slots mismatch is
                     derivable from the slots, so it skips the LLM and goes straight to repair.
    rung "repair"  - deterministic fixes: extract JSON, fix literals/enums/dates, recompute missing_slots
    rung "clarify" - give up on the output and ask the user a clarifying question
  Repair runs first because it is free: on the GPU benchmark (v1, zero-shot) it alone took schema
  validity from 63.5% to 96.2% (qwen2.5-3B) and 0% to 94.2% (phi-3.5-mini), while a retry cost ~300-1100
  extra tokens per case. The final repair fixes a retry answer that is itself wrapped in ``` fences.
- user-fixable problems (past date, unknown appliance/visit) -> "clarify" with a specific question
- business-rule refusals (cancel < 24h, active visit exists, visit not active) -> "refuse"
- a valid parse with missing required slots -> "clarify" asking for exactly those slots

Every rung is logged (event=recovery: rung, success, codes, extra tokens) and every parse is logged
(event=validation: ok, codes), so validity %, recovery % and extra tokens come from the log.
Only codes are logged, never raw model text or user values (privacy).
"""
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .schema import (AGENT_INTENTS, INTENTS, REQUIRED_SLOTS, SLOT_NAMES, TIME_WINDOWS, TurnParse)
from .validators import (ASK_USER_CODES, FORMAT_CODES, MODEL_CODES, REFUSE_CODES, error_code, error_codes)
from servicemate.llm.gen_settings import gen_kwargs

DEFAULT_ORDER = ("repair", "retry", "repair")
MAX_RAW_ECHO_CHARS = 800          # cap on the bad output echoed back in the retry (token budget)


@dataclass
class RecoveryOutcome:
    action: str                               # proceed | clarify | refuse
    reason: str = "ok"                        # ok | missing | rule | unparseable
    parsed: TurnParse | None = None
    message: str | None = None                # user-facing text for clarify/refuse
    rung: str | None = None                   # None (valid first time) | retry | repair | clarify
    errors: list[str] = field(default_factory=list)   # violations still open at the end
    initial_codes: list[str] = field(default_factory=list)
    extra_tokens_in: int = 0
    extra_tokens_out: int = 0
    llm_calls: int = 0


class RecoveryLadder:
    """`validator` implements contracts.Validator; `llm` implements contracts.LLM."""

    def __init__(self, llm, validator, telemetry, *, max_retries: int = 1,
                 order: tuple[str, ...] = DEFAULT_ORDER):
        if set(order) - {"retry", "repair"}:
            raise ValueError(f"unknown rung in order: {order}")
        self.llm, self.validator, self.telemetry = llm, validator, telemetry
        self.max_retries, self.order = max_retries, order

    # ------------------------------------------------------------------ main entry
    def handle(self, messages: list[dict], raw: str, customer_id: str, today,
               *, case_id: str | None = None, **log_fields) -> RecoveryOutcome:
        """`log_fields` (e.g. prompt_version, session_id, turn) are added to every logged event."""
        self._log_fields = {"case_id": case_id, **log_fields}
        parsed, errors = self.validator.parse_and_check(raw, customer_id, today)
        out = RecoveryOutcome(action="proceed", parsed=parsed, errors=errors,
                              initial_codes=error_codes(errors))
        self.telemetry.log("validation", ok=not errors, codes=out.initial_codes,
                           format_ok=parsed is not None, **self._log_fields)

        if _has_model_errors(errors):
            last_raw = raw
            for rung in self.order:
                if rung == "retry":
                    for _ in range(self.max_retries):
                        if not _has_format_errors(errors):
                            break
                        last_raw, t_in, t_out = self._retry(messages, last_raw, errors, case_id, out)
                        parsed, errors = self.validator.parse_and_check(last_raw, customer_id, today)
                        if self._log_rung("retry", errors, out, parsed, t_in, t_out):
                            break
                else:
                    candidates = [last_raw] if last_raw == raw else [last_raw, raw]
                    for cand in candidates:
                        fixed = repair(cand, today)
                        if fixed is None:
                            continue
                        p2, e2 = self.validator.parse_and_check(fixed, customer_id, today)
                        if not _has_model_errors(e2):
                            parsed, errors = p2, e2
                            break
                    self._log_rung("repair", errors, out, parsed)
                if not _has_model_errors(errors):
                    break
            out.parsed, out.errors = parsed, errors
            if _has_model_errors(errors):
                out.rung, out.reason = "clarify", "unparseable"
                out.action, out.message = "clarify", generic_clarification(parsed)
                self.telemetry.log("recovery", rung="clarify", success=True, codes=error_codes(errors),
                                   tokens_in=0, tokens_out=0, **self._log_fields)
                return out

        return _route_valid(out)

    # ------------------------------------------------------------------ rungs
    def _retry(self, messages, bad_raw, errors, case_id, out: RecoveryOutcome) -> tuple[str, int, int]:
        echo = (bad_raw or "")[:MAX_RAW_ECHO_CHARS]
        feedback = ("Your previous output was rejected by the validator:\n- "
                    + "\n- ".join(str(e) for e in errors if error_code(e) in MODEL_CODES)
                    + "\nReturn ONLY the corrected JSON object, with no other text.")
        msgs = messages + [{"role": "assistant", "content": echo}, {"role": "user", "content": feedback}]
        res = self.llm.chat(msgs, case_id=case_id, **gen_kwargs("recovery"))
        out.extra_tokens_in += res.tokens_in
        out.extra_tokens_out += res.tokens_out
        out.llm_calls += 1
        return res.text, res.tokens_in, res.tokens_out

    def _log_rung(self, rung, errors, out: RecoveryOutcome, parsed, t_in: int = 0, t_out: int = 0) -> bool:
        ok = not _has_model_errors(errors)
        if ok and out.rung is None:
            out.rung = rung
        self.telemetry.log("recovery", rung=rung, success=ok, codes=error_codes(errors),
                           format_ok=parsed is not None, tokens_in=t_in, tokens_out=t_out, **self._log_fields)
        return ok


def _has_model_errors(errors: list[str]) -> bool:
    return any(error_code(e) in MODEL_CODES for e in errors)


def _has_format_errors(errors: list[str]) -> bool:
    return any(error_code(e) in FORMAT_CODES for e in errors)


def _route_valid(out: RecoveryOutcome) -> RecoveryOutcome:
    """The parse is well-formed; decide proceed / clarify / refuse from business violations."""
    by_code = {error_code(e): e for e in out.errors}
    refuse = [by_code[c] for c in by_code if c in REFUSE_CODES]
    ask = [by_code[c] for c in by_code if c in ASK_USER_CODES]
    if refuse:
        out.action, out.reason = "refuse", "rule"
        out.message = " ".join(_violation_message(e) for e in refuse)
    elif ask:
        out.action, out.reason = "clarify", "rule"
        out.message = " ".join(_violation_message(e) for e in ask)
    elif out.parsed is not None and out.parsed.required_missing():
        out.action, out.reason = "clarify", "missing"
        out.message = ask_for_missing(out.parsed.intent, out.parsed.required_missing())
    else:
        out.action, out.reason = "proceed", "ok"
    return out


# ------------------------------------------------------------------ user-facing wording
_INTENT_PHRASE = {
    "check_warranty": "check the warranty", "book_visit": "book the visit",
    "cancel_visit": "cancel the visit", "reschedule": "reschedule the visit",
    "visit_status": "check the visit status",
}
_SLOT_PHRASE = {
    "appliance_id": "which appliance it is (for example, your washer or fridge)",
    "date": "the day you would like",
    "time_window": "a time window (morning, afternoon or evening)",
    "visit_id": "the visit ID from your booking confirmation",
    "issue": "a short description of the problem",
}


def ask_for_missing(intent: str, missing: list[str]) -> str:
    items = [_SLOT_PHRASE[s] for s in missing if s in _SLOT_PHRASE]
    if not items:
        return "Could you give me a few more details?"
    listed = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    return f"To {_INTENT_PHRASE.get(intent, 'help you')}, I still need {listed}."


def generic_clarification(parsed: TurnParse | None) -> str:
    if parsed is not None and parsed.intent in REQUIRED_SLOTS:
        missing = parsed.required_missing()
        if missing:
            return ask_for_missing(parsed.intent, missing)
    return ("Sorry, I didn't quite get that. I can check a warranty, book, reschedule or cancel a "
            "technician visit, or tell you a visit's status. What would you like to do, and for which appliance?")


def _violation_message(err: str) -> str:
    code = error_code(err)
    d = getattr(err, "data", {}) or {}
    if code == "DATE_PAST":
        return "That date has already passed. Which upcoming day would suit you?"
    if code == "DATE_TOO_FAR":
        until = f" (until {d['last']})" if d.get("last") else ""
        return f"I can only book up to 30 days ahead{until}. Which day in that range works for you?"
    if code == "APPLIANCE_NOT_FOUND":
        return "I couldn't find that appliance on your account. Which appliance is it?"
    if code == "VISIT_NOT_FOUND":
        return "I couldn't find that visit on your account. Could you check the visit ID?"
    if code == "CANCEL_TOO_LATE":
        return ("That visit is less than 24 hours away, so it can no longer be cancelled or "
                "rescheduled here. Please call the service desk if it is urgent.")
    if code == "ACTIVE_VISIT_EXISTS":
        when = f" on {d['date']}" if d.get("date") else ""
        vid = f" ({d['visit_id']})" if d.get("visit_id") else ""
        return f"This appliance already has a visit booked{vid}{when}. Would you like to reschedule it instead?"
    if code == "VISIT_NOT_ACTIVE":
        status = d.get("status") or "not active"
        return f"That visit is already {status}, so there is nothing to change."
    return "Could you give me a few more details?"


# ------------------------------------------------------------------ deterministic repair
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_EMPTY = {"", "null", "none", "n/a", "na", "unknown", "not provided", "not specified", "?"}
_INTENT_SYNONYMS = {
    "book": "book_visit", "booking": "book_visit", "book_appointment": "book_visit",
    "schedule_visit": "book_visit", "schedule": "book_visit",
    "cancel": "cancel_visit", "cancellation": "cancel_visit", "cancel_booking": "cancel_visit",
    "reschedule_visit": "reschedule", "rebook": "reschedule", "change_visit": "reschedule",
    "warranty": "check_warranty", "warranty_check": "check_warranty", "check_warranty_status": "check_warranty",
    "status": "visit_status", "check_status": "visit_status", "check_visit_status": "visit_status",
    "yes": "confirm_yes", "confirm": "confirm_yes", "confirmation": "confirm_yes",
    "no": "confirm_no", "deny": "confirm_no", "decline": "confirm_no",
    "oos": "out_of_scope", "off_topic": "out_of_scope", "unsupported": "out_of_scope",
    "greeting": "chitchat", "small_talk": "chitchat", "smalltalk": "chitchat",
    "forget_memory": "forget", "delete_memory": "forget",
    "remember": "memory_update", "save_preference": "memory_update", "update_memory": "memory_update",
    "what_do_you_remember": "memory_query", "recall": "memory_query",
}
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
# Bare enum values ({"intent": book_visit}): qwen2.5-3B with prompt v1 wrote these in 17/52 cases.
# Only known schema values are quoted, so free text that happens to contain a comma is never touched.
_ENUM_WORDS = sorted(set(INTENTS) | set(TIME_WINDOWS) | {"preference", "event", "profile"}, key=len, reverse=True)
_BARE_ENUM = re.compile(r'(?<=[:\[,])(\s*)(' + "|".join(_ENUM_WORDS) + r')(?=\s*[,}\]])')


def repair(raw: str, today) -> str | None:
    """Best-effort deterministic fix of a model output. Returns JSON text, or None if hopeless.
    Never invents a value: anything it cannot normalise becomes null (and so a missing slot)."""
    obj = _extract_json(raw or "")
    if not isinstance(obj, dict):
        return None
    d = today.date() if isinstance(today, datetime) else today

    intent = _norm_intent(obj.get("intent"))
    if intent is None:
        return None

    raw_slots = obj.get("slots")
    slots_in: dict = dict(raw_slots) if isinstance(raw_slots, dict) else {}
    for name in SLOT_NAMES:                    # model sometimes flattens slots to the top level
        if name in obj and name not in slots_in:
            slots_in[name] = obj[name]
    slots = {name: _blank_to_none(slots_in.get(name)) for name in SLOT_NAMES}
    for name in ("appliance_id", "visit_id", "issue"):
        if slots[name] is not None:
            slots[name] = str(slots[name]).strip()[:300] or None
    slots["time_window"] = _norm_window(slots["time_window"])
    slots["date"] = _norm_date(slots["date"], d)

    filled = {k for k, v in slots.items() if v is not None}
    missing = [m for m in _as_list(obj.get("missing_slots")) if m in SLOT_NAMES and m not in filled]
    for req in REQUIRED_SLOTS.get(intent, ()):
        if req not in filled and req not in missing:
            missing.append(req)

    secondary = [i for i in (_norm_intent(x) for x in _as_list(obj.get("secondary_intents")))
                 if i and i != intent]
    mems = []
    for m in _as_list(obj.get("memory_candidates")):
        if isinstance(m, dict) and _blank_to_none(m.get("key")) and _blank_to_none(m.get("value")):
            cat = str(m.get("category", "preference")).lower()
            mems.append({"key": str(m["key"])[:40], "value": str(m["value"])[:120],
                         "category": cat if cat in ("preference", "event", "profile") else "preference"})

    needs = obj.get("needs_agent")
    if isinstance(needs, str):
        needs = needs.strip().lower() in ("true", "yes", "1")
    if not isinstance(needs, bool):
        needs = intent in AGENT_INTENTS

    return json.dumps({"intent": intent, "slots": slots, "missing_slots": missing,
                       "secondary_intents": list(dict.fromkeys(secondary)),
                       "memory_candidates": mems, "needs_agent": needs})


def _extract_json(raw: str):
    m = _FENCE.search(raw)
    text = m.group(1) if m else raw
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    text = text[start:end + 1]
    for attempt in (text, _loosen(text)):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            continue
    return None


def _loosen(text: str) -> str:
    text = _TRAILING_COMMA.sub(r"\1", text)
    text = re.sub(r"\bNone\b", "null", text)
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = _BARE_ENUM.sub(r'\1"\2"', text)
    if '"' not in text:                      # Python-dict style output
        text = text.replace("'", '"')
    return text


def _as_list(v) -> list:
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def _blank_to_none(v):
    if v is None:
        return None
    if isinstance(v, str) and v.strip().lower() in _EMPTY:
        return None
    return v


def _norm_intent(v) -> str | None:
    if not isinstance(v, str):
        return None
    k = re.sub(r"[\s\-]+", "_", v.strip().lower())
    if k in INTENTS:
        return k
    return _INTENT_SYNONYMS.get(k)


def _norm_window(v) -> str | None:
    if not isinstance(v, str):
        return None
    t = v.strip().lower()
    if t in TIME_WINDOWS:
        return t
    if "morn" in t or re.search(r"\bam\b", t):
        return "morning"
    if "after" in t or "noon" in t or re.search(r"\bpm\b", t):
        return "afternoon"
    if "even" in t or "night" in t:
        return "evening"
    return None


def _norm_date(v, today: date) -> str | None:
    """ISO-ish and relative dates -> YYYY-MM-DD; ambiguous forms (07/12/2026) -> None."""
    if not isinstance(v, str):
        return None
    t = v.strip().lower()
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[t ].*)?", t)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        except ValueError:
            return None
    if t == "today":
        return today.isoformat()
    if t == "tomorrow":
        return (today + timedelta(days=1)).isoformat()
    if t in ("day after tomorrow", "the day after tomorrow"):
        return (today + timedelta(days=2)).isoformat()
    m = re.fullmatch(r"(?:(this|next|coming|on)\s+)?(" + "|".join(_WEEKDAYS) + r")", t)
    if m:
        # Next occurrence, never today. "next Friday" is ambiguous in English; we take the nearest one.
        ahead = (_WEEKDAYS.index(m[2]) - today.weekday()) % 7 or 7
        return (today + timedelta(days=ahead)).isoformat()
    return None
