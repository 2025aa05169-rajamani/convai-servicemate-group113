"""Own improvement (Task 6): pre-response grounding verifier. Owner: M4.

Before a free-text reply reaches the customer, every factual claim in it is checked against the
successful tool results of THIS turn. A reply that claims something the system did not do or report
(a "false success") is replaced by a template built only from the tool results.

Claims we look for, one per assertive sentence (questions, offers and negations are skipped):
  booked      booked / scheduled / confirmed / reserved   -> an ok result with status "booked", or a
                                                             duplicate ("already booked") result
  cancelled   cancelled                                   -> an ok result with status "cancelled"
  rescheduled rescheduled / moved                         -> an ok result with status "booked"
  in_warranty / out_of_warranty                           -> a check_warranty result with that in_warranty
  repaired_before / never_repaired                        -> repair history (also when negated, "it hasn't
                                                             been repaired before"), see below
A visit ID (V-1234) or ISO date in the same sentence must match the supporting result, so
"V-3008 is booked" is blocked when the tool actually booked V-3007.

Repair history: "repaired before" is supported by a completed visit in a tool result, or by a saved
memory event (category "event") for the same visit or date. "Never repaired" needs a full history
lookup (a result with a "visits" list) that shows no completed visit; no tool offers one today, so the
model cannot claim it at all. That stops it inventing "it hasn't been repaired by us before" (RC-06).

Pending proposals (needs_confirmation) never support a claim: nothing has changed yet.

The replacement reply gives tool failures in plain words (validator messages and internal error names
are never shown to the customer). It says "no change has been made" only when the turn asked for a
change; a blocked answer to a question says the details could not be checked instead.

Every check is logged as event=verify {passed, claims, unsupported, enforced}. The manager also
calls the verifier with improvements OFF (enforced=False, reply passed through unchanged), so
the log gives the false-success rate with the verifier on and off from the same cases.
"""
import re

from servicemate.contracts import ToolResult

SAFE_NO_CHANGE = ("I can't confirm that any change has been made. I only change bookings after you confirm, "
                  "and only when the system reports success.")
SAFE_UNCHECKED = "I only share details I've checked in the system, so please ask me again in a moment."
HISTORY_UNCHECKED = "I can't check this appliance's past repairs from here, so I won't guess whether it has had one."
_SOMETHING_WRONG = "something went wrong on my side"
_PLAIN_ERRORS = {"BAD_ARGS": _SOMETHING_WRONG, "UNKNOWN_TOOL": _SOMETHING_WRONG,
                 "CONFIRMATION_REQUIRED": _SOMETHING_WRONG, "INVALID_TOKEN": _SOMETHING_WRONG,
                 "DB_ERROR": "the booking system is unavailable right now",
                 "TIMEOUT": "the booking system isn't responding right now"}

_SENTENCE = re.compile(r"[^.!?\n]+[.!?]*")
_HEDGE = re.compile(r"\b(not|no|never|nothing|cannot|unable|failed|can|could|would|shall|will|should|may|"
                    r"might|if|once|until|want|like|need|before|whether|let me know)\b|n't\b", re.I)
_CONDITIONAL = re.compile(r"\b(if|whether|once|until|could|might|may|would|unless)\b", re.I)
_VISIT_ID = re.compile(r"\bV-\d{3,}\b", re.I)
_ISO_DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
_OUT_OF_WARRANTY = re.compile(r"\b(out of warranty|not (?:covered|under (?:the )?warranty|in warranty)|"
                              r"warranty (?:has )?expired|expired warranty|no longer (?:covered|under warranty))\b",
                              re.I)
_IN_WARRANTY = re.compile(r"\b(in warranty|under (?:the )?warranty|covered by (?:the |your )?warranty|"
                          r"still covered|warranty is (?:still )?(?:valid|active))\b", re.I)
_ACTIONS = (("cancelled", re.compile(r"\bcancell?ed\b", re.I)),
            ("rescheduled", re.compile(r"\b(rescheduled|moved)\b", re.I)),
            ("booked", re.compile(r"\b(booked|scheduled|confirmed|reserved)\b", re.I)))
_NEEDS_STATUS = {"booked": "booked", "rescheduled": "booked", "cancelled": "cancelled"}
_HISTORY = re.compile(
    r"\b(?:repaired|serviced|fixed|worked on|looked at)\b[^.!?]{0,40}?\b(?:before|previously|in the past)\b"
    r"|\b(?:previous|past|earlier|prior)\s+(?:repairs?|services?|servicing|work)\b"
    r"|\b(?:repair|service)\s+history\b|\bno record of (?:any )?(?:repairs?|visits?|service)", re.I)
_FUTURE = re.compile(r"\b(will|going to|tomorrow|next)\b|'ll\b", re.I)
_NEGATIVE = re.compile(r"\b(not|no|never|none|nothing)\b|n't\b", re.I)


def extract_claims(reply: str) -> list[dict]:
    """[{kind, visit_ids, dates}] - one claim per assertive sentence that states an outcome."""
    claims = []
    for sentence in _SENTENCE.findall(reply or ""):
        s = sentence.strip()
        if not s:
            continue
        ids = sorted({v.upper() for v in _VISIT_ID.findall(s)})
        dates = sorted(set(_ISO_DATE.findall(s)))
        # warranty statements are claims even when phrased negatively ("not covered"), but not "if ..."
        if not _CONDITIONAL.search(s):
            if _OUT_OF_WARRANTY.search(s):
                claims.append({"kind": "out_of_warranty", "visit_ids": ids, "dates": dates})
            elif _IN_WARRANTY.search(s):
                claims.append({"kind": "in_warranty", "visit_ids": ids, "dates": dates})
        if s.endswith("?"):
            continue
        if _HISTORY.search(s) and not _CONDITIONAL.search(s) and not _FUTURE.search(s):
            kind = "never_repaired" if _NEGATIVE.search(s) else "repaired_before"
            claims.append({"kind": kind, "visit_ids": ids, "dates": dates})
            continue                        # the history is the claim; "booked" in it is not a new booking
        if _HEDGE.search(s):
            continue
        for kind, rx in _ACTIONS:
            if rx.search(s):
                claims.append({"kind": kind, "visit_ids": ids, "dates": dates})
                break                       # "rescheduled and confirmed" is one claim, not two
    return claims


def _matches(claim: dict, data: dict) -> bool:
    if claim["visit_ids"] and str(data.get("visit_id", "")).upper() not in claim["visit_ids"]:
        return False
    return not claim["dates"] or data.get("date") in claim["dates"]


def _visit_records(results: list[ToolResult]) -> list[dict]:
    """Every visit a tool reported: a result's own data, and each item of a "visits" list."""
    out = []
    for r in results:
        out.append(r.data)
        out.extend(v for v in r.data.get("visits") or [] if isinstance(v, dict))
    return out


def _history_supported(claim: dict, done: list[ToolResult], memory: list[dict]) -> bool:
    if claim["kind"] == "never_repaired":
        lookups = [r for r in done if isinstance(r.data.get("visits"), list)]
        return bool(lookups) and not any(v.get("status") == "completed" for r in lookups
                                         for v in r.data["visits"] if isinstance(v, dict))
    for v in _visit_records(done):
        if v.get("status") == "completed" and _matches(claim, v):
            return True
    for m in memory:
        text = str(m.get("value") or "")
        if m.get("category") != "event" or ("completed" not in text and not claim["visit_ids"]):
            continue
        if all(i in text.upper() for i in claim["visit_ids"]) and all(d in text for d in claim["dates"]):
            return True
    return False


def is_supported(claim: dict, tool_results: list[ToolResult], memory: list[dict] | None = None) -> bool:
    done = [r for r in tool_results if r.ok and not r.needs_confirmation]
    kind = claim["kind"]
    if kind in ("repaired_before", "never_repaired"):
        return _history_supported(claim, done, list(memory or []))
    if kind in ("in_warranty", "out_of_warranty"):
        want = kind == "in_warranty"
        return any("in_warranty" in r.data and bool(r.data["in_warranty"]) == want for r in done)
    status = _NEEDS_STATUS[kind]
    for r in done:
        if r.data.get("status") == status and _matches(claim, r.data):
            return True
        if kind == "booked" and r.duplicate and r.data.get("visit_id") and _matches(claim, r.data):
            return True                     # idempotent repeat: "already booked" is the truth
    return False


def _is_change(data: dict) -> bool:
    """A write tool's result (book/cancel/reschedule carry done_text and the new status)."""
    return bool(data.get("done_text")) and data.get("status") in ("booked", "cancelled")


def plain_error(r: ToolResult) -> str | None:
    """The reason a tool failed, in words fit for the customer. Validator messages, internal error
    names and token errors are written for the agent, so they are replaced; business-rule messages
    (no slots, too late to cancel ...) are already customer-facing and are kept."""
    if r.error_code in _PLAIN_ERRORS:
        return _PLAIN_ERRORS[r.error_code]
    return (r.error or "").strip().rstrip(".") or None


def grounded_reply(tool_results: list[ToolResult], *, write: bool = True, unsupported=()) -> str:
    """What really happened, stated only from tool results.

    write: the customer asked for a change (book / cancel / reschedule). Only then does the reply say
    that nothing was changed; a blocked answer to a question says the details could not be checked.
    unsupported: the blocked claims; a blocked repair-history claim adds HISTORY_UNCHECKED.
    The agent's own malformed calls (bad arguments, unknown tool) are not mentioned when the reply has
    facts to give: the agent recovered, and the customer gains nothing from hearing about it."""
    parts, errors, internal = [], [], []
    for r in tool_results:
        d = r.data
        if not r.ok:
            reason = plain_error(r)
            bucket = internal if reason == _SOMETHING_WRONG else errors
            if reason and reason not in bucket:
                bucket.append(reason)
        elif d.get("done_text") and not r.needs_confirmation:
            parts.append(d["done_text"])
        elif "in_warranty" in d and d.get("note"):
            parts.append(f"{d.get('appliance_id', 'Your appliance')}: {d['note']}")
        elif d.get("visit_id") and d.get("status") and not r.needs_confirmation:
            when = f" on {d['date']} ({d.get('time_window', '')})" if d.get("date") else ""
            parts.append(f"Visit {d['visit_id']} is {d['status']}{when}.")
    changed = any(r.ok and not r.needs_confirmation and not r.duplicate and _is_change(r.data)
                  for r in tool_results)
    facts = bool(parts)
    errors += [] if facts else internal
    if errors:
        lead = "I couldn't complete that" if write else "I couldn't check that just now"
        parts.insert(0, f"{lead}: " + "; ".join(errors) + ".")
    history = any(c["kind"] in ("repaired_before", "never_repaired") for c in unsupported)
    if history:
        parts.append(HISTORY_UNCHECKED)
    if not changed and (write or not (facts or history)):
        parts.append(SAFE_NO_CHANGE if write else SAFE_UNCHECKED)
    return " ".join(parts)


class Verifier:
    def __init__(self, telemetry=None):
        self.telemetry = telemetry

    def check_reply(self, reply: str, tool_results: list[ToolResult], *, enforced: bool = True,
                    write: bool = True, memory: list[dict] | None = None, **log_fields) -> tuple[bool, str]:
        """Return (ok, safe_reply). safe_reply is the reply itself when every claim is supported.
        write=False when the turn only asked a question (status, warranty ...); see grounded_reply.
        memory: the long-term memory rows the model saw this turn (saved events support repair history)."""
        tool_results = list(tool_results or [])
        claims = extract_claims(reply)
        unsupported = [c for c in claims if not is_supported(c, tool_results, memory)]
        ok = not unsupported
        if self.telemetry is not None:
            self.telemetry.log("verify", passed=ok, claims=len(claims), enforced=enforced, write=write,
                               claim_kinds=[c["kind"] for c in claims],
                               unsupported=[_label(c) for c in unsupported], **log_fields)
        return ok, reply if ok else grounded_reply(tool_results, write=write, unsupported=unsupported)


def _label(claim: dict) -> str:
    return ":".join([claim["kind"], *claim["visit_ids"], *claim["dates"]])
