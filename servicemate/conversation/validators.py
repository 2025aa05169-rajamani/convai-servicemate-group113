"""Code-level checks on model output (Task 2c). Owner: M2.

Two layers:
1. `validate_format(raw)`: strict JSON + TurnParse schema. No cleanup here (no fence stripping,
   no key fixing): that is the repair rung in recovery.py, so "schema validity %" is honest.
2. `validate_business_rules(parsed, ...)`: rules that need today's date or the database.

Violations are `Violation` objects: plain strings ("CODE: detail", as the Validator contract in
contracts.py expects) that also carry `.code` and `.data` so recovery.py can pick the next step
and word the question to the user without parsing text.

The tools layer (M1) enforces the same business rules again at execution time. These checks run
earlier, at parse time, so the assistant asks or refuses before planning any tool calls.
"""
import json
import re
from datetime import date, datetime, time, timedelta
from typing import Protocol

from pydantic import ValidationError

from .schema import REQUIRED_SLOTS, TurnParse

BOOKING_HORIZON_DAYS = 30
CANCEL_MIN_HOURS = 24
WINDOW_START = {"morning": time(9), "afternoon": time(13), "evening": time(17)}
ACTIVE_VISIT_STATUSES = {"scheduled", "booked", "confirmed"}

# --- violation codes, grouped by what should happen next (used by recovery.py) -------------
# The model got it wrong: retry with feedback / deterministic repair.
FORMAT_CODES = {"JSON_INVALID", "NOT_OBJECT", "SCHEMA"}
CONSISTENCY_CODES = {"MISSING_SLOT_NOT_LISTED", "MISSING_SLOT_FILLED"}
MODEL_CODES = FORMAT_CODES | CONSISTENCY_CODES
# The user's request cannot be done as given: ask them for something else.
ASK_USER_CODES = {"DATE_PAST", "DATE_TOO_FAR", "APPLIANCE_NOT_FOUND", "VISIT_NOT_FOUND"}
# A business rule forbids it: refuse and explain.
REFUSE_CODES = {"CANCEL_TOO_LATE", "ACTIVE_VISIT_EXISTS", "VISIT_NOT_ACTIVE"}


class Violation(str):
    """A validation error: the string form is "CODE: detail"; `.code` and `.data` carry structure."""

    code: str
    data: dict

    def __new__(cls, code: str, detail: str, **data):
        obj = super().__new__(cls, f"{code}: {detail}")
        obj.code = code
        obj.data = data
        return obj


def error_code(err: str) -> str:
    return err.code if isinstance(err, Violation) else err.split(":", 1)[0].strip()


def error_codes(errors: list[str]) -> list[str]:
    return [error_code(e) for e in errors]


class RuleRepo(Protocol):
    """Read access the validators need; M1's db/repo.Repo satisfies it as is. Every lookup is scoped
    to the customer: an id that exists but belongs to someone else returns None, exactly like an
    unknown id (no data leak). Visit dicts carry visit_id, appliance_id, status, date (YYYY-MM-DD)
    and time_window; appliance dicts carry appliance_id and type."""

    def get_appliance(self, customer_id: str, appliance_id: str) -> dict | None: ...
    def list_appliances(self, customer_id: str) -> list[dict]: ...
    def get_visit(self, customer_id: str, visit_id: str) -> dict | None: ...
    def active_visit_for_appliance(self, customer_id: str, appliance_id: str) -> dict | None: ...


# "my washing machine" -> the customer's washer. Keys are the appliance types used in the DB.
APPLIANCE_SYNONYMS = {
    "washer": ("washer", "washing machine", "washing-machine", "laundry machine"),
    "fridge": ("fridge", "refrigerator", "freezer", "cold box"),
    "ac": ("ac", "a/c", "air conditioner", "air conditioning", "aircon"),
    "oven": ("oven", "stove", "cooker"),
    "dishwasher": ("dishwasher", "dish washer"),
}
_ID_LIKE = re.compile(r"^[A-Za-z]{1,3}-?\d+$")


def resolve_appliance(repo: RuleRepo, customer_id: str, value: str) -> tuple[str | None, bool]:
    """Map a model's appliance value to one of the customer's appliance IDs.
    Returns (appliance_id or None, looks_like_id). A type word ("oven", "washing machine") resolves
    only when the customer owns exactly one appliance of that type; otherwise None (ask the user)."""
    if repo.get_appliance(customer_id, value) is not None:
        return value, True
    if _ID_LIKE.match(value.strip()):
        return None, True
    text = value.strip().lower()
    types = {t for t, words in APPLIANCE_SYNONYMS.items()
             if any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)}
    owned = [a for a in repo.list_appliances(customer_id) if (a.get("type") or "").lower() in types]
    return (owned[0]["appliance_id"] if len(owned) == 1 else None), False


# ------------------------------------------------------------------------------ format
def validate_format(raw: str) -> tuple[TurnParse | None, Violation | None]:
    """json.loads + TurnParse.model_validate; return (parsed, error_message)."""
    try:
        obj = json.loads(raw.strip())
    except (json.JSONDecodeError, AttributeError, TypeError) as e:
        msg = e.msg if isinstance(e, json.JSONDecodeError) else "output is not text"
        return None, Violation("JSON_INVALID", f"output is not a single JSON object ({msg})")
    if not isinstance(obj, dict):
        return None, Violation("NOT_OBJECT", f"expected a JSON object, got {type(obj).__name__}")
    try:
        return TurnParse.model_validate(obj), None
    except ValidationError as e:
        return None, Violation("SCHEMA", _summarise(e), fields=[_loc(x) for x in e.errors()])


def _loc(err: dict) -> str:
    return ".".join(str(p) for p in err["loc"]) or "(root)"


def _summarise(e: ValidationError, limit: int = 4) -> str:
    parts = []
    for err in e.errors()[:limit]:
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{_loc(err)}: {msg}")
    more = len(e.errors()) - limit
    return "; ".join(parts) + (f"; (+{more} more)" if more > 0 else "")


# ------------------------------------------------------------------------------ business rules
def _as_datetime(today: date | datetime) -> datetime:
    return today if isinstance(today, datetime) else datetime.combine(today, time(0))


def _visit_start(visit: dict) -> datetime | None:
    if visit.get("start"):
        return datetime.fromisoformat(visit["start"])
    if visit.get("date"):
        return datetime.combine(date.fromisoformat(visit["date"]),
                                WINDOW_START.get(visit.get("time_window") or visit.get("window") or "", time(0)))
    return None


def validate_business_rules(parsed: TurnParse, customer_id: str, repo: RuleRepo,
                            today: date | datetime) -> list[str]:
    """Return the list of violations (empty = OK). `today` should be config.now() (a datetime);
    a plain date is treated as midnight, which only matters for the 24-hour rule.

    Side effect (normalisation, not a violation): an appliance given as a type word is replaced by
    the customer's appliance ID when exactly one matches; otherwise it is set to null, and then a
    required appliance becomes a missing slot that the user is asked for."""
    now = _as_datetime(today)
    s = parsed.slots
    errors: list[str] = []

    # Appliance: an ID on this account, a type word we can resolve, or unknown.
    appliance_unknown = False
    if s.appliance_id:
        resolved, id_like = resolve_appliance(repo, customer_id, s.appliance_id)
        if resolved:
            s.appliance_id = resolved
        elif id_like:
            appliance_unknown = True               # unknown and someone else's look the same
        else:
            s.appliance_id = None
            if "appliance_id" in REQUIRED_SLOTS.get(parsed.intent, ()) and "appliance_id" not in parsed.missing_slots:
                parsed.missing_slots.append("appliance_id")

    # Missing slots must agree with the slots: the model must ask, not guess, and not ask twice.
    filled = s.filled()
    required = REQUIRED_SLOTS.get(parsed.intent, ())
    for name in required:
        if name not in filled and name not in parsed.missing_slots:
            errors.append(Violation("MISSING_SLOT_NOT_LISTED",
                                    f"{name} is required for {parsed.intent} but is null and not in missing_slots",
                                    slot=name))
    for name in parsed.missing_slots:
        if name in filled:
            errors.append(Violation("MISSING_SLOT_FILLED",
                                    f"{name} is listed in missing_slots but has a value", slot=name))

    # Date window: not in the past, at most 30 days ahead (only where a date means a new visit).
    if s.date and parsed.intent in ("book_visit", "reschedule"):
        d = date.fromisoformat(s.date)
        last = now.date() + timedelta(days=BOOKING_HORIZON_DAYS)
        if d < now.date():
            errors.append(Violation("DATE_PAST", f"date {s.date} is before today {now.date()}", date=s.date))
        elif d > last:
            errors.append(Violation("DATE_TOO_FAR", f"date {s.date} is after the last bookable day {last}",
                                    date=s.date, last=last.isoformat()))

    if appliance_unknown:
        errors.append(Violation("APPLIANCE_NOT_FOUND", f"appliance {s.appliance_id} is not on this account",
                                appliance_id=s.appliance_id))
    elif s.appliance_id and parsed.intent == "book_visit":
        active = repo.active_visit_for_appliance(customer_id, s.appliance_id)
        if active:
            errors.append(Violation("ACTIVE_VISIT_EXISTS",
                                    f"appliance {s.appliance_id} already has active visit {active.get('visit_id')}",
                                    appliance_id=s.appliance_id, visit_id=active.get("visit_id"),
                                    date=active.get("date"),
                                    window=active.get("time_window") or active.get("window")))

    if s.visit_id:
        visit = repo.get_visit(customer_id, s.visit_id)
        if visit is None:
            errors.append(Violation("VISIT_NOT_FOUND", f"visit {s.visit_id} is not on this account",
                                    visit_id=s.visit_id))
        elif parsed.intent in ("cancel_visit", "reschedule"):
            status = (visit.get("status") or "").lower()
            start = _visit_start(visit)
            if status not in ACTIVE_VISIT_STATUSES:
                errors.append(Violation("VISIT_NOT_ACTIVE", f"visit {s.visit_id} has status {status or 'unknown'}",
                                        visit_id=s.visit_id, status=status))
            elif start is not None and start - now < timedelta(hours=CANCEL_MIN_HOURS):
                errors.append(Violation("CANCEL_TOO_LATE",
                                        f"visit {s.visit_id} starts {start:%Y-%m-%d %H:%M}, less than "
                                        f"{CANCEL_MIN_HOURS}h from now", visit_id=s.visit_id,
                                        start=start.isoformat(timespec="minutes")))
    return errors


# ------------------------------------------------------------------------------ contract impl
class TurnValidator:
    """Implements contracts.Validator. The repo is injected once (the contract method has no repo arg)."""

    def __init__(self, repo: RuleRepo):
        self.repo = repo

    def parse_and_check(self, raw: str, customer_id: str, today) -> tuple[TurnParse | None, list[str]]:
        parsed, err = validate_format(raw)
        if err:
            return None, [err]
        return parsed, validate_business_rules(parsed, customer_id, self.repo, today)
