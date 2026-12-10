"""Tool implementations. Owner: M1. Business rules live HERE, not in the prompt.

Safety design (Task 3a):
  * customer_id is injected from the session (ToolContext), never read from LLM arguments;
  * every id is looked up WITH the customer_id, so another customer's record looks like "not found"
    (single error code NOT_OWNER, no leak of whether the id exists);
  * two-phase writes: propose_* tools only create a pending action (token) and change nothing;
    the write tools (book_visit / cancel_visit / reschedule_visit) run only when the manager passes the
    token the customer confirmed, and the LLM is never offered the write tools;
  * idempotency: key = sha256(customer | tool | token). Replaying a token returns the stored result with
    duplicate=True; the business rule 'one active visit per appliance' blocks a second booking made with a
    fresh token; the slot claim is an atomic UPDATE ... WHERE booked = 0.
"""
import hashlib
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from servicemate.contracts import ToolResult
from servicemate.db.repo import ActiveVisitExists, Repo, SlotUnavailable, VisitNotActive

WINDOW_START_HOUR = {"morning": 9, "afternoon": 13, "evening": 17}
WINDOWS = list(WINDOW_START_HOUR)
MAX_DAYS_AHEAD = 30
CANCEL_MIN_HOURS = 24
PENDING_TTL_MINUTES = 15
OUT_OF_WARRANTY_FEE = 49          # synthetic visit fee (USD) when the appliance is out of warranty
ID_PATTERN = r"[A-Za-z0-9_-]{2,20}"
DATE_PATTERN = r"\d{4}-\d{2}-\d{2}"


@dataclass
class Tool:
    name: str
    description: str
    args_schema: dict          # {field: {"type": "str", "required": bool, "enum": [...], "pattern": re, "description": str}}
    fn: Callable
    mutating: bool = False     # mutating tools are never exposed to the LLM


@dataclass
class ToolContext:
    repo: Repo
    customer_id: str
    now: datetime
    confirmed_token: str | None = None
    extra: dict = field(default_factory=dict)      # values the registry adds to the log line


def _err(code: str, msg: str, **data) -> ToolResult:
    return ToolResult(ok=False, error_code=code, error=msg, data=data)


def _not_owner(what: str) -> ToolResult:
    return _err("NOT_OWNER", f"{what} not found for this customer.")


def _visit_dt(date: str, window: str) -> datetime:
    return datetime.fromisoformat(date) + timedelta(hours=WINDOW_START_HOUR.get(window, 9))


def _check_date(ctx: ToolContext, date: str) -> ToolResult | None:
    """Business rule: a visit date must be today or later, and at most 30 days ahead."""
    try:
        d = datetime.fromisoformat(date).date()
    except ValueError:
        return _err("BAD_ARGS", f"'{date}' is not a valid date (use YYYY-MM-DD).")
    today = ctx.now.date()
    if d < today:
        return _err("RULE_DATE_IN_PAST", f"{date} is in the past. Today is {today.isoformat()}.")
    if d > today + timedelta(days=MAX_DAYS_AHEAD):
        return _err("RULE_DATE_TOO_FAR", f"Visits can be booked at most {MAX_DAYS_AHEAD} days ahead.")
    return None


def _not_suitable(ctx: ToolContext, app_type: str, slot: dict) -> ToolResult:
    """The technician cannot service this appliance. The agent usually called check_availability without
    appliance_type (Colab MS-05/MS-06 burned their steps on this), so name the slots that would work."""
    free = ctx.repo.list_slots(slot["date"], slot["time_window"], app_type)
    where = f"{slot['date']} ({slot['time_window']})"
    if free:
        ids = ", ".join(x["slot_id"] for x in free)
        msg = f"That technician does not service {app_type} appliances. Free {app_type} slots on {where}: {ids}."
    else:
        msg = (f"That technician does not service {app_type} appliances, and no {app_type} technician is free on "
               f"{where}. Call check_availability with appliance_type \"{app_type}\" for other times.")
    return _err("SLOT_NOT_SUITABLE", msg, suitable_slots=[x["slot_id"] for x in free])


def _new_pending(ctx: ToolContext, write_tool: str, args: dict) -> str:
    token = secrets.token_hex(4)
    expires = (ctx.now + timedelta(minutes=PENDING_TTL_MINUTES)).isoformat()
    ctx.repo.create_pending(token, ctx.customer_id, write_tool, args, expires)
    return token


def _prepare_write(ctx: ToolContext, tool: str):
    """Common gate for write tools. Returns (pending, replayed_result, error, idem_key)."""
    token = ctx.confirmed_token
    if not token:
        return None, None, _err("CONFIRMATION_REQUIRED", "The customer has not confirmed this change."), None
    key = hashlib.sha256(f"{ctx.customer_id}|{tool}|{token}".encode()).hexdigest()[:32]
    ctx.extra["idempotency_key"] = key
    prev = ctx.repo.get_idem(key)
    if prev:
        return None, prev, None, key
    pend = ctx.repo.get_pending(token, ctx.customer_id)
    if not pend or pend["tool"] != tool:
        return None, None, _err("INVALID_TOKEN", "No matching pending request for this customer."), key
    if pend["status"] != "pending":
        return None, None, _err("TOKEN_USED", "This request was already processed or withdrawn."), key
    if datetime.fromisoformat(pend["expires_at"]) < ctx.now:
        ctx.repo.set_pending_status(token, "expired")
        return None, None, _err("TOKEN_EXPIRED", "The confirmation expired. Please ask again."), key
    return pend, None, None, key


# ====================================================================== read tools
def get_customer_appliances(ctx: ToolContext, args: dict) -> ToolResult:
    items = ctx.repo.list_appliances(ctx.customer_id)
    if not items:
        return _err("NO_APPLIANCES", "No appliances are registered for this customer.")
    return ToolResult(ok=True, data={"appliances": items})


def check_warranty(ctx: ToolContext, args: dict) -> ToolResult:
    app = ctx.repo.get_appliance(ctx.customer_id, args["appliance_id"])
    if not app:
        return _not_owner("Appliance")
    w = ctx.repo.get_warranty(app["appliance_id"])
    today = ctx.now.date().isoformat()
    in_w = bool(w and w["start_date"] <= today <= w["end_date"])
    return ToolResult(ok=True, data={
        "appliance_id": app["appliance_id"], "type": app["type"], "in_warranty": in_w,
        "plan": w["plan"] if w else None, "end_date": w["end_date"] if w else None,
        "free_repair_eligible": in_w,
        "note": "Covered by warranty." if in_w else f"Out of warranty: standard visit fee ${OUT_OF_WARRANTY_FEE}."})


def check_availability(ctx: ToolContext, args: dict) -> ToolResult:
    bad = _check_date(ctx, args["date"])
    if bad:
        return bad
    slots = ctx.repo.list_slots(args["date"], args.get("time_window"), args.get("appliance_type"))
    if not slots:
        return _err("NO_SLOTS", f"No free slots on {args['date']}"
                    + (f" ({args['time_window']})" if args.get("time_window") else "")
                    + ". Try another date or time window.", date=args["date"])
    return ToolResult(ok=True, data={"slots": slots})


def get_visit_status(ctx: ToolContext, args: dict) -> ToolResult:
    v = ctx.repo.get_visit(ctx.customer_id, args["visit_id"])
    if not v:
        return _not_owner("Visit")
    return ToolResult(ok=True, data={k: v[k] for k in ("visit_id", "appliance_id", "status", "date", "time_window")})


def get_visit_history(ctx: ToolContext, args: dict) -> ToolResult:
    """Every visit of one appliance (completed ones are its past repairs). An empty list is a real answer:
    the appliance has no visits on record."""
    app = ctx.repo.get_appliance(ctx.customer_id, args["appliance_id"])
    if not app:
        return _not_owner("Appliance")
    visits = ctx.repo.list_appliance_visits(ctx.customer_id, app["appliance_id"])
    return ToolResult(ok=True, data={"appliance_id": app["appliance_id"], "type": app["type"],
                                     "visits": [{**v, "appliance_id": app["appliance_id"]} for v in visits]})


# ====================================================================== propose tools (change nothing)
def propose_booking(ctx: ToolContext, args: dict) -> ToolResult:
    app = ctx.repo.get_appliance(ctx.customer_id, args["appliance_id"])
    if not app:
        return _not_owner("Appliance")
    slot = ctx.repo.get_slot(args["slot_id"])
    if not slot:
        return _err("SLOT_NOT_FOUND", "That slot does not exist. Check availability again.")
    active = ctx.repo.active_visit_for_appliance(ctx.customer_id, app["appliance_id"])
    if active:
        if active["slot_id"] == slot["slot_id"]:   # repeated request: report, do not duplicate
            return ToolResult(ok=True, duplicate=True, data={**active, "done_text":
                f"Visit {active['visit_id']} for {app['appliance_id']} is already booked on "
                f"{active['date']} ({active['time_window']}). No second booking was made."})
        return _err("RULE_ACTIVE_VISIT_EXISTS",
                    f"{app['appliance_id']} already has visit {active['visit_id']} on {active['date']}. "
                    "Reschedule or cancel it instead.", visit_id=active["visit_id"])
    if slot["booked"]:
        return _err("SLOT_TAKEN", "That slot is no longer free. Check availability again.")
    bad = _check_date(ctx, slot["date"])
    if bad:
        return bad
    if app["type"].lower() not in (slot["skills"] or "").lower():
        return _not_suitable(ctx, app["type"], slot)
    w = ctx.repo.get_warranty(app["appliance_id"])
    in_w = bool(w and w["start_date"] <= ctx.now.date().isoformat() <= w["end_date"])
    fee = "no charge (under warranty)" if in_w else f"a ${OUT_OF_WARRANTY_FEE} visit fee (out of warranty)"
    token = _new_pending(ctx, "book_visit", {"appliance_id": app["appliance_id"], "slot_id": slot["slot_id"],
                                             "issue": args.get("issue")})
    return ToolResult(ok=True, needs_confirmation=True, pending_token=token, data={
        "action": "book_visit", "appliance_id": app["appliance_id"], "date": slot["date"],
        "time_window": slot["time_window"], "in_warranty": in_w,
        "confirm_text": f"I can book a technician visit for your {app['type']} ({app['appliance_id']}) on "
                        f"{slot['date']} ({slot['time_window']}), with {fee}. Shall I go ahead? (yes/no)"})


def propose_cancel(ctx: ToolContext, args: dict) -> ToolResult:
    v = ctx.repo.get_visit(ctx.customer_id, args["visit_id"])
    if not v:
        return _not_owner("Visit")
    if v["status"] == "cancelled":
        return ToolResult(ok=True, duplicate=True, data={**v, "done_text":
                          f"Visit {v['visit_id']} was already cancelled. Nothing further changed."})
    hours = (_visit_dt(v["date"], v["time_window"]) - ctx.now).total_seconds() / 3600
    if hours < CANCEL_MIN_HOURS:
        return _err("RULE_CANCEL_24H", f"Visits cannot be cancelled less than {CANCEL_MIN_HOURS} hours before "
                    f"the appointment ({v['date']} {v['time_window']}).", visit_id=v["visit_id"])
    token = _new_pending(ctx, "cancel_visit", {"visit_id": v["visit_id"]})
    return ToolResult(ok=True, needs_confirmation=True, pending_token=token, data={
        "action": "cancel_visit", "visit_id": v["visit_id"],
        "confirm_text": f"I can cancel visit {v['visit_id']} ({v['appliance_id']}) on {v['date']} "
                        f"({v['time_window']}). Shall I go ahead? (yes/no)"})


def propose_reschedule(ctx: ToolContext, args: dict) -> ToolResult:
    v = ctx.repo.get_visit(ctx.customer_id, args["visit_id"])
    if not v or v["status"] != "booked":
        return _not_owner("Active visit")
    slot = ctx.repo.get_slot(args["new_slot_id"])
    if not slot:
        return _err("SLOT_NOT_FOUND", "That slot does not exist. Check availability again.")
    if slot["slot_id"] == v["slot_id"]:
        return _err("SAME_SLOT", "The visit is already in that slot.")
    if slot["booked"]:
        return _err("SLOT_TAKEN", "That slot is no longer free. Check availability again.")
    bad = _check_date(ctx, slot["date"])
    if bad:
        return bad
    app = ctx.repo.get_appliance(ctx.customer_id, v["appliance_id"])
    if app and app["type"].lower() not in (slot["skills"] or "").lower():
        return _not_suitable(ctx, app["type"], slot)
    hours = (_visit_dt(v["date"], v["time_window"]) - ctx.now).total_seconds() / 3600
    if hours < CANCEL_MIN_HOURS:
        return _err("RULE_CANCEL_24H", f"Visits cannot be changed less than {CANCEL_MIN_HOURS} hours before "
                    f"the appointment ({v['date']} {v['time_window']}).", visit_id=v["visit_id"])
    token = _new_pending(ctx, "reschedule_visit", {"visit_id": v["visit_id"], "new_slot_id": slot["slot_id"]})
    return ToolResult(ok=True, needs_confirmation=True, pending_token=token, data={
        "action": "reschedule_visit", "visit_id": v["visit_id"], "date": slot["date"],
        "time_window": slot["time_window"],
        "confirm_text": f"I can move visit {v['visit_id']} from {v['date']} ({v['time_window']}) to "
                        f"{slot['date']} ({slot['time_window']}). Shall I go ahead? (yes/no)"})


# ====================================================================== write tools (token required)
def book_visit(ctx: ToolContext, args: dict) -> ToolResult:
    pend, prev, error, key = _prepare_write(ctx, "book_visit")
    if error:
        return error
    if prev:
        return ToolResult(ok=True, duplicate=True, data={**prev, "done_text":
                          f"That visit was already booked: {prev['visit_id']} on {prev['date']} "
                          f"({prev['time_window']}). I did not make a second booking."})
    a = pend["args"]
    try:
        r = ctx.repo.create_visit(ctx.customer_id, a["appliance_id"], a["slot_id"], a.get("issue"),
                                  pend["token"], key, ctx.now.isoformat())
    except SlotUnavailable:
        ctx.repo.set_pending_status(pend["token"], "failed")
        return _err("SLOT_TAKEN", "That slot was taken before I could book it. Nothing was booked.")
    except ActiveVisitExists:
        ctx.repo.set_pending_status(pend["token"], "failed")
        return _err("RULE_ACTIVE_VISIT_EXISTS", "This appliance already has an active visit. Nothing was booked.")
    r["done_text"] = f"Done - your technician visit {r['visit_id']} for {r['appliance_id']} is booked on " \
                     f"{r['date']} ({r['time_window']})."
    return ToolResult(ok=True, data=r)


def cancel_visit(ctx: ToolContext, args: dict) -> ToolResult:
    pend, prev, error, key = _prepare_write(ctx, "cancel_visit")
    if error:
        return error
    if prev:
        return ToolResult(ok=True, duplicate=True, data={**prev, "done_text":
                          f"Visit {prev['visit_id']} was already cancelled. Nothing further changed."})
    vid = pend["args"]["visit_id"]
    v = ctx.repo.get_visit(ctx.customer_id, vid)       # re-check the 24h rule at execution time
    if v and (_visit_dt(v["date"], v["time_window"]) - ctx.now).total_seconds() / 3600 < CANCEL_MIN_HOURS:
        ctx.repo.set_pending_status(pend["token"], "failed")
        return _err("RULE_CANCEL_24H", "The visit is now less than 24 hours away. Nothing was cancelled.")
    try:
        r = ctx.repo.cancel_visit(ctx.customer_id, vid, pend["token"], key, ctx.now.isoformat())
    except VisitNotActive:
        ctx.repo.set_pending_status(pend["token"], "failed")
        return _err("VISIT_NOT_ACTIVE", "That visit is not active. Nothing was changed.")
    r["done_text"] = f"Done - visit {r['visit_id']} is cancelled."
    return ToolResult(ok=True, data=r)


def reschedule_visit(ctx: ToolContext, args: dict) -> ToolResult:
    pend, prev, error, key = _prepare_write(ctx, "reschedule_visit")
    if error:
        return error
    if prev:
        return ToolResult(ok=True, duplicate=True, data={**prev, "done_text":
                          f"Visit {prev['visit_id']} was already moved to {prev['date']} "
                          f"({prev['time_window']}). Nothing further changed."})
    a = pend["args"]
    try:
        r = ctx.repo.reschedule_visit(ctx.customer_id, a["visit_id"], a["new_slot_id"],
                                      pend["token"], key, ctx.now.isoformat())
    except SlotUnavailable:
        ctx.repo.set_pending_status(pend["token"], "failed")
        return _err("SLOT_TAKEN", "That slot was taken before I could move the visit. Nothing was changed.")
    except VisitNotActive:
        ctx.repo.set_pending_status(pend["token"], "failed")
        return _err("VISIT_NOT_ACTIVE", "That visit is not active. Nothing was changed.")
    r["done_text"] = f"Done - visit {r['visit_id']} is moved to {r['date']} ({r['time_window']})."
    return ToolResult(ok=True, data=r)


# ====================================================================== registry data
def build_tools() -> list[Tool]:
    vid = {"visit_id": {"type": "str", "required": True, "pattern": ID_PATTERN, "description": "e.g. V-5001"}}
    return [
        Tool("get_customer_appliances", "List the customer's registered appliances.", {}, get_customer_appliances),
        Tool("check_warranty", "Check warranty status of one appliance.",
             {"appliance_id": {"type": "str", "required": True, "pattern": ID_PATTERN, "description": "e.g. A-1001"}},
             check_warranty),
        Tool("check_availability", "List free technician slots on a date (today..+30 days).",
             {"date": {"type": "str", "required": True, "pattern": DATE_PATTERN, "description": "YYYY-MM-DD"},
              "time_window": {"type": "str", "enum": WINDOWS, "description": "optional"},
              "appliance_type": {"type": "str", "description": "optional, e.g. washer"}}, check_availability),
        Tool("get_visit_status", "Get status of one visit.", dict(vid), get_visit_status),
        Tool("get_visit_history", "List all visits of one appliance, past repairs included.",
             {"appliance_id": {"type": "str", "required": True, "pattern": ID_PATTERN, "description": "e.g. A-1001"}},
             get_visit_history),
        Tool("propose_booking", "Prepare a visit booking; asks the customer to confirm. Changes nothing yet.",
             {"appliance_id": {"type": "str", "required": True, "pattern": ID_PATTERN},
              "slot_id": {"type": "str", "required": True, "pattern": ID_PATTERN, "description": "from check_availability"},
              "issue": {"type": "str", "description": "optional short issue description"}}, propose_booking),
        Tool("propose_cancel", "Prepare a visit cancellation; asks the customer to confirm. Changes nothing yet.",
             dict(vid), propose_cancel),
        Tool("propose_reschedule", "Prepare moving a visit to another slot; asks the customer to confirm.",
             {**vid, "new_slot_id": {"type": "str", "required": True, "pattern": ID_PATTERN,
                                     "description": "from check_availability"}}, propose_reschedule),
        # Write tools: run only with a customer-confirmed token; never shown to the LLM.
        Tool("book_visit", "WRITE: execute a confirmed booking.", {}, book_visit, mutating=True),
        Tool("cancel_visit", "WRITE: execute a confirmed cancellation.", {}, cancel_visit, mutating=True),
        Tool("reschedule_visit", "WRITE: execute a confirmed reschedule.", {}, reschedule_visit, mutating=True),
    ]


# Tool subsets per intent keep the prompt small (Task 6 budget pruning).
INTENT_TOOLS = {
    "check_warranty": ["get_customer_appliances", "check_warranty"],
    "book_visit": ["get_customer_appliances", "check_warranty", "check_availability", "propose_booking"],
    "cancel_visit": ["get_customer_appliances", "get_visit_status", "propose_cancel"],
    "reschedule": ["get_visit_status", "check_availability", "propose_reschedule"],
    "visit_status": ["get_customer_appliances", "get_visit_status", "get_visit_history"],
}
DEFAULT_TOOLS = ["get_customer_appliances", "check_warranty", "get_visit_status"]
