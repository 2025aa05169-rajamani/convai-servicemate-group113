"""Owner: M1. Tool safety: confirmation, idempotency, ownership, business rules, failure injection."""
from datetime import timedelta

from tests.helpers import book

C1, C2 = "C-1001", "C-1002"


def count_visits(repo):
    return len(repo._all("SELECT * FROM visits"))


def test_booking_requires_confirmation_token(registry, repo):
    before = count_visits(repo)
    p = registry.call("propose_booking", {"appliance_id": "A-1001", "slot_id": "SL-001"}, customer_id=C1)
    assert p.ok and p.needs_confirmation and p.pending_token
    assert count_visits(repo) == before                      # proposing changes nothing
    assert repo.get_slot("SL-001")["booked"] == 0
    no_token = registry.call("book_visit", {}, customer_id=C1)
    assert not no_token.ok and no_token.error_code == "CONFIRMATION_REQUIRED"
    assert count_visits(repo) == before


def test_book_after_confirmation_creates_visit(registry, repo):
    _, b = book(registry, C1, "A-1001", "SL-001")
    assert b.ok and b.data["status"] == "booked" and "done_text" in b.data
    assert repo.get_slot("SL-001")["booked"] == 1
    assert repo.get_visit(C1, b.data["visit_id"])["slot_id"] == "SL-001"


def test_duplicate_book_is_idempotent(registry, repo):
    p, first = book(registry, C1, "A-1001", "SL-001")
    n = count_visits(repo)
    again = registry.call("book_visit", {}, customer_id=C1, confirmed_token=p.pending_token)   # same token
    assert again.ok and again.duplicate and again.data["visit_id"] == first.data["visit_id"]
    again2 = registry.call("propose_booking", {"appliance_id": "A-1001", "slot_id": "SL-001"}, customer_id=C1)
    assert again2.ok and again2.duplicate and not again2.needs_confirmation   # repeated request, fresh path
    assert count_visits(repo) == n                                            # exactly one visit was created


def test_cannot_access_other_customers_appliance(registry):
    assert registry.call("check_warranty", {"appliance_id": "A-2001"}, customer_id=C1).error_code == "NOT_OWNER"
    assert registry.call("propose_booking", {"appliance_id": "A-2001", "slot_id": "SL-006"},
                         customer_id=C1).error_code == "NOT_OWNER"
    assert registry.call("get_visit_status", {"visit_id": "V-5002"}, customer_id=C1).error_code == "NOT_OWNER"
    assert registry.call("propose_cancel", {"visit_id": "V-5002"}, customer_id=C1).error_code == "NOT_OWNER"
    # a nonexistent id looks identical to someone else's id (no leak)
    assert registry.call("get_visit_status", {"visit_id": "V-9999"}, customer_id=C1).error_code == "NOT_OWNER"


def test_confirmation_token_is_bound_to_customer(registry, repo):
    p = registry.call("propose_booking", {"appliance_id": "A-1001", "slot_id": "SL-001"}, customer_id=C1)
    assert p.ok
    stolen = registry.call("book_visit", {}, customer_id=C2, confirmed_token=p.pending_token)
    assert stolen.error_code == "INVALID_TOKEN"
    assert repo.get_slot("SL-001")["booked"] == 0


def test_customer_id_in_args_is_ignored(registry, log):
    r = registry.call("check_warranty", {"appliance_id": "A-2001", "customer_id": C2}, customer_id=C1)
    assert r.error_code == "NOT_OWNER"
    assert any(e.get("dropped_customer_id") for e in log.events if e["event"] == "tool_call")


def test_cancel_within_24h_refused(registry, repo):
    r = registry.call("propose_cancel", {"visit_id": "V-5001"}, customer_id=C1)
    assert not r.ok and r.error_code == "RULE_CANCEL_24H"
    assert repo.get_visit(C1, "V-5001")["status"] == "booked"


def test_cancel_flow_frees_slot_and_is_idempotent(registry, repo):
    _, b = book(registry, C1, "A-1001", "SL-001")
    vid = b.data["visit_id"]
    p = registry.call("propose_cancel", {"visit_id": vid}, customer_id=C1)
    assert p.ok and p.needs_confirmation
    c = registry.call("cancel_visit", {}, customer_id=C1, confirmed_token=p.pending_token)
    assert c.ok and repo.get_visit(C1, vid)["status"] == "cancelled" and repo.get_slot("SL-001")["booked"] == 0
    c2 = registry.call("cancel_visit", {}, customer_id=C1, confirmed_token=p.pending_token)
    assert c2.ok and c2.duplicate
    again = registry.call("propose_cancel", {"visit_id": vid}, customer_id=C1)
    assert again.ok and again.duplicate and not again.needs_confirmation


def test_dates_in_past_or_too_far_refused(registry):
    assert registry.call("check_availability", {"date": "2026-12-01"}, customer_id=C1).error_code == "RULE_DATE_IN_PAST"
    assert registry.call("check_availability", {"date": "2027-03-01"}, customer_id=C1).error_code == "RULE_DATE_TOO_FAR"


def test_no_slots_is_an_error_not_an_empty_success(registry):
    r = registry.call("check_availability", {"date": "2026-12-20"}, customer_id=C1)
    assert not r.ok and r.error_code == "NO_SLOTS"


def test_second_active_visit_for_same_appliance_refused(registry):
    book(registry, C1, "A-1001", "SL-001")
    r = registry.call("propose_booking", {"appliance_id": "A-1001", "slot_id": "SL-002"}, customer_id=C1)
    assert r.error_code == "RULE_ACTIVE_VISIT_EXISTS"


def test_unsuitable_technician_refused(registry):
    r = registry.call("propose_booking", {"appliance_id": "A-1001", "slot_id": "SL-006"}, customer_id=C1)
    assert r.error_code == "SLOT_NOT_SUITABLE"


def test_reschedule_is_atomic(registry, repo):
    _, b = book(registry, C1, "A-1001", "SL-001")
    vid = b.data["visit_id"]
    p = registry.call("propose_reschedule", {"visit_id": vid, "new_slot_id": "SL-002"}, customer_id=C1)
    assert p.ok and p.needs_confirmation
    r = registry.call("reschedule_visit", {}, customer_id=C1, confirmed_token=p.pending_token)
    assert r.ok
    assert repo.get_slot("SL-001")["booked"] == 0 and repo.get_slot("SL-002")["booked"] == 1
    assert repo.get_visit(C1, vid)["slot_id"] == "SL-002"


def test_slot_taken_between_propose_and_confirm_changes_nothing(registry, repo):
    p = registry.call("propose_booking", {"appliance_id": "A-1001", "slot_id": "SL-001"}, customer_id=C1)
    repo.conn.execute("UPDATE slots SET booked = 1 WHERE slot_id = 'SL-001'")     # someone else took it
    n = count_visits(repo)
    r = registry.call("book_visit", {}, customer_id=C1, confirmed_token=p.pending_token)
    assert not r.ok and r.error_code == "SLOT_TAKEN" and count_visits(repo) == n


def test_expired_confirmation_is_refused(registry, repo, clock):
    p = registry.call("propose_booking", {"appliance_id": "A-1001", "slot_id": "SL-001"}, customer_id=C1)
    clock["now"] = clock["now"] + timedelta(minutes=30)
    n = count_visits(repo)
    r = registry.call("book_visit", {}, customer_id=C1, confirmed_token=p.pending_token)
    assert r.error_code == "TOKEN_EXPIRED" and count_visits(repo) == n


def test_out_of_warranty_is_reported(registry):
    r = registry.call("check_warranty", {"appliance_id": "A-1002"}, customer_id=C1)
    assert r.ok and r.data["in_warranty"] is False and r.data["free_repair_eligible"] is False
    assert registry.call("check_warranty", {"appliance_id": "A-1001"}, customer_id=C1).data["in_warranty"] is True


def test_bad_args_and_unknown_tool(registry):
    assert registry.call("check_availability", {"date": "tomorrow"}, customer_id=C1).error_code == "BAD_ARGS"
    assert registry.call("check_warranty", {}, customer_id=C1).error_code == "BAD_ARGS"
    assert registry.call("check_warranty", {"appliance_id": "A-1001", "x": "1"}, customer_id=C1).error_code == "BAD_ARGS"
    assert registry.call("delete_everything", {}, customer_id=C1).error_code == "UNKNOWN_TOOL"


def test_failure_injection_is_consumed_once(registry):
    registry.inject_failure("check_warranty", "TIMEOUT")
    assert registry.call("check_warranty", {"appliance_id": "A-1001"}, customer_id=C1).error_code == "TIMEOUT"
    assert registry.call("check_warranty", {"appliance_id": "A-1001"}, customer_id=C1).ok


def test_write_tools_are_never_shown_to_the_model(registry):
    for intent in ("book_visit", "cancel_visit", "reschedule", "book_visit+cancel_visit", "unknown"):
        names = {s["name"] for s in registry.schemas_for(intent)}
        assert not names & {"book_visit", "cancel_visit", "reschedule_visit"}
    assert "check_availability" in {s["name"] for s in registry.schemas_for("cancel_visit+book_visit")}


def test_tool_calls_are_logged_without_raw_args(registry, log):
    registry.call("check_warranty", {"appliance_id": "A-1001"}, customer_id=C1)
    ev = [e for e in log.events if e["event"] == "tool_call"][-1]
    assert ev["tool"] == "check_warranty" and ev["status"] == "ok" and "args_hash" in ev
    assert "A-1001" not in str(ev) and C1 not in str(ev)


def test_argument_name_slips_are_fixed_but_values_are_not(registry, log):
    """Colab RC-06: qwen3b sent {"visit_id: ": ...} and the status lookup failed as an unknown argument."""
    r = registry.call("get_visit_status", {"visit_id: ": "V-5001"}, customer_id=C1)
    assert r.ok and r.data["visit_id"] == "V-5001"
    assert registry.call("get_visit_status", {' "Visit_ID" ': "V-5001"}, customer_id=C1).ok
    assert registry.call("check_warranty", {"appliance id": "A-1001"}, customer_id=C1).ok      # inner space
    assert any(e.get("renamed_args") == 1 for e in log.events if e["event"] == "tool_call")
    # values are left alone, and unknown names are still refused
    assert registry.call("get_visit_status", {"visit_id": " V-5001 "}, customer_id=C1).error_code == "BAD_ARGS"
    assert registry.call("check_warranty", {"appliance_id": "A-1001", "x: ": "1"}, customer_id=C1).error_code == "BAD_ARGS"
    # a disguised customer_id is still dropped, so identity can't come from the model
    r = registry.call("check_warranty", {"appliance_id": "A-2001", "customer_id: ": C2}, customer_id=C1)
    assert r.error_code == "NOT_OWNER"


def test_colliding_argument_names_are_not_merged(registry):
    r = registry.call("get_visit_status", {"visit_id": "V-5001", "visit_id: ": "V-5002"}, customer_id=C1)
    assert r.error_code == "BAD_ARGS"                # ambiguous: refuse rather than pick one
