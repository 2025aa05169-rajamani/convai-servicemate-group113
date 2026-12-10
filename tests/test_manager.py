"""Owner: M1. End-to-end conversation flow through ConversationManager with a scripted fake LLM."""
import json

import pytest

from servicemate.agent.react import ReActAgent
from servicemate.agent.verifier import Verifier
from servicemate.conversation.manager import ConversationManager
from servicemate.fakes import FakeBudget, FakeLLM, FakeMemory

C1 = "C-1001"


def parse(intent, **slots):
    return json.dumps({"intent": intent, "slots": slots, "missing_slots": [], "secondary_intents": [],
                       "memory_candidates": [], "needs_agent": intent not in ("out_of_scope", "faq")})


def make(registry, log, repo, script):
    llm = FakeLLM(script)
    agent = ReActAgent(llm, registry, log)
    mgr = ConversationManager(llm, repo, registry, agent, FakeMemory(), FakeBudget(), Verifier(), log, {})
    return mgr, llm


def test_book_flow_requires_explicit_yes(registry, log, repo):
    script = [parse("book_visit", appliance_id="A-1001", date="2026-12-10", time_window="morning"),
              json.dumps({"action": "check_availability",
                          "args": {"date": "2026-12-10", "time_window": "morning", "appliance_type": "washer"}}),
              json.dumps({"action": "propose_booking", "args": {"appliance_id": "A-1001", "slot_id": "SL-001"}})]
    mgr, llm = make(registry, log, repo, script)

    t1 = mgr.handle_turn(C1, "S1", "Book a technician for my washer on 10 Dec morning")
    assert t1["state"]["stage"] == "AWAITING_CONFIRM" and "Shall I go ahead" in t1["reply"]
    assert len(repo.list_visits(C1)) == 1                       # nothing booked yet

    calls_before = len(llm.calls)
    t2 = mgr.handle_turn(C1, "S1", "yes")
    assert len(llm.calls) == calls_before                      # confirmation needs no LLM call
    assert "V-5003" in t2["reply"] and "booked" in t2["reply"]
    assert len(repo.list_visits(C1)) == 2 and t2["state"]["stage"] == "IDLE"

    t3 = mgr.handle_turn(C1, "S1", "yes")                      # repeated yes must not book again
    assert t3["reply"].startswith("That's already done - your technician visit V-5003")   # FI-04
    assert len(repo.list_visits(C1)) == 2


def test_no_withdraws_pending_change(registry, log, repo):
    script = [parse("book_visit", appliance_id="A-1001", date="2026-12-10", time_window="morning"),
              json.dumps({"action": "propose_booking", "args": {"appliance_id": "A-1001", "slot_id": "SL-001"}})]
    mgr, _ = make(registry, log, repo, script)
    mgr.handle_turn(C1, "S1", "book my washer 10 Dec morning")
    t = mgr.handle_turn(C1, "S1", "no")
    assert "haven't made any change" in t["reply"] and len(repo.list_visits(C1)) == 1
    assert repo.get_slot("SL-001")["booked"] == 0


def test_missing_details_are_asked_not_guessed(registry, log, repo):
    mgr, llm = make(registry, log, repo, [parse("book_visit")])
    t = mgr.handle_turn(C1, "S1", "I want to book a technician")
    assert t["route"] == "clarify" and "appliance ID" in t["reply"] and "A-1001" in t["reply"]
    assert len(llm.calls) == 1 and t["tool_results"][0]["ok"]   # only the appliance list lookup, no agent


def test_slots_persist_across_turns(registry, log, repo):
    script = [parse("book_visit", appliance_id="A-1001"),
              parse("book_visit", date="2026-12-10", time_window="morning"),
              json.dumps({"action": "propose_booking", "args": {"appliance_id": "A-1001", "slot_id": "SL-001"}})]
    mgr, _ = make(registry, log, repo, script)
    t1 = mgr.handle_turn(C1, "S1", "book my washer")
    assert "preferred date" in t1["reply"] and "appliance ID" not in t1["reply"]
    t2 = mgr.handle_turn(C1, "S1", "10 Dec, morning")           # appliance is remembered, not asked again
    assert t2["state"]["stage"] == "AWAITING_CONFIRM"


def test_out_of_scope_is_refused_without_tools(registry, log, repo):
    mgr, _ = make(registry, log, repo, [parse("out_of_scope")])
    t = mgr.handle_turn(C1, "S1", "What's the weather tomorrow?")
    assert t["route"] == "refuse" and "appliance repair" in t["reply"] and t["tool_results"] == []


def test_tool_outage_never_claims_success(registry, log, repo):
    registry.inject_failure("check_availability", "TIMEOUT")
    script = [parse("book_visit", appliance_id="A-1001", date="2026-12-10", time_window="morning"),
              json.dumps({"action": "check_availability", "args": {"date": "2026-12-10"}})]
    mgr, _ = make(registry, log, repo, script)
    t = mgr.handle_turn(C1, "S1", "book my washer 10 Dec morning")
    assert "Nothing was changed" in t["reply"] and len(repo.list_visits(C1)) == 1


def test_unsupported_claim_in_reply_is_replaced(registry, log, repo):
    mgr, _ = make(registry, log, repo, [parse("faq"), "I have booked your visit for tomorrow."])
    t = mgr.handle_turn(C1, "S1", "Can you sort my visit?")
    assert "booked" not in t["reply"] and "can't confirm" in t["reply"]


def test_malformed_parse_recovers_once_then_gives_up(registry, log, repo):
    mgr, llm = make(registry, log, repo, ["garbage", parse("out_of_scope")])
    assert mgr.handle_turn(C1, "S1", "hello?")["route"] == "refuse"
    mgr2, _ = make(registry, log, repo, ["garbage"])
    assert mgr2.handle_turn(C1, "S2", "hello?")["route"] == "parse_failed"


def test_pending_confirmation_survives_restart(registry, log, repo):
    script = [parse("book_visit", appliance_id="A-1001", date="2026-12-10", time_window="morning"),
              json.dumps({"action": "propose_booking", "args": {"appliance_id": "A-1001", "slot_id": "SL-001"}})]
    mgr, _ = make(registry, log, repo, script)
    mgr.handle_turn(C1, "S1", "book my washer 10 Dec morning")
    mgr_restarted, _ = make(registry, log, repo, [])           # new manager object, same DB (state is in SQLite)
    t = mgr_restarted.handle_turn(C1, "S1", "yes")
    assert "booked" in t["reply"] and len(repo.list_visits(C1)) == 2


def test_session_of_another_customer_is_not_accessible(registry, log, repo):
    mgr, _ = make(registry, log, repo, [parse("out_of_scope")])
    mgr.handle_turn(C1, "S1", "hi")
    with pytest.raises(PermissionError):
        mgr.handle_turn("C-1002", "S1", "hi")


# ------------------------------------------------------------------ yes / no is decided by rule
@pytest.mark.parametrize("text,want", [
    ("yes", "yes"), ("Yes, confirm it.", "yes"), ("Yes, cancel it.", "yes"), ("Yes, please book it.", "yes"),
    ("Yes, please remember that.", "yes"), ("OK, thanks", "yes"),
    ("No, don't save that.", "no"), ("Actually no, don't book it.", "no"), ("Don't book it.", "no"),
    ("No thanks", "no"), ("No, leave it.", "no"),
    # a changed detail or a new message is never a plain yes/no
    ("Yes, but make it Tuesday", "other"), ("Yes, book it for Friday", "other"), ("Yes, don't book it", "other"),
    ("Actually, evenings suit me better now.", "other"), ("No, I want Tuesday instead", "other"),
    ("yesterday was fine", "other"), ("Not now", "other"),
])
def test_confirmation_words(text, want):
    from servicemate.conversation.manager import classify_confirmation
    assert classify_confirmation(text) == want


def test_every_confirmation_in_the_test_plan_is_recognised():
    """Colab: "Yes, confirm it." (MS-01) and "No, don't save that." (RC-02) were not recognised."""
    from eval.cases import load_cases
    from servicemate.conversation.manager import classify_confirmation
    wrong = [(case.id, i, t.user) for case in load_cases().cases for i, t in enumerate(case.turns, 1)
             if classify_confirmation(t.user) != {"confirm_yes": "yes", "confirm_no": "no"}.get(t.expect.intent, "other")]
    assert wrong == []


def _save_window(repo, value, category="preference"):
    repo.upsert_memory(C1, "preferred_window", value, category, 0.5, "S0", "2026-12-01T09:00:00")


def test_usual_time_is_taken_from_the_saved_preference(registry, log, repo):
    _save_window(repo, "morning")
    script = [parse("book_visit", appliance_id="A-1001", date="2026-12-10"),
              json.dumps({"action": "propose_booking", "args": {"appliance_id": "A-1001", "slot_id": "SL-001"}})]
    mgr, _ = make(registry, log, repo, script)
    t = mgr.handle_turn(C1, "S1", "Book my washer A-1001 for 10 December at my usual time")
    assert t["route"] == "agent" and t["state"]["stage"] == "AWAITING_CONFIRM"
    assert "morning" in t["reply"] and len(repo.list_visits(C1)) == 1   # still waits for the customer's yes


@pytest.mark.parametrize("text, saved", [
    ("Book my washer A-1001 for 10 December", "morning"),                # no reference to a usual time
    ("Book my washer A-1001 for 10 December at my usual time", None),    # nothing saved
])
def test_time_window_is_asked_unless_the_customer_points_at_a_saved_one(registry, log, repo, text, saved):
    if saved:
        _save_window(repo, saved)
    mgr, _ = make(registry, log, repo, [parse("book_visit", appliance_id="A-1001", date="2026-12-10")])
    t = mgr.handle_turn(C1, "S1", text)
    assert t["route"] == "clarify" and "time window" in t["reply"]
