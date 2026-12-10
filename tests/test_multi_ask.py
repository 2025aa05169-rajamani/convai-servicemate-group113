"""Owner: M4. Multi-ask detection in code (Colab MA-01..MA-04: the parse never filled secondary_intents)."""
from datetime import date

import pytest
import yaml

from servicemate.conversation.multi_ask import date_in, requests_in, window_in
from servicemate.db import seed as S
from tests.test_seed_with_tools import manager, parsed, tools, visit_count  # noqa: F401 - tools is a fixture

TODAY = date(2026, 12, 5)


# ------------------------------------------------------------------ detection
@pytest.mark.parametrize("text,intents", [
    ("Is my washer A-2006 still under warranty? If it is, book a technician for 10 December afternoon, it's "
     "leaking water.", ["check_warranty", "book_visit"]),
    ("Cancel my oven visit V-3002 and book the oven again for 15 December morning instead.", ["reschedule"]),
    ("What's the status of visit V-3004, and is my AC A-2003 still covered by warranty?",
     ["visit_status", "check_warranty"]),
    ("Is my fridge A-2007 under warranty? Also, I prefer evening visits.", ["check_warranty", "memory_update"]),
])
def test_the_plan_multi_asks_are_split(text, intents):
    assert requests_in(text) == intents


@pytest.mark.parametrize("text", [
    "Book a technician for my washer A-2001, it's under warranty.",      # both cues in one clause
    "Please book a technician for my washer A-2001 on 9 December, morning. It won't drain.",
    "Is it still under warranty?",
    "What's the status of my visit? And is it still on?",               # one kind of request
    "When is the technician coming, and can I book my oven?",          # status without a visit id
])
def test_one_request_is_not_split(text):
    assert requests_in(text) in ([], ["book_visit"])


def test_no_other_plan_turn_is_split():
    cases = yaml.safe_load(open("eval/test_cases.yaml"))
    cases = cases["cases"] if isinstance(cases, dict) else cases
    split = {c["id"] for c in cases for t in c.get("turns", []) if requests_in(t["user"])}
    assert split == {"MA-01", "MA-02", "MA-03", "MA-04"}


@pytest.mark.parametrize("text,want", [
    ("book for 10 December afternoon", "2026-12-10"), ("Dec 15th, morning", "2026-12-15"),
    ("on 2026-12-20", "2026-12-20"), ("the 3rd of January", "2027-01-03"),   # past day-month -> next year
    ("10 or 12 December", None), ("31 February", None), ("tomorrow", None),
])
def test_date_in(text, want):
    assert date_in(text, TODAY) == want


@pytest.mark.parametrize("text,want", [("15 December morning", "morning"), ("evenings please", "evening"),
                                       ("tonight", "evening"), ("morning or afternoon", None), ("any time", None)])
def test_window_in(text, want):
    assert window_in(text) == want


# ------------------------------------------------------------------ manager on the seed
def test_ma01_warranty_then_a_booking_proposal(tools):
    script = [parsed("check_warranty", appliance_id="A-2006"),                       # as qwen3b parsed it
              {"action": "check_warranty", "args": {"appliance_id": "A-2006"}},
              {"final": "Your washer A-2006 is under warranty until 2028-01-09."},
              {"action": "check_availability", "args": {"date": "2026-12-10", "time_window": "afternoon"}},
              {"action": "propose_booking", "args": {"appliance_id": "A-2006", "slot_id": "S-20261210-T501-A"}}]
    mgr = manager(tools, script)
    t = mgr.handle_turn("C-1003", "S1", "Is my washer A-2006 still under warranty? If it is, book a technician "
                                        "for 10 December afternoon, it's leaking water.")
    assert t["route"] == "multi_ask" and t["state"]["stage"] == "AWAITING_CONFIRM"
    assert "warranty" in t["reply"] and "2026-12-10 (afternoon)" in t["reply"]
    done = mgr.handle_turn("C-1003", "S1", "Yes, please book it.")
    assert done["reply"].startswith("Done - ") and visit_count(tools) == len(S.VISITS) + 1


def test_ma01_out_of_warranty_the_conditional_booking_is_not_proposed(tools):
    script = [parsed("check_warranty", appliance_id="A-2002"),
              {"action": "check_warranty", "args": {"appliance_id": "A-2002"}},
              {"final": "Your fridge A-2002 is out of warranty."}]
    t = manager(tools, script).handle_turn("C-1001", "S1", "Is my fridge A-2002 still under warranty? If it is, "
                                                           "book a technician for 11 December afternoon.")
    assert "haven't proposed a visit" in t["reply"] and t["state"]["pending_action"] is None
    assert not tools.repo.conn.execute("SELECT COUNT(*) FROM pending_actions").fetchone()[0]


def test_ma02_cancel_and_book_again_is_one_reschedule(tools):
    script = [parsed("cancel_visit", visit_id="V-3002"),                             # as qwen3b parsed it
              {"action": "check_availability", "args": {"date": "2026-12-15", "time_window": "morning"}},
              {"action": "propose_reschedule", "args": {"visit_id": "V-3002", "new_slot_id": "S-20261215-T503-M"}}]
    mgr = manager(tools, script)
    t = mgr.handle_turn("C-1001", "S1", "Cancel my oven visit V-3002 and book the oven again for 15 December "
                                        "morning instead.")
    avail = next(r for r in t["tool_results"] if r["data"].get("slots"))
    assert [s["slot_id"] for s in avail["data"]["slots"]] == ["S-20261215-T503-M"]   # oven technicians only
    assert t["state"]["stage"] == "AWAITING_CONFIRM" and "2026-12-15 (morning)" in t["reply"]
    assert mgr.handle_turn("C-1001", "S1", "Yes, go ahead.")["reply"].startswith("Done - ")
    assert tools.repo.get_visit("C-1001", "V-3002")["date"] == "2026-12-15"


def test_ma03_status_and_warranty_are_both_looked_up(tools):
    script = [parsed("check_warranty", appliance_id="A-2003", visit_id="V-3004"),
              {"action": "get_visit_status", "args": {"visit_id": "V-3004"}},
              {"final": "Visit V-3004 is booked on 2026-12-12 (evening)."},
              {"action": "check_warranty", "args": {"appliance_id": "A-2003"}},
              {"final": "Your AC A-2003 is covered by warranty until 2027-03-31."}]
    t = manager(tools, script).handle_turn("C-1002", "S1", "What's the status of visit V-3004, and is my AC A-2003 "
                                                           "still covered by warranty?")
    assert "2026-12-12" in t["reply"] and "evening" in t["reply"] and "warranty" in t["reply"]
    assert t["state"]["stage"] == "IDLE" and visit_count(tools) == len(S.VISITS)


def test_ma04_warranty_answer_then_ask_before_saving_the_preference(tools):
    p = parsed("faq", appliance_id="A-2007")
    p["memory_candidates"] = [{"key": "preferred_window", "value": "evening", "category": "preference"}]
    script = [p, {"final": "I'm not sure about the warranty."},                     # nudged: look it up first
              {"action": "check_warranty", "args": {"appliance_id": "A-2007"}},
              {"final": "Your fridge A-2007 is under warranty until 2027-04-30."}]
    mgr = manager(tools, script)
    t = mgr.handle_turn("C-1003", "S1", "Is my fridge A-2007 under warranty? Also, I prefer evening visits.")
    assert "under warranty" in t["reply"] and "Shall I remember" in t["reply"]
    assert t["state"]["pending_action"]["tool"] == "memory_save"
    assert not tools.repo.list_memories("C-1003") or all(m["value"] != "evening"
                                                         for m in tools.repo.list_memories("C-1003"))
    pad = tools.repo.conn.execute("SELECT scratchpad_json FROM agent_runs ORDER BY rowid DESC").fetchone()[0]
    assert "you have not checked the warranty yet" in pad
