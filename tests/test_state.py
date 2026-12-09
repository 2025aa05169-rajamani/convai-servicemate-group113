"""Owner: M3. Task 4a: conversation state, its transitions and persistence."""
from datetime import datetime

import pytest

from servicemate.conversation.state import ConversationState, PendingAction, Stage

NOW = datetime(2026, 12, 3, 10, 0)


def test_allowed_and_blocked_moves():
    s = ConversationState(customer_id="C-1001", session_id="S1")
    s.move_to(Stage.COLLECTING)
    s.move_to(Stage.AWAITING_CONFIRM)
    s.move_to(Stage.EXECUTING)
    s.move_to(Stage.IDLE)
    with pytest.raises(ValueError):
        s.move_to(Stage.EXECUTING)          # a change can only run after a confirmation step


def test_state_survives_a_restart(repo):
    s = ConversationState(customer_id="C-1001", session_id="S1", turn_no=1)
    s.slots["appliance_id"] = "A-1001"
    s.add_turn("book my washer", "Which date?")
    s.move_to(Stage.COLLECTING)
    s.save(repo, NOW)
    again = ConversationState.load(repo, "C-1001", "S1", NOW)       # a new program would do exactly this
    assert again.slots == {"appliance_id": "A-1001"} and again.stage == Stage.COLLECTING
    assert again.history[0]["content"] == "book my washer"
    assert repo._one("SELECT COUNT(*) AS n FROM state_history WHERE session_id = 'S1'")["n"] == 1


def test_expired_confirmation_is_dropped_on_load(repo):
    s = ConversationState(customer_id="C-1001", session_id="S1", stage=Stage.AWAITING_CONFIRM,
                          pending_action=PendingAction(tool="book_visit", args={}, token="t",
                                                       expires_at="2026-12-03T10:10:00"))
    s.save(repo, NOW)
    later = ConversationState.load(repo, "C-1001", "S1", datetime(2026, 12, 3, 11, 0))
    assert later.pending_action is None and later.stage == Stage.IDLE


def test_another_customer_cannot_load_the_session(repo):
    ConversationState(customer_id="C-1001", session_id="S1").save(repo, NOW)
    fresh = ConversationState.load(repo, "C-1002", "S1", NOW)
    assert fresh.customer_id == "C-1002" and fresh.history == []


def test_scrub_removes_a_value_everywhere_in_the_state():
    s = ConversationState(customer_id="C-1001", session_id="S1", summary="Customer wants SMS updates")
    s.add_turn("contact me by SMS", "Shall I remember: contact_channel = sms?")
    s.scrub("sms")
    assert "sms" not in s.model_dump_json().lower()
