"""Owner: M4. Details the parse model filled in that the customer never gave (Colab run 13: MD-05, RC-02)."""
import pytest

from servicemate.conversation.manager import said_memories
from servicemate.conversation.schema import MemoryCandidate
from tests.test_seed_with_tools import manager, parsed, tools  # noqa: F401 - tools is a fixture


def mem(key, value, category="preference"):
    return MemoryCandidate(key=key, value=value, category=category)


def with_memory(intent, *items):
    p = parsed(intent)
    p["memory_candidates"] = [{"key": k, "value": v, "category": c} for k, v, c in items]
    return p


# ------------------------------------------------------------------ appliance (MD-05)
def test_md05_a_guessed_appliance_is_asked_for(tools):
    # C-1003 has a washer and a fridge; the parse picked the washer for "it".
    mgr = manager(tools, [parsed("check_warranty", appliance_id="A-2006")])
    t = mgr.handle_turn("C-1003", "S1", "Is it still under warranty?")
    assert t["route"] == "clarify" and "A-2006" in t["reply"] and "A-2007" in t["reply"]
    assert not any("in_warranty" in r["data"] for r in t["tool_results"])      # no warranty lookup


@pytest.mark.parametrize("text", ["Is my washing machine still under warranty?",
                                  "Is A-2006 still under warranty?"])
def test_an_appliance_named_by_type_or_id_is_kept(tools, text):
    mgr = manager(tools, [parsed("check_warranty", appliance_id="A-2006"),
                          {"action": "check_warranty", "args": {"appliance_id": "A-2006"}},
                          {"final": "Your washer A-2006 is under warranty until 2028-01-09."}])
    t = mgr.handle_turn("C-1003", "S1", text)
    assert t["route"] == "agent" and "2028-01-09" in t["reply"]


def test_an_appliance_given_earlier_is_still_known(tools):
    mgr = manager(tools, [parsed("book_visit", appliance_id="A-2007"),
                          parsed("book_visit", appliance_id="A-2007", date="2026-12-09")])
    first = mgr.handle_turn("C-1003", "S1", "Book a repair for my fridge A-2007.")
    assert first["route"] == "clarify"
    t = mgr.handle_turn("C-1003", "S1", "On 9 December please.")
    assert t["route"] == "clarify" and "time window" in t["reply"] and "appliance" not in t["reply"]


# ------------------------------------------------------------------ memory (RC-02)
def test_rc02_saved_details_copied_by_the_parse_are_not_offered_and_the_gate_code_is(tools):
    script = [with_memory("memory_update", ("contact_channel", "sms", "preference"),
                          ("preferred_window", "morning", "preference"))]
    t = manager(tools, script).handle_turn("C-1001", "S1",
                                           "Also, my building's gate code is 4471, the technician will need it.")
    assert t["route"] == "memory"
    assert t["reply"] == "Shall I remember: access_notes = gate code 4471? (yes/no)"


@pytest.mark.parametrize("text,items,keys", [
    ("I prefer technician visits in the morning, and please contact me by SMS.",
     [mem("preferred_window", "morning"), mem("contact_channel", "sms")], ["preferred_window", "contact_channel"]),
    ("Actually, evenings suit me better now.", [mem("preferred_window", "evening")], ["preferred_window"]),
    ("Please text me instead.", [mem("contact_channel", "sms")], ["contact_channel"]),
    ("Actually, evenings suit me better now.", [mem("preferred_window", "evening"), mem("contact_channel", "sms")],
     ["preferred_window"]),
    ("Park in bay 12 near the lift.", [mem("access_notes", "park in bay 12", "profile")], ["access_notes"]),
    ("Thanks!", [mem("access_notes", "gate code 4471", "profile")], []),
    ("The door code is 9902.", [], ["access_notes"]),
])
def test_only_details_the_message_states_are_kept(text, items, keys):
    assert [c.key for c in said_memories(items, text)] == keys


def test_a_forget_request_never_uses_copied_details(tools):
    script = [with_memory("forget", ("contact_channel", "sms", "preference"))]
    t = manager(tools, script).handle_turn("C-1001", "S1", "Please forget that.")
    assert t["reply"] == "Which saved detail would you like me to forget?"
