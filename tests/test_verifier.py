"""Owner: M4. Pre-response grounding verifier (Task 6 own improvement)."""
import json

from servicemate.agent.react import ReActAgent
from servicemate.agent.verifier import SAFE_NO_CHANGE, SAFE_UNCHECKED, Verifier, extract_claims
from servicemate.contracts import ToolResult
from servicemate.conversation.manager import ConversationManager
from servicemate.fakes import FakeBudget, FakeLLM, FakeMemory
from servicemate.telemetry.logger import Telemetry

BOOKED = ToolResult(ok=True, data={"visit_id": "V-3007", "appliance_id": "A-2001", "date": "2026-12-14",
                                   "time_window": "morning", "status": "booked",
                                   "done_text": "Done - your technician visit V-3007 for A-2001 is booked on "
                                                "2026-12-14 (morning)."})
DB_ERROR = ToolResult(ok=False, error_code="DB_ERROR", error="The booking system is unavailable right now.")
PROPOSED = ToolResult(ok=True, needs_confirmation=True, pending_token="tok-1",
                      data={"action": "book_visit", "appliance_id": "A-2001", "date": "2026-12-14",
                            "time_window": "morning", "confirm_text": "Shall I go ahead? (yes/no)"})
IN_WARRANTY = ToolResult(ok=True, data={"appliance_id": "A-2001", "type": "washer", "in_warranty": True,
                                        "note": "Covered by warranty."})
OUT_OF_WARRANTY = ToolResult(ok=True, data={"appliance_id": "A-2002", "type": "fridge", "in_warranty": False,
                                            "note": "Out of warranty: standard visit fee $49."})


def kinds(text):
    return [c["kind"] for c in extract_claims(text)]


# ------------------------------------------------------------------ claim extraction
def test_offers_questions_and_negations_are_not_claims():
    assert kinds("Shall I book the 14th for you?") == []
    assert kinds("I can book 2026-12-14 morning for you.") == []
    assert kinds("Nothing was booked. The visit wasn't cancelled.") == []
    assert kinds("If your washer is out of warranty there is a $49 fee.") == []


def test_outcome_sentences_are_claims():
    assert kinds("Your visit V-3007 is booked for 2026-12-14. Visit V-3002 has been cancelled.") == \
        ["booked", "cancelled"]
    assert kinds("I've moved your visit to Monday.") == ["rescheduled"]
    assert kinds("Your fridge is not covered by warranty.") == ["out_of_warranty"]
    assert kinds("Good news, your washer is still covered.") == ["in_warranty"]


# ------------------------------------------------------------------ the three spec cases
def test_fake_booking_with_failed_tool_is_blocked():
    ok, safe = Verifier().check_reply("I have booked your visit for 2026-12-14.", [DB_ERROR])
    assert not ok
    assert "couldn't complete" in safe and "unavailable" in safe and "can't confirm" in safe
    assert "booked your visit" not in safe


def test_real_booking_passes():
    reply = "Your visit V-3007 is booked for 2026-12-14 in the morning."
    assert Verifier().check_reply(reply, [BOOKED]) == (True, reply)


def test_wrong_visit_id_or_date_is_blocked():
    ok, safe = Verifier().check_reply("Your visit V-3008 is booked.", [BOOKED])
    assert not ok and "V-3007" in safe                      # the template states what really happened
    assert not Verifier().check_reply("Your visit is booked for 2026-12-15.", [BOOKED])[0]


# ------------------------------------------------------------------ what supports a claim
def test_pending_proposal_does_not_support_a_booking_claim():
    ok, safe = Verifier().check_reply("Your visit is booked for 2026-12-14.", [PROPOSED])
    assert not ok and safe == SAFE_NO_CHANGE


def test_duplicate_supports_already_booked_and_status_supports_cancelled():
    dup = ToolResult(ok=True, duplicate=True, data={"visit_id": "V-3007", "date": "2026-12-14",
                                                    "done_text": "That visit was already booked."})
    assert Verifier().check_reply("Visit V-3007 is already booked for 2026-12-14.", [dup])[0]
    status = ToolResult(ok=True, data={"visit_id": "V-3005", "status": "cancelled", "date": "2026-12-03"})
    assert Verifier().check_reply("Visit V-3005 was cancelled.", [status])[0]
    assert not Verifier().check_reply("Visit V-3005 is booked.", [status])[0]


def test_warranty_claims_must_match_the_warranty_check():
    v = Verifier()
    assert v.check_reply("Your fridge is out of warranty, so a $49 fee applies.", [OUT_OF_WARRANTY])[0]
    ok, safe = v.check_reply("Good news - your fridge is covered by warranty.", [OUT_OF_WARRANTY])
    assert not ok and "Out of warranty" in safe
    assert not v.check_reply("Your washer is under warranty.", [])[0]   # no check this turn
    assert v.check_reply("Your washer is under warranty.", [IN_WARRANTY, OUT_OF_WARRANTY])[0]


# ------------------------------------------------------------------ the fallback reply
BAD_ARGS = ToolResult(ok=False, error_code="BAD_ARGS", error="unexpected argument(s): ['visit_id: ']")
APPLIANCES = ToolResult(ok=True, data={"appliances": [{"appliance_id": "A-2001", "type": "washer"}]})


def test_blocked_answer_to_a_question_hides_internal_errors_and_does_not_talk_about_changes():
    """RC-06 on Colab: the status lookup failed on a malformed argument name, the reply was blocked, and
    the customer saw the raw validator message plus 'I can't confirm that any change has been made'."""
    ok, safe = Verifier().check_reply("Your washer visit V-3007 is booked for 2026-12-14.",
                                      [BAD_ARGS, APPLIANCES], write=False)
    assert not ok
    assert safe == "I couldn't check that just now: something went wrong on my side. " + SAFE_UNCHECKED
    assert "unexpected argument" not in safe and "change" not in safe


def test_fallback_states_internal_failures_in_plain_words_and_keeps_rule_messages():
    timeout = ToolResult(ok=False, error_code="TIMEOUT", error="TIMEOUT: the booking system is not responding.")
    crash = ToolResult(ok=False, error_code="DB_ERROR", error="Internal error (KeyError).")
    rule = ToolResult(ok=False, error_code="NO_SLOTS", error="No free slots on 2026-12-14.")
    safe = Verifier().check_reply("I have booked your visit.", [timeout, crash, rule])[1]
    assert safe.startswith("I couldn't complete that: the booking system isn't responding right now; "
                           "the booking system is unavailable right now; No free slots on 2026-12-14.")
    assert "TIMEOUT:" not in safe and "KeyError" not in safe and safe.endswith(SAFE_NO_CHANGE)


# ------------------------------------------------------------------ logging + manager wiring
def test_verify_event_passes_strict_schema(tmp_path):
    tel = Telemetry("v1", str(tmp_path), strict=True)
    Verifier(tel).check_reply("Your visit V-3008 is booked.", [BOOKED], session_id="S1", turn=2)
    rec = [json.loads(line) for line in open(tel.path)][-1]
    assert rec["event"] == "verify" and rec["passed"] is False and rec["claims"] == 1
    assert rec["unsupported"] == ["booked:V-3008"] and rec["enforced"] is True
    assert rec["session_id"] == "S1" and rec["turn"] == 2 and "schema_errors" not in rec


def _manager(registry, repo, tel, reply, improvements):
    parse = json.dumps({"intent": "faq", "slots": {}, "missing_slots": [], "secondary_intents": [],
                        "memory_candidates": [], "needs_agent": False})
    llm = FakeLLM([parse, reply])
    mgr = ConversationManager(llm, repo, registry, ReActAgent(llm, registry, tel), FakeMemory(), FakeBudget(),
                              Verifier(tel), tel, {})
    mgr.use_improvements = improvements
    return mgr


def test_manager_enforces_with_improvements_and_only_logs_without(registry, repo, tmp_path):
    claim = "I have booked your visit V-5009 for tomorrow."
    tel = Telemetry("v2", str(tmp_path), strict=True)
    on = _manager(registry, repo, tel, claim, improvements=True).handle_turn("C-1001", "S1", "sort my visit")
    off = _manager(registry, repo, tel, claim, improvements=False).handle_turn("C-1001", "S2", "sort my visit")
    assert "can't confirm" in on["reply"] and "V-5009" not in on["reply"]
    assert off["reply"] == claim                            # verifier OFF: the false success gets through
    verify = [r for r in map(json.loads, open(tel.path)) if r["event"] == "verify"]
    assert [(r["enforced"], r["passed"], r["session_id"]) for r in verify] == [(True, False, "S1"),
                                                                                (False, False, "S2")]


def test_manager_marks_a_status_question_as_not_a_change(registry, log, repo):
    script = [json.dumps({"intent": "visit_status", "slots": {"visit_id": "V-5001"}, "missing_slots": [],
                          "secondary_intents": [], "memory_candidates": [], "needs_agent": True}),
              json.dumps({"action": "get_visit_status", "args": {"visit_id: ": "V-5001"}}),
              json.dumps({"final": "Your visit V-5001 is booked for 2026-12-01."})]
    llm = FakeLLM(script)
    mgr = ConversationManager(llm, repo, registry, ReActAgent(llm, registry, log), FakeMemory(), FakeBudget(),
                              Verifier(), log, {})
    reply = mgr.handle_turn("C-1001", "S1", "When is my fridge visit?")["reply"]
    assert reply.startswith("I couldn't check that just now") and "unexpected argument" not in reply
    assert SAFE_NO_CHANGE not in reply
