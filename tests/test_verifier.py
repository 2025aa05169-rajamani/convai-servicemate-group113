"""Owner: M4. Pre-response grounding verifier (Task 6 own improvement)."""
import json

from servicemate.agent.react import ReActAgent
from servicemate.agent.verifier import (HISTORY_UNCHECKED, SAFE_NO_CHANGE, SAFE_UNCHECKED, Verifier,
                                        extract_claims)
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
              json.dumps({"action": "get_visit_status", "args": {"visit_number": "V-5001"}}),
              json.dumps({"final": "Your visit V-5001 is booked for 2026-12-01."})]
    llm = FakeLLM(script)
    mgr = ConversationManager(llm, repo, registry, ReActAgent(llm, registry, log), FakeMemory(), FakeBudget(),
                              Verifier(), log, {})
    reply = mgr.handle_turn("C-1001", "S1", "When is my fridge visit?")["reply"]
    assert reply.startswith("I couldn't check that just now") and "unexpected argument" not in reply
    assert SAFE_NO_CHANGE not in reply



# ------------------------------------------------------------------ repair history (RC-06)
STATUS_V3007 = ToolResult(ok=True, data={"visit_id": "V-3007", "appliance_id": "A-2001", "status": "booked",
                                         "date": "2026-12-14", "time_window": "morning"})
V3003_EVENT = {"key": "visit_V-3003", "value": "V-3003 completed for A-2001 on 2026-11-20 (morning)",
               "category": "event"}


def test_repair_history_sentences_are_claims_even_when_negated():
    assert kinds("It hasn't been repaired by us before.") == ["never_repaired"]
    assert kinds("We repaired it before, on 2026-11-20.") == ["repaired_before"]
    assert kinds("There is no record of any repairs.") == ["never_repaired"]
    assert kinds("Your past repairs: a bearing replacement.") == ["repaired_before"]
    assert kinds("Has it been repaired before?") == []                     # a question
    assert kinds("We'll fix it before Monday.") == []                      # the future, not history
    assert kinds("If it was serviced before, let me know.") == []          # conditional


def test_invented_no_repair_history_is_replaced_and_the_true_part_kept():
    """Colab RC-06: the agent got V-3007's status after one malformed call, then made up the history."""
    reply = "Your washer visit (visit ID: V-3007) is booked for morning on 2026-12-14. " \
            "It hasn't been repaired by us before."
    ok, safe = Verifier().check_reply(reply, [BAD_ARGS, STATUS_V3007], write=False)
    assert not ok
    assert safe == "Visit V-3007 is booked on 2026-12-14 (morning). " + HISTORY_UNCHECKED
    assert "something went wrong" not in safe and SAFE_UNCHECKED not in safe   # the agent recovered


def test_repair_history_is_supported_by_a_saved_event_or_a_completed_visit():
    v = Verifier()
    claim = "Yes - we repaired it before, on 2026-11-20."
    assert v.check_reply(claim, [], write=False, memory=[V3003_EVENT])[0]
    assert not v.check_reply("Yes - we repaired it before, on 2026-10-02.", [], write=False,
                             memory=[V3003_EVENT])[0]                    # wrong date
    assert not v.check_reply(claim, [], write=False)[0]                  # nothing to back it
    done = ToolResult(ok=True, data={"visit_id": "V-3003", "status": "completed", "date": "2026-11-20"})
    assert v.check_reply(claim, [done], write=False)[0]


def test_no_repair_history_needs_a_full_history_lookup():
    v, claim = Verifier(), "It hasn't been repaired by us before."
    none_done = ToolResult(ok=True, data={"visits": [{"visit_id": "V-3007", "status": "booked"}]})
    one_done = ToolResult(ok=True, data={"visits": [{"visit_id": "V-3003", "status": "completed"}]})
    assert v.check_reply(claim, [none_done], write=False)[0]
    assert not v.check_reply(claim, [one_done], write=False)[0]
    assert not v.check_reply(claim, [STATUS_V3007], write=False, memory=[])[0]   # one visit is not a history


def test_manager_passes_memory_so_a_saved_repair_supports_the_answer(registry, log, repo):
    class EventMemory(FakeMemory):
        def retrieve(self, customer_id, query, k=5, token_cap=300):
            return [{"key": "visit_V-5009", "value": "V-5009 completed for A-1001 on 2026-11-20 (morning)",
                     "category": "event"}]
    answer = "Yes - your washer was repaired before, on 2026-11-20."
    script = [json.dumps({"intent": "visit_status", "slots": {"visit_id": "V-5001"}, "missing_slots": [],
                          "secondary_intents": [], "memory_candidates": [], "needs_agent": True}),
              json.dumps({"final": answer})]
    llm = FakeLLM(script)
    mgr = ConversationManager(llm, repo, registry, ReActAgent(llm, registry, log), EventMemory(), FakeBudget(),
                              Verifier(), log, {})
    assert mgr.handle_turn("C-1001", "S1", "Has my washer been repaired before?")["reply"] == answer


# ------------------------------------------------------------------ saved visit events on question turns
V3007_EVENT = {"key": "visit_V-3007", "value": "V-3007 booked for A-2001 on 2026-12-14 (morning)",
               "category": "event"}


def test_a_saved_visit_event_backs_a_status_answer_but_never_a_change():
    v, reply = Verifier(), "Your washer visit is booked for 2026-12-14 in the morning."
    assert v.check_reply(reply, [APPLIANCES], write=False, memory=[V3007_EVENT])[0]
    assert not v.check_reply(reply, [APPLIANCES], write=True, memory=[V3007_EVENT])[0]   # false success guard
    assert not v.check_reply("Your visit is booked for 2026-12-15.", [], write=False, memory=[V3007_EVENT])[0]
    assert not v.check_reply("Visit V-3007 was cancelled.", [], write=False, memory=[V3007_EVENT])[0]
    cancelled = {**V3007_EVENT, "value": "V-3007 cancelled for A-2001 on 2026-12-14 (morning)"}
    assert v.check_reply("Visit V-3007 was cancelled.", [], write=False, memory=[cancelled])[0]
    preference = {"key": "preferred_window", "value": "V-3007 booked", "category": "preference"}
    assert not v.check_reply("Visit V-3007 is booked.", [], write=False, memory=[preference])[0]


def test_colab_run5_rc06_keeps_the_remembered_date_and_drops_the_invented_repair():
    """T4 run: get_visit_status failed on a bad argument, the agent fetched appliances and answered
    with the right date (known only from memory) plus an unsupported 'repaired before'."""
    reply = "Your washer visit is booked for 2026-12-14 in the morning. Yes, it was repaired by us before."
    ok, safe = Verifier().check_reply(reply, [BAD_ARGS, APPLIANCES], write=False, memory=[V3007_EVENT])
    assert not ok
    assert safe == "Visit V-3007 is booked on 2026-12-14 (morning). " + HISTORY_UNCHECKED


def test_colab_run6_rc06_says_the_visit_was_not_checked_as_well_as_the_history():
    """T4 run 6: the agent only fetched the appliance list, then invented both the visit and a repair.
    The safe reply must not answer the history half alone and skip 'when is my washer visit?'."""
    reply = "Your washer visit is booked for 2026-12-14. Yes, it was repaired by us before."
    ok, safe = Verifier().check_reply(reply, [APPLIANCES], write=False, memory=[])
    assert not ok
    assert safe == SAFE_UNCHECKED + " " + HISTORY_UNCHECKED


def test_history_alone_blocked_on_a_question_gives_only_the_history_line():
    ok, safe = Verifier().check_reply("Yes, it was repaired by us before.", [APPLIANCES], write=False)
    assert not ok and safe == HISTORY_UNCHECKED


HISTORY_A2001 = ToolResult(ok=True, data={"appliance_id": "A-2001", "type": "washer", "visits": [
    {"visit_id": "V-3003", "status": "completed", "date": "2026-11-20", "time_window": "morning",
     "issue": "drum bearing noise (bearing replaced)", "appliance_id": "A-2001"},
    {"visit_id": "V-3007", "status": "booked", "date": "2026-12-14", "time_window": "morning",
     "issue": "grinding noise", "appliance_id": "A-2001"}]})


def test_repair_claim_backed_by_the_visit_history_passes():
    reply = "Your washer visit V-3007 is booked on 2026-12-14. Yes, we repaired it before, on 2026-11-20."
    assert Verifier().check_reply(reply, [HISTORY_A2001], write=False)[0]


def test_colab_run8_rc06_invented_no_repair_is_replaced_by_the_real_history():
    """T4 run 8: the agent checked V-3007 and then said the washer had never been repaired."""
    reply = "Your washer visit V-3007 is booked on 2026-12-14 (morning). It hasn't been repaired by us before."
    ok, safe = Verifier().check_reply(reply, [STATUS_V3007, HISTORY_A2001], write=False)
    assert not ok
    assert safe == ("Visit V-3007 is booked on 2026-12-14 (morning). A-2001 has been repaired before: "
                    "V-3003 on 2026-11-20 - drum bearing noise (bearing replaced).")
    assert HISTORY_UNCHECKED not in safe


def test_no_repairs_on_record_backs_never_repaired():
    empty = ToolResult(ok=True, data={"appliance_id": "A-2002", "type": "fridge", "visits": []})
    assert Verifier().check_reply("It has never been repaired before.", [empty], write=False)[0]
    ok, safe = Verifier().check_reply("Yes, it was repaired by us before.", [empty], write=False)
    assert not ok and safe == "A-2002 has no earlier repairs on record."
