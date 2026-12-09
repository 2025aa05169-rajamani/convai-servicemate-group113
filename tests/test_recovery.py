"""Owner: M2. Recovery ladder (retry -> repair -> clarify) and deterministic repair."""
import json
from datetime import date, datetime

import pytest

from servicemate.conversation.recovery import RecoveryLadder, repair
from servicemate.conversation.validators import TurnValidator, validate_format
from servicemate.fakes import FakeLLM, FakeRuleRepo, ListLog

NOW = datetime(2026, 12, 5, 10, 0)          # Saturday
CUST = "C-1001"
MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "book my washer tomorrow morning"}]

GOOD = json.dumps({"intent": "book_visit",
                   "slots": {"appliance_id": "A-2001", "date": "2026-12-06", "time_window": "morning",
                             "visit_id": None, "issue": None},
                   "missing_slots": [], "secondary_intents": [], "memory_candidates": [], "needs_agent": True})


@pytest.fixture
def repo():
    return FakeRuleRepo(
        appliances={"A-2001": {"customer_id": CUST}, "A-2002": {"customer_id": CUST}},
        visits={"V-3001": {"customer_id": CUST, "appliance_id": "A-2002", "status": "booked",
                           "date": "2026-12-06", "time_window": "morning"}})


def ladder(repo, scripted, **kw):
    llm, log = FakeLLM(scripted), ListLog()
    return RecoveryLadder(llm, TurnValidator(repo), log, **kw), llm, log


def recovery_events(log):
    return [(e["rung"], e["success"]) for e in log.events if e["event"] == "recovery"]


# ----------------------------------------------------------------------------- ladder
def test_valid_first_time_no_llm_call(repo):
    lad, llm, log = ladder(repo, ["unused"])
    out = lad.handle(MSGS, GOOD, CUST, NOW)
    assert out.action == "proceed" and out.rung is None and llm.calls == []
    assert log.events[0]["event"] == "validation" and log.events[0]["ok"] is True


def test_retry_fixes_it(repo):
    lad, llm, log = ladder(repo, [GOOD])
    out = lad.handle(MSGS, "I'll book that for you!", CUST, NOW)
    assert out.action == "proceed" and out.rung == "retry" and out.llm_calls == 1
    assert out.extra_tokens_in > 0 and out.initial_codes == ["JSON_INVALID"]
    sent, kw = llm.calls[0]
    assert kw["temperature"] == 0.0 and kw["purpose"] == "recovery"
    assert "JSON_INVALID" in sent[-1]["content"] and sent[-2]["role"] == "assistant"
    assert recovery_events(log) == [("repair", False), ("retry", True)]    # nothing to repair: no JSON


def test_repair_after_failed_retry(repo):
    fenced = "```json\n" + GOOD.replace('"2026-12-06"', '"tomorrow"') + "\n```"
    lad, _, log = ladder(repo, ["still not json"], order=("retry", "repair"))
    out = lad.handle(MSGS, fenced, CUST, NOW)
    assert out.action == "proceed" and out.rung == "repair"
    assert out.parsed.slots.date == "2026-12-06"
    assert recovery_events(log) == [("retry", False), ("repair", True)]


def test_clarify_when_everything_fails(repo):
    lad, _, log = ladder(repo, ["nope"])
    out = lad.handle(MSGS, "nope", CUST, NOW)
    assert out.action == "clarify" and out.rung == "clarify" and out.parsed is None
    assert "What would you like to do" in out.message
    assert recovery_events(log) == [("repair", False), ("retry", False), ("repair", False), ("clarify", True)]


def test_default_order_repairs_first_and_saves_the_llm_call(repo):
    lad, llm, log = ladder(repo, [GOOD])
    out = lad.handle(MSGS, "```json\n" + GOOD + "\n```", CUST, NOW)
    assert out.rung == "repair" and llm.calls == [] and recovery_events(log) == [("repair", True)]


def test_default_order_repairs_a_fenced_retry_answer(repo):
    """phi-3.5-mini fences every answer, including the retry: the last repair rescues it."""
    lad, llm, log = ladder(repo, ["```json\n" + GOOD + "\n```"])
    out = lad.handle(MSGS, "Sure, booking it now.", CUST, NOW)
    assert out.action == "proceed" and out.rung == "repair" and out.llm_calls == 1
    assert recovery_events(log) == [("repair", False), ("retry", False), ("repair", True)]


def test_missing_slot_inconsistency_is_repaired(repo):
    bad = json.dumps({"intent": "book_visit", "slots": {"appliance_id": "A-2001"}, "missing_slots": []})
    lad, llm, log = ladder(repo, ["unused"])
    out = lad.handle(MSGS, bad, CUST, NOW)
    assert llm.calls == [] and recovery_events(log) == [("repair", True)]   # derivable: no LLM retry
    assert out.rung == "repair" and out.action == "clarify" and out.reason == "missing"
    assert out.parsed.missing_slots == ["date", "time_window"]
    assert "the day you would like and a time window" in out.message


def test_logs_have_codes_not_text(repo):
    lad, _, log = ladder(repo, ["nope"])
    lad.handle(MSGS, "my phone is 555-1234", CUST, NOW, case_id="T-1")
    dumped = json.dumps(log.events)
    assert "555" not in dumped and all(e["case_id"] == "T-1" for e in log.events)


# ----------------------------------------------------------------------------- business routing (no LLM)
def test_business_refusal_skips_ladder(repo):
    raw = json.dumps({"intent": "cancel_visit", "slots": {"visit_id": "V-3001"}, "needs_agent": True})
    lad, llm, _ = ladder(repo, ["unused"])
    out = lad.handle(MSGS, raw, CUST, NOW)
    assert out.action == "refuse" and llm.calls == [] and "24 hours" in out.message


def test_active_visit_refusal_mentions_existing_visit(repo):
    raw = json.dumps({"intent": "book_visit",
                      "slots": {"appliance_id": "A-2002", "date": "2026-12-08", "time_window": "morning"}})
    out = ladder(repo, ["unused"])[0].handle(MSGS, raw, CUST, NOW)
    assert out.action == "refuse" and "V-3001" in out.message and "reschedule" in out.message


def test_unknown_appliance_asks_user(repo):
    raw = json.dumps({"intent": "check_warranty", "slots": {"appliance_id": "A-7777"}})
    out = ladder(repo, ["unused"])[0].handle(MSGS, raw, CUST, NOW)
    assert out.action == "clarify" and "couldn't find that appliance" in out.message


def test_past_date_asks_user(repo):
    raw = GOOD.replace("2026-12-06", "2026-12-01")
    out = ladder(repo, ["unused"])[0].handle(MSGS, raw, CUST, NOW)
    assert out.action == "clarify" and "already passed" in out.message


def test_valid_parse_with_missing_slots_asks_for_them(repo):
    raw = json.dumps({"intent": "cancel_visit", "missing_slots": ["visit_id"]})
    out = ladder(repo, ["unused"])[0].handle(MSGS, raw, CUST, NOW)
    assert out.action == "clarify" and out.message == (
        "To cancel the visit, I still need the visit ID from your booking confirmation.")


# ----------------------------------------------------------------------------- deterministic repair
def fixed(raw, today=date(2026, 12, 5)):
    out = repair(raw, today)
    return None if out is None else validate_format(out)[0]


@pytest.mark.parametrize("raw", [
    'Here you go: {"intent": "faq"} hope that helps',
    "```\n{\"intent\": \"faq\",}\n```",
    "{'intent': 'faq', 'needs_agent': False}",
    '{"intent": "faq", "needs_agent": False, "slots": {"date": None}}',
])
def test_repair_extracts_and_loosens_json(raw):
    assert fixed(raw).intent == "faq"


@pytest.mark.parametrize("intent,expected", [
    ("Booking", "book_visit"), ("cancel visit", "cancel_visit"), ("check-warranty", "check_warranty"),
    ("small talk", "chitchat"), ("yes", "confirm_yes"),
])
def test_repair_intent_synonyms(intent, expected):
    assert fixed(json.dumps({"intent": intent})).intent == expected


def test_repair_quotes_bare_enum_values():
    """qwen2.5-3B + prompt v1 wrote {"intent": check_warranty, ...} (17/52 cases on the GPU run)."""
    p = fixed('{"intent": check_warranty, "slots": {"appliance_id": "A-2002", "time_window": morning}, '
              '"secondary_intents": [book_visit, faq], "memory_candidates": [{"key": "k", "value": "v", '
              '"category": preference}], "needs_agent": true}')
    assert (p.intent, p.slots.time_window, p.secondary_intents) == ("check_warranty", "morning", ["book_visit", "faq"])
    assert p.memory_candidates[0].category == "preference"


def test_repair_leaves_enum_words_inside_strings_alone():
    p = fixed('{"intent": book_visit, "slots": {"issue": "noisy in the morning, loud"}}')
    assert p.intent == "book_visit" and p.slots.issue == "noisy in the morning, loud"


def test_repair_does_not_quote_unknown_bare_words():
    assert repair('{"intent": order_pizza}', date(2026, 12, 5)) is None


def test_repair_unknown_intent_gives_up():
    assert repair('{"intent": "order_pizza"}', date(2026, 12, 5)) is None


@pytest.mark.parametrize("value,expected", [
    ("2026-12-7", "2026-12-07"), ("2026/12/07", "2026-12-07"), ("2026-12-07T10:00", "2026-12-07"),
    ("today", "2026-12-05"), ("tomorrow", "2026-12-06"), ("day after tomorrow", "2026-12-07"),
    ("Friday", "2026-12-11"), ("next monday", "2026-12-07"), ("Saturday", "2026-12-12"),
    ("07/12/2026", None), ("sometime soon", None), ("2026-02-30", None),
])
def test_repair_dates(value, expected):
    p = fixed(json.dumps({"intent": "book_visit", "slots": {"date": value}}))
    assert p.slots.date == expected
    assert ("date" in p.missing_slots) == (expected is None)


@pytest.mark.parametrize("value,expected", [
    ("Morning", "morning"), ("AM", "morning"), ("after lunch", "afternoon"), ("2 pm", "afternoon"),
    ("evening slot", "evening"), ("night", "evening"), ("whenever", None),
])
def test_repair_time_window(value, expected):
    assert fixed(json.dumps({"intent": "book_visit", "slots": {"time_window": value}})).slots.time_window == expected


def test_repair_flattened_slots_and_junk_keys():
    p = fixed(json.dumps({"intent": "check_warranty", "appliance_id": "A-2001", "reply": "x",
                          "slots": {"colour": "red"}, "missing_slots": ["appliance_id", "phone"]}))
    assert p.slots.appliance_id == "A-2001" and p.missing_slots == []


def test_repair_placeholder_values_become_null():
    p = fixed(json.dumps({"intent": "visit_status", "slots": {"visit_id": "N/A"}}))
    assert p.slots.visit_id is None and p.missing_slots == ["visit_id"]


def test_repair_needs_agent_and_memory():
    p = fixed(json.dumps({"intent": "memory_update", "needs_agent": "no",
                          "memory_candidates": [{"key": "preferred_window", "value": "morning", "category": "pref"},
                                                {"key": "", "value": "x"}, "junk"]}))
    assert p.needs_agent is False
    assert [(m.key, m.category) for m in p.memory_candidates] == [("preferred_window", "preference")]
    assert fixed('{"intent": "book_visit"}').needs_agent is True


def test_outcome_reasons(repo):
    lad = ladder(repo, ["nope"])[0]
    assert lad.handle(MSGS, GOOD, CUST, NOW).reason == "ok"
    assert lad.handle(MSGS, GOOD.replace("2026-12-06", "2026-12-01"), CUST, NOW).reason == "rule"
    assert lad.handle(MSGS, "nope", CUST, NOW).reason == "unparseable"
    cancel = json.dumps({"intent": "cancel_visit", "slots": {"visit_id": "V-3001"}})
    out = lad.handle(MSGS, cancel, CUST, NOW)
    assert (out.action, out.reason) == ("refuse", "rule")


def test_log_fields_on_every_event(repo):
    lad, _, log = ladder(repo, ["nope"])
    lad.handle(MSGS, "nope", CUST, NOW, case_id="T-2", prompt_version="v1", session_id="S9")
    assert log.events and all(e["prompt_version"] == "v1" and e["session_id"] == "S9" for e in log.events)


def test_retry_uses_recovery_generation_settings(repo):
    lad, llm, _ = ladder(repo, [GOOD])
    lad.handle(MSGS, "not json", CUST, NOW)
    kw = llm.calls[0][1]
    assert (kw["purpose"], kw["temperature"], kw["json_mode"]) == ("recovery", 0.0, True)
