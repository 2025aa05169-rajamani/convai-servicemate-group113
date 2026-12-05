"""Owner: M2. Schema, format and business-rule validators, prompt loader."""
import json
from datetime import date, datetime

import pytest

from servicemate.conversation.schema import TURNPARSE_EXAMPLE, TurnParse
from servicemate.conversation.validators import (TurnValidator, error_codes, validate_business_rules,
                                                 validate_format)
from servicemate.fakes import FakeRuleRepo
from servicemate.prompts import load_system_prompt

NOW = datetime(2026, 12, 5, 10, 0)          # Saturday 10:00
CUST, OTHER = "C-1001", "C-1002"


@pytest.fixture
def repo():
    return FakeRuleRepo(
        appliances={
            "A-2001": {"customer_id": CUST, "type": "washer"},
            "A-2002": {"customer_id": CUST, "type": "fridge"},
            "A-2004": {"customer_id": CUST, "type": "oven"},
            "A-2003": {"customer_id": OTHER, "type": "ac"},
        },
        visits={
            "V-3001": {"customer_id": CUST, "appliance_id": "A-2002", "status": "scheduled",
                       "date": "2026-12-06", "window": "morning"},       # tomorrow 09:00 -> 23h away
            "V-3002": {"customer_id": CUST, "appliance_id": "A-2004", "status": "scheduled",
                       "date": "2026-12-10", "window": "afternoon"},
            "V-3003": {"customer_id": CUST, "appliance_id": "A-2001", "status": "completed",
                       "date": "2026-11-20", "window": "morning"},
            "V-3004": {"customer_id": OTHER, "appliance_id": "A-2003", "status": "scheduled",
                       "date": "2026-12-12", "window": "evening"},
        })


def tp(intent, missing=(), **slots) -> TurnParse:
    return TurnParse(intent=intent, slots=slots, missing_slots=list(missing))


def codes(parsed, repo, today=NOW, customer=CUST):
    return error_codes(validate_business_rules(parsed, customer, repo, today))


# ----------------------------------------------------------------------------- format
def test_example_in_schema_module_is_valid():
    parsed, err = validate_format(TURNPARSE_EXAMPLE)
    assert err is None and parsed.intent == "book_visit"


@pytest.mark.parametrize("raw,code", [
    ("Sure! Here is the JSON: {\"intent\": \"faq\"}", "JSON_INVALID"),
    ("```json\n{\"intent\": \"faq\"}\n```", "JSON_INVALID"),       # fences are the repair rung's job
    ("{'intent': 'faq'}", "JSON_INVALID"),
    ("[1, 2]", "NOT_OBJECT"),
    ("", "JSON_INVALID"),
    ('{"intent": "booking"}', "SCHEMA"),
    ('{"intent": "book_visit", "slots": {"date": "tomorrow"}}', "SCHEMA"),
    ('{"intent": "book_visit", "slots": {"time_window": "noon"}}', "SCHEMA"),
    ('{"intent": "faq", "reply": "We open at 9"}', "SCHEMA"),       # extra keys forbidden
    ('{"intent": "faq", "missing_slots": ["phone"]}', "SCHEMA"),
])
def test_format_errors(raw, code):
    parsed, err = validate_format(raw)
    assert parsed is None and err.code == code


def test_schema_error_message_names_the_field():
    _, err = validate_format('{"intent": "book_visit", "slots": {"date": "2026-13-01"}}')
    assert "slots.date" in err and "YYYY-MM-DD" in err


def test_secondary_duplicates_removed():
    parsed, _ = validate_format(json.dumps({"intent": "book_visit",
                                            "secondary_intents": ["book_visit", "check_warranty", "check_warranty"]}))
    assert parsed.secondary_intents == ["check_warranty"]


# ----------------------------------------------------------------------------- missing-slot consistency
def test_complete_booking_is_clean(repo):
    assert codes(tp("book_visit", appliance_id="A-2001", date="2026-12-08", time_window="morning"), repo) == []


def test_required_slot_null_but_not_listed(repo):
    assert codes(tp("book_visit", appliance_id="A-2001", time_window="morning"), repo) == ["MISSING_SLOT_NOT_LISTED"]


def test_required_slot_listed_is_fine(repo):
    assert codes(tp("book_visit", missing=["date"], appliance_id="A-2001", time_window="morning"), repo) == []


def test_filled_slot_listed_as_missing(repo):
    p = tp("check_warranty", missing=["appliance_id"], appliance_id="A-2001")
    assert codes(p, repo) == ["MISSING_SLOT_FILLED"]


def test_intents_without_required_slots(repo):
    assert codes(tp("faq"), repo) == []
    assert codes(tp("out_of_scope"), repo) == []


# ----------------------------------------------------------------------------- dates
@pytest.mark.parametrize("d,expected", [
    ("2026-12-05", []),                     # today is allowed
    ("2026-12-04", ["DATE_PAST"]),
    ("2027-01-04", []),                     # exactly 30 days
    ("2027-01-05", ["DATE_TOO_FAR"]),
])
def test_booking_date_window(repo, d, expected):
    assert codes(tp("book_visit", appliance_id="A-2001", date=d, time_window="evening"), repo) == expected


def test_date_rule_ignored_for_status_queries(repo):
    assert codes(tp("visit_status", visit_id="V-3003", date="2026-11-20"), repo) == []


def test_plain_date_accepted_as_today(repo):
    assert codes(tp("book_visit", appliance_id="A-2001", date="2026-12-04", time_window="evening"),
                 repo, today=date(2026, 12, 5)) == ["DATE_PAST"]


# ----------------------------------------------------------------------------- ownership
def test_other_customers_appliance_looks_unknown(repo):
    other = codes(tp("check_warranty", appliance_id="A-2003"), repo)
    unknown = codes(tp("check_warranty", appliance_id="A-9999"), repo)
    assert other == unknown == ["APPLIANCE_NOT_FOUND"]


def test_other_customers_visit_looks_unknown(repo):
    assert codes(tp("visit_status", visit_id="V-3004"), repo) == ["VISIT_NOT_FOUND"]
    assert codes(tp("visit_status", visit_id="V-3004"), repo, customer=OTHER) == []


# ----------------------------------------------------------------------------- visit rules
def test_one_active_visit_per_appliance(repo):
    assert codes(tp("book_visit", appliance_id="A-2002", date="2026-12-08", time_window="morning"),
                 repo) == ["ACTIVE_VISIT_EXISTS"]


def test_cancel_less_than_24h_refused(repo):
    assert codes(tp("cancel_visit", visit_id="V-3001"), repo) == ["CANCEL_TOO_LATE"]


def test_cancel_more_than_24h_ok(repo):
    assert codes(tp("cancel_visit", visit_id="V-3002"), repo) == []


def test_reschedule_respects_24h_and_date_rules(repo):
    p = tp("reschedule", visit_id="V-3001", date="2027-02-01", time_window="morning")
    assert sorted(codes(p, repo)) == ["CANCEL_TOO_LATE", "DATE_TOO_FAR"]


def test_cancel_completed_visit(repo):
    assert codes(tp("cancel_visit", visit_id="V-3003"), repo) == ["VISIT_NOT_ACTIVE"]


# ----------------------------------------------------------------------------- contract class
def test_turn_validator_contract(repo):
    v = TurnValidator(repo)
    parsed, errs = v.parse_and_check("not json", CUST, NOW)
    assert parsed is None and error_codes(errs) == ["JSON_INVALID"]
    parsed, errs = v.parse_and_check(TURNPARSE_EXAMPLE.replace("A-2001", "A-2003"), CUST, NOW)
    assert parsed is not None and error_codes(errs) == ["APPLIANCE_NOT_FOUND"]
    assert all(isinstance(e, str) for e in errs)          # contract: list[str]


# ----------------------------------------------------------------------------- prompt
def test_prompt_v1_fills_date_and_strips_author_note():
    text = load_system_prompt("v1", NOW)
    assert "Today is Saturday 2026-12-05." in text
    assert "{{" not in text and "<!--" not in text and "Owner: M2" not in text


def test_prompt_v1_lists_every_intent_and_slot():
    from servicemate.conversation.schema import INTENTS, SLOT_NAMES
    text = load_system_prompt("v1", NOW)
    assert all(i in text for i in INTENTS) and all(s in text for s in SLOT_NAMES)
