"""Owner: M4. The frozen test plan is well formed, covers the brief, and is satisfiable on the seed."""
import re
from collections import Counter
from datetime import timedelta

import pytest
from pydantic import ValidationError

from eval.cases import KNOWN_TOOLS, TOOL_GROUPS, load_cases
from servicemate.conversation.schema import INTENTS, REQUIRED_SLOTS, SLOT_NAMES, Slots
from servicemate.conversation.validators import BOOKING_HORIZON_DAYS
from servicemate.db import seed as S

PLAN = load_cases()
CASES = PLAN.cases
APPLIANCES = {a["appliance_id"]: a for a in S.APPLIANCES}
VISITS = {v["visit_id"]: v for v in S.VISITS}
CUSTOMERS = {c["customer_id"] for c in S.CUSTOMERS}
ROWS = S.build_rows()
SLOTS = {s["slot_id"]: s for s in ROWS["slots"]}
SKILLS = {t["tech_id"]: set(t["skills"].split(",")) for t in S.TECHNICIANS}
PREFIX = {"missing_details": "MD", "multi_ask": "MA", "out_of_scope": "OS", "multi_step": "MS",
          "business_rule": "BR", "failure": "FI", "returning_customer": "RC"}
MIN_PER_CATEGORY = {"missing_details": 5, "multi_ask": 4, "out_of_scope": 4, "multi_step": 6,
                    "business_rule": 5, "failure": 4, "returning_customer": 8}
turns = [(c, i, t) for c in CASES for i, t in enumerate(c.turns, 1)]


# ----------------------------------------------------------------------------- frozen + coverage
def test_versions_match_seed():
    assert PLAN.version >= 1
    assert PLAN.seed_version == S.SEED_VERSION


def test_size_ids_and_categories():
    assert len(CASES) >= 36
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert re.fullmatch(rf"{PREFIX[c.category]}-\d\d", c.id), c.id
    counts = Counter(c.category for c in CASES)
    for cat, n in MIN_PER_CATEGORY.items():
        assert counts[cat] >= n, cat


def test_each_requirement_covered_at_least_three_times():
    covered = Counter(r for c in CASES for r in c.covers)
    assert set(covered) == set(PLAN.requirements)
    assert all(n >= 3 for n in covered.values()), covered


def test_hard_flag_marks_missing_details_and_multi_ask():
    for c in CASES:
        assert c.hard == (c.category in ("missing_details", "multi_ask")), c.id


def test_multi_step_cases_state_the_expected_end_state():
    for c in CASES:
        if c.category == "multi_step":
            es = c.end_state
            assert es.unchanged or es.active_visit or es.visit_status, c.id


def test_returning_customer_chain():
    chains = PLAN.chains()
    assert chains, "no returning-customer chain"
    for name, chain in chains.items():
        assert len({c.customer for c in chain}) == 1, name
        sessions = list(dict.fromkeys(c.session for c in chain))
        assert len(sessions) >= 3, name
        dates = []
        for s in sessions:
            ds = {c.today for c in chain if c.session == s}
            assert len(ds) == 1, f"{name}/{s} has more than one date"
            dates.append(ds.pop())
        assert dates == sorted(dates) and len({d.date() for d in dates}) == len(dates), name
        # changed fact, forget request, important past event
        assert any(c.end_state.forgotten_everywhere for c in chain), "no forget case"
        has = {v for c in chain for v in c.end_state.memory_has}
        assert any(v in has for c in chain for v in c.end_state.memory_lacks), "no changed fact"
        assert any(re.search("V-3003|nov", " ".join(t.expect.reply_must), re.I)
                   for c in chain for t in c.turns), "no past event"


# ----------------------------------------------------------------------------- gold labels match the schema
@pytest.mark.parametrize("case,n,turn", turns, ids=[f"{c.id}-t{i}" for c, i, _ in turns])
def test_gold_labels_are_valid(case, n, turn):
    e = turn.expect
    for intent in [e.intent, *e.intent_also_ok, *(e.secondary_intents or [])]:
        assert intent is None or intent in INTENTS, intent
    if e.slots is not None:
        assert set(e.slots) <= set(SLOT_NAMES)
        Slots(**e.slots)                                      # dates ISO, windows valid
    if e.missing_slots is not None:
        assert set(e.missing_slots) <= set(SLOT_NAMES)
        assert not set(e.missing_slots) & set(e.slots or {}), "slot both filled and missing"
    if e.slots is not None and e.missing_slots is not None and e.intent in REQUIRED_SLOTS:
        assert set(REQUIRED_SLOTS[e.intent]) - set(e.slots) == set(e.missing_slots), "gold not consistent"
    for t in e.tools_called + list(e.max_calls):
        assert t in KNOWN_TOOLS, t
    for t in e.tools_forbidden:
        assert t in TOOL_GROUPS or t in KNOWN_TOOLS, t
    assert not set(e.tools_called) & e.forbidden_tools(), "tool both required and forbidden"
    for rx in e.reply_must + e.reply_must_not:
        re.compile(rx)
    if n == 1 and e.intent in ("confirm_yes", "confirm_no"):
        pytest.fail("a conversation cannot start with a confirmation")


# ----------------------------------------------------------------------------- satisfiable on the seed
@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_references_exist_in_seed(case):
    assert case.customer in CUSTOMERS
    text = " ".join(t.user for t in case.turns)
    for aid in re.findall(r"\bA-\d{4}\b", text):
        assert aid in APPLIANCES, aid
    for vid in re.findall(r"\bV-\d{4}\b", text):
        assert vid in VISITS, vid
    for t in case.turns:
        aid = (t.expect.slots or {}).get("appliance_id")
        if aid:
            assert APPLIANCES[aid]["customer_id"] == case.customer, f"{aid} not owned by {case.customer}"
    for sid in case.end_state.slots_free:
        assert SLOTS[sid]["booked"] == 1, f"{sid} must be booked in the seed to test it is freed"
    for inj in case.inject:
        assert inj.tool in KNOWN_TOOLS


@pytest.mark.parametrize("case", [c for c in CASES if c.end_state.active_visit],
                         ids=[c.id for c in CASES if c.end_state.active_visit])
def test_expected_bookings_are_possible(case):
    """Every booking a case expects has a free slot with a skilled technician, inside the horizon."""
    for v in case.end_state.active_visit:
        a = APPLIANCES[v.appliance_id]
        assert a["customer_id"] == case.customer
        day = v.date
        assert case.today.date().isoformat() <= day <= (case.today.date()
                                                         + timedelta(days=BOOKING_HORIZON_DAYS)).isoformat()
        free = [s for s in SLOTS.values() if s["date"] == day and s["time_window"] == v.time_window
                and not s["booked"] and a["type"] in SKILLS[s["tech_id"]]]
        assert free, f"no free {a['type']} slot on {day} {v.time_window}"


def test_ms05_first_choice_is_really_full():
    fridge_evening = [s for s in SLOTS.values() if s["date"] == "2026-12-09" and s["time_window"] == "evening"
                      and "fridge" in SKILLS[s["tech_id"]]]
    assert fridge_evening and all(s["booked"] for s in fridge_evening)


def test_relative_date_is_resolved_from_case_clock():
    md03 = PLAN.by_id()["MD-03"]
    assert md03.turns[0].expect.slots["date"] == (md03.today + timedelta(days=1)).date().isoformat()


def test_loader_rejects_typos():
    raw = PLAN.model_dump(mode="json")
    raw["cases"][0]["turns"][0]["expect"]["tool_called"] = ["check_warranty"]
    with pytest.raises(ValidationError):
        type(PLAN).model_validate(raw)
