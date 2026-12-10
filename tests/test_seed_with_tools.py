"""Owner: M4. The seed works with M1's real Repo and ToolRegistry: every situation the test plan
relies on (free and full slots, warranty states, the 24-hour rule, ownership, one active visit,
idempotent writes) is produced by the actual tools, not only by M2's parse-time validators."""
import pytest

from servicemate.db import seed as S
from servicemate.fakes import ListLog
from servicemate.tools.registry import ToolRegistry


@pytest.fixture
def tools():
    repo = S.fresh_repo()
    reg = ToolRegistry(repo, ListLog(), now_fn=lambda: S.DEFAULT_TODAY)
    yield reg
    repo.conn.close()


def call(reg, name, customer, token=None, **args):
    return reg.call(name, args, customer_id=customer, confirmed_token=token)


def visit_count(reg):
    return reg.repo.conn.execute("SELECT COUNT(*) FROM visits").fetchone()[0]


def test_seed_loads_through_m1_repo(tools):
    assert visit_count(tools) == len(S.VISITS)
    assert tools.repo.conn.execute("SELECT COUNT(*) FROM slots").fetchone()[0] == len(S.build_rows()["slots"])


def test_ms01_full_booking_is_possible_and_idempotent(tools):
    av = call(tools, "check_availability", "C-1001", date="2026-12-09", time_window="morning",
              appliance_type="washer")
    assert av.ok and av.data["slots"]
    prop = call(tools, "propose_booking", "C-1001", appliance_id="A-2001",
                slot_id=av.data["slots"][0]["slot_id"], issue="won't drain")
    assert prop.ok and prop.needs_confirmation and prop.pending_token
    assert visit_count(tools) == len(S.VISITS)                       # proposing changes nothing
    first = call(tools, "book_visit", "C-1001", token=prop.pending_token)
    again = call(tools, "book_visit", "C-1001", token=prop.pending_token)   # FI-04 double submit
    assert first.ok and not first.duplicate
    assert again.ok and again.duplicate and again.data["visit_id"] == first.data["visit_id"]
    assert visit_count(tools) == len(S.VISITS) + 1


@pytest.mark.parametrize("customer,tool,args,code", [
    ("C-1001", "propose_booking", {"appliance_id": "A-2002", "slot_id": "S-20261215-T502-M"},
     "RULE_ACTIVE_VISIT_EXISTS"),                                        # BR-02 (needs status 'booked')
    ("C-1001", "propose_cancel", {"visit_id": "V-3001"}, "RULE_CANCEL_24H"),          # BR-03
    ("C-1001", "propose_cancel", {"visit_id": "V-3004"}, "NOT_OWNER"),                # BR-04
    ("C-1001", "check_warranty", {"appliance_id": "A-2003"}, "NOT_OWNER"),            # OS-04
    ("C-1003", "check_availability", {"date": "2026-12-01", "time_window": "morning"},
     "RULE_DATE_IN_PAST"),                                               # BR-05
    ("C-1003", "check_availability", {"date": "2026-12-09", "time_window": "evening",
                                      "appliance_type": "fridge"}, "NO_SLOTS"),         # MS-05 first choice
    ("C-1003", "check_availability", {"date": "2026-12-08"}, "NO_SLOTS"),               # fully booked day
])
def test_rules_fire_on_seed(tools, customer, tool, args, code):
    res = call(tools, tool, customer, **args)
    assert not res.ok and res.error_code == code, res


@pytest.mark.parametrize("customer,tool,args", [
    ("C-1001", "propose_cancel", {"visit_id": "V-3002"}),                               # MS-02
    ("C-1002", "propose_reschedule", {"visit_id": "V-3004", "new_slot_id": "S-20261214-T502-M"}),  # MS-03
    ("C-1003", "check_availability", {"date": "2026-12-09", "time_window": "morning",
                                      "appliance_type": "fridge"}),                    # MS-05 second choice
])
def test_allowed_actions_on_seed(tools, customer, tool, args):
    res = call(tools, tool, customer, **args)
    assert res.ok, res


@pytest.mark.parametrize("appliance,in_warranty", [
    ("A-2001", True), ("A-2002", False), ("A-2004", True), ("A-2005", False), ("A-2007", True), ("A-2008", False),
])
def test_warranty_states(tools, appliance, in_warranty):
    owner = next(a["customer_id"] for a in S.APPLIANCES if a["appliance_id"] == appliance)
    res = call(tools, "check_warranty", owner, appliance_id=appliance)
    assert res.ok and res.data["in_warranty"] is in_warranty


def test_ms06_customer_has_exactly_one_oven(tools):
    res = call(tools, "get_customer_appliances", "C-1004")
    assert [a["appliance_id"] for a in res.data["appliances"] if a["type"] == "oven"] == ["A-2009"]


def test_rc06_visit_history_shows_the_washers_past_repair(tools):
    """RC-06: "has that washer been repaired by you before?" - V-3003, completed 2026-11-20, bearing replaced."""
    h = call(tools, "get_visit_history", "C-1001", appliance_id="A-2001")
    assert h.ok and h.data["appliance_id"] == "A-2001"
    done = [v for v in h.data["visits"] if v["status"] == "completed"]
    assert [(v["visit_id"], v["date"]) for v in done] == [("V-3003", "2026-11-20")]
    assert "bearing" in done[0]["issue"]


def test_visit_history_only_for_the_customers_own_appliance(tools):
    assert call(tools, "get_visit_history", "C-1001", appliance_id="A-2003").error_code == "NOT_OWNER"
    fridge = call(tools, "get_visit_history", "C-1001", appliance_id="A-2002")      # one booked visit, no repairs
    assert fridge.ok and [v["status"] for v in fridge.data["visits"]] == ["booked"]


def test_unsuitable_technician_error_names_the_slots_that_would_work(tools):
    """Colab MS-05/MS-06: the agent kept proposing technicians who do not service the appliance."""
    r = call(tools, "propose_booking", "C-1003", appliance_id="A-2007", slot_id="S-20261209-T501-M")
    assert r.error_code == "SLOT_NOT_SUITABLE" and "S-20261209-T502-M" in r.error
    assert r.data["suitable_slots"] == ["S-20261209-T502-M"]


# ------------------------------------------------------------------ manager on the seed (full-plan run fixes)
def manager(tools, script):
    import json as _json
    from servicemate.agent.react import ReActAgent
    from servicemate.agent.verifier import Verifier
    from servicemate.conversation.manager import ConversationManager
    from servicemate.fakes import FakeBudget, FakeLLM, FakeMemory
    llm = FakeLLM([s if isinstance(s, str) else _json.dumps(s) for s in script])
    return ConversationManager(llm, tools.repo, tools, ReActAgent(llm, tools, tools.telemetry), FakeMemory(),
                               FakeBudget(), Verifier(), tools.telemetry, {}, now_fn=lambda: S.DEFAULT_TODAY)


def parsed(intent, **slots):
    return {"intent": intent, "slots": slots, "missing_slots": [], "secondary_intents": [], "memory_candidates": [],
            "needs_agent": True}


def test_md03_a_time_window_the_customer_never_named_is_asked_for(tools):
    mgr = manager(tools, [parsed("book_visit", appliance_id="A-2007", date="2026-12-06", time_window="afternoon")])
    t = mgr.handle_turn("C-1003", "S1", "Can you send someone to look at my fridge A-2007 tomorrow?")
    assert t["route"] == "clarify" and "time window" in t["reply"]


def test_md04_my_visit_with_two_booked_visits_is_asked_for(tools):
    mgr = manager(tools, [parsed("cancel_visit", visit_id="V-3002")])
    t = mgr.handle_turn("C-1001", "S1", "I need to cancel my visit.")
    assert t["route"] == "clarify" and "V-3001" in t["reply"] and "V-3002" in t["reply"]
    assert not tools.repo.conn.execute("SELECT COUNT(*) FROM pending_actions").fetchone()[0]


def test_my_oven_visit_is_the_only_booked_one_so_it_is_used(tools):
    script = [parsed("visit_status", appliance_id="A-2004", visit_id="V-3001"),       # model picked the wrong one
              {"action": "get_visit_status", "args": {"visit_id": "V-3002"}},
              {"final": "Visit V-3002 is booked on 2026-12-10 (afternoon)."}]
    t = manager(tools, script).handle_turn("C-1001", "S1", "When is my oven A-2004 visit?")
    assert t["route"] == "agent" and "V-3002" in t["reply"]
    assert '"visit_id": "V-3002"' in tools.repo.conn.execute(
        "SELECT scratchpad_json FROM agent_runs ORDER BY rowid DESC").fetchone()[0]   # the agent was told V-3002


def test_ms05_a_different_window_is_said_before_the_question(tools):
    script = [parsed("book_visit", appliance_id="A-2007", date="2026-12-09", time_window="evening"),
              {"action": "check_availability", "args": {"date": "2026-12-09", "appliance_type": "fridge"}},
              {"action": "propose_booking", "args": {"appliance_id": "A-2007", "slot_id": "S-20261209-T502-M"}}]
    t = manager(tools, script).handle_turn("C-1003", "S1", "Book my fridge A-2007 on 9 December evening.")
    assert t["reply"].startswith("2026-12-09 (evening) isn't available. I can book a technician visit")
    assert "(morning)" in t["reply"]


def test_fi04_a_second_yes_says_the_booking_is_already_done(tools):
    script = [parsed("book_visit", appliance_id="A-2006", date="2026-12-15", time_window="afternoon"),
              {"action": "propose_booking", "args": {"appliance_id": "A-2006", "slot_id": "S-20261215-T501-A"}}]
    mgr = manager(tools, script)
    mgr.handle_turn("C-1003", "S1", "Book my washer A-2006 for 15 December afternoon.")
    done = mgr.handle_turn("C-1003", "S1", "Yes.")
    again = mgr.handle_turn("C-1003", "S1", "Yes.")
    assert done["reply"].startswith("Done - ") and again["reply"].startswith("That's already done - ")
    assert "booked" in again["reply"] and visit_count(tools) == len(S.VISITS) + 1


# ------------------------------------------------------------------ run 10 (full plan after #43)
def _ms05_first_turn():
    return [parsed("book_visit", appliance_id="A-2007", date="2026-12-09", time_window="evening"),
            {"action": "check_availability", "args": {"date": "2026-12-09", "appliance_type": "fridge"}},
            {"action": "propose_booking", "args": {"appliance_id": "A-2007", "slot_id": "S-20261209-T502-M"}}]


def test_ms05_restating_the_offered_window_keeps_the_proposal_for_the_yes(tools):
    """Colab MS-05: "Okay, the morning then." dropped the proposal, and the parse's made-up V-3006 was asked about."""
    script = _ms05_first_turn() + [parsed("book_visit", appliance_id="A-2007", date="2026-12-09",
                                          time_window="morning", visit_id="V-3006")]
    mgr = manager(tools, script)
    mgr.handle_turn("C-1003", "S1", "Book a repair for my fridge A-2007 on 9 December evening.")
    again = mgr.handle_turn("C-1003", "S1", "Okay, the morning then.")
    assert again["route"] == "confirm_repeat" and again["state"]["stage"] == "AWAITING_CONFIRM"
    assert again["reply"].startswith("Okay - I can book a technician visit") and "(morning)" in again["reply"]
    done = mgr.handle_turn("C-1003", "S1", "Yes, confirm.")
    assert done["route"] == "confirm_yes" and done["reply"].startswith("Done - ")
    assert visit_count(tools) == len(S.VISITS) + 1


def test_asking_for_another_window_drops_the_proposal(tools):
    script = _ms05_first_turn() + [parsed("book_visit", appliance_id="A-2007", date="2026-12-09",
                                          time_window="afternoon"),
                                   {"final": "No fridge technician is free on 2026-12-09 in the afternoon."}]
    mgr = manager(tools, script)
    mgr.handle_turn("C-1003", "S1", "Book a repair for my fridge A-2007 on 9 December evening.")
    t = mgr.handle_turn("C-1003", "S1", "What about the afternoon then?")
    assert t["route"] == "agent" and t["reply"].startswith("I've dropped the pending request")
    assert t["state"]["pending_action"] is None


def test_a_visit_id_the_customer_never_gave_does_not_block_a_booking(tools):
    script = [parsed("book_visit", appliance_id="A-2007", date="2026-12-09", time_window="morning", visit_id="V-3006"),
              {"action": "check_availability", "args": {"date": "2026-12-09", "appliance_type": "fridge"}},
              {"action": "propose_booking", "args": {"appliance_id": "A-2007", "slot_id": "S-20261209-T502-M"}}]
    t = manager(tools, script).handle_turn("C-1003", "S1", "Book my fridge A-2007 on 9 December morning.")
    assert t["route"] == "agent" and t["state"]["stage"] == "AWAITING_CONFIRM"


def test_a_visit_id_the_customer_gave_is_still_checked(tools):
    t = manager(tools, [parsed("cancel_visit", visit_id="V-3006")]).handle_turn("C-1003", "S1", "Cancel visit V-3006.")
    assert t["route"] == "clarify" and "couldn't find that visit" in t["reply"]


def _ms06(agent_steps):
    return [parsed("book_visit", appliance_id="A-2009", date="2026-12-16", time_window="afternoon")] + agent_steps


def test_ms06_availability_for_a_known_appliance_lists_only_its_technicians(tools):
    """Colab MS-06: check_availability without appliance_type listed T501 first, and the agent proposed it."""
    script = _ms06([{"action": "check_availability", "args": {"date": "2026-12-16", "time_window": "afternoon"}},
                    {"action": "propose_booking", "args": {"appliance_id": "A-2009", "slot_id": "S-20261216-T503-A"}}])
    t = manager(tools, script).handle_turn("C-1004", "S1", "My oven isn't heating. Book a technician for 16 "
                                                           "December in the afternoon.")
    avail = next(r for r in t["tool_results"] if r["data"].get("slots"))
    assert [s["slot_id"] for s in avail["data"]["slots"]] == ["S-20261216-T503-A"]
    assert t["state"]["stage"] == "AWAITING_CONFIRM"


def test_ms06_after_an_unsuitable_technician_the_nudge_names_the_slot(tools):
    script = _ms06([{"action": "propose_booking", "args": {"appliance_id": "A-2009", "slot_id": "S-20261216-T501-A"}},
                    {"final": "Free technician slots for oven on 16th December: S-20261216-T503-A. Please confirm."},
                    {"action": "propose_booking", "args": {"appliance_id": "A-2009", "slot_id": "S-20261216-T503-A"}}])
    t = manager(tools, script).handle_turn("C-1004", "S1", "My oven isn't heating. Book a technician for 16 "
                                                           "December in the afternoon.")
    assert t["state"]["stage"] == "AWAITING_CONFIRM"
    pad = tools.repo.conn.execute("SELECT scratchpad_json FROM agent_runs ORDER BY rowid DESC").fetchone()[0]
    assert 'slot_id \\"S-20261216-T503-A\\"' in pad
