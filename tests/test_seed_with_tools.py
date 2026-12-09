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
