"""Owner: M4. Persistent / turn-scoped / flaky failure injection through M1's real ToolRegistry."""
from datetime import datetime

import pytest

from servicemate.db.repo import Repo
from servicemate.telemetry.logger import Telemetry, read_events
from servicemate.tools.failures import FailureInjector, Rule
from servicemate.tools.registry import ToolRegistry

NOW = datetime(2026, 12, 5, 10)
AVAIL = {"date": "2026-12-09", "time_window": "morning", "appliance_type": "washer"}


@pytest.fixture
def reg(tmp_path):
    """Registry over a tiny database: one customer, one washer, one free slot."""
    repo = Repo(":memory:")
    repo.init_schema()
    c = repo.conn
    c.execute("INSERT INTO customers VALUES ('C-1001', 'Test Customer', '+1-555-0199')")
    c.execute("INSERT INTO appliances VALUES ('A-2001', 'C-1001', 'washer', 'Kelvora', '2026-01-01')")
    c.execute("INSERT INTO warranties VALUES ('A-2001', '2026-01-01', '2027-12-31', 'standard')")
    c.execute("INSERT INTO technicians VALUES ('T-501', 'Tech One', 'washer')")
    c.execute("INSERT INTO slots VALUES ('S-1', 'T-501', '2026-12-09', 'morning', 0)")
    tel = Telemetry("fi", str(tmp_path), strict=True)
    yield ToolRegistry(repo, tel, now_fn=lambda: NOW)
    repo.conn.close()


def avail(reg):
    return reg.call("check_availability", dict(AVAIL), customer_id="C-1001")


def visits(reg):
    return reg.repo.conn.execute("SELECT COUNT(*) FROM visits").fetchone()[0]


def test_persistent_timeout_fails_every_call(reg):
    reg.injector = FailureInjector([Rule("check_availability", "timeout")])
    codes = [avail(reg).error_code for _ in range(4)]
    assert codes == ["TIMEOUT"] * 4                     # M1's one-shot hook would let call 2 through


def test_times_limits_the_number_of_failures(reg):
    reg.injector = FailureInjector([Rule("check_availability", "db_error", times=1)])
    first, second = avail(reg), avail(reg)
    assert first.error_code == "DB_ERROR" and second.ok


def test_from_turn(reg):
    reg.injector = FailureInjector([Rule("check_availability", "timeout", from_turn=2)])
    assert avail(reg).ok
    reg.injector.set_turn(2)
    assert avail(reg).error_code == "TIMEOUT"


def test_empty_looks_like_a_real_empty_result(reg):
    assert avail(reg).ok                                 # a slot really exists
    reg.injector = FailureInjector([Rule("check_availability", "empty")])
    res = avail(reg)
    assert not res.ok and res.error_code == "NO_SLOTS"


def test_wildcard_applies_to_every_tool(reg):
    reg.injector = FailureInjector([Rule("*", "timeout")])
    assert reg.call("check_warranty", {"appliance_id": "A-2001"}, customer_id="C-1001").error_code == "TIMEOUT"
    assert avail(reg).error_code == "TIMEOUT"


def test_flaky_is_reproducible_and_close_to_p():
    def run(seed):
        inj = FailureInjector([Rule("*", "flaky", p=0.2)], seed=seed)
        return [inj.maybe_fail("check_warranty") is not None for _ in range(2000)]
    a, b = run(7), run(7)
    assert a == b                                         # same seed, same failures
    assert 0.17 < sum(a) / len(a) < 0.23
    assert run(8) != a


def test_validation_errors_are_not_masked(reg):
    reg.injector = FailureInjector([Rule("check_availability", "timeout")])
    res = reg.call("check_availability", {"date": "tomorrow"}, customer_id="C-1001")
    assert res.error_code == "BAD_ARGS"                   # the argument check runs first


def test_failed_write_changes_nothing_and_can_be_retried(reg):
    prop = reg.call("propose_booking", {"appliance_id": "A-2001", "slot_id": "S-1"}, customer_id="C-1001")
    assert prop.needs_confirmation
    reg.injector = FailureInjector([Rule("book_visit", "db_error", times=1)])
    failed = reg.call("book_visit", {}, customer_id="C-1001", confirmed_token=prop.pending_token)
    assert failed.error_code == "DB_ERROR" and visits(reg) == 0
    assert reg.repo.get_pending(prop.pending_token, "C-1001")["status"] == "pending"
    ok = reg.call("book_visit", {}, customer_id="C-1001", confirmed_token=prop.pending_token)
    assert ok.ok and visits(reg) == 1                     # FI-02: honest failure, then a real retry works


def test_injected_failures_are_marked_in_the_log(reg):
    reg.injector = FailureInjector([Rule("check_availability", "timeout", times=1)])
    avail(reg)
    avail(reg)
    reg.inject_failure("check_warranty", "DB_ERROR")      # M1's one-shot hook is still supported
    reg.call("check_warranty", {"appliance_id": "A-2001"}, customer_id="C-1001")
    events = list(read_events(reg.telemetry.path, "tool_call"))
    assert [(e["tool"], e["status"], e.get("injected")) for e in events] == [
        ("check_availability", "error", "TIMEOUT"),
        ("check_availability", "ok", None),
        ("check_warranty", "error", "DB_ERROR"),
    ]


def test_from_case_matches_test_plan_format():
    inj = FailureInjector.from_case([{"tool": "book_visit", "mode": "db_error", "from_turn": 2}])
    assert inj.maybe_fail("book_visit") is None
    inj.set_turn(2)
    assert inj.maybe_fail("book_visit").error_code == "DB_ERROR"


def test_from_env(monkeypatch):
    monkeypatch.setenv("SERVICEMATE_INJECT",
                       "check_availability:timeout, book_visit:db_error@2, *:flaky=0.25, check_warranty:timeout x1")
    rules = FailureInjector.from_env().rules
    assert [(r.tool, r.mode, r.from_turn, r.times, r.p) for r in rules] == [
        ("check_availability", "timeout", 1, None, 1.0),
        ("book_visit", "db_error", 2, None, 1.0),
        ("*", "flaky", 1, None, 0.25),
        ("check_warranty", "timeout", 1, 1, 1.0),
    ]
    monkeypatch.delenv("SERVICEMATE_INJECT")
    assert FailureInjector.from_env() is None


@pytest.mark.parametrize("rule", [
    dict(tool="book_visit", mode="empty"),
    dict(tool="check_warranty", mode="explode"),
    dict(tool="*", mode="flaky", p=1.5),
])
def test_invalid_rules_are_rejected(rule):
    with pytest.raises(ValueError):
        Rule(**rule)
