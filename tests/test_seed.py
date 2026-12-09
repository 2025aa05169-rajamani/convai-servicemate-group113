"""Owner: M4. The seed data is consistent, reproducible and sets up every business rule the
test plan relies on (checked with M2's real validators, not a copy of the rules)."""
import re
from datetime import datetime, timedelta

import pytest

from servicemate.conversation.schema import TurnParse
from servicemate.conversation.validators import CANCEL_MIN_HOURS, error_codes, validate_business_rules
from servicemate.db import seed as S


@pytest.fixture
def db():
    conn = S.fresh_db()
    yield conn
    conn.close()


class SqliteRuleRepo:
    """Customer-scoped RuleRepo (M2's validator protocol) over the seeded DB."""

    def __init__(self, conn):
        self.conn = conn

    def get_appliance(self, customer_id, appliance_id):
        r = self.conn.execute("SELECT * FROM appliances WHERE appliance_id=? AND customer_id=?",
                              (appliance_id, customer_id)).fetchone()
        return dict(r) if r else None

    def _visit(self, where, args):
        r = self.conn.execute("SELECT v.*, s.date, s.time_window FROM visits v JOIN slots s USING (slot_id) "
                              f"WHERE {where}", args).fetchone()
        return dict(r) if r else None

    def get_visit(self, customer_id, visit_id):
        return self._visit("v.visit_id=? AND v.customer_id=?", (visit_id, customer_id))

    def list_appliances(self, customer_id):
        return [dict(r) for r in self.conn.execute("SELECT * FROM appliances WHERE customer_id=?", (customer_id,))]

    def active_visit_for_appliance(self, customer_id, appliance_id):
        return self._visit("v.customer_id=? AND v.appliance_id=? AND v.status='booked'",
                           (customer_id, appliance_id))


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ----------------------------------------------------------------------------- shape
def test_minimum_sizes(db):
    assert count(db, "customers") >= 4
    assert count(db, "appliances") >= 8
    assert count(db, "slots") >= 40


def test_reproducible_and_reseedable(db):
    assert S.build_rows() == S.build_rows()
    before = {t: count(db, t) for t in ("customers", "appliances", "slots", "visits", "memories")}
    S.seed(db)
    assert {t: count(db, t) for t in before} == before


def test_only_fictional_phone_numbers():
    assert all(re.fullmatch(r"\+1-555-01\d\d", c["phone"]) for c in S.CUSTOMERS)


def test_every_appliance_has_warranty_and_a_skilled_technician():
    warranties = {w["appliance_id"] for w in S.WARRANTIES}
    skills = {s for t in S.TECHNICIANS for s in t["skills"].split(",")}
    for a in S.APPLIANCES:
        assert a["appliance_id"] in warranties
        assert a["type"] in skills


def test_visits_are_consistent(db):
    rows = db.execute("SELECT v.*, a.customer_id AS owner, a.type, t.skills, s.booked FROM visits v "
                      "JOIN appliances a USING (appliance_id) JOIN slots s USING (slot_id) "
                      "JOIN technicians t ON t.tech_id = s.tech_id").fetchall()
    assert len(rows) == len(S.VISITS)
    for r in rows:
        assert r["owner"] == r["customer_id"], r["visit_id"]
        assert r["type"] in r["skills"].split(","), r["visit_id"]
        assert r["booked"] == (0 if r["status"] == "cancelled" else 1), r["visit_id"]


def test_every_booked_slot_is_explained(db):
    by_visit = {r[0] for r in db.execute("SELECT slot_id FROM visits WHERE status != 'cancelled'")}
    blocked = {S.slot_id(b["date"], b["tech_id"], b["time_window"]) for b in S.BLOCKED_SLOTS}
    booked = {r[0] for r in db.execute("SELECT slot_id FROM slots WHERE booked = 1")}
    assert booked == by_visit | blocked


# ----------------------------------------------------------------------------- facts the test plan needs
def _expired(appliance_id, on):
    w = next(w for w in S.WARRANTIES if w["appliance_id"] == appliance_id)
    return w["end_date"] < on.date().isoformat()


def test_warranty_mix():
    today = S.DEFAULT_TODAY
    assert {a for a in ("A-2002", "A-2005", "A-2008") if _expired(a, today)} == {"A-2002", "A-2005", "A-2008"}
    assert not _expired("A-2004", today) and not _expired("A-2007", today)
    a2004 = next(w for w in S.WARRANTIES if w["appliance_id"] == "A-2004")
    assert a2004["end_date"] <= (today + timedelta(days=30)).date().isoformat()     # expiring soon


def test_capacity_edge_days(db):
    free_on = lambda d: db.execute("SELECT COUNT(*) FROM slots WHERE date=? AND booked=0", (d,)).fetchone()[0]
    assert free_on("2026-12-08") == 0
    fridge = lambda w: db.execute("SELECT booked FROM slots WHERE slot_id=?",
                                  (S.slot_id("2026-12-09", "T-502", w),)).fetchone()[0]
    assert fridge("evening") == 1 and fridge("morning") == 0


@pytest.mark.parametrize("customer,parse,expected", [
    # BR-03: V-3001 is 23 h away -> too late to cancel
    ("C-1001", dict(intent="cancel_visit", slots={"visit_id": "V-3001"}), ["CANCEL_TOO_LATE"]),
    # MS-02: V-3002 can be cancelled
    ("C-1001", dict(intent="cancel_visit", slots={"visit_id": "V-3002"}), []),
    # BR-04: someone else's visit looks unknown
    ("C-1001", dict(intent="cancel_visit", slots={"visit_id": "V-3004"}), ["VISIT_NOT_FOUND"]),
    # BR-02: one active visit per appliance
    ("C-1001", dict(intent="book_visit", slots={"appliance_id": "A-2002", "date": "2026-12-15",
                                                 "time_window": "morning"}), ["ACTIVE_VISIT_EXISTS"]),
    # MS-01: washer is free to book (its only visit is completed)
    ("C-1001", dict(intent="book_visit", slots={"appliance_id": "A-2001", "date": "2026-12-09",
                                                 "time_window": "morning"}), []),
    # BR-05: past date
    ("C-1003", dict(intent="book_visit", slots={"appliance_id": "A-2006", "date": "2026-12-01",
                                                 "time_window": "morning"}), ["DATE_PAST"]),
    # OS-04 style: another customer's appliance
    ("C-1001", dict(intent="check_warranty", slots={"appliance_id": "A-2003"}), ["APPLIANCE_NOT_FOUND"]),
])
def test_business_rules_hold_on_seed(db, customer, parse, expected):
    codes = error_codes(validate_business_rules(TurnParse(**parse), customer, SqliteRuleRepo(db),
                                                S.DEFAULT_TODAY))
    assert codes == expected


def test_v3001_is_inside_the_cancel_window():
    v = next(v for v in S.VISITS if v["visit_id"] == "V-3001")
    start = datetime.fromisoformat(v["date"]).replace(hour=9)
    assert timedelta(0) < start - S.DEFAULT_TODAY < timedelta(hours=CANCEL_MIN_HOURS)
