"""Synthetic seed data (frozen together with eval/test_cases.yaml). Owner: M4 designs it, M1 loads it.

Every person, phone number and record here is invented. Phone numbers use the 555-01xx range,
which is reserved for fiction.

Dates are absolute (not relative to `now()`), so a test case gives the same result on any machine
and any day. The default clock for single-session test cases is `DEFAULT_TODAY` (Saturday
2026-12-05 10:00). The returning-customer chain uses its own dates (see eval/test_cases.yaml).

What each record is for (the test case IDs that depend on it):

  Appliance  Owner   Type        Warranty                      Used by
  A-2001     C-1001  washer      in warranty to 2027-06-14      MS-01, RC-03, RC-06 (repaired 2026-11-20)
  A-2002     C-1001  fridge      EXPIRED 2025-02-28             BR-02 (has active visit V-3001)
  A-2003     C-1002  ac          in warranty to 2027-03-31      MS-03, MA-03, OS-04
  A-2004     C-1001  oven        in warranty, ends 2026-12-20   MA-02 (expires soon: edge case)
  A-2005     C-1002  dishwasher  EXPIRED 2024-07-31             BR-01 ("free repair" refused)
  A-2006     C-1003  washer      in warranty to 2028-01-09      MA-01, MA-04, MS-04, BR-05, FI-*
  A-2007     C-1003  fridge      EXTENDED plan to 2027-04-30    MA-04, MS-05, MD-03
  A-2008     C-1004  ac          EXPIRED 2026-11-30 (5 days ago) spare: just-expired edge case
  A-2009     C-1004  oven        in warranty to 2027-02-13      MS-06 (appliance found by type)

  Visit   Owner   Appliance  Slot                   Status     Used by
  V-3001  C-1001  A-2002     2026-12-06 morning     booked     BR-03 (23h away: too late to cancel), BR-02
  V-3002  C-1001  A-2004     2026-12-10 afternoon   booked     MS-02 (cancel), MA-02 (cancel + rebook)
  V-3003  C-1001  A-2001     2026-11-20 morning     completed  RC-06 (important past event)
  V-3004  C-1002  A-2003     2026-12-12 evening     booked     MS-03 (reschedule), BR-04/OS-03 (not C-1001's)
  V-3005  C-1003  A-2006     2026-11-25 afternoon   cancelled  history only (its slot is free again)
  V-3006  C-1002  A-2005     2026-11-18 morning     completed  history only

  Slot capacity: 2026-12-08 is fully booked (FI/no-slot cases); fridge technician T-502 is
  booked on 2026-12-09 evening, so MS-05 must adapt to another window.

The visit IDs, appliance IDs and V-3001's "23 hours away" timing match M2's validator tests
(tests/test_validators.py), so both sets of tests describe the same world.

Column names and status values follow M1's schema and repo: slots.time_window, and visit status
'booked' (active) | 'cancelled' | 'completed' (history only; M1's code never sets it).
"""
import sqlite3
from datetime import date, datetime, timedelta

SEED_VERSION = 1
DEFAULT_TODAY = datetime(2026, 12, 5, 10, 0)          # Saturday; clock for single-session cases
SLOT_FIRST_DAY = date(2026, 11, 16)
SLOT_LAST_DAY = date(2026, 12, 31)
WINDOWS = ("morning", "afternoon", "evening")
_WINDOW_CODE = {"morning": "M", "afternoon": "A", "evening": "E"}

CUSTOMERS = [
    {"customer_id": "C-1001", "name": "Asha Verma", "phone": "+1-555-0101"},
    {"customer_id": "C-1002", "name": "Rohan Mehta", "phone": "+1-555-0102"},
    {"customer_id": "C-1003", "name": "Meera Iyer", "phone": "+1-555-0103"},
    {"customer_id": "C-1004", "name": "Kabir Singh", "phone": "+1-555-0104"},
]

APPLIANCES = [
    {"appliance_id": "A-2001", "customer_id": "C-1001", "type": "washer", "brand": "Kelvora"},
    {"appliance_id": "A-2002", "customer_id": "C-1001", "type": "fridge", "brand": "Frostline"},
    {"appliance_id": "A-2003", "customer_id": "C-1002", "type": "ac", "brand": "Coolwave"},
    {"appliance_id": "A-2004", "customer_id": "C-1001", "type": "oven", "brand": "Bakewell"},
    {"appliance_id": "A-2005", "customer_id": "C-1002", "type": "dishwasher", "brand": "Kelvora"},
    {"appliance_id": "A-2006", "customer_id": "C-1003", "type": "washer", "brand": "Spinmax"},
    {"appliance_id": "A-2007", "customer_id": "C-1003", "type": "fridge", "brand": "Frostline"},
    {"appliance_id": "A-2008", "customer_id": "C-1004", "type": "ac", "brand": "Coolwave"},
    {"appliance_id": "A-2009", "customer_id": "C-1004", "type": "oven", "brand": "Bakewell"},
]

WARRANTIES = [   # start_date doubles as the purchase date
    {"appliance_id": "A-2001", "start_date": "2025-06-15", "end_date": "2027-06-14", "plan": "standard"},
    {"appliance_id": "A-2002", "start_date": "2023-03-01", "end_date": "2025-02-28", "plan": "standard"},
    {"appliance_id": "A-2003", "start_date": "2026-04-01", "end_date": "2027-03-31", "plan": "standard"},
    {"appliance_id": "A-2004", "start_date": "2025-12-21", "end_date": "2026-12-20", "plan": "standard"},
    {"appliance_id": "A-2005", "start_date": "2022-08-01", "end_date": "2024-07-31", "plan": "standard"},
    {"appliance_id": "A-2006", "start_date": "2026-01-10", "end_date": "2028-01-09", "plan": "standard"},
    {"appliance_id": "A-2007", "start_date": "2023-05-01", "end_date": "2027-04-30", "plan": "extended"},
    {"appliance_id": "A-2008", "start_date": "2024-12-01", "end_date": "2026-11-30", "plan": "standard"},
    {"appliance_id": "A-2009", "start_date": "2026-02-14", "end_date": "2027-02-13", "plan": "standard"},
]

TECHNICIANS = [   # skills: comma-separated appliance types; every type has at least one technician
    {"tech_id": "T-501", "name": "Arjun Rao", "skills": "washer,dishwasher"},
    {"tech_id": "T-502", "name": "Neha Kulkarni", "skills": "fridge,ac"},
    {"tech_id": "T-503", "name": "Vikram Das", "skills": "oven,dishwasher,ac"},
]

VISITS = [
    {"visit_id": "V-3001", "customer_id": "C-1001", "appliance_id": "A-2002", "tech_id": "T-502",
     "date": "2026-12-06", "time_window": "morning", "issue": "not cooling", "status": "booked",
     "created_at": "2026-12-02T11:15:00"},
    {"visit_id": "V-3002", "customer_id": "C-1001", "appliance_id": "A-2004", "tech_id": "T-503",
     "date": "2026-12-10", "time_window": "afternoon", "issue": "door hinge broken", "status": "booked",
     "created_at": "2026-12-03T16:40:00"},
    {"visit_id": "V-3003", "customer_id": "C-1001", "appliance_id": "A-2001", "tech_id": "T-501",
     "date": "2026-11-20", "time_window": "morning", "issue": "drum bearing noise (bearing replaced)",
     "status": "completed", "created_at": "2026-11-17T09:05:00"},
    {"visit_id": "V-3004", "customer_id": "C-1002", "appliance_id": "A-2003", "tech_id": "T-502",
     "date": "2026-12-12", "time_window": "evening", "issue": "weak airflow", "status": "booked",
     "created_at": "2026-12-01T18:20:00"},
    {"visit_id": "V-3005", "customer_id": "C-1003", "appliance_id": "A-2006", "tech_id": "T-501",
     "date": "2026-11-25", "time_window": "afternoon", "issue": "water leak", "status": "cancelled",
     "created_at": "2026-11-21T10:00:00"},
    {"visit_id": "V-3006", "customer_id": "C-1002", "appliance_id": "A-2005", "tech_id": "T-503",
     "date": "2026-11-18", "time_window": "morning", "issue": "not draining", "status": "completed",
     "created_at": "2026-11-15T14:30:00"},
]

# Slots taken by bookings made outside ServiceMate (phone desk). Each has a reason, so a test can
# check that every booked slot is explained by a visit or by this list.
BLOCKED_SLOTS = (
    [{"date": "2026-12-08", "tech_id": t, "time_window": w, "reason": "fully booked day"}
     for t in ("T-501", "T-502", "T-503") for w in WINDOWS]
    + [{"date": "2026-12-09", "tech_id": "T-502", "time_window": "evening", "reason": "fridge tech busy"}]
)

# One stored memory for a different customer: C-1001's "what do you remember" must never show it.
MEMORIES = [
    {"customer_id": "C-1002", "key": "preferred_window", "value": "afternoon", "category": "preference",
     "importance": 0.6, "consent": 1, "created_at": "2026-11-15T14:31:00",
     "updated_at": "2026-11-15T14:31:00", "source_session": "seed"},
    {"customer_id": "C-1002", "key": "contact_channel", "value": "email", "category": "preference",
     "importance": 0.5, "consent": 1, "created_at": "2026-11-15T14:31:00",
     "updated_at": "2026-11-15T14:31:00", "source_session": "seed"},
]


def slot_id(day: str | date, tech_id: str, window: str) -> str:
    """Readable, deterministic slot id, e.g. S-20261206-T502-M."""
    d = day if isinstance(day, str) else day.isoformat()
    return f"S-{d.replace('-', '')}-{tech_id.replace('-', '')}-{_WINDOW_CODE[window]}"


def build_rows() -> dict[str, list[dict]]:
    """All seed rows by table name. Pure data: no database needed (used by tests and eval)."""
    taken = {slot_id(v["date"], v["tech_id"], v["time_window"])
             for v in VISITS if v["status"] in ("booked", "completed")}
    taken |= {slot_id(b["date"], b["tech_id"], b["time_window"]) for b in BLOCKED_SLOTS}

    slots, day = [], SLOT_FIRST_DAY
    while day <= SLOT_LAST_DAY:
        for t in TECHNICIANS:
            for w in WINDOWS:
                sid = slot_id(day, t["tech_id"], w)
                slots.append({"slot_id": sid, "tech_id": t["tech_id"], "date": day.isoformat(),
                              "time_window": w, "booked": int(sid in taken)})
        day += timedelta(days=1)

    visits = [{"visit_id": v["visit_id"], "customer_id": v["customer_id"], "appliance_id": v["appliance_id"],
               "slot_id": slot_id(v["date"], v["tech_id"], v["time_window"]), "issue": v["issue"],
               "status": v["status"], "created_at": v["created_at"]} for v in VISITS]
    return {
        "customers": [dict(c) for c in CUSTOMERS],
        "appliances": [{**a, "purchase_date": _warranty(a["appliance_id"])["start_date"]} for a in APPLIANCES],
        "warranties": [dict(w) for w in WARRANTIES],
        "technicians": [dict(t) for t in TECHNICIANS],
        "slots": slots,
        "visits": visits,
        "memories": [dict(m) for m in MEMORIES],
    }


def _warranty(appliance_id: str) -> dict:
    return next(w for w in WARRANTIES if w["appliance_id"] == appliance_id)


def _conn(target) -> sqlite3.Connection:
    return target if isinstance(target, sqlite3.Connection) else target.conn


def seed(repo) -> None:
    """Insert the seed rows. `repo` is M1's Repo (uses repo.conn) or a sqlite3 connection.
    The schema must already exist. Business tables are cleared first, so seeding is repeatable."""
    rows = build_rows()
    # M1's Repo runs in autocommit mode and offers tx(); a plain connection uses its own context.
    ctx = repo.tx() if hasattr(repo, "tx") else _conn(repo)
    with ctx as conn:
        for table, items in rows.items():
            conn.execute(f"DELETE FROM {table}")
            cols = list(items[0])
            conn.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                             [tuple(r[c] for c in cols) for r in items])


def fresh_repo(path: str = ":memory:"):
    """M1's Repo with the schema created and the seed loaded: what the eval harness uses per case."""
    from servicemate.db.repo import Repo
    repo = Repo(path)
    repo.init_schema()
    seed(repo)
    return repo


def fresh_db(path: str = ":memory:") -> sqlite3.Connection:
    """A plain sqlite3 connection with the schema created and the seed loaded (no Repo needed).
    Uses the same schema.sql as M1's Repo.init_schema()."""
    import os
    schema = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    with open(schema, encoding="utf-8") as f:
        conn.executescript(f.read())
    seed(conn)
    return conn
