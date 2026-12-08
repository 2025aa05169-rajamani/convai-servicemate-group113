"""Shared fixtures for M1's tests: tiny in-memory synthetic DB, fixed clock, no network, no GPU."""
import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from servicemate.db.repo import Repo  # noqa: E402
from servicemate.fakes import ListLog  # noqa: E402
from servicemate.tools.registry import ToolRegistry  # noqa: E402

NOW = datetime(2026, 12, 3, 10, 0)


@pytest.fixture
def clock():
    return {"now": NOW}


@pytest.fixture
def repo():
    r = Repo(":memory:")
    r.init_schema()
    c = r.conn
    c.executemany("INSERT INTO customers VALUES (?,?,?)",
                  [("C-1001", "Asha Test", "0000000001"), ("C-1002", "Ravi Test", "0000000002")])
    c.executemany("INSERT INTO appliances VALUES (?,?,?,?,?)",
                  [("A-1001", "C-1001", "washer", "Acme", "2025-01-10"),
                   ("A-1002", "C-1001", "fridge", "Cool", "2023-05-01"),
                   ("A-2001", "C-1002", "oven", "Heat", "2025-06-01")])
    c.executemany("INSERT INTO warranties VALUES (?,?,?,?)",
                  [("A-1001", "2026-01-01", "2027-01-01", "standard"),
                   ("A-1002", "2024-01-01", "2025-01-01", "standard"),
                   ("A-2001", "2026-01-01", "2027-06-01", "extended")])
    c.executemany("INSERT INTO technicians VALUES (?,?,?)",
                  [("T-1", "Tech One", "washer,fridge"), ("T-2", "Tech Two", "oven")])
    c.executemany("INSERT INTO slots VALUES (?,?,?,?,?)",
                  [("SL-001", "T-1", "2026-12-10", "morning", 0),
                   ("SL-002", "T-1", "2026-12-10", "afternoon", 0),
                   ("SL-003", "T-1", "2026-12-04", "morning", 1),     # < 24h from NOW, already booked
                   ("SL-004", "T-2", "2026-12-10", "morning", 1),
                   ("SL-005", "T-1", "2026-12-12", "morning", 0),
                   ("SL-006", "T-2", "2026-12-11", "morning", 0)])
    c.executemany("INSERT INTO visits VALUES (?,?,?,?,?,?,?)",
                  [("V-5001", "C-1001", "A-1002", "SL-003", "not cooling", "booked", "2026-12-01T09:00:00"),
                   ("V-5002", "C-1002", "A-2001", "SL-004", "no heat", "booked", "2026-12-01T09:30:00")])
    return r


@pytest.fixture
def log():
    return ListLog()


@pytest.fixture
def registry(repo, log, clock):
    return ToolRegistry(repo, log, now_fn=lambda: clock["now"])
