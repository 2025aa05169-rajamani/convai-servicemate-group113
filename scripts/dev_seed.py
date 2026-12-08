"""DEV-ONLY database initialiser with a small synthetic data set so the app can run today.

Replaced by M4's frozen seed (servicemate/db/seed.py) once the test plan is final.
Usage (from project root):  python scripts/dev_seed.py [--reset] [--db data/servicemate.db]
Slots are generated relative to "today" (SERVICEMATE_TODAY env var, or the real date).
All data is synthetic.
"""
import argparse
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from servicemate import config  # noqa: E402
from servicemate.db.repo import Repo  # noqa: E402

CUSTOMERS = [("C-1001", "Asha Demo", "0000000001"), ("C-1002", "Ravi Demo", "0000000002"),
             ("C-1003", "Meena Demo", "0000000003"), ("C-1004", "John Demo", "0000000004")]
APPLIANCES = [("A-1001", "C-1001", "washer", "Acme", "2025-01-10"),
              ("A-1002", "C-1001", "fridge", "CoolCo", "2023-05-01"),
              ("A-2001", "C-1002", "oven", "HeatWave", "2025-06-01"),
              ("A-3001", "C-1003", "ac", "BreezeAir", "2024-03-15"),
              ("A-3002", "C-1003", "washer", "Acme", "2022-08-20"),
              ("A-4001", "C-1004", "fridge", "CoolCo", "2026-02-02")]
# (appliance, years of warranty, plan) - A-1002, A-3002 are deliberately out of warranty
WARRANTIES = [("A-1001", "2026-01-01", "2027-12-31", "standard"), ("A-1002", "2023-05-01", "2024-05-01", "standard"),
              ("A-2001", "2025-06-01", "2027-06-01", "extended"), ("A-3001", "2024-03-15", "2027-03-15", "extended"),
              ("A-3002", "2022-08-20", "2023-08-20", "standard"), ("A-4001", "2026-02-02", "2028-02-02", "extended")]
TECHS = [("T-1", "Tech One", "washer,fridge"), ("T-2", "Tech Two", "oven,ac"), ("T-3", "Tech Three", "washer,fridge,oven,ac")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=config.DB_PATH)
    ap.add_argument("--reset", action="store_true", help="delete the database file first")
    a = ap.parse_args()
    if a.reset and a.db != ":memory:" and os.path.exists(a.db):
        os.remove(a.db)

    repo = Repo(a.db)
    repo.init_schema()
    c = repo.conn
    today = config.now().date()
    with repo.tx():
        c.executemany("INSERT OR REPLACE INTO customers VALUES (?,?,?)", CUSTOMERS)
        c.executemany("INSERT OR REPLACE INTO appliances VALUES (?,?,?,?,?)", APPLIANCES)
        c.executemany("INSERT OR REPLACE INTO warranties VALUES (?,?,?,?)", WARRANTIES)
        c.executemany("INSERT OR REPLACE INTO technicians VALUES (?,?,?)", TECHS)
        n = 0
        for day in range(1, 15):                              # tomorrow .. +14 days
            d = (today + timedelta(days=day)).isoformat()
            for tech, _, _ in TECHS:
                for window in ("morning", "afternoon"):
                    n += 1
                    c.execute("INSERT OR IGNORE INTO slots VALUES (?,?,?,?,0)", (f"SL-{n:03d}", tech, d, window))
        # one existing visit for the fridge of C-1001, far enough ahead to be cancellable
        row = c.execute("SELECT slot_id FROM slots WHERE tech_id='T-1' AND date=? AND time_window='morning'",
                        ((today + timedelta(days=7)).isoformat(),)).fetchone()
        if row:
            c.execute("INSERT OR IGNORE INTO visits VALUES ('V-5001','C-1001','A-1002',?,'not cooling','booked',?)",
                      (row["slot_id"], today.isoformat()))
            c.execute("UPDATE slots SET booked=1 WHERE slot_id=?", (row["slot_id"],))
    print(f"Database ready: {a.db}  (today={today}, slots={n})")


if __name__ == "__main__":
    main()
