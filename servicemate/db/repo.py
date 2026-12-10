"""Data access layer. Owner: M1. All customer data queries MUST filter by customer_id (privacy isolation).

Writes that touch several tables run inside one transaction (`tx`), so a crash never leaves a
half-done booking. Status values for visits: 'booked' | 'cancelled'.
"""
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class SlotUnavailable(Exception):
    """Slot missing or already booked."""


class ActiveVisitExists(Exception):
    """Appliance already has an active visit."""


class VisitNotActive(Exception):
    """Visit missing, not owned, or already cancelled."""


class Repo:
    def __init__(self, path: str):
        if path != ":memory:" and os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        # isolation_level=None -> we control transactions explicitly (see tx()).
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ helpers
    def init_schema(self):
        """Create tables. Seed data is loaded separately by db/seed.py (M4)."""
        self.conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    @contextmanager
    def tx(self):
        """Single write transaction (not re-entrant)."""
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

    def _one(self, sql: str, params: tuple = ()) -> dict | None:
        row = self.conn.execute(sql, params).fetchone()
        return dict(row) if row else None

    def _all(self, sql: str, params: tuple = ()) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    # ------------------------------------------------------------------ read: appliances / warranty / slots
    def list_appliances(self, customer_id: str) -> list[dict]:
        return self._all(
            "SELECT a.appliance_id, a.type, a.brand, w.end_date AS warranty_end "
            "FROM appliances a LEFT JOIN warranties w ON w.appliance_id = a.appliance_id "
            "WHERE a.customer_id = ? ORDER BY a.appliance_id", (customer_id,))

    def get_appliance(self, customer_id: str, appliance_id: str) -> dict | None:
        """Ownership check: returns None if it does not exist OR belongs to someone else."""
        return self._one("SELECT * FROM appliances WHERE appliance_id = ? AND customer_id = ?",
                         (appliance_id, customer_id))

    def get_warranty(self, appliance_id: str) -> dict | None:
        """Caller must have verified ownership first."""
        return self._one("SELECT * FROM warranties WHERE appliance_id = ?", (appliance_id,))

    def list_slots(self, date: str, time_window: str | None, appliance_type: str | None,
                   limit: int = 5) -> list[dict]:
        sql = ("SELECT s.slot_id, s.date, s.time_window FROM slots s "
               "JOIN technicians t ON t.tech_id = s.tech_id WHERE s.booked = 0 AND s.date = ?")
        params: list = [date]
        if time_window:
            sql += " AND s.time_window = ?"
            params.append(time_window)
        if appliance_type:
            sql += " AND LOWER(t.skills) LIKE ?"
            params.append(f"%{appliance_type.lower()}%")
        sql += " ORDER BY s.time_window, s.slot_id LIMIT ?"
        params.append(limit)
        return self._all(sql, tuple(params))

    def get_slot(self, slot_id: str) -> dict | None:
        return self._one("SELECT s.*, t.skills FROM slots s JOIN technicians t ON t.tech_id = s.tech_id "
                         "WHERE s.slot_id = ?", (slot_id,))

    # ------------------------------------------------------------------ read: visits
    def get_visit(self, customer_id: str, visit_id: str) -> dict | None:
        return self._one(
            "SELECT v.visit_id, v.appliance_id, v.slot_id, v.issue, v.status, s.date, s.time_window "
            "FROM visits v JOIN slots s ON s.slot_id = v.slot_id "
            "WHERE v.visit_id = ? AND v.customer_id = ?", (visit_id, customer_id))

    def active_visit_for_appliance(self, customer_id: str, appliance_id: str) -> dict | None:
        return self._one(
            "SELECT v.visit_id, v.appliance_id, v.slot_id, v.status, s.date, s.time_window "
            "FROM visits v JOIN slots s ON s.slot_id = v.slot_id "
            "WHERE v.customer_id = ? AND v.appliance_id = ? AND v.status = 'booked'",
            (customer_id, appliance_id))

    def list_appliance_visits(self, customer_id: str, appliance_id: str) -> list[dict]:
        """One appliance's visits, oldest first, with the issue (repair history for get_visit_history)."""
        return self._all(
            "SELECT v.visit_id, v.status, s.date, s.time_window, v.issue "
            "FROM visits v JOIN slots s ON s.slot_id = v.slot_id WHERE v.customer_id = ? AND v.appliance_id = ? "
            "ORDER BY s.date, v.visit_id", (customer_id, appliance_id))

    def list_visits(self, customer_id: str) -> list[dict]:
        return self._all(
            "SELECT v.visit_id, v.appliance_id, v.status, s.date, s.time_window "
            "FROM visits v JOIN slots s ON s.slot_id = v.slot_id WHERE v.customer_id = ? "
            "ORDER BY v.visit_id", (customer_id,))

    # ------------------------------------------------------------------ write: visits (atomic)
    @staticmethod
    def _claim_slot(conn, slot_id: str):
        cur = conn.execute("UPDATE slots SET booked = 1 WHERE slot_id = ? AND booked = 0", (slot_id,))
        if cur.rowcount != 1:
            raise SlotUnavailable(slot_id)

    @staticmethod
    def _finish(conn, token: str, idem_key: str, result: dict, now_iso: str):
        """Mark the confirmation token used and store the idempotent result - inside the same tx."""
        conn.execute("UPDATE pending_actions SET status = 'executed' WHERE token = ?", (token,))
        conn.execute("INSERT OR IGNORE INTO idempotency (key, result_json, created_at) VALUES (?,?,?)",
                     (idem_key, json.dumps(result), now_iso))

    def create_visit(self, customer_id: str, appliance_id: str, slot_id: str, issue: str | None,
                     token: str, idem_key: str, now_iso: str) -> dict:
        with self.tx() as c:
            if c.execute("SELECT 1 FROM visits WHERE customer_id=? AND appliance_id=? AND status='booked'",
                         (customer_id, appliance_id)).fetchone():
                raise ActiveVisitExists(appliance_id)
            self._claim_slot(c, slot_id)
            n = c.execute("SELECT COALESCE(MAX(CAST(SUBSTR(visit_id, 3) AS INTEGER)), 5000) + 1 FROM visits"
                          ).fetchone()[0]
            visit_id = f"V-{n}"
            c.execute("INSERT INTO visits (visit_id, customer_id, appliance_id, slot_id, issue, status, created_at) "
                      "VALUES (?,?,?,?,?,'booked',?)", (visit_id, customer_id, appliance_id, slot_id, issue, now_iso))
            slot = c.execute("SELECT date, time_window FROM slots WHERE slot_id=?", (slot_id,)).fetchone()
            result = {"visit_id": visit_id, "appliance_id": appliance_id, "slot_id": slot_id,
                      "date": slot["date"], "time_window": slot["time_window"], "status": "booked"}
            self._finish(c, token, idem_key, result, now_iso)
            return result

    def cancel_visit(self, customer_id: str, visit_id: str, token: str, idem_key: str, now_iso: str) -> dict:
        with self.tx() as c:
            v = c.execute("SELECT slot_id, appliance_id FROM visits WHERE visit_id=? AND customer_id=? "
                          "AND status='booked'", (visit_id, customer_id)).fetchone()
            if not v:
                raise VisitNotActive(visit_id)
            c.execute("UPDATE visits SET status='cancelled' WHERE visit_id=?", (visit_id,))
            c.execute("UPDATE slots SET booked=0 WHERE slot_id=?", (v["slot_id"],))
            result = {"visit_id": visit_id, "appliance_id": v["appliance_id"], "status": "cancelled"}
            self._finish(c, token, idem_key, result, now_iso)
            return result

    def reschedule_visit(self, customer_id: str, visit_id: str, new_slot_id: str, token: str,
                         idem_key: str, now_iso: str) -> dict:
        """Atomic: claim the new slot, free the old one, repoint the visit. All or nothing."""
        with self.tx() as c:
            v = c.execute("SELECT slot_id, appliance_id FROM visits WHERE visit_id=? AND customer_id=? "
                          "AND status='booked'", (visit_id, customer_id)).fetchone()
            if not v:
                raise VisitNotActive(visit_id)
            self._claim_slot(c, new_slot_id)
            c.execute("UPDATE slots SET booked=0 WHERE slot_id=?", (v["slot_id"],))
            c.execute("UPDATE visits SET slot_id=? WHERE visit_id=?", (new_slot_id, visit_id))
            slot = c.execute("SELECT date, time_window FROM slots WHERE slot_id=?", (new_slot_id,)).fetchone()
            result = {"visit_id": visit_id, "appliance_id": v["appliance_id"], "slot_id": new_slot_id,
                      "date": slot["date"], "time_window": slot["time_window"], "status": "booked"}
            self._finish(c, token, idem_key, result, now_iso)
            return result

    # ------------------------------------------------------------------ idempotency / pending confirmations
    def get_idem(self, key: str) -> dict | None:
        row = self._one("SELECT result_json FROM idempotency WHERE key = ?", (key,))
        return json.loads(row["result_json"]) if row else None

    def create_pending(self, token: str, customer_id: str, tool: str, args: dict, expires_at: str):
        with self.tx() as c:
            c.execute("INSERT INTO pending_actions (token, customer_id, tool, args_json, expires_at, status) "
                      "VALUES (?,?,?,?,?, 'pending')", (token, customer_id, tool, json.dumps(args), expires_at))

    def get_pending(self, token: str, customer_id: str) -> dict | None:
        row = self._one("SELECT * FROM pending_actions WHERE token = ? AND customer_id = ?", (token, customer_id))
        if row:
            row["args"] = json.loads(row["args_json"])
        return row

    def set_pending_status(self, token: str, status: str):
        with self.tx() as c:
            c.execute("UPDATE pending_actions SET status = ? WHERE token = ?", (status, token))

    # ------------------------------------------------------------------ agent checkpoints (Task 3d)
    def save_agent_step(self, run_id: str, step: int, payload_json: str, status: str):
        with self.tx() as c:
            c.execute("INSERT INTO agent_runs (run_id, step, scratchpad_json, status) VALUES (?,?,?,?)",
                      (run_id, step, payload_json, status))

    def load_agent_run(self, run_id: str) -> dict | None:
        return self._one("SELECT run_id, step, scratchpad_json, status FROM agent_runs WHERE run_id = ? "
                         "ORDER BY rowid DESC LIMIT 1", (run_id,))

    # ------------------------------------------------------------------ sessions (conversation state)
    def load_session(self, session_id: str, customer_id: str) -> dict | None:
        """Filtered by customer: a session id of another customer is invisible."""
        return self._one("SELECT * FROM sessions WHERE session_id = ? AND customer_id = ?",
                         (session_id, customer_id))

    def save_session(self, session_id: str, customer_id: str, state_json: str, turn: int, now_iso: str):
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO sessions (session_id, customer_id, state_json, updated_at) "
                      "VALUES (?,?,?,?)", (session_id, customer_id, state_json, now_iso))
            cur = c.execute("UPDATE sessions SET state_json=?, updated_at=? WHERE session_id=? AND customer_id=?",
                            (state_json, now_iso, session_id, customer_id))
            if cur.rowcount != 1:
                raise PermissionError("session belongs to another customer")
            c.execute("INSERT INTO state_history (session_id, turn, state_json) VALUES (?,?,?)",
                      (session_id, turn, state_json))

    # ------------------------------------------------------------------ long-term memory (M3)
    def list_memories(self, customer_id: str) -> list[dict]:
        return self._all("SELECT * FROM memories WHERE customer_id = ? ORDER BY category, key", (customer_id,))

    def upsert_memory(self, customer_id: str, key: str, value: str, category: str, importance: float,
                      session_id: str, now_iso: str):
        with self.tx() as c:
            c.execute("INSERT INTO memories (customer_id, key, value, category, importance, consent, created_at, "
                      "updated_at, source_session) VALUES (?,?,?,?,?,1,?,?,?) "
                      "ON CONFLICT (customer_id, key) DO UPDATE SET value=excluded.value, "
                      "category=excluded.category, importance=excluded.importance, updated_at=excluded.updated_at, "
                      "source_session=excluded.source_session",
                      (customer_id, key, value, category, importance, now_iso, now_iso, session_id))
            c.execute("DELETE FROM memory_embeddings WHERE customer_id = ? AND key = ?", (customer_id, key))

    def delete_memory(self, customer_id: str, key: str, key_hash: str, now_iso: str):
        with self.tx() as c:
            c.execute("DELETE FROM memories WHERE customer_id = ? AND key = ?", (customer_id, key))
            c.execute("DELETE FROM memory_embeddings WHERE customer_id = ? AND key = ?", (customer_id, key))
            c.execute("INSERT INTO tombstones (customer_id, key_hash, created_at) VALUES (?,?,?)",
                      (customer_id, key_hash, now_iso))

    def save_embedding(self, customer_id: str, key: str, vector: list[float]):
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO memory_embeddings (customer_id, key, vector) VALUES (?,?,?)",
                      (customer_id, key, json.dumps(vector)))

    def get_embeddings(self, customer_id: str) -> dict[str, list[float]]:
        rows = self._all("SELECT key, vector FROM memory_embeddings WHERE customer_id = ?", (customer_id,))
        return {r["key"]: json.loads(r["vector"]) for r in rows}

    def scrub_sessions(self, customer_id: str, pattern) -> int:
        """Replace a forgotten value in this customer's saved conversation states and agent checkpoints."""
        changed = 0
        with self.tx() as c:
            sessions = [r[0] for r in c.execute("SELECT session_id FROM sessions WHERE customer_id = ?",
                                                (customer_id,))]
            for sid in sessions:
                for table, where in (("sessions", "session_id = ?"), ("state_history", "session_id = ?")):
                    for row in c.execute(f"SELECT rowid, state_json FROM {table} WHERE {where}", (sid,)).fetchall():
                        new = pattern.sub("[forgotten]", row[1])
                        if new != row[1]:
                            c.execute(f"UPDATE {table} SET state_json = ? WHERE rowid = ?", (new, row[0]))
                            changed += 1
            # Agent checkpoints (Task 3d) copy the retrieved memories into their scratchpad; the table has no
            # customer column, so the owner is read from the checkpoint itself.
            for rowid, payload in c.execute("SELECT rowid, scratchpad_json FROM agent_runs").fetchall():
                if not payload or not pattern.search(payload):
                    continue
                try:
                    owner = json.loads(payload).get("customer_id")
                except (ValueError, AttributeError):
                    continue
                if owner == customer_id:
                    c.execute("UPDATE agent_runs SET scratchpad_json = ? WHERE rowid = ?",
                              (pattern.sub("[forgotten]", payload), rowid))
                    changed += 1
        return changed
