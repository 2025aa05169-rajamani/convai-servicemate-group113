"""Data access layer. Owner: M1. All queries MUST filter by customer_id (privacy isolation)."""
import sqlite3


class Repo:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row

    def init_schema(self):
        # TODO[M1]: execute schema.sql, then seed.py loads synthetic data (>= 4 customers, 8 appliances, 40 slots)
        raise NotImplementedError

    # TODO[M1]: get_appliance(customer_id, appliance_id) -> row | None   (ownership check)
    # TODO[M1]: get_warranty, list_slots(date, window, type), get_visit(customer_id, visit_id)
    # TODO[M1]: create_visit / cancel_visit inside a single transaction (slot.booked toggle + visit row)
    # TODO[M1]: idempotency get/put; pending_actions create/consume
    # TODO[M3]: memory CRUD (upsert_memory, delete_memory + embeddings + tombstone, list_memories)
