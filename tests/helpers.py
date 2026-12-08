"""Test helpers (M1)."""


def book(registry, customer: str, appliance: str, slot: str):
    """Propose + confirm a booking. Returns (propose_result, book_result)."""
    p = registry.call("propose_booking", {"appliance_id": appliance, "slot_id": slot}, customer_id=customer)
    assert p.ok and p.needs_confirmation, p
    return p, registry.call("book_visit", {}, customer_id=customer, confirmed_token=p.pending_token)
