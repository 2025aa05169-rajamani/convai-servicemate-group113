"""Tool implementations. Owner: M1. Business rules live HERE, not in the prompt."""

# TODO[M1]: get_customer_appliances(customer_id)
# TODO[M1]: check_warranty(customer_id, appliance_id) -> {in_warranty, end_date, plan}
# TODO[M1]: check_availability(date, window, appliance_type) -> [slots]   (date within 30 days, not past)
# TODO[M1]: get_visit_status(customer_id, visit_id)
# TODO[M1]: propose_booking(customer_id, appliance_id, slot_id, issue) -> pending token  (rule: one active visit per appliance)
# TODO[M1]: book_visit(customer_id, token)       (WRITE; idempotent)
# TODO[M1]: propose_cancel(customer_id, visit_id) (rule: >= 24h before visit)
# TODO[M1]: cancel_visit(customer_id, token)     (WRITE; idempotent)
# TODO[M1]: reschedule_visit (atomic cancel + book)
# TODO[M4]: failure-injection hooks (timeout / db error) for Task 3d tests
