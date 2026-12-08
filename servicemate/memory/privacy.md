# Privacy rules (Task 4d) – Owner: M3

| # | Rule | How the code enforces it | Why |
|---|---|---|---|
| 1 | Ask before saving any personal preference. | `manager._memory_turn` only creates a pending `memory_save`; `LongTermMemory.upsert` refuses when `consent` is false. Nothing is written until the customer's next message is an explicit yes. | Consent and a stated purpose before storing personal data (DPDP Act 2023, GDPR Art. 6). |
| 2 | A refused detail is not kept anywhere. | On "no", the manager removes the value from the conversation state and from saved session rows (`state.scrub`, `memory.scrub`). | The customer said no; a copy in the transcript would still be storage. |
| 3 | "What do you remember about me?" is answered from the database only. | `LongTermMemory.describe` builds the answer from the `memories` table; no LLM call. | The model could invent or mix up facts; the database is the truth. |
| 4 | Each customer's data is separate. | Every memory and session query filters by `customer_id`; a session id of another customer cannot be loaded. Tested in `test_memory.py` and `test_state.py`. | One customer must never see another's data. |
| 5 | Forget means forget everywhere. | `forget` deletes the memory row and its embedding, writes a tombstone that holds only a hash of the key, and replaces the value in saved conversation states, history and summaries with `[forgotten]`. | A fact that survives in a summary or transcript has not been forgotten (GDPR Art. 17). |
| 6 | No personal details in the log. | M4's logger stores a pseudonym instead of the customer id, scrubs emails, phones, names and addresses, and never writes prompt or reply text. Memory events log only the operation and the key, never the value. | The log is shared in the submission. |
| 7 | Keep only what the service needs. | Only service preferences (time window, contact channel, language, access notes) and service events (bookings) are stored. | Data minimisation. |
| 8 | Synthetic data only. | Seed data in `db/seed.py` is invented. | Brief requirement. |

Service events (a confirmed booking, cancellation or reschedule) are saved without a consent question, because they are part of the service record the customer created by confirming the change. They are listed in "What do you remember about me?", and the same booking is in the `visits` table anyway.

Known limit: the local LLM response cache (`.cache/`) and the optional debug log (`logs/debug/`) may hold model text. Both are local-only and git-ignored; delete them after a forget request in a real deployment.
