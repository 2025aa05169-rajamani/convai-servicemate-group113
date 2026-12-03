# Privacy rules (Task 4d) – Owner: M3
TODO[M3]: finalise and justify.
1. Ask consent before saving any preference ("Shall I remember that you prefer mornings?").
2. "What do you remember about me?" answered from the DB only.
3. All queries filtered by customer_id; test cross-customer leakage.
4. Logs carry only an HMAC pseudonym and hashes; scrubber removes phones/emails (M4 implements).
5. Forget = delete everywhere (memories, embeddings, summaries, cache, debug logs) + tombstone.
6. Synthetic data only.
