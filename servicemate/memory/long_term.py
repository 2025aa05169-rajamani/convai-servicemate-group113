"""Long-term memory (Task 4c). Owner: M3.

What is stored (table `memories`, one row per customer and key):
  preference / profile  facts the customer agreed to let us keep, e.g. preferred_window = evening
  event                 important past events, e.g. a confirmed booking (part of the service record)

Write path: nothing personal is saved without consent; keys and values are normalised, so a changed
fact ("evenings suit me better") overwrites the old row instead of sitting beside it.
Forget: deletes the row and its embedding, writes a tombstone (hash only) and removes the value from
saved conversation states and summaries.
Read: score = 0.5 * relevance + 0.3 * recency + 0.2 * importance. Relevance is either keyword overlap
("keyword") or cosine similarity of embeddings ("embedding"); both are compared in eval/m3_experiments.py.
"""
import hashlib
import math
import re
from datetime import datetime

from servicemate import config

WINDOWS = ("morning", "afternoon", "evening")
CHANNELS = ("sms", "email", "call", "phone", "whatsapp")
KEY_WORDS = {
    "preferred_window": {"window", "time", "timing", "slot", "usual", "visit"},
    "contact_channel": {"contact", "contacted", "channel", "notify", "reach", "message", "sms", "email"},
    "preferred_language": {"language"},
}
LABELS = {"preferred_window": "preferred visit time", "contact_channel": "contact channel",
          "preferred_language": "language"}
IMPORTANCE = {"preference": 0.6, "profile": 0.5, "event": 0.4}


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower().replace("_", " ")))


def value_pattern(value: str):
    return re.compile(r"(?<!\w)" + re.escape(value) + r"(?!\w)", re.I)


def keys_in_text(text: str) -> list[str]:
    """Canonical memory keys the customer's own words point to, e.g. 'how I like to be contacted' -> contact_channel."""
    found = words(text)
    named = {"preferred_window": {"time", "timing", "window", *WINDOWS, *(w + "s" for w in WINDOWS)},
             "contact_channel": {"contact", "contacted", "channel", "notify", "reach", *CHANNELS},
             "preferred_language": {"language"}}
    return [k for k, hints in named.items() if found & hints]


def normalise(key: str, value: str) -> tuple[str, str]:
    """Map the model's free key/value to one canonical key, e.g. ('visit_time', 'Evenings') -> ('preferred_window', 'evening')."""
    found = words(value)
    for w in WINDOWS:
        if w in found or w + "s" in found:
            return "preferred_window", w
    for c in CHANNELS:
        if c in found:
            return "contact_channel", c
    for canonical, hints in KEY_WORDS.items():
        if key == canonical or words(key) & hints:
            return canonical, value.strip()
    return re.sub(r"\W+", "_", key.strip().lower()).strip("_")[:40], value.strip()


class LongTermMemory:
    def __init__(self, repo, llm=None, retriever: str = "keyword", telemetry=None, now_fn=None):
        self.repo, self.llm, self.retriever, self.telemetry = repo, llm, retriever, telemetry
        self.now_fn = now_fn or config.now

    # ------------------------------------------------------------------ write
    def upsert(self, customer_id: str, key: str, value: str, category: str = "preference", consent: bool = False,
               session_id: str = "") -> bool:
        if not consent:
            self._log("consent", key=key, saved=False)
            return False
        key, value = normalise(key, value)
        self.repo.upsert_memory(customer_id, key, value, category, IMPORTANCE.get(category, 0.5), session_id,
                                self.now_fn().isoformat())
        self._log("upsert", key=key, category=category)
        return True

    def remember_event(self, customer_id: str, key: str, text: str, session_id: str = ""):
        """A confirmed booking, cancellation or reschedule: a service record, so no consent question."""
        self.repo.upsert_memory(customer_id, key, text, "event", IMPORTANCE["event"], session_id,
                                self.now_fn().isoformat())
        self._log("upsert", key=key, category="event")

    def forget(self, customer_id: str, key: str, value: str = "") -> list[dict]:
        row = self._find(customer_id, key, value)
        if not row:
            return []
        key_hash = hashlib.sha256(f"{customer_id}|{row['key']}".encode()).hexdigest()[:16]
        self.repo.delete_memory(customer_id, row["key"], key_hash, self.now_fn().isoformat())
        self.scrub(customer_id, row["value"])
        self._log("forget", key=row["key"])
        return [row]

    def scrub(self, customer_id: str, value: str):
        """Remove a value from saved conversation states and summaries (used by forget and refused consent)."""
        self.repo.scrub_sessions(customer_id, value_pattern(value))

    def _find(self, customer_id: str, key: str, value: str) -> dict | None:
        rows = [r for r in self.repo.list_memories(customer_id) if r["category"] != "event"]
        canonical = normalise(key, value or key)[0]
        for r in rows:
            if r["key"] == canonical:
                return r
        hint = words(key) | words(value)
        return next((r for r in rows if hint & (words(r["key"]) | words(r["value"]))), None)

    # ------------------------------------------------------------------ read
    def describe(self, customer_id: str) -> str:
        """'What do you remember about me?' - built from the database only, never by the LLM."""
        rows = self.repo.list_memories(customer_id)
        self._log("describe", count=len(rows))
        if not rows:
            return "I don't have any saved details about you."
        facts = [f"{LABELS.get(r['key'], r['key'].replace('_', ' '))}: {r['value']}"
                 for r in rows if r["category"] != "event"]
        events = [r["value"] for r in rows if r["category"] == "event"]
        text = "Here is what I have saved about you."
        if facts:
            text += " Your details - " + "; ".join(facts) + "."
        if events:
            text += " Past visits - " + "; ".join(events) + "."
        return text + " You can ask me to forget any of these."

    def retrieve(self, customer_id: str, query: str, k: int = 5, token_cap: int = 300) -> list[dict]:
        rows = self.repo.list_memories(customer_id)
        if not rows:
            return []
        if self.retriever == "embedding" and self.llm is not None:
            relevance = self._embedding_relevance(customer_id, query, rows)
        else:
            relevance = self._keyword_relevance(query, rows)
        now = self.now_fn()
        scored = []
        for r in rows:
            days = max((now - datetime.fromisoformat(r["updated_at"])).days, 0)
            score = 0.5 * relevance[r["key"]] + 0.3 * math.exp(-days / 30) + 0.2 * r["importance"]
            scored.append({"key": r["key"], "value": r["value"], "category": r["category"], "score": round(score, 3)})
        scored.sort(key=lambda m: m["score"], reverse=True)
        result, used = [], 0
        for m in scored[:k]:
            cost = len(f"{m['key']}: {m['value']}") // 4 + 1
            if used + cost > token_cap:
                break
            result.append(m)
            used += cost
        self._log("retrieve", retriever=self.retriever, count=len(result))
        return result

    @staticmethod
    def _keyword_relevance(query: str, rows: list[dict]) -> dict[str, float]:
        q = words(query)
        for canonical, hints in KEY_WORDS.items():
            if q & hints:
                q |= words(canonical)
        out = {}
        for r in rows:
            m = words(r["key"]) | words(r["value"])
            out[r["key"]] = len(q & m) / len(m) if m else 0.0
        return out

    def _embedding_relevance(self, customer_id: str, query: str, rows: list[dict]) -> dict[str, float]:
        stored = self.repo.get_embeddings(customer_id)
        for r in rows:
            if r["key"] not in stored:
                stored[r["key"]] = self.llm.embed([f"{r['key'].replace('_', ' ')}: {r['value']}"])[0]
                self.repo.save_embedding(customer_id, r["key"], stored[r["key"]])
        q = self.llm.embed([query])[0]
        out = {}
        for r in rows:
            v = stored[r["key"]]
            norm = math.sqrt(sum(a * a for a in q)) * math.sqrt(sum(b * b for b in v)) or 1.0
            out[r["key"]] = max(sum(a * b for a, b in zip(q, v)) / norm, 0.0)
        return out

    def _log(self, op: str, **fields):
        if self.telemetry is not None:
            self.telemetry.log("memory", op=op, **fields)
