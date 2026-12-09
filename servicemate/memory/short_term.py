"""Short-term memory strategies (Task 4b). Owner: M3.

Both strategies read and trim `state.history`, which is saved with the conversation state.
Key details (appliance, date, time window, visit id) are also kept in `state.slots`, so they
survive even when a strategy drops the turn where they were said.
"""
from servicemate.llm.gen_settings import gen_kwargs

SUMMARY_PROMPT = ("Summarise this customer-service conversation in at most 60 words. Keep appliance ids, visit "
                  "ids, dates, time windows, the customer's request and any decision. Do not add anything new.")


class SlidingWindow:
    """Keep only the last k messages (k=6 means the last 3 exchanges)."""
    name = "window"

    def __init__(self, k: int = 6):
        self.k = k

    def build(self, state) -> list[dict]:
        state.history = state.history[-self.k:]
        return list(state.history)


class RollingSummary:
    """Keep the last few messages word for word and fold older ones into a short summary."""
    name = "summary"

    def __init__(self, llm, keep_last: int = 4, max_messages: int = 8):
        self.llm, self.keep_last, self.max_messages = llm, keep_last, max_messages

    def build(self, state) -> list[dict]:
        if len(state.history) > self.max_messages:
            older, state.history = state.history[:-self.keep_last], state.history[-self.keep_last:]
            state.summary = self.summarise(state.summary, older)
        messages = list(state.history)
        if state.summary:
            messages.insert(0, {"role": "system", "content": "Earlier in this conversation: " + state.summary})
        return messages

    def summarise(self, old_summary: str, messages: list[dict]) -> str:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        if old_summary:
            text = f"Summary so far: {old_summary}\n{text}"
        try:
            res = self.llm.chat([{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": text}],
                                **gen_kwargs("summary"))
            return res.text.strip()
        except Exception:  # noqa: BLE001 - a summary must never break the turn
            users = [m["content"] for m in messages if m["role"] == "user"]
            return (old_summary + " Customer said: " + " | ".join(users)).strip()[-500:]
