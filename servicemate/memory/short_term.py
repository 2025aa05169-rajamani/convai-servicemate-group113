"""Short-term memory strategies (Task 4b). Owner: M3."""


class SlidingWindow:
    def __init__(self, k: int = 6):
        self.k = k

    def build(self, turns: list[dict]) -> list[dict]:
        """TODO[M3]: keep last k turns. Measure tokens and which facts are dropped."""
        raise NotImplementedError


class RollingSummary:
    def __init__(self, llm, keep_last: int = 3):
        self.llm, self.keep_last = llm, keep_last

    def build(self, turns: list[dict], prior_summary: str) -> tuple[str, list[dict]]:
        """TODO[M3]: summarise older turns (preserve slots, ids, decisions), keep last N verbatim."""
        raise NotImplementedError
