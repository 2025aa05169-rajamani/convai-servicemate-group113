"""Long-term memory (Task 4c). Owner: M3."""


class LongTermMemory:
    def __init__(self, repo, llm=None, retriever: str = "keyword"):  # "keyword" | "embedding"
        self.repo, self.llm, self.retriever = repo, llm, retriever

    def retrieve(self, customer_id: str, query: str, k: int = 5, token_cap: int = 300) -> list[dict]:
        """score = 0.5*relevance + 0.3*recency_decay + 0.2*importance.
        TODO[M3]: A) keyword overlap relevance, B) embedding cosine relevance (numpy). Compare in eval."""
        raise NotImplementedError

    def upsert(self, customer_id: str, key: str, value: str, category: str, consent: bool):
        """TODO[M3]: replace existing key (changed fact); refuse if no consent or tombstoned."""
        raise NotImplementedError

    def forget(self, customer_id: str, key: str):
        """TODO[M3]: delete row + embedding + purge from summaries/cache; add tombstone hash. Verify by test."""
        raise NotImplementedError

    def describe(self, customer_id: str) -> str:
        """'What do you remember about me?' -> read straight from DB, no LLM invention. TODO[M3]"""
        raise NotImplementedError
