"""Token budget manager – Task 4(e) and Task 6 (3000 total incl. 400 reply). Owner: M3."""
from dataclasses import dataclass, field

ALLOCATION = {  # priority order, tokens (initial targets; tune from measurements)
    "system": 450, "tools": 400, "state": 250, "memory": 300, "history": 700, "scratchpad": 500,
}


@dataclass
class BudgetReport:
    limit: int
    reply_reserve: int
    used_by_part: dict = field(default_factory=dict)
    cuts: list = field(default_factory=list)   # e.g. {"part":"history","what":"turns 1-4","tokens":312,"reason":"over budget"}
    total_prompt_tokens: int = 0


class BudgetManager:
    def __init__(self, limit: int = 3000, reply_reserve: int = 400, strategy: str = "priority"):
        # strategy: "priority" (ours) | "truncate_oldest" (alternative, Task 4e comparison)
        self.limit, self.reply_reserve, self.strategy = limit, reply_reserve, strategy

    def count(self, text: str) -> int:
        """TODO[M3]: count with the ACTIVE model's real tokenizer (llm.client.get_tokenizer(model_key));
        chat-template overhead per message must be added. Validate against tokens_in in the llm_call log.
        Safety margin can be small now (exact tokenizer), but keep it for template overhead."""
        raise NotImplementedError

    def build_prompt(self, parts: dict) -> tuple[list[dict], BudgetReport]:
        """Enforce total_prompt_tokens + reply_reserve <= limit.

        Cut cascade: older turns -> summary; low-score memories; truncate observations; prune tool schemas.
        TODO[M3]: edge cases: single huge user message (truncate + notify), system+tools > budget,
                  40-turn session. Assert invariant at the end; log event=budget with BudgetReport.
        """
        raise NotImplementedError
