"""Token budget (Task 4e and Task 6: whole prompt + 400 reply tokens <= 3000). Owner: M3.

Tokens are counted with the active model's own tokenizer plus a fixed cost per chat message. Without
`transformers` (unit tests) a characters/4 estimate is used instead.

"priority" (ours) never cuts the system prompt, the conversation state or the customer's message.
When the prompt is too long it cuts, in this order:
  1. the oldest history messages
  2. older ReAct observations (the last two are always kept)
  3. the lowest-scored memories
  4. tool descriptions (names and arguments stay)
  5. the customer's message, if it alone is too long (customer is told)
"truncate_oldest" (alternative for comparison) drops whole messages from the front until it fits.
Every cut is reported in the BudgetReport, shown in the UI and logged.
"""
import json

from servicemate import config
from servicemate.contracts import BudgetReport

MESSAGE_OVERHEAD = 5
MAX_USER_TOKENS = 600
KEEP_LAST_OBSERVATIONS = 2


class BudgetManager:
    def __init__(self, limit: int = 3000, reply_reserve: int = 400, strategy: str = "priority",
                 model_key: str | None = None, count_fn=None):
        self.limit, self.reply_reserve, self.strategy = limit, reply_reserve, strategy
        self.max_prompt = limit - reply_reserve
        self.count_fn = count_fn or self._tokenizer_counter(model_key or config.DEFAULT_MODEL)

    @staticmethod
    def _tokenizer_counter(model_key: str):
        try:
            from servicemate.llm.client import get_tokenizer
            tok = get_tokenizer(model_key)
            return lambda text: len(tok.encode(text, add_special_tokens=False))
        except Exception:  # noqa: BLE001 - no transformers/model files: fall back to an estimate
            return lambda text: len(text) // 4 + 1

    def count(self, text: str) -> int:
        return self.count_fn(text) + MESSAGE_OVERHEAD

    def total(self, messages: list[dict]) -> int:
        return sum(self.count(m["content"]) for m in messages)

    # ------------------------------------------------------------------ main entry
    def build_prompt(self, parts: dict) -> tuple[list[dict], BudgetReport]:
        if self.strategy == "truncate_oldest":
            messages, cuts = self._truncate_oldest(parts)
        else:
            messages, cuts = self._priority(parts)
        used = self.total(messages)
        assert used + self.reply_reserve <= self.limit, "token budget exceeded"
        report = BudgetReport(limit=self.limit, reply_reserve=self.reply_reserve, total_prompt_tokens=used,
                              used_by_part=self._used_by_part(messages), cuts=cuts)
        return [{"role": m["role"], "content": m["content"]} for m in messages], report

    # ------------------------------------------------------------------ strategy 1: priority cuts
    def _priority(self, parts: dict):
        cuts = []
        user = parts.get("user", "")
        if self.count_fn(user) > MAX_USER_TOKENS:
            user = self._shorten(user, MAX_USER_TOKENS) + " [message shortened]"
            cuts.append({"part": "user", "what": "end of a very long message", "tokens": self.count_fn(
                parts["user"]) - MAX_USER_TOKENS, "reason": f"message over {MAX_USER_TOKENS} tokens"})
        tools = list(parts.get("tools") or [])
        memory = list(parts.get("memory") or [])
        history = list(parts.get("history") or [])
        scratch = list(parts.get("scratchpad") or [])

        def assemble():
            return self._assemble(parts, tools, memory, history, scratch, user)

        dropped = 0
        while self.total(assemble()) > self.max_prompt and history:
            dropped += self.count(history.pop(0)["content"])
        if dropped:
            cuts.append({"part": "history", "what": f"{len(parts['history']) - len(history)} oldest message(s)",
                         "tokens": dropped, "reason": "over budget"})

        dropped = 0
        while self.total(assemble()) > self.max_prompt and len(scratch) > KEEP_LAST_OBSERVATIONS:
            dropped += self.count(scratch.pop(0)["content"])
        if dropped:
            cuts.append({"part": "scratchpad", "what": f"{len(parts['scratchpad']) - len(scratch)} older step(s)",
                         "tokens": dropped, "reason": "over budget"})

        dropped = 0
        while self.total(assemble()) > self.max_prompt and memory:
            item = memory.pop()
            dropped += self.count(json.dumps(item))
        if dropped:
            cuts.append({"part": "memory", "what": f"{len(parts['memory']) - len(memory)} lowest-scored item(s)",
                         "tokens": dropped, "reason": "over budget"})

        if self.total(assemble()) > self.max_prompt and tools:
            before = self.total(assemble())
            tools = [{"name": t.get("name"), "args": t.get("args", t.get("parameters"))} for t in tools]
            cuts.append({"part": "tools", "what": "tool descriptions", "tokens": before - self.total(assemble()),
                         "reason": "over budget"})

        over = self.total(assemble()) - self.max_prompt
        if over > 0:
            keep = max(self.count_fn(user) - over - 20, 20)
            cuts.append({"part": "user", "what": "end of the message", "tokens": self.count_fn(user) - keep,
                         "reason": "fixed parts fill the budget"})
            user = self._shorten(user, keep) + " [message shortened]"
        return assemble(), cuts

    # ------------------------------------------------------------------ strategy 2: truncate oldest
    def _truncate_oldest(self, parts: dict):
        messages = self._assemble(parts, parts.get("tools"), parts.get("memory"), parts.get("history", []),
                                  parts.get("scratchpad", []), parts.get("user", ""))
        cuts = []
        while self.total(messages) > self.max_prompt and len(messages) > 1:
            m = messages.pop(0)
            cuts.append({"part": m["part"], "what": "oldest message", "tokens": self.count(m["content"]),
                         "reason": "over budget"})
        if self.total(messages) > self.max_prompt:
            m = messages[0]
            m["content"] = self._shorten(m["content"], self.max_prompt - MESSAGE_OVERHEAD - 20)
            cuts.append({"part": m["part"], "what": "end of the message", "tokens": 0, "reason": "over budget"})
        return messages, cuts

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _assemble(parts, tools, memory, history, scratch, user) -> list[dict]:
        """Same order as agent/common.simple_build; each message remembers which part it came from."""
        msgs = [{"role": "system", "content": parts.get("system", ""), "part": "system"}]
        if tools:
            msgs.append({"role": "system", "content": "Tools: " + json.dumps(tools), "part": "tools"})
        if parts.get("state"):
            msgs.append({"role": "system", "content": "Conversation state: " + parts["state"], "part": "state"})
        if memory:
            msgs.append({"role": "system", "content": "Customer memory: " + json.dumps(memory), "part": "memory"})
        msgs += [{**m, "part": "history"} for m in history]
        msgs.append({"role": "user", "content": user, "part": "user"})
        msgs += [{**m, "part": "scratchpad"} for m in scratch]
        return msgs

    def _used_by_part(self, messages: list[dict]) -> dict:
        used = {}
        for m in messages:
            used[m["part"]] = used.get(m["part"], 0) + self.count(m["content"])
        return used

    def _shorten(self, text: str, max_tokens: int) -> str:
        """Cut text to roughly max_tokens, re-checking with the real counter."""
        while text and self.count_fn(text) > max_tokens:
            text = text[: int(len(text) * max_tokens / self.count_fn(text) * 0.95)]
        return text
