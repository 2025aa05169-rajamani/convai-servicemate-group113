"""FROZEN interface contracts. Every member codes against these, never against another member's module.

Change rule: any edit here needs all 4 members' approval (it is the only shared dependency).
Each member can develop and unit-test alone using servicemate/fakes.py.
"""
from dataclasses import dataclass, field
from typing import Any, Protocol


# ------------------------------------------------------------------ shared data shapes
@dataclass
class LLMResult:                       # produced by M4's LLMClient
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    cache_hit: bool = False


@dataclass
class ToolResult:                      # produced by M1's ToolRegistry; consumed by M2, M3, M4
    ok: bool
    data: dict = field(default_factory=dict)
    error_code: str | None = None      # e.g. NOT_OWNER, NO_SLOTS, RULE_CANCEL_24H, DB_ERROR, TIMEOUT
    error: str | None = None
    needs_confirmation: bool = False   # True when a pending action token was created
    pending_token: str | None = None
    duplicate: bool = False            # idempotent repeat


@dataclass
class BudgetReport:                    # produced by M3's BudgetManager; consumed by UI (M1) and logs (M4)
    limit: int
    reply_reserve: int
    total_prompt_tokens: int
    used_by_part: dict = field(default_factory=dict)
    cuts: list = field(default_factory=list)   # {"part","what","tokens","reason"}


# ------------------------------------------------------------------ interfaces (Protocols)
class LLM(Protocol):                   # implemented by M4 (llm/client.py)
    def chat(self, messages: list[dict], *, temperature: float = 0.0, json_mode: bool = False,
             max_tokens: int = 400, purpose: str = "parse", case_id: str | None = None) -> LLMResult: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Tools(Protocol):                 # implemented by M1 (tools/registry.py)
    def call(self, name: str, args: dict, *, customer_id: str, confirmed_token: str | None = None) -> ToolResult: ...
    def schemas_for(self, intent: str) -> list[dict]: ...


class Memory(Protocol):                # implemented by M3 (memory/long_term.py)
    def retrieve(self, customer_id: str, query: str, k: int = 5, token_cap: int = 300) -> list[dict]: ...
    def upsert(self, customer_id: str, key: str, value: str, category: str, consent: bool) -> None: ...
    def forget(self, customer_id: str, key: str) -> None: ...
    def describe(self, customer_id: str) -> str: ...


class PromptBudget(Protocol):          # implemented by M3 (memory/budget.py)
    def build_prompt(self, parts: dict) -> tuple[list[dict], BudgetReport]: ...


class TurnLog(Protocol):               # implemented by M4 (telemetry/logger.py)
    def log(self, event: str, **fields: Any) -> None: ...


class Validator(Protocol):             # implemented by M2 (conversation/validators.py + recovery.py)
    def parse_and_check(self, raw: str, customer_id: str, today) -> tuple[Any | None, list[str]]: ...


class ReplyVerifier(Protocol):         # implemented by M4 (agent/verifier.py)
    def check_reply(self, reply: str, tool_results: list[ToolResult]) -> tuple[bool, str]: ...


# `parts` dict passed to PromptBudget.build_prompt (agreed keys):
#   {"system": str, "tools": list[dict], "state": str, "memory": list[dict],
#    "history": list[dict], "scratchpad": list[dict], "user": str}
