"""Tool registry with validation, ownership, confirmation and idempotency. Owner: M1."""
from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    args_schema: dict          # JSON-schema-like input definition (also used in prompt)
    fn: Callable
    mutating: bool = False


class ToolRegistry:
    def __init__(self, repo, telemetry):
        self.repo, self.telemetry = repo, telemetry
        self.tools: dict[str, Tool] = {}
        # TODO[M1]: register tools from tools/definitions.py

    def call(self, name: str, args: dict, *, customer_id: str, confirmed_token: str | None = None) -> dict:
        """Return {"ok": bool, "data": ..., "error_code": ..., "error": ...}. Never raise to the agent.

        TODO[M1]: 1) unknown tool -> error  2) validate args against schema
                  3) customer_id comes from session, NOT args; ownership check on every id
                  4) mutating tools: require valid pending token (two-phase), check idempotency key
                  5) log event=tool_call (args hashed, no PII)
        """
        raise NotImplementedError

    def schemas_for(self, intent: str) -> list[dict]:
        """TODO[M1]/M3: return only relevant tool schemas (budget pruning, Task 6)."""
        raise NotImplementedError
