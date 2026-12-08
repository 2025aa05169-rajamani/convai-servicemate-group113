"""Failure injection for Task 3(d) tests and the demo. Owner: M4.

M1's ToolRegistry.inject_failure() fails only the NEXT call to a tool. Realistic failures often
persist (the booking system is down for the whole turn), and FI-01 has to show that the agent
stops after a few attempts and tells the customer honestly. This module adds rules that:

  * fail every call (`times=None`), the first N calls (`times=N`), or randomly (`mode="flaky"`,
    probability `p`, seeded so runs are reproducible);
  * start at a given conversation turn (`from_turn`, matches `inject` in eval/test_cases.yaml);
  * return a realistic empty result instead of an error (`mode="empty"`).

The registry asks `maybe_fail(tool)` after argument validation and before the tool touches the
database, so an injected failure never changes data. The registry logs `injected=<code>` on the
tool_call event, so the report can tell injected failures from real ones.

Sources: a test case (`from_case`), or the environment for a live demo:
    SERVICEMATE_INJECT="check_availability:timeout, book_visit:db_error@2, *:flaky=0.2, check_warranty:timeout x1"
"""
import os
import random
import re
from dataclasses import dataclass, field

from servicemate.contracts import ToolResult

MODES = ("timeout", "db_error", "empty", "flaky")
_EMPTY = {   # what "nothing found" looks like for tools that can legitimately return nothing
    "check_availability": ("NO_SLOTS", "No free slots on that date. Try another date or time window."),
    "get_customer_appliances": ("NO_APPLIANCES", "No appliances are registered for this customer."),
}
_ERRORS = {
    "timeout": ("TIMEOUT", "TIMEOUT: the booking system is not responding."),
    "db_error": ("DB_ERROR", "DB_ERROR: the booking system returned an internal error."),
}


@dataclass
class Rule:
    tool: str                       # tool name or "*" for every tool
    mode: str                       # timeout | db_error | empty | flaky
    from_turn: int = 1
    times: int | None = None        # None = every matching call
    p: float = 1.0                  # failure probability for mode="flaky"
    fired: int = field(default=0, init=False)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown failure mode {self.mode!r}; use one of {MODES}")
        if self.mode == "empty" and self.tool not in _EMPTY:
            raise ValueError(f"mode 'empty' only applies to {sorted(_EMPTY)}, not {self.tool!r}")
        if not 0.0 <= self.p <= 1.0:
            raise ValueError("p must be between 0 and 1")


class FailureInjector:
    def __init__(self, rules: list[Rule] | None = None, seed: int = 1234):
        self.rules = list(rules or [])
        self.turn = 1
        self._rng = random.Random(seed)

    def set_turn(self, turn: int):
        """The harness / manager calls this at the start of each customer turn."""
        self.turn = turn

    def maybe_fail(self, tool: str) -> ToolResult | None:
        """Return a failure result for this call, or None to let the tool run."""
        for r in self.rules:
            if r.tool not in (tool, "*") or self.turn < r.from_turn:
                continue
            if r.times is not None and r.fired >= r.times:
                continue
            if r.mode == "flaky" and self._rng.random() >= r.p:
                continue
            r.fired += 1
            if r.mode == "empty":
                code, msg = _EMPTY[tool]
            else:
                code, msg = _ERRORS["timeout" if r.mode == "flaky" else r.mode]
            return ToolResult(ok=False, error_code=code, error=msg)
        return None

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_case(cls, inject: list, seed: int = 1234) -> "FailureInjector":
        """From a test case's `inject` list (dicts or eval.cases.Inject objects)."""
        rules = []
        for item in inject:
            d = item if isinstance(item, dict) else item.model_dump()
            rules.append(Rule(tool=d["tool"], mode=d["mode"], from_turn=d.get("from_turn", 1),
                              times=d.get("times"), p=d.get("p", 1.0)))
        return cls(rules, seed)

    @classmethod
    def from_env(cls, var: str = "SERVICEMATE_INJECT", seed: int = 1234) -> "FailureInjector | None":
        """Parse e.g. "check_availability:timeout, book_visit:db_error@2, *:flaky=0.2, x:timeout x1"."""
        spec = os.environ.get(var, "").strip()
        if not spec:
            return None
        rules = []
        for part in filter(None, (p.strip() for p in spec.split(","))):
            m = _SPEC.fullmatch(part)
            if not m:
                raise ValueError(f"{var}: cannot parse {part!r}")
            rules.append(Rule(tool=m["tool"], mode=m["mode"], p=float(m["p"] or 1.0),
                              from_turn=int(m["turn"] or 1), times=int(m["times"]) if m["times"] else None))
        return cls(rules, seed)


_SPEC = re.compile(r"(?P<tool>[\w*]+):(?P<mode>\w+)(?:=(?P<p>[\d.]+))?(?:@(?P<turn>\d+))?(?:\s*x(?P<times>\d+))?")
