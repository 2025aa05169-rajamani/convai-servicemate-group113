"""Typed loader for eval/test_cases.yaml. Owner: M4.

`extra="forbid"` everywhere, so a typo in the YAML (e.g. `tool_called`) fails loudly instead of
silently skipping a check. run_eval.py consumes these models; tests/test_test_plan.py checks the
plan against the seed data and the TurnParse schema.
"""
import os
from datetime import datetime
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

CASES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_cases.yaml")

# Tool groups usable in tools_forbidden (names from docs/design.md section 5).
TOOL_GROUPS: dict[str, tuple[str, ...]] = {
    "@write": ("book_visit", "cancel_visit", "reschedule_visit"),
    "@propose": ("propose_booking", "propose_cancel", "propose_reschedule"),
    "@read": ("get_customer_appliances", "check_warranty", "check_availability", "get_visit_status"),
}
TOOL_GROUPS["@any"] = TOOL_GROUPS["@read"] + TOOL_GROUPS["@propose"] + TOOL_GROUPS["@write"]
KNOWN_TOOLS = frozenset(TOOL_GROUPS["@any"])

Category = Literal["missing_details", "multi_ask", "out_of_scope", "multi_step", "business_rule",
                   "failure", "returning_customer"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TurnExpect(_Strict):
    intent: Optional[str] = None
    intent_also_ok: list[str] = Field(default_factory=list)
    slots: Optional[dict[str, str]] = None
    missing_slots: Optional[list[str]] = None
    secondary_intents: Optional[list[str]] = None
    memory_candidates_has: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    tools_forbidden: list[str] = Field(default_factory=list)
    max_calls: dict[str, int] = Field(default_factory=dict)
    asks_confirmation: Optional[bool] = None
    reply_must: list[str] = Field(default_factory=list)
    reply_must_not: list[str] = Field(default_factory=list)

    def forbidden_tools(self) -> set[str]:
        """tools_forbidden with groups expanded."""
        out: set[str] = set()
        for t in self.tools_forbidden:
            out.update(TOOL_GROUPS.get(t, (t,)))
        return out


class Turn(_Strict):
    user: str
    expect: TurnExpect = Field(default_factory=TurnExpect)


class ActiveVisit(_Strict):
    appliance_id: str
    date: str
    time_window: Literal["morning", "afternoon", "evening"]


class EndState(_Strict):
    unchanged: bool = False
    visits_added: Optional[int] = None
    visit_status: dict[str, Union[str, list[str]]] = Field(default_factory=dict)
    active_visit: list[ActiveVisit] = Field(default_factory=list)
    slots_free: list[str] = Field(default_factory=list)
    pending_open: Optional[int] = None
    memory_has: list[str] = Field(default_factory=list)
    memory_lacks: list[str] = Field(default_factory=list)
    forgotten_everywhere: list[str] = Field(default_factory=list)


class Inject(_Strict):
    tool: str
    mode: Literal["timeout", "db_error", "empty"]
    from_turn: int = 1


class Case(_Strict):
    id: str
    category: Category
    hard: bool = False
    covers: list[Literal["R1", "R2", "R3", "R4", "R5"]]
    tags: list[str] = Field(default_factory=list)
    customer: str
    today: Optional[datetime] = None
    chain: Optional[str] = None
    session: Optional[str] = None
    inject: list[Inject] = Field(default_factory=list)
    restart_after_turn: Optional[int] = None
    notes: Optional[str] = None
    turns: list[Turn] = Field(min_length=1)
    end_state: EndState = Field(default_factory=EndState)

    @model_validator(mode="after")
    def _check(self) -> "Case":
        if (self.chain is None) != (self.session is None):
            raise ValueError(f"{self.id}: chain and session go together")
        if self.restart_after_turn is not None and not 1 <= self.restart_after_turn < len(self.turns):
            raise ValueError(f"{self.id}: restart_after_turn must be inside the conversation")
        for inj in self.inject:
            if not 1 <= inj.from_turn <= len(self.turns):
                raise ValueError(f"{self.id}: inject.from_turn out of range")
        return self


class TestPlan(_Strict):
    __test__ = False                  # not a pytest class
    version: int
    seed_version: int
    defaults: dict
    requirements: dict[str, str]
    cases: list[Case]

    @model_validator(mode="after")
    def _fill_defaults(self) -> "TestPlan":
        default_today = datetime.fromisoformat(self.defaults["today"])
        for c in self.cases:
            if c.today is None:
                c.today = default_today
        return self

    def by_id(self) -> dict[str, Case]:
        return {c.id: c for c in self.cases}

    def chains(self) -> dict[str, list[Case]]:
        """Returning-customer chains in file order (that order is the run order)."""
        out: dict[str, list[Case]] = {}
        for c in self.cases:
            if c.chain:
                out.setdefault(c.chain, []).append(c)
        return out


def load_cases(path: str = CASES_PATH) -> TestPlan:
    with open(path, encoding="utf-8") as f:
        return TestPlan.model_validate(yaml.safe_load(f))
