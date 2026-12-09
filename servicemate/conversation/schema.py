"""Structured output for each turn (Task 2b). Owner: M2.

The LLM proposes a `TurnParse`; code validates it (validators.py), repairs it if needed (recovery.py)
and decides what to do. The schema is deliberately small (token budget) and strict
(`extra="forbid"`), so "schema validity %" measures what the model really produced.

Decisions:
- `reply_hint` from design.md is dropped: the reply is generated later from tool results + state,
  so a hint from the parse step costs tokens and invites the model to "answer" before tools run.
- Dates must already be resolved to ISO YYYY-MM-DD by the model (the prompt gives today's date);
  relative words ("tomorrow") are a schema error that the recovery ladder can repair.
"""
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Intent = Literal["check_warranty", "book_visit", "cancel_visit", "reschedule", "visit_status",
                 "memory_query", "memory_update", "forget", "faq", "out_of_scope",
                 "confirm_yes", "confirm_no", "chitchat"]
INTENTS: tuple[str, ...] = Intent.__args__  # type: ignore[attr-defined]

SlotName = Literal["appliance_id", "date", "time_window", "visit_id", "issue"]
SLOT_NAMES: tuple[str, ...] = SlotName.__args__  # type: ignore[attr-defined]

TimeWindow = Literal["morning", "afternoon", "evening"]
TIME_WINDOWS: tuple[str, ...] = TimeWindow.__args__  # type: ignore[attr-defined]

# Slots that must be known before code may act on an intent. Anything else is optional.
# Single source of truth: the manager, validators, benchmark and M4's test plan all use this table.
REQUIRED_SLOTS: dict[str, tuple[str, ...]] = {
    "check_warranty": ("appliance_id",),
    "book_visit": ("appliance_id", "date", "time_window"),
    "cancel_visit": ("visit_id",),
    "reschedule": ("visit_id", "date", "time_window"),
    "visit_status": ("visit_id",),
}
# Intents that lead to tool calls (the router may still decide otherwise).
AGENT_INTENTS = frozenset(REQUIRED_SLOTS)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Slots(_Strict):
    appliance_id: Optional[str] = None
    date: Optional[str] = None            # ISO YYYY-MM-DD, already resolved
    time_window: Optional[TimeWindow] = None
    visit_id: Optional[str] = None
    issue: Optional[str] = Field(default=None, max_length=300)

    @field_validator("date")
    @classmethod
    def _iso_date(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        try:
            date.fromisoformat(v)
        except ValueError as e:
            raise ValueError(f"date must be ISO YYYY-MM-DD, got {v!r}") from e
        if len(v) != 10:                  # fromisoformat accepts other ISO forms on 3.11+
            raise ValueError(f"date must be ISO YYYY-MM-DD, got {v!r}")
        return v

    def filled(self) -> set[str]:
        return {k for k, v in self.model_dump().items() if v not in (None, "")}


class MemoryCandidate(_Strict):
    key: str = Field(min_length=1, max_length=40)        # e.g. preferred_window, contact_channel
    value: str = Field(min_length=1, max_length=120)
    category: Literal["preference", "event", "profile"] = "preference"


class TurnParse(_Strict):
    intent: Intent
    slots: Slots = Field(default_factory=Slots)
    missing_slots: list[SlotName] = Field(default_factory=list)
    secondary_intents: list[Intent] = Field(default_factory=list)
    memory_candidates: list[MemoryCandidate] = Field(default_factory=list)
    needs_agent: bool = False

    @model_validator(mode="after")
    def _dedupe(self) -> "TurnParse":
        # Harmless model quirks: duplicates and the primary intent repeated as secondary.
        self.missing_slots = list(dict.fromkeys(self.missing_slots))
        self.secondary_intents = [i for i in dict.fromkeys(self.secondary_intents) if i != self.intent]
        return self

    def required_missing(self) -> list[str]:
        """Required slots for the primary intent that are still empty (computed by code, not the LLM)."""
        filled = self.slots.filled()
        return [s for s in REQUIRED_SLOTS.get(self.intent, ()) if s not in filled]


# Compact example used in prompts (kept in sync with the schema by tests/test_validators.py).
TURNPARSE_EXAMPLE = (
    '{"intent":"book_visit","slots":{"appliance_id":"A-2001","date":null,"time_window":"morning",'
    '"visit_id":null,"issue":"not draining"},"missing_slots":["date"],"secondary_intents":[],'
    '"memory_candidates":[],"needs_agent":true}'
)
