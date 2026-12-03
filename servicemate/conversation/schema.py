"""Structured output for each turn. Owner: M2."""
from typing import Literal, Optional
from pydantic import BaseModel, Field

Intent = Literal["check_warranty", "book_visit", "cancel_visit", "reschedule", "visit_status",
                 "memory_query", "memory_update", "forget", "faq", "out_of_scope",
                 "confirm_yes", "confirm_no", "chitchat"]


class Slots(BaseModel):
    appliance_id: Optional[str] = None
    date: Optional[str] = None            # ISO YYYY-MM-DD
    time_window: Optional[Literal["morning", "afternoon", "evening"]] = None
    visit_id: Optional[str] = None
    issue: Optional[str] = None


class MemoryCandidate(BaseModel):
    key: str
    value: str
    category: Literal["preference", "event", "profile"] = "preference"


class TurnParse(BaseModel):
    intent: Intent
    slots: Slots = Slots()
    missing_slots: list[str] = Field(default_factory=list)
    secondary_intents: list[Intent] = Field(default_factory=list)
    memory_candidates: list[MemoryCandidate] = Field(default_factory=list)
    needs_agent: bool = False
    # TODO[M2]: tune fields after prompt experiments (keep minimal to save tokens).
