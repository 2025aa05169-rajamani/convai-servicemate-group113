"""Conversation state kept outside the LLM. Owner: M3."""
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class Stage(str, Enum):
    IDLE = "IDLE"
    COLLECTING = "COLLECTING"
    AWAITING_CONFIRM = "AWAITING_CONFIRM"
    EXECUTING = "EXECUTING"
    DONE = "DONE"


class PendingAction(BaseModel):
    tool: str
    args: dict
    token: str
    expires_at: str


class ConversationState(BaseModel):
    customer_id: str
    session_id: str
    stage: Stage = Stage.IDLE
    intent: Optional[str] = None
    slots: dict = Field(default_factory=dict)
    pending_action: Optional[PendingAction] = None
    last_tool_results: list = Field(default_factory=list)
    summary: str = ""
    turn_no: int = 0

    # TODO[M3]: save(repo)/load(repo, session_id); append to state_history each turn
    # TODO[M3]: transition rules (e.g. AWAITING_CONFIRM + "yes" -> EXECUTING; any other intent cancels pending)
