"""Conversation state kept outside the LLM (Task 4a). Owner: M3.

The state is saved to SQLite after every turn (`sessions` holds the latest copy, `state_history`
one row per turn), so a restarted program continues the same conversation.
"""
import re
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Stage(str, Enum):
    IDLE = "IDLE"
    COLLECTING = "COLLECTING"
    AWAITING_CONFIRM = "AWAITING_CONFIRM"
    EXECUTING = "EXECUTING"
    DONE = "DONE"


ALLOWED_MOVES = {
    Stage.IDLE: {Stage.IDLE, Stage.COLLECTING, Stage.AWAITING_CONFIRM},
    Stage.COLLECTING: {Stage.IDLE, Stage.COLLECTING, Stage.AWAITING_CONFIRM},
    Stage.AWAITING_CONFIRM: {Stage.IDLE, Stage.AWAITING_CONFIRM, Stage.EXECUTING},
    Stage.EXECUTING: {Stage.IDLE, Stage.AWAITING_CONFIRM},
    Stage.DONE: {Stage.IDLE, Stage.COLLECTING, Stage.AWAITING_CONFIRM},
}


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
    history: list = Field(default_factory=list)
    summary: str = ""
    turn_no: int = 0

    def move_to(self, stage: Stage):
        if stage not in ALLOWED_MOVES[self.stage]:
            raise ValueError(f"stage cannot move from {self.stage.value} to {stage.value}")
        self.stage = stage

    def add_turn(self, user_text: str, reply: str):
        self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]

    def scrub(self, value: str):
        """Remove a forgotten or refused value from everything this state holds."""
        pattern = re.compile(r"(?<!\w)" + re.escape(value) + r"(?!\w)", re.I)
        clean = ConversationState.model_validate_json(pattern.sub("[forgotten]", self.model_dump_json()))
        self.__dict__.update(clean.__dict__)

    @classmethod
    def load(cls, repo, customer_id: str, session_id: str, now: datetime) -> "ConversationState":
        row = repo.load_session(session_id, customer_id)
        if not row:
            return cls(customer_id=customer_id, session_id=session_id)
        state = cls.model_validate_json(row["state_json"])
        if state.pending_action and now > datetime.fromisoformat(state.pending_action.expires_at):
            state.pending_action, state.stage = None, Stage.IDLE
        return state

    def save(self, repo, now: datetime):
        repo.save_session(self.session_id, self.customer_id, self.model_dump_json(), self.turn_no, now.isoformat())
