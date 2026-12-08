"""Baseline for Task 3c: plan-then-execute. Owner: M1.

One LLM call writes the WHOLE plan up front; the plan is executed blindly: the model never sees an
observation, so it cannot re-plan after an error. (Earlier results can be referenced as "$1.slots.0.slot_id".)
A second LLM call only summarises what the tools returned. Same inputs/outputs as ReActAgent.run, so the
manager can swap them for the comparison.
"""
import json
import re

from servicemate.agent.common import observation, parse_json_object, simple_build
from servicemate.agent.react import HONEST_FAILURE, AgentResult
from servicemate.contracts import ToolResult
from servicemate.tools.registry import TRANSIENT_CODES

PLAN_INSTRUCTIONS = (
    "You are the planning module of ServiceMate, an appliance repair desk assistant. Plan ALL tool calls needed "
    'for the customer\'s request now. Reply with JSON only: {"plan": [{"tool": "<name>", "args": {...}}, ...]}. '
    'A later step may use an earlier step\'s output as "$<step number>.<path>", e.g. "$1.slots.0.slot_id" '
    "(steps start at 1). Use only the listed tools (read tools and propose_* tools). Never invent ids or dates."
)
SUMMARY_INSTRUCTIONS = (
    "Write a short, polite reply to the customer based ONLY on the tool results below. Do not claim that anything "
    "is booked, cancelled or rescheduled unless a result says a change was made. If a result is an error, say so."
)
_REF = re.compile(r"^\$(\d+)\.(.+)$")


def _resolve(value, results: list[ToolResult]):
    """Replace '$n.path' with a value from step n's data; raise KeyError/IndexError if it does not exist."""
    if not isinstance(value, str):
        return value
    m = _REF.match(value)
    if not m:
        return value
    cur = results[int(m.group(1)) - 1].data
    for part in m.group(2).split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


class PlanExecuteBaseline:
    def __init__(self, llm, registry, telemetry, max_steps: int = 6):
        self.llm, self.registry, self.telemetry, self.max_steps = llm, registry, telemetry, max_steps

    def _chat(self, parts: dict, prompt_builder, purpose: str, max_tokens: int):
        messages = prompt_builder.build_prompt(parts)[0] if prompt_builder else simple_build(parts)
        return self.llm.chat(messages, temperature=0.0, json_mode=(purpose == "plan"),
                             max_tokens=max_tokens, purpose=purpose)

    def run(self, state, parsed_turn, prompt_builder=None, *, user_text: str = "", history: list | None = None,
            memory: list | None = None, state_summary: str = "") -> AgentResult:
        intent = getattr(parsed_turn, "intent", "") or ""
        parts = {"system": PLAN_INSTRUCTIONS, "tools": self.registry.schemas_for(intent), "state": state_summary,
                 "memory": memory or [], "history": history or [], "scratchpad": [], "user": user_text}
        res = self._chat(parts, prompt_builder, "plan", 400)
        plan = (parse_json_object(res.text) or {}).get("plan")
        if not isinstance(plan, list) or not plan:
            return AgentResult("failed", HONEST_FAILURE, stop_reason="BAD_PLAN")

        results: list[ToolResult] = []
        status, reason = "done", ""
        for step in plan[: self.max_steps]:                     # blind execution: errors do not change the plan
            try:
                args = {k: _resolve(v, results) for k, v in (step.get("args") or {}).items()}
                tool = str(step.get("tool", ""))
            except (KeyError, IndexError, ValueError, AttributeError):
                results.append(ToolResult(ok=False, error_code="BAD_REFERENCE",
                                          error="Plan referenced a value that does not exist."))
                continue
            t = self.registry.tools.get(tool)
            if t is None or t.mutating:
                results.append(ToolResult(ok=False, error_code="UNKNOWN_TOOL", error=f"'{tool}' is not available."))
                continue
            r = self.registry.call(tool, args, customer_id=state.customer_id)
            results.append(r)
            if r.needs_confirmation:
                status = "awaiting_confirmation"
                break
            if r.error_code in TRANSIENT_CODES:
                status, reason = "failed", r.error_code
                break

        if status == "awaiting_confirmation":
            return AgentResult(status, "", results, len(results), pending_token=results[-1].pending_token)
        if status == "failed":
            return AgentResult(status, HONEST_FAILURE, results, len(results), stop_reason=reason)
        summary = {"system": SUMMARY_INSTRUCTIONS, "tools": [], "state": "", "memory": [], "history": [],
                   "scratchpad": [], "user": f"Customer asked: {user_text}\nTool results: "
                   + json.dumps([json.loads(observation(r)) for r in results])}
        text = self._chat(summary, prompt_builder, "summary", 250).text
        return AgentResult("done", text, results, len(results))
