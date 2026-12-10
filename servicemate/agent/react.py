"""Own ReAct loop (think -> act -> observe -> repeat). Owner: M1.

Stopping rules: final answer | awaiting customer confirmation | max steps | time budget | token budget |
repeated identical call (twice) | 3 consecutive tool errors | infrastructure error (TIMEOUT/DB_ERROR) |
2 unparseable model outputs.
Early-final check: a final answer that skips the step the request needs (no proposal after slots were found;
no warranty lookup for a warranty question about a known appliance; no visit lookup for a status question
with a known visit id; no history lookup for a past-repairs question about a known appliance) is sent back
with an instruction, at most once per kind of missing step.
Error adaptation: a failed call yields an observation with a hint; repeating the identical (tool, args) is
refused without being executed, and so is a tool not listed for the request's intent. The loop can only call
read and propose_* tools; real changes are made by the manager after the customer confirms.
Every step is checkpointed to `agent_runs`, so `resume(run_id)` continues after a restart (Task 3d).
"""
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field

from servicemate.agent.common import canonical, observation, parse_json_object, simple_build
from servicemate.contracts import ToolResult
from servicemate.llm.gen_settings import gen_kwargs
from servicemate.tools.registry import TRANSIENT_CODES

REACT_INSTRUCTIONS = (
    "You are the planning module of ServiceMate, an appliance repair desk assistant. Solve the customer's "
    "request by calling ONE tool at a time. Reply with exactly one JSON object and nothing else:\n"
    '{"thought": "<short reasoning>", "action": "<tool name>", "args": {...}}\n'
    "or, when you are finished or must ask the customer something:\n"
    '{"final": "<message to the customer, based ONLY on tool observations>"}\n'
    "Rules: use only the listed tools; never invent ids, dates, slots or results; changes (booking, "
    "cancelling, rescheduling) happen only after the customer confirms, so use the propose_* tools and never "
    "say something is booked/cancelled/rescheduled yourself; if a tool returns an error, do not repeat the same "
    "call - change the arguments, use another tool, or tell the customer honestly; if a detail is missing, ask "
    "for it in final."
)
_VISIT_ID = re.compile(r"\bV-\d{3,}\b")
_APPLIANCE_ID = re.compile(r"\bA-\d{3,}\b")
# "has that washer been repaired by you before?", "any past repairs?", "its service history"
_HISTORY_ASK = re.compile(r"\b(?:repair|servic|fix|work)\w*\b.{0,40}\b(?:before|previously|in the past|earlier)\b|"
                          r"\b(?:past|previous|earlier|prior)\s+(?:repairs?|visits?|services?|work)\b|"
                          r"\b(?:repair|service|visit)\s+history\b", re.I)
# A failed proposal with one of these codes was the wrong slot, not a "no": the agent should still propose.
_SLOT_CHOICE_ERRORS = {"SLOT_NOT_FOUND", "SLOT_NOT_SUITABLE", "SLOT_TAKEN", "SAME_SLOT", "BAD_ARGS", "REPEATED_CALL",
                       "TOOL_NOT_AVAILABLE"}
_PROPOSE_FOR = {"book_visit": ("propose_booking", "slot_id"), "reschedule": ("propose_reschedule", "new_slot_id")}
_KNOWN_DETAILS = re.compile(r"known_details=(\{[^}]*\})")


def _known_detail(ctx, key: str):
    """A detail the manager already knows (known_details in the state summary), or None."""
    m = _KNOWN_DETAILS.search(ctx.state_summary)
    try:
        return json.loads(m.group(1)).get(key) if m else None
    except ValueError:
        return None


HONEST_FAILURE = "I'm sorry - I couldn't complete that just now. Nothing was changed. Please try again shortly."


@dataclass
class AgentResult:
    status: str                 # done | awaiting_confirmation | failed | step_limit
    final_text: str = ""
    tool_results: list = field(default_factory=list)   # list[ToolResult]
    steps: int = 0
    stop_reason: str = ""
    pending_token: str | None = None
    run_id: str = ""


@dataclass
class RunContext:
    """Everything needed to continue a run after a restart (JSON-serialisable)."""
    run_id: str
    customer_id: str
    session_id: str
    intent: str
    user_text: str
    state_summary: str = ""
    history: list = field(default_factory=list)
    memory: list = field(default_factory=list)
    scratchpad: list = field(default_factory=list)
    seen: list = field(default_factory=list)
    tool_results: list = field(default_factory=list)   # list[dict] (ToolResult as dict)
    step: int = 0
    consecutive_errors: int = 0
    repeats: int = 0
    parse_failures: int = 0
    tokens: int = 0
    final_text: str = ""
    stop_reason: str = ""
    pending_token: str | None = None
    tool_names: list = field(default_factory=list)      # tool of each entry in tool_results
    nudged: bool = False                                 # kept so checkpoints written by #40 still load
    nudges: list = field(default_factory=list)           # kinds of early final already sent back


class ReActAgent:
    def __init__(self, llm, registry, telemetry, max_steps: int = 6, max_seconds: float = 90.0,
                 max_tokens_total: int = 12000):
        self.llm, self.registry, self.telemetry = llm, registry, telemetry
        self.max_steps, self.max_seconds, self.max_tokens_total = max_steps, max_seconds, max_tokens_total

    # ------------------------------------------------------------------ public API
    def run(self, state, parsed_turn, prompt_builder=None, *, user_text: str = "", history: list | None = None,
            memory: list | None = None, state_summary: str = "") -> AgentResult:
        ctx = RunContext(run_id=uuid.uuid4().hex[:10], customer_id=state.customer_id, session_id=state.session_id,
                         intent=getattr(parsed_turn, "intent", "") or "", user_text=user_text,
                         state_summary=state_summary, history=list(history or []), memory=list(memory or []))
        self._checkpoint(ctx, "running")
        return self._loop(ctx, prompt_builder)

    def resume(self, run_id: str, prompt_builder=None) -> AgentResult:
        """Continue an interrupted run from its last checkpoint (new process, same database)."""
        row = self.registry.repo.load_agent_run(run_id)
        if not row:
            return AgentResult("failed", HONEST_FAILURE, stop_reason="NO_CHECKPOINT", run_id=run_id)
        ctx = RunContext(**json.loads(row["scratchpad_json"]))
        self.telemetry.log("react_resume", agent_run_id=run_id, step=ctx.step, status=row["status"])
        if row["status"] == "running":
            return self._loop(ctx, prompt_builder)
        return self._result(ctx, row["status"])

    # ------------------------------------------------------------------ loop
    def _loop(self, ctx: RunContext, prompt_builder) -> AgentResult:
        t0 = time.monotonic()
        while ctx.step < self.max_steps:
            if time.monotonic() - t0 > self.max_seconds:
                return self._stop(ctx, "step_limit", "time_budget")
            if ctx.tokens > self.max_tokens_total:
                return self._stop(ctx, "step_limit", "token_budget")

            parts = {"system": REACT_INSTRUCTIONS, "tools": self.registry.schemas_for(ctx.intent),
                     "state": ctx.state_summary, "memory": ctx.memory, "history": ctx.history,
                     "scratchpad": ctx.scratchpad, "user": ctx.user_text}
            messages = prompt_builder.build_prompt(parts)[0] if prompt_builder else simple_build(parts)
            res = self.llm.chat(messages, **gen_kwargs("react"))
            ctx.tokens += res.tokens_in + res.tokens_out
            action = parse_json_object(res.text)
            ctx.step += 1

            if action is None or ("final" not in action and "action" not in action):
                ctx.parse_failures += 1
                self._log_step(ctx, "bad_output", res)
                if ctx.parse_failures >= 2:
                    return self._stop(ctx, "failed", "BAD_MODEL_OUTPUT", HONEST_FAILURE)
                ctx.scratchpad += [{"role": "assistant", "content": res.text[:300]},
                                   {"role": "user", "content": "Observation: your reply was not a valid JSON "
                                    "object. Reply with one JSON object in the specified format."}]
                self._checkpoint(ctx, "running")
                continue

            if "final" in action and (found := self._early_final(ctx)):
                ctx.nudges.append(found[0])                   # once per kind: the next such final stands
                hint = found[1]
                self._log_step(ctx, "early_final", res, "nudged")
                ctx.scratchpad += [{"role": "assistant", "content": res.text[:300]},
                                   {"role": "user", "content": "Observation: " + hint}]
                self._checkpoint(ctx, "running")
                continue

            if "final" in action:
                ctx.final_text = str(action["final"])
                self._log_step(ctx, "final", res)
                self._checkpoint(ctx, "done")
                return self._result(ctx, "done")

            tool, args = str(action.get("action", "")), action.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            args = self._fill_appliance_type(ctx, tool, args)
            key = canonical(tool, args)
            t = self.registry.tools.get(tool)
            if key in ctx.seen:                               # never re-issue an identical call
                ctx.repeats += 1
                result = ToolResult(ok=False, error_code="REPEATED_CALL",
                                    error="You already made this exact call. Use its earlier result or change plan.")
                if ctx.repeats >= 2:
                    self._log_step(ctx, tool, res, "repeated_call")
                    return self._stop(ctx, "failed", "REPEATED_CALL", HONEST_FAILURE)
            elif t is None or t.mutating:                     # the model may not call write tools at all
                result = ToolResult(ok=False, error_code="UNKNOWN_TOOL" if t is None else "WRITE_NOT_ALLOWED",
                                    error=f"'{tool}' is not an available tool. Use the listed tools.")
            elif tool not in (listed := [s["name"] for s in self.registry.schemas_for(ctx.intent)]):
                # Only the tools listed for this request run: Colab MA-01's warranty-only part called
                # propose_booking twice, which could have proposed a booking from the wrong part.
                result = ToolResult(ok=False, error_code="TOOL_NOT_AVAILABLE",
                                    error=f"'{tool}' is not available for this request. Use only: {', '.join(listed)}.")
            else:
                result = self.registry.call(tool, args, customer_id=ctx.customer_id)
                ctx.seen.append(key)

            ctx.tool_results.append(asdict(result))
            ctx.tool_names.append(tool)
            ctx.scratchpad += [{"role": "assistant", "content": json.dumps(
                                   {"thought": str(action.get("thought", ""))[:200], "action": tool, "args": args})},
                               {"role": "user", "content": "Observation: " + observation(result)}]
            self._log_step(ctx, tool, res, "ok" if result.ok else result.error_code)

            if result.needs_confirmation:                     # a change is proposed: pause for the customer
                ctx.pending_token = result.pending_token
                self._checkpoint(ctx, "awaiting_confirmation")
                return self._result(ctx, "awaiting_confirmation")
            if result.error_code in TRANSIENT_CODES:          # infrastructure down: stop, be honest
                return self._stop(ctx, "failed", result.error_code, HONEST_FAILURE)
            ctx.consecutive_errors = 0 if result.ok else ctx.consecutive_errors + 1
            if ctx.consecutive_errors >= 3:
                return self._stop(ctx, "failed", "TOO_MANY_ERRORS", HONEST_FAILURE)
            self._checkpoint(ctx, "running")
        return self._stop(ctx, "step_limit", "max_steps")

    # ------------------------------------------------------------------ helpers
    def _fill_appliance_type(self, ctx: RunContext, tool: str, args: dict) -> dict:
        """check_availability without appliance_type lists every technician, and qwen3b then proposes one who
        cannot service the appliance (Colab MS-06, twice). When the request names an appliance, add its type,
        so only suitable slots come back. The filled-in args are what the model sees in its scratchpad."""
        if tool != "check_availability" or args.get("appliance_type"):
            return args
        appliance_id = _known_detail(ctx, "appliance_id")
        get_appliance = getattr(getattr(self.registry, "repo", None), "get_appliance", None)
        app = get_appliance(ctx.customer_id, appliance_id) if appliance_id and get_appliance else None
        return {**args, "appliance_type": app["type"]} if app and app.get("type") else args

    @staticmethod
    def _early_final(ctx: RunContext) -> tuple[str, str] | None:
        """(kind, instruction) for a final answer that skips the step the request needs, else None.

        Seen with qwen3b on Colab: after check_availability found slots it asked the customer to "confirm one of
        these slots" without proposing (RC-03), and it answered "when is my visit?" without get_visit_status
        although the visit id was known, and claimed "never repaired" without looking at the washer's history
        (RC-06). A final that asks for a missing detail, or follows a failed or empty lookup, is not sent back,
        and each kind is sent back once."""
        intents = ctx.intent.split("+")
        done = list(zip(ctx.tool_names, ctx.tool_results))
        for intent, (tool, slot_arg) in _PROPOSE_FOR.items():
            # A successful proposal ends the run, so any proposal seen here failed. Only a business rule or
            # ownership error (say RULE_ACTIVE_VISIT_EXISTS) means the final answer should stand: MS-06 picked
            # an unsuitable technician twice, then asked "please confirm" without proposing.
            if intent not in intents or any(n.startswith("propose_") and r.get("error_code") not in _SLOT_CHOICE_ERRORS
                                            for n, r in done):
                continue
            suitable = next(((r.get("data") or {}).get("suitable_slots") for n, r in reversed(done)
                             if n.startswith("propose_") and r.get("error_code") == "SLOT_NOT_SUITABLE"), None)
            if "propose" not in ctx.nudges and suitable:      # name the slot: MS-06 picked the wrong one again
                return "propose", (f"nothing is booked or changed yet. Call {tool} with {slot_arg} \"{suitable[0]}\", "
                                   "a free technician for this appliance; the customer is asked to confirm after that.")
            if "propose" not in ctx.nudges and any(n == "check_availability" and r.get("ok")
                                                   and r.get("data", {}).get("slots") for n, r in done):
                return "propose", (f"nothing is booked or changed yet. Call {tool} with one {slot_arg} from the "
                                   "check_availability result; the customer is asked to confirm after that.")
        app = _known_detail(ctx, "appliance_id")
        if "check_warranty" in intents and "warranty" not in ctx.nudges and app \
                and "check_warranty" not in ctx.tool_names:      # Colab MA-04 answered without looking it up
            return "warranty", (f"you have not checked the warranty yet. Call check_warranty with appliance_id "
                                f"{app} before answering.")
        if "visit_status" not in intents:
            return None
        ids = _VISIT_ID.findall(ctx.state_summary)
        if "status" not in ctx.nudges and ids and "get_visit_status" not in ctx.tool_names:
            return "status", (f"you have not checked the visit yet. Call get_visit_status with visit_id {ids[0]} "
                              "before answering.")
        apps = _APPLIANCE_ID.findall(ctx.state_summary)
        if "history" not in ctx.nudges and apps and _HISTORY_ASK.search(ctx.user_text) \
                and "get_visit_history" not in ctx.tool_names:
            return "history", (f"you have not checked the repair history yet. Call get_visit_history with "
                               f"appliance_id {apps[0]} before answering whether it was repaired before.")
        return None

    def _stop(self, ctx: RunContext, status: str, reason: str, text: str = "") -> AgentResult:
        ctx.stop_reason, ctx.final_text = reason, text or ctx.final_text
        self._checkpoint(ctx, status)
        self.telemetry.log("react_stop", agent_run_id=ctx.run_id, status=status, reason=reason, steps=ctx.step,
                           tokens=ctx.tokens)
        return self._result(ctx, status)

    def _result(self, ctx: RunContext, status: str) -> AgentResult:
        return AgentResult(status=status, final_text=ctx.final_text,
                           tool_results=[ToolResult(**d) for d in ctx.tool_results], steps=ctx.step,
                           stop_reason=ctx.stop_reason, pending_token=ctx.pending_token, run_id=ctx.run_id)

    def _checkpoint(self, ctx: RunContext, status: str):
        self.registry.repo.save_agent_step(ctx.run_id, ctx.step, json.dumps(asdict(ctx)), status)

    def _log_step(self, ctx: RunContext, action: str, res, outcome: str = ""):
        self.telemetry.log("react_step", agent_run_id=ctx.run_id, step=ctx.step, action=action, outcome=outcome,
                           tokens_in=res.tokens_in, tokens_out=res.tokens_out, session_id=ctx.session_id)
