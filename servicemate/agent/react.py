"""Own ReAct loop. Owner: M1."""
from dataclasses import dataclass, field


@dataclass
class AgentResult:
    status: str                 # done | awaiting_confirmation | failed | step_limit
    final_text: str = ""
    tool_results: list = field(default_factory=list)
    steps: int = 0


class ReActAgent:
    def __init__(self, llm, registry, telemetry, max_steps: int = 6):
        self.llm, self.registry, self.telemetry, self.max_steps = llm, registry, telemetry, max_steps

    def run(self, state, parsed_turn, prompt_builder) -> AgentResult:
        """think -> act -> observe loop.

        TODO[M1]: LLM emits JSON {"thought","action","args"} or {"final": ...}.
        TODO[M1]: stopping rules: final answer, max_steps, repeated (tool,args), token/time budget,
                  mutating action -> pause with state.stage = AWAITING_CONFIRM.
        TODO[M1]: on error observation add hint ("tool X failed with E; choose a different action or ask user"),
                  never re-issue identical call.
        TODO[M1]: checkpoint each step to agent_runs; resume(run_id) after restart (Task 3d).
        TODO[M3]: use prompt_builder (BudgetManager) each step so the 3000-token cap holds.
        """
        raise NotImplementedError

    def resume(self, run_id: str) -> AgentResult:
        raise NotImplementedError
