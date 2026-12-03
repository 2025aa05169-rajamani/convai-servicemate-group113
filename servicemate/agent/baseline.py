"""Baseline for Task 3c: one LLM call produces a full plan, executed blindly (no re-planning). Owner: M1."""


class PlanExecuteBaseline:
    def __init__(self, llm, registry, telemetry):
        self.llm, self.registry, self.telemetry = llm, registry, telemetry

    def run(self, state, parsed_turn):
        # TODO[M1]: plan = llm(...); for step in plan: registry.call(...); respond. No observation-based adaptation.
        raise NotImplementedError
