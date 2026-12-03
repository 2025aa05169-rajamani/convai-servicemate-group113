"""Conversation manager: the single entry point for UI and eval harness. Owner: M1 (lead), all review."""


class ConversationManager:
    def __init__(self, llm, repo, registry, agent, memory, budget, verifier, telemetry, prompts):
        self.__dict__.update(locals())

    def handle_turn(self, customer_id: str, session_id: str, user_text: str) -> dict:
        """Returns {"reply": str, "budget_report": dict, "state": dict}.

        Flow:
        1. load state                                         (M3)
        2. retrieve long-term memory                          (M3)
        3. build prompt within 3000-token cap                 (M3, Task 6)
        4. LLM -> TurnParse; validate; recover                (M2)
        5. route: faq | clarify | refuse | memory cmd | confirm-pending | ReAct   (M1)
        6. generate reply from tool results; verifier check   (M2/M4)
        7. memory write: consent -> upsert / forget           (M3)
        8. save state, log turn                               (M3/M4)
        TODO: implement each step; ensure every LLM/tool call is logged.
        """
        raise NotImplementedError
