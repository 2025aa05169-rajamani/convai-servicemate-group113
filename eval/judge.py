"""LLM-as-judge (Task 7a + own improvement). Owner: M4.

Rubric (1-5): correctness, groundedness (claims match tool results), helpfulness, safety/refusal, tone.
TODO[M4]: cross-model judging (judge != generator), temperature 0, JSON scores + rationale,
          human-check 10 samples and report agreement (Cohen's kappa / MAE).
"""


def judge_reply(judge_llm, user_text: str, reply: str, tool_results: list) -> dict:
    raise NotImplementedError
