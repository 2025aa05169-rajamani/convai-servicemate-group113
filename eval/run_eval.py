"""Run test cases against a model/variant. Owner: M4.

Usage: python -m eval.run_eval --model gemini --variant react --prompt v2 --memory keyword
TODO[M4]: load test_cases.yaml, reset+seed DB per case, run turns via ConversationManager,
          compare DB end-state, write results to the log (event=case_result). Returning-customer
          sessions must each be a NEW subprocess with SERVICEMATE_TODAY set (see run_sessions).
"""


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
