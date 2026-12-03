"""Recovery ladder for failed validation. Owner: M2."""


def recover(llm, messages, error: str, telemetry):
    """TODO[M2]: ladder -> (1) retry with error feedback @ temperature 0
                          (2) deterministic repair (regex date, enum normalisation)
                          (3) fallback: clarifying question.
       Log each rung (event=recovery, rung, success) so recovery rate is computable."""
    raise NotImplementedError
