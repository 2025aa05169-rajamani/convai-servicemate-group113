"""Code-level checks on model output. Owner: M2."""
from .schema import TurnParse


def validate_format(raw: str) -> tuple[TurnParse | None, str | None]:
    """TODO[M2]: json.loads + TurnParse.model_validate; return (parsed, error_message)."""
    raise NotImplementedError


def validate_business_rules(parsed: TurnParse, customer_id: str, repo, today) -> list[str]:
    """TODO[M2]: return list of violations:
       date in the past / > 30 days, appliance not owned, bad window, cancel < 24h,
       active visit already exists, missing_slots inconsistent with slots (must ask, not guess)."""
    raise NotImplementedError
