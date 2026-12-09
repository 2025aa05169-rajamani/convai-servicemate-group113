"""Monthly cost model (Task 5c). Owner: M4.

Self-hosted:
    monthly_$ = convs/day x turns/conv x GPU-s/turn / utilisation / 3600 x $/GPU-h x 30

Measured from the log (eval run): turns/conv and GPU-s/turn. GPU-seconds are the summed latency of
uncached LLM calls; a cache hit costs 0 GPU-seconds (the cache is itself a measured optimisation).

Assumed (stated in the report, passed on the command line of report_tables.py):
    conversations/day (default 300), GPU utilisation (default 0.5: the GPU is busy half the time it is
    paid for), the GPU type and its $/hour with source and date. For reference only, an API-equivalent
    price per 1M input/output tokens (also with source and date).

There is no default GPU price on purpose: a number without a source must not end up in the report.
"""
from dataclasses import dataclass

DAYS_PER_MONTH = 30


@dataclass
class Assumptions:
    convs_per_day: int = 300
    utilisation: float = 0.5
    gpu_name: str | None = None
    gpu_usd_per_hour: float | None = None
    gpu_price_source: str | None = None          # e.g. "<provider> on-demand price page, 2026-12-09"
    api_name: str | None = None
    api_usd_per_m_in: float | None = None
    api_usd_per_m_out: float | None = None
    api_price_source: str | None = None

    def lines(self) -> list[str]:
        out = [f"{self.convs_per_day} conversations/day, GPU utilisation {self.utilisation:.0%}, "
               f"{DAYS_PER_MONTH} days/month"]
        if self.gpu_usd_per_hour is not None:
            out.append(f"GPU: {self.gpu_name or 'unnamed GPU'} at ${self.gpu_usd_per_hour:.2f}/h "
                       f"({self.gpu_price_source or 'source not given'})")
        else:
            out.append("GPU price not set: pass --gpu-usd-per-hour, --gpu-name and --gpu-price-source")
        if self.api_usd_per_m_in is not None:
            out.append(f"API reference: {self.api_name or 'API'} at ${self.api_usd_per_m_in}/1M input, "
                       f"${self.api_usd_per_m_out}/1M output tokens ({self.api_price_source or 'source not given'})")
        return out


def gpu_hours_per_month(gpu_s_per_turn: float, turns_per_conv: float, a: Assumptions) -> float:
    if not 0 < a.utilisation <= 1:
        raise ValueError("utilisation must be in (0, 1]")
    return a.convs_per_day * turns_per_conv * gpu_s_per_turn / a.utilisation / 3600 * DAYS_PER_MONTH


def monthly_gpu_usd(gpu_s_per_turn: float, turns_per_conv: float, a: Assumptions) -> float | None:
    if a.gpu_usd_per_hour is None:
        return None
    return gpu_hours_per_month(gpu_s_per_turn, turns_per_conv, a) * a.gpu_usd_per_hour


def monthly_api_usd(tokens_in_per_turn: float, tokens_out_per_turn: float, turns_per_conv: float,
                    a: Assumptions) -> float | None:
    """The same token volume priced at an API's per-token rate (no utilisation: you pay per token)."""
    if a.api_usd_per_m_in is None or a.api_usd_per_m_out is None:
        return None
    turns = a.convs_per_day * turns_per_conv * DAYS_PER_MONTH
    return turns * (tokens_in_per_turn * a.api_usd_per_m_in + tokens_out_per_turn * a.api_usd_per_m_out) / 1e6


def measure(llm_calls: list[dict], turns: list[dict]) -> dict:
    """GPU-s/turn, turns/conv and tokens/turn from one run's llm_call and turn events."""
    n_turns = len(turns)
    convs = {(t.get("case_id"), t.get("session_id")) for t in turns}
    uncached = [c for c in llm_calls if not c.get("cache_hit")]
    gpu_s = sum(c.get("latency_ms") or 0 for c in uncached) / 1000
    return {"turns": n_turns, "conversations": len(convs),
            "turns_per_conv": n_turns / len(convs) if convs else 0.0,
            "gpu_s_per_turn": gpu_s / n_turns if n_turns else 0.0,
            "tokens_in_per_turn": sum(c.get("tokens_in") or 0 for c in llm_calls) / n_turns if n_turns else 0.0,
            "tokens_out_per_turn": sum(c.get("tokens_out") or 0 for c in llm_calls) / n_turns if n_turns else 0.0,
            "cache_hits": len(llm_calls) - len(uncached), "llm_calls": len(llm_calls)}
