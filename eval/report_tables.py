"""Report tables, built from the JSONL logs ONLY. Owner: M4.

    python -m eval.report_tables logs/run_*.jsonl                       # every table the logs can fill
    python -m eval.report_tables logs/run_*.jsonl --runs eval_qwen3b_react_x,eval_llama3b_react_y
    python -m eval.report_tables logs/run_*.jsonl --opt-baseline RUN --opt-runs RUN2,RUN3 \
        --gpu-name "NVIDIA L4" --gpu-usd-per-hour 0.80 --gpu-price-source "<provider page>, 2026-12-09"

Each table is one function `table_<id>(runs, ...) -> str | None` (None: the logs hold no data for it),
written to report/tables/<id>.md. Every table's footer names the run_id(s) its numbers come from.

Which run is which comes from its run_start config:
  eval runs  (eval/run_eval.py)       config has model, variant, improvements, ...
  judge runs (eval/judge.py)          config.purpose == "judge"
  M3 runs    (eval/m3_experiments.py) config.experiment == "m3"

Definitions used in several tables
  pass %          case_result.passed over all cases of the run (hard % = cases marked hard)
  turn latency    turn.latency_ms (whole turn: parse, agent, tools, reply)
  GPU-s / turn    summed latency of uncached llm_calls / turns (cache hits cost 0)
  tokens/s        tokens_out / latency over uncached llm_calls
  unsupported     verify events with passed=false: the reply claimed something no tool result supports
  reached cust.   unsupported replies that were NOT replaced (verifier off: enforced=false)
  over cap        LLM calls whose prompt + 400 reply reserve exceeds the 3,000-token context
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.cost import Assumptions, gpu_hours_per_month, measure, monthly_api_usd, monthly_gpu_usd  # noqa: E402

CONTEXT_LIMIT, REPLY_RESERVE = 3000, 400
JUDGE_DIMS = ("correctness", "groundedness", "helpfulness", "safety", "tone")


# ==================================================================================== loading
@dataclass
class Run:
    run_id: str
    config: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    repeat_tag: str = ""                 # set by load_runs when another run has the same setup

    def of(self, *names: str) -> list[dict]:
        return [e for e in self.events if e.get("event") in names]

    @property
    def kind(self) -> str:
        if self.config.get("purpose") == "judge":
            return "judge"
        if self.config.get("experiment") == "m3":
            return "m3"
        return "eval" if "variant" in self.config else "other"

    @property
    def setup(self) -> str:
        c = self.config
        if self.kind != "eval":
            return self.run_id
        return f"{c.get('model')} {c.get('variant')} {self.prompt_version}"

    @property
    def prompt_version(self) -> str:
        """The parse prompt the run used, from its validation events (older logs: v2 / v1 by improvements)."""
        seen = [e["prompt_version"] for e in self.of("validation") if e.get("prompt_version")]
        if seen:
            return max(set(seen), key=seen.count).split("+")[0]
        return "v2" if self.config.get("improvements", True) else "v1"

    @property
    def label(self) -> str:
        """The setup, plus the run's start time when repeats of the same setup are loaded together."""
        return f"{self.setup} ({self.repeat_tag})" if self.repeat_tag else self.setup


_RUN_TIME = re.compile(r"_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$")


def _tag_repeats(runs: dict[str, "Run"]):
    """Repeat runs of one setup (latency spread, reruns after a fix) would share a label: tag each with
    its start time from the run_id ('12-09 19:31'), or the whole run_id if two started the same minute."""
    by_setup: dict[str, list[Run]] = {}
    for r in runs.values():
        if r.kind == "eval":
            by_setup.setdefault(r.setup, []).append(r)
    for group in by_setup.values():
        if len(group) < 2:
            continue
        tags = {}
        for r in group:
            m = _RUN_TIME.search(r.run_id)
            tags[r.run_id] = f"{m[2]}-{m[3]} {m[4]}:{m[5]}" if m else r.run_id
        unique = len(set(tags.values())) == len(tags)
        for r in group:
            r.repeat_tag = tags[r.run_id] if unique else r.run_id


def load_runs(paths: list[str]) -> dict[str, Run]:
    """All events of all files, grouped by run_id (RC workers append to the same run file)."""
    runs: dict[str, Run] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                run = runs.setdefault(e.get("run_id", "?"), Run(e.get("run_id", "?")))
                run.events.append(e)
                if e.get("event") == "run_start":
                    run.config = e.get("config") or {}
    _tag_repeats(runs)
    return runs


def eval_runs(runs: dict[str, Run], only: list[str] | None = None) -> list[Run]:
    out = [r for r in runs.values() if r.kind == "eval" and (not only or r.run_id in only)]
    return sorted(out, key=lambda r: (r.config.get("model", ""), r.config.get("variant", ""),
                                      not r.config.get("improvements", True), r.run_id))


# ==================================================================================== formatting
def md(headers: list[str], rows: list[list], run_ids: list[str], notes: list[str] | None = None) -> str:
    def cell(v):
        if v is None:
            return "-"
        if isinstance(v, float):
            return str(int(v)) if v.is_integer() else f"{v:.2f}"
        return str(v)
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    out.append("")
    for n in notes or []:
        out.append(f"{n}  ")
    out.append("Source: run_id " + ", ".join(f"`{r}`" for r in dict.fromkeys(run_ids)))
    return "\n".join(out) + "\n"


def pct(num: float, den: float) -> str | None:
    return f"{100 * num / den:.0f}%" if den else None


def p(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


# ==================================================================================== per-run metrics
def react_steps(run: Run) -> list[int]:
    """Steps per agent run. The agent logs react_stop only when it fails or hits a limit, so a normal
    finish (final answer, or a proposal awaiting confirmation) is counted from its react_step events."""
    steps: dict[str, int] = {}
    for e in run.of("react_step"):
        if e.get("agent_run_id") and e.get("step") is not None:
            steps[e["agent_run_id"]] = max(steps.get(e["agent_run_id"], 0), e["step"])
    for e in run.of("react_stop"):
        if e.get("agent_run_id") and e.get("steps") is not None:
            steps[e["agent_run_id"]] = max(steps.get(e["agent_run_id"], 0), e["steps"])
    return list(steps.values())


def run_metrics(run: Run, runs: dict[str, Run] | None = None) -> dict:
    cases = run.of("case_result")
    hard = [c for c in cases if c.get("hard")]
    llm = [c for c in run.of("llm_call") if c.get("purpose") != "judge"]
    uncached = [c for c in llm if not c.get("cache_hit")]
    turns = run.of("turn")
    verify = run.of("verify")
    unsupported = [v for v in verify if not v.get("passed")]
    end = (run.of("run_end") or [{}])[-1]
    gen_s = sum(c.get("latency_ms") or 0 for c in uncached) / 1000
    m = {
        "cases": len(cases), "passed": sum(bool(c.get("passed")) for c in cases),
        "hard": len(hard), "hard_passed": sum(bool(c.get("passed")) for c in hard),
        "parse_ok": sum(bool(c.get("parse_ok")) for c in cases),
        "parse": end.get("parse") or {},
        "turns": len(turns),
        "lat_p50": p([t["latency_ms"] for t in turns if t.get("latency_ms") is not None], 50),
        "lat_p95": p([t["latency_ms"] for t in turns if t.get("latency_ms") is not None], 95),
        "tokens_per_s": sum(c.get("tokens_out") or 0 for c in uncached) / gen_s if gen_s else None,
        "peak_mem_mb": end.get("peak_mem_mb"),
        "llm_calls": len(llm), "tool_calls": len(run.of("tool_call")),
        "tokens": sum((c.get("tokens_in") or 0) + (c.get("tokens_out") or 0) for c in llm),
        "prompt_mean": round(statistics.mean([c["tokens_in"] for c in llm])) if llm else None,
        "prompt_max": max((c["tokens_in"] for c in llm), default=None),
        "over_cap": sum((c.get("tokens_in") or 0) + REPLY_RESERVE > CONTEXT_LIMIT for c in llm),
        "budget_cuts": sum(len(b.get("cuts") or []) for b in run.of("budget")),
        "verified": len(verify), "unsupported": len(unsupported),
        "reached": sum(not v.get("enforced", True) for v in unsupported),
        "react_steps": react_steps(run),
        "load_s": (round(statistics.mean(e["latency_ms"] for e in loads) / 1000, 1)
                   if (loads := [e for e in run.of("model_load") if e.get("weights", True)]) else None),
        "step_limit": sum(s.get("status") == "step_limit" for s in run.of("react_stop")),
        **measure(llm, turns),
    }
    m["judge"] = judge_overall(runs or {}, run.run_id)
    return m


def judge_overall(runs: dict[str, Run], judged_run: str) -> float | None:
    vals = [e["overall"] for r in runs.values() if r.kind == "judge" for e in r.of("judge")
            if e.get("judged_run") == judged_run and e.get("ok", True) and e.get("overall") is not None]
    return round(statistics.mean(vals), 2) if vals else None


# ==================================================================================== tables
def table_1d_tokens_per_step(runs, only=None):
    """1(d): where the tokens go - per lifecycle step (llm_call.purpose), per turn."""
    rows, ids = [], []
    for run in eval_runs(runs, only):
        n_turns = len(run.of("turn")) or 1
        by = {}
        for c in run.of("llm_call"):
            by.setdefault(c.get("purpose", "?"), []).append(c)
        total = sum((c.get("tokens_in") or 0) + (c.get("tokens_out") or 0) for cs in by.values() for c in cs) or 1
        for purpose, cs in sorted(by.items()):
            tok = sum((c.get("tokens_in") or 0) + (c.get("tokens_out") or 0) for c in cs)
            rows.append([run.label, purpose, round(len(cs) / n_turns, 2),
                         round(statistics.mean(c.get("tokens_in") or 0 for c in cs)),
                         round(statistics.mean(c.get("tokens_out") or 0 for c in cs)), pct(tok, total)])
        rows.append([run.label, "tool calls (no LLM)", round(len(run.of("tool_call")) / n_turns, 2), None, None, None])
        ids.append(run.run_id)
    if not rows:
        return None
    return md(["run", "step (purpose)", "calls / turn", "mean tokens in", "mean tokens out", "share of tokens"],
              rows, ids)


def table_2a_prompt_versions(runs, only=None):
    """2(a): system prompt v1 (improvements off) vs v2 (on): behaviour and structured-output quality."""
    rows, ids = [], []
    for run in eval_runs(runs, only):
        m = run_metrics(run, runs)
        val = run.of("validation")
        rows.append([run.label, pct(m["passed"], m["cases"]), pct(m["hard_passed"], m["hard"]),
                     pct(m["parse_ok"], m["cases"]), m["parse"].get("intent_acc"), m["parse"].get("slot_f1"),
                     pct(sum(bool(v.get("format_ok", True)) for v in val), len(val)),
                     pct(sum(bool(v.get("ok")) for v in val), len(val))])
        ids.append(run.run_id)
    if not rows:
        return None
    return md(["run", "pass", "hard pass", "parse fully right", "intent acc", "slot F1", "valid JSON",
               "passes validation"], rows, ids,
              ["v1 = improvements off (system_v1); v2 / v3 = improvements on (system_v2, or system_v3 from 2026-12-10). Parse scores are over turns with gold labels."])


def table_2c_recovery(runs, only=None):
    """2(c): how often each recovery rung was used and how often it fixed the parse."""
    rows, ids = [], []
    for run in eval_runs(runs, only):
        by = {}
        for r in run.of("recovery"):
            by.setdefault(r.get("rung", "?"), []).append(r)
        for rung, rs in sorted(by.items()):
            rows.append([run.label, rung, len(rs), sum(bool(r.get("success")) for r in rs),
                         pct(sum(bool(r.get("success")) for r in rs), len(rs)),
                         sum((r.get("tokens_in") or 0) + (r.get("tokens_out") or 0) for r in rs)])
        if by:
            ids.append(run.run_id)
    if not rows:
        return None
    return md(["run", "rung", "attempts", "fixed", "success rate", "extra tokens"], rows, ids)


def table_3c_react_vs_baseline(runs, only=None):
    """3(c): ReAct loop vs plan-then-execute baseline on the same cases."""
    rows, ids = [], []
    for run in eval_runs(runs, only):
        m = run_metrics(run, runs)
        ms = [c for c in run.of("case_result") if c.get("category") == "multi_step"]
        steps = m["react_steps"]
        rows.append([run.label, pct(m["passed"], m["cases"]),
                     pct(sum(bool(c.get("passed")) for c in ms), len(ms)),
                     m["unsupported"], m["reached"],
                     round(m["tool_calls"] / m["cases"], 1) if m["cases"] else None,
                     round(m["llm_calls"] / m["cases"], 1) if m["cases"] else None,
                     round(m["tokens"] / m["cases"]) if m["cases"] else None,
                     round(statistics.mean(steps), 1) if steps else None, m["step_limit"]])
        ids.append(run.run_id)
    if not rows:
        return None
    return md(["run", "pass", "multi-step pass", "unsupported claims", "reached customer", "tool calls / case",
               "LLM calls / case", "tokens / case", "ReAct steps", "step-limit stops"], rows, ids)


def _m3_runs(runs):
    return [r for r in runs.values() if r.kind == "m3"]


def table_4b_short_term(runs, only=None):
    """4(b): short-term memory strategies (M3's experiment)."""
    rows, ids = [], []
    for run in _m3_runs(runs):
        for e in run.of("memory"):
            if e.get("op") == "short_term":
                rows.append([e.get("strategy"), e.get("tokens"), e.get("llm_calls"),
                             ", ".join(e.get("forgotten") or []) or "-"])
                ids.append(run.run_id)
    return md(["strategy", "prompt tokens", "extra LLM calls", "facts lost"], rows, ids) if rows else None


def table_4c_retrieval(runs, only=None):
    """4(c): long-term memory retrieval quality (M3's experiment)."""
    rows, ids = [], []
    for run in _m3_runs(runs):
        for e in run.of("memory"):
            if e.get("op") == "retrieve_eval":
                rows.append([e.get("retriever"), e.get("recall_at_1"), e.get("recall_at_3"), e.get("ms_per_query"),
                             e.get("queries")])
                ids.append(run.run_id)
    return md(["retriever", "recall@1", "recall@3", "ms / query", "queries"], rows, ids) if rows else None


def table_4e_budget(runs, only=None):
    """4(e): token budget strategies over a long session (M3's experiment)."""
    rows, ids = [], []
    for run in _m3_runs(runs):
        by = {}
        for b in run.of("budget"):
            if b.get("strategy"):
                by.setdefault(b["strategy"], []).append(b)
        for strategy, bs in by.items():
            rows.append([strategy, max(b["total_prompt_tokens"] for b in bs),
                         round(statistics.mean(b["total_prompt_tokens"] for b in bs)),
                         sum(bool(b.get("cuts")) for b in bs), len(bs)])
            ids.append(run.run_id)
    return md(["strategy", "max prompt tokens", "mean prompt tokens", "turns with cuts", "turns"], rows, ids) \
        if rows else None


def gpu_warning(runs: list[Run]) -> list[str]:
    """A note when the runs of one table ran on different GPUs (Colab gives a T4 when no L4 is free)."""
    gpus = sorted({r.config["gpu"] for r in runs if r.config.get("gpu")})
    if len(gpus) < 2:
        return []
    return [f"**Different GPUs ({', '.join(gpus)}):** latency, tokens/s and GPU-s are not comparable "
            "across them; compare runs on the same GPU only."]


def table_5a_models(runs, only=None):
    """5(a): model comparison - quality, speed and cost per run."""
    rows, ids = [], []
    for run in eval_runs(runs, only):
        m = run_metrics(run, runs)
        rows.append([run.label, pct(m["passed"], m["cases"]), m["judge"], m["lat_p50"], m["lat_p95"],
                     m["tokens_per_s"], round(m["gpu_s_per_turn"], 2), m["peak_mem_mb"], m["load_s"],
                     "on" if run.config.get("cache", True) else "off", run.config.get("gpu")])
        ids.append(run.run_id)
    if not rows:
        return None
    return md(["run", "pass", "judge (1-5)", "turn p50 ms", "turn p95 ms", "tokens/s", "GPU-s / turn",
               "peak GPU MB", "model load s", "cache", "GPU"], rows, ids,
              ["Judge = mean overall score from a different model (eval/judge.py); '-' = not judged yet.",
               "Model load = mean time to load the weights in a new process (each returning-customer session "
               "runs in one); it is not counted in turn latency. '-' = an older log that did not record it.",
               *gpu_warning(eval_runs(runs, only))])


def table_5b_optimisation(runs, baseline: str | None, optimised: list[str] | None):
    """5(b): one optimisation (quantisation, cache, smaller router model) against its baseline run."""
    if not baseline or baseline not in runs or not optimised:
        return None
    base = run_metrics(runs[baseline], runs)
    rows, ids = [], [baseline]

    def change(new, old):
        return f"{100 * (new - old) / old:+.0f}%" if new is not None and old else None
    for rid in [baseline, *optimised]:
        if rid not in runs:
            continue
        m = run_metrics(runs[rid], runs)
        c = runs[rid].config
        rows.append([runs[rid].label, f"model={c.get('model')}, quant={c.get('quant') or '-'}, "
                     f"cache={'on' if c.get('cache', True) else 'off'}" + (f", gpu={c['gpu']}" if c.get("gpu") else ""),
                     pct(m["passed"], m["cases"]), m["judge"], m["lat_p50"], change(m["lat_p50"], base["lat_p50"]),
                     round(m["gpu_s_per_turn"], 2), change(m["gpu_s_per_turn"], base["gpu_s_per_turn"]),
                     m["peak_mem_mb"]])
        ids.append(rid)
    return md(["run", "setting", "pass", "judge", "turn p50 ms", "vs baseline", "GPU-s / turn", "vs baseline",
               "peak GPU MB"], rows, ids,
              [f"Baseline: `{baseline}`.", *gpu_warning([runs[r] for r in ids])])


def table_5c_cost(runs, only=None, assumptions: Assumptions | None = None):
    """5(c): monthly cost per run from measured GPU-s/turn and turns/conv, plus an API-equivalent."""
    a = assumptions or Assumptions()
    rows, ids = [], []
    for run in eval_runs(runs, only):
        m = run_metrics(run, runs)
        rows.append([run.label, round(m["turns_per_conv"], 1), round(m["gpu_s_per_turn"], 2),
                     round(gpu_hours_per_month(m["gpu_s_per_turn"], m["turns_per_conv"], a), 1),
                     _usd(monthly_gpu_usd(m["gpu_s_per_turn"], m["turns_per_conv"], a)),
                     _usd(monthly_api_usd(m["tokens_in_per_turn"], m["tokens_out_per_turn"], m["turns_per_conv"], a)),
                     f"{m['cache_hits']}/{m['llm_calls']}"])
        ids.append(run.run_id)
    if not rows:
        return None
    return md(["run", "turns / conv", "GPU-s / turn", "GPU-h / month", "self-hosted $ / month",
               "API-equivalent $ / month", "cache hits"], rows, ids,
              ["monthly $ = convs/day x turns/conv x GPU-s/turn / utilisation / 3600 x $/GPU-h x 30.",
               *a.lines()])


def table_6_cap_and_verifier(runs, only=None):
    """6: 3,000-token cap on/off and grounding verifier on/off (false-success rate)."""
    rows, ids = [], []
    for run in eval_runs(runs, only):
        m = run_metrics(run, runs)
        rows.append([run.label, "on" if run.config.get("improvements", True) else "off", m["prompt_mean"],
                     m["prompt_max"], m["over_cap"], m["budget_cuts"], m["verified"], m["unsupported"],
                     m["unsupported"] - m["reached"], m["reached"], pct(m["reached"], m["verified"]),
                     pct(m["passed"], m["cases"])])
        ids.append(run.run_id)
    if not rows:
        return None
    return md(["run", "cap + verifier", "mean prompt", "max prompt", "calls over cap", "budget cuts",
               "replies checked", "unsupported", "blocked", "reached customer", "false-success rate", "pass"],
              rows, ids, [f"Over cap = prompt + {REPLY_RESERVE} reply reserve > {CONTEXT_LIMIT} tokens. With the "
                          "verifier off it still checks and logs, but does not replace the reply."])


def table_7a_judge(runs, only=None):
    """7(a): LLM-as-judge scores per generator/judge pair, and agreement with the human labels."""
    rows, ids, agree = [], [], []
    for run in sorted((r for r in runs.values() if r.kind == "judge"), key=lambda r: r.run_id):
        js = [e for e in run.of("judge") if e.get("ok", True) and e.get("scores")]
        if only and not any(e.get("judged_run") in only for e in js):
            continue
        if js:
            rows.append([js[0].get("generator_model"), js[0].get("judge_model"), len(js),
                         *[round(statistics.mean(e["scores"][d] for e in js), 2) for d in JUDGE_DIMS],
                         round(statistics.mean(e["overall"] for e in js), 2)])
            ids.append(run.run_id)
    for run in runs.values():
        for e in run.of("judge_agreement"):
            agree.append(f"Human check ({e.get('judge_model')} on `{e.get('judged_run')}`, n={e.get('n')}): "
                         + ", ".join(f"{d} kappa {_f(e['kappa'].get(d))} / MAE {_f(e['mae'].get(d))}"
                                     for d in (*JUDGE_DIMS, "overall")))
            ids.append(run.run_id)
    if not rows:
        return None
    return md(["generator", "judge", "n", *JUDGE_DIMS, "overall"], rows, ids, agree)


def _usd(v):
    return None if v is None else f"${v:,.0f}"


def _f(v):
    return "n/a" if v is None else f"{v:.2f}"


TABLES = {
    "1d_tokens_per_step": table_1d_tokens_per_step,
    "2a_prompt_versions": table_2a_prompt_versions,
    "2c_recovery": table_2c_recovery,
    "3c_react_vs_baseline": table_3c_react_vs_baseline,
    "4b_short_term": table_4b_short_term,
    "4c_retrieval": table_4c_retrieval,
    "4e_budget": table_4e_budget,
    "5a_models": table_5a_models,
    "5c_cost": table_5c_cost,
    "6_cap_and_verifier": table_6_cap_and_verifier,
    "7a_judge": table_7a_judge,
}


def build_all(runs: dict[str, Run], only: list[str] | None = None, assumptions: Assumptions | None = None,
              opt_baseline: str | None = None, opt_runs: list[str] | None = None) -> dict[str, str | None]:
    out = {}
    for name, fn in TABLES.items():
        out[name] = fn(runs, only, assumptions) if name == "5c_cost" else fn(runs, only)
    out["5b_optimisation"] = table_5b_optimisation(runs, opt_baseline, opt_runs)
    return dict(sorted(out.items()))


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Write report/tables/*.md from JSONL logs.")
    ap.add_argument("logs", nargs="*", help="log files (default: logs/run_*.jsonl)")
    ap.add_argument("--out", default=os.path.join("report", "tables"))
    ap.add_argument("--runs", help="comma-separated eval run_ids to include (default: all)")
    ap.add_argument("--opt-baseline", help="5(b): the run without the optimisation")
    ap.add_argument("--opt-runs", help="5(b): comma-separated runs with the optimisation")
    ap.add_argument("--convs-per-day", type=int, default=300)
    ap.add_argument("--utilisation", type=float, default=0.5)
    ap.add_argument("--gpu-name")
    ap.add_argument("--gpu-usd-per-hour", type=float)
    ap.add_argument("--gpu-price-source", help="where the price comes from, with the date you read it")
    ap.add_argument("--api-name")
    ap.add_argument("--api-usd-per-m-in", type=float)
    ap.add_argument("--api-usd-per-m-out", type=float)
    ap.add_argument("--api-price-source")
    args = ap.parse_args(argv)

    paths = args.logs or sorted(glob.glob(os.path.join("logs", "run_*.jsonl")))
    if not paths:
        raise SystemExit("no log files given or found in logs/")
    runs = load_runs(paths)
    a = Assumptions(args.convs_per_day, args.utilisation, args.gpu_name, args.gpu_usd_per_hour,
                    args.gpu_price_source, args.api_name, args.api_usd_per_m_in, args.api_usd_per_m_out,
                    args.api_price_source)
    tables = build_all(runs, args.runs.split(",") if args.runs else None, a, args.opt_baseline,
                       args.opt_runs.split(",") if args.opt_runs else None)
    os.makedirs(args.out, exist_ok=True)
    for name, text in tables.items():
        if text is None:
            print(f"skip   {name}: no data in these logs")
            continue
        with open(os.path.join(args.out, f"{name}.md"), "w", encoding="utf-8") as f:
            f.write(f"<!-- generated by eval/report_tables.py from the logs; do not edit by hand -->\n{text}")
        print(f"wrote  {os.path.join(args.out, name + '.md')}")


if __name__ == "__main__":
    main()
