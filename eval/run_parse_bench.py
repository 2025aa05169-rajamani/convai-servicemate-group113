"""Parse-only benchmark runner for Task 2 (owner: M2).

Runs every case in eval/parse_benchmark.yaml through ONE parse call (+ the recovery ladder), scores
the resulting TurnParse and logs one `parse_case` event per case. All Task 2 numbers (prompt v1 vs v2,
zero- vs few-shot, recovery, temperature) come from these logs via `summary`.

Usage (from the project root):
  python eval/run_parse_bench.py run --model qwen3b --prompt v1 --method zero --recovery none
  python eval/run_parse_bench.py run --model qwen3b --prompt v1 --method few  --recovery full --repeat 3 --temperature 0.7
  python eval/run_parse_bench.py run --model oracle            # no GPU: gold answers, checks the scorer (100%)
  python eval/run_parse_bench.py summary logs/run_parse_A.jsonl logs/run_parse_B.jsonl

Logs: logs/run_<run_id>.jsonl (metrics + llm_call/validation/recovery events, no raw text)
      logs/debug/parse_<run_id>.jsonl (raw model output per case; git-ignored, synthetic data only)
"""
import argparse
import json
import os
import statistics
import sys
import uuid
from datetime import datetime

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from servicemate import config  # noqa: E402
from servicemate.agent.common import simple_build  # noqa: E402
from servicemate.contracts import LLMResult  # noqa: E402
from servicemate.conversation.recovery import DEFAULT_ORDER, RecoveryLadder  # noqa: E402
from servicemate.conversation.schema import REQUIRED_SLOTS, TurnParse  # noqa: E402
from servicemate.conversation.validators import TurnValidator, validate_format  # noqa: E402
from servicemate.fakes import FakeRuleRepo  # noqa: E402
from servicemate.llm.gen_settings import gen_kwargs  # noqa: E402
from servicemate.prompts import customer_context, parse_system_prompt  # noqa: E402

BENCH_PATH = os.path.join(ROOT, "eval", "parse_benchmark.yaml")
# "full" = retry then repair (the order measured in the first GPU run); "repair_first" = the pipeline default.
RECOVERY_ORDERS = {"none": (), "repair": ("repair",), "retry": ("retry",), "full": ("retry", "repair"),
                   "repair_first": DEFAULT_ORDER}
SCORED_SLOTS = ("appliance_id", "date", "time_window", "visit_id", "issue")   # issue: presence only


# ------------------------------------------------------------------------------ benchmark data
def load_bench(path: str = BENCH_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        bench = yaml.safe_load(f)
    for case in bench["cases"]:
        case.setdefault("hard", False)
        case.setdefault("history", [])
        case["expect"].setdefault("slots", {})
    return bench


def rule_repo(bench: dict) -> FakeRuleRepo:
    """In-memory stand-in for M1's repo, built from the benchmark's customer rows."""
    appliances, visits = {}, {}
    for cid, c in bench["customers"].items():
        for a in c["appliances"]:
            appliances[a["appliance_id"]] = {"customer_id": cid, **{k: v for k, v in a.items() if k != "appliance_id"}}
        for v in c["visits"]:
            visits[v["visit_id"]] = {"customer_id": cid, **{k: x for k, x in v.items() if k != "visit_id"}}
    return FakeRuleRepo(appliances, visits)


def render_context(bench: dict, customer_id: str) -> str:
    """Customer data exactly as the manager puts it in the prompt (only this customer's rows)."""
    repo = rule_repo(bench)
    return customer_context(customer_id, repo.list_appliances(customer_id), repo.list_visits(customer_id))


def parse_messages(system: str, case: dict, context: str) -> list[dict]:
    """Same layout as ConversationManager._parse: system, state (+ customer data), history, user."""
    parts = {"system": system, "tools": [], "memory": [], "history": case["history"], "scratchpad": [],
             "state": "stage=IDLE; intent=None; known_details={}\n" + context, "user": case["user"]}
    return simple_build(parts)


# ------------------------------------------------------------------------------ scoring
def _alts(spec) -> list:
    return spec if isinstance(spec, list) else [spec]


def _norm(v):
    return None if v is None else str(v).strip().lower()


def expected_missing(case: dict) -> list[str]:
    """Required slots of the canonical intent whose expected value is strictly null."""
    exp = case["expect"]
    intent = _alts(exp["intent"])[0]
    return [s for s in REQUIRED_SLOTS.get(intent, ()) if _alts(exp["slots"].get(s)) == [None]]


def score_case(case: dict, parsed: TurnParse | None) -> dict:
    exp = case["expect"]
    ok_intents = _alts(exp["intent"])
    pred_intent = parsed.intent if parsed else None
    r: dict = {"case_id": case["id"], "category": case["category"], "hard": bool(case["hard"]),
               "valid_final": parsed is not None, "pred_intent": pred_intent,
               "intent_ok": pred_intent in ok_intents}

    if exp.get("all_intents"):
        pred_set = {pred_intent, *(parsed.secondary_intents if parsed else [])}
        r["all_intents_ok"] = any(set(s) <= pred_set for s in exp["all_intents"])

    tp = fp = fn = 0
    wrong = []
    for slot in SCORED_SLOTS:
        accept = [_norm(a) for a in _alts(exp["slots"].get(slot))]
        pred = _norm(getattr(parsed.slots, slot)) if parsed else None
        if slot == "issue":
            accept = ["present" if a is not None else None for a in accept]
            pred = "present" if pred else None
        if pred in accept:
            tp += pred is not None
            continue
        wrong.append(slot)
        fp += pred is not None
        fn += any(a is not None for a in accept)
    r.update(slot_tp=tp, slot_fp=fp, slot_fn=fn, slots_wrong=wrong)

    missing = expected_missing(case)
    if missing:
        r["asked_ok"] = parsed is not None and set(missing) <= set(parsed.missing_slots)
        r["guessed"] = parsed is not None and any(getattr(parsed.slots, s) for s in missing)

    r["exp_oos"] = "out_of_scope" in ok_intents
    r["pred_oos"] = pred_intent == "out_of_scope"
    if "memory" in exp:
        r["memory_ok"] = bool(parsed and parsed.memory_candidates) == bool(exp["memory"])
    return r


def _pct(num: int, den: int) -> float | None:
    return round(100.0 * num / den, 1) if den else None


def summarise(records: list[dict]) -> dict:
    """Aggregate parse_case records into the Task 2 metrics (percentages, 0-100)."""
    n = len(records)
    if not n:
        return {"n": 0}

    def rate(key, subset=None):
        rows = [r for r in (subset if subset is not None else records) if key in r]
        return _pct(sum(bool(r[key]) for r in rows), len(rows))

    tp = sum(r["slot_tp"] for r in records)
    fp = sum(r["slot_fp"] for r in records)
    fn = sum(r["slot_fn"] for r in records)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    invalid_raw = [r for r in records if not r.get("valid_raw", True)]
    oos = [r for r in records if r["exp_oos"]]
    not_oos = [r for r in records if not r["exp_oos"]]
    lat = sorted(r["latency_ms"] for r in records if "latency_ms" in r and not r.get("cache_hit"))
    return {
        "n": n,
        "validity_raw": rate("valid_raw"),
        "validity_final": rate("valid_final"),
        "recovered": _pct(sum(r["valid_final"] for r in invalid_raw), len(invalid_raw)),
        "intent_acc": rate("intent_ok"),
        "all_intents_acc": rate("all_intents_ok"),
        "slot_precision": round(100 * prec, 1),
        "slot_recall": round(100 * rec, 1),
        "slot_f1": round(100 * (2 * prec * rec / (prec + rec)), 1) if prec + rec else 0.0,
        "missing_ask_rate": rate("asked_ok"),
        "missing_guess_rate": rate("guessed"),
        "oos_recall": rate("pred_oos", oos),
        "false_refusal_rate": rate("pred_oos", not_oos),
        "memory_acc": rate("memory_ok"),
        "avg_tokens_in": round(statistics.mean(r.get("tokens_in", 0) for r in records), 1),
        "avg_tokens_out": round(statistics.mean(r.get("tokens_out", 0) for r in records), 1),
        "avg_extra_tokens": round(statistics.mean(r.get("extra_tokens", 0) for r in records), 1),
        "latency_p50_ms": lat[len(lat) // 2] if lat else None,
        "latency_p95_ms": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None,
    }


def summarise_splits(records: list[dict]) -> dict[str, dict]:
    return {"all": summarise(records),
            "hard": summarise([r for r in records if r["hard"]]),
            "easy": summarise([r for r in records if not r["hard"]])}


# ------------------------------------------------------------------------------ running
class OracleLLM:
    """Answers with the gold TurnParse (first acceptable alternative): checks the scorer end to end."""

    def __init__(self, bench: dict):
        self.by_user = {c["user"]: c for c in bench["cases"]}

    def chat(self, messages, **kw) -> LLMResult:
        case = self.by_user[messages[-1]["content"]]
        exp = case["expect"]
        intent = _alts(exp["intent"])[0]
        slots = {}
        for s in SCORED_SLOTS:
            alts = [a for a in _alts(exp["slots"].get(s)) if a is not None]
            slots[s] = str(alts[0]) if alts else None
        secondary = [i for i in (exp.get("all_intents") or [[]])[0] if i != intent]
        mem = [{"key": "preference", "value": "noted", "category": "preference"}] if exp.get("memory") else []
        out = {"intent": intent, "slots": slots, "missing_slots": expected_missing(case),
               "secondary_intents": secondary, "memory_candidates": mem,
               "needs_agent": intent in REQUIRED_SLOTS}
        text = json.dumps(out)
        return LLMResult(text, sum(len(m["content"].split()) for m in messages), len(text.split()), 0)

    def embed(self, texts):
        return [[0.0] for _ in texts]


def run_bench(bench: dict, llm, telemetry, *, model: str, prompt: str = "v1", method: str = "zero",
              temperature: float | None = None, recovery: str = "none", repeat: int = 1,
              json_mode: bool | None = None, max_tokens: int | None = None, case_ids: list[str] | None = None,
              debug_path: str | None = None, use_cache: bool = True) -> list[dict]:
    """Generation settings default to the pipeline's (gen_settings "parse"); pass a value to override."""
    if method not in ("zero", "few"):
        raise ValueError(f"unknown method {method!r}")
    today = datetime.fromisoformat(bench["today"])
    customer = bench["customer"]
    context = render_context(bench, customer)
    system, prompt_used = parse_system_prompt(prompt, today, fewshot=(method == "few"))
    if prompt_used.split("+")[0] != prompt:
        raise ValueError(f"system_{prompt}.md is still a stub; write it before benchmarking it")
    ladder = RecoveryLadder(llm, TurnValidator(rule_repo(bench)), telemetry, order=RECOVERY_ORDERS[recovery])
    cases = [c for c in bench["cases"] if not case_ids or c["id"] in case_ids]
    overrides = {k: v for k, v in (("temperature", temperature), ("json_mode", json_mode),
                                   ("max_tokens", max_tokens)) if v is not None}
    chat_kw = gen_kwargs("parse", **overrides)
    cfg = {"model": model, "prompt_version": prompt, "method": method, "temperature": chat_kw["temperature"],
           "recovery": recovery, "json_mode": chat_kw["json_mode"], "bench_version": bench["version"]}
    telemetry.log("parse_run", n_cases=len(cases), repeat=repeat, system_chars=len(system), **cfg)
    if not use_cache:
        chat_kw["use_cache"] = False
    records = []
    for rep in range(repeat):
        for case in cases:
            msgs = parse_messages(system, case, context)
            res = llm.chat(msgs, case_id=case["id"], **chat_kw)
            raw_ok = validate_format(res.text)[0] is not None
            out = ladder.handle(msgs, res.text, customer, today, case_id=case["id"])
            rec = score_case(case, out.parsed)
            rec.update(cfg, rep=rep, valid_raw=raw_ok, rung=out.rung, action=out.action,
                       tokens_in=res.tokens_in, tokens_out=res.tokens_out, latency_ms=res.latency_ms,
                       cache_hit=res.cache_hit, extra_tokens=out.extra_tokens_in + out.extra_tokens_out)
            telemetry.log("parse_case", **rec)
            records.append(rec)
            if debug_path:
                with open(debug_path, "a", encoding="utf-8") as f:
                    final = out.parsed.model_dump() if out.parsed else None
                    f.write(json.dumps({"case_id": case["id"], "rep": rep, "raw": res.text, "final": final}) + "\n")
    return records


# ------------------------------------------------------------------------------ reporting
def read_runs(paths: list[str]) -> list[tuple[str, list[dict]]]:
    runs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            events = [json.loads(line) for line in f if line.strip()]
        head = next((e for e in events if e["event"] == "parse_run"), {})
        label = "/".join(str(head.get(k, "?")) for k in ("model", "prompt_version", "method"))
        label += f" T={head.get('temperature', '?')} rec={head.get('recovery', '?')}"
        runs.append((label, [e for e in events if e["event"] == "parse_case"]))
    return runs


METRIC_ROWS = [
    ("validity_raw", "Schema validity, raw %"), ("validity_final", "Schema validity, after recovery %"),
    ("recovered", "Recovered (of invalid raw) %"), ("intent_acc", "Intent accuracy %"),
    ("all_intents_acc", "Multi-ask: all intents found %"), ("slot_f1", "Slot F1"),
    ("slot_precision", "Slot precision"), ("slot_recall", "Slot recall"),
    ("missing_ask_rate", "Missing slot asked %"), ("missing_guess_rate", "Missing slot guessed % (lower=better)"),
    ("oos_recall", "Out-of-scope recall %"), ("false_refusal_rate", "False refusal % (lower=better)"),
    ("memory_acc", "Memory candidate detection %"), ("avg_tokens_in", "Avg tokens in"),
    ("avg_tokens_out", "Avg tokens out"), ("avg_extra_tokens", "Avg extra tokens (recovery)"),
    ("latency_p50_ms", "Latency p50 ms"), ("latency_p95_ms", "Latency p95 ms"),
]


def markdown_table(runs: list[tuple[str, list[dict]]]) -> str:
    out = []
    for split in ("all", "hard", "easy"):
        sums = [summarise_splits(recs)[split] for _, recs in runs]
        out.append(f"\n**{split}** (n = {', '.join(str(s.get('n', 0)) for s in sums)})\n")
        out.append("| Metric | " + " | ".join(label for label, _ in runs) + " |")
        out.append("|---|" + "---|" * len(runs))
        for key, name in METRIC_ROWS:
            vals = ["–" if s.get(key) is None else str(s.get(key)) for s in sums]
            out.append(f"| {name} | " + " | ".join(vals) + " |")
    return "\n".join(out)


def failures(records: list[dict]) -> str:
    rows = [r for r in records if not r["intent_ok"] or r["slots_wrong"] or not r["valid_final"]]
    lines = [f"{r['case_id']}{' (hard)' if r['hard'] else ''}: intent={r['pred_intent']}"
             f"{'' if r['intent_ok'] else ' WRONG'} slots_wrong={r['slots_wrong']}" for r in rows]
    return "\n".join(lines) or "none"


# ------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the benchmark once (one configuration)")
    r.add_argument("--model", default=config.DEFAULT_MODEL, help=f"{sorted(config.MODELS)} or 'oracle'")
    r.add_argument("--prompt", default="v1")
    r.add_argument("--method", choices=["zero", "few"], default="zero")
    r.add_argument("--temperature", type=float, default=None, help="default: pipeline setting for parse")
    r.add_argument("--recovery", choices=sorted(RECOVERY_ORDERS), default="none")
    r.add_argument("--repeat", type=int, default=1, help="repeat all cases (variance at temperature > 0)")
    r.add_argument("--json-mode", choices=["on", "off"], default=None,
                   help="LLMClient json_mode (extra JSON-only instruction); default: pipeline setting")
    r.add_argument("--max-tokens", type=int, default=None, help="default: pipeline setting for parse")
    r.add_argument("--case", action="append", dest="cases", help="run only these case ids (repeatable)")
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("--bench", default=BENCH_PATH)
    s = sub.add_parser("summary", help="markdown comparison table from one or more run logs")
    s.add_argument("logs", nargs="+")
    s.add_argument("--failures", action="store_true", help="also list failing cases per run")
    args = ap.parse_args(argv)

    if args.cmd == "summary":
        runs = read_runs(args.logs)
        print(markdown_table(runs))
        if args.failures:
            for label, recs in runs:
                print(f"\n### Failures: {label}\n{failures(recs)}")
        return

    from servicemate.telemetry.logger import Telemetry
    bench = load_bench(args.bench)
    temp = args.temperature if args.temperature is not None else gen_kwargs("parse")["temperature"]
    run_id = f"parse_{args.model}_{args.prompt}_{args.method}_t{temp:g}_{args.recovery}_{uuid.uuid4().hex[:6]}"
    telemetry = Telemetry(run_id, config.LOG_DIR)
    if args.model == "oracle":
        llm = OracleLLM(bench)
    else:
        from servicemate.llm.client import LLMClient
        llm = LLMClient(args.model, telemetry)
    debug_dir = os.path.join(config.LOG_DIR, "debug")
    os.makedirs(debug_dir, exist_ok=True)
    records = run_bench(bench, llm, telemetry, model=args.model, prompt=args.prompt, method=args.method,
                        temperature=args.temperature, recovery=args.recovery, repeat=args.repeat,
                        json_mode=None if args.json_mode is None else args.json_mode == "on",
                        max_tokens=args.max_tokens, case_ids=args.cases,
                        debug_path=os.path.join(debug_dir, f"{run_id}.jsonl"), use_cache=not args.no_cache)
    print(f"log: {telemetry.path}")
    print(markdown_table([(run_id, records)]))
    print(f"\n### Failures\n{failures(records)}")


if __name__ == "__main__":
    main()
