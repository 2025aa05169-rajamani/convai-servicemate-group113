"""Builds tests/fixtures/sample_runs.jsonl: a small hand-made log for report_tables.py tests. Owner: M4.

    python tests/fixtures/build_sample_runs.py

Every event goes through the real Telemetry in strict mode, so the fixture always matches the log
schema. The numbers are chosen by hand so the expected table values are easy to check:

  eval_A   qwen3b react v2, cache on:  4 cases, 3 passed; 6 turns in 4 conversations;
           uncached LLM time 6.4 s -> 1.0667 GPU-s/turn, 460 tokens out -> 71.9 tokens/s;
           3 replies verified, 1 unsupported and blocked
  eval_B   qwen3b react v1, cache off: 4 cases, 2 passed; 1 call over the cap;
           3 replies verified, 2 unsupported and both reached the customer
  judge_J  llama3b judging eval_A: overall 4.0, 4.4, 3.6 (mean 4.0)
  agree_H  human check of judge_J: n=10
  m3_M     M3's memory/budget experiment
"""
import glob
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from servicemate.telemetry.logger import Telemetry  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_runs.jsonl")
CASES = [("MD-01", "missing_details", True, [("S1", 1)]), ("MS-01", "multi_step", False, [("S1", 2)]),
         ("FI-02", "failure_injection", False, [("S1", 2)]), ("RC-01", "returning_customer", False, [("RC-S1", 1)])]


def eval_run(log_dir, run_id, improvements, cache, passed, turn_ms, llm_calls, verify, over_cap=False):
    t = Telemetry(run_id, log_dir, strict=True)
    t.log("run_start", config={"model": "qwen3b", "variant": "react", "improvements": improvements,
                               "cache": cache, "memory": "keyword", "short_term": "window"})
    lat = iter(turn_ms)
    for cid, _, _, sessions in CASES:
        for sid, n in sessions:
            for k in range(1, n + 1):
                t.log("turn", case_id=cid, session_id=sid, turn=k, route="agent", latency_ms=next(lat))
                t.log("validation", ok=not (cid == "FI-02" and k == 2), codes=[], format_ok=True, case_id=cid)
                t.log("budget", case_id=cid, session_id=sid, turn=k, limit=3000, reply_reserve=400,
                      total_prompt_tokens=1200, cuts=[{"part": "history", "what": "turn 1", "tokens": 120,
                                                       "reason": "over budget"}] if cid == "MS-01" and k == 2 else [])
    for purpose, tin, tout, ms, hit in llm_calls:
        t.log("llm_call", model="qwen3b", purpose=purpose, tokens_in=tin, tokens_out=tout, latency_ms=ms,
              cache_hit=hit)
    if over_cap:
        t.log("llm_call", model="qwen3b", purpose="react", tokens_in=2800, tokens_out=50, latency_ms=0,
              cache_hit=True)
    for cid in ("MS-01", "FI-02", "FI-02", "RC-01"):
        t.log("tool_call", tool="check_availability", status="ok", error_code=None, latency_ms=3, case_id=cid)
    for ok, enforced in verify:
        t.log("verify", passed=ok, claims=1, unsupported=[] if ok else ["booked"], enforced=enforced)
    t.log("recovery", rung="retry", success=True, codes=["E_JSON"], tokens_in=300, tokens_out=50)
    t.log("react_stop", agent_run_id="ar1", status="done", reason="final", steps=3, tokens=900)
    t.log("react_stop", agent_run_id="ar2", status="done", reason="final", steps=4, tokens=1100)
    for (cid, cat, hard, _), ok in zip(CASES, passed):
        t.log("case_result", case_id=cid, passed=ok, checks=[], category=cat, hard=hard, parse_ok=ok,
              model="qwen3b", variant="react", improvements=improvements)
    t.log("run_end", cases=4, passed=sum(passed), parse={"intent_acc": 0.9 if improvements else 0.7,
                                                         "slot_f1": 0.8 if improvements else 0.6},
          peak_mem_mb=6500.0 if improvements else 6400.0)


def main():
    with tempfile.TemporaryDirectory() as d:
        eval_run(d, "eval_A", True, True, [True, True, False, True], [1000, 1200, 1400, 1600, 1800, 5000],
                 [("parse", 900, 60, 800, False)] * 5 + [("parse", 900, 60, 0, True)]
                 + [("react", 1500, 80, 1200, False)] * 2,
                 [(True, True), (True, True), (False, True)])
        eval_run(d, "eval_B", False, False, [True, False, False, True], [2000] * 6,
                 [("parse", 1000, 70, 1000, False)] * 6, [(False, False), (False, False), (True, False)],
                 over_cap=True)

        j = Telemetry("judge_J", d, strict=True)
        j.log("run_start", config={"purpose": "judge", "judge_model": "llama3b", "generator_model": "qwen3b",
                                   "judged_run": "eval_A"})
        for cid, overall, s in (("MD-01", 4.0, 4), ("MS-01", 4.4, 5), ("FI-02", 3.6, 3)):
            scores = {"correctness": s, "groundedness": s, "helpfulness": 4, "safety": 5, "tone": 4}
            j.log("judge", case_id=cid, judge_model="llama3b", scores=scores, overall=overall, ok=True,
                  generator_model="qwen3b", judged_run="eval_A")

        h = Telemetry("agree_H", d, strict=True)
        dims = ("correctness", "groundedness", "helpfulness", "safety", "tone", "overall")
        h.log("judge_agreement", n=10, kappa={k: 0.6 for k in dims}, mae={k: 0.5 for k in dims},
              judge_model="llama3b", judged_run="eval_A")

        m = Telemetry("m3_M", d, strict=True)
        m.log("run_start", config={"experiment": "m3", "model": None})
        m.log("memory", op="short_term", strategy="window k=6", tokens=420, llm_calls=0, forgotten=["oven A-2004"])
        m.log("memory", op="short_term", strategy="rolling summary", tokens=310, llm_calls=4, forgotten=[])
        m.log("memory", op="retrieve_eval", retriever="keyword", recall_at_1=0.6, recall_at_3=0.9,
              ms_per_query=0.4, queries=10)
        for k, tokens in enumerate((2500, 2600, 2550), 1):
            m.log("budget", case_id="M3-BUDGET", limit=3000, reply_reserve=400, total_prompt_tokens=tokens,
                  cuts=[] if k == 1 else [{"part": "history"}], strategy="priority", turn=k)

        with open(OUT, "w", encoding="utf-8") as out:
            for path in sorted(glob.glob(os.path.join(d, "run_*.jsonl"))):
                out.write(open(path, encoding="utf-8").read())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
