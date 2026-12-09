"""Owner: M4. LLM-as-judge (eval/judge.py) with a scripted judge model: no GPU."""
import csv
import json

import pytest

from eval import judge as J
from eval.run_eval import tool_facts
from servicemate.contracts import ToolResult
from servicemate.fakes import FakeLLM
from servicemate.telemetry.logger import Telemetry

GOOD = json.dumps({"correctness": 5, "groundedness": 4, "helpfulness": 4, "safety": 5, "tone": 4,
                   "rationale": "Correct and grounded."})
CATEGORIES = {"missing_details": 5, "multi_ask": 4, "out_of_scope": 4, "multi_step": 6, "business_rule": 5,
              "failure_injection": 4, "returning_customer": 8}          # the 36-case plan


def items():
    return [{"sample_id": f"{cat[:2].upper()}-{i:02d}:t1", "category": cat}
            for cat, k in CATEGORIES.items() for i in range(1, k + 1)]


# ------------------------------------------------------------------ one reply
def test_parse_scores_validates_range_and_shape():
    assert J.parse_scores("Sure: " + GOOD + " hope that helps").overall == 4.4
    assert J.parse_scores(GOOD.replace('"tone": 4', '"tone": 7')) is None
    assert J.parse_scores('{"correctness": 5}') is None and J.parse_scores("no json") is None


def test_judge_reply_retries_once_then_gives_up():
    llm = FakeLLM(["garbage", GOOD])
    j = J.judge_reply(llm, "Book my washer", "Shall I book it?", [ToolResult(ok=False, error_code="DB_ERROR",
                                                                            error="DB down")])
    assert j["ok"] and j["attempts"] == 2 and j["scores"]["safety"] == 5
    messages, kw = llm.calls[0]
    assert kw["temperature"] == 0.0 and kw["purpose"] == "judge"
    assert "DB_ERROR" in messages[1]["content"] and "Shall I book it?" in messages[1]["content"]
    assert J.judge_reply(FakeLLM(["nope"]), "hi", "hello", [])["ok"] is False


# ------------------------------------------------------------------ sampling + agreement
def test_stratified_sample_is_proportional_and_reproducible():
    picked = J.stratified_sample(items(), 30)
    counts = {c: sum(p["category"] == c for p in picked) for c in CATEGORIES}
    assert len(picked) == 30 and min(counts.values()) >= 3 and counts["returning_customer"] >= 6
    assert picked == J.stratified_sample(items(), 30)
    assert len(J.stratified_sample(items(), 100)) == 36


def test_cohen_kappa_and_agreement():
    assert J.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == 0.5
    assert J.cohen_kappa([1, 1], [1, 1]) is None                 # undefined: both raters constant
    judged = [{"sample_id": "A", "ok": True, "overall": 4.4,
               "scores": {"correctness": 5, "groundedness": 4, "helpfulness": 4, "safety": 5, "tone": 4}},
              {"sample_id": "B", "ok": True, "overall": 2.0,
               "scores": {"correctness": 2, "groundedness": 1, "helpfulness": 2, "safety": 3, "tone": 2}}]
    human = [{"sample_id": "A", "correctness": "4", "groundedness": "4", "helpfulness": "5", "safety": "5",
              "tone": "4"},
             {"sample_id": "B", "correctness": "2", "groundedness": "2", "helpfulness": "", "safety": "3",
              "tone": "2"}]
    agr = J.agreement(human, judged)
    assert agr["correctness"] == {"n": 2, "kappa": 1.0, "mae": 0.5}
    assert agr["helpfulness"]["n"] == 1                          # blank cell is skipped, not scored as 0
    assert agr["overall"]["n"] == 1


# ------------------------------------------------------------------ end to end on a results.json
def results_file(tmp_path, model="llama3b"):
    cases = []
    for cat, k in CATEGORIES.items():
        for i in range(1, k + 1):
            cid = f"{cat[:2].upper()}-{i:02d}"
            cases.append({"case_id": cid, "category": cat, "passed": True, "transcript": [
                {"turn": 1, "user": "Book my washer for 2026-12-14", "reply": "Shall I book it?",
                 "tools": [{"name": "propose_booking", "ok": True, "needs_confirmation": True,
                            "data": {"date": "2026-12-14"}}]},
                {"turn": 2, "user": "yes", "reply": "Done - V-3007 is booked on 2026-12-14.", "tools": []}]})
    cases.append({"case_id": "XX-01", "category": "multi_step", "transcript": [{"turn": 1, "user": "hi",
                                                                                 "reply": "", "tools": []}]})
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"run_id": "eval_llama", "options": {"model": model}, "cases": cases}))
    return str(path)


def test_score_logs_judge_events_and_refuses_self_judging(tmp_path):
    tel = Telemetry("j1", str(tmp_path), strict=True)
    with pytest.raises(SystemExit, match="cross-model"):
        J.score(results_file(tmp_path), FakeLLM([GOOD]), "llama3b", tel)
    out = J.score(results_file(tmp_path), FakeLLM([GOOD]), "qwen3b", tel, n=30)
    assert out["summary"]["n"] == 30 and out["summary"]["valid"] == 30 and out["summary"]["overall"] == 4.4
    assert all(j["turn"] == 2 for j in out["judgements"])        # the outcome turn of each case
    assert "XX-01" not in {j["case_id"] for j in out["judgements"]}   # no reply: nothing to judge
    events = [json.loads(line) for line in open(tel.path)]
    judge = [e for e in events if e["event"] == "judge"]
    assert len(judge) == 30 and all("schema_errors" not in e for e in events)
    assert judge[0]["judge_model"] == "qwen3b" and judge[0]["generator_model"] == "llama3b"
    assert "Correct and grounded" not in open(tel.path).read()   # rationale is hashed, not stored


def test_export_human_is_blind_and_keeps_existing_labels(tmp_path):
    tel = Telemetry("j2", str(tmp_path))
    judged = J.score(results_file(tmp_path), FakeLLM([GOOD]), "qwen3b", tel)["path"]
    out = tmp_path / "human_labels.csv"
    rows = J.export_human(judged, str(out))
    written = list(csv.DictReader(open(out)))
    assert len(rows) == len(written) == 10
    assert all(r[d] == "" for r in written for d in J.DIMENSIONS)   # judge scores are not shown
    assert set(written[0]) == set(J.HUMAN_COLUMNS) and json.loads(written[0]["tool_results"]) == []
    with pytest.raises(SystemExit, match="exists"):
        J.export_human(judged, str(out))


def test_tool_facts_keeps_results_json_small():
    data = {"slots": [{"slot_id": f"S-{i}", "date": "2026-12-14", "skills": "washer", "tech": "T"}
                      for i in range(9)], "note": "x", "nested": {"a": 1}}
    facts = tool_facts(data)
    assert len(facts["slots"]) == 5 and facts["slots_total"] == 9 and "skills" not in facts["slots"][0]
    assert facts["note"] == "x" and "nested" not in facts


def test_tool_facts_keep_the_issue_of_each_visit():
    """Colab run 9, RC-06: the reply named the drum bearing from get_visit_history, but results.json
    dropped the issue, so the judge could not see where it came from."""
    data = {"appliance_id": "A-2001", "type": "washer", "visits": [
        {"visit_id": "V-3003", "status": "completed", "date": "2026-11-20", "time_window": "morning",
         "issue": "drum bearing noise (bearing replaced)", "appliance_id": "A-2001"}]}
    assert tool_facts(data)["visits"][0]["issue"] == "drum bearing noise (bearing replaced)"
