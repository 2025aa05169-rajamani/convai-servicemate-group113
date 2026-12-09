"""Owner: M2. Parse benchmark: data integrity, few-shot examples, scorer, runner (no GPU)."""
import json
from datetime import date

import pytest

from eval.run_parse_bench import (OracleLLM, expected_missing, load_bench, markdown_table, read_runs,
                                  render_context, run_bench, score_case, summarise, summarise_splits)
from servicemate.conversation.schema import INTENTS, SLOT_NAMES, TurnParse
from servicemate.conversation.validators import validate_format
from servicemate.fakes import FakeLLM, ListLog
from servicemate.prompts import load_fewshot, load_fewshot_examples


@pytest.fixture(scope="module")
def bench():
    return load_bench()


# ----------------------------------------------------------------------------- data integrity
def test_bench_size_and_hard_split(bench):
    cases = bench["cases"]
    assert len(cases) >= 50
    assert len({c["id"] for c in cases}) == len(cases)
    assert len({c["user"] for c in cases}) == len(cases)          # oracle keys on the utterance
    assert 0.3 <= sum(c["hard"] for c in cases) / len(cases) <= 0.6


def test_bench_labels_use_schema_names(bench):
    for c in bench["cases"]:
        exp = c["expect"]
        assert set(exp) <= {"intent", "slots", "all_intents", "memory"}, c["id"]
        assert all(i in INTENTS for i in (exp["intent"] if isinstance(exp["intent"], list) else [exp["intent"]]))
        assert set(exp["slots"]) <= set(SLOT_NAMES), c["id"]
        for s in exp.get("all_intents", []):
            assert all(i in INTENTS for i in s), c["id"]
        for v in (exp["slots"].get("date") if isinstance(exp["slots"].get("date"), list)
                  else [exp["slots"].get("date")]):
            assert v is None or date.fromisoformat(v), c["id"]


def test_bench_ids_exist_in_customer_data(bench):
    known = {a["appliance_id"] for c in bench["customers"].values() for a in c["appliances"]}
    known |= {v["visit_id"] for c in bench["customers"].values() for v in c["visits"]}
    for c in bench["cases"]:
        for slot in ("appliance_id", "visit_id"):
            vals = c["expect"]["slots"].get(slot)
            for v in (vals if isinstance(vals, list) else [vals]):
                assert v is None or v in known, (c["id"], v)


def test_context_shows_only_own_customer(bench):
    ctx = render_context(bench, "C-1001")
    assert "A-2001 washer (Kelvora)" in ctx and "V-3002 oven 2026-12-10 afternoon (booked)" in ctx
    assert "A-2003" not in ctx and "V-3004" not in ctx and "C-1002" not in ctx


# ----------------------------------------------------------------------------- few-shot
def test_fewshot_outputs_validate_and_do_not_leak(bench):
    _, examples = load_fewshot_examples(date(2026, 12, 5))
    bench_text = json.dumps(bench)
    for ex in examples:
        parsed, err = validate_format(json.dumps(ex["output"]))
        assert err is None, (ex["user"], err)
        assert set(parsed.required_missing()) <= set(parsed.missing_slots), ex["user"]   # teaches "ask"
        assert ex["user"] not in bench_text
    assert "A-0001" not in bench_text and "V-0001" not in bench_text


def test_fewshot_dates_are_relative():
    block = load_fewshot(date(2026, 12, 5))
    assert '"date":"2026-12-07"' in block and "{{" not in block
    assert '"date":"2027-01-02"' in load_fewshot(date(2026, 12, 31))


# ----------------------------------------------------------------------------- scorer
CASE = {"id": "X", "category": "book_visit", "hard": True, "history": [],
        "expect": {"intent": "book_visit",
                   "slots": {"appliance_id": "A-2001", "date": ["2026-12-11", "2026-12-18"], "issue": "leak"}}}


def parse(**kw) -> TurnParse:
    return TurnParse(**{"intent": "book_visit", **kw})


def test_score_perfect_with_alternative():
    r = score_case(CASE, parse(slots={"appliance_id": "a-2001", "date": "2026-12-18", "issue": "water"},
                               missing_slots=["time_window"]))
    assert r["intent_ok"] and (r["slot_tp"], r["slot_fp"], r["slot_fn"]) == (3, 0, 0)
    assert r["asked_ok"] and not r["guessed"]


def test_score_guess_counts_fp_and_guess():
    r = score_case(CASE, parse(slots={"appliance_id": "A-2002", "date": "2026-12-11", "time_window": "morning"}))
    assert r["slots_wrong"] == ["appliance_id", "time_window", "issue"]
    assert (r["slot_tp"], r["slot_fp"], r["slot_fn"]) == (1, 2, 2)
    assert r["guessed"] and not r["asked_ok"]


def test_score_invalid_output():
    r = score_case(CASE, None)
    assert not r["valid_final"] and not r["intent_ok"] and r["slot_fn"] == 3 and r["slot_tp"] == 0


def test_expected_missing_ignores_optional_alternatives(bench):
    by_id = {c["id"]: c for c in bench["cases"]}
    assert expected_missing(by_id["BK-02"]) == ["date", "time_window"]
    assert expected_missing(by_id["BK-10"]) == []                 # date may be null or a value
    assert expected_missing(by_id["FQ-01"]) == []


def test_summarise_rates():
    recs = [score_case(CASE, parse(slots={"appliance_id": "A-2001", "date": "2026-12-11", "issue": "x"},
                                   missing_slots=["time_window"])) | {"valid_raw": False},
            score_case(CASE, None) | {"valid_raw": False}]
    s = summarise(recs)
    assert s["n"] == 2 and s["intent_acc"] == 50.0 and s["validity_final"] == 50.0 and s["recovered"] == 50.0
    assert s["slot_precision"] == 100.0 and s["slot_recall"] == 50.0


# ----------------------------------------------------------------------------- runner
def test_oracle_scores_100(bench):
    log = ListLog()
    recs = run_bench(bench, OracleLLM(bench), log, model="oracle")
    s = summarise_splits(recs)["all"]
    for key in ("validity_raw", "intent_acc", "all_intents_acc", "slot_f1", "missing_ask_rate",
                "oos_recall", "memory_acc"):
        assert s[key] == 100.0, key
    assert s["missing_guess_rate"] == 0.0 and s["false_refusal_rate"] == 0.0
    assert [e["event"] for e in log.events].count("parse_case") == len(bench["cases"])


def test_fenced_output_recovered_only_with_repair(bench):
    gold = OracleLLM(bench)

    class FencedLLM:
        def chat(self, messages, **kw):
            res = gold.chat(messages)
            res.text = "```json\n" + res.text + "\n```"
            return res

    ids = ["WR-01", "BK-02"]
    none = summarise(run_bench(bench, FencedLLM(), ListLog(), model="f", recovery="none", case_ids=ids))
    rep = summarise(run_bench(bench, FencedLLM(), ListLog(), model="f", recovery="repair", case_ids=ids))
    assert none["validity_raw"] == 0.0 and none["validity_final"] == 0.0
    assert rep["validity_raw"] == 0.0 and rep["validity_final"] == 100.0 and rep["intent_acc"] == 100.0


def test_retry_tokens_counted(bench):
    good = OracleLLM(bench).chat([{"role": "user", "content": "Hi there!"}]).text
    llm = FakeLLM(["not json", good])
    recs = run_bench(bench, llm, ListLog(), model="f", recovery="retry", case_ids=["CC-01"])
    assert recs[0]["rung"] == "retry" and recs[0]["extra_tokens"] > 0 and recs[0]["intent_ok"]
    assert llm.calls[0][1]["purpose"] == "parse" and llm.calls[1][1]["purpose"] == "recovery"


def test_few_shot_adds_examples_to_system(bench):
    llm = OracleLLM(bench)
    seen = []

    class Spy:
        def chat(self, messages, **kw):
            seen.append((messages, kw))
            return llm.chat(messages)

    run_bench(bench, Spy(), ListLog(), model="s", method="few", case_ids=["FQ-01"])
    run_bench(bench, Spy(), ListLog(), model="s", method="zero", case_ids=["FQ-01"])
    (few, few_kw), (zero, _) = seen
    assert "Examples (for a different" in few[0]["content"] and "Examples" not in zero[0]["content"]
    assert any("A-2001 washer (Kelvora)" in m["content"] for m in zero if m["role"] == "system")
    assert few_kw["purpose"] == "parse" and few_kw["temperature"] == 0.0 and few_kw["json_mode"] is True


def test_stub_prompt_cannot_be_benchmarked(bench, monkeypatch):
    import servicemate.prompts as prompts
    monkeypatch.setattr(prompts, "is_stub", lambda v: v == "v2")
    with pytest.raises(ValueError, match="stub"):
        run_bench(bench, OracleLLM(bench), ListLog(), model="o", prompt="v2", case_ids=["FQ-01"])


def test_summary_from_log_files(bench, tmp_path):
    from servicemate.telemetry.logger import Telemetry
    t = Telemetry("parse_test", str(tmp_path))
    run_bench(bench, OracleLLM(bench), t, model="oracle", case_ids=["WR-01", "OS-03"])
    runs = read_runs([t.path])
    assert runs[0][0].startswith("oracle/v1/zero") and len(runs[0][1]) == 2
    table = markdown_table(runs)
    assert "| Intent accuracy % | 100.0 |" in table and "**hard** (n = 1)" in table
