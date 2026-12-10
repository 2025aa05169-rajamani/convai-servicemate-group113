"""Owner: M4. report_tables.py and cost.py against the hand-made fixture log (tests/fixtures/)."""
import json
import os

import pytest

from eval import report_tables as R
from eval.cost import Assumptions, gpu_hours_per_month, measure, monthly_api_usd, monthly_gpu_usd

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "sample_runs.jsonl")


@pytest.fixture(scope="module")
def runs():
    return R.load_runs([FIXTURE])


def row(table: str, label: str) -> list[str]:
    """The cells of the markdown row whose first cell is `label`."""
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and cells[0] == label:
            return cells
    raise AssertionError(f"no row {label!r} in\n{table}")


# ------------------------------------------------------------------ cost model
def test_cost_formula():
    a = Assumptions(convs_per_day=300, utilisation=0.5, gpu_usd_per_hour=2.0)
    # 300 x 4 turns x 1.5 s / 0.5 / 3600 x 30 = 30 GPU-hours
    assert gpu_hours_per_month(1.5, 4, a) == pytest.approx(30.0)
    assert monthly_gpu_usd(1.5, 4, a) == pytest.approx(60.0)
    assert monthly_gpu_usd(1.5, 4, Assumptions()) is None            # no price, no number
    api = Assumptions(api_usd_per_m_in=1.0, api_usd_per_m_out=4.0)
    # 300 x 4 x 30 = 36,000 turns x (1000 x $1 + 100 x $4) / 1M = $50.40
    assert monthly_api_usd(1000, 100, 4, api) == pytest.approx(50.4)
    with pytest.raises(ValueError):
        gpu_hours_per_month(1, 1, Assumptions(utilisation=0))


def test_measure_counts_cache_hits_as_zero_gpu_seconds():
    calls = [{"latency_ms": 1000, "tokens_in": 10, "tokens_out": 5, "cache_hit": False},
             {"latency_ms": 900, "tokens_in": 10, "tokens_out": 5, "cache_hit": True}]
    turns = [{"case_id": "A", "session_id": "S1"}, {"case_id": "A", "session_id": "S1"},
             {"case_id": "B", "session_id": "S1"}, {"case_id": "B", "session_id": "S2"}]
    m = measure(calls, turns)
    assert m["gpu_s_per_turn"] == 0.25 and m["turns_per_conv"] == pytest.approx(4 / 3) and m["cache_hits"] == 1


# ------------------------------------------------------------------ loading
def test_runs_are_classified_from_run_start(runs):
    assert {r: runs[r].kind for r in runs} == {"eval_A": "eval", "eval_B": "eval", "judge_J": "judge",
                                               "agree_H": "other", "m3_M": "m3"}
    assert runs["eval_A"].label == "qwen3b react v2" and runs["eval_B"].label == "qwen3b react v1"


def test_run_metrics_match_the_hand_made_numbers(runs):
    m = R.run_metrics(runs["eval_A"], runs)
    assert (m["cases"], m["passed"], m["turns"], m["conversations"]) == (4, 3, 6, 4)
    assert m["gpu_s_per_turn"] == pytest.approx(6.4 / 6) and m["tokens_per_s"] == pytest.approx(460 / 6.4)
    assert (m["lat_p50"], m["lat_p95"]) == (1500, 4200)
    assert (m["verified"], m["unsupported"], m["reached"]) == (3, 1, 0)
    assert m["judge"] == 4.0                                           # from the judge run, matched by run_id
    b = R.run_metrics(runs["eval_B"], runs)
    assert (b["unsupported"], b["reached"], b["over_cap"], b["judge"]) == (2, 2, 1, None)


# ------------------------------------------------------------------ tables
def test_every_table_cites_its_runs(runs):
    tables = R.build_all(runs, opt_baseline="eval_B", opt_runs=["eval_A"])
    assert set(tables) == set(R.TABLES) | {"5b_optimisation"}
    for name, text in tables.items():
        assert text and "Source: run_id `" in text, name
    assert "`judge_J`" in tables["7a_judge"] and "`m3_M`" in tables["4c_retrieval"]


def test_task6_table_shows_false_success_with_and_without_verifier(runs):
    t = R.table_6_cap_and_verifier(runs)
    on, off = row(t, "qwen3b react v2"), row(t, "qwen3b react v1")
    # cap+verifier, mean, max, over cap, cuts, checked, unsupported, blocked, reached, rate, pass
    assert on[1:] == ["on", "1050", "1500", "0", "1", "3", "1", "1", "0", "0%", "75%"]
    assert off[1] == "off" and off[4] == "1" and off[8:11] == ["0", "2", "67%"]


def test_model_and_cost_tables(runs):
    a = R.table_5a_models(runs)
    assert row(a, "qwen3b react v2")[1:4] == ["75%", "4", "1500"]
    assert row(a, "qwen3b react v2")[8] == "-"                  # the fixture predates model_load events
    c = R.table_5c_cost(runs, assumptions=Assumptions(gpu_name="Test GPU", gpu_usd_per_hour=1.0,
                                                     gpu_price_source="fixture"))
    # 300 x 1.5 turns x 1.0667 s / 0.5 / 3600 x 30 = 8.0 GPU-h -> $8
    assert row(c, "qwen3b react v2")[1:5] == ["1.50", "1.07", "8", "$8"]
    assert "Test GPU at $1.00/h (fixture)" in c
    assert "GPU price not set" in R.table_5c_cost(runs)


def test_runs_on_different_gpus_are_flagged_in_the_model_table():
    cfg = {"model": "qwen3b", "variant": "react", "improvements": True}
    end = {"event": "run_end", "cases": 1, "passed": 1}
    runs = {rid: R.Run(rid, {**cfg, "variant": v, "gpu": gpu}, [end]) for rid, v, gpu in (
        ("a", "react", "NVIDIA L4"), ("b", "baseline", "Tesla T4"))}
    a = R.table_5a_models(runs)
    assert row(a, "qwen3b react v2")[-1] == "NVIDIA L4" and row(a, "qwen3b baseline v2")[-1] == "Tesla T4"
    assert "Different GPUs (NVIDIA L4, Tesla T4)" in a
    runs["b"].config["gpu"] = "NVIDIA L4"
    assert "Different GPUs" not in R.table_5a_models(runs)


def test_optimisation_table_needs_runs_and_shows_change(runs):
    assert R.table_5b_optimisation(runs, None, None) is None
    t = R.table_5b_optimisation(runs, "eval_B", ["eval_A"])
    assert row(t, "qwen3b react v2")[5] == "-25%"                      # turn p50: 2000 -> 1500 ms


def test_tables_without_data_are_skipped(runs, tmp_path):
    only_m3 = {"m3_M": runs["m3_M"]}
    tables = R.build_all(only_m3)
    assert tables["5a_models"] is None and tables["4b_short_term"] is not None
    R.main([FIXTURE, "--out", str(tmp_path)])
    assert sorted(os.listdir(tmp_path)) == sorted(f"{n}.md" for n in R.TABLES)   # 5b skipped: no runs given
    assert (tmp_path / "6_cap_and_verifier.md").read_text().startswith("<!-- generated")


def test_react_steps_count_normal_finishes_from_step_events():
    """The agent logs react_stop only on failures and limits; on the first Colab run every agent run
    finished normally, so 'ReAct steps' came out empty. Steps now come from react_step as well."""
    step = lambda rid, n: {"event": "react_step", "agent_run_id": rid, "step": n}   # noqa: E731
    run = R.Run("r", {}, [step("a", 1), step("a", 2), step("a", 3), step("b", 1),
                          {"event": "react_stop", "agent_run_id": "c", "status": "step_limit", "steps": 6},
                          step("c", 5)])
    assert sorted(R.react_steps(run)) == [1, 3, 6]


def test_model_load_is_reported_apart_from_turn_latency():
    load = lambda ms, weights=True: {"event": "model_load", "model": "qwen3b", "latency_ms": ms,  # noqa: E731
                                     "weights": weights}
    run = R.Run("r", {}, [load(30000), load(20000), load(500, weights=False)])   # embedder-only load ignored
    assert R.run_metrics(run)["load_s"] == 25.0


def test_repeat_runs_of_one_setup_get_their_start_time_in_the_label(tmp_path):
    """Two Colab runs of the same setup both showed as 'qwen3b react v2'; repeats now carry their start time."""
    cfg = {"model": "qwen3b", "variant": "react", "improvements": True}
    lines = [{"run_id": rid, "event": "run_start", "config": c} for rid, c in (
        ("eval_qwen3b_react_20261209_190959", cfg), ("eval_qwen3b_react_20261209_193119", cfg),
        ("eval_qwen3b_baseline_20261209_200000", {**cfg, "variant": "baseline"}))]
    path = tmp_path / "runs.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in lines))
    runs = R.load_runs([str(path)])
    assert runs["eval_qwen3b_react_20261209_190959"].label == "qwen3b react v2 (12-09 19:09)"
    assert runs["eval_qwen3b_react_20261209_193119"].label == "qwen3b react v2 (12-09 19:31)"
    assert runs["eval_qwen3b_baseline_20261209_200000"].label == "qwen3b baseline v2"     # no repeat: unchanged
