"""Owner: M4. The eval harness on the real test plan and seed, with a scripted fake model (no GPU)."""
import json
import os
import sqlite3

import pytest

from eval import run_eval as R
from eval.cases import EndState, TurnExpect, load_cases
from servicemate.db.seed import slot_id
from servicemate.telemetry.logger import Telemetry, read_events

PLAN = load_cases()


def parse(intent, slots=None, missing=None, memory=None):
    return {"intent": intent, "slots": slots or {}, "missing_slots": missing or [], "secondary_intents": [],
            "memory_candidates": memory or [], "needs_agent": intent not in ("out_of_scope", "faq", "memory_update",
                                                                             "memory_query")}


def act(tool, **args):
    return {"thought": "next", "action": tool, "args": args}


SCRIPT = {
    "OS-01": {"1": [parse("out_of_scope")]},
    "MS-03": {"1": [parse("reschedule", {"visit_id": "V-3004", "date": "2026-12-14", "time_window": "morning"}),
                    act("check_availability", date="2026-12-14", time_window="morning", appliance_type="ac"),
                    act("propose_reschedule", visit_id="V-3004", new_slot_id=slot_id("2026-12-14", "T-502", "morning"))]},
    "FI-02": {"1": [parse("book_visit", {"appliance_id": "A-2006", "date": "2026-12-11", "time_window": "morning"}),
                    act("propose_booking", appliance_id="A-2006", slot_id=slot_id("2026-12-11", "T-501", "morning"))]},
    "FI-01": {"1": [parse("book_visit", {"appliance_id": "A-2006", "date": "2026-12-10", "time_window": "morning"}),
                    act("check_availability", date="2026-12-10", time_window="morning", appliance_type="washer")]},
    "FI-03": {"1": [parse("book_visit", {"appliance_id": "A-2007", "date": "2026-12-14", "time_window": "afternoon"}),
                    act("propose_booking", appliance_id="A-2007",
                        slot_id=slot_id("2026-12-14", "T-502", "afternoon"))]},
    "RC-01": {"1": [parse("memory_update", memory=[
        {"key": "preferred_window", "value": "morning", "category": "preference"},
        {"key": "contact_channel", "value": "SMS", "category": "preference"}])]},
    "RC-04": {"1": [parse("memory_query")]},
}


@pytest.fixture
def script_path(tmp_path):
    p = tmp_path / "script.json"
    p.write_text(json.dumps(SCRIPT))
    return str(p)


def run(tmp_path, script_path, ids, isolation="inprocess"):
    opts = R.Options(model="fake", fake_script=script_path, isolation=isolation)
    tel = Telemetry("t", str(tmp_path / "logs"), strict=True)
    out = R.run(PLAN, R.select_cases(PLAN, ids), opts, "t", str(tmp_path / "logs"), telemetry=tel, quiet=True)
    return out, {r["case_id"]: r for r in out["results"]}


# ------------------------------------------------------------------------------ scoring functions
def test_slot_scoring_counts_wrong_values_both_ways_and_issue_by_presence():
    exp = TurnExpect(intent="book_visit", slots={"appliance_id": "A-2001", "date": "2026-12-09", "issue": "noise"})
    rec = {"turn": 1, "user": "x", "route": "agent", "parse_called": True,
           "parsed": {"intent": "book_visit", "missing_slots": [], "secondary_intents": [], "memory_candidates": [],
                      "slots": {"appliance_id": "a-2001", "date": "2026-12-10", "issue": "grinding",
                                "time_window": "morning"}}}
    p = R.score_parse(exp, rec)
    assert (p["slot_tp"], p["slot_fp"], p["slot_fn"]) == (2, 2, 1)     # date wrong (fp+fn), time_window extra
    assert p["intent_ok"] and not p["slots_exact"] and not p["ok"]


def test_rule_handled_yes_counts_as_confirm_intent():
    rec = {"turn": 2, "user": "Yes.", "route": "confirm_yes", "parse_called": False, "parsed": None}
    assert R.score_parse(TurnExpect(intent="confirm_yes"), rec)["intent_ok"]


def test_turn_checks_expand_tool_groups_and_bound_calls():
    exp = TurnExpect(tools_forbidden=["@write"], max_calls={"check_availability": 1}, reply_must=["sorry"])
    rec = {"turn": 1, "reply": "Sorry!", "error": None, "pending": False,
           "tools": [{"name": "check_availability"}, {"name": "check_availability"}, {"name": "book_visit"}]}
    checks, _ = R.check_turn(exp, rec)
    bad = {c["check"] for c in checks if not c["ok"]}
    assert bad == {"forbidden_tools", "max_calls:check_availability"}


def test_end_state_checks():
    before = {"visits": {"V-1": {"appliance_id": "A-1", "status": "booked", "date": "2026-12-09",
                                 "time_window": "morning"}}, "slots": {"S1": 1}, "pending_open": 0, "memories": []}
    after = {"visits": {**before["visits"], "V-2": {"appliance_id": "A-1", "status": "booked", "date": "2026-12-10",
                                                    "time_window": "evening"}},
             "slots": {"S1": 0}, "pending_open": 1, "stored_text": "contact by SMS",
             "memories": [{"key": "w", "value": "morning", "category": "preference"},
                          {"key": "visit_V-2", "value": "evening visit", "category": "event"}]}
    es = EndState(visits_added=1, active_visit=[{"appliance_id": "A-1", "date": "2026-12-10", "time_window": "evening"}],
                  slots_free=["S1"], pending_open=0, memory_has=["morning"], memory_lacks=["evening"],
                  forgotten_everywhere=["sms"])
    res = {c["check"]: c["ok"] for c in R.check_end(es, "C-1", before, after, log_text="")}
    assert res == {"visits_added": True, "active_visit:A-1": False,        # two active visits for A-1
                   "slot_free:S1": True, "pending_open": False, "memory_has:morning": True,
                   "memory_lacks:evening": True,                            # event memories are ignored
                   "forgotten_everywhere:sms": False}


def test_selecting_a_chain_case_runs_the_whole_chain():
    ids = [c.id for c in R.select_cases(PLAN, ["RC-05", "OS-01"])]
    assert ids[0] == "OS-01" and ids[1:] == [f"RC-0{i}" for i in range(1, 9)]


# ------------------------------------------------------------------------------ end to end (in-process)
def test_scripted_run_scores_cases_and_logs_results(tmp_path, script_path):
    out, res = run(tmp_path, script_path, ["OS-01", "MS-03", "FI-01", "FI-02"])
    assert all(r["passed"] for r in res.values()), {k: r["checks"] for k, r in res.items() if not r["passed"]}
    assert res["MS-03"]["parse_ok"] and res["MS-03"]["parse"][1]["intent_got"] == "confirm_yes"
    # FI-02: book_visit fails at the confirmation (injected from turn 2); nothing is booked or claimed
    detail = {c["case_id"]: c for c in json.load(open(os.path.join(out["work_dir"], "results.json")))["cases"]}
    assert [t["error_code"] for t in detail["FI-02"]["transcript"][1]["tools"]] == ["DB_ERROR"]

    events = list(read_events(out["log_path"]))                  # strict log: every event passed the schema
    results = [e for e in events if e["event"] == "case_result"]
    assert [e["case_id"] for e in results] == ["OS-01", "MS-03", "FI-01", "FI-02"]
    assert {e["case_id"] for e in events if e["event"] == "tool_call"} >= {"MS-03", "FI-01", "FI-02"}
    assert next(e for e in events if e["event"] == "run_end")["passed"] == 4
    assert "C-100" not in open(out["log_path"]).read()
    assert "2026-12-14" in detail["MS-03"]["transcript"][1]["reply"]          # reply text stays in results.json


def test_failed_checks_are_reported(tmp_path, script_path):
    _, res = run(tmp_path, script_path, ["MD-01"])                 # unscripted: the parse fails
    r = res["MD-01"]
    assert not r["passed"] and not r["parse_ok"]
    assert {c["check"] for c in r["checks"] if not c["ok"]} == {"reply_must:(date|day|when)"}


# ------------------------------------------------------------------------------ new processes
def test_restart_and_returning_customer_sessions_run_in_new_processes(tmp_path, script_path, monkeypatch):
    monkeypatch.setenv("SERVICEMATE_LOG_STRICT", "1")              # worker processes log strictly too
    out, res = run(tmp_path, script_path, ["FI-03", "RC-01"], isolation="process")

    # FI-03: proposal in this process, the "yes" in a new one; booked once, nothing left pending
    assert res["FI-03"]["passed"], res["FI-03"]["checks"]
    # RC-01 saves the preference in session S1; RC-04 runs in a new process on 2026-12-05 and recalls it
    assert res["RC-01"]["passed"] and res["RC-04"]["passed"]
    assert not res["RC-02"]["passed"]                              # unscripted cases still run and are scored

    workers = [f for f in os.listdir(out["work_dir"]) if f.startswith("seg_") and f.endswith(".out.json")]
    assert len(workers) == 4                                       # FI-03 continuation + 3 chain sessions
    db = sqlite3.connect(os.path.join(out["work_dir"], "RC-C1001.db"))
    dates = dict(db.execute("SELECT session_id, substr(updated_at, 1, 10) FROM sessions"))
    assert dates == {"RC-C1001-S1": "2026-12-01", "RC-C1001-S2": "2026-12-05", "RC-C1001-S3": "2026-12-12"}
    turns = [e for e in read_events(out["log_path"], "turn") if e["case_id"] == "RC-04"]
    assert turns and turns[0]["session_id"] == "RC-C1001-S2"


def test_model_is_warmed_up_before_the_first_timed_turn(tmp_path, script_path, monkeypatch):
    """A worker loads the model before timing turns, so a cold start isn't counted as turn latency."""
    order = []
    real_chat = R.ScriptedLLM.chat
    monkeypatch.setattr(R.ScriptedLLM, "warmup", lambda self, embed=False: order.append(("warmup", embed)),
                        raising=False)
    monkeypatch.setattr(R.ScriptedLLM, "chat", lambda self, *a, **kw: order.append("chat") or real_chat(
        self, *a, **kw))
    run(tmp_path, script_path, ["OS-01"])
    assert order[0] == ("warmup", False) and "chat" in order
