"""Owner: M1. ReAct loop, baseline, checkpoint/resume - all with a scripted fake LLM (no GPU)."""
import json
from types import SimpleNamespace

from servicemate.agent.baseline import PlanExecuteBaseline
from servicemate.agent.react import ReActAgent
from servicemate.fakes import FakeLLM

STATE = SimpleNamespace(customer_id="C-1001", session_id="S-test")
PARSED = SimpleNamespace(intent="book_visit")


def act(tool, **args):
    return json.dumps({"thought": "next step", "action": tool, "args": args})


AVAIL = act("check_availability", date="2026-12-10", time_window="morning", appliance_type="washer")
PROPOSE = act("propose_booking", appliance_id="A-1001", slot_id="SL-001")


def tool_calls(log, tool):
    return [e for e in log.events if e["event"] == "tool_call" and e["tool"] == tool]


def test_multi_step_dependent_calls_pause_for_confirmation(registry, log, repo):
    agent = ReActAgent(FakeLLM([AVAIL, PROPOSE]), registry, log)
    r = agent.run(STATE, PARSED, None, user_text="book my washer on 10 Dec morning")
    assert r.status == "awaiting_confirmation" and r.steps == 2 and r.pending_token
    assert [t.ok for t in r.tool_results] == [True, True]
    assert repo.get_slot("SL-001")["booked"] == 0            # the loop never changes data itself


def test_error_adapts_and_identical_call_is_not_repeated(registry, log):
    no_slots = act("check_availability", date="2026-12-20")
    llm = FakeLLM([no_slots, no_slots, AVAIL, json.dumps({"final": "SL-001 is free on 10 Dec morning."})])
    r = ReActAgent(llm, registry, log).run(STATE, PARSED, None, user_text="book")
    assert r.status == "done"
    assert [t.error_code for t in r.tool_results] == ["NO_SLOTS", "REPEATED_CALL", None]
    assert len(tool_calls(log, "check_availability")) == 2   # the repeat was blocked before execution


def test_model_cannot_call_write_tools(registry, log, repo):
    llm = FakeLLM([act("book_visit"), json.dumps({"final": "I need your confirmation first."})])
    r = ReActAgent(llm, registry, log).run(STATE, PARSED, None, user_text="book")
    assert r.tool_results[0].error_code == "WRITE_NOT_ALLOWED"
    assert len(repo._all("SELECT * FROM visits")) == 2


def test_infrastructure_error_stops_honestly(registry, log):
    registry.inject_failure("check_availability", "TIMEOUT")
    r = ReActAgent(FakeLLM([AVAIL]), registry, log).run(STATE, PARSED, None, user_text="book")
    assert r.status == "failed" and r.stop_reason == "TIMEOUT" and "Nothing was changed" in r.final_text


def test_step_limit(registry, log):
    llm = FakeLLM([act("get_customer_appliances"), act("check_warranty", appliance_id="A-1001"),
                   act("check_warranty", appliance_id="A-1002")])
    r = ReActAgent(llm, registry, log, max_steps=2).run(STATE, PARSED, None, user_text="x")
    assert r.status == "step_limit" and r.stop_reason == "max_steps" and r.steps == 2


def test_garbage_output_twice_fails_cleanly(registry, log):
    r = ReActAgent(FakeLLM(["not json at all"]), registry, log).run(STATE, PARSED, None, user_text="x")
    assert r.status == "failed" and r.stop_reason == "BAD_MODEL_OUTPUT"


class CrashLLM(FakeLLM):
    """Simulates the process dying during the 2nd model call."""
    def chat(self, messages, **kw):
        if self.i >= 1:
            raise RuntimeError("process killed")
        return super().chat(messages, **kw)


def test_interrupted_run_resumes_from_checkpoint(registry, log, repo):
    try:
        ReActAgent(CrashLLM([AVAIL]), registry, log).run(STATE, PARSED, None, user_text="book my washer")
        raise AssertionError("expected the simulated crash")
    except RuntimeError:
        pass
    run_id = repo._one("SELECT run_id FROM agent_runs ORDER BY rowid DESC LIMIT 1")["run_id"]
    assert repo.load_agent_run(run_id)["status"] == "running"

    # "restart": brand-new agent object, same database
    r = ReActAgent(FakeLLM([PROPOSE]), registry, log).resume(run_id)
    assert r.status == "awaiting_confirmation" and r.steps == 2
    assert [t.ok for t in r.tool_results] == [True, True]      # step 1 result was restored, not re-executed
    assert len(tool_calls(log, "check_availability")) == 1
    again = ReActAgent(FakeLLM([]), registry, log).resume(run_id)     # finished runs are not re-run
    assert again.status == "awaiting_confirmation" and again.pending_token == r.pending_token


def test_resume_unknown_run_fails_honestly(registry, log):
    r = ReActAgent(FakeLLM([]), registry, log).resume("nope")
    assert r.status == "failed" and r.stop_reason == "NO_CHECKPOINT"


# ------------------------------------------------------------------ baseline
def test_baseline_executes_plan_with_references(registry, log):
    plan = json.dumps({"plan": [
        {"tool": "check_availability", "args": {"date": "2026-12-10", "time_window": "morning",
                                                  "appliance_type": "washer"}},
        {"tool": "propose_booking", "args": {"appliance_id": "A-1001", "slot_id": "$1.slots.0.slot_id"}}]})
    r = PlanExecuteBaseline(FakeLLM([plan]), registry, log).run(STATE, PARSED, None, user_text="book")
    assert r.status == "awaiting_confirmation" and r.pending_token


def test_baseline_cannot_replan_after_an_error(registry, log):
    plan = json.dumps({"plan": [
        {"tool": "check_availability", "args": {"date": "2026-12-20"}},
        {"tool": "propose_booking", "args": {"appliance_id": "A-1001", "slot_id": "$1.slots.0.slot_id"}}]})
    r = PlanExecuteBaseline(FakeLLM([plan, "Sorry, nothing is free."]), registry, log).run(
        STATE, PARSED, None, user_text="book")
    assert [t.error_code for t in r.tool_results] == ["NO_SLOTS", "BAD_REFERENCE"]   # blind: no new plan
    assert r.status == "done" and not r.pending_token


# ------------------------------------------------------------------ early-final check (Colab RC-03 / RC-06)
PICK_ONE = json.dumps({"final": "There are two times on 10 December. Please confirm one of these slots:"})
STATUS = SimpleNamespace(intent="visit_status")


def steps(log):
    return [(e["action"], e["outcome"]) for e in log.events if e["event"] == "react_step"]


def test_final_after_slots_without_a_proposal_is_sent_back_once(registry, log):
    r = ReActAgent(FakeLLM([AVAIL, PICK_ONE, PROPOSE]), registry, log).run(STATE, PARSED, None, user_text="book")
    assert r.status == "awaiting_confirmation" and r.pending_token
    assert steps(log)[1] == ("early_final", "nudged")


def test_the_second_early_final_stands(registry, log):
    r = ReActAgent(FakeLLM([AVAIL, PICK_ONE, PICK_ONE]), registry, log).run(STATE, PARSED, None, user_text="book")
    assert r.status == "done" and "Please confirm" in r.final_text and r.steps == 3


def test_final_after_no_slots_is_not_sent_back(registry, log):
    none = act("check_availability", date="2026-12-20")
    llm = FakeLLM([none, json.dumps({"final": "There is nothing free on 20 Dec. Another day?"})])
    r = ReActAgent(llm, registry, log).run(STATE, PARSED, None, user_text="book")
    assert r.status == "done" and r.steps == 2 and ("early_final", "nudged") not in steps(log)


def test_status_answer_without_a_lookup_is_sent_back_when_the_visit_id_is_known(registry, log):
    llm = FakeLLM([json.dumps({"final": "Your visit is on Monday."}), act("get_visit_status", visit_id="V-5001"),
                   json.dumps({"final": "Visit V-5001 is booked."})])
    r = ReActAgent(llm, registry, log).run(STATE, STATUS, None, user_text="when is my visit?",
                                          state_summary='known_details={"visit_id": "V-5001"}')
    assert r.status == "done" and r.final_text == "Visit V-5001 is booked."
    assert len(tool_calls(log, "get_visit_status")) == 1


def test_status_answer_without_a_known_visit_id_stands(registry, log):
    llm = FakeLLM([json.dumps({"final": "Which visit do you mean? Please give the visit ID."})])
    r = ReActAgent(llm, registry, log).run(STATE, STATUS, None, user_text="when is my visit?")
    assert r.status == "done" and r.steps == 1


def test_history_question_without_a_history_lookup_is_sent_back(registry, log):
    """Colab run 8, RC-06: after get_visit_status the agent said 'never repaired' without any history lookup."""
    llm = FakeLLM([act("get_visit_status", visit_id="V-5001"),
                   json.dumps({"final": "Visit V-5001 is booked. It hasn't been repaired before."}),
                   act("get_visit_history", appliance_id="A-1002"),
                   json.dumps({"final": "Visit V-5001 is booked. No earlier repairs on record."})])
    r = ReActAgent(llm, registry, log).run(STATE, STATUS, None,
                                          user_text="When is my visit, and has it been repaired before?",
                                          state_summary='known_details={"visit_id": "V-5001", "appliance_id": "A-1002"}')
    assert r.status == "done" and "No earlier repairs" in r.final_text
    assert len(tool_calls(log, "get_visit_history")) == 1 and r.steps == 4


def test_each_kind_of_early_final_is_sent_back_once(registry, log):
    early = json.dumps({"final": "Your visit is on Monday and it was never repaired."})
    llm = FakeLLM([early, early, early])
    r = ReActAgent(llm, registry, log).run(STATE, STATUS, None, user_text="when is it, and repaired before?",
                                          state_summary='{"visit_id": "V-5001", "appliance_id": "A-1002"}')
    assert r.status == "done" and r.steps == 3                     # status, then history, then it stands
    assert [s for s in steps(log) if s[0] == "early_final"] == [("early_final", "nudged")] * 2


def test_history_is_not_asked_for_without_a_history_question(registry, log):
    llm = FakeLLM([act("get_visit_status", visit_id="V-5001"), json.dumps({"final": "Visit V-5001 is booked."})])
    r = ReActAgent(llm, registry, log).run(STATE, STATUS, None, user_text="when is my visit?",
                                          state_summary='{"visit_id": "V-5001", "appliance_id": "A-1002"}')
    assert r.status == "done" and r.steps == 2


def test_a_failed_slot_choice_does_not_count_as_a_proposal(registry, log):
    """Colab MS-06: two proposals failed on the technician, then the agent asked to 'confirm' without one."""
    llm = FakeLLM([act("propose_booking", appliance_id="A-1001", slot_id="SL-006"), AVAIL, PICK_ONE, PROPOSE])
    r = ReActAgent(llm, registry, log).run(STATE, PARSED, None, user_text="book")
    assert [t.error_code for t in r.tool_results][:1] == ["SLOT_NOT_SUITABLE"]
    assert r.status == "awaiting_confirmation" and ("early_final", "nudged") in steps(log)


def test_a_business_rule_refusal_lets_the_final_answer_stand(registry, log, repo):
    from tests.test_tools import book
    book(registry, "C-1001", "A-1001", "SL-001")                        # A-1001 now has an active visit
    llm = FakeLLM([AVAIL, act("propose_booking", appliance_id="A-1001", slot_id="SL-002"),
                   json.dumps({"final": "Your washer already has a visit booked; I can reschedule it instead."})])
    r = ReActAgent(llm, registry, log).run(STATE, PARSED, None, user_text="book")
    assert r.status == "done" and ("early_final", "nudged") not in steps(log)


def test_a_tool_not_listed_for_the_request_is_refused(registry, log, repo):
    """Colab MA-01: the warranty-only part called propose_booking; only its own tools may run."""
    warranty = SimpleNamespace(intent="check_warranty")
    llm = FakeLLM([PROPOSE, act("check_warranty", appliance_id="A-1001"),
                   json.dumps({"final": "Your washer is under warranty."})])
    r = ReActAgent(llm, registry, log).run(STATE, warranty, None, user_text="is my washer under warranty?")
    assert r.status == "done" and [t.error_code for t in r.tool_results] == ["TOOL_NOT_AVAILABLE", None]
    assert "check_warranty" in r.tool_results[0].error and not tool_calls(log, "propose_booking")
    assert not repo._all("SELECT * FROM pending_actions")


def test_a_refused_proposal_tool_does_not_block_the_proposal_hint(registry, log):
    resched = SimpleNamespace(intent="reschedule")
    llm = FakeLLM([PROPOSE, act("check_availability", date="2026-12-10", time_window="morning",
                                appliance_type="washer"), PICK_ONE,
                   act("propose_reschedule", visit_id="V-5001", new_slot_id="SL-001")])
    ReActAgent(llm, registry, log).run(STATE, resched, None, user_text="move my visit")
    assert ("early_final", "nudged") in steps(log)
