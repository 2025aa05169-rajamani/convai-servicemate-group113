"""Owner: M2. The manager's parse step: validators + recovery ladder, prompts and generation settings.

Uses M1's in-memory DB fixtures (tests/conftest.py, clock 2026-12-03 10:00): C-1001 owns A-1001 washer
and A-1002 fridge; V-5001 (A-1002) is on 2026-12-04 morning, 23 hours away; A-2001 belongs to C-1002.
"""
import json

from servicemate.agent.react import ReActAgent
from servicemate.agent.verifier import Verifier
from servicemate.conversation.manager import ConversationManager
from servicemate.fakes import FakeLLM, FakeMemory

C1 = "C-1001"


class NoBudget:
    """No PromptBudget: the manager falls back to plain assembly, so every prompt part is visible."""

    def build_prompt(self, parts):
        raise NotImplementedError


def parse(intent, missing=(), **slots):
    return json.dumps({"intent": intent, "slots": slots, "missing_slots": list(missing), "secondary_intents": [],
                       "memory_candidates": [], "needs_agent": intent not in ("out_of_scope", "faq")})


def make(registry, log, repo, script, improvements=False):
    llm = FakeLLM(script)
    mgr = ConversationManager(llm, repo, registry, ReActAgent(llm, registry, log), FakeMemory(), NoBudget(),
                              Verifier(), log, {})
    mgr.use_improvements = improvements
    return mgr, llm


def events(log, name):
    return [e for e in log.events if e["event"] == name]


# ----------------------------------------------------------------------------- business rules at parse time
def test_cancel_within_24h_refused_before_any_tool(registry, log, repo):
    mgr, llm = make(registry, log, repo, [parse("cancel_visit", visit_id="V-5001")])
    t = mgr.handle_turn(C1, "S1", "cancel V-5001")
    assert t["route"] == "refuse_rule" and "24 hours" in t["reply"]
    assert t["tool_results"] == [] and len(llm.calls) == 1 and repo.get_visit(C1, "V-5001")["status"] == "booked"


def test_past_date_asks_again_and_keeps_other_details(registry, log, repo):
    mgr, _ = make(registry, log, repo, [parse("book_visit", appliance_id="A-1001", date="2026-12-01",
                                              time_window="morning")])
    t = mgr.handle_turn(C1, "S1", "book my washer for 1 Dec morning")
    assert t["route"] == "clarify" and "already passed" in t["reply"]
    assert t["state"]["slots"].get("appliance_id") == "A-1001" and "date" not in t["state"]["slots"]
    assert t["state"]["stage"] == "COLLECTING"


def test_other_customers_appliance_not_revealed(registry, log, repo):
    mgr, _ = make(registry, log, repo, [parse("check_warranty", appliance_id="A-2001")])
    t = mgr.handle_turn(C1, "S1", "warranty for A-2001?")
    assert t["route"] == "clarify" and "couldn't find that appliance" in t["reply"]
    assert "oven" not in t["reply"].lower() and t["tool_results"] == []


def test_appliance_type_resolved_and_booking_proceeds(registry, log, repo):
    script = [parse("book_visit", appliance_id="washing machine", date="2026-12-10", time_window="morning"),
              json.dumps({"action": "propose_booking", "args": {"appliance_id": "A-1001", "slot_id": "SL-001"}})]
    mgr, _ = make(registry, log, repo, script)
    t = mgr.handle_turn(C1, "S1", "book my washing machine 10 Dec morning")
    assert t["state"]["slots"]["appliance_id"] == "A-1001" and t["state"]["stage"] == "AWAITING_CONFIRM"


def test_missing_time_window_is_asked(registry, log, repo):
    mgr, llm = make(registry, log, repo, [parse("book_visit", appliance_id="A-1001", date="2026-12-10")])
    t = mgr.handle_turn(C1, "S1", "book my washer on 10 Dec")
    assert t["route"] == "clarify" and "time window" in t["reply"] and len(llm.calls) == 1


# ----------------------------------------------------------------------------- recovery ladder in the pipeline
def test_fenced_json_recovered(registry, log, repo):
    fenced = "```json\n" + parse("out_of_scope") + "\n```"
    mgr, _ = make(registry, log, repo, [fenced])
    t = mgr.handle_turn(C1, "S1", "what's the weather?")
    assert t["route"] == "refuse"
    rungs = [(e["rung"], e["success"]) for e in events(log, "recovery")]
    assert rungs == [("repair", True)]                              # repaired for free, no retry call


def test_unparseable_output_asks_a_clarifying_question(registry, log, repo):
    mgr, _ = make(registry, log, repo, ["I am not JSON"])
    t = mgr.handle_turn(C1, "S1", "hmm")
    assert t["route"] == "parse_failed" and "What would you like to do" in t["reply"]
    assert events(log, "parse_failed") and events(log, "recovery")[-1]["rung"] == "clarify"


# ----------------------------------------------------------------------------- prompts and settings
def test_parse_call_uses_v1_prompt_customer_data_and_parse_settings(registry, log, repo):
    mgr, llm = make(registry, log, repo, [parse("out_of_scope")])
    mgr.handle_turn(C1, "S1", "weather?")
    messages, kw = llm.calls[0]
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    assert "Today is Thursday 2026-12-03." in system and "A-1001 washer (Acme)" in system
    assert "A-2001" not in system and "V-5001 fridge 2026-12-04 morning (booked)" in system
    assert (kw["purpose"], kw["temperature"], kw["json_mode"]) == ("parse", 0.0, True)
    assert events(log, "validation")[0]["prompt_version"] == "v1"


def test_improvements_on_uses_the_improved_prompt(registry, log, repo, monkeypatch):
    import servicemate.prompts as prompts
    monkeypatch.setattr(prompts, "is_stub", lambda v: False)
    monkeypatch.setattr(prompts, "load_system_prompt", lambda v, today=None: f"PROMPT {v}")
    mgr, llm = make(registry, log, repo, [parse("out_of_scope")], improvements=True)
    mgr.handle_turn(C1, "S1", "weather?")
    assert llm.calls[0][0][0]["content"] == "PROMPT v3" and events(log, "validation")[0]["prompt_version"] == "v3"


def test_faq_reply_uses_reply_prompt_and_settings(registry, log, repo):
    mgr, llm = make(registry, log, repo, [parse("faq"), "We are open 9 to 6."])
    t = mgr.handle_turn(C1, "S1", "when are you open?")
    messages, kw = llm.calls[1]
    assert t["route"] == "direct" and "Never output JSON" in messages[0]["content"]
    assert (kw["purpose"], kw["temperature"], kw["json_mode"]) == ("reply", 0.3, False)
    assert "intent=faq" in "\n".join(m["content"] for m in messages)    # session state reaches the reply
