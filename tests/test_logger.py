"""Owner: M4. Telemetry: schema, PII scrubbing, free-text handling, debug log, and that the
events other members already emit (LLM client, tool registry, recovery ladder) pass the schema."""
import json
from datetime import datetime

import pytest

from servicemate.contracts import LLMResult
from servicemate.telemetry.logger import SchemaError, Telemetry, read_events

NAMES = ["Asha Verma", "Rohan Mehta"]


@pytest.fixture
def tel(tmp_path):
    return Telemetry("t1", str(tmp_path), strict=True, extra_names=NAMES)


def lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


# ----------------------------------------------------------------------------- scrubbing
@pytest.mark.parametrize("raw,token", [
    ("mail me at asha.verma+x@example.co.in", "[EMAIL]"),
    ("call 9876543210", "[PHONE]"),
    ("call +91 98765 43210", "[PHONE]"),
    ("call +1-555-0101 now", "[PHONE]"),
    ("call (555) 123-4567", "[PHONE]"),
    ("this is Asha Verma", "[NAME]"),
    ("ask rohan about it", "[NAME]"),
    ("I live at 42 MG Road, Pune", "[ADDRESS]"),
    ("flat 7, 12 Shanti Nagar", "[ADDRESS]"),
    ("pincode 411001", "[PIN]"),
])
def test_scrubs_personal_details(tel, raw, token):
    out = tel.scrub(raw)
    assert token in out
    for word in ("asha", "verma", "9876543210", "98765", "555-0101", "123-4567", "MG Road", "411001"):
        if word.lower() in raw.lower():
            assert word.lower() not in out.lower()


@pytest.mark.parametrize("safe", [
    "visit V-3001 on 2026-12-06 (morning)", "slot S-20261206-T502-M", "appliance A-2001",
    "tokens_in=1234567", "error RULE_CANCEL_24H", "latency 2026 ms",
])
def test_leaves_domain_ids_and_dates_alone(tel, safe):
    assert tel.scrub(safe) == safe


def test_customer_ids_become_pseudonyms_everywhere(tel):
    rec = tel.log("memory", op="describe", customer_id="C-1001",
                  note="other customer C-1002 must not leak", data={"customer_id": "C-1003"})
    blob = json.dumps(rec)
    assert "C-100" not in blob
    assert rec["customer_pseudo"] == tel.pseudonym("C-1001")
    assert "cust:" + tel.pseudonym("C-1002") in rec["note"]
    assert rec["data"]["customer_pseudo"] == tel.pseudonym("C-1003")


def test_pseudonym_is_stable_and_secret_dependent(tmp_path, monkeypatch):
    a = Telemetry("a", str(tmp_path)).pseudonym("C-1001")
    assert a == Telemetry("b", str(tmp_path)).pseudonym("C-1001")
    monkeypatch.setenv("LOG_PSEUDONYM_SECRET", "another-secret")
    assert Telemetry("c", str(tmp_path)).pseudonym("C-1001") != a


def test_hash_fields_are_not_scrubbed(tel):
    rec = tel.log("tool_call", tool="book_visit", status="ok", error_code=None, latency_ms=3,
                  args_hash="123456789012", idempotency_key="98765432109876543210")
    assert rec["args_hash"] == "123456789012" and rec["idempotency_key"] == "98765432109876543210"


def test_nested_values_are_scrubbed(tel):
    rec = tel.log("case_result", case_id="RC-08", passed=False,
                  checks={"reply_must_not": ["matched 'Asha Verma' at 9876543210"]})
    assert rec["checks"]["reply_must_not"] == ["matched '[NAME]' at [PHONE]"]


# ----------------------------------------------------------------------------- free text + debug log
def test_free_text_is_hashed_not_stored(tel):
    rec = tel.log("turn", case_id="MS-01", session_id="s1", turn=1,
                  user_text="Hi, I'm Asha Verma, call me on 9876543210", reply="Booked V-3007.")
    assert "user_text" not in rec and "reply" not in rec
    assert rec["user_text_chars"] == len("Hi, I'm Asha Verma, call me on 9876543210")
    assert len(rec["reply_sha"]) == 12
    assert tel.debug_path is None


def test_debug_log_keeps_scrubbed_text_only_when_enabled(tmp_path):
    tel = Telemetry("d1", str(tmp_path), strict=True, debug=True, extra_names=NAMES)
    rec = tel.log("turn", case_id="MS-01", session_id="s1", turn=1, user_text="I'm Asha Verma")
    dbg = lines(tel.debug_path)
    assert tel.debug_path.endswith("debug/run_d1.jsonl")              # logs/debug/ is git-ignored
    assert dbg[0]["user_text"] == "I'm [NAME]" and dbg[0]["user_text_sha"] == rec["user_text_sha"]


# ----------------------------------------------------------------------------- schema + format
def test_common_fields_cannot_be_overwritten(tel, tmp_path):
    with pytest.raises(SchemaError, match="reserved field 'run_id'"):
        tel.log("validation", ok=True, codes=[], run_id="agent-123")
    lenient = Telemetry("l2", str(tmp_path), strict=False)
    rec = lenient.log("validation", ok=True, codes=[], run_id="agent-123", ts="yesterday")
    assert rec["run_id"] == "l2" and isinstance(rec["ts"], float)
    assert rec["caller_run_id"] == "agent-123" and rec["caller_ts"] == "yesterday"
    assert len(rec["schema_errors"]) == 2


def test_strict_mode_rejects_missing_fields_and_unknown_events(tel):
    with pytest.raises(SchemaError, match="tokens_out"):
        tel.log("llm_call", model="qwen7b", purpose="parse", tokens_in=10, latency_ms=5, cache_hit=False)
    with pytest.raises(SchemaError, match="unknown event"):
        tel.log("llm_cal", model="qwen7b")


def test_lenient_mode_writes_and_flags(tmp_path):
    tel = Telemetry("l1", str(tmp_path), strict=False)
    rec = tel.log("verify", passed=True)
    assert rec["schema_errors"] == ["missing field 'claims'", "missing field 'unsupported'"]
    assert lines(tel.path)[0]["schema_errors"]


def test_context_is_merged_and_removable(tel):
    tel.set_context(case_id="BR-03", session_id="s9")
    a = tel.log("validation", ok=True, codes=[])
    tel.set_context(case_id=None)
    b = tel.log("validation", ok=True, codes=[])
    assert a["case_id"] == "BR-03" and "case_id" not in b and b["session_id"] == "s9"


def test_one_json_object_per_line_and_reader(tel):
    tel.log("run_start", config={"model": "qwen7b", "prompt": "v2"})
    tel.log("validation", ok=False, codes=["SCHEMA"])
    tel.log("validation", ok=True, codes=[])
    with open(tel.path, encoding="utf-8") as f:
        raw = f.read().splitlines()
    assert len(raw) == 3 and all(json.loads(x)["run_id"] == "t1" for x in raw)
    assert [e["ok"] for e in read_events(tel.path, "validation")] == [False, True]


# ----------------------------------------------------------------------------- other members' events
def test_llm_client_event_passes_schema(tel, tmp_path):
    from servicemate.llm.client import LLMClient
    client = LLMClient("qwen7b", tel, cache_dir=str(tmp_path / "cache"))    # no model is loaded
    client._log(LLMResult("{}", 120, 30, 850), 0.0, "parse", "MD-01", 850)
    assert next(read_events(tel.path, "llm_call"))["tokens_out"] == 30


def test_tool_registry_events_pass_schema(tel):
    from servicemate.db.repo import Repo
    from servicemate.tools.registry import ToolRegistry
    repo = Repo(":memory:")
    repo.init_schema()
    reg = ToolRegistry(repo, tel, now_fn=lambda: datetime(2026, 12, 5, 10))
    reg.log_ctx = {"case_id": "BR-04", "turn": 1}
    reg.call("no_such_tool", {}, customer_id="C-1001")
    reg.call("check_warranty", {"appliance_id": "A-2003", "customer_id": "C-1002"}, customer_id="C-1001")
    events = list(read_events(tel.path, "tool_call"))
    assert [e["error_code"] for e in events] == ["UNKNOWN_TOOL", "NOT_OWNER"]
    assert "C-100" not in json.dumps(events)


def test_recovery_ladder_events_pass_schema(tel):
    from servicemate.conversation.recovery import RecoveryLadder
    from servicemate.conversation.schema import TURNPARSE_EXAMPLE
    from servicemate.conversation.validators import TurnValidator
    from servicemate.fakes import FakeLLM, FakeRuleRepo
    repo = FakeRuleRepo(appliances={"A-2001": {"customer_id": "C-1001", "type": "washer"}})
    ladder = RecoveryLadder(FakeLLM([TURNPARSE_EXAMPLE]), TurnValidator(repo), tel)
    ladder.handle([{"role": "user", "content": "book my washer"}], "not json", "C-1001",
                  datetime(2026, 12, 5, 10), case_id="MD-01")
    assert {e["event"] for e in read_events(tel.path)} >= {"validation", "recovery"}


# ----------------------------------------------------------------------------- agent + manager, end to end
def _agent_world(tel):
    from servicemate.db import seed as S
    from servicemate.tools.registry import ToolRegistry
    repo = S.fresh_repo()
    return repo, ToolRegistry(repo, tel, now_fn=lambda: S.DEFAULT_TODAY), S


def test_react_agent_events_pass_schema(tel):
    """Strict logging through a crash, a resume and a give-up: every event fits the schema and keeps
    the eval run's run_id (the agent's own checkpoint id is logged as agent_run_id)."""
    from types import SimpleNamespace

    from servicemate.agent.react import ReActAgent
    from servicemate.fakes import FakeLLM
    repo, reg, S = _agent_world(tel)
    state, parsed = SimpleNamespace(customer_id="C-1001", session_id="s1"), SimpleNamespace(intent="book_visit")
    avail = json.dumps({"action": "check_availability",
                        "args": {"date": "2026-12-10", "time_window": "morning", "appliance_type": "washer"}})
    propose = json.dumps({"action": "propose_booking",
                          "args": {"appliance_id": "A-2001", "slot_id": S.slot_id("2026-12-10", "T-501", "morning")}})

    class CrashLLM(FakeLLM):
        def chat(self, messages, **kw):
            if self.i >= 1:
                raise RuntimeError("process killed")
            return super().chat(messages, **kw)

    with pytest.raises(RuntimeError):
        ReActAgent(CrashLLM([avail]), reg, tel).run(state, parsed, None, user_text="book my washer")
    run_id = repo._one("SELECT run_id FROM agent_runs ORDER BY rowid DESC LIMIT 1")["run_id"]
    assert ReActAgent(FakeLLM([propose]), reg, tel).resume(run_id).status == "awaiting_confirmation"
    assert ReActAgent(FakeLLM(["not json"]), reg, tel).run(state, parsed, None, user_text="x").status == "failed"

    events = list(read_events(tel.path))
    assert {e["event"] for e in events} >= {"react_step", "react_stop", "react_resume", "tool_call"}
    assert all(e["run_id"] == "t1" and "schema_errors" not in e for e in events)
    assert next(e for e in events if e["event"] == "react_resume")["agent_run_id"] == run_id


def test_conversation_manager_events_pass_schema(tel):
    """A booking with confirmation, a parse failure and a crashing agent, all with strict logging."""
    from servicemate.agent.react import ReActAgent
    from servicemate.agent.verifier import Verifier
    from servicemate.conversation.manager import ConversationManager
    from servicemate.fakes import FakeBudget, FakeLLM, FakeMemory
    repo, reg, S = _agent_world(tel)

    def parse(intent, **slots):
        return json.dumps({"intent": intent, "slots": slots, "missing_slots": [], "secondary_intents": [],
                           "memory_candidates": [], "needs_agent": True})

    def manager(script, agent=None):
        llm = FakeLLM(script)
        return ConversationManager(llm, repo, reg, agent or ReActAgent(llm, reg, tel), FakeMemory(), FakeBudget(),
                                   Verifier(), tel, {})

    book = manager([parse("book_visit", appliance_id="A-2001", date="2026-12-10", time_window="morning"),
                    json.dumps({"action": "propose_booking", "args": {
                        "appliance_id": "A-2001", "slot_id": S.slot_id("2026-12-10", "T-501", "morning")}})])
    assert book.handle_turn("C-1001", "s1", "Book my washer, 10 Dec morning", case_id="MD-01")["route"] == "agent"
    assert "booked" in book.handle_turn("C-1001", "s1", "yes", case_id="MD-01")["reply"]
    assert manager(["garbage"]).handle_turn("C-1002", "s2", "hello?")["route"] == "parse_failed"

    class BoomAgent:
        def run(self, *a, **kw):
            raise RuntimeError("boom")
    boom = manager([parse("check_warranty", appliance_id="A-2003")], agent=BoomAgent())
    assert boom.handle_turn("C-1002", "s3", "is my AC covered?")["route"] == "error"

    events = list(read_events(tel.path))
    assert {e["event"] for e in events} >= {"turn", "budget", "tool_call", "react_step", "parse_failed",
                                            "turn_error"}
    assert all(e["run_id"] == "t1" and "schema_errors" not in e for e in events)
    assert "C-100" not in json.dumps(events)


def test_llm_call_records_the_weight_format(tmp_path):
    """Task 5(b): the optimisation table needs to know which calls ran on 4-bit weights."""
    import os

    from servicemate.llm.client import LLMClient
    tel = Telemetry("q1", str(tmp_path), strict=True)
    cache = os.path.join(str(tmp_path), "cache")
    for key in ("qwen7b_4bit", "qwen7b"):                       # no model is loaded: _log only
        LLMClient(key, tel, cache_dir=cache)._log(LLMResult("x", 10, 2, 50), 0.0, "parse", None, 50)
    calls = [e for e in read_events(tel.path) if e["event"] == "llm_call"]
    assert [c["quant"] for c in calls] == ["4bit", "bfloat16"]
    assert all("schema_errors" not in c for c in calls)


def test_warmup_loads_once_and_logs_the_cold_start(tmp_path, monkeypatch):
    """Task 5a: loading the weights is logged as model_load, so it stays out of the first turn's latency."""
    import os

    from servicemate.llm import client as C
    loads = []
    monkeypatch.setattr(C, "_LOADED", {})
    monkeypatch.setattr(C, "_load", lambda key: loads.append(key) or C._LOADED.setdefault(
        C.config.MODELS[key]["name"], (None, None)))
    tel = Telemetry("w1", str(tmp_path), strict=True)
    llm = C.LLMClient("qwen3b", tel, cache_dir=os.path.join(str(tmp_path), "cache"))
    assert isinstance(llm.warmup(), int) and llm.warmup() is None      # second call: already loaded
    assert loads == ["qwen3b"]
    ev = [e for e in read_events(tel.path) if e["event"] == "model_load"]
    assert len(ev) == 1 and ev[0]["model"] == "qwen3b" and ev[0]["weights"] is True
    assert "schema_errors" not in ev[0]


def test_t4_loads_float16_because_bfloat16_needs_ampere(monkeypatch):
    """Colab gives a T4 (compute 7.5) when no L4 is free; bfloat16 is only emulated there."""
    from eval import run_eval
    from servicemate.llm import client as C
    monkeypatch.setattr(C.config, "DEVICE", "cuda")
    monkeypatch.setattr(C, "_cuda_capability", lambda: (7, 5))                 # T4
    assert C.weight_dtype("qwen3b") == "float16" and run_eval._quant("qwen3b") == "float16"
    assert run_eval._quant("qwen7b_4bit") == "4bit"                           # compute dtype follows it
    monkeypatch.setattr(C, "_cuda_capability", lambda: (8, 9))                 # L4
    assert C.weight_dtype("qwen3b") == "bfloat16"
    monkeypatch.setattr(C.config, "DEVICE", "cpu")
    assert C.weight_dtype("qwen3b") == "bfloat16" and C.gpu_name() == "cpu"
    assert C.weight_dtype("nope") is None
