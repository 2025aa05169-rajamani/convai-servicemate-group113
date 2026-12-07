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
