"""Owner: M3. Task 4b-4d: short-term strategies, long-term memory, privacy."""
import json
from datetime import datetime

from servicemate.agent.react import ReActAgent
from servicemate.agent.verifier import Verifier
from servicemate.conversation.manager import ConversationManager
from servicemate.conversation.state import ConversationState
from servicemate.db import seed as S
from servicemate.fakes import FakeBudget, FakeLLM, ListLog
from servicemate.memory.long_term import LongTermMemory, normalise
from servicemate.memory.short_term import RollingSummary, SlidingWindow
from servicemate.tools.registry import ToolRegistry

C1 = "C-1001"
DAY1, DAY2, DAY3 = datetime(2026, 12, 1, 10), datetime(2026, 12, 5, 10), datetime(2026, 12, 12, 10)


def parse(intent, memory=(), **slots):
    return json.dumps({"intent": intent, "slots": slots, "missing_slots": [], "secondary_intents": [],
                       "memory_candidates": [{"key": k, "value": v, "category": "preference"} for k, v in memory],
                       "needs_agent": intent == "book_visit"})


def stored(repo, customer=C1) -> dict:
    return {r["key"]: r["value"] for r in repo.list_memories(customer) if r["category"] != "event"}


def everything_saved_for(repo, customer=C1) -> str:
    rows = repo._all("SELECT state_json FROM sessions WHERE customer_id = ?", (customer,))
    rows += repo._all("SELECT h.state_json FROM state_history h JOIN sessions s ON s.session_id = h.session_id "
                      "WHERE s.customer_id = ?", (customer,))
    return json.dumps(repo.list_memories(customer)) + json.dumps(rows)


# ------------------------------------------------------------------ long-term memory unit tests
def test_nothing_is_saved_without_consent():
    repo = S.fresh_repo()
    mem = LongTermMemory(repo, now_fn=lambda: DAY1)
    assert mem.upsert(C1, "preferred_window", "morning", "preference", consent=False) is False
    assert stored(repo) == {}


def test_changed_fact_replaces_old():
    repo = S.fresh_repo()
    mem = LongTermMemory(repo, now_fn=lambda: DAY1)
    mem.upsert(C1, "preferred_time", "morning visits", "preference", consent=True)
    mem.upsert(C1, "visit_time", "Evenings", "preference", consent=True)       # different words, same fact
    assert stored(repo) == {"preferred_window": "evening"}


def test_forget_removes_everywhere():
    repo = S.fresh_repo()
    mem = LongTermMemory(repo, FakeLLM(["x"]), retriever="embedding", now_fn=lambda: DAY1)
    mem.upsert(C1, "contact", "SMS", "preference", consent=True)
    mem.retrieve(C1, "how do I get updates")                                    # creates the embedding
    state = ConversationState(customer_id=C1, session_id="S1")
    state.add_turn("please contact me by SMS", "Shall I remember: contact_channel = sms?")
    state.save(repo, DAY1)
    removed = mem.forget(C1, "contact_method")
    assert removed and removed[0]["key"] == "contact_channel"
    assert "sms" not in everything_saved_for(repo).lower()
    assert repo.get_embeddings(C1) == {}
    assert repo._one("SELECT COUNT(*) AS n FROM tombstones WHERE customer_id = ?", (C1,))["n"] == 1


def test_forget_also_clears_agent_checkpoints_of_this_customer_only():
    """RC-07 on Colab: the agent's checkpoint (agent_runs) kept the retrieved 'contact_channel = sms'."""
    repo = S.fresh_repo()
    mem = LongTermMemory(repo, now_fn=lambda: DAY1)
    mem.upsert(C1, "contact_channel", "sms", "preference", consent=True)
    saved = [{"key": "contact_channel", "value": "sms", "category": "preference"}]
    repo.save_agent_step("run-c1", 1, json.dumps({"customer_id": C1, "memory": saved}), "done")
    repo.save_agent_step("run-c2", 1, json.dumps({"customer_id": "C-1002", "memory": saved}), "done")
    mem.forget(C1, "contact_channel")
    mine = json.loads(repo.load_agent_run("run-c1")["scratchpad_json"])   # still a valid checkpoint
    assert "sms" not in json.dumps(mine).lower() and mine["customer_id"] == C1
    assert "sms" in repo.load_agent_run("run-c2")["scratchpad_json"]   # another customer's run is untouched


def test_describe_reads_only_this_customers_rows():
    repo = S.fresh_repo()                                       # the seed stores C-1002's 'email' preference
    mem = LongTermMemory(repo, now_fn=lambda: DAY1)
    assert mem.describe(C1) == "I don't have any saved details about you."
    mem.upsert(C1, "preferred_window", "evening", "preference", consent=True)
    text = mem.describe(C1)
    assert "evening" in text and "email" not in text and "afternoon" not in text


def test_keyword_ranking_puts_the_relevant_fact_first():
    repo = S.fresh_repo()
    mem = LongTermMemory(repo, now_fn=lambda: DAY1)
    mem.upsert(C1, "contact_channel", "sms", "preference", consent=True)
    mem.upsert(C1, "preferred_window", "morning", "preference", consent=True)
    mem.remember_event(C1, "visit_V-3003", "V-3003 completed for A-2001 on 2026-11-20 (morning)")
    top = mem.retrieve(C1, "book my washer at my usual time")[0]
    assert top["key"] == "preferred_window"


def test_normalise_maps_free_keys_to_one_key():
    assert normalise("visit_time", "Evenings") == ("preferred_window", "evening")
    assert normalise("how_to_reach", "SMS please") == ("contact_channel", "sms")
    assert normalise("Gate Code", "4471") == ("gate_code", "4471")


# ------------------------------------------------------------------ short-term strategies
def test_sliding_window_forgets_old_turns_but_slots_keep_the_facts():
    state = ConversationState(customer_id=C1, session_id="S1", slots={"appliance_id": "A-2001"})
    for i in range(6):
        state.add_turn(f"message {i}", f"reply {i}")
    msgs = SlidingWindow(k=4).build(state)
    assert [m["content"] for m in msgs] == ["message 4", "reply 4", "message 5", "reply 5"]
    assert state.slots["appliance_id"] == "A-2001"


def test_rolling_summary_folds_older_turns_into_a_summary():
    state = ConversationState(customer_id=C1, session_id="S1")
    for i in range(5):
        state.add_turn(f"message {i}", f"reply {i}")
    llm = FakeLLM(["Customer asked about washer A-2001."])
    msgs = RollingSummary(llm, keep_last=4, max_messages=8).build(state)
    assert msgs[0]["role"] == "system" and "A-2001" in msgs[0]["content"]
    assert len(msgs) == 5 and state.summary == "Customer asked about washer A-2001."


# ------------------------------------------------------------------ returning customer, 3 sessions (RC-01..08)
def session(repo, today, script):
    """A fresh program start on its own date: new objects, same database file."""
    log = ListLog()
    llm = FakeLLM(script)
    registry = ToolRegistry(repo, log, now_fn=lambda: today)
    memory = LongTermMemory(repo, llm, now_fn=lambda: today)
    return ConversationManager(llm, repo, registry, ReActAgent(llm, registry, log), memory, FakeBudget(),
                               Verifier(), log, {})


def test_returning_customer_over_three_sessions():
    repo = S.fresh_repo()
    slot = repo.list_slots("2026-12-14", "morning", "washer")[0]["slot_id"]

    s1 = session(repo, DAY1, [
        parse("memory_update", memory=[("preferred_time", "morning"), ("contact", "SMS")]),
        parse("memory_update", memory=[("gate_code", "4471")]),
        parse("book_visit", appliance_id="A-2001", date="2026-12-14", time_window="morning", issue="grinding noise"),
        json.dumps({"action": "propose_booking", "args": {"appliance_id": "A-2001", "slot_id": slot}})])
    assert "?" in s1.handle_turn(C1, "S1", "I prefer morning visits, contact me by SMS")["reply"]
    assert stored(repo) == {}                                   # consent first
    s1.handle_turn(C1, "S1", "yes")
    assert stored(repo) == {"preferred_window": "morning", "contact_channel": "sms"}
    s1.handle_turn(C1, "S1", "my gate code is 4471")
    s1.handle_turn(C1, "S1", "no")
    assert "4471" not in everything_saved_for(repo)             # refused: no copy kept anywhere
    s1.handle_turn(C1, "S1", "Book my washer A-2001 for 14 December at my usual time")
    assert "booked" in s1.handle_turn(C1, "S1", "yes")["reply"]

    s2 = session(repo, DAY2, [parse("memory_query"), parse("memory_update", memory=[("visit_time", "evenings")])])
    assert "morning" in s2.handle_turn(C1, "S2", "Do you remember what time I prefer?")["reply"]
    s2.handle_turn(C1, "S2", "Actually, evenings suit me better now.")
    s2.handle_turn(C1, "S2", "Yes, update it.")
    assert stored(repo)["preferred_window"] == "evening"        # changed fact replaced the old one

    s3 = session(repo, DAY3, [parse("forget", memory=[("contact_method", "sms")]), parse("memory_query")])
    assert "forgotten" in s3.handle_turn(C1, "S3", "Please forget how I like to be contacted.")["reply"]
    answer = s3.handle_turn(C1, "S3", "What do you remember about me?")["reply"]
    assert "evening" in answer and "2026-12-14" in answer
    for gone in ("sms", "4471", "email"):
        assert gone not in answer.lower()
    assert "sms" not in everything_saved_for(repo).lower()


def test_forget_request_misread_as_save_still_forgets_only_what_was_named():
    """Seen with Qwen2.5-7B on Kaggle: 'forget how I like to be contacted' came back as memory_update
    listing every saved preference. Code must forget the contact channel only and ask nothing."""
    repo = S.fresh_repo()
    mem = LongTermMemory(repo, now_fn=lambda: DAY1)
    mem.upsert(C1, "contact_channel", "sms", consent=True)
    mem.upsert(C1, "preferred_window", "evening", consent=True)
    s = session(repo, DAY1, [parse("memory_update", memory=[("contact_channel", "sms"), ("preferred_window", "evening")])])
    t = s.handle_turn(C1, "S1", "Please forget how I like to be contacted.")
    assert "forgotten" in t["reply"] and t["state"]["stage"] == "IDLE"
    assert stored(repo) == {"preferred_window": "evening"}
