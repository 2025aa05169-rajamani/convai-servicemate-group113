"""Owner: M3. Task 4e and Task 6: whole prompt + 400 reply tokens must fit in 3,000 tokens."""
import json

from servicemate.agent.react import ReActAgent
from servicemate.agent.verifier import Verifier
from servicemate.conversation.manager import ConversationManager
from servicemate.fakes import FakeLLM, FakeMemory
from servicemate.memory.budget import BudgetManager
from servicemate.memory.short_term import SlidingWindow


def estimate(text):                       # fixed counter, so tests do not need the real tokenizer
    return len(text) // 4 + 1


def parts(history_turns=0, user="Book my washer A-1001 for 10 December", memory_items=3, words=60):
    long = " ".join(["word"] * words)
    history = []
    for i in range(history_turns):
        history += [{"role": "user", "content": f"turn {i} {long}"}, {"role": "assistant", "content": f"reply {i} {long}"}]
    return {"system": "You are ServiceMate. " + long, "tools": [{"name": "check_warranty", "description": long,
                                                                  "args": {"appliance_id": "str"}}],
            "state": "stage=IDLE; known_details={}", "history": history, "scratchpad": [], "user": user,
            "memory": [{"key": f"fact_{i}", "value": long, "score": 1 - i / 10} for i in range(memory_items)]}


def test_prompt_plus_reply_within_3000():
    budget = BudgetManager(count_fn=estimate)
    for turns in (0, 5, 20, 60):
        msgs, report = budget.build_prompt(parts(history_turns=turns))
        assert report.total_prompt_tokens + report.reply_reserve <= 3000
        assert report.total_prompt_tokens == budget.total(msgs)


def test_nothing_is_cut_when_it_fits():
    _, report = BudgetManager(count_fn=estimate).build_prompt(parts(history_turns=1))
    assert report.cuts == [] and set(report.used_by_part) == {"system", "tools", "state", "memory", "history", "user"}


def test_oldest_history_goes_first_and_the_essentials_stay():
    msgs, report = BudgetManager(count_fn=estimate).build_prompt(parts(history_turns=60))
    assert report.cuts[0]["part"] == "history"
    assert msgs[0]["content"].startswith("You are ServiceMate") and msgs[-1]["content"].startswith("Book my washer")
    assert "turn 59" in json.dumps(msgs) and "turn 0 " not in json.dumps(msgs)


def test_lowest_scored_memory_is_cut_before_higher_ones():
    p = parts(memory_items=40, words=40)
    msgs, report = BudgetManager(count_fn=estimate).build_prompt(p)
    assert any(c["part"] == "memory" for c in report.cuts)
    memory_msg = next(m["content"] for m in msgs if m["content"].startswith("Customer memory"))
    assert "fact_0" in memory_msg and "fact_39" not in memory_msg


def test_single_huge_user_message_is_truncated():
    huge = "my washer is broken " * 900                      # about 4,500 tokens
    msgs, report = BudgetManager(count_fn=estimate).build_prompt(parts(user=huge))
    assert report.total_prompt_tokens + 400 <= 3000
    assert report.cuts[0]["part"] == "user" and msgs[-1]["content"].endswith("[message shortened]")


def test_truncate_oldest_loses_the_system_prompt_first():
    p = parts(history_turns=60)
    msgs, report = BudgetManager(strategy="truncate_oldest", count_fn=estimate).build_prompt(p)
    assert report.total_prompt_tokens + 400 <= 3000
    assert report.cuts[0]["part"] == "system" and not msgs[0]["content"].startswith("You are ServiceMate")


def test_forty_turn_session_reports_cuts_each_turn(registry, log, repo):
    reply = json.dumps({"intent": "faq", "slots": {}, "missing_slots": [], "secondary_intents": [],
                        "memory_candidates": [], "needs_agent": False})
    llm = FakeLLM([reply])
    mgr = ConversationManager(llm, repo, registry, ReActAgent(llm, registry, log), FakeMemory(),
                              BudgetManager(count_fn=estimate), Verifier(), log, {},
                              short_term=SlidingWindow(k=200))
    question = "Can you explain how your repair warranty works for washers and fridges? " * 8
    reports = [mgr.handle_turn("C-1001", "LONG", f"{i}: {question}")["budget_report"] for i in range(40)]
    assert all(r["total_prompt_tokens"] + r["reply_reserve"] <= 3000 for r in reports)
    first_cut = next(i for i, r in enumerate(reports) if r["cuts"])
    assert all(r["cuts"] for r in reports[first_cut:])          # once full, every later turn shows its cuts
    assert sum(1 for e in log.events if e["event"] == "budget") == 40
