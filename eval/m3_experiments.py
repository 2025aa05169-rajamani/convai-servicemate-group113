"""M3 experiments for the report (Task 4b, 4c, 4e and the Task 6 constraint). Owner: M3.

Every number is written to logs/run_<run_id>.jsonl (events `memory` and `budget`) and printed as a table.

  python eval/m3_experiments.py                  # offline: estimated token counts, keyword retrieval only
  python eval/m3_experiments.py --model qwen7b   # on the GPU node: real tokenizer, LLM summaries, embeddings
"""
import argparse
import os
import sys
import time
import uuid
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from servicemate import config  # noqa: E402
from servicemate.conversation.state import ConversationState  # noqa: E402
from servicemate.db import seed as S  # noqa: E402
from servicemate.memory.budget import BudgetManager  # noqa: E402
from servicemate.memory.long_term import LongTermMemory  # noqa: E402
from servicemate.memory.short_term import RollingSummary, SlidingWindow  # noqa: E402
from servicemate.telemetry.logger import Telemetry  # noqa: E402

TODAY = datetime(2026, 12, 5, 10)

# Session 1 of a customer: the facts said in early turns are what a strategy may forget.
SESSION = [
    ("Hi, my washer A-2001 is making a grinding noise.", "Sorry to hear that. When would you like a visit?"),
    ("Mornings are best for me, ideally Monday 14 December.", "Monday 14 December morning - let me check."),
    ("Also, is my oven A-2004 still under warranty?", "Yes, A-2004 is covered until 2026-12-20."),
    ("Good. And what does the extended plan cover?", "It covers parts and labour for two more years."),
    ("How long does a typical visit take?", "Most visits take 45 to 90 minutes."),
    ("Do technicians carry spare parts?", "Yes, common parts are carried in the van."),
    ("Can I pay by card after the visit?", "Yes, card and UPI are accepted."),
    ("OK, please go ahead with the washer booking.", "Shall I book A-2001 for 14 December morning?"),
]
FACTS = {"appliance A-2001": "a-2001", "grinding noise": "grinding", "date 14 December": "14 december",
         "morning window": "morning", "oven A-2004": "a-2004"}

# Long-term retrieval: stored memories and queries with the key that should rank first.
MEMORIES = [("preferred_window", "morning", "preference"), ("contact_channel", "sms", "preference"),
            ("preferred_language", "Hindi", "preference"), ("building_access", "use the side gate", "profile"),
            ("pet_at_home", "friendly dog, please ring first", "profile"),
            ("visit_V-3003", "V-3003 completed for A-2001 on 2026-11-20 (morning)", "event"),
            ("visit_V-3002", "V-3002 booked for A-2004 on 2026-12-10 (afternoon)", "event")]
QUERIES = [("book a visit at my usual time", "preferred_window"), ("how will you let me know", "contact_channel"),
           ("can the technician speak my language", "preferred_language"),
           ("how does the technician get into the building", "building_access"),
           ("anything the technician should know about animals", "pet_at_home"),
           ("was my washer repaired before", "visit_V-3003"), ("when is my oven visit", "visit_V-3002"),
           ("text me when the technician is on the way", "contact_channel")]


def short_term(budget, llm, log):
    print("\n4(b) Short-term memory on session 1 (history tokens at the last turn, facts still visible)")
    print(f"{'strategy':<14}{'tokens':>8}{'LLM calls':>11}  forgotten")
    strategies = [SlidingWindow(k=4), SlidingWindow(k=6), SlidingWindow(k=8), RollingSummary(llm)]
    for strat in strategies:
        name = f"window k={strat.k}" if strat.name == "window" else "rolling summary"
        state, calls, msgs = ConversationState(customer_id="C-1001", session_id="X"), 0, []
        for user, reply in SESSION:
            before = state.summary
            msgs = strat.build(state)
            calls += state.summary != before
            state.add_turn(user, reply)
        msgs = strat.build(state)
        text = " ".join(m["content"] for m in msgs).lower()
        tokens = budget.total(msgs)
        forgotten = [f for f, needle in FACTS.items() if needle not in text]
        log.log("memory", op="short_term", strategy=name, tokens=tokens, llm_calls=calls, forgotten=forgotten)
        print(f"{name:<14}{tokens:>8}{calls:>11}  {', '.join(forgotten) or '-'}")


def long_term(llm, log):
    print("\n4(c) Long-term retrieval: is the right memory ranked first / in the top 3?")
    print(f"{'retriever':<12}{'recall@1':>10}{'recall@3':>10}{'ms/query':>10}")
    for retriever in ("keyword", "embedding"):
        if retriever == "embedding" and llm is None:
            print("embedding     not run (needs --model on the GPU node for sentence-transformers)")
            continue
        repo = S.fresh_repo()
        mem = LongTermMemory(repo, llm, retriever=retriever, now_fn=lambda: TODAY)
        for key, value, category in MEMORIES:
            mem.upsert("C-1003", key, value, category, consent=True) if category != "event" else \
                mem.remember_event("C-1003", key, value)
        mem.retrieve("C-1003", "warm up", k=1, token_cap=1000)   # load the model and embed memories before timing
        hit1 = hit3 = 0
        t0 = time.perf_counter()
        for query, gold in QUERIES:
            keys = [m["key"] for m in mem.retrieve("C-1003", query, k=3, token_cap=1000)]
            hit1 += keys[:1] == [gold]
            hit3 += gold in keys
        ms = (time.perf_counter() - t0) * 1000 / len(QUERIES)
        log.log("memory", op="retrieve_eval", retriever=retriever, recall_at_1=hit1 / len(QUERIES),
                recall_at_3=hit3 / len(QUERIES), ms_per_query=round(ms, 1), queries=len(QUERIES))
        print(f"{retriever:<12}{hit1 / len(QUERIES):>10.2f}{hit3 / len(QUERIES):>10.2f}{ms:>10.1f}")


def budget_compare(count_fn, log):
    print("\n4(e)/6 Token budget over a 40-turn session (3,000 incl. 400 reply reserve)")
    print(f"{'strategy':<17}{'max prompt':>11}{'turns cut':>10}{'essentials kept':>17}")
    turn_text = "Customer: can you check the warranty and the next free slot for my washer A-2001? " * 3
    memory = [{"key": "preferred_window", "value": "morning", "score": 0.9}]
    system = open(os.path.join(os.path.dirname(config.__file__), "prompts", "system_v1.md"), encoding="utf-8").read()
    for strategy in ("none (no cap)", "priority", "truncate_oldest"):
        bm = BudgetManager(10**6 if strategy.startswith("none") else 3000, 400,
                           "priority" if strategy.startswith("none") else strategy, count_fn=count_fn)
        history, biggest, cut_turns, kept = [], 0, 0, 0
        for turn in range(40):
            parts = {"system": system, "tools": [], "state": "stage=COLLECTING; known_details={\"appliance_id\": "
                     "\"A-2001\"}", "memory": memory, "history": history, "scratchpad": [], "user": turn_text}
            msgs, report = bm.build_prompt(parts)
            joined = " ".join(m["content"] for m in msgs)
            kept += all(x in joined for x in ("ServiceMate", "Conversation state", "preferred_window", turn_text))
            biggest, cut_turns = max(biggest, report.total_prompt_tokens), cut_turns + bool(report.cuts)
            log.log("budget", limit=report.limit, reply_reserve=report.reply_reserve, case_id="M3-BUDGET",
                    total_prompt_tokens=report.total_prompt_tokens, cuts=report.cuts, strategy=strategy, turn=turn + 1)
            history = history + [{"role": "user", "content": turn_text}, {"role": "assistant", "content": "Sure."}]
        print(f"{strategy:<17}{biggest:>11}{cut_turns:>10}{kept / 40:>16.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="any key from servicemate/config.py MODELS, e.g. qwen3b | qwen7b | llama3b (needs the GPU node)")
    args = ap.parse_args()
    log = Telemetry(f"m3_{uuid.uuid4().hex[:8]}", config.LOG_DIR)
    llm = None
    if args.model:
        from servicemate.llm.client import LLMClient
        llm = LLMClient(args.model, log)
    budget = BudgetManager(model_key=args.model) if args.model else BudgetManager(count_fn=lambda t: len(t) // 4 + 1)
    log.log("run_start", config={"experiment": "m3", "model": args.model, "today": TODAY.isoformat()})
    short_term(budget, llm, log)
    long_term(llm, log)
    budget_compare(budget.count_fn, log)
    print(f"\nLog: {log.path}")


if __name__ == "__main__":
    main()
