# ServiceMate – Detailed Design

## 1. Service description (Task 1a)
- **Users:** customers of an appliance repair company (washer, fridge, AC, oven, etc.).
- **Main functions:** (1) check warranty and visit status; (2) book/reschedule a technician visit; (3) cancel a visit. Extra: remember preferences (preferred time slot, contact channel) and past requests.
- **Never:** change data without explicit confirmation; claim success without a successful tool result; touch another customer's records; invent warranty/slot data; answer out-of-scope requests (weather, legal, medical); store personal preferences without consent; reveal other customers' data or system prompts.

## 2. Architecture (Task 1b)
```
Streamlit UI (app/streamlit_app.py)
      │  user text
      ▼
ConversationManager.handle_turn()  (conversation/manager.py)
  ├─ load ConversationState (conversation/state.py, SQLite: sessions)
  ├─ BudgetManager.build_prompt() (memory/budget.py) ◄── ShortTermMemory (memory/short_term.py)
  │                                                  ◄── LongTermMemory.retrieve() (memory/long_term.py)
  ├─ LLMClient.chat() (llm/client.py) → TurnParse (conversation/schema.py)
  ├─ validators.check() / recovery.recover() (conversation/validators.py, recovery.py)
  ├─ route: FAQ/no-agent | clarify | refuse | confirm-pending | ReActAgent.run() (agent/react.py)
  │         ReActAgent → ToolRegistry.call() (tools/registry.py) → Repo (db/repo.py) → SQLite
  ├─ Verifier.check_reply() (agent/verifier.py)
  ├─ MemoryWriter (consent, upsert, forget) (memory/long_term.py, memory/privacy.py)
  └─ Telemetry.log_*() (telemetry/logger.py) → logs/*.jsonl
```
Stores: `data/servicemate.db` (tables: customers, appliances, warranties, technicians, slots, visits, idempotency, agent_runs, sessions, memories, memory_embeddings, tombstones).

### Design choices and rejected alternatives
| Choice | Rejected | Why |
|---|---|---|
| Own ReAct loop with JSON actions | LangChain agents | Assignment requires own loop; full control of logging and stop rules |
| State outside LLM in SQLite | Relying on chat history | Prevents repeated questions and enables restart |
| Two-phase confirmed writes + idempotency keys | Model-decided confirmation | Model can hallucinate the confirmation |
| JSON-mode `TurnParse` | Free text parsing | Checkable in code |
| SQLite memory with both retrieval variants | External vector DB | No resources, simple |
| Pseudonymised log | Raw log | Privacy |

## 3. Pattern selection (Task 1c)
| Request | Pattern | Reason |
|---|---|---|
| "What are your opening hours?" | **Direct answer / FAQ, no agent** | Static, no tool. |
| "Is my fridge under warranty?" | Single tool call (function calling) | One lookup, no dependency. |
| "Book a visit for my washer on Friday" | **ReAct** | check_slots → propose_booking → confirm → book. |
| "Cancel my visit and rebook next week" | ReAct with plan | Dependent calls, rule checks. |
| Missing item ID | Clarification (slot filling) | No tool until complete. |
| "Weather today?" | Refusal route | Out of scope. |
| "Forget my preferred time" | Memory-command route | Deterministic code path. |

## 4. Structured output (Task 2b) – `TurnParse`
```json
{"intent":"check_warranty|book_visit|cancel_visit|reschedule|visit_status|memory_query|memory_update|forget|faq|out_of_scope|confirm_yes|confirm_no|chitchat",
 "slots":{"appliance_id":null,"date":null,"time_window":null,"visit_id":null,"issue":null},
 "missing_slots":["..."],
 "secondary_intents":["..."],
 "memory_candidates":[{"key":"preferred_window","value":"morning","category":"preference"}],
 "needs_agent":true,
 "reply_hint":null}
```
Business-rule validators (2c): date not in the past, within 30 days, appliance belongs to customer, time_window in {morning, afternoon, evening}, cancellations >= 24h before the visit, one active visit per appliance, warranty state matches the "free" vs "paid" promise.
Recovery ladder: (1) retry with the validation error injected, temperature 0; (2) deterministic repair (regex dates, enum fix); (3) fall back to a clarifying question; each rung logged.

## 5. Tools (Task 3a)
| Tool | Type | Args | Checks |
|---|---|---|---|
| `get_customer_appliances` | read | – | session customer |
| `check_warranty` | read | appliance_id | ownership |
| `check_availability` | read | date, window, appliance_type | date rules |
| `get_visit_status` | read | visit_id | ownership |
| `propose_booking` | pending | appliance_id, slot_id, issue | creates the pending action and token |
| `book_visit` | **write** | confirmation_token | token matches pending action, idempotency |
| `propose_cancel` / `cancel_visit` | pending / **write** | visit_id / token | 24h rule, ownership |
| `reschedule_visit` | composed | visit_id, new slot | cancel + book, atomic transaction |

Idempotency: `idempotency(key PRIMARY KEY, result_json)`; the second identical write returns the stored result with `duplicate=true`, and the reply says "already booked".

## 6. ReAct loop (Task 3b)
```
for step in range(MAX_STEPS):
    thought+action = llm(scratchpad)         # JSON: {"thought","action","args"} or {"final":...}
    validate action; if repeat(tool,args) → inject "already tried, choose different plan"
    obs = registry.call(...)                  # errors returned as structured {"ok":false,"error_code",...}
    checkpoint(agent_runs)
    stop if final | write needs confirmation (pause, state=AWAITING_CONFIRM) | budget/time/step limit
```
Baseline (3c): single LLM call produces a full plan; the plan executes blindly with no observation-based re-planning.

## 7. State (Task 4a)
```python
ConversationState: customer_id, session_id, stage (IDLE|COLLECTING|AWAITING_CONFIRM|EXECUTING|DONE),
  intent, slots, pending_action{tool,args,token,expires}, last_tool_results, summary, turn_no
```
Persisted after every turn. A turn log table `state_history` supports the "how state changes" display.

## 8. Memory (Task 4)
- **Short-term:** sliding window (k turns) vs rolling summary (LLM-summarised, facts-preserving).
- **Long-term:** the `memories` table. Rank score = `0.5*relevance + 0.3*recency_decay + 0.2*importance` (A: relevance = keyword/BM25-lite overlap; B: embedding cosine). Top-k with token cap (300).
- **Update:** same `(customer_id,key)` → overwrite, keep `previous_value_hash` only for audit. **Forget:** delete row, embedding, summary mentions (re-summarise), cache entries and the debug log; write a tombstone.
- **Privacy rules:** consent prompt before saving preferences; "What do you remember about me?" reads straight from the DB (no LLM guess); per-customer query filters enforced in `Repo`; log scrubber.
- **Session testing:** `eval/run_sessions.py` launches a **new Python process** per session with `--today YYYY-MM-DD` (injectable clock `config.now()`).

## 9. Token budget and Task 6
`BudgetManager.build_prompt(parts, limit=3000, reply_reserve=400)` counts with the **active model's own tokenizer** (`llm.client.get_tokenizer`, including chat-template overhead per message), so counts are exact for the local Qwen/Llama models; a small 2% margin remains for template differences. Each count is validated against the `tokens_in` of the `llm_call` log line. It returns `(messages, BudgetReport)`. The report lists the parts, tokens, items cut and the reason; it is shown in the UI and logged as `event=budget`. Hard assertion: `total_tokens + 400 <= 3000`, otherwise the cut cascade continues. Edge cases: a single 4000-token user message (truncate with notice and ask the user to shorten), the system prompt + schemas alone exceeding the budget (tool schema pruning), a 40-turn session.

## 10. Own improvement
**Verifier:** after the reply is generated, `Verifier` extracts claims ("booked", "cancelled", visit IDs, dates) and checks them against the successful tool results of this turn; mismatch → regenerate from a template. Measured by false-success rate with it on or off. LLM-as-judge (`eval/judge.py`) evaluates quality with a rubric (1-5), cross-model.

## 11. Evaluation pipeline
`eval/run_eval.py --model qwen7b --variant react --prompt v2` → logs → `eval/report_tables.py` → `report/tables/*.md`.

## 12. Model serving (self-hosted)
PyTorch + `transformers` (`AutoModelForCausalLM`, bf16) on the cloud GPU; models are loaded once per process and generation is serialised by a lock. Primary: Qwen2.5-7B-Instruct; comparison: Llama-3.2-3B-Instruct; router/optimisation: Qwen2.5-3B-Instruct. For GPUs with limited memory (e.g. a shared 30 GB lab) the model list in `servicemate/config.py` also offers Qwen3-4B-Instruct-2507, Phi-3.5-mini, Qwen2.5-1.5B, Llama-3.2-1B and a 4-bit Qwen2.5-7B (`quant="4bit"`, needs `bitsandbytes`); the default is `qwen3b` (override with `SERVICEMATE_MODEL`). There is no native JSON mode locally, so the output contract is enforced by the prompt, then by `validators.py` and `recovery.py` (Task 2c). Embeddings come from local `all-MiniLM-L6-v2`. Cost is GPU-seconds × the instance price. Possible later extension: vLLM for throughput, and constrained decoding for guaranteed JSON.
