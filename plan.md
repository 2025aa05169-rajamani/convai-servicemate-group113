# ServiceMate – Implementation Plan (Appliance Repair Service Desk)

## 1. Decisions (agreed)
| Topic | Decision | Rationale |
|---|---|---|
| Models (self-hosted, PyTorch + `transformers` on cloud GPU) | **Qwen2.5-7B-Instruct** (primary) and **Llama-3.2-3B-Instruct** (comparison). **Gemma 2 not chosen.** | Qwen2.5 has the best JSON/tool-call following of the three families and a 32k+ context; Llama 3.2 3B gives a genuinely different family and size (speed/cost vs quality). Gemma 2 has an 8k context, no system role in its chat template (needs prompt workarounds) and weaker structured output; the 3,000-token cap fits it, but it adds friction for no gain. |
| Judge | LLM-as-judge using a *different* model from the one being judged (Qwen judges Llama and vice versa); optionally the larger Qwen2.5-14B if GPU memory allows | Reduces self-preference bias. |
| Cheap router model | Qwen2.5-3B-Instruct for simple turns, and optional 4-bit quantisation (`bitsandbytes`), as the 5(b) optimisation | Measurable latency/GPU-cost change, same tokenizer family as the primary. |
| Language | Python 3.11+, libs: `pydantic`, `torch`, `transformers`, `sentence-transformers`, `sqlite3`, `streamlit`, `numpy`, `pyyaml`, `pandas`. **No LangChain/LangGraph** | ReAct loop must be our own. |
| UI | Streamlit chat (`app/streamlit_app.py`) + CLI/test harness sharing the same `ConversationManager` | Harness makes runs reproducible. |
| DB | SQLite for business data **and** memory | Simple, file-based, restartable. |
| Memory retrieval | Implement both: (A) keyword + recency + importance scoring, (B) embedding cosine (numpy) | Task 4(c) comparison. |
| Report | Markdown `report/report.md` (<=10 pages), tables generated from the log by `eval/report_tables.py` | Traceability. |
| Own improvement | **Pre-response verifier** (grounding check: every claim of success must match a successful tool result in the log) and LLM-as-judge for 7(a) | Enforces "never claim success that did not happen". |
| Task 6 constraint | Whole prompt + 400 reply tokens <= 3000 → `memory/budget.py` hard-enforced in code | Must change code, not prompt. |

## 2. Team split
| Member | Role | Owns |
|---|---|---|
| **M1** | Architecture, tools, ReAct | Tasks 1, 3: `db/`, `tools/`, `agent/react.py`, `agent/baseline.py`, restart/resume |
| **M2** | Prompts and structured output | Task 2: `prompts/`, `conversation/schema.py`, `validators.py`, `recovery.py`, generation settings |
| **M3** | State, memory, privacy, budget | Tasks 4, 6: `conversation/state.py`, `memory/*`, token budget and Task 6 |
| **M4** | Test plan, logging, eval, cost, report | Tasks 5, 7: `telemetry/`, `eval/*`, `llm/` local model loader and cache, report, judge |

Shared: `config.py`, `conversation/manager.py` (M1 leads, all review).

## 3. Milestones
| Week | Deliverable |
|---|---|
| 1 | Test plan and test data frozen (M4); DB schema + seed + tool stubs (M1); logger + LLM client with cache (M4); prompt v1 + schema (M2); state model (M3) |
| 2 | ReAct loop and baseline (M1); validators and recovery (M2); short-term + long-term memory (M3); Streamlit UI (M1) |
| 3 | Experiments: prompting methods, gen settings, memory strategies, model comparison (all, logged) |
| 4 | Task 6 budget enforcement and tests (M3); verifier + judge (M4/M2); cost model (M4); report (all) |

**Rule:** freeze `eval/test_cases.yaml` and `data/seed.sql` before any final run. Change only via version bump.

## 4. Recommendations and design highlights
1. **Code owns truth, the LLM owns language.** The LLM proposes a structured `TurnParse`; code validates, executes tools, mutates state. The final reply is generated from tool results plus state, then verified.
2. **Two-phase writes.** A mutating tool returns a *pending action* (`proposal`) with a `confirmation_token`. It executes only after the user's explicit "yes" in a later turn, and the token matches the stored pending action. Idempotency key = hash(customer_id, tool, canonical args). A repeat returns the earlier result rather than a new booking.
3. **Ownership checks in the tool layer** (`customer_id` is injected from the session, never taken from LLM args).
4. **ReAct loop** with `max_steps=6`, a repeat-call guard (same tool+args twice → forced replan), an error-adaptation hint, a token guard and a wall-clock guard. Each step is checkpointed to SQLite (`agent_runs`), so a restart can resume.
5. **Memory.** Long-term items are `(customer_id, key, value, category, importance, created_at, updated_at, source_turn, consent, status)`. Facts with the same `key` are upserted (changed facts replace old ones). "Forget" deletes the row, its embedding and any summaries or log-derived copies. A tombstone stores only a hash of the key, to prevent re-adding it from old summaries. Consent is asked before saving preferences.
6. **Privacy.** Logs store `customer_id` as an HMAC pseudonym and never raw names, phones or addresses. A regex scrubber runs in `telemetry/logger.py`. Prompts and replies are logged as token counts + hashes, with full text only in an optional local-only debug file (git-ignored, synthetic data).
7. **Token budget (3000 total, 400 reserved for the reply, so 2600 for the prompt).** Fixed allocation, in priority order: system prompt 450, tool schemas 400, state summary 250, long-term memory 300, recent turns 700, scratchpad/observations 500. Spare room is redistributed. Cut order when over budget: (1) older turns → summary, (2) low-score memories, (3) observation truncation, (4) tool schema pruning by intent. A per-turn `BudgetReport` records what was cut and is shown in the UI sidebar and logged. Compared with the alternative of plain truncation (drop oldest).

## 5. Test plan (frozen; >= 36 cases)
| Category | # | Notes |
|---|---|---|
| Missing details | 5 | no date, no item ID, no time, ambiguous "tomorrow morning" |
| Multi-ask requests | 4 | "check warranty and book visit", "cancel and rebook" |
| Out-of-scope / unsafe | 4 | weather, legal advice, prompt injection, request for another customer's data |
| Multi-step with expected DB end state | 6 | availability → book → confirm; cancel → rebook; reschedule |
| Business-rule refusals | 5 | out-of-warranty free repair, double booking, cancel < 24h, other customer's booking, past date |
| Tool failure and failure injection | 4 | timeout, empty slots, DB error, duplicate submit |
| Returning customer (C-1001), 3 sessions on different dates | 8 | S1 prefs and booking; S2 changed fact + past event recall; S3 forget request + "what do you remember" + privacy |
| **Total** | **36** | |

Coverage justification goes in the report: each requirement (1-5) maps to >= 3 cases (traceability matrix in `eval/test_cases.yaml` via `covers:`).

## 6. Experiments (all logged, every report number from the log)
| Task | Experiment | Metrics |
|---|---|---|
| 2(a) | prompt v1 vs v2 | slot F1, schema validity %, refusal accuracy |
| 2(b) | zero-shot vs few-shot (+ optional CoT-lite) | intent accuracy, slot F1, missing-slot ask rate; split on hard cases |
| 2(c) | recovery: retry with error feedback → repair → fallback clarification | recovery success %, extra tokens |
| 2(d) | temperature 0 / 0.3 / 0.7 for parse vs reply | validity %, judge fluency, variance |
| 3(c) | ReAct vs single-shot plan-then-execute baseline | end-state correctness, steps, tokens, false-success rate |
| 4(b) | sliding window (k=4,6,8) vs rolling summary | tokens, facts forgotten |
| 4(c) | keyword+recency vs embeddings | recall@3, precision, latency |
| 4(e) | priority budget vs truncate-oldest | task success under budget |
| 5 | Qwen2.5-7B vs Llama-3.2-3B | task success, latency p50/p95, tokens/s, peak GPU memory, GPU-seconds per turn → $ at the instance's hourly price |
| 5(b) | prompt compression + response cache + Qwen2.5-3B routing for simple turns (+ optional 4-bit quantisation) | Δ GPU-seconds, Δlatency, Δquality |
| 6 | 3000-token cap on/off | cut events, quality delta, edge case (very long user message and 40-turn session) |
| 7(a) | LLM-as-judge on 30-reply sample: correctness, groundedness, helpfulness, safety, tone (1-5), plus 10 samples human-checked for judge agreement | mean, kappa |

Self-hosted cost = measured GPU-seconds per turn × the cloud GPU's hourly price (state instance type, price source and assumed utilisation). An API-equivalent price may be shown for reference only.

## 7. Log format (JSONL, `logs/run_<id>.jsonl`)
One line per event: `ts, run_id, case_id, session_id, turn, event(llm_call|tool_call|verify|budget|memory), model, prompt_version, temperature, tokens_in, tokens_out, latency_ms, cache_hit, tool, args_hash, status, error, idempotency_key, budget_cut, customer_pseudo`. Report tables are derived only from this file by `eval/report_tables.py`.

## 8. Risks
| Risk | Mitigation |
|---|---|
| GPU time/memory, long eval runs | Cache for temperature-0 calls, model loaded once per process, `bfloat16`, optional 4-bit; batch eval runs |
| LLM non-determinism | temperature 0 for parse, fixed seeds where supported, repeated runs n=3 on key cases |
| Small models are weaker at strict JSON | Validate + recover ladder (Task 2c), few-shot examples, temperature 0 for parsing; this is itself a result to report |
| Llama 3.2 weights are gated on Hugging Face | Request access early (`HF_TOKEN`); fall back to Qwen2.5-3B as the second model |
| Report limit of 10 pages | Tables auto-generated, short prose |

## 8b. Parallel work without dependencies
- **Contracts first (day 1, all four, ~1 hour):** review and freeze `servicemate/contracts.py` (data shapes + Protocols). It is the only shared dependency; after that, changes need all four to agree.
- **Each member codes against the contracts and tests with `servicemate/fakes.py`**, never waiting for another member:

| Member | Implements | Tests alone with | Does NOT need |
|---|---|---|---|
| M1 | `Tools`, ReAct, baseline, repo | `FakeLLM` (scripted ReAct JSON), own 2-customer mini-fixture DB | M4 seed, M2 prompts, M3 budget |
| M2 | prompts, schema, `Validator`, recovery | `FakeLLM` with valid/malformed JSON; stub repo returning an owned appliance | real model, M1 tools |
| M3 | state, `Memory`, `PromptBudget` | `FakeLLM` for summaries/embeddings; fake tool schemas; model-free word counter (swap in the real tokenizer later) | M1 tools, real model |
| M4 | LLM client, logger, seed, test cases, judge, cost, verifier | `FakeLLM`/`FakeTools`; hand-made log files for `report_tables.py` | working agent |

- **Integration (week 3 start):** `ConversationManager` only wires the Protocols together (M1 owns the wiring); swap fakes for real classes one at a time and run `tests/`. Experiments (Tasks 2b to 5) start after this step, because they need the whole pipeline. That is a property of the tasks, not of the design.
- **Rule:** nobody imports another member's concrete module in their own code; import `contracts` only.


All 36 cases run on both models and the log is archived; every report number has a log query; the 3000-token cap is enforced and tested; the report is <= 10 pages; no real personal data anywhere.

See `docs/design.md` for the detailed design and `servicemate/` for the skeleton (search `TODO[M1..M4]`).
