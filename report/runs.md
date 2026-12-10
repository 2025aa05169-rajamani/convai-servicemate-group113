# Experiment runs

Every number in the report comes from one of the logs below (`logs/run_<run_id>.jsonl`, committed unedited).
A bad run is not deleted or edited: it stays here, marked, with the reason.

## Setup (all GPU runs)

| | |
|---|---|
| Hardware | Google Colab, NVIDIA Tesla T4 (15 GB), batch size 1 |
| Weights | float16 (the T4 has no bfloat16), Hugging Face `transformers` |
| Test plan | `eval/test_cases.yaml` v1 (36 cases), seed data v1, `DEFAULT_TODAY` 2026-12-05 10:00 |
| Sampling | temperature 0 for parse, agent and judge calls; judge sample seed 1234 |
| Code | commit `868ab50` for runs 1-8, 10-11 and the judge runs; `800a15c` (PR #49 merged) for run 9 |
| Default flags | ReAct, improvements on (prompt v3, verifier, 3000-token budget), keyword memory, window short-term memory, each returning-customer session in its own process |

## Eval runs (10 Dec 2026)

| # | run_id | Model, variant, flags | Cases | Result | Used for | Status |
|---|---|---|---|---|---|---|
| 1 | `eval_qwen3b_react_20261210_094313` | Qwen2.5-3B, ReAct, cache on but empty (0/96 hits) | 36 | 36/36 | 5(a) model table, 5(b) "before", 3(c), 6, 7(a) judged run, human labels | valid |
| 2 | `eval_qwen3b_react_20261210_100703` | as run 1, cache filled by run 1 (95/96 hits) | 36 | 36/36 | 5(b) "after" (response cache), 5(c) | valid |
| 3 | `eval_qwen3b_react_20261210_101515` | `--no-improvements` (prompt v1, verifier logs only, no token budget) | 36 | 31/36 | 6 verifier on/off, original vs constrained | valid |
| 4 | `eval_qwen3b_baseline_20261210_103636` | plan-then-execute baseline | 14 (MS, MA, FI) | 2/14 | 3(c) ReAct vs baseline, 6 (5 false claims blocked) | valid |
| 5 | `eval_qwen3b_baseline_20261210_104725` | baseline, `--no-improvements` | 5 (MS-04, FI-02..04, MA-02) | 0/5 | 6: false "booked/cancelled" replies reaching the customer with the verifier off | valid |
| 6 | `eval_llama3b_react_20261210_105106` | Llama-3.2-3B | 36 | 0/36 | - | **invalid**: model download refused (gated repo, HTTP 403); no call reached the model |
| 7 | `eval_phi35mini_react_20261210_105831` | Phi-3.5-mini (3.8B) | 36 | 21/36 | - | **superseded by run 8**: FI-03 and RC-01..08 crashed when their own process loaded a second 8 GB copy of the model on the T4 (fixed in PR #49) |
| 8 | `eval_phi35mini_react_20261210_112851` | Phi-3.5-mini, `--isolation inprocess` | 36 | 28/36 | 5(a) second model | valid |
| 9 | `eval_qwen3b_react_20261210_132209` | as run 1, `--no-cache`, on `800a15c` | 36 | 36/36 | final system on the final code; replies identical to run 1 in all 53 turns | valid |
| 10 | `eval_llama3b_react_20261210_140934` | Llama-3.2-3B, `--isolation inprocess` | 36 | 0/36 | - | **invalid**: HTTP 401, the eval process had no Hugging Face token (the token was only visible to the notebook); no call reached the model |
| 11 | `eval_llama3b_react_20261210_141255` | Llama-3.2-3B, `--isolation inprocess` | 36 | 23/36 | 5(a) third model | valid |

## Earlier run cited in the report

| run_id | Model, flags | Code | Result | Used for |
|---|---|---|---|---|
| `eval_qwen3b_react_20261210_073349` | Qwen2.5-3B, ReAct, defaults | `cab6d7a` (before PR #48) | 36/36, but MD-05 and RC-02 replies wrong in ways the checks missed | 7(b) failures 1 and 2 (before the fix) |

## Judge and human-agreement runs

| run_id | What | Result | Used for |
|---|---|---|---|
| `judge_phi35mini_20261210_115342` | Phi-3.5-mini judges 30 replies of run 1 (stratified, seed 1234) | 30/30 valid, overall 4.62 | 7(a) |
| `judge_qwen3b_20261210_120305` | Qwen2.5-3B judges the same 30 sample turns of run 8 | 30/30 valid, overall 3.51 | 7(a), judge bias (22 of the 30 replies are word-for-word the same as run 1's) |
| `judge_llama3b_20261210_142841` | Llama-3.2-3B judges the same 30 replies of run 1 | 29/30 valid (RC-04: no usable JSON after 2 tries), overall 4.31 | 7(a), second judge on the same replies |
| `judge_qwen3b_20261210_143628` | Qwen2.5-3B judges the same 30 sample turns of run 11 | 30/30 valid, overall 3.25 | 7(a); the 14 replies identical to run 8's got identical scores |
| `judge_agreement_ec64fa` | 10 human labels (`eval/human_labels.csv`) vs the Phi judge | agreement on score >= 4: 9/10 overall, MAE 0.40 | 7(a) |
| `judge_agreement_4830ac` | the same 10 human labels vs the Llama judge | agreement on score >= 4: 8/10 overall, MAE 0.64 | 7(a) |

## Files not in git

`logs/eval/<run_id>/` (per-case databases, worker specs, `results.json` with the reply text, `judge_*.json`) is
git-ignored by design: the main log keeps no raw replies. Those files are kept outside the repo and are needed only
to rerun the judge or the agreement step.

## Checks on these logs

- Personal data: no seed customer name or name part, phone number, email address or customer ID appears in any
  `logs/run_*.jsonl` (checked against `servicemate/db/seed.py` on 10 Dec 2026).
- Each log's `run_start` records the commit, GPU, dtype and full option set; each `llm_call` records tokens,
  latency and whether it came from the cache.
