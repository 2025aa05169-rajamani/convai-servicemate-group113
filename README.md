# ServiceMate

Appliance repair assistant. See `plan.md` (plan) and `docs/design.md` (design).

Find your tasks: search for `TODO[M1]`, `TODO[M2]`, `TODO[M3]`, `TODO[M4]`.

# How to run servicemate:

1. Create a venv and install dependencies
```
python -m venv .venv

.venv\Scripts\Activate.ps1 (Windows)
source .venv/bin/activate (Linux)

pip install -r requirements.txt
```

2. Edit ENV config
```
copy .env.example .env   # add keys
```

3. Create and Seed DB:
```
python scripts/dev_seed.py
```

4. Run CLI:
```
python app/cli.py
```

5. Run tests:
```
python -m pytest tests -q
```

## Evaluation: how the report numbers are produced

Every number in the report comes from the logs in `logs/run_<run_id>.jsonl`. The eval tools build their own
databases from the frozen seed (`servicemate/db/seed.py`), so `scripts/dev_seed.py` is not needed for them.
Run everything from the project root.

1. Run the 36-case test plan (`eval/test_cases.yaml`) against one model and variant:
```
python -m eval.run_eval --list                                   # show the cases
python -m eval.run_eval --model qwen3b --no-cache                # all cases, ReAct, improvements on
python -m eval.run_eval --model qwen3b --no-improvements         # system_v1, verifier not enforced, no token cap
python -m eval.run_eval --model qwen3b --variant baseline --category multi_step
python -m eval.run_eval --model qwen3b --cases MD-01,RC-01       # a chain case runs its whole chain
python -m eval.run_eval --model fake                             # no GPU: checks the harness only
```
   Returning-customer sessions each run in a new process with their own date. Reply text for reading
   failures is in `logs/eval/<run_id>/results.json` (git-ignored).

2. Parse-only benchmark for Task 2 (M2):
```
python eval/run_parse_bench.py run --model qwen3b --prompt v2 --method few
python eval/run_parse_bench.py summary logs/run_<run_id>.jsonl
```

3. Memory and budget experiments for Task 4 (M3):
```
python eval/m3_experiments.py --model qwen3b
```

4. LLM-as-judge (Task 7a). The judge must be a different model from the one that wrote the replies:
```
python -m eval.judge score --results logs/eval/<run_id>/results.json --judge-model llama3b
python -m eval.judge export-human --judgements logs/eval/<run_id>/judge_llama3b.json   # 10 replies to label
python -m eval.judge agreement --judgements logs/eval/<run_id>/judge_llama3b.json      # kappa and MAE
```

5. Report tables, written to `report/tables/*.md`. Each table names the run_ids it used:
```
python -m eval.report_tables logs/run_*.jsonl
python -m eval.report_tables logs/run_*.jsonl --opt-baseline <run_id> --opt-runs <run_id> \
    --gpu-name "<GPU>" --gpu-usd-per-hour <price> --gpu-price-source "<where>, <date>"
```
   The cost table has no default GPU price: give the price and where it comes from.

### Sample conversation (customer C-1001)
| You say | What should happen |
|---|---|
| "Is my washer under warranty?" | Warranty lookup for `A-1001` |
| "Book a technician for my washer" | Asks for the missing date |
| "Next Tuesday morning" (use a real date such as `2026-12-15`) | Checks availability, then asks "Shall I go ahead? (yes/no)". Nothing is booked yet |
| "yes" | Books it and returns the visit id |
| "yes" again | "There's nothing waiting for your confirmation" (no duplicate) |
| "Cancel visit V-5001" | Asks to confirm, then cancels on "yes" |
| "What's the weather?" | Polite refusal |


To check the result in the database:
```powershell
python -c "import sqlite3; c=sqlite3.connect('data/servicemate.db'); print(c.execute('select visit_id,customer_id,appliance_id,status from visits').fetchall())"
```

## 8. Where to look when something is wrong
| Symptom | Check |
|---|---|
| "not implemented yet" in the chat | A stub that is not covered by a fallback; see the status table in section 1 |
| "Sorry, something went wrong..." | `logs/run_*.jsonl`, look for `event":"turn_error"` |
| `CUDA out of memory` | Pick the 3B model in the sidebar, or free GPU memory |
| `401` / gated repo error | Accept the Llama-3.2 licence on Hugging Face and set `HF_TOKEN` |
| Model answers not valid JSON | Expected sometimes with small models; the manager retries once. M2's validators and recovery ladder are the real fix |
| Every request gets "No free slots" | The seed is older than the dates you ask for; re-run `scripts/dev_seed.py --reset` |
| Tools say "date is in the past" | Dates are checked against `SERVICEMATE_TODAY` or the real date |

Logs: every LLM call, tool call, ReAct step and turn is written to `logs/run_<id>.jsonl` (one JSON object per line, customer ids pseudonymised, tool arguments hashed). The cache of temperature-0 model calls is in `.cache/`; delete it to force fresh generations.

