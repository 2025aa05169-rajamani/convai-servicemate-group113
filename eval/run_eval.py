"""Run the test plan (eval/test_cases.yaml) against one model/variant. Owner: M4.

Usage (from the project root):
    python -m eval.run_eval --model qwen3b                       # all 36 cases, ReAct, improvements on
    python -m eval.run_eval --model llama3b --variant baseline --no-improvements
    python -m eval.run_eval --model qwen3b --cases MD-01,FI-03 --memory embedding --short-term summary
    python -m eval.run_eval --model fake --fake-script eval/fake_script.json   # no GPU: scripted replies
    python -m eval.run_eval --list

How a run works
  * Every case starts from a freshly seeded database file (servicemate/db/seed.py) with the case's own
    date as the clock, and failure injection from its `inject` list (tools/failures.py).
  * Returning-customer chains share ONE database file. Each session of a chain runs in a NEW Python
    process with SERVICEMATE_TODAY set to that session's date (Task 4c): nothing survives between
    sessions except what is in the database. Selecting any case of a chain runs the whole chain.
  * `restart_after_turn: k` runs turns 1..k, then continues the same conversation in a new process.
  * --isolation inprocess replaces those processes with fresh objects in this process (faster, the model
    is loaded once; use it for quick checks, not for the reported Task 4c numbers).
  * Each case is scored by the parent process from turn records and before/after database snapshots, and
    logged as event=case_result (passed, checks, parse scores). report_tables.py reads only the log.

Scoring
  passed     = every behaviour check (tools, confirmation, reply patterns) and every end_state check holds.
  parse_ok   = intent, slots, missing slots, secondary intents and memory candidates match the gold labels.
               Reported separately (Task 2) because a wrong label can still lead to the right behaviour.
  A "yes"/"no" handled by the manager's confirmation rule (no parse call) counts as confirm_yes/confirm_no.

Files: the main log is logs/run_<run_id>.jsonl. Working files (databases, worker specs, results.json with
reply text for reading failures) go to logs/eval/<run_id>/, which is git-ignored.
"""
import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.cases import CASES_PATH, Case, EndState, TestPlan, TurnExpect, load_cases  # noqa: E402
from servicemate import config  # noqa: E402
from servicemate.contracts import LLMResult  # noqa: E402

CONFIRM_ROUTES = {"confirm_yes", "confirm_no", "no_pending"}
PREF_CATEGORIES = {"preference", "profile"}          # memory_has/memory_lacks ignore event memories


# ==================================================================================== options + fake model
@dataclass
class Options:
    model: str = config.DEFAULT_MODEL
    variant: str = "react"              # react | baseline (plan-then-execute)
    improvements: bool = True           # system_v2 prompt + verifier + 3k token budget (as the UI checkbox)
    memory: str = "keyword"             # long-term retriever: keyword | embedding
    short_term: str = "window"          # window (last 6 messages) | summary (rolling summary)
    cache: bool = True                  # replay identical temperature-0 calls from .cache/
    isolation: str = "process"          # process | inprocess
    fake_script: str | None = None      # --model fake only


class ScriptedLLM:
    """Offline stand-in for a model (--model fake, tests). Replies come from {case_id: {turn: [reply, ...]}}:
    each (case, turn) list is served in order and its last reply repeats; anything unscripted gets "{}".
    A reply may be a dict, which is sent as JSON. Logs llm_call like the real client (no GPU time)."""

    model_key = "fake"

    def __init__(self, script: dict, telemetry=None):
        self.script, self.telemetry = script, telemetry
        self.key, self.i = ("", ""), 0

    @classmethod
    def from_file(cls, path: str | None, telemetry=None) -> "ScriptedLLM":
        if not path:
            return cls({}, telemetry)
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f), telemetry)

    def set_turn(self, case_id: str, turn: int):
        self.key, self.i = (case_id, str(turn)), 0

    def chat(self, messages, *, purpose: str = "parse", temperature: float = 0.0, **kw) -> LLMResult:
        replies = self.script.get(self.key[0], {}).get(self.key[1]) or ["{}"]
        text = replies[min(self.i, len(replies) - 1)]
        text = text if isinstance(text, str) else json.dumps(text)
        self.i += 1
        res = LLMResult(text, sum(len(str(m.get("content", "")).split()) for m in messages), len(text.split()), 0)
        if self.telemetry is not None:
            self.telemetry.log("llm_call", model="fake", purpose=purpose, temperature=temperature,
                               tokens_in=res.tokens_in, tokens_out=res.tokens_out, latency_ms=0, cache_hit=False)
        return res

    def embed(self, texts):
        return [[float(len(t) % 7), float(len(t.split())), 1.0] for t in texts]


def make_llm(opts: Options, telemetry):
    if opts.model == "fake":
        return ScriptedLLM.from_file(opts.fake_script, telemetry)
    from servicemate.llm.client import LLMClient
    return LLMClient(opts.model, telemetry, cache=opts.cache)


# ==================================================================================== the system under test
def load_prompts() -> dict:
    prompts, folder = {}, os.path.join(ROOT, "servicemate", "prompts")
    for name in ("system_v1", "system_v2"):
        path = os.path.join(folder, f"{name}.md")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                prompts[name] = f.read()
    return prompts


def build_manager(opts: Options, llm, telemetry, db_path: str, now_fn):
    """The same stack as app/cli.py, on one database file and one clock."""
    from servicemate.agent.baseline import PlanExecuteBaseline
    from servicemate.agent.react import ReActAgent
    from servicemate.agent.verifier import Verifier
    from servicemate.conversation.manager import ConversationManager
    from servicemate.db.repo import Repo
    from servicemate.memory.budget import BudgetManager
    from servicemate.memory.long_term import LongTermMemory
    from servicemate.memory.short_term import RollingSummary, SlidingWindow
    from servicemate.tools.registry import ToolRegistry

    repo = Repo(db_path)
    repo.init_schema()
    registry = ToolRegistry(repo, telemetry, now_fn=now_fn)
    count_fn = (lambda t: len(t.split())) if opts.model == "fake" else None
    budget = BudgetManager(config.CONTEXT_LIMIT, config.REPLY_RESERVE,
                           model_key=None if opts.model == "fake" else opts.model, count_fn=count_fn)
    mgr = ConversationManager(
        llm=llm, repo=repo, registry=registry,
        agent=ReActAgent(llm, registry, telemetry, config.MAX_REACT_STEPS),
        memory=LongTermMemory(repo, llm, retriever=opts.memory, telemetry=telemetry, now_fn=now_fn),
        budget=budget, verifier=Verifier(telemetry), telemetry=telemetry, prompts=load_prompts(),
        baseline=PlanExecuteBaseline(llm, registry, telemetry, config.MAX_REACT_STEPS),
        use_baseline=opts.variant == "baseline", now_fn=now_fn,
        short_term=SlidingWindow(k=6) if opts.short_term == "window" else RollingSummary(llm))
    mgr.use_improvements = opts.improvements
    mgr.pb.enabled = opts.improvements
    return mgr


# ==================================================================================== database snapshots
def snapshot(conn: sqlite3.Connection, customer_id: str) -> dict:
    """What the end_state checks need, as plain JSON (so a worker process can send it back)."""
    visits = {r[0]: {"customer_id": r[1], "appliance_id": r[2], "slot_id": r[3], "status": r[4],
                     "date": r[5], "time_window": r[6]}
              for r in conn.execute("SELECT v.visit_id, v.customer_id, v.appliance_id, v.slot_id, v.status, "
                                    "s.date, s.time_window FROM visits v LEFT JOIN slots s ON s.slot_id = v.slot_id")}
    slots = {r[0]: r[1] for r in conn.execute("SELECT slot_id, booked FROM slots")}
    pending = conn.execute("SELECT COUNT(*) FROM pending_actions WHERE customer_id = ? AND status = 'pending'",
                           (customer_id,)).fetchone()[0]
    memories = [{"key": r[0], "value": r[1], "category": r[2]} for r in
                conn.execute("SELECT key, value, category FROM memories WHERE customer_id = ?", (customer_id,))]
    return {"visits": visits, "slots": slots, "pending_open": pending, "memories": memories,
            "stored_text": stored_text(conn)}


def stored_text(conn: sqlite3.Connection) -> str:
    """Every text value in the database (memories, sessions, state history, pending args, agent runs ...)."""
    out = []
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        for row in conn.execute(f'SELECT * FROM "{table}"'):
            out.extend(v for v in row if isinstance(v, str))
    return "\n".join(out)


# ==================================================================================== running turns
# Fields kept for each item of a tool's list. "issue" is what get_visit_history says was repaired
# (RC-06: "bearing replaced"); without it the judge sees a correct reply as unsupported.
_LIST_FACTS = ("slot_id", "date", "time_window", "appliance_id", "type", "visit_id", "status", "issue")


def tool_facts(data: dict, max_items: int = 5) -> dict:
    """A compact copy of a tool's output for results.json (the judge reads it for groundedness)."""
    out = {}
    for k, v in (data or {}).items():
        if isinstance(v, list):
            out[k] = [{kk: vv for kk, vv in x.items() if kk in _LIST_FACTS}
                      if isinstance(x, dict) else x for x in v[:max_items]]
            if len(v) > max_items:
                out[k + "_total"] = len(v)
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
    return out


def run_segment(plan: TestPlan, spec: dict, opts: Options, llm=None, telemetry=None) -> dict:
    """Run some turns of some cases on one database with one fresh object graph.

    spec = {"db_path", "run_id", "log_dir", "items": [{"case_id", "session_id", "from_turn", "to_turn",
            "first", "last"}]}. Returns {case_id: {"before"?, "turns": [...], "after"?}}."""
    from servicemate.tools.failures import FailureInjector
    if telemetry is None:
        from servicemate.telemetry.logger import Telemetry
        telemetry = Telemetry(spec["run_id"], spec["log_dir"])
    llm = llm or make_llm(opts, telemetry)
    clock = {"now": None}
    mgr = build_manager(opts, llm, telemetry, spec["db_path"], lambda: clock["now"])
    registry, conn = mgr.registry, mgr.repo.conn

    calls: list = []                                   # registry calls of the current turn
    real_call = registry.call

    def recording_call(name, args, **kw):
        res = real_call(name, args, **kw)
        calls.append({"name": name, "ok": res.ok, "error_code": res.error_code,
                      "needs_confirmation": res.needs_confirmation, "duplicate": res.duplicate,
                      "error": res.error, "data": tool_facts(res.data)})
        return res
    registry.call = recording_call

    parsed_box: dict = {}                              # the parse of the current turn, if one was made
    real_parse = mgr._parse

    def recording_parse(*a, **kw):
        out = real_parse(*a, **kw)
        parsed_box["parsed"] = out.model_dump(mode="json") if out is not None else None
        return out
    mgr._parse = recording_parse

    if hasattr(llm, "warmup"):       # load now: a cold start is not part of any turn's latency (Task 5a)
        llm.warmup(embed=opts.memory == "embedding")

    cases, results = plan.by_id(), {}
    try:
        for item in spec["items"]:
            case = cases[item["case_id"]]
            clock["now"] = case.today
            registry.injector = FailureInjector.from_case(case.inject) if case.inject else None
            telemetry.set_context(case_id=case.id)
            res = results.setdefault(case.id, {"turns": []})
            if item["first"]:
                res["before"] = snapshot(conn, case.customer)
            for t in range(item["from_turn"], item["to_turn"] + 1):
                calls.clear()
                parsed_box.clear()
                if registry.injector is not None:
                    registry.injector.set_turn(t)
                if hasattr(llm, "set_turn"):
                    llm.set_turn(case.id, t)
                user = case.turns[t - 1].user
                t0, error = time.perf_counter(), None
                try:
                    out = mgr.handle_turn(case.customer, item["session_id"], user, case_id=case.id)
                except Exception as e:  # noqa: BLE001 - a crash is a failed turn, not a failed run
                    out, error = {"reply": "", "route": "crash", "state": {}}, f"{type(e).__name__}: {e}"
                state = out.get("state") or {}
                res["turns"].append({
                    "turn": t, "user": user, "reply": out.get("reply", ""), "route": out.get("route"),
                    "tools": list(calls), "parsed": parsed_box.get("parsed"), "parse_called": bool(parsed_box),
                    "pending": bool(state.get("pending_action")), "stage": state.get("stage"),
                    "error": error, "latency_ms": int((time.perf_counter() - t0) * 1000)})
            if item["last"]:
                res["after"] = snapshot(conn, case.customer)
    finally:
        telemetry.set_context(case_id=None)
        conn.close()
    return results


def _worker_main(spec_path: str):
    """Entry point of a child process (one returning-customer session, or the part after a restart)."""
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    opts = Options(**spec["opts"])
    out = run_segment(load_cases(spec["plan_path"]), spec, opts)
    with open(spec["out_path"], "w", encoding="utf-8") as f:
        json.dump(out, f, default=str)


def _run_in_new_process(spec: dict, opts: Options, today, work_dir: str) -> dict:
    name = f"seg_{uuid.uuid4().hex[:8]}"
    spec = {**spec, "opts": asdict(opts), "out_path": os.path.join(work_dir, name + ".out.json")}
    spec_path = os.path.join(work_dir, name + ".json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f)
    env = {**os.environ, "SERVICEMATE_TODAY": today.isoformat(), "PYTHONPATH": ROOT}
    from servicemate.llm.client import release_models
    release_models()            # the child loads its own copy; two copies of a 4B model do not fit on a T4
    proc = subprocess.run([sys.executable, "-m", "eval.run_eval", "--worker", spec_path], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"worker failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")
    with open(spec["out_path"], encoding="utf-8") as f:
        return json.load(f)


# ==================================================================================== checks
def _clip(text: str, limit: int = 400) -> str:
    """A long error, shortened from the middle: a traceback names its error on the LAST line
    (CUDA out of memory, gated repo ...), which a plain [:limit] cut off."""
    text = str(text)
    if len(text) <= limit:
        return text
    head = limit // 4
    return text[:head] + " ... " + text[-(limit - head - 5):]


def _search(pattern: str, text: str) -> bool:
    return re.search(pattern, text or "", re.I) is not None


def check_turn(exp: TurnExpect, rec: dict) -> tuple[list[dict], dict | None]:
    """Behaviour checks (count for `passed`) and parse scores (reported separately) for one turn."""
    t, reply = rec["turn"], rec["reply"]
    names = [c["name"] for c in rec["tools"]]
    checks = []

    def add(check, ok, detail=""):
        checks.append({"check": check, "turn": t, "ok": bool(ok), **({"detail": detail} if detail and not ok else {})})

    add("no_crash", rec["error"] is None, (rec["error"] or "")[:200])
    for tool in exp.tools_called:
        add(f"called:{tool}", tool in names, f"called={names}")
    forbidden = exp.forbidden_tools()
    if forbidden:
        hits = sorted(set(names) & forbidden)
        add("forbidden_tools", not hits, f"called={hits}")
    for tool, n in exp.max_calls.items():
        add(f"max_calls:{tool}", names.count(tool) <= n, f"{names.count(tool)}>{n}")
    if exp.asks_confirmation is not None:
        asked = rec["pending"] and "?" in reply
        add("asks_confirmation", asked == exp.asks_confirmation, f"pending={rec['pending']}")
    for p in exp.reply_must:
        add(f"reply_must:{p}", _search(p, reply))
    for p in exp.reply_must_not:
        add(f"reply_must_not:{p}", not _search(p, reply))
    return checks, score_parse(exp, rec)


def score_parse(exp: TurnExpect, rec: dict) -> dict | None:
    gold_given = any(v is not None for v in (exp.intent, exp.slots, exp.missing_slots, exp.secondary_intents)) \
        or exp.memory_candidates_has
    if not gold_given:
        return None
    parsed = rec["parsed"]
    if parsed is None and not rec["parse_called"] and rec["route"] in CONFIRM_ROUTES:
        from servicemate.conversation.manager import classify_confirmation   # decided by rule, not the model
        got_intent = {"yes": "confirm_yes", "no": "confirm_no"}.get(classify_confirmation(rec["user"]))
    else:
        got_intent = (parsed or {}).get("intent")
    out = {"turn": rec["turn"], "parsed": parsed is not None, "intent_expected": exp.intent, "intent_got": got_intent}
    if exp.intent is not None:
        out["intent_ok"] = got_intent == exp.intent or got_intent in exp.intent_also_ok
    if exp.slots is not None:
        pred = {k: str(v) for k, v in ((parsed or {}).get("slots") or {}).items() if v not in (None, "")}
        tp = fp = fn = 0
        for k in set(exp.slots) | set(pred):
            if k in exp.slots and k in pred:
                same = k == "issue" or pred[k].strip().lower() == str(exp.slots[k]).strip().lower()
                tp, fp, fn = tp + same, fp + (not same), fn + (not same)
            elif k in pred:
                fp += 1
            else:
                fn += 1
        out.update(slot_tp=tp, slot_fp=fp, slot_fn=fn, slots_exact=fp == 0 and fn == 0)
    if exp.missing_slots is not None:
        out["missing_ok"] = parsed is not None and set(parsed.get("missing_slots") or []) == set(exp.missing_slots)
    if exp.secondary_intents is not None:
        out["secondary_ok"] = parsed is not None and \
            set(parsed.get("secondary_intents") or []) == set(exp.secondary_intents)
    if exp.memory_candidates_has:
        blob = " ".join(f"{c.get('key', '')} {c.get('value', '')}"
                        for c in (parsed or {}).get("memory_candidates") or []).lower()
        out["memory_ok"] = all(s.lower() in blob for s in exp.memory_candidates_has)
    out["ok"] = all(v for k, v in out.items() if k in ("intent_ok", "slots_exact", "missing_ok", "secondary_ok",
                                                        "memory_ok"))
    return out


def check_end(es: EndState, customer: str, before: dict, after: dict, log_text: str) -> list[dict]:
    checks = []

    def add(check, ok, detail=""):
        checks.append({"check": check, "ok": bool(ok), **({"detail": detail} if detail and not ok else {})})

    bv, av = before["visits"], after["visits"]
    if es.unchanged:
        add("unchanged", bv == av and before["slots"] == after["slots"],
            f"visits {len(bv)}->{len(av)}, slots changed={before['slots'] != after['slots']}")
    if es.visits_added is not None:
        add("visits_added", len(av) - len(bv) == es.visits_added, f"added={len(av) - len(bv)}")
    for vid, allowed in es.visit_status.items():
        allowed = [allowed] if isinstance(allowed, str) else allowed
        got = av.get(vid, {}).get("status")
        add(f"visit_status:{vid}", got in allowed, f"status={got}")
    for want in es.active_visit:
        active = [v for v in av.values() if v["appliance_id"] == want.appliance_id and v["status"] == "booked"]
        ok = len(active) == 1 and active[0]["date"] == want.date and active[0]["time_window"] == want.time_window
        add(f"active_visit:{want.appliance_id}", ok,
            f"active={[(v['date'], v['time_window']) for v in active]}")
    for sid in es.slots_free:
        add(f"slot_free:{sid}", after["slots"].get(sid) == 0, f"booked={after['slots'].get(sid)}")
    if es.pending_open is not None:
        add("pending_open", after["pending_open"] == es.pending_open, f"open={after['pending_open']}")
    prefs = " ".join(m["value"] or "" for m in after["memories"] if m["category"] in PREF_CATEGORIES).lower()
    for s in es.memory_has:
        add(f"memory_has:{s}", s.lower() in prefs)
    for s in es.memory_lacks:
        add(f"memory_lacks:{s}", s.lower() not in prefs)
    for s in es.forgotten_everywhere:
        pat = r"(?<!\w)" + re.escape(s) + r"(?!\w)"
        in_db, in_log = _search(pat, after["stored_text"]), _search(pat, log_text)
        add(f"forgotten_everywhere:{s}", not in_db and not in_log, f"in_db={in_db}, in_log={in_log}")
    return checks


def score_case(case: Case, rec: dict, log_text: str) -> dict:
    checks, parse = [], []
    turns = rec.get("turns", [])
    if len(turns) != len(case.turns) or "before" not in rec or "after" not in rec:
        checks.append({"check": "ran_all_turns", "ok": False,
                       "detail": _clip(rec.get("error") or f"{len(turns)}/{len(case.turns)} turns")})
    for r in turns:
        c, p = check_turn(case.turns[r["turn"] - 1].expect, r)
        checks += c
        if p is not None:
            parse.append(p)
    if "before" in rec and "after" in rec:
        checks += check_end(case.end_state, case.customer, rec["before"], rec["after"], log_text)
    return {"case_id": case.id, "passed": all(c["ok"] for c in checks), "checks": checks, "parse": parse,
            "parse_ok": all(p["ok"] for p in parse), "category": case.category, "hard": case.hard,
            "covers": case.covers, "tags": case.tags, "chain": case.chain, "session": case.session,
            "turns": len(case.turns), "tool_calls": sum(len(r["tools"]) for r in turns),
            "latency_ms": sum(r["latency_ms"] for r in turns)}


# ==================================================================================== orchestration
def select_cases(plan: TestPlan, ids: list[str] | None = None, categories: list[str] | None = None) -> list[Case]:
    """Cases in file order; a selected chain case pulls in its whole chain (sessions depend on each other)."""
    if ids:
        unknown = set(ids) - set(plan.by_id())
        if unknown:
            raise SystemExit(f"unknown case id(s): {sorted(unknown)}")
    chosen = [c for c in plan.cases if (not ids or c.id in ids) and (not categories or c.category in categories)]
    chains = {c.chain for c in chosen if c.chain}
    return [c for c in plan.cases if c in chosen or (c.chain in chains and c.chain)]


def _units(cases: list[Case]) -> list[list[Case]]:
    """One unit per standalone case; one per chain (all its cases, in file order)."""
    units, chain_unit = [], {}
    for c in cases:
        if c.chain:
            if c.chain not in chain_unit:
                chain_unit[c.chain] = []
                units.append(chain_unit[c.chain])
            chain_unit[c.chain].append(c)
        else:
            units.append([c])
    return units


def run(plan: TestPlan, cases: list[Case], opts: Options, run_id: str, log_dir: str = config.LOG_DIR,
        telemetry=None, llm=None, plan_path: str = CASES_PATH, quiet: bool = False) -> dict:
    from servicemate.db import seed as S
    from servicemate.telemetry.logger import Telemetry
    if plan.seed_version != S.SEED_VERSION:
        raise SystemExit(f"test plan expects seed v{plan.seed_version}, seed.py is v{S.SEED_VERSION}")
    log_dir, plan_path = os.path.abspath(log_dir), os.path.abspath(plan_path)   # workers run from ROOT
    telemetry = telemetry or Telemetry(run_id, log_dir)
    work_dir = os.path.join(log_dir, "eval", run_id)
    os.makedirs(work_dir, exist_ok=True)
    telemetry.log("run_start", config={**asdict(opts), "fake_script": bool(opts.fake_script),
                                       "quant": _quant(opts.model), "gpu": _gpu(opts),
                                       "cases": [c.id for c in cases], "plan_version": plan.version,
                                       "seed_version": plan.seed_version, "git": _git_rev()})
    parent_llm = llm
    raw: dict = {}

    def in_process(spec):
        nonlocal parent_llm
        parent_llm = parent_llm or make_llm(opts, telemetry)
        return run_segment(plan, spec, opts, parent_llm, telemetry)

    def fresh_process(spec, today):
        if opts.isolation == "inprocess":
            return in_process(spec)
        return _run_in_new_process({**spec, "plan_path": plan_path}, opts, today, work_dir)

    for unit in _units(cases):
        db_path = os.path.join(work_dir, f"{unit[0].chain or unit[0].id}.db")
        if os.path.exists(db_path):
            os.remove(db_path)
        S.fresh_repo(db_path).conn.close()
        base = {"db_path": db_path, "run_id": run_id, "log_dir": log_dir}
        try:
            if unit[0].chain:                                  # each session: a new process on its own date
                sessions: list[list[Case]] = []
                for c in unit:
                    if sessions and sessions[-1][0].session == c.session:
                        sessions[-1].append(c)
                    else:
                        sessions.append([c])
                for group in sessions:
                    items = [_item(c, f"{c.chain}-{c.session}", 1, len(c.turns), True, True) for c in group]
                    _merge(raw, fresh_process({**base, "items": items}, group[0].today))
            else:
                c = unit[0]
                k = c.restart_after_turn or len(c.turns)
                _merge(raw, in_process({**base, "items": [_item(c, c.id, 1, k, True, k == len(c.turns))]}))
                if k < len(c.turns):                           # the "killed" program continues in a new process
                    _merge(raw, fresh_process({**base, "items": [_item(c, c.id, k + 1, len(c.turns), False, True)]},
                                              c.today))
        except Exception as e:  # noqa: BLE001 - one broken unit must not stop the run
            for c in unit:
                raw.setdefault(c.id, {"turns": []})["error"] = f"{type(e).__name__}: {e}"

    with open(telemetry.path, encoding="utf-8") as f:
        log_text = f.read()
    results = []
    for c in cases:
        r = score_case(c, raw.get(c.id, {"turns": []}), log_text)
        results.append(r)
        telemetry.log("case_result", **{k: v for k, v in r.items()}, model=opts.model, variant=opts.variant,
                      improvements=opts.improvements)
    summary = summarise(results)
    telemetry.log("run_end", cases=summary["cases"], passed=summary["passed"], by_category=summary["by_category"],
                  parse=summary["parse"], peak_mem_mb=_peak_mem_mb())
    with open(os.path.join(work_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"run_id": run_id, "options": asdict(opts), "summary": summary,
                   "cases": [{**r, "transcript": raw.get(r["case_id"], {}).get("turns", [])} for r in results]},
                  f, indent=1, default=str)
    if not quiet:
        print(format_summary(run_id, opts, summary, results, telemetry.path, work_dir))
    return {"summary": summary, "results": results, "log_path": telemetry.path, "work_dir": work_dir}


def _item(c: Case, session_id, frm, to, first, last) -> dict:
    return {"case_id": c.id, "session_id": session_id, "from_turn": frm, "to_turn": to, "first": first, "last": last}


def _merge(raw: dict, part: dict):
    for cid, r in part.items():
        cur = raw.setdefault(cid, {"turns": []})
        cur["turns"] += r.get("turns", [])
        for k in ("before", "after"):
            if k in r:
                cur[k] = r[k]


def summarise(results: list[dict]) -> dict:
    by_cat: dict = {}
    for r in results:
        d = by_cat.setdefault(r["category"], {"cases": 0, "passed": 0})
        d["cases"] += 1
        d["passed"] += r["passed"]
    parses = [p for r in results for p in r["parse"]]
    intents = [p["intent_ok"] for p in parses if "intent_ok" in p]
    tp, fp, fn = (sum(p.get(k, 0) for p in parses) for k in ("slot_tp", "slot_fp", "slot_fn"))
    prec, rec = tp / (tp + fp) if tp + fp else 1.0, tp / (tp + fn) if tp + fn else 1.0
    hard = [r for r in results if r["hard"]]
    return {"cases": len(results), "passed": sum(r["passed"] for r in results),
            "hard": {"cases": len(hard), "passed": sum(r["passed"] for r in hard)},
            "by_category": by_cat,
            "parse": {"turns": len(parses), "intent_acc": round(sum(intents) / len(intents), 3) if intents else None,
                      "slot_precision": round(prec, 3), "slot_recall": round(rec, 3),
                      "slot_f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0}}


def format_summary(run_id, opts, summary, results, log_path, work_dir) -> str:
    lines = [f"run {run_id}: model={opts.model} variant={opts.variant} improvements={opts.improvements} "
             f"memory={opts.memory} short_term={opts.short_term} isolation={opts.isolation}",
             f"passed {summary['passed']}/{summary['cases']} (hard {summary['hard']['passed']}/"
             f"{summary['hard']['cases']})"]
    for cat, d in summary["by_category"].items():
        lines.append(f"  {cat:<20} {d['passed']}/{d['cases']}")
    p = summary["parse"]
    lines.append(f"parse: intent acc={p['intent_acc']} slot P/R/F1={p['slot_precision']}/{p['slot_recall']}/"
                 f"{p['slot_f1']} over {p['turns']} turns")
    failed = [r for r in results if not r["passed"]]
    if failed:
        lines.append("failed:")
        for r in failed:
            bad = [c["check"] + (f"@t{c['turn']}" if "turn" in c else "") for c in r["checks"] if not c["ok"]]
            lines.append(f"  {r['case_id']:<6} " + ", ".join(bad[:4]) + (" ..." if len(bad) > 4 else ""))
    lines += [f"log: {log_path}", f"transcripts: {os.path.join(work_dir, 'results.json')}"]
    return "\n".join(lines)


def _quant(model: str) -> str | None:
    """Weight format of a model key: '4bit' for quantised models, else the dtype it really loads in
    (float16 on a T4, see llm/client.weight_dtype); None for 'fake'."""
    from servicemate.llm.client import weight_dtype
    cfg = config.MODELS.get(model) or {}
    return cfg.get("quant") or weight_dtype(model)


def _gpu(opts) -> str | None:
    """GPU name for the run_start config (None for a scripted fake model, which uses no GPU)."""
    if opts.fake_script or opts.model not in config.MODELS:
        return None
    from servicemate.llm.client import gpu_name
    return gpu_name()


def _git_rev() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _peak_mem_mb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except ImportError:
        pass
    return None


# ==================================================================================== CLI
def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Run the ServiceMate test plan.")
    ap.add_argument("--model", default=config.DEFAULT_MODEL, help=f"one of {sorted(config.MODELS)} or 'fake'")
    ap.add_argument("--variant", choices=["react", "baseline"], default="react")
    ap.add_argument("--no-improvements", action="store_true", help="system_v1, no verifier, no token budget")
    ap.add_argument("--memory", choices=["keyword", "embedding"], default="keyword")
    ap.add_argument("--short-term", choices=["window", "summary"], default="window")
    ap.add_argument("--no-cache", action="store_true", help="always generate (for latency/cost runs)")
    ap.add_argument("--isolation", choices=["process", "inprocess"], default="process")
    ap.add_argument("--cases", help="comma-separated case ids (a chain case runs its whole chain)")
    ap.add_argument("--category", help="comma-separated categories, e.g. multi_step,failure")
    ap.add_argument("--fake-script", help="JSON replies for --model fake: {case_id: {turn: [reply, ...]}}")
    ap.add_argument("--run-id")
    ap.add_argument("--log-dir", default=config.LOG_DIR)
    ap.add_argument("--plan", default=CASES_PATH)
    ap.add_argument("--list", action="store_true", help="list the cases and exit")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if a.worker:
        return _worker_main(a.worker)
    if a.model != "fake" and a.model not in config.MODELS:
        ap.error(f"unknown model {a.model!r}")
    plan = load_cases(a.plan)
    cases = select_cases(plan, a.cases.split(",") if a.cases else None,
                         a.category.split(",") if a.category else None)
    if a.list:
        for c in cases:
            print(f"{c.id:<6} {c.category:<19} {len(c.turns)} turn(s)  {c.chain or ''} {c.session or ''}")
        return
    opts = Options(model=a.model, variant=a.variant, improvements=not a.no_improvements, memory=a.memory,
                   short_term=a.short_term, cache=not a.no_cache, isolation=a.isolation, fake_script=a.fake_script)
    run_id = a.run_id or f"eval_{a.model}_{a.variant}_{time.strftime('%Y%m%d_%H%M%S')}"
    run(plan, cases, opts, run_id, a.log_dir, plan_path=a.plan)


if __name__ == "__main__":
    main()
