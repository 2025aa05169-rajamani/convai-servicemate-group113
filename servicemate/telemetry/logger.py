"""JSONL telemetry. Owner: M4. Every number in the report must be traceable to these logs.

One JSON object per line in logs/run_<run_id>.jsonl. Three guarantees:

1. Schema: every event type has required fields (EVENT_SCHEMA). A missing field or an unknown
   event raises in strict mode (tests, SERVICEMATE_LOG_STRICT=1) and is otherwise written with a
   `schema_errors` field, so a logging slip never crashes a customer's turn but is still visible.
   `ts`, `run_id` and `event` always come from the logger; a caller field with one of those names
   is kept as `caller_<name>` and flagged the same way.
2. Privacy (Task 4d): the main log never holds personal details.
   - `customer_id` is replaced by `customer_pseudo` (HMAC with LOG_PSEUDONYM_SECRET);
     customer ids inside any string become `cust:<pseudo>` as well.
   - Every string, at any depth, is scrubbed: emails, phone numbers, synthetic customer names,
     street addresses and PIN codes become [EMAIL], [PHONE], [NAME], [ADDRESS], [PIN].
   - Free-text fields (TEXT_FIELDS: prompts, replies, user text...) are never written to the main
     log. They become `<field>_sha` (short hash) and `<field>_chars`, so a reply can still be
     matched to the debug log without storing it.
3. Debug text (optional, local only): with debug=True or SERVICEMATE_DEBUG_LOG=1 the scrubbed
   full text goes to logs/debug/run_<run_id>.jsonl, which is git-ignored.

Readers: `read_events(path, event=None)` for eval/report_tables.py.
"""
import hashlib
import hmac
import json
import os
import re
import threading
import time
from typing import Any, Iterator

# ------------------------------------------------------------------------------ schema
COMMON = ("ts", "run_id", "event")
EVENT_SCHEMA: dict[str, tuple[str, ...]] = {
    "run_start": ("config",),
    "session_start": ("session_id", "customer_pseudo"),
    "llm_call": ("model", "purpose", "tokens_in", "tokens_out", "latency_ms", "cache_hit"),
    "tool_call": ("tool", "status", "error_code", "latency_ms"),
    "validation": ("ok", "codes"),
    "recovery": ("rung", "success", "codes"),
    "budget": ("limit", "reply_reserve", "total_prompt_tokens", "cuts"),
    "memory": ("op",),                       # upsert | forget | retrieve | describe | consent
    "verify": ("passed", "claims", "unsupported"),
    "judge": ("case_id", "judge_model", "scores"),
    "judge_agreement": ("n", "kappa", "mae"),
    "turn": ("case_id", "session_id", "turn"),
    "case_result": ("case_id", "passed", "checks"),
    "run_end": ("cases", "passed"),                           # eval/run_eval.py summary
    "model_load": ("model", "latency_ms"),                    # cold start, kept out of turn latency
    "parse_run": ("model", "prompt_version", "method"),      # M2's parse benchmark
    "parse_case": ("case_id",),
    # M1's ReAct loop (agent/react.py); agent_run_id is the checkpoint id, run_id stays the eval run
    "react_step": ("agent_run_id", "step", "action", "outcome", "tokens_in", "tokens_out"),
    "react_stop": ("agent_run_id", "status", "reason", "steps", "tokens"),
    "react_resume": ("agent_run_id", "step", "status"),
    # M1's conversation manager
    "turn_error": ("session_id", "turn", "error"),
    "parse_failed": ("session_id", "error"),
    "parse_llm_error": ("session_id", "error"),
}

# Free-text fields: never stored in the main log (hash + length instead).
TEXT_FIELDS = frozenset({"prompt", "messages", "reply", "user_text", "text", "content", "raw",
                         "raw_output", "summary", "rationale"})

# ------------------------------------------------------------------------------ PII patterns
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w-])(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}|\d{5}[\s-]?\d{5}"
                    r"|555-01\d\d)(?![\w-])")
_ADDRESS = re.compile(r"\b\d{1,5}[,\s]+(?:[A-Z][\w.]*\s+){1,4}(?:Road|Rd|Street|St|Lane|Ln|Avenue|Ave|"
                      r"Nagar|Colony|Marg|Layout|Sector|Block|Apartments?|Society)\b\.?", re.I)
_PIN = re.compile(r"(?<![\w-])\d{6}(?![\w-])")
_CUSTOMER_ID = re.compile(r"\bC-\d{4}\b")
_OPAQUE_KEY = re.compile(r"(_sha|_hash|_key|token|_pseudo)$")   # values are hashes, never personal data


def _seed_customer_names() -> list[str]:
    """Synthetic customer names from the seed data (empty if the seed is not available)."""
    try:
        from servicemate.db.seed import CUSTOMERS
    except Exception:  # noqa: BLE001 - logger must work even if the seed module changes
        return []
    return [c["name"] for c in CUSTOMERS if c.get("name")]


def _name_variants(full_names: list[str]) -> list[str]:
    """Full names first, then first and last names on their own (longest first)."""
    parts = {p for n in full_names for p in n.split() if len(p) > 2}
    return sorted(set(full_names), key=len, reverse=True) + sorted(parts, key=len, reverse=True)


class SchemaError(ValueError):
    pass


class Telemetry:
    def __init__(self, run_id: str, log_dir: str = "logs", *, strict: bool | None = None,
                 debug: bool | None = None, extra_names: list[str] | None = None):
        os.makedirs(log_dir, exist_ok=True)
        self.run_id = run_id
        self.path = os.path.join(log_dir, f"run_{run_id}.jsonl")
        self.strict = _env_flag("SERVICEMATE_LOG_STRICT") if strict is None else strict
        debug = _env_flag("SERVICEMATE_DEBUG_LOG") if debug is None else debug
        self.debug_path = os.path.join(log_dir, "debug", f"run_{run_id}.jsonl") if debug else None
        if self.debug_path:
            os.makedirs(os.path.dirname(self.debug_path), exist_ok=True)
        self._secret = os.environ.get("LOG_PSEUDONYM_SECRET", "dev").encode()
        names = _name_variants(_seed_customer_names() + list(extra_names or []))
        self._names = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b", re.I) if names else None
        self._lock = threading.Lock()
        self.context: dict = {}          # merged into every event (case_id, session_id, turn ...)

    # -------------------------------------------------------------- privacy helpers
    def pseudonym(self, customer_id: str) -> str:
        return hmac.new(self._secret, customer_id.encode(), hashlib.sha256).hexdigest()[:10]

    def scrub(self, value: Any) -> Any:
        """Remove personal details from a string, or from every string inside dicts/lists."""
        if isinstance(value, str):
            s = _EMAIL.sub("[EMAIL]", value)
            s = _PHONE.sub("[PHONE]", s)
            s = _ADDRESS.sub("[ADDRESS]", s)
            s = _PIN.sub("[PIN]", s)
            if self._names:
                s = self._names.sub("[NAME]", s)
            return _CUSTOMER_ID.sub(lambda m: "cust:" + self.pseudonym(m.group(0)), s)
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                if k == "customer_id" and isinstance(v, str):      # nested ids (e.g. inside tool data)
                    out["customer_pseudo"] = self.pseudonym(v)
                elif _OPAQUE_KEY.search(str(k)):                  # hashes/tokens: digits are not phones
                    out[k] = v
                else:
                    out[k] = self.scrub(v)
            return out
        if isinstance(value, (list, tuple)):
            return [self.scrub(v) for v in value]
        return value

    @staticmethod
    def text_hash(text: Any) -> str:
        blob = text if isinstance(text, str) else json.dumps(text, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    # -------------------------------------------------------------- context
    def set_context(self, **fields):
        """Fields added to every following event; pass None to remove one."""
        for k, v in fields.items():
            if v is None:
                self.context.pop(k, None)
            else:
                self.context[k] = v

    # -------------------------------------------------------------- write
    def log(self, event: str, **fields) -> dict:
        """Write one event. Returns the record as written (useful in tests)."""
        fields = {**self.context, **fields}
        clashes = [k for k in COMMON if k in fields]     # ts/run_id/event belong to the logger
        for k in clashes:
            fields[f"caller_{k}"] = fields.pop(k)
        if "customer_id" in fields:
            cid = fields.pop("customer_id")
            fields.setdefault("customer_pseudo", self.pseudonym(cid) if cid else None)

        debug_text = {k: fields.pop(k) for k in list(fields) if k in TEXT_FIELDS}
        for k, v in debug_text.items():
            fields[f"{k}_sha"] = self.text_hash(v)
            fields[f"{k}_chars"] = len(v) if isinstance(v, str) else len(json.dumps(v, default=str))

        rec = {"ts": round(time.time(), 3), "run_id": self.run_id, "event": event, **self.scrub(fields)}
        problems = [f"reserved field {k!r} (kept as 'caller_{k}')" for k in clashes] + self.check(rec)
        if problems:
            if self.strict:
                raise SchemaError(f"{event}: {'; '.join(problems)}")
            rec["schema_errors"] = problems

        line = json.dumps(rec, default=str, ensure_ascii=False)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            if self.debug_path and debug_text:
                dbg = {"ts": rec["ts"], "run_id": self.run_id, "event": event,
                       **{k: rec[k] for k in ("case_id", "session_id", "turn") if k in rec},
                       **{f"{k}_sha": rec[f"{k}_sha"] for k in debug_text},
                       **self.scrub(debug_text)}
                with open(self.debug_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dbg, default=str, ensure_ascii=False) + "\n")
        return rec

    @staticmethod
    def check(rec: dict) -> list[str]:
        """Schema problems for one record (empty list = valid)."""
        event = rec.get("event")
        if event not in EVENT_SCHEMA:
            return [f"unknown event {event!r}"]
        missing = [f for f in COMMON + EVENT_SCHEMA[event] if f not in rec]
        return [f"missing field {m!r}" for m in missing]


def read_events(path: str, event: str | None = None) -> Iterator[dict]:
    """Yield the events of one log file (optionally one event type), in order."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if event is None or rec.get("event") == event:
                    yield rec


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes")
