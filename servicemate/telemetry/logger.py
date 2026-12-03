"""JSONL telemetry. Owner: M4. Every report number must come from these logs."""
import hashlib
import hmac
import json
import os
import re
import time

PII_PATTERNS = [re.compile(r"\b\d{10}\b"), re.compile(r"[\w.]+@[\w.]+"), ]  # TODO[M4]: extend


class Telemetry:
    def __init__(self, run_id: str, log_dir: str = "logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, f"run_{run_id}.jsonl")
        self.run_id = run_id

    def pseudonym(self, customer_id: str) -> str:
        secret = os.environ.get("LOG_PSEUDONYM_SECRET", "dev").encode()
        return hmac.new(secret, customer_id.encode(), hashlib.sha256).hexdigest()[:10]

    def scrub(self, text: str) -> str:
        for p in PII_PATTERNS:
            text = p.sub("[REDACTED]", text)
        return text

    def log(self, event: str, **fields):
        """Fields: case_id, session_id, turn, model, prompt_version, temperature,
        tokens_in, tokens_out, latency_ms, cache_hit, tool, args_hash, status, error,
        idempotency_key, budget_cut, customer_pseudo ...
        TODO[M4]: enforce schema; never write raw names/phones/addresses."""
        rec = {"ts": time.time(), "run_id": self.run_id, "event": event, **fields}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
