"""Tool registry with validation, ownership, confirmation and idempotency. Owner: M1.

The registry is the only door to the database for the agent: every call is validated, scoped to the
session's customer, error-wrapped (never raises) and logged (event=tool_call, args hashed, no PII).
"""
import hashlib
import json
import re
import time
from typing import Callable

from servicemate import config
from servicemate.contracts import ToolResult
from servicemate.tools.definitions import (DEFAULT_TOOLS, INTENT_TOOLS, Tool, ToolContext,  # noqa: F401
                                           build_tools)

TRANSIENT_CODES = {"TIMEOUT", "DB_ERROR"}   # infrastructure failures: the agent must stop, not retry blindly
MAX_STR_LEN = 200
_ARG_NAME_JUNK = " \t\n:\"'`"


def clean_arg_names(args: dict) -> tuple[dict, list[str]]:
    """Fix the argument-name slips a small model makes: on the Colab runs qwen3b sent "visit_id: " (key
    with the colon and a space) in every RC-06 turn, which was rejected as an unknown argument. Names are
    trimmed of spaces, colons and quotes, inner spaces become "_", and case is lowered. Only the name is
    changed, never a value, and nothing is renamed if two names would collide. Returns (args, renamed)."""
    cleaned = {}
    for k, v in args.items():
        new = re.sub(r"\s+", "_", str(k).strip(_ARG_NAME_JUNK)).lower() if isinstance(k, str) else k
        cleaned.setdefault(new, []).append((k, v))
    if any(len(kv) > 1 for kv in cleaned.values()):
        return dict(args), []
    renamed = sorted(str(kv[0][0]) for new, kv in cleaned.items() if kv[0][0] != new)
    return {new: kv[0][1] for new, kv in cleaned.items()}, renamed


class ToolRegistry:
    def __init__(self, repo, telemetry, now_fn: Callable | None = None):
        self.repo, self.telemetry = repo, telemetry
        self.now_fn = now_fn or config.now
        self.tools: dict[str, Tool] = {t.name: t for t in build_tools()}
        self.log_ctx: dict = {}              # manager sets case_id / session_id / turn for each turn
        self.fail_next: dict[str, str] = {}  # failure injection: {tool_name: "TIMEOUT" | "DB_ERROR"}
        self.injector = None                 # optional tools.failures.FailureInjector (persistent rules, M4)

    # ------------------------------------------------------------------ failure injection (Task 3d tests)
    def inject_failure(self, tool: str, kind: str = "TIMEOUT"):
        """The next call to `tool` fails with `kind` before touching the DB (consumed once)."""
        self.fail_next[tool] = kind

    # ------------------------------------------------------------------ validation
    @staticmethod
    def _validate(schema: dict, args: dict) -> str | None:
        unknown = set(args) - set(schema)
        if unknown:
            return f"unexpected argument(s): {sorted(unknown)}"
        for name, spec in schema.items():
            if name not in args or args[name] in (None, ""):
                if spec.get("required"):
                    return f"missing required argument '{name}'"
                continue
            val = args[name]
            if not isinstance(val, str):
                return f"argument '{name}' must be a string"
            if len(val) > MAX_STR_LEN:
                return f"argument '{name}' is too long"
            if "enum" in spec and val not in spec["enum"]:
                return f"argument '{name}' must be one of {spec['enum']}"
            if "pattern" in spec and not re.fullmatch(spec["pattern"], val):
                return f"argument '{name}' has an invalid format"
        return None

    # ------------------------------------------------------------------ call
    def call(self, name: str, args: dict, *, customer_id: str,
             confirmed_token: str | None = None) -> ToolResult:
        """Never raises. Order: unknown tool -> args -> failure injection -> run -> log."""
        t0 = time.perf_counter()
        extra: dict = {}
        args, renamed = clean_arg_names(dict(args or {}))
        if renamed:
            extra["renamed_args"] = len(renamed)        # how many names were fixed (Task 3 recovery stats)
        if "customer_id" in args:            # identity comes from the session, never from the model
            args.pop("customer_id")
            extra["dropped_customer_id"] = True
        tool = self.tools.get(name)
        if tool is None:
            res = ToolResult(ok=False, error_code="UNKNOWN_TOOL", error=f"No such tool: {name}")
        elif (msg := self._validate(tool.args_schema, args)):
            res = ToolResult(ok=False, error_code="BAD_ARGS", error=msg)
        elif name in self.fail_next:
            kind = self.fail_next.pop(name)
            res = ToolResult(ok=False, error_code=kind, error=f"{kind}: the booking system is not responding.")
            extra["injected"] = kind
        elif self.injector is not None and (injected := self.injector.maybe_fail(name)) is not None:
            res = injected
            extra["injected"] = injected.error_code
        else:
            ctx = ToolContext(self.repo, customer_id, self.now_fn(), confirmed_token, extra)
            try:
                res = tool.fn(ctx, args)
            except Exception as e:  # noqa: BLE001 - unexpected failure must become an honest error
                res = ToolResult(ok=False, error_code="DB_ERROR", error=f"Internal error ({type(e).__name__}).")
        self._log(name, tool, args, res, customer_id, extra, int((time.perf_counter() - t0) * 1000))
        return res

    def _log(self, name, tool, args, res: ToolResult, customer_id, extra, latency_ms):
        pseudo = self.telemetry.pseudonym(customer_id) if hasattr(self.telemetry, "pseudonym") else None
        args_hash = hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:12]
        self.telemetry.log("tool_call", tool=name, mutating=bool(tool and tool.mutating), args_hash=args_hash,
                           status="ok" if res.ok else "error", error_code=res.error_code,
                           duplicate=res.duplicate, needs_confirmation=res.needs_confirmation,
                           latency_ms=latency_ms, customer_pseudo=pseudo, **self.log_ctx, **extra)

    # ------------------------------------------------------------------ prompt schemas
    def schemas_for(self, intent: str) -> list[dict]:
        """Compact schemas of the READ/PROPOSE tools relevant to the intent (write tools are never shown).
        A multi-ask request passes intents joined by '+', e.g. 'cancel_visit+book_visit' -> union of tools."""
        names: list[str] = []
        for i in intent.split("+"):
            for n in INTENT_TOOLS.get(i, DEFAULT_TOOLS):
                if n not in names:
                    names.append(n)
        out = []
        for n in names:
            t = self.tools[n]
            if t.mutating:
                continue
            args = {k: (("required " if s.get("required") else "optional ") + s["type"]
                        + (f" one of {s['enum']}" if "enum" in s else "")
                        + (f" - {s['description']}" if s.get("description") else ""))
                    for k, s in t.args_schema.items()}
            out.append({"name": t.name, "description": t.description, "args": args})
        return out
