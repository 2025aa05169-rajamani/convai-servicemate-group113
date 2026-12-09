"""Generation settings per kind of LLM call (Task 2d). Owner: M2.

Every LLM call names its purpose and takes its settings from here:

    llm.chat(messages, **gen_kwargs("parse"))
    llm.chat(messages, **gen_kwargs("summary", max_tokens=250))   # per-call override

Why these values (defaults, to be confirmed by the 2(d) temperature experiment):
- parse / recovery / react / plan produce JSON that code checks. Temperature 0 makes them
  reproducible, gives the best schema validity, and lets the client cache and replay them
  (only temperature-0 calls are cached).
- summary feeds memory: it must keep facts, not vary them, so it is 0 as well.
- reply is free text shown to the customer: 0.3 gives slightly more natural wording. Replies
  never carry facts the code did not check (the verifier guards claims of success).

Experiments override a value without code changes, e.g. SERVICEMATE_TEMP_REPLY=0.7.
"""
import os

GEN_SETTINGS: dict[str, dict] = {
    "parse":    {"temperature": 0.0, "max_tokens": 256, "json_mode": True},
    "recovery": {"temperature": 0.0, "max_tokens": 256, "json_mode": True},
    "react":    {"temperature": 0.0, "max_tokens": 300, "json_mode": True},
    "plan":     {"temperature": 0.0, "max_tokens": 400, "json_mode": True},
    "summary":  {"temperature": 0.0, "max_tokens": 120, "json_mode": False},
    "reply":    {"temperature": 0.3, "max_tokens": 200, "json_mode": False},
}


def gen_kwargs(purpose: str, **overrides) -> dict:
    """Keyword arguments for LLM.chat for this purpose: purpose, temperature, max_tokens, json_mode."""
    if purpose not in GEN_SETTINGS:
        raise KeyError(f"no generation settings for purpose {purpose!r}; add it to GEN_SETTINGS")
    settings = dict(GEN_SETTINGS[purpose])
    env = os.environ.get(f"SERVICEMATE_TEMP_{purpose.upper()}")
    if env:
        settings["temperature"] = float(env)
    return {"purpose": purpose, **settings, **overrides}
