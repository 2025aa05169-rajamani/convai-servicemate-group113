"""Prompt loading. Owner: M2.

Prompts are markdown files in this folder. A leading HTML comment (<!-- ... -->) is an author note
and is stripped. Placeholders {{TODAY}} and {{WEEKDAY}} are filled from the injectable clock, so
relative dates ("tomorrow") can be resolved by the model (session-on-a-date tests, Task 4c).
"""
import json
import os
import re
from datetime import date, datetime, timedelta

PROMPT_DIR = os.path.dirname(os.path.abspath(__file__))
_COMMENT = re.compile(r"<!--.*?-->\s*", re.DOTALL)


def load_system_prompt(version: str = "v1", today: date | datetime | None = None) -> str:
    """Return the system prompt text for `version` ("v1", "v2") with the date filled in."""
    if today is None:
        from servicemate import config
        today = config.now()
    d = today.date() if isinstance(today, datetime) else today
    with open(os.path.join(PROMPT_DIR, f"system_{version}.md"), encoding="utf-8") as f:
        text = _COMMENT.sub("", f.read(), count=1).strip()
    unfilled = set(re.findall(r"\{\{(\w+)\}\}", text)) - {"TODAY", "WEEKDAY"}
    if unfilled:
        raise ValueError(f"system_{version}.md has unknown placeholders: {sorted(unfilled)}")
    return text.replace("{{TODAY}}", d.isoformat()).replace("{{WEEKDAY}}", d.strftime("%A"))


_OFFSET = re.compile(r"\{\{TODAY\+(\d+)\}\}")


def _render_offsets(obj, d: date):
    if isinstance(obj, str):
        return _OFFSET.sub(lambda m: (d + timedelta(days=int(m[1]))).isoformat(), obj)
    if isinstance(obj, list):
        return [_render_offsets(x, d) for x in obj]
    if isinstance(obj, dict):
        return {k: _render_offsets(v, d) for k, v in obj.items()}
    return obj


def load_fewshot_examples(today: date | datetime) -> tuple[str, list[dict]]:
    """Return (example_context, examples) with {{TODAY+N}} resolved; each example has user, output[, note]."""
    import yaml
    d = today.date() if isinstance(today, datetime) else today
    with open(os.path.join(PROMPT_DIR, "fewshot.yaml"), encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    return _render_offsets(spec["context"], d), _render_offsets(spec["examples"], d)


def load_fewshot(today: date | datetime) -> str:
    """Few-shot block appended to the system prompt (Task 2b "few" method). Examples live in the
    system message, not as fake chat turns, so the chat history stays the real conversation."""
    context, examples = load_fewshot_examples(today)
    lines = [f"Examples (for a different, example customer. {context}):"]
    for ex in examples:
        note = f" ({ex['note']})" if ex.get("note") else ""
        lines.append(f"User{note}: {ex['user']}")
        lines.append("JSON: " + json.dumps(ex["output"], separators=(",", ":")))
    return "\n".join(lines)


def build_parse_messages(system: str, user: str, *, context: str = "",
                         history: list[dict] | tuple = ()) -> list[dict]:
    """Message layout for the parse call: one system message (prompt + customer data from the DB),
    then the recent conversation, then the new user message. The customer data lets the model map
    "my washer" to its appliance ID instead of asking or guessing."""
    sys_text = system + (f"\n\nCustomer data (from the database):\n{context}" if context else "")
    return [{"role": "system", "content": sys_text}, *history, {"role": "user", "content": user}]
