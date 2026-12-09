"""Prompt loading. Owner: M2.

Two prompts, two jobs:
- the PARSE prompt (system_v1.md / system_v2.md, optionally + few-shot examples) turns the
  customer's message into a TurnParse JSON object;
- the REPLY prompt (reply.md) is used for free-text answers (faq, chitchat) and never asks for JSON.

Prompts are markdown files in this folder. A leading HTML comment (<!-- ... -->) is an author note
and is stripped. Placeholders {{TODAY}}, {{WEEKDAY}} and {{CALENDAR}} (the next 14 dates with
weekdays) are filled from the injectable clock, so relative dates ("tomorrow", "Tuesday") can be
resolved by the model (session-on-a-date tests, Task 4c).
"""
import json
import os
import re
from datetime import date, datetime, timedelta

PROMPT_DIR = os.path.dirname(os.path.abspath(__file__))
_COMMENT = re.compile(r"<!--.*?-->\s*", re.DOTALL)
_STUB = re.compile(r"^\s*TODO\b")

# Which parse prompt the pipeline uses: improvements off -> baseline, on -> improved.
# (version, few-shot). Step 6 sets "improved" from the 2(a)/2(b) results; until system_v2.md is
# written, parse_system_prompt() falls back to v1 and reports the version it actually used.
PARSE_PROMPTS = {"baseline": ("v1", False), "improved": ("v3", False)}   # v3 = v2 + memory fixes (Colab eval)


def _day(today: date | datetime | None) -> date:
    if today is None:
        from servicemate import config
        today = config.now()
    return today.date() if isinstance(today, datetime) else today


CALENDAR_DAYS = 14


def calendar(d: date, days: int = CALENDAR_DAYS) -> str:
    """The next `days` dates with weekdays, e.g. "Sun 2026-12-06 (tomorrow), Mon 2026-12-07, ...".

    Small models get weekday arithmetic wrong ("Tuesday" -> a Monday date); a lookup list fixes that
    for ~100 prompt tokens (v1 failure analysis, report 2(a))."""
    out = []
    for i in range(1, days + 1):
        day = d + timedelta(days=i)
        out.append(f"{day.strftime('%a')} {day.isoformat()}" + (" (tomorrow)" if i == 1 else ""))
    return ", ".join(out)


def render(text: str, today: date | datetime | None = None, name: str = "prompt") -> str:
    """Strip the author note and fill {{TODAY}} / {{WEEKDAY}} / {{CALENDAR}}."""
    d = _day(today)
    text = _COMMENT.sub("", text, count=1).strip()
    unfilled = set(re.findall(r"\{\{(\w+)\}\}", text)) - {"TODAY", "WEEKDAY", "CALENDAR"}
    if unfilled:
        raise ValueError(f"{name} has unknown placeholders: {sorted(unfilled)}")
    if "{{CALENDAR}}" in text:
        text = text.replace("{{CALENDAR}}", calendar(d))
    return text.replace("{{TODAY}}", d.isoformat()).replace("{{WEEKDAY}}", d.strftime("%A"))


def _read(filename: str) -> str:
    with open(os.path.join(PROMPT_DIR, filename), encoding="utf-8") as f:
        return f.read()


def is_stub(version: str) -> bool:
    """True if system_<version>.md is missing or still only a TODO placeholder."""
    path = os.path.join(PROMPT_DIR, f"system_{version}.md")
    return not os.path.exists(path) or bool(_STUB.match(_COMMENT.sub("", _read(f"system_{version}.md"), count=1)))


def load_system_prompt(version: str = "v1", today: date | datetime | None = None) -> str:
    """Return the parse system prompt text for `version` ("v1", "v2", "v3") with the date filled in."""
    return render(_read(f"system_{version}.md"), today, f"system_{version}.md")


def parse_system_prompt(version: str, today: date | datetime | None = None, fewshot: bool = False,
                        override: str | None = None) -> tuple[str, str]:
    """(prompt text, version actually used). Falls back to v1 while `version` is a stub.
    `override` is raw prompt text (e.g. from the manager's `prompts` dict) used instead of the file;
    a stub override counts as no override."""
    if override is not None and (not override.strip() or _STUB.match(_COMMENT.sub("", override, count=1))):
        override = None
    used = version if override is not None or not is_stub(version) else "v1"
    text = render(override, today, f"system_{used}") if override is not None else load_system_prompt(used, today)
    if fewshot:
        text += "\n\n" + load_fewshot(today)
        used += "+fewshot"
    return text, used


def reply_system_prompt(today: date | datetime | None = None) -> str:
    """System prompt for free-text replies (faq / chitchat)."""
    return render(_read("reply.md"), today, "reply.md")


def customer_context(customer_id: str, appliances: list[dict], visits: list[dict], max_past: int = 2) -> str:
    """The customer's own records for the parse prompt, so "my washer" or "the oven visit" can be
    mapped to IDs instead of asking or guessing. Rows use the repo's keys (appliance_id, type, brand;
    visit_id, appliance_id, date, time_window, status). Shows all booked visits plus the most recent
    `max_past` others, to keep the token cost small."""
    types = {a["appliance_id"]: a.get("type", "") for a in appliances}
    apps = ", ".join(f"{a['appliance_id']} {a.get('type', '')}" + (f" ({a['brand']})" if a.get("brand") else "")
                     for a in appliances) or "none"
    active = [v for v in visits if v.get("status") == "booked"]
    past = sorted((v for v in visits if v.get("status") != "booked"), key=lambda v: v.get("date") or "")[-max_past:]
    vis = "; ".join(f"{v['visit_id']} {types.get(v.get('appliance_id'), v.get('appliance_id', ''))} "
                    f"{v.get('date', '')} {v.get('time_window', '')} ({v.get('status', '')})"
                    for v in active + past) or "none"
    return f"Customer {customer_id}. Appliances: {apps}. Visits: {vis}."


# ------------------------------------------------------------------------------ few-shot (Task 2b)
_OFFSET = re.compile(r"\{\{TODAY\+(\d+)\}\}")


def _render_offsets(obj, d: date):
    if isinstance(obj, str):
        return _OFFSET.sub(lambda m: (d + timedelta(days=int(m[1]))).isoformat(), obj)
    if isinstance(obj, list):
        return [_render_offsets(x, d) for x in obj]
    if isinstance(obj, dict):
        return {k: _render_offsets(v, d) for k, v in obj.items()}
    return obj


def load_fewshot_examples(today: date | datetime | None = None) -> tuple[str, list[dict]]:
    """Return (example_context, examples) with {{TODAY+N}} resolved; each example has user, output[, note]."""
    import yaml
    d = _day(today)
    spec = yaml.safe_load(_read("fewshot.yaml"))
    return _render_offsets(spec["context"], d), _render_offsets(spec["examples"], d)


def load_fewshot(today: date | datetime | None = None) -> str:
    """Few-shot block appended to the parse prompt. Examples live in the system message, not as
    fake chat turns, so the chat history stays the real conversation."""
    context, examples = load_fewshot_examples(today)
    lines = [f"Examples (for a different, example customer. {context}):"]
    for ex in examples:
        note = f" ({ex['note']})" if ex.get("note") else ""
        lines.append(f"User{note}: {ex['user']}")
        lines.append("JSON: " + json.dumps(ex["output"], separators=(",", ":")))
    return "\n".join(lines)
