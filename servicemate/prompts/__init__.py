"""Prompt loading. Owner: M2.

Prompts are markdown files in this folder. A leading HTML comment (<!-- ... -->) is an author note
and is stripped. Placeholders {{TODAY}} and {{WEEKDAY}} are filled from the injectable clock, so
relative dates ("tomorrow") can be resolved by the model (session-on-a-date tests, Task 4c).
"""
import os
import re
from datetime import date, datetime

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
