"""Owner: M2. Prompt selection (parse vs reply, v1/v2, few-shot) and per-purpose generation settings."""
from datetime import date

import pytest

from servicemate.llm.gen_settings import GEN_SETTINGS, gen_kwargs
from servicemate.prompts import (calendar, customer_context, is_stub, load_system_prompt, parse_system_prompt,
                                 render, reply_system_prompt)

DAY = date(2026, 12, 5)


# ----------------------------------------------------------------------------- generation settings
def test_json_purposes_are_deterministic():
    for purpose in ("parse", "recovery", "react", "plan", "summary"):
        assert gen_kwargs(purpose)["temperature"] == 0.0, purpose
    assert gen_kwargs("reply")["temperature"] == 0.3 and gen_kwargs("reply")["json_mode"] is False
    assert all(gen_kwargs(p)["json_mode"] for p in ("parse", "recovery", "react", "plan"))


def test_gen_kwargs_shape_and_override():
    kw = gen_kwargs("summary", max_tokens=250)
    assert kw == {"purpose": "summary", "temperature": 0.0, "max_tokens": 250, "json_mode": False}
    assert GEN_SETTINGS["summary"]["max_tokens"] == 120                  # override does not leak


def test_env_override_for_experiments(monkeypatch):
    monkeypatch.setenv("SERVICEMATE_TEMP_REPLY", "0.7")
    assert gen_kwargs("reply")["temperature"] == 0.7 and gen_kwargs("parse")["temperature"] == 0.0


def test_unknown_purpose_fails_loudly():
    with pytest.raises(KeyError, match="no generation settings"):
        gen_kwargs("poem")


def test_every_llm_call_site_uses_gen_settings():
    """No call site hard-codes a temperature any more."""
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[1] / "servicemate"
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for call in re.findall(r"\.chat\((.*?)\)\n", text, flags=re.S):
            assert "temperature=" not in call, path


# ----------------------------------------------------------------------------- prompts
def test_parse_prompt_falls_back_to_v1_while_v2_is_a_stub(monkeypatch):
    import servicemate.prompts as prompts
    monkeypatch.setattr(prompts, "is_stub", lambda v: v == "v2")
    text, used = parse_system_prompt("v2", DAY)
    assert used == "v1" and text == load_system_prompt("v1", DAY)


def test_stub_override_is_ignored():
    text, used = parse_system_prompt("v1", DAY, override="<!-- note -->\nTODO[M2]")
    assert used == "v1" and "TODO" not in text and "Today is Saturday 2026-12-05." in text


def test_real_override_is_rendered():
    text, used = parse_system_prompt("v2", DAY, override="<!-- n -->\nParse it. Today is {{TODAY}}.")
    assert used == "v2" and text == "Parse it. Today is 2026-12-05."


def test_fewshot_flag_appends_examples():
    text, used = parse_system_prompt("v1", DAY, fewshot=True)
    assert used == "v1+fewshot" and "Examples (for a different" in text


def test_v1_is_not_a_stub():
    assert not is_stub("v1")


def test_v2_is_written_and_used_with_its_calendar():
    assert not is_stub("v2")
    text, used = parse_system_prompt("v2", DAY)
    assert used == "v2" and "{{" not in text
    assert "Today is Saturday 2026-12-05." in text and "Sun 2026-12-06 (tomorrow)" in text
    assert "Tue 2026-12-08" in text and "Sat 2026-12-19" in text              # "Tuesday", "in two weeks"
    assert '"intent": "faq"' in text                                         # quoted template (v1 failure 1)


def test_calendar_lists_the_next_days_with_weekdays():
    days = calendar(date(2026, 12, 30), days=3).split(", ")
    assert days == ["Thu 2026-12-31 (tomorrow)", "Fri 2027-01-01", "Sat 2027-01-02"]


def test_calendar_placeholder_is_optional_and_known():
    assert render("Today {{TODAY}}", DAY) == "Today 2026-12-05"
    assert render("Days: {{CALENDAR}}", DAY).startswith("Days: Sun 2026-12-06 (tomorrow), Mon 2026-12-07")
    with pytest.raises(ValueError):
        render("{{TOMORROW}}", DAY)


def test_reply_prompt_is_plain_text_with_date():
    text = reply_system_prompt(DAY)
    assert "Never output JSON" in text and "2026-12-05" in text and "{{" not in text
    assert '"intent"' not in text


def test_customer_context_lists_booked_and_recent_past_only():
    apps = [{"appliance_id": "A-1", "type": "washer", "brand": "Kelvora"}, {"appliance_id": "A-2", "type": "oven"}]
    visits = [{"visit_id": f"V-{i}", "appliance_id": "A-1", "date": f"2026-11-0{i}", "time_window": "morning",
               "status": "completed"} for i in range(1, 5)]
    visits.append({"visit_id": "V-9", "appliance_id": "A-2", "date": "2026-12-09", "time_window": "evening",
                   "status": "booked"})
    ctx = customer_context("C-1", apps, visits)
    assert ctx.startswith("Customer C-1. Appliances: A-1 washer (Kelvora), A-2 oven.")
    assert "V-9 oven 2026-12-09 evening (booked)" in ctx
    assert "V-3" in ctx and "V-4" in ctx and "V-1 " not in ctx and "V-2 " not in ctx


def test_customer_context_empty():
    assert customer_context("C-1", [], []) == "Customer C-1. Appliances: none. Visits: none."


def test_v3_fixes_the_memory_example_the_3b_model_copied():
    """Colab RC chain: v2's only memory example was "morning", and qwen3b copied it into unrelated turns."""
    from servicemate.prompts import PARSE_PROMPTS
    text, used = parse_system_prompt("v3", DAY)
    assert used == "v3" and "{{" not in text
    assert '"value": "morning"' not in text and "LATEST message" in text and "contact_channel" in text
    assert PARSE_PROMPTS["improved"] == ("v3", False)
