"""Owner: M4. Gaps found in the Colab runs of 10 Dec 2026 (runs 14-21): MD-01 and MD-02 with prompt v1,
RC-08 with Phi-3.5-mini, and the eval harness losing nine Phi cases to a second model copy on the GPU."""
import subprocess
from datetime import date

import pytest

import eval.run_eval as run_eval
import servicemate.llm.client as client
from servicemate.conversation.manager import DATE_SAID_RE
from tests.test_seed_with_tools import manager, parsed, tools  # noqa: F401 - tools is a fixture


# ------------------------------------------------------------------ date the customer never gave (MD-01)
def test_md01_a_date_the_customer_never_gave_is_asked_for(tools):
    # Phi and prompt v1 both filled in a date (and a window) for a message that names neither.
    mgr = manager(tools, [parsed("book_visit", appliance_id="A-2001", date="2026-12-06", time_window="morning")])
    t = mgr.handle_turn("C-1001", "S1", "I want to book a technician for my washer.")
    assert t["route"] == "clarify"
    assert "date" in t["reply"] and "time window" in t["reply"]


def test_a_date_given_earlier_is_still_known(tools):
    mgr = manager(tools, [parsed("book_visit", date="2026-12-09"),
                          parsed("book_visit", appliance_id="A-2001", date="2026-12-05")])
    first = mgr.handle_turn("C-1001", "S1", "Book a repair on 9 December please.")
    assert first["route"] == "clarify"
    t = mgr.handle_turn("C-1001", "S1", "The washer A-2001.")
    assert t["route"] == "clarify" and "time window" in t["reply"] and "date" not in t["reply"]


@pytest.mark.parametrize("text,said", [
    ("Book my washer A-2001 on 9 December, morning.", True),
    ("Can you come tomorrow?", True),
    ("Next Tuesday afternoon works.", True),
    ("The 14th, please.", True),
    ("Move it to 2026-12-15.", True),
    ("Some time this weekend.", True),
    ("I want to book a technician for my washer.", False),
    ("At my usual time, please.", False),
    ("May I book a repair?", False),
])
def test_a_named_day_is_recognised(text, said):
    assert bool(DATE_SAID_RE.search(text)) is said


# ------------------------------------------------------------------ double-booking refusal (MD-02)
def test_md02_a_double_booking_refusal_for_a_guessed_appliance_is_dropped(tools):
    # Prompt v1 turned "the machine" into the fridge A-2002, which has visit V-3001: the bot refused.
    mgr = manager(tools, [parsed("book_visit", appliance_id="A-2002", date="2026-12-09", time_window="morning")])
    t = mgr.handle_turn("C-1001", "S1",
                        "Please book a visit on 9 December in the morning, the machine is making a loud noise.")
    assert t["route"] == "clarify" and "already has a visit" not in t["reply"]
    assert all(a in t["reply"] for a in ("A-2001", "A-2002", "A-2004"))


def test_a_double_booking_for_a_named_appliance_is_still_refused(tools):
    mgr = manager(tools, [parsed("book_visit", appliance_id="A-2002", date="2026-12-09", time_window="morning")])
    t = mgr.handle_turn("C-1001", "S1", "Book my fridge A-2002 on 9 December in the morning.")
    assert t["route"] == "refuse_rule" and "already has a visit" in t["reply"]


# ------------------------------------------------------------------ forget without forget words (RC-08)
def test_rc08_a_memory_question_read_as_forget_is_answered_as_a_question(tools):
    mgr = manager(tools, [parsed("forget")])
    t = mgr.handle_turn("C-1001", "S1", "What do you remember about me?")
    assert t["route"] == "memory"
    assert t["reply"] != "Which saved detail would you like me to forget?"


def test_a_real_forget_request_is_still_a_forget(tools):
    mgr = manager(tools, [parsed("forget")])
    t = mgr.handle_turn("C-1001", "S1", "Please forget that.")
    assert t["reply"] == "Which saved detail would you like me to forget?"


# ------------------------------------------------------------------ eval harness (Phi run 105831)
def test_release_models_frees_the_loaded_models(monkeypatch):
    monkeypatch.setattr(client, "_LOADED", {"some/model": ("tok", "model")})
    client.release_models()
    assert client._LOADED == {}
    client.release_models()                     # nothing loaded: a no-op


def test_a_new_process_starts_only_after_the_model_is_released(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(client, "release_models", lambda: order.append("release"))

    def fake_run(*args, **kwargs):
        order.append("run")
        return subprocess.CompletedProcess(args, 1, "", "Traceback ...\n" + "x" * 3000
                                           + "\ntorch.OutOfMemoryError: CUDA out of memory.")
    monkeypatch.setattr(run_eval.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError) as err:
        run_eval._run_in_new_process({}, run_eval.Options(model="fake"), date(2026, 12, 5), str(tmp_path))
    assert order == ["release", "run"]
    assert "CUDA out of memory" in run_eval._clip(f"RuntimeError: {err.value}")


def test_clip_keeps_both_ends():
    assert run_eval._clip("short") == "short"
    text = "RuntimeError: worker failed (1): " + "y" * 2000 + " OutOfMemoryError: CUDA out of memory."
    clipped = run_eval._clip(text)
    assert len(clipped) <= 400 and clipped.startswith("RuntimeError") and clipped.endswith("CUDA out of memory.")
