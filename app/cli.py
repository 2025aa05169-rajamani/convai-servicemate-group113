"""Command-line chat for ServiceMate (same options as the Streamlit page).

Run from the project root:
    python app/cli.py
    python app/cli.py --customer C-1002 --model qwen3b --baseline --no-improvements

In-chat commands: type /help.
Add --debug to see library logs (progress bars, warnings) during the conversation.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import traceback
import uuid
import warnings

# Quiet third-party noise (must be set before transformers / huggingface_hub are imported).
if "--debug" not in sys.argv:
    for _k, _v in {"HF_HUB_DISABLE_PROGRESS_BARS": "1", "TRANSFORMERS_VERBOSITY": "error",
                   "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "TOKENIZERS_PARALLELISM": "false"}.items():
        os.environ.setdefault(_k, _v)
    warnings.filterwarnings("ignore")

# Allow `python app/cli.py` from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from servicemate import config  # noqa: E402

CUSTOMERS = ["C-1001", "C-1002", "C-1003", "C-1004"]
MODEL_OPTIONS = {k: v["label"] for k, v in config.MODELS.items()}   # key -> display name (from config.py)

HELP = """Commands:
  /help                    show this help
  /status                  show current options
  /customer [id|number]    switch customer; with no argument shows a menu (starts a new session)
  /model [key|number]      switch model (see the menu; keys are listed in servicemate/config.py);
                           with no argument shows a menu
                           (starts a new session)
  /baseline on|off         on: plan-then-execute baseline; off: ReAct agent
  /improve on|off          on: system_v2 prompt + verifier + token budget; off: all three disabled
  /new                     start a new session (same customer, model and options)
  /end                     end this conversation and choose customer, model and options again
                           (aliases: /switch, /restart)
  /budget                  show the last turn's token budget report
  /state                   show the last conversation state (JSON)
  /memory                  show stored memory for the current customer
  /quit                    exit
Anything else is sent to ServiceMate. Answer confirmation questions with yes / no."""

_MANAGERS: dict = {}


def build_manager(model_key: str):
    """Build (and cache) the ConversationManager for a model - mirrors app/streamlit_app.get_manager."""
    if model_key in _MANAGERS:
        return _MANAGERS[model_key]
    from servicemate.agent.baseline import PlanExecuteBaseline
    from servicemate.agent.react import ReActAgent
    from servicemate.agent.verifier import Verifier
    from servicemate.conversation.manager import ConversationManager
    from servicemate.conversation.validators import TurnValidator
    from servicemate.db.repo import Repo
    from servicemate.llm.client import LLMClient
    from servicemate.memory.budget import BudgetManager
    from servicemate.memory.long_term import LongTermMemory
    from servicemate.telemetry.logger import Telemetry
    from servicemate.tools.registry import ToolRegistry

    run_id = f"cli_{uuid.uuid4().hex[:8]}"
    telemetry = Telemetry(run_id, config.LOG_DIR)
    repo = Repo(config.DB_PATH)
    repo.init_schema()                                   # CREATE TABLE IF NOT EXISTS - safe on every start
    if not repo.conn.execute("SELECT 1 FROM customers LIMIT 1").fetchone():
        from servicemate.db.seed import seed
        seed(repo)                                       # first run only: never wipe existing data
    llm = LLMClient(model_key, telemetry)
    registry = ToolRegistry(repo, telemetry)
    agent = ReActAgent(llm, registry, telemetry, config.MAX_REACT_STEPS)
    memory = LongTermMemory(repo, llm, telemetry=telemetry)
    budget = BudgetManager(config.CONTEXT_LIMIT, config.REPLY_RESERVE, model_key=model_key)
    prompts = {}
    prompt_dir = os.path.join(os.path.dirname(config.__file__), "prompts")
    for name in ("system_v1", "system_v2"):
        path = os.path.join(prompt_dir, f"{name}.md")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                prompts[name] = f.read()
    mgr = ConversationManager(
        llm=llm, repo=repo, registry=registry, agent=agent, memory=memory,
        budget=budget, verifier=Verifier(telemetry), telemetry=telemetry, prompts=prompts,
        baseline=PlanExecuteBaseline(llm, registry, telemetry, config.MAX_REACT_STEPS),
        validator=TurnValidator(repo),                   # M2: format + business-rule checks, recovery ladder
    )
    _MANAGERS[model_key] = mgr
    return mgr


class Session:
    def __init__(self, customer: str, model: str, baseline: bool, improvements: bool):
        self.customer, self.model = customer, model
        self.baseline, self.improvements = baseline, improvements
        self.last_budget: dict = {}
        self.last_state: dict = {}
        self.new()

    def new(self):
        self.session_id = f"S-{uuid.uuid4().hex[:8]}"
        self.last_budget, self.last_state = {}, {}

    def status(self) -> str:
        return (f"customer={self.customer}  model={self.model} ({MODEL_OPTIONS[self.model]})  "
                f"agent={'baseline (plan-then-execute)' if self.baseline else 'ReAct'}  "
                f"improvements+3k budget={'ON' if self.improvements else 'OFF'}  session={self.session_id}")


def _on_off(arg: str):
    a = arg.strip().lower()
    if a in ("on", "1", "true", "yes"):
        return True
    if a in ("off", "0", "false", "no"):
        return False
    return None


def _pick(arg: str, title: str, options: list[str], current: str, labels: dict | None = None):
    """Resolve a choice from a command argument (name or number); with no argument, show a numbered menu.
    Returns the chosen option, or None if the input is not valid. Empty input at the menu keeps `current`."""
    arg = arg.strip()
    if not arg:
        print(title)
        for i, o in enumerate(options, 1):
            print(f"  {i}. {(labels or {}).get(o, o)}" + ("  (current)" if o == current else ""))
        try:
            arg = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return current
        if not arg:
            return current
    if arg.isdigit() and 1 <= int(arg) <= len(options):
        return options[int(arg) - 1]
    match = [o for o in options if o.lower() == arg.lower()]
    return match[0] if match else None


def handle_command(s: Session, line: str) -> bool:
    """Returns False when the user asked to quit."""
    cmd, _, arg = line.strip().partition(" ")
    cmd = cmd.lower()
    if cmd in ("/quit", "/exit", "/q"):
        return False
    if cmd == "/help":
        print(HELP)
    elif cmd == "/status":
        print(s.status())
    elif cmd == "/new":
        s.new()
        print(f"New session {s.session_id}.")
    elif cmd in ("/end", "/switch", "/restart"):
        print("Conversation ended. Choose the settings for the next one (Enter keeps the current value).")
        setup_menu(s)
        print(s.status())
    elif cmd == "/customer":
        choice = _pick(arg, "Choose customer:", CUSTOMERS, s.customer)
        if choice is None:
            print("Unknown customer. Choose one of: " + ", ".join(CUSTOMERS))
        elif choice == s.customer:
            print(f"Customer unchanged ({s.customer}).")
        else:
            s.customer = choice
            s.new()
            print(f"Customer {s.customer}; new session {s.session_id}.")
    elif cmd == "/model":
        choice = _pick(arg, "Choose model:", list(MODEL_OPTIONS), s.model,
                       labels={k: f"{k}  ({v})" for k, v in MODEL_OPTIONS.items()})
        if choice is None:
            print("Unknown model. Choose one of: " + ", ".join(MODEL_OPTIONS))
        elif choice == s.model:
            print(f"Model unchanged ({s.model}).")
        else:
            s.model = choice
            s.new()
            print(f"Model {s.model} ({MODEL_OPTIONS[s.model]}); new session {s.session_id}. "
                  "The model loads on your next message.")
    elif cmd == "/baseline":
        v = _on_off(arg)
        if v is None:
            print("Usage: /baseline on|off")
        else:
            s.baseline = v
            print("Agent: " + ("baseline (plan-then-execute)" if v else "ReAct"))
    elif cmd == "/improve":
        v = _on_off(arg)
        if v is None:
            print("Usage: /improve on|off")
        else:
            s.improvements = v
            print("Improvements (system_v2 + verifier + token budget): " + ("ON" if v else "OFF"))
    elif cmd == "/budget":
        print(json.dumps(s.last_budget, indent=2, default=str) if s.last_budget else "No budget report yet.")
    elif cmd == "/state":
        print(json.dumps(s.last_state, indent=2, default=str) if s.last_state else "No turn yet.")
    elif cmd == "/memory":
        try:
            print(build_manager(s.model).memory.describe(s.customer))
        except Exception as e:  # noqa: BLE001
            print(f"Unavailable: {type(e).__name__}: {e}")
    else:
        print("Unknown command. Type /help.")
    return True


FAILURE_ROUTES = {"parse_failed", "error", "not_implemented"}


def send(s: Session, text: str, verbose: bool, debug: bool = False):
    """Run one turn. Library output (progress bars, warnings, stray prints) is captured and shown only
    when the turn fails, or always with --debug."""
    buf = io.StringIO()
    mgr, result, exc = None, None, None
    print("     thinking...", end="\r", flush=True)
    quiet = contextlib.nullcontext() if debug else contextlib.ExitStack()
    if not debug:
        quiet.enter_context(contextlib.redirect_stdout(buf))
        quiet.enter_context(contextlib.redirect_stderr(buf))
    with quiet:
        try:
            mgr = build_manager(s.model)
            mgr.use_baseline = s.baseline
            mgr.use_improvements = s.improvements
            mgr.pb.enabled = s.improvements
            result = mgr.handle_turn(s.customer, s.session_id, text)
        except Exception as e:  # noqa: BLE001 - never show a fake success
            exc = e
            buf.write(traceback.format_exc())
    print(" " * 20, end="\r")                                  # clear the "thinking" line

    def show_logs():
        logs = buf.getvalue().strip()
        if logs:
            print("     --- logs ---")
            print("\n".join("     " + ln for ln in logs.splitlines()))
            print("     ------------")

    if isinstance(exc, NotImplementedError):
        print("bot> [not implemented yet] " + (str(exc) or ""))
        show_logs()
        return
    if exc is not None:
        print(f"bot> Sorry, something went wrong and nothing was changed. ({type(exc).__name__}: {exc})")
        show_logs()
        return
    s.last_budget = result.get("budget_report") or {}
    s.last_state = result.get("state") or {}
    print("bot> " + str(result.get("reply", "")))
    failed = result.get("route") in FAILURE_ROUTES
    if failed:
        if getattr(mgr, "last_error", ""):
            print(f"     [cause: {mgr.last_error[:300]}]")
        show_logs()
    if s.last_state.get("stage") == "AWAITING_CONFIRM":
        print("     (confirmation required: reply 'yes' or 'no')")
    if verbose:
        used = s.last_budget.get("total_prompt_tokens")
        print(f"     [route={result.get('route')}"
              + (f", prompt_tokens={used}" if used is not None else "") + "]")


def ask_choice(title: str, options: list[str], default: str) -> str:
    print(title)
    for i, o in enumerate(options, 1):
        print(f"  {i}. {o}" + ("  (default)" if o == default else ""))
    raw = input("> ").strip()
    if not raw:
        return default
    if raw.isdigit() and 1 <= int(raw) <= len(options):
        return options[int(raw) - 1]
    return raw if raw in options else default


def ask_yes_no(question: str, default: bool) -> bool:
    raw = input(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not raw else raw in ("y", "yes")


def setup_menu(s: Session) -> None:
    """Choose customer, model and options (current values are the defaults), then start a new session."""
    try:
        s.customer = ask_choice("Choose customer:", CUSTOMERS, s.customer)
        s.model = ask_choice("Choose model:", list(MODEL_OPTIONS), s.model)
        s.baseline = ask_yes_no("Use baseline (plan-then-execute) instead of ReAct?", s.baseline)
        s.improvements = ask_yes_no("Enable own improvements (system_v2 + verifier) + 3k token budget?",
                                    s.improvements)
    except (EOFError, KeyboardInterrupt):
        print("\nSetup cancelled; keeping the previous settings for the new session.")
    s.new()


def main():
    ap = argparse.ArgumentParser(description="ServiceMate command-line chat")
    ap.add_argument("--customer", choices=CUSTOMERS)
    ap.add_argument("--model", choices=list(MODEL_OPTIONS))
    ap.add_argument("--baseline", action="store_true", help="use the plan-then-execute baseline instead of ReAct")
    ap.add_argument("--no-improvements", action="store_true",
                    help="disable system_v2 prompt, verifier and the 3k token budget")
    ap.add_argument("--verbose", action="store_true", help="show route and prompt token count after each reply")
    ap.add_argument("--debug", action="store_true",
                    help="show library logs (progress bars, warnings) during the chat; by default they are "
                         "hidden and shown only when a turn fails")
    ap.add_argument("--no-menu", action="store_true", help="skip the interactive option menu")
    args = ap.parse_args()

    customer, model = args.customer or CUSTOMERS[0], args.model or config.DEFAULT_MODEL
    baseline, improvements = args.baseline, not args.no_improvements
    interactive_menu = not args.no_menu and sys.stdin.isatty() and not (
        args.customer or args.model or args.baseline or args.no_improvements)
    if interactive_menu:
        print("=== ServiceMate - Appliance Repair Desk (CLI) ===")
        pre = Session(customer, model, baseline, improvements)
        setup_menu(pre)
        customer, model, baseline, improvements = pre.customer, pre.model, pre.baseline, pre.improvements

    s = Session(customer, model, baseline, improvements)
    print(s.status())
    print("Type your message, or /help for commands.\n")
    while True:
        try:
            line = input(f"{s.customer}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            if not handle_command(s, line):
                break
            continue
        send(s, line, args.verbose, args.debug)


if __name__ == "__main__":
    main()
