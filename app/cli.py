"""Command-line chat for ServiceMate (same options as the Streamlit page).

Run from the project root:
    python app/cli.py
    python app/cli.py --customer C-1002 --model qwen3b --baseline --no-improvements

In-chat commands: type /help.
"""
import argparse
import json
import os
import sys
import uuid

# Allow `python app/cli.py` from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from servicemate import config  # noqa: E402

CUSTOMERS = ["C-1001", "C-1002", "C-1003", "C-1004"]
MODEL_OPTIONS = {"qwen7b": "Qwen2.5-7B-Instruct", "llama3b": "Llama-3.2-3B-Instruct",
                 "qwen3b": "Qwen2.5-3B-Instruct"}

HELP = """Commands:
  /help                    show this help
  /status                  show current options
  /customer <id>           switch customer (starts a new session)
  /model <key>             switch model: qwen7b | llama3b | qwen3b (starts a new session)
  /baseline on|off         on: plan-then-execute baseline; off: ReAct agent
  /improve on|off          on: system_v2 prompt + verifier + token budget; off: all three disabled
  /new                     start a new session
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
    memory = LongTermMemory(repo, llm)
    budget = BudgetManager(config.CONTEXT_LIMIT, config.REPLY_RESERVE)
    prompts = {}
    prompt_dir = os.path.join(os.path.dirname(config.__file__), "prompts")
    for name in ("system_v1", "system_v2"):
        path = os.path.join(prompt_dir, f"{name}.md")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                prompts[name] = f.read()
    mgr = ConversationManager(
        llm=llm, repo=repo, registry=registry, agent=agent, memory=memory,
        budget=budget, verifier=Verifier(), telemetry=telemetry, prompts=prompts,
        baseline=PlanExecuteBaseline(llm, registry, telemetry, config.MAX_REACT_STEPS),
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
    elif cmd == "/customer":
        if arg.strip() not in CUSTOMERS:
            print("Choose one of: " + ", ".join(CUSTOMERS))
        else:
            s.customer = arg.strip()
            s.new()
            print(f"Customer {s.customer}; new session {s.session_id}.")
    elif cmd == "/model":
        if arg.strip() not in MODEL_OPTIONS:
            print("Choose one of: " + ", ".join(MODEL_OPTIONS))
        else:
            s.model = arg.strip()
            s.new()
            print(f"Model {s.model}; new session {s.session_id}.")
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


def send(s: Session, text: str, verbose: bool):
    try:
        mgr = build_manager(s.model)
        mgr.use_baseline = s.baseline
        mgr.use_improvements = s.improvements
        mgr.pb.enabled = s.improvements
        result = mgr.handle_turn(s.customer, s.session_id, text)
    except NotImplementedError as e:
        print("bot> [not implemented yet] " + (str(e) or ""))
        return
    except Exception as e:  # noqa: BLE001 - never show a fake success
        print(f"bot> Sorry, something went wrong and nothing was changed. ({type(e).__name__}: {e})")
        return
    s.last_budget = result.get("budget_report") or {}
    s.last_state = result.get("state") or {}
    print("bot> " + str(result.get("reply", "")))
    if result.get("route") == "parse_failed" and getattr(mgr, "last_error", ""):
        print(f"     [cause: {mgr.last_error[:300]}]")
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


def main():
    ap = argparse.ArgumentParser(description="ServiceMate command-line chat")
    ap.add_argument("--customer", choices=CUSTOMERS)
    ap.add_argument("--model", choices=list(MODEL_OPTIONS))
    ap.add_argument("--baseline", action="store_true", help="use the plan-then-execute baseline instead of ReAct")
    ap.add_argument("--no-improvements", action="store_true",
                    help="disable system_v2 prompt, verifier and the 3k token budget")
    ap.add_argument("--verbose", action="store_true", help="show route and prompt token count after each reply")
    ap.add_argument("--no-menu", action="store_true", help="skip the interactive option menu")
    args = ap.parse_args()

    customer, model = args.customer or CUSTOMERS[0], args.model or config.DEFAULT_MODEL
    baseline, improvements = args.baseline, not args.no_improvements
    interactive_menu = not args.no_menu and sys.stdin.isatty() and not (
        args.customer or args.model or args.baseline or args.no_improvements)
    if interactive_menu:
        print("=== ServiceMate - Appliance Repair Desk (CLI) ===")
        customer = ask_choice("Choose customer:", CUSTOMERS, customer)
        model = ask_choice("Choose model:", list(MODEL_OPTIONS), model)
        baseline = ask_yes_no("Use baseline (plan-then-execute) instead of ReAct?", baseline)
        improvements = ask_yes_no("Enable own improvements (system_v2 + verifier) + 3k token budget?",
                                  improvements)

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
        send(s, line, args.verbose)


if __name__ == "__main__":
    main()
