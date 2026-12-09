"""Streamlit chat UI. Owner: M1 (chat), M3 (budget sidebar), M4 (model picker).

Run: streamlit run app/streamlit_app.py
"""
import os
import sys
import uuid
from dataclasses import asdict, is_dataclass

import streamlit as st

# Allow `streamlit run app/streamlit_app.py` from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from servicemate import config  # noqa: E402

CUSTOMERS = ["C-1001", "C-1002", "C-1003", "C-1004"]  # synthetic customers (see db/seed.py)
MODEL_OPTIONS = {v["label"]: k for k, v in config.MODELS.items()}   # display name -> key (from config.py)
DEFAULT_MODEL_LABEL = config.MODELS[config.DEFAULT_MODEL]["label"]

st.set_page_config(page_title="ServiceMate", page_icon="🔧")
st.title("ServiceMate – Appliance Repair Desk")


# ---------------------------------------------------------------- manager wiring
@st.cache_resource(show_spinner="Starting ServiceMate...")
def get_manager(model_key: str):
    """Build the ConversationManager once per model (cached across reruns)."""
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

    run_id = f"ui_{uuid.uuid4().hex[:8]}"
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
    return ConversationManager(
        llm=llm, repo=repo, registry=registry, agent=agent, memory=memory,
        budget=budget, verifier=Verifier(telemetry), telemetry=telemetry, prompts=prompts,
        baseline=PlanExecuteBaseline(llm, registry, telemetry, config.MAX_REACT_STEPS),
        validator=TurnValidator(repo),                   # M2: format + business-rule checks, recovery ladder
    )


def as_dict(obj) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return {"value": str(obj)}


def new_session():
    st.session_state.session_id = f"S-{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []
    st.session_state.last_budget = {}
    st.session_state.last_state = {}
    st.session_state.queued = None


# ---------------------------------------------------------------- session state
if "session_id" not in st.session_state:
    new_session()
    st.session_state.customer = CUSTOMERS[0]
    st.session_state.model_label = DEFAULT_MODEL_LABEL

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Session")
    customer = st.selectbox("Customer (synthetic)", CUSTOMERS,
                            index=CUSTOMERS.index(st.session_state.customer))
    model_label = st.selectbox("Model", list(MODEL_OPTIONS),
                               index=list(MODEL_OPTIONS).index(st.session_state.model_label))
    if customer != st.session_state.customer or model_label != st.session_state.model_label:
        st.session_state.customer, st.session_state.model_label = customer, model_label
        new_session()  # different customer/model => never mix conversations
        st.rerun()
    st.caption(f"Session: `{st.session_state.session_id}`  |  Today: {config.now():%Y-%m-%d}")
    if st.button("New session", use_container_width=True):
        new_session()
        st.rerun()

    st.header("Experiment switches")
    use_baseline = st.checkbox("Use baseline (plan-then-execute)", value=False,
                               help="Checked: baseline agent. Unchecked: the ReAct agent.")
    use_improvements = st.checkbox("Enable own improvements + 3k token budget", value=True,
                                   help="Checked: tuned prompt (system_v2), reply verifier and BudgetManager "
                                        f"({config.CONTEXT_LIMIT} tokens). Unchecked: all three are disabled.")

    # M3: token budget panel (Task 6)
    st.header("Token budget")
    budget = st.session_state.last_budget
    if budget:
        limit = budget.get("limit", config.CONTEXT_LIMIT)
        reserve = budget.get("reply_reserve", config.REPLY_RESERVE)
        used = budget.get("total_prompt_tokens", 0)
        st.progress(min((used + reserve) / limit, 1.0),
                    text=f"{used} prompt + {reserve} reply reserve / {limit}")
        if budget.get("used_by_part"):
            st.table({"part": list(budget["used_by_part"]), "tokens": list(budget["used_by_part"].values())})
        cuts = budget.get("cuts", [])
        if cuts:
            st.warning(f"{len(cuts)} item(s) cut this turn")
            for c in cuts:
                st.write(f"- **{c.get('part')}**: {c.get('what')} ({c.get('tokens')} tok) – {c.get('reason')}")
        else:
            st.success("Nothing cut this turn")
    else:
        st.caption("No turn yet.")

    # M4: debug expander, off by default
    with st.expander("Debug: what do you remember?", expanded=False):
        if st.button("Show stored memory"):
            try:
                st.text(get_manager(MODEL_OPTIONS[model_label]).memory.describe(customer))
            except Exception as e:  # noqa: BLE001
                st.error(f"Unavailable: {e}")
        if st.session_state.last_state:
            st.json(st.session_state.last_state, expanded=False)

# ---------------------------------------------------------------- chat history
if not st.session_state.messages:
    st.info(f"Signed in as synthetic customer **{customer}**. Ask about warranty, or book/cancel a visit.")
for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])


def stage_of(state: dict) -> str:
    s = state.get("stage")
    return str(getattr(s, "value", s) or "")


# M1: confirmation buttons (still routed through the manager as normal user turns)
if stage_of(st.session_state.last_state) == "AWAITING_CONFIRM":
    pending = as_dict(st.session_state.last_state.get("pending_action"))
    with st.container(border=True):
        st.markdown("**Confirmation required**" + (f": `{pending.get('tool')}`" if pending else ""))
        col_yes, col_no = st.columns(2)
        if col_yes.button("Yes, go ahead", type="primary", use_container_width=True):
            st.session_state.queued = "yes"
            st.rerun()
        if col_no.button("No, cancel", use_container_width=True):
            st.session_state.queued = "no"
            st.rerun()

# ---------------------------------------------------------------- handle input
typed = st.chat_input("How can I help with your appliance?")
user_text = typed or st.session_state.pop("queued", None)

if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    st.chat_message("user").write(user_text)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                manager = get_manager(MODEL_OPTIONS[model_label])
                manager.use_baseline = use_baseline
                manager.use_improvements = use_improvements
                manager.pb.enabled = use_improvements
                result = manager.handle_turn(customer, st.session_state.session_id, user_text)
                reply = result.get("reply", "")
                st.session_state.last_budget = as_dict(result.get("budget_report"))
                st.session_state.last_state = as_dict(result.get("state"))
            except NotImplementedError as e:
                reply = "⚠️ This part of ServiceMate is not implemented yet (team TODO). " + (str(e) or "")
            except Exception as e:  # noqa: BLE001 - never show a fake success
                reply = f"⚠️ Sorry, something went wrong and nothing was changed. ({type(e).__name__}: {e})"
        st.write(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()  # refresh sidebar budget panel and confirmation buttons
