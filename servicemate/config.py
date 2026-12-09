"""Central config. Owner: shared (M1 leads)."""
import os
from datetime import datetime

try:                                  # load .env if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Local PyTorch/transformers models (HF hub ids). Override paths via env for offline cloud nodes.
# qwen7b  : primary  (best JSON/tool-call following of the three families at this size)
# llama3b : second model for the Task 5(a) comparison (smaller, faster, different family)
# qwen3b  : cheap "router" model for simple turns (Task 5(b) optimisation)
def _model_ref(env_var: str, hub_id: str) -> str:
    """Local folder from the env var if it exists, else the Hugging Face hub id (downloaded on first use)."""
    path = os.environ.get(env_var, "").strip()
    return path if path and os.path.isdir(path) else hub_id


MODELS = {
    "qwen7b": {"provider": "local", "name": _model_ref("QWEN7B_PATH", "Qwen/Qwen2.5-7B-Instruct"),
               "dtype": "bfloat16", "gpu_hour_usd": None},
    "llama3b": {"provider": "local", "name": _model_ref("LLAMA3B_PATH", "meta-llama/Llama-3.2-3B-Instruct"),
                "dtype": "bfloat16", "gpu_hour_usd": None},
    "qwen3b": {"provider": "local", "name": _model_ref("QWEN3B_PATH", "Qwen/Qwen2.5-3B-Instruct"),
               "dtype": "bfloat16", "gpu_hour_usd": None},
}
DEFAULT_MODEL = "qwen7b"
EMBEDDING_MODEL = os.environ.get("EMBED_PATH", "sentence-transformers/all-MiniLM-L6-v2")
DEVICE = os.environ.get("SERVICEMATE_DEVICE", "cuda").strip().lower()   # "cuda" | "cpu"
if DEVICE == "gpu":                                     # common alias; torch only knows "cuda"
    DEVICE = "cuda"
SEED = 1234                                             # reproducible sampling

CONTEXT_LIMIT = 3000      # Task 6: whole prompt + reply reserve
REPLY_RESERVE = 400
SAFETY_MARGIN = 0.05
MAX_REACT_STEPS = 6
DB_PATH = "data/servicemate.db"
LOG_DIR = "logs"

# Injectable clock so each session can run "on its own date" (Task 4c).
_TODAY_OVERRIDE = os.environ.get("SERVICEMATE_TODAY")


def now() -> datetime:
    if _TODAY_OVERRIDE:
        return datetime.fromisoformat(_TODAY_OVERRIDE)
    return datetime.now()
