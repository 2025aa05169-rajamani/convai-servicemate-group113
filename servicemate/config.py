"""Central config. Owner: shared (M1 leads)."""
import os
from datetime import datetime

try:                                  # load .env if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Local PyTorch/transformers models (HF hub ids). Override paths via env for offline cloud nodes.
# Model keys (approximate bf16 weight size; a 30 GB GPU fits all of these, the 7B only with little headroom):
# qwen3b      : default; cheap "router" model and first choice on small GPUs (~6 GB)
# qwen3_4b    : Qwen3-4B-Instruct-2507, better structured output than the 3B (~8 GB)
# qwen1_5b    : very light router (~3 GB); expect more parse retries
# phi35mini   : Phi-3.5-mini 3.8B, a different family and not gated (~7.6 GB)
# llama3b     : Llama-3.2-3B, second family for the Task 5(a) comparison, gated (~6 GB)
# llama1b     : Llama-3.2-1B, gated (~2.5 GB)
# qwen7b_4bit : the 7B in 4-bit (~5 GB), needs `bitsandbytes` (Linux/CUDA)
# qwen7b      : original primary, best quality but ~15 GB + activations
def _model_ref(env_var: str, hub_id: str) -> str:
    """Local folder from the env var if it exists, else the Hugging Face hub id (downloaded on first use)."""
    path = os.environ.get(env_var, "").strip()
    return path if path and os.path.isdir(path) else hub_id


def _m(label: str, env_var: str, hub_id: str, **extra) -> dict:
    return {"provider": "local", "label": label, "name": _model_ref(env_var, hub_id),
            "dtype": "bfloat16", "gpu_hour_usd": None, **extra}


MODELS = {
    "qwen3b": _m("Qwen2.5-3B-Instruct", "QWEN3B_PATH", "Qwen/Qwen2.5-3B-Instruct"),
    "qwen3_4b": _m("Qwen3-4B-Instruct-2507", "QWEN3_4B_PATH", "Qwen/Qwen3-4B-Instruct-2507"),
    "qwen1_5b": _m("Qwen2.5-1.5B-Instruct", "QWEN1_5B_PATH", "Qwen/Qwen2.5-1.5B-Instruct"),
    "phi35mini": _m("Phi-3.5-mini-instruct (3.8B)", "PHI35_PATH", "microsoft/Phi-3.5-mini-instruct"),
    "llama3b": _m("Llama-3.2-3B-Instruct", "LLAMA3B_PATH", "meta-llama/Llama-3.2-3B-Instruct"),
    "llama1b": _m("Llama-3.2-1B-Instruct", "LLAMA1B_PATH", "meta-llama/Llama-3.2-1B-Instruct"),
    "qwen7b_4bit": _m("Qwen2.5-7B-Instruct (4-bit)", "QWEN7B_PATH", "Qwen/Qwen2.5-7B-Instruct", quant="4bit"),
    "qwen7b": _m("Qwen2.5-7B-Instruct", "QWEN7B_PATH", "Qwen/Qwen2.5-7B-Instruct"),
}
DEFAULT_MODEL = os.environ.get("SERVICEMATE_MODEL", "qwen3b")
if DEFAULT_MODEL not in MODELS:
    DEFAULT_MODEL = "qwen3b"
EMBEDDING_MODEL = os.environ.get("EMBED_PATH", "sentence-transformers/all-MiniLM-L6-v2")
DEVICE = os.environ.get("SERVICEMATE_DEVICE", "cuda").strip().lower()   # "cuda" | "cpu"
if DEVICE == "gpu":                                     # common alias; torch only knows "cuda"
    DEVICE = "cuda"
try:                                                    # CPU-only torch build or no GPU: fall back instead of crashing
    import torch as _torch
    if DEVICE == "cuda" and not _torch.cuda.is_available():
        DEVICE = "cpu"
except ImportError:
    pass
SEED = 1234                                             # reproducible sampling

CONTEXT_LIMIT = 3000      # Task 6: whole prompt + reply reserve
REPLY_RESERVE = 400
SAFETY_MARGIN = 0.05
MAX_REACT_STEPS = 8   # was 6: Colab MS-06 needed 7 (two wrong technicians, then one send-back)
DB_PATH = "data/servicemate.db"
LOG_DIR = "logs"

# Injectable clock so each session can run "on its own date" (Task 4c).
_TODAY_OVERRIDE = os.environ.get("SERVICEMATE_TODAY")


def now() -> datetime:
    if _TODAY_OVERRIDE:
        return datetime.fromisoformat(_TODAY_OVERRIDE)
    return datetime.now()
