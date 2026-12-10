"""Unified LLM client: local PyTorch/transformers inference, caching and telemetry.

Owner: M4 (loader, cache, logging hooks). M2 consumes it for generation settings.
Models are loaded once per process (module-level registry) and shared between clients.
"""
import functools
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass

from servicemate import config


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    cache_hit: bool = False


_LOADED: dict = {}                  # model path -> (tokenizer, model)
_LOAD_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()        # one GPU generation at a time (Streamlit reruns are threaded)


@functools.lru_cache(maxsize=1)
def _cuda_capability() -> tuple[int, int]:
    try:
        import torch
        return torch.cuda.get_device_capability(0)
    except Exception:  # noqa: BLE001 - no torch / no GPU: assume a modern GPU, the CPU rule decides
        return (8, 0)


def weight_dtype(model_key: str) -> str | None:
    """The dtype a model's weights are loaded in (also the 4-bit compute dtype).

    bfloat16 needs an Ampere-or-newer GPU (L4, A100: compute capability 8+). Colab sometimes gives a
    T4 (7.5) instead, where bfloat16 is only emulated - slow, and some kernels fail - so older GPUs load
    float16. On CPU float16 is poorly supported, so CPU loads bfloat16."""
    cfg = config.MODELS.get(model_key)
    if not cfg:
        return None
    name = cfg.get("dtype", "bfloat16")
    if config.DEVICE == "cpu" and name == "float16":
        return "bfloat16"
    if config.DEVICE == "cuda" and name == "bfloat16" and _cuda_capability()[0] < 8:
        return "float16"
    return name


def gpu_name() -> str | None:
    """The GPU the models run on ('cpu' without one). Logged with every run, because latency, tokens/s and
    GPU-seconds (Task 5) are only comparable between runs on the same GPU type."""
    if config.DEVICE != "cuda":
        return "cpu"
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        return None


def _load(model_key: str):
    cfg = config.MODELS[model_key]
    with _LOAD_LOCK:
        if cfg["name"] not in _LOADED:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            dtype = getattr(torch, weight_dtype(model_key))
            tok = AutoTokenizer.from_pretrained(cfg["name"])
            kwargs = {}
            if cfg.get("quant") == "4bit":              # ~4x smaller weights; needs bitsandbytes + CUDA
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
                kwargs["device_map"] = {"": 0}
            model = AutoModelForCausalLM.from_pretrained(cfg["name"], torch_dtype=dtype, **kwargs)
            if "quantization_config" not in kwargs:     # quantised models are already placed on the GPU
                model = model.to(config.DEVICE)
            model.eval()
            # Peak GPU memory (Task 5a) is read from torch.cuda.max_memory_allocated() by the eval harness.
            _LOADED[cfg["name"]] = (tok, model)
        return _LOADED[cfg["name"]]


def release_models() -> None:
    """Drop every loaded model and free its GPU memory; the next call loads it again. The eval harness
    calls this before a returning-customer session starts in its own process, which loads its own copy:
    two copies of Phi-3.5-mini (8 GB each) do not fit on a 15 GB T4 (Colab run
    eval_phi35mini_react_20261210_105831 lost FI-03 and RC-01..08 to that)."""
    with _LOAD_LOCK:
        if not _LOADED:
            return
        _LOADED.clear()
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:                                 # no torch: nothing was on a GPU
        pass


def get_tokenizer(model_key: str):
    """Real tokenizer of the model; used by memory/budget.py for exact token counts (Task 6)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.MODELS[model_key]["name"])


class LLMClient:
    def __init__(self, model_key: str, telemetry, cache_dir: str = ".cache", cache: bool = True):
        if model_key not in config.MODELS:
            raise ValueError(f"unknown model {model_key}")
        self.model_key = model_key
        self.cfg = config.MODELS[model_key]
        self.telemetry = telemetry
        self.cache_dir = cache_dir
        self.cache = cache                  # False: always generate (latency/optimisation runs)
        os.makedirs(cache_dir, exist_ok=True)
        self._embedder = None

    def _cache_path(self, messages, temperature, json_mode, max_tokens) -> str:
        blob = json.dumps([self.cfg["name"], messages, temperature, json_mode, max_tokens, config.SEED],
                          sort_keys=True)
        return os.path.join(self.cache_dir, hashlib.sha256(blob.encode()).hexdigest() + ".json")

    def chat(self, messages: list[dict], *, temperature: float = 0.0,
             json_mode: bool = False, max_tokens: int = 400,
             purpose: str = "parse", case_id: str | None = None,
             use_cache: bool | None = None) -> LLMResult:
        """Generate a reply and log it (event=llm_call) with exact token counts.

        Only deterministic calls (temperature == 0) are cached/replayed; hits are logged cache_hit=true.
        Callers take temperature / max_tokens / json_mode per purpose from llm/gen_settings.py (M2).
        """
        path = self._cache_path(messages, temperature, json_mode, max_tokens)
        cacheable = (self.cache if use_cache is None else use_cache) and temperature == 0
        if cacheable and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            res = LLMResult(d["text"], d["tokens_in"], d["tokens_out"], 0, cache_hit=True)
            self._log(res, temperature, purpose, case_id, d["latency_ms"])
            return res

        import torch
        tok, model = _load(self.model_key)
        if json_mode:   # no native JSON mode locally: steer by instruction, validate in code (Task 2c)
            messages = messages + [{"role": "user", "content": "Respond with a single valid JSON object only."}]
        input_ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                            return_dict=True)
        input_ids = (input_ids["input_ids"] if hasattr(input_ids, "keys") else input_ids).to(model.device)
        n_in = int(input_ids.shape[1])
        gen_kwargs = dict(max_new_tokens=max_tokens, pad_token_id=tok.eos_token_id)
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)

        with _GEN_LOCK:
            torch.manual_seed(config.SEED)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(input_ids, **gen_kwargs)
            if config.DEVICE == "cuda":
                torch.cuda.synchronize()
            latency_ms = int((time.perf_counter() - t0) * 1000)

        new_ids = out[0, n_in:]
        text = tok.decode(new_ids, skip_special_tokens=True).strip()
        res = LLMResult(text, n_in, int(new_ids.shape[0]), latency_ms)
        if cacheable:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"text": text, "tokens_in": n_in, "tokens_out": res.tokens_out,
                           "latency_ms": latency_ms}, f)
        self._log(res, temperature, purpose, case_id, latency_ms)
        return res

    def _log(self, res: LLMResult, temperature, purpose, case_id, original_latency_ms):
        self.telemetry.log("llm_call", model=self.model_key, model_name=self.cfg["name"], purpose=purpose,
                           temperature=temperature, tokens_in=res.tokens_in, tokens_out=res.tokens_out,
                           latency_ms=res.latency_ms, cache_hit=res.cache_hit,
                           quant=self.cfg.get("quant") or weight_dtype(self.model_key),   # 4bit | bfloat16 ...
                           original_latency_ms=original_latency_ms,
                           **({"case_id": case_id} if case_id else {}))   # else keep the harness context

    def warmup(self, embed: bool = False) -> int | None:
        """Load the model (and the embedder, for embedding memory) before any turn is timed.

        Loading happens once per process, and every returning-customer session of the eval runs in a fresh
        process; loaded lazily, the load time would land in the first turn's latency (Task 5a). Logs
        event=model_load and returns its ms, or None when everything was already loaded."""
        need_model = self.cfg["name"] not in _LOADED
        need_embed = embed and self._embedder is None
        if not (need_model or need_embed):
            return None
        t0 = time.perf_counter()
        if need_model:
            _load(self.model_key)
        if need_embed:
            self.embed(["warmup"])
        ms = int((time.perf_counter() - t0) * 1000)
        self.telemetry.log("model_load", model=self.model_key, latency_ms=ms, weights=need_model,
                           embedder=need_embed)
        return ms

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Local sentence-transformers embedding (Task 4c-B), normalised vectors."""
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(config.EMBEDDING_MODEL, device=config.DEVICE)
        return self._embedder.encode(texts, normalize_embeddings=True).tolist()
