#!/usr/bin/env bash
# Owner: M2. Task 2 experiments (parse benchmark) on an NVIDIA GPU.
#
# Usage, from the repo root:
#   bash scripts/gpu_task2.sh setup     # check GPU + Python, install deps, download models
#   bash scripts/gpu_task2.sh smoke     # oracle run + 3 real cases on the first model (~2 min)
#   bash scripts/gpu_task2.sh phase1    # v1 zero/few, recovery ablation, temperature (~1 h on an A40)
#   bash scripts/gpu_task2.sh phase2    # v2 zero/few (only after system_v2.md is written)
#   bash scripts/gpu_task2.sh upper     # qwen7b on one config, as an upper bound (~18 GB GPU, ~15 GB disk)
#   bash scripts/gpu_task2.sh pack      # summary tables + results/task2_<host>_<time>.tar.gz
#
# Environment overrides:
#   PY=python3.11          interpreter (default: python3.11 if present, else python3; needs >= 3.10)
#   MODELS="qwen3b phi35mini"   models for phase1/phase2 (use "oracle" to test the plumbing without a GPU)
#   UPPER_PROMPT=v2 UPPER_METHOD=few   config for the qwen7b run
#   SKIP_GPU_CHECK=1       allow running without nvidia-smi (plumbing test only)
#
# Every run uses --no-cache so latency is real. Logs go to logs/run_parse_*.jsonl (metrics, no raw text)
# and logs/debug/parse_*.jsonl (raw model output); console output goes to results/<phase>/.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=${PY:-$(command -v python3.11 || command -v python3)}
MODELS=${MODELS:-"qwen3b phi35mini"}
RESULTS="$ROOT/results"
BENCH="$PY eval/run_parse_bench.py"
export SERVICEMATE_DEVICE=${SERVICEMATE_DEVICE:-cuda}
export TOKENIZERS_PARALLELISM=false

log() { printf '\n=== %s ===\n' "$*"; }

check_python() {
  "$PY" - <<'EOF'
import sys
v = sys.version_info
print(f"python {v.major}.{v.minor}.{v.micro} at {sys.executable}")
if v < (3, 10):
    sys.exit("need Python >= 3.10 (3.11 preferred); set PY=/path/to/python3.11")
EOF
}

check_gpu() {
  if [[ "${SKIP_GPU_CHECK:-0}" == 1 ]]; then echo "GPU check skipped"; return; fi
  command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: no NVIDIA GPU visible" >&2; exit 1; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,driver_version --format=csv
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'torch cannot see CUDA'; \
print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), \
'bf16' if torch.cuda.is_bf16_supported() else 'no bf16')"
}

free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

# One benchmark run; console output kept per phase.
run() {
  local phase=$1; shift
  mkdir -p "$RESULTS/$phase"
  local name; name=$(echo "$*" | tr ' ' '_' | tr -d '-')
  log "$phase: $*"
  $BENCH run --no-cache "$@" 2>&1 | tee "$RESULTS/$phase/$name.txt"
}

cmd_setup() {
  check_python
  log "dependencies"
  # Keep a CUDA torch that is already installed (notebook images); otherwise install it from PyPI.
  if "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    grep -v '^torch' requirements.txt > /tmp/req_notorch.txt
    "$PY" -m pip install -q -r /tmp/req_notorch.txt
  else
    "$PY" -m pip install -q -r requirements.txt
  fi
  check_gpu
  log "unit tests (CPU, ~5 s)"
  "$PY" -m pytest -q 2>&1 | tail -2
  log "download models"
  "$PY" - <<EOF
from huggingface_hub import snapshot_download
from servicemate import config
for key in "$MODELS".split():      # qwen7b (~15 GB) is fetched by the upper step only
    if key == "oracle":
        continue
    ref = config.MODELS[key]["name"]
    print("downloading", key, ref, flush=True)
    snapshot_download(ref, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.tiktoken"])
print("done")
EOF
}

cmd_smoke() {
  check_gpu
  run smoke --model oracle
  local first; first=$(echo "$MODELS" | awk '{print $1}')
  run smoke --model "$first" --case "$(first_case)" --case "$(nth_case 2)" --case "$(nth_case 3)"
}

first_case() { nth_case 1; }
nth_case() {
  "$PY" -c "import yaml,sys; c=yaml.safe_load(open('eval/parse_benchmark.yaml'))['cases']; print(c[int(sys.argv[1])-1]['id'])" "$1"
}

cmd_phase1() {
  check_gpu
  for m in $MODELS; do                                   # prompting method, raw model behaviour
    run phase1 --model "$m" --prompt v1 --method zero --recovery none
    run phase1 --model "$m" --prompt v1 --method few  --recovery none
  done
  for m in $MODELS; do                                   # recovery ladder ablation
    for r in repair retry full; do
      run phase1 --model "$m" --prompt v1 --method zero --recovery "$r"
    done
  done
  local first; first=$(echo "$MODELS" | awk '{print $1}')   # temperature: variance over 3 repeats
  run phase1 --model "$first" --prompt v1 --method zero --recovery none --temperature 0.7 --repeat 3
}

cmd_phase2() {
  check_gpu
  for m in $MODELS; do
    run phase2 --model "$m" --prompt v2 --method zero --recovery none
    run phase2 --model "$m" --prompt v2 --method few  --recovery none
    run phase2 --model "$m" --prompt v2 --method zero --recovery full
    run phase2 --model "$m" --prompt v2 --method zero --recovery repair_first   # the pipeline's default order
  done
  local first; first=$(echo "$MODELS" | awk '{print $1}')
  run phase2 --model "$first" --prompt v2 --method zero --recovery none --temperature 0.7 --repeat 3
}

cmd_upper() {
  check_gpu
  if [[ "${SKIP_GPU_CHECK:-0}" != 1 ]] && (( $(free_mb) < 18000 )); then
    echo "only $(free_mb) MiB free; qwen7b needs ~18 GB. Free the GPU or skip this step." >&2; exit 1
  fi
  local disk_gb; disk_gb=$(df -BG --output=avail "${HF_HOME:-$HOME/.cache/huggingface}" 2>/dev/null | tail -1 | tr -dc 0-9)
  if [[ -n "$disk_gb" ]] && (( disk_gb < 17 )); then
    echo "only ${disk_gb} GB disk free; qwen7b needs ~16 GB. Pack results, then delete other models from the HF cache." >&2
    exit 1
  fi
  run upper --model qwen7b --prompt "${UPPER_PROMPT:-v1}" --method "${UPPER_METHOD:-zero}" --recovery none
  run upper --model qwen7b --prompt "${UPPER_PROMPT:-v1}" --method "${UPPER_METHOD:-zero}" --recovery full
}

cmd_pack() {
  mkdir -p "$RESULTS"
  shopt -s nullglob
  local logs=(logs/run_parse_*.jsonl)
  (( ${#logs[@]} )) || { echo "no logs/run_parse_*.jsonl yet" >&2; exit 1; }
  $BENCH summary "${logs[@]}" --failures > "$RESULTS/summary.md"
  {
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "date: $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
    "$PY" -c "import sys, torch, transformers; print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__)"
  } > "$RESULTS/environment.txt"
  local out="results/task2_$(hostname -s)_$(date +%Y%m%d_%H%M).tar.gz"
  tar czf "$out" --exclude='*.tar.gz' results/summary.md results/environment.txt results/*/ "${logs[@]}" \
      logs/debug/parse_*.jsonl
  log "packed $out"
  head -40 "$RESULTS/summary.md"
}

case "${1:-}" in
  setup|smoke|phase1|phase2|upper|pack) "cmd_$1" ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
