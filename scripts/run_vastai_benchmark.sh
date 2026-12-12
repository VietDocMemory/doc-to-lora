#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'EOF'
Usage: bash scripts/run_vastai_benchmark.sh [--input MASTER_JSONL_DIR] [--output DIR] [--limit N]

Run on a Vast.ai Linux instance with the project CUDA environment already installed.
Use the five original master JSONL files, not copies converted from Hugging Face Parquet.
HF_TOKEN comes from the environment or the repo .env file. Required model revisions
and weights (Qwen base, pilot/checkpoint-3000, and BGE models) download on first use.
BENCHMARK_PYTHON can override .venv/bin/python.
EOF
    exit 0
fi

python="${BENCHMARK_PYTHON:-$PWD/.venv/bin/python}"
if ! command -v "$python" >/dev/null 2>&1; then
    echo "Set BENCHMARK_PYTHON to the project Python with CUDA and FlashAttention 2 installed." >&2
    exit 2
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$python" - <<'PY'
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with native bfloat16 support is required.")
import flash_attn
from dotenv import load_dotenv
from scripts.vi_pipeline import required_env
load_dotenv(interpolate=False)
required_env("HF_TOKEN")
print(f"{torch.cuda.get_device_name()} | CUDA {torch.version.cuda} | FlashAttention {flash_attn.__version__}")
PY

exec "$python" -u -m scripts.eval_tiered_baselines \
    --datasets vietdoc_tiny enterprise_stress endoc_tiny vietdoc_small endoc_small "$@"
