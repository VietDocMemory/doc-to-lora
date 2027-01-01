#!/usr/bin/env bash
# Generate D2L training data on a rented Linux GPU: Gemma 4 questions, then Qwen3-4B answers.
# Every stage resumes from its cache, so rerun the same command after an interruption.
#
#   export HF_TOKEN=...                       # read access to the private dataset
#   bash scripts/run_vietdoc_data.sh vietdoc_v2
#   bash scripts/run_vietdoc_data.sh vietdoc_v2 --setup-only
set -euo pipefail

run=${1:-}
[[ $run =~ ^vietdoc_v[0-9]+$ ]] || { echo "Usage: bash scripts/run_vietdoc_data.sh vietdoc_v2|vietdoc_v3 [--setup-only]" >&2; exit 2; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$PWD
repo=${VIETDOC_REPO:-namviet157/vietdoc-d2l-vi-v2}
build=b13171
tools="$root/.tools/llama-$build"
venv="$root/.venv-vllm"
export PATH="$HOME/.local/bin:$PATH" PYTHONPATH=src PYTHONIOENCODING=utf8

exec 9>.vietdoc-data.lock
flock -n 9 || { echo "Another run is active" >&2; exit 1; }
free_kib=$(df -Pk -- "$root" | awk 'END { print $4 }')
(( free_kib >= 45 * 1024 * 1024 )) || { echo "Need 45 GiB free in $root" >&2; exit 1; }

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[[ -x $venv/bin/python ]] || uv venv --python 3.10 "$venv"
uv pip install --python "$venv/bin/python" --no-deps -r scripts/requirements-vietdoc-data.txt

if [[ ! -f $tools/.ready ]]; then
    rm -rf "$tools"; mkdir -p "$tools"
    for name in "llama-$build-bin-ubuntu-cuda-12.8-x64" "cudart-llama-$build-bin-ubuntu-cuda-12.8-x64"; do
        curl -fL --retry 8 --retry-all-errors -C - -o "$tools/$name.tar.gz" \
            "https://github.com/ggml-org/llama.cpp/releases/download/$build/$name.tar.gz"
        tar -xzf "$tools/$name.tar.gz" -C "$tools" && rm "$tools/$name.tar.gz"
    done
    touch "$tools/.ready"
fi
LLAMA_SERVER=$(find "$tools" -name llama-server -type f | head -1)
[[ -n $LLAMA_SERVER ]] || { echo "llama-server not found in $tools" >&2; exit 1; }
export LLAMA_SERVER
libs=$(find "$tools" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
LD_LIBRARY_PATH="$libs" "$LLAMA_SERVER" --version

"$venv/bin/python" - "$repo" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
sys.path.insert(0, ".")
from scripts.vi_meta.inventory import QWEN, checksum
from scripts.vi_meta.vietdoc import GEMMA
hf_hub_download(GEMMA["repo"], GEMMA["file"], revision=GEMMA["revision"])
snapshot_download(QWEN, revision=json.load(open("configs/vi_meta_v4.json"))["models"][QWEN])
sums = hf_hub_download(sys.argv[1], "SHA256SUMS", repo_type="dataset")
want = dict(reversed(line.split()) for line in open(sums))
path = hf_hub_download(sys.argv[1], "inputs.tar", repo_type="dataset")
if checksum(path) != want["inputs.tar"]:
    raise SystemExit("inputs.tar does not match SHA256SUMS")
Path(".vietdoc-inputs").write_text(path)
PY
# Keep questions already generated here; never overwrite newer files.
tar --skip-old-files -xf "$(cat .vietdoc-inputs)"
[[ -f data/raw_datasets/vi_meta/$run/passages.jsonl ]] || { echo "No passages for $run" >&2; exit 1; }
if [[ ${2:-} == --setup-only ]]; then echo "Setup complete"; exit 0; fi

vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if (( vram >= 70000 )); then slots=32 seqs=64
elif (( vram >= 22000 )); then slots=12 seqs=24
else slots=6 seqs=8; fi
export GEMMA_SLOTS=${GEMMA_SLOTS:-$slots} VLLM_SEQS=${VLLM_SEQS:-$seqs}
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0
echo "VRAM ${vram} MiB, GEMMA_SLOTS=$GEMMA_SLOTS, VLLM_SEQS=$VLLM_SEQS"

LD_LIBRARY_PATH="$libs" "$venv/bin/python" -u -m scripts.vi_meta.vietdoc ask --run "$run"
"$venv/bin/python" -u -m scripts.vi_meta.vietdoc answer --run "$run"
"$venv/bin/python" -u -m scripts.vi_meta.vietdoc package --run "$run"
echo "Done: data/raw_datasets/vi_meta/$run/$run.tar"
echo "Upload: HF_HUB_OFFLINE=0 $venv/bin/huggingface-cli upload $repo data/raw_datasets/vi_meta/$run/$run.tar $run.tar --repo-type dataset"