#!/usr/bin/env bash
# Generate VietDoc questions (Gemma 4) and answers (Qwen3-4B) on the FIT Slurm cluster.
# Run on the login node, from vietdoc/src:
#   bash scripts/run_slurm_data.sh pilot vietdoc_v2   # setup, then 100 new passages and 1,024 answers
#   bash scripts/run_slurm_data.sh full vietdoc_v2    # everything; repeat after a timeout to resume
# Needs inputs.tar in vietdoc/data. No Hugging Face token: this is a shared account.
# Optional: ASK_TIME, ANSWER_TIME (Slurm limits), GEMMA_SLOTS, VLLM_SEQS, NODE.
set -euo pipefail

usage() { echo "Usage: bash scripts/run_slurm_data.sh pilot|full vietdoc_v2|vietdoc_v3" >&2; exit 2; }
mode=${1:-} run=${2:-} stage=${3:-}
case "$run" in
# v2 already has questions for its first 564 passages, so the pilot must go past them.
vietdoc_v2) pilot=664 ;;
vietdoc_v3) pilot=100 ;;
*) usage ;;
esac
# sbatch runs a copy of this file, so jobs take the path from the environment.
src=${VIETDOC_SRC:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
root=$(dirname -- "$src")
export VIETDOC_SRC=$src
self=$src/scripts/run_slurm_data.sh

if [[ $mode == pilot || $mode == full ]]; then
    mkdir -p "$root/logs"
    names=vietdoc_setup,vietdoc_pilot,vietdoc_ask,vietdoc_answer,vietdoc_package
    active=$(squeue -h -u "$USER" -n "$names" -o "%i %j %T")
    [[ -z $active ]] || { printf 'Already queued or running:\n%s\n' "$active" >&2; exit 1; }
    common=(--parsable --partition=batch --nodes=1 --ntasks=1 --output="$root/logs/%x-%j.out")
    cpu=("${common[@]}" --exclude=gpu04 --cpus-per-task=4 --mem=16G)
    # gpu03: A100 40 GB with a current driver. gpu01 has CUDA 12.0, gpu04 has V100s without BF16.
    gpu=("${common[@]}" --nodelist="${NODE:-gpu03}" --gres=gpu:1 --cpus-per-task=6 --mem=48G)
    after() { dep=(--dependency="afterok:$1" --kill-on-invalid-dep=yes); }
    if [[ $mode == pilot ]]; then
        setup=$(sbatch "${cpu[@]}" --job-name=vietdoc_setup --time=03:00:00 "$self" job "$run" setup)
        after "$setup"
        job=$(sbatch "${gpu[@]}" "${dep[@]}" --job-name=vietdoc_pilot --time=02:00:00 "$self" job "$run" pilot)
        echo "setup=$setup pilot=$job"
    else
        [[ -f $root/venv-vllm/.complete ]] || { echo "Run the pilot first" >&2; exit 1; }
        ask=$(sbatch "${gpu[@]}" --job-name=vietdoc_ask --time="${ASK_TIME:-2-00:00:00}" "$self" job "$run" ask)
        after "$ask"
        answer=$(sbatch "${gpu[@]}" "${dep[@]}" --job-name=vietdoc_answer --time="${ANSWER_TIME:-1-00:00:00}" \
            "$self" job "$run" answer)
        after "$answer"
        pack=$(sbatch "${cpu[@]}" "${dep[@]}" --job-name=vietdoc_package --time=01:00:00 "$self" job "$run" package)
        echo "ask=$ask answer=$answer package=$pack"
    fi
    exit 0
fi
[[ $mode == job && -n ${SLURM_JOB_ID:-} ]] || usage

cd "$src"
# Keep every download inside the project.
export UV_CACHE_DIR=$root/cache/uv UV_PYTHON_INSTALL_DIR=$root/cache/python
# A pyproject.toml above vietdoc/ overrides the transformers and tokenizers versions.
export UV_NO_CONFIG=1
export HF_HOME=$root/cache/hf HF_HUB_CACHE=$root/cache/hf/hub HF_DATASETS_CACHE=$root/cache/hf/datasets
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 VLLM_CACHE_ROOT=$root/cache/vllm VLLM_NO_USAGE_STATS=1
export PYTHONPATH=src PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf8 PATH=$root/bin:$PATH
build=b13171
tools=$root/tools/llama-$build
venv=$root/venv-vllm
python=$venv/bin/python
data=data/raw_datasets/vi_meta/$run

if [[ $stage == setup ]]; then
    tar=$root/data/inputs.tar
    [[ -f $tar ]] || { echo "Copy inputs.tar to $root/data first" >&2; exit 1; }
    echo "cafa9158e3ffa98e282a58e7909292b7f3fa87d0c34bfc7e58b86dcb5ee4f749  $tar" | sha256sum -c -
    # Never overwrite questions generated here.
    tar --skip-old-files -xf "$tar" -C "$root"
    [[ -e data/raw_datasets ]] || ln -s "$root/data/raw_datasets" data/raw_datasets
    [[ -f $data/passages.jsonl ]] || { echo "No passages for $run" >&2; exit 1; }

    if [[ ! -f $venv/.complete ]]; then
        rm -rf "$venv"
        uv venv --python 3.10 "$venv"
        uv pip install --python "$python" --no-deps -r scripts/requirements-vietdoc-data.txt
        "$python" -c 'import torch, vllm; print(torch.__version__, vllm.__version__)'
        touch "$venv/.complete"
    fi
    if [[ ! -f $tools/.ready ]]; then
        rm -rf "$tools"; mkdir -p "$tools"
        for name in "llama-$build-bin-ubuntu-cuda-12.8-x64" "cudart-llama-$build-bin-ubuntu-cuda-12.8-x64"; do
            # GitHub is very slow from the cluster, so prefer archives copied to cache/llama.
            archive=$root/cache/llama/$name.tar.gz
            [[ -f $archive ]] || { mkdir -p "$root/cache/llama"
                curl -fL --no-progress-meter --retry 8 --retry-all-errors -o "$archive.part" \
                    "https://github.com/ggml-org/llama.cpp/releases/download/$build/$name.tar.gz"
                mv "$archive.part" "$archive"; }
            tar -xzf "$archive" -C "$tools"
        done
        bash scripts/llama_private_glibc.sh "$tools" "$root/cache/llama/glibc.tgz" "$root/tools/glibc-noble"
        touch "$tools/.ready"
    fi
    "$python" - <<'PY'
import json, sys
from huggingface_hub import hf_hub_download, snapshot_download
sys.path.insert(0, ".")
from scripts.vi_meta.inventory import QWEN, checksum
from scripts.vi_meta.vietdoc import GEMMA
weights = hf_hub_download(GEMMA["repo"], GEMMA["file"], revision=GEMMA["revision"])
if checksum(weights) != GEMMA["sha256"]:
    raise SystemExit("Unexpected Gemma weights")
snapshot_download(QWEN, revision=json.load(open("configs/vi_meta_v4.json"))["models"][QWEN])
PY
    du -sh "$root"
    echo "SETUP OK"
    exit 0
fi

export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 GEMMA_SLOTS=${GEMMA_SLOTS:-12} VLLM_SEQS=${VLLM_SEQS:-24}
LLAMA_SERVER=$(find "$tools" -name llama-server -type f -print -quit)
[[ -n $LLAMA_SERVER ]] || { echo "llama-server not found in $tools" >&2; exit 1; }
export LLAMA_SERVER
libs=$(find "$tools" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
ask() { LD_LIBRARY_PATH="$libs" "$python" -u -m scripts.vi_meta.vietdoc ask --run "$run" "$@"; }
answer() { "$python" -u -m scripts.vi_meta.vietdoc answer --run "$run" "$@"; }

if [[ $stage != package ]]; then
    nvidia-smi
    log=$root/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID-gpu.csv
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > "$log" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
fi
case "$stage" in
pilot)
    marker=$(mktemp)
    ask --limit "$pilot"
    answer --limit 1024
    "$python" scripts/vi_meta/pilot_report.py "$data" "$marker" 1024
    rm -f "$marker"
    ;;
ask) ask ;;
answer) answer ;;
package) "$python" -u -m scripts.vi_meta.vietdoc package --run "$run" ;;
*) usage ;;
esac
echo "$stage OK"
