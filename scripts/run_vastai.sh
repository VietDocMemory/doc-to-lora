#!/usr/bin/env bash
set -euo pipefail

usage() { echo "Usage: bash scripts/run_vastai.sh --stage vietdoc|pilot|full [--smoke-only]"; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# -lt 2 || $# -gt 3 || $1 != --stage ]]; then usage >&2; exit 2; fi
stage=$2
smoke_only=false
if [[ $# == 3 ]]; then
    if [[ $3 != --smoke-only ]]; then usage >&2; exit 2; fi
    smoke_only=true
fi
needs_hub=true
case "$stage" in
    # Self-contained: data comes from vietdoc_v1.tar, results stay on this machine.
    vietdoc) config=configs/qwen_4b_d2l_vietdoc.yaml; subset=; needs_hub=false ;;
    pilot) config=configs/qwen_4b_d2l_vi_viquad_pilot.yaml; subset=viquad_only ;;
    full) config=configs/qwen_4b_d2l_vi.yaml; subset=full ;;
    *) usage >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$PWD
session="d2l-vi-$stage"
lock=".vast-launch.lock"
command -v flock >/dev/null
exec 9>"$lock"
flock -n 9 || { echo "Another $stage launcher is running" >&2; exit 1; }

if ! $smoke_only && ! command -v tmux >/dev/null; then
    if (( EUID == 0 )); then
        apt-get update
        apt-get install -y tmux
    else
        sudo apt-get update
        sudo apt-get install -y tmux
    fi
fi
for active in d2l-vi-pilot d2l-vi-full d2l-vi-vietdoc; do
    if tmux -L "$active" has-session -t "=$active" 2>/dev/null; then
        echo "Training session already active: tmux -L $active attach -t $active"
        exit 0
    fi
done

if [[ $stage == vietdoc ]]; then
    data=data/raw_datasets/self_gen/Qwen/Qwen3-4B-Instruct-2507/vi_meta_vietdoc_v1
    [[ -f $data/SHA256SUMS ]] || { echo "Unpack vietdoc_v1.tar in $root first" >&2; exit 1; }
    (cd "$data" && sha256sum --quiet -c SHA256SUMS)
fi

nvidia-smi
mkdir -p "${HF_HOME:-$HOME}"
df -h "$root" "${HF_HOME:-$HOME}"
min_disk_gib=${D2L_MIN_DISK_GIB:-60}
for disk_path in "$root" "${HF_HOME:-$HOME}"; do
    free_kib=$(df -Pk -- "$disk_path" | awk 'END { print $4 }')
    (( free_kib >= min_disk_gib * 1024 * 1024 )) || {
        echo "Need ${min_disk_gib} GiB free on the filesystem for $disk_path." >&2
        exit 1
    }
done

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv sync --locked --inexact --python 3.10
python="$root/.venv/bin/python"
# Match install.sh: the upstream lockfile omits Transformers' tokenizer wheel.
uv pip install --python "$python" tokenizers==0.21.0
if ! "$python" -c 'import torch; assert torch.version.cuda == "12.4", torch.version.cuda'; then
    uv pip install --python "$python" --reinstall --no-deps --torch-backend=cu124 \
        torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
fi
if ! "$python" -c 'import flash_attn'; then
    uv pip install --python "$python" --no-deps \
        'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
fi
"$python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA and native BF16 required"; print(torch.cuda.get_device_name())'

# Parse .env as data and pass secrets through the environment, never CLI arguments.
set +x
dotenv_exports=$(D2L_SMOKE_ONLY="$smoke_only" D2L_NEEDS_HUB="$needs_hub" "$python" - <<'PY'
from dotenv import dotenv_values
import os
import shlex

values = dotenv_values(".env", interpolate=False) if os.path.isfile(".env") else {}
hub = os.environ["D2L_NEEDS_HUB"] == "true"
required = {"HF_USERNAME", "HF_DATASET_REPO"} if hub else set()
if hub and os.environ["D2L_SMOKE_ONLY"] != "true":
    required.update(("HF_TOKEN", "HF_MODEL_REPO", "TRACKIO_SPACE_ID"))
for key in ("HF_TOKEN", "HF_USERNAME", "HF_DATASET_REPO", "HF_MODEL_REPO",
            "TRACKIO_SPACE_ID", "TRACKIO_PROJECT"):
    value = os.environ.get(key, values.get(key))
    if not value and key == "TRACKIO_PROJECT":
        value = "d2l-vietnamese"
    if not value:
        if key in required:
            raise SystemExit(f"Set {key} in .env or the environment")
        continue
    print(f"export {key}={shlex.quote(value)}")
PY
)
eval "$dotenv_exports"
unset dotenv_exports
if $needs_hub && ! $smoke_only; then
    "$python" scripts/check_local_credentials.py --no-ssh
fi

checkpoint=qwen_4b_d2l/checkpoint-20000/pytorch_model.bin
hf="$root/.venv/bin/hf"
"$hf" download SakanaAI/doc-to-lora qwen_4b_d2l/args.yaml "$checkpoint" --local-dir "$root"
if $needs_hub; then
DATASET_SUBSET="$subset" "$python" - <<'PY'
from hashlib import sha256
from huggingface_hub import HfApi, hf_hub_download
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import shutil

repo = f"{os.environ['HF_USERNAME']}/{os.environ['HF_DATASET_REPO']}"
info = HfApi().dataset_info(repo)
repo = info.id
print(f"Downloading {os.environ['DATASET_SUBSET']} from {repo}@{info.sha}", flush=True)
for split in ("train", "validation"):
    filename = f"vi_data/{os.environ['DATASET_SUBSET']}/{split}/data.parquet"
    local = Path("data/raw_datasets") / filename
    local.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(repo, filename, revision=info.sha, repo_type="dataset")
    checksum = sha256()
    with open(downloaded, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    digest = checksum.hexdigest()
    marker = local.with_suffix(".sha256")
    if not local.exists() or not marker.exists() or marker.read_text().strip() != digest:
        with NamedTemporaryFile(dir=local.parent, delete=False) as out, open(downloaded, "rb") as source:
            shutil.copyfileobj(source, out)
        Path(out.name).replace(local)
        marker.write_text(digest)
PY
fi

run_id="$stage-$(date -u +%Y%m%dT%H%M%SZ)"
logs="$root/train_outputs/vast"
mkdir -p "$logs"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv -l 2 \
    > "$logs/$run_id-smoke-vram.csv" 9>&- &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
smoke_eval=(--eval_strategy=no)
if [[ $stage == vietdoc ]]; then
    smoke_eval=(--eval_strategy=steps --eval_steps=20 --max_val_samples_per_ds=32)
fi
"$python" -u train.py --config="$config" \
    --max_steps=20 "${smoke_eval[@]}" --save_strategy=no --push_to_hub=false \
    --report_to=none --logging_steps=1 --logging_nan_inf_filter=false \
    --logging_dir="runs/${run_id}-smoke" \
    2>&1 | tee "$logs/$run_id-smoke.log"
"$python" - "$logs/$run_id-smoke.log" <<'PY'
from math import isfinite
from pathlib import Path
import re
import sys

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
values = re.findall(r"""(?:['"]loss['"]|\btrain_loss)\s*[:=]\s*([^\s,}]+)""", log)
if not values or not all(isfinite(float(value)) for value in values):
    raise SystemExit("Smoke test did not report a finite training loss.")
PY
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
trap - EXIT
if $smoke_only; then
    echo "Smoke test passed. Log: $logs/$run_id-smoke.log"
    echo "VRAM log: $logs/$run_id-smoke-vram.csv"
    exit 0
fi

# tmux receives the current environment when a dedicated server is started.
# Keep all secrets out of its command line and out of the training config.
printf -v command '%q ' "$python" -u train.py "--config=$config" "--logging_dir=runs/$run_id"
printf -v logfile '%q' "$logs/$run_id.log"
tmux -L "$session" -f /dev/null new-session -d -s "$session" -c "$root" \
    "bash -o pipefail -c $(printf '%q' "$command 2>&1 | tee $logfile")" 9>&-
echo "Attach: tmux -L $session attach -t $session"
echo "Training log: $logs/$run_id.log"
