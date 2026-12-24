"""Lock all input files. Neither model weights nor translation jobs are opened."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

CONFIG = Path("configs/vi_meta_sources.json")
RAW = Path("data/raw_datasets")
QWEN = "Qwen/Qwen3-4B-Instruct-2507"


def run_dir(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid run name")
    return RAW / "vi_meta" / name


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        for row in lines:
            f.write((json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode())
    tmp.replace(path)


def save(path, obj):
    atomic(path, [obj])


def read_rows(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def write_shard(path, rows, signature):
    atomic(path, rows)
    sha = checksum(path)
    save(path.with_suffix(".receipt"), [signature, sha])
    return sha


def cached(path, signature):
    receipt = path.with_suffix(".receipt")
    return path.is_file() and receipt.is_file() and load(receipt) == [signature, checksum(path)]


def aliases(originals, translations):
    keys = {}
    for r in originals:
        sha = hashlib.sha256(r["context"].encode()).hexdigest()
        key = f'{r["task"]}:{r["id"]}'
        if key in keys:
            raise ValueError("duplicate LooGLE task/id")
        keys[key] = sha
        for col in ("doc_id", "url"):
            if r.get(col) is not None:
                keys[f'{col}:{r[col]}'] = sha
    for r in translations:
        sha = keys.get(f'{r["task"]}:{r["id"]}')
        if not sha or any(keys.get(f'{col}:{r[col]}') != sha for col in ("doc_id", "url")
                          if r.get(col) is not None):
            raise ValueError("unresolved LooGLE alias")
    return keys


def pilot_evidence(state, config):
    return (state.get("global_step") == state.get("max_steps") == config.get("max_steps") == 3000
            and config.get("train_ds_names") == ["vi_data/viquad_only/train/data.parquet"])


def snapshot(root, sources, translation, *, fetch=False):
    import yaml
    from huggingface_hub import hf_hub_download
    files, missing, issues = {}, [], []
    locks = load(CONFIG.with_name("vi_meta_local.json"))

    def add(key, path, role, revision, expected=None):
        if not path.is_file():
            missing.append(key)
            return
        sha = checksum(path)
        if expected and sha != expected:
            issues.append(key)
        files[key] = dict(path=str(path.resolve()), sha256=sha, role=role, revision=revision)

    for key, item in locks.items():
        path = root / item["path"]
        add(key, path, item["role"], item["revision"], item["sha256"])
        if key in files and "qa" in item:
            with path.open("rb") as f:
                if sum(1 for _ in f) != item["qa"]:
                    issues.append(key)
    try:
        state = Path(hf_hub_download("namviet157/qwen-4b-d2l-vietnamese",
            "pilot/checkpoint-3000/trainer_state.json", revision=sources["checkpoint"]["revision"],
            local_files_only=not fetch))
        config = root/"configs/qwen_4b_d2l_vi_viquad_pilot.yaml"
        confirmed = (config.is_file() and checksum(state) ==
                     "6d3cd30a28d7a5af5b6a654f50fa9670cf414ac1b096c03f08d4012f116dc103"
                     and pilot_evidence(load(state), yaml.safe_load(config.read_text(encoding="utf8"))))
    except (OSError, RuntimeError):
        confirmed = False
    if not confirmed or files.get("legacy/viquad_only/train", {}).get("sha256") != sources["pilot_sha256"]:
        issues.append("pilot")
    for name, meta in sources["sources"].items():
        for split in meta.get("splits", meta.get("counts")):
            key = f"{name}/{split}"
            try:
                path = Path(hf_hub_download(meta["repo"], meta["template"].format(split),
                            revision=meta["revision"], repo_type="dataset", local_files_only=not fetch))
            except (OSError, RuntimeError) as exc:
                missing.append(key)
                print(key, type(exc).__name__)
                continue
            role = "candidate" if split == "train" or name == "wikipedia" else "reserved"
            add(key, path, role, meta["revision"])
    counts = sources["sources"]["loogle"]["counts"]

    def records(translated):
        for task, count in counts.items():
            key = f"translated/{task}" if translated else f"loogle/{task}"
            if key not in files:
                continue
            n = 0
            for r in read_rows(files[key]["path"]):
                if r["task"] != task:
                    raise ValueError("wrong task")
                n += 1
                yield r
            if not translated and n != count:
                issues.append(key)
            if translated and checksum(files[key]["path"]) != files[key]["sha256"]:
                issues.append(key)

    for task in counts:
        add(f"translated/{task}", translation / f"{task}.jsonl", "reserved", "local")
    keys = {}
    if all(f"loogle/{name}" in files for name in counts):
        try:
            keys = aliases(records(False), records(True))
            if len(set(keys.values())) != 772:
                issues.append("loogle document count")
        except (KeyError, ValueError) as exc:
            issues.append(str(exc))
    return dict(files=files, loogle_keys=keys, missing=missing, unverified=issues, pilot_confirmed=confirmed,
                ready=not missing and not issues, config=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--fetch", action="store_true")
    parser.add_argument("--run", required=True)
    parser.add_argument("--translation", type=Path, default=Path("../loogle-vi-work/loogle-vi"))
    args = parser.parse_args()
    root = run_dir(args.run)
    m = snapshot(Path("."), load(CONFIG), args.translation, fetch=args.fetch)
    path = root / "manifest.json"
    if path.exists() and load(path)["ready"] and load(path) != m:
        raise SystemExit("Frozen snapshot changed; use a new run name")
    save(path, m)
    print(path, len(m["files"]), "files", {k: m[k] for k in ("missing", "unverified", "ready")})


if __name__ == "__main__":
    main()
