import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET_NAMES = {
    "viquad_only": "ViQuAD2.0",
    "full": "ViSingleMultiHop",
    "ViSingleHop": "ViSingleHop",
    "ViProbe": "ViProbe",
    "ViLongSingleHop": "ViLongSingleHop",
    "ViLongMultiHop": "ViLongMultiHop",
    "vi_loong": "vi_loong",
}


def load_env():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", interpolate=False)


def required_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} in .env or the environment")
    return value


def private_dataset():
    from huggingface_hub import HfApi

    repo = f"{required_env('HF_USERNAME')}/{required_env('HF_DATASET_REPO')}"
    api = HfApi(token=required_env("HF_TOKEN"))
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo).private:
        raise ValueError(f"Refusing to upload to public dataset repo {repo}")
    return api, repo


def dataset_configs(previous, available):
    managed = DATASET_NAMES.keys() | set(DATASET_NAMES.values())
    configs = [config for config in previous if config["config_name"] not in managed]
    for folder, name in DATASET_NAMES.items():
        splits = []
        for split in ("train", "validation", "test"):
            path = f"vi_data/{folder}/{split}/data.parquet"
            if path in available:
                splits.append({"split": split, "path": path})
        if splits:
            configs.append({"config_name": name, "data_files": splits})
    return configs


def publish_dataset_files(files, message):
    from huggingface_hub import CommitOperationAdd, DatasetCard, hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    api, repo = private_dataset()
    for attempt in range(3):
        revision = api.dataset_info(repo).sha
        existing = set(api.list_repo_files(repo, repo_type="dataset", revision=revision))
        if "README.md" in existing:
            card = DatasetCard.load(hf_hub_download(
                repo, "README.md", repo_type="dataset", revision=revision, token=api.token,
            ))
        else:
            card = DatasetCard(
                "---\nlanguage: vi\n---\n"
                "# Vietnamese Doc-to-LoRA\n\n"
                "Training QA sources: [UIT-ViQuAD 2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0), "
                "[VIMQA](https://aclanthology.org/2022.lrec-1.700/), and "
                "[ViHERMES](https://github.com/ura-hcmut/ViHERMES) "
                "(Nguyen et al., *ViHERMES: A Graph-Grounded Multihop Question Answering Benchmark and "
                "System for Vietnamese Healthcare Regulations*, ACIIDS 2026). Source licenses apply.\n\n"
                "`ViQuAD2.0/test` has hidden labels. `vi_loong/test` translates the "
                "[official Loong benchmark](https://github.com/MozerWang/Loong); its answers are "
                "JSON-encoded columns and inferred evidence is a lexical estimate, not gold annotation.\n"
            )
        available = existing | files.keys()
        card.data["configs"] = dataset_configs(card.data.get("configs") or [], available)
        card.text = card.text.replace("`viquad_only/test` has hidden labels", "`ViQuAD2.0/test` has hidden labels")
        if any(path.startswith("vi_data/ViSingleHop/") for path in available) and "### ViSingleHop" not in card.text:
            card.text += (
                "\n\n### ViSingleHop\n\n"
                "Combines UIT-ViQuAD 2.0 with reviewed single-hop questions from "
                "[UIT-ViNewsQA](https://arxiv.org/abs/2006.11138). "
                "Contains train and validation only.\n"
            )
        operations = [
            CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(local))
            for path, local in files.items()
        ]
        operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card).encode()))
        try:
            api.create_commit(repo, repo_type="dataset", parent_commit=revision,
                              operations=operations, commit_message=message)
            return
        except HfHubHTTPError as exc:
            if attempt == 2 or exc.response is None or exc.response.status_code not in {409, 412}:
                raise
