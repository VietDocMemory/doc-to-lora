"""Inspect tiered benchmark schemas and test access without bulk downloads."""

from concurrent.futures import ThreadPoolExecutor
import json

if __package__:
    from .vi_pipeline import load_env, required_env
else:
    from vi_pipeline import load_env, required_env


SOURCES = (
    ("ntphuc149/ViBidLQA", None, {}),
    ("ntphuc149/ViBidLQA_v1", None, {}),
    ("NamSyntax/Vietnamese-Legal-QA-RAG", None, {}),
    ("ura-hcmut/ViHERMES", None, {"data_files": {"test": "data/test.parquet"}}),
    ("DANGDOCAO/GeneratingQuestions", "default", {"data_files": {"train": "HVU_QA/40k_train.json"}}),
    ("Dainn98/ViSecQA", None, {"data_files": {"test": "test_set/test_set.json"}}),
    ("sailor2/Vietnamese_RAG", "BKAI_RAG", {}),
    ("HienNGuit/Domain-ViWikiQA", None, {}),
    ("namviet157/VietDoc", "ViQuAD2.0", {}),
    ("taidng/UIT-ViQuAD2.0", None, {}),
    ("google/xtreme", None, {"revision": "refs/convert/parquet", "data_files": {
        "test": "MLQA.vi.vi/test/0000.parquet", "validation": "MLQA.vi.vi/validation/0000.parquet"}}),
    ("bigai-nlco/LooGLE", "shortdep_qa", {}),
    ("PatronusAI/financebench", None, {}),
    ("rajpurkar/squad_v2", None, {}),
    ("google/xtreme", None, {"revision": "refs/convert/parquet", "data_files": {
        "test": "MLQA.en.en/test/0000.parquet", "validation": "MLQA.en.en/validation/0000.parquet"}}),
    ("allenai/qasper", None, {"revision": "refs/convert/parquet"}),
    ("google-research-datasets/natural_questions", None, {}),
    ("daudaudinang/vn-enterprise-rag-bench300", None,
     {"data_files": {"test": "questions/questions.jsonl"}}),
)


def shape(value, depth=0):
    if depth == 4:
        return type(value).__name__
    if isinstance(value, dict):
        return {key: shape(child, depth + 1) for key, child in value.items()}
    if isinstance(value, list):
        return [shape(value[0], depth + 1)] if value else []
    return type(value).__name__


def inspect(source, token):
    from datasets import load_dataset, load_dataset_builder
    from pathlib import Path
    from huggingface_hub import HfApi, hf_hub_download

    repo, config, options = source
    result = {"repo": repo, "config": config}
    try:
        info = HfApi(token=token).dataset_info(repo, revision=options.get("revision"))
        result["revision"] = info.sha
        options = {**options, "revision": info.sha}
        builder = load_dataset_builder(repo, config, token=token, **options)
        splits = builder.info.splits or {}
        result["splits"] = {str(k): splits[k].num_examples for k in splits}
        result["columns"] = list(builder.info.features or ())
        if options.get("data_files"):
            result["data_files"] = options["data_files"]
        if repo == "DANGDOCAO/GeneratingQuestions":
            # The release is a nested SQuAD JSON document with a UTF-8 BOM.
            path = hf_hub_download(repo, options["data_files"]["train"], repo_type="dataset",
                                   revision=info.sha, token=token)
            with Path(path).open(encoding="utf-8-sig") as stream:
                data = json.load(stream)
            article = data["data"][0]
            paragraph = article["paragraphs"][0]
            result["first_row"] = {"train": shape({
                "title": article["title"], "context": paragraph["context"],
                **paragraph["qas"][0],
            })}
        else:
            data = load_dataset(repo, config, token=token, streaming=True, **options)
            result["first_row"] = {str(split): shape(next(iter(rows), {}))
                                   for split, rows in data.items()}
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}".replace(token, "[redacted]")[:1200]
    return result


def main():
    load_env()
    token = required_env("HF_TOKEN")
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = pool.map(lambda source: inspect(source, token), SOURCES)
        for result in results:
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
