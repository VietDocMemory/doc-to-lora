"""Build source-linked Vietnamese hybrid-memory QA datasets."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

if __package__:
    from .prepare_vi_datasets import normalized
    from .vi_pipeline import ROOT, dataset_configs, load_env, required_env
else:
    from prepare_vi_datasets import normalized
    from vi_pipeline import ROOT, dataset_configs, load_env, required_env


QUAD = "taidng/UIT-ViQuAD2.0"
VIMQA = "nguyenlab/vimqa"
ENTERPRISE = "daudaudinang/vn-enterprise-rag-bench300"
SPLITS = ("train", "validation")
OUTPUT = ROOT / "data/raw_datasets"
SEED = 42
LONG_PAGES = 32
PILOT_LIMIT = 200


def titles(row):
    return row["context"]["title"]


def vimqa_pair(row, included):
    context = row["context"]
    gold = set(row["supporting_facts"]["title"])
    answer = normalized(row["answer"])
    if len(gold) < 2 or not gold <= {titles(row)[i] for i in included}:
        return []
    evidence = [
        {"title": title, "sentence_index": index}
        for title, index in zip(
            row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"], strict=True
        )
    ]
    for fact in evidence:
        sentences = context["sentences"][titles(row).index(fact["title"])]
        if not 0 <= fact["sentence_index"] < len(sentences):
            raise ValueError(f"Invalid VIMQA supporting sentence: {row['id']}")
    base = {"example_id": str(row["id"]), "corpus_answerable": True, "evidence": evidence}
    positive = {**base, "variant": "sufficient", "context_sufficient": True,
                "passage_indices": included, "removed_title": None}
    if not answer or answer in {"đúng", "không", "có", "sai", "yes", "no"}:
        return [positive]
    for title in sorted(gold):
        remaining = [i for i in included if titles(row)[i] != title]
        if any(answer in normalized(" ".join(context["sentences"][i])) for i in remaining):
            continue
        negative = {**base, "variant": "missing_support", "context_sufficient": False,
                    "passage_indices": remaining, "removed_title": title}
        return [positive, negative]
    return [positive]


def parquet(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def source_rows(download, repo, split):
    return parquet(download(repo, f"data/{split}-00000-of-00001.parquet"))


def build_probe(download, revisions):
    raw = {repo: {split: source_rows(download, repo, split) for split in SPLITS}
           for repo in (QUAD, VIMQA)}
    held_out = {normalized(row["title"]) for row in raw[QUAD]["validation"]}
    held_out.update(normalized(t) for row in raw[VIMQA]["validation"] for t in row["supporting_facts"]["title"])
    train_titles = set()
    datasets = {}
    for split in SPLITS:
        rows = []
        for row in raw[QUAD][split]:
            if split == "train" and normalized(row["title"]) in held_out:
                continue
            impossible = row["is_impossible"]
            answers = row["answers"]["text"] if row["answers"] else []
            if not impossible and not answers:
                continue
            if split == "train":
                train_titles.add(normalized(row["title"]))
            rows.append({
                "source_repo": QUAD, "source_revision": revisions[QUAD], "source_split": split,
                "example_id": str(row["id"]), "variant": "original",
                "context_sufficient": not impossible, "corpus_answerable": None if impossible else True,
                "passage_indices": [], "removed_title": None, "evidence": [],
            })
        for row in raw[VIMQA][split]:
            excluded = held_out if split == "train" else train_titles
            included = [i for i, title in enumerate(titles(row)) if normalized(title) not in excluded]
            variants = vimqa_pair(row, included)
            if variants and split == "train":
                train_titles.update(normalized(titles(row)[i]) for i in included)
            for variant in variants:
                rows.append({"source_repo": VIMQA, "source_revision": revisions[VIMQA],
                             "source_split": split, **variant})
        if not any(row["variant"] == "missing_support" for row in rows):
            raise ValueError(f"ViProbe {split} has no VIMQA missing-support pairs")
        counts = Counter((row["source_repo"].split("/")[-1], row["variant"]) for row in rows)
        print(f"ViProbe {split}: {dict(counts)}", flush=True)
        datasets[split] = rows
    return datasets


def enterprise_class(row):
    evidence = row.get("evidence")
    if not row["answerable"] or (row.get("qc") or {}).get("oracle_text_correct") is not True or not evidence:
        return None
    if any(not isinstance(item.get("page"), int) or not item.get("doc_id")
           or "sheet" in item or "cell" in item for item in evidence):
        return None
    refs = {(item["doc_id"], item["page"]) for item in evidence}
    docs = {doc for doc, _ in refs}
    category, retrieval = row["category"], row["retrieval_type"]
    if category in {"single", "needle"} and retrieval in {"exact_lookup", "paraphrase"} and len(refs) == 1:
        return "ViLongSingleHop"
    if category == retrieval == "multi_hop" and len(docs) >= 2:
        return "ViLongMultiHop"
    return None


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def build_enterprise(download, revision):
    counts = {row["doc_id"]: row["pages"] for row in jsonl(download(ENTERPRISE, "manifest.jsonl"))}
    pages = set()
    for row in jsonl(download(ENTERPRISE, "pages.jsonl")):
        if row.get("source") == "text_layer" and row.get("text", "").strip():
            pages.add((row["doc_id"], row["page"]))
    samples = {"ViLongSingleHop": [], "ViLongMultiHop": []}
    seen = set()
    for qa in jsonl(download(ENTERPRISE, "questions/questions.jsonl")):
        subset = enterprise_class(qa)
        if not subset:
            continue
        refs = {(e["doc_id"], e["page"]) for e in qa["evidence"]}
        docs = sorted({doc for doc, _ in refs})
        if not refs <= pages or max(counts.get(doc, 0) for doc in docs) < LONG_PAGES:
            continue
        key = (normalized(qa["question"]), tuple(sorted(refs)))
        if key in seen:
            continue
        seen.add(key)
        samples[subset].append({
            "source_repo": ENTERPRISE, "source_revision": revision, "example_id": qa["qid"],
            "category": qa["category"], "retrieval_type": qa["retrieval_type"],
            "document_ids": docs, "document_pages": [counts[doc] for doc in docs],
            "evidence": [{"doc_id": doc, "page": page} for doc, page in sorted(refs)],
        })
    rng = random.Random(SEED)
    for subset, rows in samples.items():
        if not rows:
            raise ValueError(f"{subset} has no eligible Enterprise benchmark questions")
        rows.sort(key=lambda row: row["example_id"])
        rng.shuffle(rows)
        del rows[PILOT_LIMIT:]
        print(f"{subset} test: {len(rows)} QA, categories {dict(Counter(row['category'] for row in rows))}", flush=True)
    return {subset: {"test": rows} for subset, rows in samples.items()}


def export(subsets, output):
    import pyarrow.parquet as pq
    import pyarrow as pa

    files = {}
    for name, splits in subsets.items():
        for split, rows in splits.items():
            relative = f"vi_data/{name}/{split}/data.parquet"
            dest = output / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".tmp")
            if name == "ViProbe":
                schema = pa.schema([
                    ("source_repo", pa.string()), ("source_revision", pa.string()),
                    ("source_split", pa.string()), ("example_id", pa.string()), ("variant", pa.string()),
                    ("context_sufficient", pa.bool_()), ("corpus_answerable", pa.bool_()),
                    ("passage_indices", pa.list_(pa.int64())), ("removed_title", pa.string()),
                    ("evidence", pa.list_(pa.struct([("title", pa.string()), ("sentence_index", pa.int64())]))),
                ])
                table = pa.Table.from_pylist(rows, schema=schema)
            else:
                table = pa.Table.from_pylist(rows)
            pq.write_table(table, temp)
            temp.replace(dest)
            files[relative] = dest
    return files


def publish_indexes(files):
    """Publish source IDs and labels to the public project repository."""
    from huggingface_hub import CommitOperationAdd, DatasetCard, HfApi, hf_hub_download

    repo = f"{required_env('HF_USERNAME')}/{required_env('HF_DATASET_REPO')}"
    api = HfApi(token=required_env("HF_TOKEN"))
    info = api.dataset_info(repo)
    repo = info.id  # Use the canonical name even if an environment variable contains an old alias.
    paths = set(api.list_repo_files(repo, repo_type="dataset", revision=info.sha))
    card = DatasetCard.load(hf_hub_download(repo, "README.md", repo_type="dataset", revision=info.sha, token=api.token))
    card.data["configs"] = dataset_configs(card.data.get("configs") or [], paths | files.keys())
    marker = "<!-- vietnamese-hybrid-eval -->"
    if marker not in card.text:
        card.text += "\n\n" + marker + "\n" + (ROOT / "docs/vi-hybrid-data-card.md").read_text(encoding="utf-8")
    ops = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(file)) for path, file in files.items()]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card).encode("utf-8")))
    commit = api.create_commit(repo, repo_type="dataset", parent_commit=info.sha, operations=ops,
                               commit_message="Add Vietnamese probe and long-document QA indexes")
    after = api.dataset_info(repo)
    assert after.sha == commit.oid and after.private == info.private
    assert set(files) <= set(api.list_repo_files(repo, repo_type="dataset", revision=after.sha))
    print(commit.commit_url)


def main():
    from huggingface_hub import HfApi, hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    load_env()
    api = HfApi()
    revisions = {repo: api.dataset_info(repo).sha for repo in (QUAD, VIMQA, ENTERPRISE)}

    def download(repo, path):
        return hf_hub_download(repo, path, repo_type="dataset", revision=revisions[repo])

    sets = {"ViProbe": build_probe(download, revisions)}
    sets.update(build_enterprise(download, revisions[ENTERPRISE]))
    files = export(sets, args.output)
    for file in files.values():
        print(f"{file}: sha256={sha256(file.read_bytes()).hexdigest()}")
    if args.publish:
        publish_indexes(files)


if __name__ == "__main__":
    main()
