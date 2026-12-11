"""Normalize Vietnamese QA, check the training token budgets, and publish Parquet."""

import argparse
import csv
import json
import os
import random
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

if __package__:
    from .vi_pipeline import ROOT, load_env, publish_dataset_files
else:
    from vi_pipeline import ROOT, load_env, publish_dataset_files


MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REFUSAL = "Dựa trên thông tin được cung cấp trong ngữ cảnh, không có đủ dữ liệu để trả lời câu hỏi này."
SPLITS = ("train", "validation")
SEED = 42
HERMES_CONTEXT = re.compile(
    r"\[CONTEXT\s+\d+\]\s*\nID:\s*([^\n]+)\nTitle:\s*([^\n]+)\nBody:\s*\n"
    r"(.*?)(?=\n\[CONTEXT\s+\d+\]|\Z)",
    re.S,
)


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def qa_row(context, pairs):
    return dict(context=context, prompts=[q for q, _ in pairs], responses=[a for _, a in pairs])


def emit(context, pairs, split):
    if split == "train":
        return [qa_row(context, pairs)]
    return [qa_row(context, [pair]) for pair in pairs]


def group_viquad(rows, split):
    grouped = defaultdict(list)
    unlabeled = []
    for row in rows:
        if split == "test" and row["answers"] is None and not row["is_impossible"]:
            unlabeled.append(dict(context=row["context"].strip(), prompts=[row["question"]], responses=[]))
            continue
        answer = REFUSAL if row["is_impossible"] else row["answers"]["text"][0]
        grouped[row["context"].strip()].append((row["question"], answer))
    return [item for context, pairs in grouped.items() for item in emit(context, pairs, split)] + unlabeled


def group_vinewsqa(data, reviewed_ids, split):
    grouped = defaultdict(list)
    found = set()
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                key = str(qa["id"])
                if key not in reviewed_ids:
                    continue
                if key in found:
                    raise ValueError(f"Duplicate ViNewsQA ID in {split}: {key}")
                found.add(key)
                for answer in qa["answers"]:
                    text, start = answer["text"], answer["answer_start"]
                    if text.strip() and start >= 0 and context[start:start + len(text)] == text:
                        grouped[context.strip()].append((qa["question"], text))
                        break
                else:
                    raise ValueError(f"ViNewsQA {split} QA {key} lacks a valid source answer span")
    if found != reviewed_ids:
        raise ValueError(f"Unknown ViNewsQA IDs in {split}: {sorted(reviewed_ids - found)[:10]}")
    return [row for context, pairs in grouped.items() for row in emit(context, pairs, split)]


def load_single_hop_news(directory, review_path):
    if not review_path.is_file():
        raise FileNotFoundError(
            f"Missing {review_path}. Supply a JSON object with reviewed single-hop "
            "question IDs for train and validation; ViNewsQA also contains multi-sentence QA."
        )
    review = json.loads(review_path.read_text(encoding="utf-8-sig"))
    if not isinstance(review, dict) or set(review) != set(SPLITS):
        raise ValueError("ViNewsQA review file must have exactly train and validation keys")
    for split in SPLITS:
        ids = review[split]
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids):
            raise ValueError(f"Expected a nonempty list of reviewed ViNewsQA IDs for {split}")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate reviewed ViNewsQA IDs for {split}")
    validation = directory / "validation.json"
    if not validation.is_file():
        validation = directory / "dev.json"
    result = {}
    for split, file in zip(SPLITS, (directory / "train.json", validation), strict=True):
        if not file.is_file():
            raise FileNotFoundError(f"Missing the official ViNewsQA {split} file: {file}")
        data = json.loads(file.read_text(encoding="utf-8-sig"))
        result[split] = group_vinewsqa(data, set(review[split]), split)
    return result


def split_document_groups(records):
    """Keep connected components of QA sharing any source document together."""
    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for documents, _ in records:
        anchor, *others = sorted(documents)
        for doc in others:
            parents[root(doc)] = root(anchor)
    groups = defaultdict(list)
    for documents, row in records:
        groups[root(min(documents))].append(row)
    components = list(groups.values())
    if len(components) < 2:
        raise ValueError("ViHERMES has fewer than two disjoint source-document groups")
    size = min(len(components) - 1, max(1, round(0.15 * len(components))))
    rng = random.Random(SEED)
    # Keep 15% of components. Among deterministic samples prefer a QA row count
    # near 15%, so one very large connected component cannot dominate validation.
    candidates = (rng.sample(range(len(components)), size) for _ in range(256))
    validation_indices = set(min(candidates, key=lambda ids: abs(
        sum(len(components[i]) for i in ids) - len(records) * 0.15
    )))
    return tuple([
        row for i, component in enumerate(components) if (i in validation_indices) == is_validation
        for row in component
    ] for is_validation in (False, True))


class TokenBudget:
    def __init__(self, config):
        import yaml
        from transformers import AutoTokenizer
        from ctx_to_lora.data.chunking import chunk_counts
        from ctx_to_lora.data.definitions import CTX_AFFIXES

        settings = yaml.safe_load(config.read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.tokenizer.chat_template = (
            (ROOT / "chat_templates" / f"{MODEL}.jinja")
            .read_text(encoding="utf-8").replace("    ", "").replace("\n", "")
        )
        self.counts = chunk_counts
        self.affixes = CTX_AFFIXES[MODEL]
        self.chunk_size = settings["max_ctx_chunk_len"]
        self.chunk_cap = settings["max_ctx_chunk_num"]
        self.packed_limit = settings["max_packed_ctx_len"]
        self.qa_limit = min(settings["max_qas_len"], settings["max_packed_inp_len"])
        affix_len = sum(map(len, self.affixes.values()))
        self.payload_limit = min(
            self.chunk_cap * self.chunk_size, self.packed_limit
        ) - self.chunk_cap * affix_len

    @lru_cache(maxsize=18000)
    def text_tokens(self, value):
        return len(self.tokenizer.encode(value, add_special_tokens=False))

    @lru_cache(maxsize=12000)
    def fits(self, context):
        ids = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": ""}, {"role": "user", "content": context.strip()}],
            tokenize=True, add_generation_prompt=True, add_special_tokens=False, return_dict=False,
        )
        prefix, suffix = self.affixes["prefix"], self.affixes["suffix"]
        if ids[:len(prefix)] != prefix or ids[-len(suffix):] != suffix:
            raise ValueError("Qwen chat template does not match the training loader's affixes")
        return bool(self.counts(
            len(ids), self.chunk_size, min(self.chunk_cap, self.packed_limit // self.chunk_size),
            len(prefix), len(suffix),
        ))

    @lru_cache(maxsize=24000)
    def qa_fits(self, prompt, answer):
        ids = self.tokenizer.apply_chat_template([
            {"role": "system", "content": ""},
            {"role": "user", "content": prompt.strip()},
            {"role": "assistant", "content": answer},
        ], tokenize=True, add_generation_prompt=False, add_special_tokens=False, return_dict=False)
        return bool(prompt.strip() and answer.strip()) and len(ids) <= self.qa_limit


def parquet_rows(repo, filename):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    return pq.read_table(hf_hub_download(repo, filename, repo_type="dataset")).to_pylist()


def remote_split(repo, split):
    return parquet_rows(repo, f"data/{split}-00000-of-00001.parquet")


def filter_budget(rows, budget):
    result = []
    for row in rows:
        if not budget.fits(row["context"]):
            continue
        pairs = [(q, a) for q, a in zip(row["prompts"], row["responses"]) if budget.qa_fits(q, a)]
        if pairs:
            result.append(qa_row(row["context"], pairs))
    return result


def fit_viquad(rows, budget):
    """Keep every QA, taking an evidence-containing window only when necessary."""
    result = []
    cropped = 0
    for row in rows:
        context = row["context"]
        if not budget.fits(context):
            offsets = budget.tokenizer(context, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            spans = []
            for answer in row["responses"]:
                if answer == REFUSAL:
                    continue
                start = context.find(answer)
                if start < 0:
                    raise ValueError("An overlength ViQuAD context lacks an extractive answer span")
                spans.append((start, start + len(answer)))
            first = min((a for a, _ in spans), default=0)
            last = max((b for _, b in spans), default=0)
            begin = next(index for index, (_, end) in enumerate(offsets) if end > first)
            end = next((index for index, (start, _) in enumerate(offsets) if start >= last), len(offsets))
            limit = budget.payload_limit
            while limit >= max(1, end - begin):
                left = max(0, min(begin - max(0, limit - (end - begin)) // 2, len(offsets) - limit))
                right = min(left + limit, len(offsets)) - 1
                context_window = context[offsets[left][0]:offsets[right][1]]
                if budget.fits(context_window) and all(answer in context_window for answer in row["responses"] if answer != REFUSAL):
                    context = context_window
                    cropped += 1
                    break
                limit -= 1
            else:
                raise ValueError("ViQuAD answer spans cannot fit together in a formatted context")
        if any(not budget.qa_fits(q, a) for q, a in zip(row["prompts"], row["responses"], strict=True)):
            raise ValueError("A ViQuAD QA pair exceeds the formatted input budget")
        result.append({**row, "context": context})
    if cropped:
        print(f"Preserved all QA by windowing {cropped} overlength ViQuAD context(s)")
    return result


def vimqa_groups(rows, budget):
    groups = {}
    for row in rows:
        titles = set(row["supporting_facts"]["title"])
        context = row["context"]
        paragraphs = dict(zip(context["title"], map(tuple, context["sentences"]), strict=True))
        if not titles or not titles <= paragraphs.keys():
            raise ValueError(f"Missing VIMQA supporting paragraph: {row['id']}")
        for title, index in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"], strict=True):
            if not 0 <= index < len(paragraphs[title]):
                raise ValueError(f"Invalid VIMQA evidence index: {row['id']}")
        key = tuple(sorted((title, paragraphs[title]) for title in titles))
        pairs, distractors = groups.setdefault(key, ({}, set()))
        if budget.qa_fits(row["question"], row["answer"]):
            pairs.setdefault(normalized(row["question"]), (row["question"], row["answer"]))
        distractors.update((title, text) for title, text in paragraphs.items() if title not in titles)
    return groups


def render_paragraphs(paragraphs):
    return "\n\n".join(f"{title}\n{' '.join(sentences)}" for title, sentences in paragraphs)


def vimqa(budget):
    groups = {
        split: vimqa_groups(remote_split("nguyenlab/vimqa", split), budget)
        for split in SPLITS
    }
    out = {split: [] for split in SPLITS}
    train_contexts = set()
    train_paragraph_sets = set()
    rng = random.Random(SEED)
    for split, grouped in groups.items():
        for gold, (pairs, distractors) in grouped.items():
            if not pairs or not budget.fits(render_paragraphs(gold)):
                continue
            candidates = sorted(distractors)
            rng.shuffle(candidates)
            selected = list(gold)
            remaining = budget.payload_limit - budget.text_tokens(render_paragraphs(gold))
            for paragraph in candidates:
                size = budget.text_tokens("\n\n" + render_paragraphs([paragraph]))
                if size <= remaining:
                    selected.append(paragraph)
                    remaining -= size
            rng.shuffle(selected)
            context = render_paragraphs(selected)
            while not budget.fits(context):
                # Reordering can change tokenization; keep all the gold passages.
                removable = next((p for p in reversed(selected) if p not in gold), None)
                if removable is None:
                    selected = list(gold)
                else:
                    selected.remove(removable)
                context = render_paragraphs(selected)
            key = normalized(context)
            paragraphs = tuple(sorted(normalized(render_paragraphs([p])) for p in selected))
            if split == "validation" and (key in train_contexts or paragraphs in train_paragraph_sets):
                continue
            if split == "train":
                train_contexts.add(key)
                train_paragraph_sets.add(paragraphs)
            out[split].extend(emit(context, list(pairs.values()), split))
    return out


def local_rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix == ".csv":
            return list(csv.DictReader(stream))
        if path.suffix == ".json":
            return json.load(stream)
        return [json.loads(line) for line in stream if line.strip()]


def vihermes(local, budget):
    qa, corpus = None, {}
    if local.is_dir():
        extensions = {".parquet": 0, ".jsonl": 1, ".json": 2, ".csv": 3}
        files = sorted(
            (p for p in local.rglob("*") if p.suffix in extensions),
            key=lambda p: (extensions[p.suffix], p),
        )
        loaded = set()
        for path in files:
            identity = path.with_suffix("")
            if identity in loaded:
                continue
            loaded.add(identity)
            if "corpus" in path.relative_to(local).as_posix():
                for row in local_rows(path):
                    corpus[str(row.get("context_id") or row["id"])] = row
            elif qa is None:
                qa = local_rows(path)
            else:
                raise ValueError(f"Multiple ViHERMES QA files in {local}; keep one release copy")
        if qa is None:
            raise ValueError(f"No ViHERMES QA file in {local}")
    else:
        repo = "ura-hcmut/ViHERMES"
        qa = parquet_rows(repo, "data/test.parquet")
        corpus = {
            str(row.get("context_id") or row["id"]): row
            for row in parquet_rows(repo, "corpus/corpus.parquet")
        }

    records = []
    for row in qa:
        for key, title, text in HERMES_CONTEXT.findall(row.get("context_block") or ""):
            value = {"title": title, "text": text.strip()}
            existing = corpus.setdefault(key.strip(), value)
            if normalized(existing["text"]) != normalized(value["text"]):
                raise ValueError(f"Conflicting ViHERMES passage {key}")
        ids = row.get("context_ids") or row.get("gold_context_ids") or row.get("used_context_ids")
        if isinstance(ids, str):
            ids = json.loads(ids)
        if not ids or any(str(key) not in corpus for key in ids):
            raise ValueError(f"Unresolved ViHERMES corpus IDs for QA {row.get('id')}: {ids}")
        passages = [corpus[str(key)] for key in sorted(set(ids))]
        context = "\n\n".join(f"{p['title']}\n{p['text']}" for p in passages)
        documents = {normalized(str(p.get("document_id") or p.get("source_document_id") or p["title"])) for p in passages}
        documents.update(f"passage:{normalized(p['text'])}" for p in passages)
        records.append((documents, qa_row(context, [(row["question"], row["answer"])])))
    return {
        split: filter_budget(rows, budget)
        for split, rows in zip(SPLITS, split_document_groups(records), strict=True)
    }


def unique_validation(rows, train_contexts):
    seen = set()
    filtered = []
    for row in rows:
        context = normalized(row["context"])
        key = (context, normalized(row["prompts"][0]))
        if context not in train_contexts and key not in seen:
            seen.add(key)
            filtered.append(row)
    return filtered


def export(subsets, output, upload):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([
        ("context", pa.string()), ("prompts", pa.list_(pa.string())),
        ("responses", pa.list_(pa.string())),
    ])
    files = {}
    for subset, splits in subsets.items():
        for split, rows in splits.items():
            relative = f"vi_data/{subset}/{split}/data.parquet"
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".parquet.tmp")
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), temp)
            temp.replace(path)
            files[relative] = path
            print(f"{relative}: {len(rows)} rows")
    if upload:
        publish_dataset_files(files, "Publish Vietnamese D2L training datasets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("ViQuAD2.0", "ViSingleMultiHop", "ViSingleHop", "viquad_only", "full", "all"),
        default="all",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw_datasets")
    parser.add_argument("--vihermes-dir", type=Path, default=ROOT / "raw_data/vi_hermes")
    parser.add_argument("--vinewsqa-dir", type=Path, default=ROOT / "raw_data/vi_newsqa")
    parser.add_argument("--vinewsqa-review", type=Path, help="JSON manifest of reviewed single-hop QA IDs")
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()
    load_env()
    mode = {"ViQuAD2.0": "viquad_only", "ViSingleMultiHop": "full"}.get(args.mode, args.mode)
    if mode == "ViSingleHop":
        review = args.vinewsqa_review or args.vinewsqa_dir / "single_hop_ids.json"
        news = load_single_hop_news(args.vinewsqa_dir, review)
        budget = TokenBudget(ROOT / "configs/qwen_4b_d2l_vi.yaml")
        quad = {
            split: fit_viquad(group_viquad(remote_split("taidng/UIT-ViQuAD2.0", split), split), budget)
            for split in SPLITS
        }
        news = {split: filter_budget(news[split], budget) for split in SPLITS}
        train = quad["train"] + news["train"]
        train_contexts = {normalized(row["context"]) for row in train}
        news_valid = unique_validation(news["validation"], train_contexts)
        if not news["train"] or not news_valid:
            raise ValueError("ViNewsQA must contribute rows to both splits after filtering and deduplication")
        validation = unique_validation(news_valid + quad["validation"], train_contexts)
        print(f"ViNewsQA retained: {len(news['train'])} train rows, {len(news_valid)} validation rows")
        export({"ViSingleHop": {"train": train, "validation": validation}}, args.output, not args.no_upload)
        return
    viquad = {
        split: group_viquad(remote_split("taidng/UIT-ViQuAD2.0", split), split)
        for split in (*SPLITS, "test")
    }
    result = {}
    if mode != "full":
        budget = TokenBudget(ROOT / "configs/qwen_4b_d2l_vi_viquad_pilot.yaml")
        result["viquad_only"] = {**viquad, **{split: fit_viquad(viquad[split], budget) for split in SPLITS}}
    if mode != "viquad_only":
        budget = TokenBudget(ROOT / "configs/qwen_4b_d2l_vi.yaml")
        quad = {split: fit_viquad(viquad[split], budget) for split in SPLITS}
        hermes = vihermes(args.vihermes_dir, budget)
        multi = vimqa(budget)
        train = quad["train"] + multi["train"] + hermes["train"]
        train_contexts = {normalized(row["context"]) for row in train}
        valid_multi = unique_validation(multi["validation"], train_contexts)
        valid_hermes = unique_validation(hermes["validation"], train_contexts)
        n_groups = sum(len(row["prompts"]) >= 3 for row in multi["train"])
        if n_groups <= 1000 or len(valid_multi) < 300:
            raise ValueError(
                f"VIMQA after token limits and dedup: {n_groups} train groups with >=3 distinct QA "
                f"(need >1000); {len(valid_multi)} validation rows (need >=300)"
            )
        print(f"VIMQA validation gate: {n_groups} train groups, {len(valid_multi)} validation rows")
        if not hermes["train"] or not valid_hermes:
            raise ValueError("ViHERMES must contribute rows to both full splits after filtering")
        result["full"] = {
            "train": train,
            "validation": unique_validation(valid_multi + valid_hermes + quad["validation"], train_contexts),
        }
    export(result, args.output, not args.no_upload)


if __name__ == "__main__":
    main()
