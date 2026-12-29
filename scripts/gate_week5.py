"""Week-5 gate: frozen qwen_4b_d2l against RAG on the same Qwen3-4B, VietDoc/EnDoc Small.

Uses the train splits (one QA per document), so the test splits stay unopened. Contexts
listed in ids.json must be kept out of any later warm-up training.

    PYTHONPATH=src python -m scripts.gate_week5 --n 200
    PYTHONPATH=src python -m scripts.gate_week5 --n 60 --langs vi --checkpoint path/pytorch_model.bin --tag trained
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from statistics import mean
import unicodedata

from .eval_tiered_baselines import (EMBEDDER, REFUSALS, RERANKER, ROOT, BaseOnly, metrics,
                                    resume_rows)

SETS = {"vi": "vietdoc_small", "en": "endoc_small"}
# "Doc-to-LoRA" uses 512-token chunks as in training; "1 chunk" follows the upstream eval script
# (--max_ctx_chunk_len 8192). The top-k rows compress only retrieved passages.
METHODS = ("Doc-to-LoRA", "D2L 1 chunk", "D2L top-1", "D2L top-3", "RAG")
TOP_K = 3


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def verdict(vi, en, rag):
    """Thresholds of the supervisor's guide (section 5.3), as fractions. Its bands leave gaps."""
    if vi >= .45 and vi >= .75 * rag:
        return "green"
    if vi < .20 and en < .40:
        return "red"
    if .25 <= vi < .45 and en - vi > .15:
        return "yellow"
    return "undefined"


def pack(paragraphs, count, limit=450):
    """Greedily join paragraphs; split any paragraph above the limit on words."""
    pieces = []
    for text in filter(str.strip, paragraphs):
        words = text.split()
        while words and count(" ".join(words)) > limit:
            size = max(1, len(words) * limit // count(" ".join(words)))
            while size > 1 and count(" ".join(words[:size])) > limit:
                size = size * 9 // 10
            pieces.append(" ".join(words[:size]))
            words = words[size:]
            text = " ".join(words)
        if words:
            pieces.append(text)
    chunks = []
    for piece in pieces:
        if chunks and count(chunks[-1] + "\n\n" + piece) <= limit:
            chunks[-1] += "\n\n" + piece
        else:
            chunks.append(piece)
    return chunks


def sample(lang, n):
    import pyarrow.parquet as pq
    path = ROOT / f"data/raw_datasets/vi_data/{SETS[lang]}/train.parquet"
    records = pq.read_table(path).to_pylist()
    records.sort(key=lambda r: digest([42, r["context"]]))
    rows = []
    for i, record in enumerate(records[:n]):
        question, answer = min(zip(record["prompts"], record["responses"], strict=True),
                               key=lambda qa: digest([42, *qa]))
        rows.append(dict(sample_id=f"{SETS[lang]}:{i}", lang=lang, context=record["context"],
                         question=question, answer=answer, is_impossible=answer == REFUSALS[lang]))
    return rows


def retrieve(rows, count):
    """Ranked passages. Runs before the LLM is loaded, so both never share the GPU."""
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    args = dict(torch_dtype=torch.bfloat16)
    et, rt = AutoTokenizer.from_pretrained(EMBEDDER), AutoTokenizer.from_pretrained(RERANKER)
    embed = AutoModel.from_pretrained(EMBEDDER, **args).cuda().eval()
    rank = AutoModelForSequenceClassification.from_pretrained(RERANKER, **args).cuda().eval()
    kw = dict(padding=True, truncation=True, max_length=1024, return_tensors="pt")
    result = []
    with torch.inference_mode():
        for row in rows:
            chunks = pack(row["context"].split("\n\n"), count)
            batch = et([row["question"], *chunks], **kw).to("cuda")
            v = torch.nn.functional.normalize(embed(**batch).last_hidden_state[:, 0].float(), dim=-1)
            dense = (v[1:] @ v[0]).tolist()
            top = sorted(range(len(chunks)), key=lambda i: (-dense[i], i))[:6]
            pairs = rt([(row["question"], chunks[i]) for i in top], **kw).to("cuda")
            scores = rank(**pairs).logits.flatten().tolist()
            best = [i for _, i in sorted(zip(scores, top), key=lambda x: (-x[0], x[1]))[:TOP_K]]
            result.append([chunks[i] for i in best])
    del embed, rank
    torch.cuda.empty_cache()
    return result


def rag(evaluator, row, context):
    torch = evaluator.torch
    with torch.inference_mode():
        ids = evaluator.prompt(row["question"], context, lang=row["lang"])
        text = evaluator.generate(evaluator.d2l.base_model, ids)
    result = metrics(text, row, None)
    # Upper bound on RAG: does the retrieved text hold the answer verbatim?
    result["answer_retrieved"] = row["answer"].casefold() in context.casefold()
    return result


def interval(values, repeats=2000):
    rng = random.Random(42)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(repeats))
    return [means[int(.025 * repeats)], means[int(.975 * repeats)]]


def recall(answer, prediction):
    """Word-level ROUGE-L recall: upstream's metric for Qwen3-4B, whose answers are long."""
    a, b = (re.findall(r"\w+", unicodedata.normalize("NFC", s).lower()) for s in (answer, prediction))
    row = [0] * (len(b) + 1)
    for x in a:
        previous = 0
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], previous + 1 if x == y else max(row[j], row[j - 1])
    return row[-1] / len(a) if a else 0.


def report(rows):
    stats = defaultdict(dict)
    for lang in [x for x in SETS if any(r["lang"] == x for r in rows)]:
        for method in METHODS:
            asked = [r for r in rows if r["lang"] == lang and not r["is_impossible"]]
            part = [r["methods"][method] for r in asked]
            f1 = [x["f1"] for x in part]
            stats[lang][method] = dict(n=len(part), f1=mean(f1), f1_ci95=interval(f1),
                                       rouge_l_recall=mean(recall(r["answer"], x["prediction"])
                                                           for r, x in zip(asked, part)),
                                       em=mean(x["em"] for x in part),
                                       false_refusal=mean(x["refused"] for x in part))
            if method == "RAG":
                stats[lang][method]["answer_retrieved"] = mean(x["answer_retrieved"] for x in part)
    decision = None
    if len(stats) == 2:
        vi, en = (stats[k]["Doc-to-LoRA"]["f1"] for k in ("vi", "en"))
        decision = verdict(vi, en, stats["vi"]["RAG"]["f1"])
    return dict(split="train", metric="answerable token F1", quantization="NF4 base and encoder",
                stats=stats, verdict=decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=200, help="documents per language")
    parser.add_argument("--langs", nargs="+", choices=list(SETS), default=list(SETS))
    parser.add_argument("--checkpoint", type=Path, help="default: the original SakanaAI checkpoint")
    parser.add_argument("--tag", default="", help="separate output directory, required with --checkpoint")
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.tag):
        parser.error("--checkpoint and --tag go together")
    from ctx_to_lora.model_loading import get_tokenizer
    from .eval_tiered_baselines import BASE, QWEN_REV
    tk = get_tokenizer(BASE, tokenizer_kwargs={"revision": QWEN_REV})
    output = ROOT / f"eval_results/gate_week5/n{args.n}{args.tag}"
    output.mkdir(parents=True, exist_ok=True)
    sets = {lang: sample(lang, args.n) for lang in SETS}
    save = lambda name, x: (output / name).write_text(
        json.dumps(x, indent=2, ensure_ascii=False), encoding="utf8")
    save("ids.json", {k: [digest(r["context"]) for r in v] for k, v in sets.items()})
    cache = output / "retrieved.json"
    key = digest([[r["sample_id"], r["question"], digest(r["context"])] for v in sets.values() for r in v])
    if not cache.exists() or json.loads(cache.read_text(encoding="utf8"))["key"] != key:
        texts = retrieve([r for v in sets.values() for r in v], lambda s: len(tk(s).input_ids))
        save("retrieved.json", dict(key=key, texts=texts))
    texts = json.loads(cache.read_text(encoding="utf8"))["texts"]
    evaluator, done = None, []
    for k, (lang, rows) in enumerate(sets.items()):
        if lang not in args.langs:
            continue
        path = output / f"{lang}.jsonl"
        finished = resume_rows(path, SETS[lang])
        with path.open("a", encoding="utf8", newline="\n") as stream:
            for i, row in enumerate(rows):
                if i < len(finished):
                    continue
                if evaluator is None:
                    evaluator = BaseOnly(checkpoint=args.checkpoint)
                    # Same hypernetwork, one layer at a time: long chunks fit in 12 GB.
                    evaluator.d2l.enable_iterative_mode(True)
                item = {x: row[x] for x in row if x != "context"}
                passages = texts[k * args.n + i]
                item["methods"] = {
                    "Doc-to-LoRA": evaluator.predict(row),
                    "D2L 1 chunk": evaluator.predict(row, chunk_len=8192),
                    "D2L top-1": evaluator.predict(dict(row, context=passages[0])),
                    "D2L top-3": evaluator.predict(dict(row, context="\n\n".join(passages))),
                    "RAG": rag(evaluator, row, "\n\n".join(passages))}
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                stream.flush()
                finished.append(item)
                if (i + 1) % 10 == 0:
                    print(lang, i + 1, {m: round(mean(r["methods"][m]["f1"] for r in finished), 4)
                                        for m in METHODS}, flush=True)
        done += finished
    result = dict(report(done), checkpoint=str(args.checkpoint or "SakanaAI qwen_4b_d2l/checkpoint-20000"))
    save("report.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
