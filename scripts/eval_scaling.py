"""Run from the repository root: uv run --no-sync python -m scripts.eval_scaling --prepare"""

import argparse
from collections import Counter
import json
from hashlib import sha256
from random import Random
from statistics import mean

from scripts import eval_tiered_baselines as ev

OUT = ev.ROOT / "outputs/ablation_scaling"
DATA = OUT / "eval_diag_60.jsonl"
ORIGINAL = ev.ROOT / "eval_results/tiered_eval/sakana_qwen_nf4/vietdoc_tiny/predictions.jsonl"
MODES = dict(E0="none", E1="inv_sqrt", E2="inv_n", E3a="thresh_sqrt",
             E3b="thresh_linear", E4="none")


def repetition(text):
    words = ev.tokens(text)
    grams = Counter(zip(words, words[1:], words[2:], words[3:]))
    total = sum(grams.values())
    return max(grams.values(), default=0) >= 3, (total - len(grams)) / max(1, total)


def aggregate(rows):
    fields = ("em", "f1", "rouge_l", "answerability_accuracy", "repeat_fraction", "latency_ms", "rho")
    return dict(n=len(rows), **{key: mean(r[key] for r in rows) for key in fields},
                repetition_rate=mean(r["repeated"] for r in rows),
                peak_vram_mib=max(r["peak_vram_mib"] for r in rows))


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def prepare():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from ctx_to_lora.data.processing import tokenize_ctx_text, split_too_long_ctx
    from ctx_to_lora.model_loading import get_tokenizer
    from scripts.build_tiered_datasets import normalized
    from scripts.tiered_sources import passage_fingerprints

    def load(name, split, columns=None):
        path = hf_hub_download("namviet157/VietDoc", f"vi_data/{name}/{split}.parquet",
                               repo_type="dataset", revision=ev.DATA_REV)
        return pq.read_table(path, columns=columns)

    OUT.mkdir(parents=True, exist_ok=True)
    original = [json.loads(line) for line in ORIGINAL.read_text(encoding="utf8").splitlines()]
    tiny = load("vietdoc_tiny", "test").to_pylist()
    if len(tiny) != 447 or len(original) != 447:
        raise ValueError("Expected complete VietDoc Tiny results")
    changed, rescored = [], []
    for i, (old, record) in enumerate(zip(original, tiny)):
        row = ev.base_row("vietdoc_tiny", i, record)
        if any(old[k] != row[k] for k in ("sample_id", "question", "answer", "is_impossible")):
            raise ValueError(row["sample_id"])
        prev = old["methods"]["Doc-to-LoRA"]
        result = {**prev, **ev.metrics(prev["prediction"], row, prev["latency_ms"])}
        if prev["refused"] != result["refused"]:
            changed.append(i)
        rescored.append({**old, "methods": {"Doc-to-LoRA": result}})
    with (OUT / "E0_rescored.jsonl").open("w", encoding="utf8") as stream:
        for row in rescored:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    summary = {"changed_ids": changed, "original_sha256": sha256(ORIGINAL.read_bytes()).hexdigest()}
    for key, data in (("before", original), ("after", rescored)):
        summary[key] = ev.summarize([r["methods"]["Doc-to-LoRA"] for r in data])
    dump(OUT / "E0_rescored.json", summary)
    print(summary)

    tokenizer = get_tokenizer(ev.BASE, tokenizer_kwargs={"revision": ev.QWEN_REV})

    def sample(name, split, index, record):
        row = ev.base_row(name, index, record)
        ids = tokenize_ctx_text({"context": [row["context"]]}, tokenizer)["ctx_ids"][0]
        count = split_too_long_ctx({"ctx_ids": ids}, ev.BASE, None, 512, 0, 16, False, True)["n_ctx_chunks"]
        row.update(split=split, chunks=count, sample_id=f"{name}:{split}:{index}")
        return row

    # No doc_id in the export. Exclude normalized context and long passage overlap.
    def key(text):
        return sha256(normalized(text).encode()).digest()

    train, test, fingerprints = set(), set(), set()
    for split, names, seen in (("train", ["vietdoc_small", "vietdoc_medium"], train),
                               ("test", [n for n in ev.BASE_TESTS if n.startswith("vietdoc")], test)):
        for name in names:
            for value in load(name, split, ["context"])["context"]:
                text = value.as_py()
                digest = key(text)
                if digest not in seen:
                    seen.add(digest)
                    fingerprints.update(passage_fingerprints(text))

    rng = Random(2026)
    subset = [sample("vietdoc_tiny", "test", i, tiny[i]) for i in range(425, 447)]
    if not all(6 <= r["chunks"] <= 8 for r in subset):
        raise ValueError("Unexpected long Tiny group")
    validation = load("vietdoc_medium", "validation").to_pylist()
    unique = set()
    for index in rng.sample(range(len(validation)), len(validation)):
        text = validation[index]["context"]
        digest = key(text)
        if digest in train or digest in test or digest in unique:
            continue
        if fingerprints.intersection(passage_fingerprints(text)):
            continue
        row = sample("vietdoc_medium", "validation", index, validation[index])
        if 6 <= row["chunks"] <= 8:
            subset.append(row)
            unique.add(digest)
        if len(unique) == 28:
            break
    if len(unique) != 28:
        raise ValueError("Insufficient distinct validation documents")
    for count, size in [(1, 4), (2, 3), (3, 1), (4, 2)]:
        choices = [i for i, r in enumerate(original) if r["methods"]["Doc-to-LoRA"]["chunks"] == count]
        for i in rng.sample(choices, size):
            subset.append(sample("vietdoc_tiny", "test", i, tiny[i]))
    if any(key(r["context"]) in train for r in subset):
        raise ValueError("Train overlap")
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in subset)
    if DATA.exists() and DATA.read_text(encoding="utf8") != content:
        raise ValueError("Refusing to replace existing diagnostic data")
    if not DATA.exists():
        DATA.write_text(content, encoding="utf8")
    print(Counter((r["split"], r["chunks"]) for r in subset))


def evaluate(experiment, mode):
    import torch
    from ctx_to_lora.modeling.lora_layer import measure_rho
    if MODES[experiment] != mode:
        raise ValueError("Experiment and scaling mode disagree")
    folder = OUT / experiment
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(experiment=experiment, lora_scaling_mode=mode,
                  backbone="BF16 (CPU staging)" if experiment == "E4" else "NF4",
                  encoder="NF4", checkpoint=ev.SAKANA_SHA, base=ev.BASE,
                  base_revision=ev.QWEN_REV, revision=ev.DATA_REV, max_new_tokens=ev.MAX_NEW_TOKENS,
                  data_sha256=sha256(DATA.read_bytes()).hexdigest(), batch_size=1, do_sample=False)
    manifest = folder / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing results have incompatible configuration")
    dump(manifest, config)
    samples = [json.loads(line) for line in DATA.read_text(encoding="utf8").splitlines()]
    path = folder / "predictions.jsonl"
    rows = []
    if path.exists():
        with path.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                record = json.loads(line)
                if record["sample_id"] != samples[len(rows)]["sample_id"]:
                    raise ValueError("Prediction order mismatch")
                rows.append(record)
    if len(rows) < len(samples):
        model = ev.BaseOnly(bf16=experiment == "E4", lora_scaling_mode=mode)
        with path.open("a", encoding="utf8", newline="\n") as stream:
            for row in samples[len(rows):]:
                with measure_rho() as ratios:
                    result = model.predict(row)
                if result["chunks"] != row["chunks"] or not ratios:
                    raise ValueError("Missing diagnostic values")
                result["rho"] = torch.stack(ratios).mean().item()
                result["projections"] = len(ratios)
                result["repeated"], result["repeat_fraction"] = repetition(result["prediction"])
                result.update({k: v for k, v in row.items() if k != "context"})
                print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
                rows.append(result)
                print(experiment, len(rows), result["sample_id"], result["peak_vram_mib"], result["rho"], flush=True)
    groups = {"1-4": [r for r in rows if r["chunks"] <= 4],
              "6-8": [r for r in rows if r["chunks"] >= 6],
              "validation": [r for r in rows if r["split"] == "validation"],
              "tiny_long": [r for r in rows if r["split"] == "test" and r["chunks"] >= 6]}
    groups.update({str(n): [r for r in rows if r["chunks"] == n] for n in {r["chunks"] for r in rows}})
    dump(folder / "summary.json", {k: aggregate(v) for k, v in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--experiment", choices=MODES)
    parser.add_argument("--lora-scaling-mode", choices=set(MODES.values()))
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        evaluate(args.experiment, args.lora_scaling_mode or MODES[args.experiment])
