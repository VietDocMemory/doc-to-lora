"""Check immutable CPU and teacher artifacts before rendering a training config."""
import argparse
from collections import Counter
from pathlib import Path
import random

import yaml

from .inventory import CONFIG, QWEN, RAW, checksum, load, run_dir
from .prepare import checked_run, tokenizer_for


def schedule(cfg, steps):
    return dict(cfg, max_steps=steps, eval_steps=min(steps,cfg["eval_steps"]))


def inspect_data(cfg, tokenizer):
    from ctx_to_lora.data.collator import flatten_if_not_packed
    from ctx_to_lora.data.processing import get_tokenized_dataset, pack
    from .distill import validate_targets
    random.seed(cfg["seed"])
    counts, hist = Counter(), Counter()
    largest = 0
    for split, name in (("validation","val_ds_names"), ("train","train_ds_names")):
        ds = get_tokenized_dataset(cfg[name][0], split, cfg["max_qas_len"], cfg["max_qas_per_sample"],
            32768, tokenizer, 32768, tokenizer, 512, 25, cfg["num_chunk_probs"], 8, False, False,
            True, strict_ctx_chunk_len=True)
        for item in ds:
            if split == "train":
                inputs, labels = item["input_ids"], item["labels"]
            else:
                inputs, labels = [item["input_ids"]], [item["labels"]]
            bounds = [[next(i for i,x in enumerate(seq) if x != -100),len(seq)] for seq in labels]
            validate_targets(dict(item,input_ids=inputs,response_start_end=bounds),
                             len(tokenizer),tokenizer.eos_token_id)
            sizes = [len(x) for x in item["ctx_ids"]]
            largest = max(largest, *sizes)
            if len(sizes) > 8 or largest > 512:
                raise ValueError("Out-of-budget context")
            if split == "train":
                hist[len(sizes)] += 1
        if split == "train":
            ds = pack({"meta":ds},6144,6144,-1,42,num_proc=1)
        for item in ds:
            batch = flatten_if_not_packed([item])
            labels = batch["labels"]
            gold = labels[labels != -100]
            indices = batch["logprobs_indices"]
            if (tuple(indices.shape) != (1,len(gold),16) or batch["logprobs_vals"].shape != indices.shape
                    or not (indices[0] == gold[:,None]).any(dim=1).all()):
                raise ValueError(f"Misaligned {split} teacher targets")
            if split == "train":
                counts["labels"] += len(gold)
                counts["teacher_positions"] += indices.shape[1]
                counts["packed_qa"] += int(batch["n_queries"].sum())
                counts["context_tokens"] += batch["ctx_ids"].numel()
                counts["input_tokens"] += labels.numel()
            else:
                counts["validation"] += 1
    return dict(counts, chunk_histogram=hist, max_chunk=largest)


def preflight(run, config, steps=None):
    from .smoke import RUN, settings, training_config, verify
    smoke = run.name == RUN
    level = run.name.removeprefix("v4_")
    expanded = run.name in {"v4_pilot","v4_full"}
    # Only invalidate generated v4 configs; keep the last file for diagnostics.
    if (smoke or expanded) and (run/"train.yaml").is_file():
        (run/"train.yaml").replace(run/"train.yaml.previous")
    if expanded:
        from . import v4
        cfg, pinned = v4.training_config(level), v4.config(level)
    else:
        cfg = training_config() if smoke else yaml.safe_load(config.read_text(encoding="utf8"))
        pinned = settings() if smoke else load(CONFIG)
    blockers = []
    stats = dict(packed_qa=None, chunk_histogram={}, token_counts={})
    if not steps or steps < 1 or (smoke and steps > pinned["levels"]["smoke"]["max_steps"]):
        blockers.append("steps")
    try:
        if (verify(run) if smoke else checked_run(run)) != pinned:
            blockers.append("revision")
    except (OSError, ValueError, KeyError):
        blockers.append("cpu_snapshot")
    checkpoint = Path(cfg["from_pretrained_checkpoint"])
    if not checkpoint.is_file() or checksum(checkpoint) != pinned["checkpoint"]["sha256"]:
        blockers.append("checkpoint")
    if (cfg["model_name_or_path"], cfg["lora_r"], cfg["target_modules"], cfg["num_blocks"],
        cfg["n_latent_queries"]) != (QWEN,8,["down_proj"],9,8):
        blockers.append("architecture")
    base = f"self_gen/{QWEN}/vi_meta_{run.name}"
    output = RAW/base
    cfg.update(train_ds_names=[base+"/train/*.parquet"], val_ds_names=[base+"/validation/*.parquet"])
    if not (output/"report.json").exists():
        blockers.append("teacher_report")
    else:
        from .distill import input_rows
        from .inventory import digest
        report = load(output/"report.json")
        try:
            sig = digest([checksum(Path(__file__).with_name("distill.py")), checksum(run/"report.json"),
                          digest(input_rows(run))])
            if report["signature"] != sig or report["decisions"] != checksum(run/"teacher/decisions.jsonl"):
                blockers.append("stale_review")
            if smoke or expanded:
                from .review import authorize
                authorize(run/"teacher", sig, pinned["targets"], None)
        except (OSError, ValueError, KeyError):
            blockers.append("unreviewed")
        actual = {p.relative_to(output).as_posix():checksum(p) for p in output.glob("*/*.parquet")}
        if actual != report["checksums"] or not any(p.startswith("validation/") for p in actual):
            blockers.append("teacher_files")
        if smoke or expanded:
            sufficient = (report["approved_train"] >= pinned["levels"][level]["min_qa"]
                          and report["validation"] >= (500 if expanded else 1)
                          and set(report["sources"]) <= pinned["targets"].keys())
        else:
            sufficient = report["sources"] == pinned["targets"]
        if not report["ready"] or not sufficient:
            blockers.append("quota")
        if not set(blockers) - {"checkpoint","steps"}:
            stats.update(inspect_data(cfg,tokenizer_for(pinned)))
            stats["token_counts"] = {k:stats[k] for k in ("context_tokens","input_tokens")}
            if stats["packed_qa"] != report["approved_train"] or stats["validation"] != report["validation"]:
                blockers.append("packing")
    if not blockers:
        (run/"train.yaml").write_text(yaml.safe_dump(schedule(cfg, steps)), encoding="utf8")
    return dict(stats, ready=not blockers, blockers=blockers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    result = preflight(run_dir(args.run), Path("configs/qwen_4b_d2l_vi_meta.yaml"), args.steps)
    print(result)
    if not result["ready"]:
        raise SystemExit(2)
