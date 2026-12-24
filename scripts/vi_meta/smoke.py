"""Bounded D2L integration run using only the pinned public single-hop release."""
from collections import defaultdict
from pathlib import Path

import yaml

from scripts.prepare_vi_datasets import normalized
from .inventory import RAW, checksum, digest, load, read_rows, run_dir, save
from .prepare import TEMPLATE, export, fit, template_matches, tokenizer_for
from .sources import records
from .split import audit_windows

RUN = "v4_smoke"


def settings():
    cfg = load("configs/vi_meta_v4.json")
    return dict(cfg, profile=RUN, targets={"bid": cfg["levels"]["smoke"]["min_qa"]})


def training_config():
    cfg = yaml.safe_load(Path("configs/qwen_4b_d2l_vi_meta.yaml").read_text(encoding="utf8"))
    return dict(cfg, from_pretrained_checkpoint=settings()["checkpoint"]["path"],
                learning_rate=1e-5, gradient_accumulation_steps=1, logging_steps=1,
                save_strategy="no", push_to_hub=False, logging_nan_inf_filter=False)


def select(rows):
    buckets = {"train": defaultdict(list), "validation": defaultdict(list)}
    owners, seen = {}, set()
    for row in sorted(rows, key=lambda r: r["id"]):
        if row["source"] != "bid":
            continue
        split, context = row["split"], normalized(row["context"])
        for key in (("group", row["group_id"]), ("text", context)):
            if owners.setdefault(key, split) != split:
                raise ValueError("Reference overlap between splits")
        pair = context, normalized(row["question"])
        if pair not in seen and pair[1] and row["reference"] in row["context"]:
            buckets[split][context].append(row)
            seen.add(pair)
    result = {}
    for split, limit in (("train", settings()["levels"]["smoke"]["contexts"]), ("validation", 32)):
        groups = sorted(buckets[split].items(), key=lambda x: (-len(x[1]), digest([42, x[0]])))
        cap = 8 if split == "train" else 1
        result[split] = [row for _, batch in groups[:limit] for row in batch[:cap]]
    return result


def released(base, cfg):
    root = base/"vietdoc_meta_reference"
    if checksum(root/"report.json") != cfg["report_sha256"]:
        raise ValueError("Unexpected reference release")
    report = load(root/"report.json")
    for name, expected in report["checksums"].items():
        if checksum(root/name) != expected:
            raise ValueError(f"Reference changed: {name}")
    for split, groups in load(root/"provenance.json").items():
        for row, group in zip(records(str(root/f"{split}.parquet")), groups, strict=True):
            for q, a, meta in zip(row["prompts"], row["responses"], group, strict=True):
                if meta["source"] == "bid":
                    yield dict(id=meta["qa_id"], group_id=meta["group"], doc_keys=[meta["group"]],
                               source="bid", source_split="train", split=split, role="candidate",
                               context=row["context"], question=q, reference=a, evidence=[a],
                               reason="", kind="extractive", pilot_seen=False)


def roles():
    locks = load("configs/vi_meta_local.json")
    return {k.split("/")[1]: v["role"] for k, v in locks.items()
            if k.startswith("tier/") and k.endswith("/test")}


def holdouts(base, cfg):
    benchmark_roles = roles()
    if benchmark_roles.keys() != cfg["test_sha256"].keys():
        raise ValueError("Incomplete test coverage")
    for name, expected in cfg["test_sha256"].items():
        path = base/name/"test.parquet"
        if checksum(path) != expected:
            raise ValueError(f"Benchmark changed: {name}")
        for i, row in enumerate(records(str(path))):
            yield dict(id=f"{name}:{i}", context=row["context"], role=benchmark_roles[name], doc_keys=[])


def build():
    cfg, root, base = settings(), run_dir(RUN), RAW/"vi_data"
    if (root/"report.json").exists():
        raise ValueError("Frozen smoke; verify the existing run")
    tk = tokenizer_for(cfg)
    rows = [fit(row, tk) for row in released(base, cfg)]
    protected = list(holdouts(base, cfg))
    # Apply an extra 45-word check to every test projection, even Medium and Small.
    audited = audit_windows(dict(train=[r for r in rows if r["split"] == "train"],
                                 validation=[r for r in rows if r["split"] == "validation"],
                                 queue=[], protected=[dict(r, role="frozen") for r in protected],
                                 rejected=[]))
    parts = select([r for s in ("train", "validation") for r in audited[s] if not r["reason"]])
    parts.update(queue=[], rejected=audited["rejected"])
    if not parts["validation"] or len(parts["train"]) < cfg["targets"]["bid"]:
        raise ValueError("Smoke overlap or insufficient references")
    manifest = dict(config=cfg, scope="integration_only", test_rows=len(protected),
                    reference_rows=len(rows), full_audit=False)
    report = export(parts, root, cfg["targets"])
    if report["checksums"]["master.jsonl"] != cfg["levels"]["smoke"]["master_sha256"]:
        raise ValueError("Smoke ID or content drift")
    report.update(status="smoke_only", manifest=digest(manifest), template=checksum(TEMPLATE))
    save(root/"manifest.json", manifest)
    save(root/"report.json", report)
    return report["counts"]


def verify(root):
    manifest, report = load(root/"manifest.json"), load(root/"report.json")
    if (root.name != RUN or manifest["config"] != settings() or report["status"] != "smoke_only"
            or report["manifest"] != digest(manifest) or not template_matches(TEMPLATE, report["template"])
            or report["leaks"] or report["checksums"].get("master.jsonl") != settings()["levels"]["smoke"]["master_sha256"]
            or any(checksum(root/k) != v for k, v in report["checksums"].items())):
        raise ValueError("Unverified smoke inputs")
    rows = list(read_rows(root/"master.jsonl"))
    parts = select(rows)
    if (len(parts["train"]) < settings()["targets"]["bid"] or not parts["validation"]
            or len(rows) != sum(map(len, parts.values()))):
        raise ValueError("Invalid smoke references")
    return manifest["config"]


if __name__ == "__main__":
    print(build())
