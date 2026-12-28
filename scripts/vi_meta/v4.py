"""Prepare single-hop Gemma questions for Qwen runs; preview is count-only."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .inventory import CONFIG, checksum, digest, load, run_dir, save
from .prepare import TEMPLATE, export, fit, tokenizer_for
from .sources import candidates, records
from .split import audit_windows, partition

FINEWEB = dict(repo="HuggingFaceFW/fineweb-2", revision="af9c13333eb981300149d5ca60a8e9d659b276b9",
               filename="data/vie_Latn/train/000_00000.parquet",
               sha256="337df3c387a7d5bc854059605acb9382e3887dc7ab0da958ecfe3f73d6219acf",
               license="ODC-By; review individual pages before use")


def eligible(source, record):
    if source == "wikiqa":
        return record.get("final_reasoning_bucket") == "extraction"
    return source in {"wikipedia", "fineweb", "bid", "viquad"}


def band(n):
    if 128 <= n <= 2048:
        return next(i for i, end in enumerate((256, 512, 1024, 1536, 2048)) if n <= end)
    return None


def require_audit(manifest):
    if (not manifest["ready"] or manifest.get("missing") or manifest.get("unverified")
            or not manifest.get("pilot_confirmed") or manifest["config"] != load(CONFIG)
            or len(set(manifest["loogle_keys"].values())) != 772):
        raise ValueError("Complete benchmark and translation audit required for pilot/full")


def config(level):
    if level not in ("pilot", "full"):
        raise ValueError("Invalid level")
    original = load(CONFIG)
    cfg = load("configs/vi_meta_v4.json")
    generator = load("configs/vi_meta_gemma4.json")
    cfg["generator"] = generator["generator"]
    cfg["models"][cfg["generator"]] = generator["revision"]
    cfg["generation"] = generator["generation"]
    sources = dict(original["sources"], fineweb=FINEWEB)
    basis = {k:v for k,v in original["research_basis"].items() if k in {"bid","wikiqa","wikipedia","viquad"}}
    basis["fineweb"] = FINEWEB["license"]
    minimum = cfg["levels"][level]["min_qa"]
    # Estimates for review costs, not hard per-source quotas.
    estimates = {"bid": 300, "wikiqa": 200} if level == "pilot" else {"bid": 750, "wikiqa": 500}
    if "viquad" in basis:
        estimates["viquad"] = minimum // 10
    estimates["single"] = minimum - sum(estimates.values())
    return dict(cfg, sources=sources, research_basis=basis, profile=f"v4_{level}", targets=estimates)


def training_config(level):
    cfg = yaml.safe_load(Path("configs/qwen_4b_d2l_vi_meta.yaml").read_text(encoding="utf8"))
    return dict(cfg, from_pretrained_checkpoint=config(level)["checkpoint"]["path"],
                learning_rate=1e-5, push_to_hub=False)


def fineweb_file():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(FINEWEB["repo"], FINEWEB["filename"], repo_type="dataset",
                           revision=FINEWEB["revision"], local_files_only=True)
    if checksum(path) != FINEWEB["sha256"]:
        raise ValueError("FineWeb2 shard changed")
    return dict(path=path, role="candidate", revision=FINEWEB["revision"], sha256=FINEWEB["sha256"])


def preview(manifest, output):
    """No generated QA, approval or trainable files before the benchmark audit."""
    cfg = config("full")
    tk = tokenizer_for(cfg)
    counts = defaultdict(Counter)
    files = dict(manifest["files"])
    files["fineweb/train"] = fineweb_file()
    for name, info in sorted(files.items()):
        src = name.split("/")[0]
        if src not in cfg["research_basis"] or info["role"] != "candidate":
            continue
        if checksum(info["path"]) != info["sha256"]:
            raise ValueError(f"Changed: {name}")
        seen = set()
        for r in records(info["path"]):
            if not eligible(src, r):
                continue
            text = (r.get("text") or r.get("context") or "").strip()
            if not text or len(text) > 10000 or text in seen:
                continue
            if src in ("fineweb", "wikipedia") and (len(text) < 900 or not r.get("url")):
                continue
            seen.add(text)
            n = len(tk.encode(text, add_special_tokens=False))
            b = band(n)
            counts[name]["scanned"] += 1
            counts[name]["outside" if b is None else f"band_{b}"] += 1
            if len(seen) >= (8000 if src == "fineweb" else 2000 if src == "wikipedia" else 100000):
                break
    result = dict(status="provisional", counts=counts, missing=manifest["missing"],
                  fineweb=FINEWEB, inventory=digest(manifest))
    save(output/"preview.json", result)
    return counts


def prepare(level, manifest):
    require_audit(manifest)
    cfg = config(level)
    out = run_dir(cfg["profile"])
    if (out/"manifest.json").exists():
        raise ValueError("Frozen run")
    m = dict(manifest, config=cfg, files={**manifest["files"], "fineweb/train":fineweb_file()})
    parts = partition(candidates(m))
    tk = tokenizer_for(cfg)
    for split in ("train", "validation", "queue"):
        kept, sizes = [], Counter()
        for row in parts[split]:
            item = fit(row, tk)
            key = item["context"]
            if not item["reason"] and band(len(tk.encode(key, add_special_tokens=False))) is None:
                item["reason"] = "length_band"
            if sizes[key] >= 8:
                item["reason"] = "qa_cap"
            if item["reason"]:
                parts["rejected"].append(item)
                continue
            sizes[key] += 1
            kept.append(item)
        parts[split] = kept
    final = audit_windows(parts)
    limit = cfg["levels"][level]["contexts"]
    available = defaultdict(list)
    for row in final["train"] + final["queue"]:
        available[row["context"]].append(row)
    by_band = defaultdict(list)
    for text in available:
        by_band[band(len(tk.encode(text, add_special_tokens=False)))].append(text)
    chosen, overflow = [], []
    for i, pct in enumerate((10, 25, 35, 20, 10)):
        texts = sorted(by_band[i], key=lambda t: (not available[t][0]["question"], digest([42,t])))
        cap = limit*pct//100
        chosen.extend(texts[:cap])
        overflow.extend(texts[cap:])
    chosen.extend(sorted(overflow, key=lambda t: digest([42,t]))[:limit-len(chosen)])
    keep = set(chosen)
    for name in ("train","queue"):
        final[name] = [r for r in final[name] if r["context"] in keep]
    report = export(final, out, cfg["targets"])
    report.update(manifest=digest(m), template=checksum(TEMPLATE))
    save(out/"manifest.json", m)
    save(out/"report.json", report)
    return report["counts"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=["preview", "pilot", "full"], default="preview")
    parser.add_argument("--inventory", default="v4_inventory")
    args = parser.parse_args()
    root = run_dir(args.inventory)
    snapshot = load(root/"manifest.json")
    print(preview(snapshot, root) if args.level == "preview" else prepare(args.level, snapshot))
