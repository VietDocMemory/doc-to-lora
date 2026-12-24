"""Stage the redistributable reference subset locally. Never upload automatically."""
import argparse
from collections import Counter
from pathlib import Path
from shutil import copyfile

from scripts.prepare_vi_datasets import normalized
from .inventory import CONFIG, checksum, load, read_rows, run_dir, save
from .prepare import checked_run, parquet

NAME = "vietdoc_meta_reference"
APACHE = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def reference(rows):
    grouped = {"train":{}, "validation":{}}
    counts = {k:Counter() for k in grouped}
    owners, pairs = {}, set()
    for r in rows:
        split, text, src = r["split"], r["context"], r["source"]
        if r["reason"] or (split == "validation" and r["pilot_seen"]):
            raise ValueError("Uncleared reference")
        for key in (("group",r["group_id"]), ("context",normalized(text))):
            if owners.setdefault(key,split) != split:
                raise ValueError("Reference overlap")
        pair = (normalized(text),normalized(r["question"]))
        if pair in pairs:
            raise ValueError("Duplicate reference")
        pairs.add(pair)
        if src not in {"bid","vimqa"}:
            continue
        key = text if split == "train" else r["id"]
        item = grouped[split].setdefault(key,dict(context=text,prompts=[],responses=[]))
        item["prompts"].append(r["question"])
        item["responses"].append(r["reference"])
        counts[split][src] += 1
    return {k:list(v.values()) for k,v in grouped.items()}, counts


def stage(root: Path):
    config = checked_run(root)
    if config != load(CONFIG):
        raise ValueError("Run differs from pinned release sources")
    license_file = root/"LICENSE-Apache-2.0.txt"
    if checksum(license_file) != APACHE:
        raise ValueError("Apache License 2.0 text missing or changed")
    base = root/"public"/"vi_data"/NAME
    rows, counts = reference(read_rows(root/"master.jsonl"))
    files = {}
    for split, data in rows.items():
        if not data:
            raise ValueError(f"No cleared {split} rows")
        path = base/f"{split}.parquet"
        parquet(path,data)
        files[path.name] = checksum(path)
    copyfile(license_file, base/license_file.name)
    local = load(root/"report.json")
    summary = dict(status="cpu_reference_only", released_qa=counts, checksums=files,
                   released_rows={k:len(v) for k,v in rows.items()},
                   local_counts=local["counts"], local_exclusions=local["exclusions"],
                   targets=config["targets"], sources=config["sources"],
                   teacher_approved=None, packed_qa=None)
    save(base/"report.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True)
    print(stage(run_dir(parser.parse_args().run))["released_qa"])
