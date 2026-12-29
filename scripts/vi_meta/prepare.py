"""Prepare CPU reference data and unlabelled context queues from a locked run."""
import argparse
from collections import Counter
from pathlib import Path

from ctx_to_lora.data.chunking import chunk_counts, split_context
from ctx_to_lora.data.definitions import CTX_AFFIXES
from .inventory import QWEN, atomic, checksum, digest, load, run_dir, save
from .sources import candidates
from .split import audit_windows, partition

PREFIX, SUFFIX = (CTX_AFFIXES[QWEN][k] for k in ("prefix", "suffix"))
TEMPLATE = Path("chat_templates") / f"{QWEN}.jinja"


def template_matches(path, expected):
    """Allow the same template to move between Windows CPU and Linux GPU checkouts."""
    from hashlib import sha256
    text = path.read_text(encoding="utf8")
    return any(sha256(text.replace("\n", ending).encode()).hexdigest() == expected
               for ending in ("\n", "\r\n"))


def tokenizer_for(config):
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(QWEN, revision=config["models"][QWEN],
                                      local_files_only=True)
    tk.chat_template = TEMPLATE.read_text(encoding="utf8").replace("    ", "").replace("\n", "")
    return tk


def tokens(tk, text):
    return tk.apply_chat_template([{"role": "system", "content": ""},
                                   {"role": "user", "content": text.strip()}],
                                  tokenize=True, add_generation_prompt=True, return_dict=False)


def feasible(payload):
    return chunk_counts(payload+len(PREFIX)+len(SUFFIX), 512, 8, len(PREFIX), len(SUFFIX))


def fit(row, tokenizer):
    text = row["context"].strip()
    if any(not span or span not in text for span in row["evidence"]):
        return dict(row, reason="missing_evidence")
    ids = tokens(tokenizer, text)
    if ids[:len(PREFIX)] != PREFIX or ids[-len(SUFFIX):] != SUFFIX:
        raise ValueError("Qwen template drift")
    valid = feasible(len(ids)-len(PREFIX)-len(SUFFIX))
    if not valid:
        return dict(row, reason="context_budget")
    chunks = split_context(ids, valid[0], PREFIX, SUFFIX)
    if max(map(len, chunks)) > 512:
        raise ValueError("formatted chunk exceeds limit")
    return dict(row, context=text, tokens=len(ids), min_chunks=len(chunks),
                review_status="reference" if row["question"] else "pending_provenance")


def parquet(path, rows, schema=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp)
    # Close the reader before renaming; Windows refuses to replace an open file.
    with pq.ParquetFile(tmp) as reader:
        same = reader.read().to_pylist() == rows
    if not same:
        raise ValueError(f"Parquet readback mismatch: {path.name}")
    tmp.replace(path)


def stats(rows):
    return dict(qa=sum(bool(r["question"]) for r in rows), rows=len(rows),
                groups=len({r["group_id"] for r in rows}), contexts=len({r["context"] for r in rows}),
                pilot_seen=sum(r["pilot_seen"] for r in rows), sources=Counter(r["source"] for r in rows),
                kinds=Counter(r["kind"] for r in rows), tokens=sum(r.get("tokens", 0) for r in rows),
                min_chunks=Counter(str(r.get("min_chunks")) for r in rows))


def export(parts, output, targets):
    import pyarrow as pa
    checks, counts, mapping = {}, {}, {}
    master = []
    for split in ("train", "validation", "queue"):
        rows = parts[split]
        counts[split] = stats(rows)
        if split == "queue":
            continue
        grouped, ids = {}, {}
        for r in rows:
            master.append(dict(r, split=split))
            key = r["context"] if split == "train" else r["id"]
            item = grouped.setdefault(key, dict(context=r["context"], prompts=[], responses=[]))
            item["prompts"].append(r["question"])
            item["responses"].append(r["reference"])
            ids.setdefault(key, []).append(r["id"])
        mapping[split] = list(ids.values())
        rel = f"reference/{split}.parquet"
        parquet(output/rel, list(grouped.values()), pa.schema([
            ("context", pa.string()), ("prompts", pa.list_(pa.string())), ("responses", pa.list_(pa.string()))]))
        checks[rel] = checksum(output/rel)
    if len({r["id"] for r in master}) != sum(len(v) for batch in mapping.values() for v in batch):
        raise ValueError("Duplicate reference ID")
    for name, rows in [("master.jsonl", master), ("queue.jsonl", parts["queue"]),
                       ("rejected.jsonl", parts["rejected"]), ("reference/ids.json", [mapping])]:
        atomic(output/name, rows)
        checks[name] = checksum(output/name)
    return dict(status="cpu_only", counts=counts, checksums=checks,
                exclusions=Counter(r["reason"] for r in parts["rejected"]),
                rejected_by_source=Counter(r["source"] for r in parts["rejected"]),
                leaks=sum(r["pilot_seen"] for r in parts["validation"]),
                shortfalls={k:max(0,v-counts["train"]["sources"].get(k,0)) for k,v in targets.items()},
                teacher_approved=None, packed_qa=None)


def prepare(manifest, output, tokenizer):
    if not manifest["ready"]:
        result = dict(status="provisional", missing=manifest.get("missing"), issues=manifest.get("unverified"))
    else:
        parts = partition(candidates(manifest))
        print("Before formatting:", {k: len(v) for k,v in parts.items()}, flush=True)
        for split in ("train", "validation", "queue"):
            kept = []
            for r in parts[split]:
                item = fit(r, tokenizer)
                (parts["rejected"] if item["reason"] else kept).append(item)
            parts[split] = kept
        final = audit_windows(parts)
        result = export(final, output, manifest["config"]["targets"])
        result.update(manifest=digest(manifest), template=checksum(TEMPLATE))
    save(output/"report.json", result)
    return result


def checked_run(root):
    report = load(root/"report.json")
    manifest = load(root/"manifest.json")
    if (not manifest["ready"] or not manifest.get("pilot_confirmed")
            or report["status"] != "cpu_only" or report["leaks"]
            or report["manifest"] != digest(manifest) or not template_matches(TEMPLATE, report["template"])
            or any(checksum(root/k) != v for k,v in report["checksums"].items())):
        raise ValueError("CPU dataset not verified")
    return manifest["config"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    root = run_dir(parser.parse_args().run)
    m = load(root/"manifest.json")
    print(prepare(m, root, tokenizer_for(m["config"]) if m["ready"] else None))
