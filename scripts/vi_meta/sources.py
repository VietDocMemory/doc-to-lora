"""Adapt pinned local snapshots only. Preserve all holdouts, even unlabelled ones."""
import csv
import re

from scripts.tiered_sources import wiki_group, source_group
from .inventory import checksum, digest, read_rows


def records(path):
    if path.endswith(".jsonl"):
        yield from read_rows(path)
    elif path.endswith(".csv"):
        with open(path, encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)
    else:
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(256):
            yield from batch.to_pylist()


def adapt(source, r):
    if source == "fineweb":
        return r["text"], [r["url"]] if r.get("url") else [], "", []
    if source == "vimqa":
        parts = dict(zip(r["context"]["title"], r["context"]["sentences"], strict=True))
        facts = r["supporting_facts"]
        titles = list(dict.fromkeys(facts["title"]))
        text = "\n\n".join(t + "\n" + " ".join(parts[t]) for t in titles)
        spans = [parts[t][i] if 0 <= i < len(parts[t]) else ""
                 for t, i in zip(facts["title"], facts["sent_id"], strict=True)]
        if len(set(map(str.casefold,titles))) < 2:
            spans = []
        return text, [wiki_group(t, "vi") for t in titles], r["answer"], spans
    if source == "wikipedia":
        return r["text"], [wiki_group(r["title"], "vi"), r["url"]], "", []
    text = r["context"]
    if source == "bid":
        match = re.search(r"^(.*?)\s+Điều\s+(\d+[a-z]?)\b", text, re.I)
        statute = "24/2024/NĐ-CP" if match and "nghị định" in match[1].lower() else "22/2023/QH15"
        keys = [f"vi:bidding:{statute}:{match[2]}"] if match else []
        answer = r["extractive_answer"]
    else:
        keys = [wiki_group(r["title"], "vi")]
        if source == "viquad":
            answer = "" if r["is_impossible"] or not r["answers"] else next(iter(r["answers"]["text"]), "")
        else:
            answer = r["answer"]
    return text, keys, answer, [answer]


def candidates(manifest):
    if not manifest["ready"]:
        raise ValueError("incomplete inventory")
    aliases = manifest["loogle_keys"]
    en_groups = {source_group("bigai-nlco/LooGLE", k[7:]):v for k,v in aliases.items()
                 if k.startswith("doc_id:")}
    for name, file in sorted(manifest["files"].items(), key=lambda item: item[1]["role"] == "candidate"):
        src, split = name.split("/")[0], name.split("/")[-1]
        path, role = file["path"], file["role"]
        if checksum(path) != file["sha256"]:
            raise ValueError(f"Snapshot changed: {name}")
        seen = set()
        for n, r in enumerate(records(path)):
            if src in {"legacy", "tier", "translated", "loogle"}:
                current_role = role
                text = r.get("context") or ""
                keys = list(r.get("document_ids", []))
                if "doc_group_id" in r:
                    keys.append(r["doc_group_id"])
                if "example_id" in r:
                    keys.append(f'{r["source_repo"]}:{r.get("source_split",split)}:{r["example_id"]}')
                if src in {"translated","loogle"}:
                    keys.append(aliases[f'{split}:{r["id"]}'])
                if r.get("source") == "bigai-nlco/LooGLE":
                    keys.append(en_groups[r["doc_group_id"]])
                    current_role = "reserved"
                label = digest([keys, text])
                if label not in seen:
                    seen.add(label)
                    yield dict(id=name+label, context=text, doc_keys=keys, role=current_role)
                continue
            text, keys, answer, evidence = adapt(src, r)
            if "id" in r:
                keys.append(f'{manifest["config"]["sources"][src]["repo"]}:{split}:{r["id"]}')
            reason = ""
            question = r.get("question", "")
            if src in ("wikipedia", "fineweb"):
                # Bound the CPU first pass independently for every dump shard.
                if not 900 <= len(text) <= 10000 or not r.get("url"):
                    continue
                if src == "wikipedia" and not r["url"].startswith("https://vi.wikipedia.org/"):
                    continue
                if len(seen) >= (8000 if src == "fineweb" else 2000):
                    break
                seen.add(r.get("id") or r["url"])
                kind = "reasoning" if int(digest(keys)[:4], 16) % 4 == 0 else "general"
                split = "train"
            else:
                kind = "multi-hop" if src == "vimqa" else "extractive"
                if not question or not answer or not evidence or not all(e and e in text for e in evidence):
                    reason = "missing_evidence"
            if not keys or not text or any(k in aliases for k in keys):
                reason = "unresolved_origin"
            if not manifest["config"]["research_basis"].get(src):
                reason = "unverified_license"
            if "generator" in manifest["config"]:
                from .v4 import eligible
                if not eligible(src, r):
                    reason = "outside_scope"
                if src in ("wikipedia", "fineweb"):
                    kind = "single"
            yield dict(id=f"{name}:{n}", source=src, source_split=split, doc_keys=keys,
                       context=text, question=question, reference=answer, evidence=evidence,
                       role=role, reason=reason, kind=kind)
