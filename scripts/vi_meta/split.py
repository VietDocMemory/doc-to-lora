"""Group original documents before allocation and audit final rendered contexts."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import re

from scripts.prepare_vi_datasets import normalized
from .inventory import digest


def passage_pairs(docs, frozen, directory):
    """External sort of complete word windows. Keep RAM bounded on long texts.

    Hashes are ephemeral within one process. A collision conservatively links
    two documents; a shared window always hashes into the same partition.
    """
    import numpy as np
    size = len(docs)
    dtype = np.dtype([("key","i8"),("doc","u4")])
    flags = np.zeros(size,dtype=bool)
    flags[list(frozen)] = True
    buckets = 64 if size > 1000 else 1
    for width in ([70,45] if frozen else [70]):
        paths = [directory/str(i) for i in range(buckets)]
        buf = np.empty(500_000, dtype=dtype)
        offset = 0

        def flush(n):
            block = buf[:n]
            parts = block["key"] % buckets
            ordered = block[parts.argsort(kind="stable")]
            stops = np.bincount(parts,minlength=buckets).cumsum()
            start = 0
            for path, stop in zip(paths,stops):
                with path.open("ab") as f:
                    ordered[start:stop].tofile(f)
                start = stop

        for index, text in enumerate(docs):
            words = re.findall(r"\w+", normalized(text))
            if len(words) < width:
                continue
            raw = (" ".join(words)+" ").encode()
            ends = [0]+[m.end() for m in re.finditer(b" ",raw)]
            hashes = np.fromiter((hash(raw[a:b]) for a,b in zip(ends,ends[width:])),
                                 dtype=np.int64, count=len(words)-width+1)
            while len(hashes):
                n = min(len(hashes), len(buf)-offset)
                buf["key"][offset:offset+n] = hashes[:n]
                buf["doc"][offset:offset+n] = index
                hashes = hashes[n:]
                offset += n
                if offset == len(buf):
                    flush(offset)
                    offset = 0
        flush(offset)
        for path in paths:
            data = np.fromfile(path,dtype=dtype)
            path.unlink()
            keys = data["key"]
            if width == 45:
                wanted = keys[flags[data["doc"]]]
                data = data[np.isin(keys,wanted,kind="sort")]
                keys = data["key"]
            if len(data) < 2:
                continue
            order = keys.argsort(kind="stable")
            ordered, ids = keys[order], data["doc"][order].astype(np.int64)
            same = (ordered[:-1] == ordered[1:]) & (ids[:-1] != ids[1:])
            for code in np.unique(ids[:-1][same]*size + ids[1:][same]):
                yield divmod(int(code),size)


def _links(rows):
    parents, keys, contexts = {}, {}, {}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def link(i, j):
        a, b = sorted((root(i), root(j)))
        parents[b] = a

    frozen = set()
    for r in rows:
        i = r["id"]
        parents[i] = i
        for key in r["doc_keys"] + ([r["group_id"]] if "group_id" in r else []):
            link(i, keys.setdefault(key, i))
        if r["context"]:
            key = digest(normalized(r["context"]))
            link(i, contexts.setdefault(key, i))
            if r["role"] == "frozen":
                frozen.add(contexts[key])
    if len(parents) != len(rows):
        raise ValueError("duplicate input ID")
    representatives = set(contexts.values())
    ids, docs, special = [], [], set()
    for r in rows:
        if r["id"] in representatives:
            if r["id"] in frozen:
                special.add(len(ids))
            ids.append(r["id"])
            docs.append(r["context"])
    with TemporaryDirectory(dir=".") as scratch:
        for a,b in passage_pairs(docs,special,Path(scratch)):
            link(ids[a],ids[b])
    return {i: root(i) for i in parents}


def partition(rows, seed=42):
    rows = sorted(rows, key=lambda r: r["id"])
    groups = _links(rows)
    roles = defaultdict(set)
    result = {k: [] for k in ("train", "validation", "queue", "rejected", "protected")}
    eligible = defaultdict(list)
    pairs = set()
    for r in rows:
        g = groups[r["id"]]
        roles[g].add(r["role"])
        if r["role"] != "candidate":
            result["protected"].append(r)
        elif r["source_split"] != "train" or r["source"] not in {"viquad","vimqa","bid","wikiqa","wikipedia","fineweb"}:
            roles[g].add("reserved")
        elif r.get("reason") == "unresolved_origin":
            roles[g].add("reserved")
    for r in rows:
        if r["role"] != "candidate":
            continue
        g = groups[r["id"]]
        pair = digest([normalized(r["context"]), normalized(r["question"])])
        reason = r.get("reason", "")
        if roles[g] & {"reserved", "frozen"}:
            reason = "holdout"
        elif pair in pairs:
            reason = "duplicate"
        item = dict(r, group_id=g, pilot_seen="pilot" in roles[g], reason=reason)
        if reason:
            result["rejected"].append(item)
        else:
            pairs.add(pair)
            eligible[g].append(item)
    for group in sorted(eligible, key=lambda g: digest([seed, g])):
        batch = eligible[group]
        can_validate = roles[group] == {"candidate"} and all(r["question"] for r in batch)
        split = "validation" if can_validate and len(result["validation"])+len(batch) <= 1000 else "train"
        for r in batch:
            result[split if r["question"] else "queue"].append(r)
    return result


def audit_windows(parts):
    rows = [r for name in ("protected","train","validation","queue") for r in parts[name]]
    groups = _links(rows)
    roles = defaultdict(set)
    for name in ("protected","train","validation","queue"):
        for r in parts[name]:
            roles[groups[r["id"]]].add(r["role"] if name == "protected" else name)
    out = dict(parts, rejected=list(parts["rejected"]))
    for name in ("train","validation","queue"):
        out[name] = []
        for r in parts[name]:
            tags = roles[groups[r["id"]]]
            if tags & {"reserved","frozen"} or ("validation" in tags and len(tags) > 1):
                out["rejected"].append(dict(r, reason="window_overlap"))
            else:
                out[name].append(r)
    return out
