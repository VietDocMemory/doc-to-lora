"""Group original documents before allocation and audit final rendered contexts."""
from collections import defaultdict
import re

from scripts.prepare_vi_datasets import normalized
from scripts.tiered_sources import passage_fingerprints
from .inventory import digest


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
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate input ID")
    # Winnowing supplies candidates; confirm the exact threshold before union.
    for width in (45, 70):
        if width == 45 and not frozen:
            continue
        owners = {}
        for i in sorted(contexts.values(), key=lambda i: (i not in frozen if width == 45
                                                         else by_id[i]["role"] != "candidate")):
            text = by_id[i]["context"]
            anchors = passage_fingerprints(text, width - 6)
            matches = {j for a in anchors for j in owners.get(a, ()) if root(i) != root(j)}
            if matches:
                words = re.findall(r"\w+", normalized(text))
                spans = {tuple(words[n:n+width]) for n in range(len(words)-width+1)}
                for j in matches:
                    if root(i) == root(j):
                        continue
                    other = re.findall(r"\w+", normalized(by_id[j]["context"]))
                    if any(tuple(other[n:n+width]) in spans for n in range(len(other)-width+1)):
                        link(i, j)
            if (width == 70 and by_id[i]["role"] == "candidate") or (width == 45 and i in frozen):
                for a in anchors:
                    owners.setdefault(a, []).append(i)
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
        elif r["source_split"] != "train" or r["source"] not in {"viquad","vimqa","bid","wikiqa","wikipedia"}:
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
