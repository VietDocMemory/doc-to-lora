"""Review receipts bind human decisions to a specific sample and input signature."""
from collections import Counter, defaultdict
from math import ceil

from .inventory import digest, load, read_rows, save, atomic


def review_batch(rows, stage, signature):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["kind" if stage == "questions" else "source"]].append(r)
    return [dict(r, bucket=k, signature=signature) for k in sorted(buckets)
            for r in sorted(buckets[k], key=lambda x: digest([42,x["id"]]))[:50]]


def approved(sample, decisions, signature):
    by_id = {r["id"]: r for r in sample}
    if not sample or len(by_id) != len(sample) or len(decisions) != len(sample):
        return False
    if set(by_id) != {r["id"] for r in decisions}:
        return False
    total, passed = Counter(), Counter()
    for vote in decisions:
        item = by_id[vote["id"]]
        if (item["signature"] != signature or vote.get("signature") != signature
                or vote.get("leak") is not False or not (vote.get("reviewer") or "").strip()
                or not isinstance(vote.get("ok"), bool)
                or (not vote["ok"] and not (vote.get("reason") or "").strip())):
            return False
        total[item["bucket"]] += 1
        passed[item["bucket"]] += vote["ok"]
    return all(passed[k]*100 >= n*95 for k,n in total.items())


def issue(root, rows, stage, signature, elapsed):
    vote_signature = digest([signature,rows])
    sample = review_batch(rows, stage, vote_signature)
    atomic(root/"sample.jsonl", sample)
    save(root/"batch.json", dict(signature=signature, digest=digest(sample),
                                vote_signature=vote_signature, seconds=elapsed, n=len(rows)))


def verify_reviewed(root, rows):
    """Match reviewed outputs, including hashes of teacher tensors, before export."""
    sample = {r["id"]:r for r in read_rows(root/"sample.jsonl")}
    for r in rows:
        expected = sample.pop(r["id"],None)
        if expected:
            for k,v in expected.items():
                if k not in {"bucket","signature"} and r.get(k) != v:
                    raise ValueError(f"Reviewed output changed: {r['id']}")
        yield r
    if sample:
        raise ValueError("Reviewed examples missing from expansion")


def authorize(root, signature, targets, hourly):
    record = load(root/"batch.json")
    sample = list(read_rows(root/"sample.jsonl"))
    votes = list(read_rows(root/"decisions.jsonl"))
    if (record["signature"] != signature or record["digest"] != digest(sample)
            or not approved(sample, votes, record["vote_signature"])):
        raise ValueError("Sample missing, stale, leaked or below 95%")
    rejected = {v["id"] for v in votes if not v["ok"]}
    totals = Counter(r["bucket"] for r in sample)
    passed = Counter(r["bucket"] for r in sample if r["id"] not in rejected)
    estimate = {k:ceil(targets[k]*n/passed[k]) for k,n in totals.items()}
    hours = sum(estimate.values()) * record["seconds"] / record["n"] / 3600
    if hourly is not None:
        save(root/"estimate.json", dict(candidates=estimate, hours=hours, cost=hours*hourly))
    return rejected
