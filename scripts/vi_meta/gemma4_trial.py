"""Check a fresh Wikipedia cohort on CPU; --execute runs the diagnostic only."""
import argparse
from collections import Counter
import math
from pathlib import Path
import re
from time import monotonic
from urllib.parse import unquote

from scripts.prepare_vi_datasets import normalized
from . import gemma4, generate, wiki_screen, wiki_strict
from .inventory import CONFIG, cached, checksum, digest, load, read_rows, run_dir, save, write_shard
from .review import approved

HISTORY = ("wiki100", "wiki100_v2", "wiki100_v3", "wiki100_v4")
SCOPE = "diagnostic_only"


def validate_articles(articles: list[dict], history: list[dict]) -> None:
    if len(articles) != 100 or len(history) != 400:
        raise ValueError("Require 100 new articles and four previous cohorts of 100")
    source = load(CONFIG)["sources"]["wikipedia"]
    if Counter(row.get("shard") for row in articles) != {s: 25 for s in source["splits"]}:
        raise ValueError("Expected 25 articles per Wikipedia shard")
    for row in articles:
        if (row.get("revision") != source["revision"]
                or row.get("license") not in ("CC BY-SA 3.0", source["license"])
                or not str(row.get("url", "")).startswith("https://vi.wikipedia.org/wiki/")
                or not all(isinstance(row.get(k), str) and row[k].strip()
                           for k in ("title", "history", "context"))):
            raise ValueError("Incomplete Wikipedia source information")

    seen, windows = set(), set()
    for i, row in enumerate(history + articles):
        text = normalized(row.get("context", ""))
        url = unquote(row.get("url", "")).split("#")[0].split("?")[0].replace("_", " ")
        if row.get("id") is None or not str(row["id"]).strip() or not url or not text:
            raise ValueError("Missing Wikipedia identity or context")
        keys = {("id", str(row["id"])), ("url", normalized(url)), ("context", text)}
        # Any shared 70-word passage also contains a shared 45-word passage.
        words = re.findall(r"\w+", text)
        spans = {hash(tuple(words[j:j+45])) for j in range(len(words)-44)}
        if keys & seen or (i >= len(history) and spans & windows):
            raise ValueError("Duplicate or overlapping Wikipedia article")
        seen.update(keys)
        windows.update(spans)


def review_sample(rows: list[dict]) -> list[dict]:
    selected = {}
    for row in sorted(rows, key=lambda r: digest([42, r["id"]])):
        selected.setdefault(row["article_id"], row)
        if len(selected) == 50:
            return list(selected.values())
    raise ValueError("Fewer than 50 articles with eligible QA; stop before review")


def inputs(root):
    history, hashes = [], {}
    for name in (*HISTORY, "wiki100_v5"):
        folder = root/name
        path = folder/"articles.jsonl"
        audit = load(folder/"audit.json")
        hashes[name] = checksum(path)
        rows = list(read_rows(path))
        if (len(rows) != 100 or audit.get("sha256") != hashes[name]
                or audit.get("status") != SCOPE):
            raise ValueError(f"Unverified cohort: {name}")
        if name in HISTORY:
            history.extend(rows)
    if audit.get("overlaps") != 0:
        raise ValueError("Require a clean benchmark overlap audit")
    validate_articles(rows, history)
    provenance = folder/"provenance.jsonl"
    votes = list(read_rows(provenance))
    verified = {r.get("id") for r in votes if r.get("native_vi") is True
                and all(isinstance(r.get(k), str) and r[k].strip() for k in ("basis", "reviewer"))}
    if len(votes) != 100 or verified != {r["id"] for r in rows}:
        raise ValueError("Provide verified provenance for every article")
    return rows, dict(cohorts=hashes, provenance=checksum(provenance), audit=checksum(folder/"audit.json"))


def trial_inputs(root):
    articles, sources = inputs(root)
    config = load(gemma4.CONFIG)
    code = {m.__name__: checksum(Path(m.__file__)) for m in (generate, wiki_screen, wiki_strict)}
    signature = digest([SCOPE, sources, gemma4.fingerprint(), code, checksum(__file__)])
    return articles, config, sources, signature


def signed_sample(rows, signature):
    sample = review_sample(rows)
    vote_signature = digest([signature, sample])
    return [dict(r, bucket="wiki100_v5", signature=vote_signature) for r in sample]


def require_review(root):
    out = root/"wiki100_v5"/"gemma4_bf16"
    if not (out/"decisions.jsonl").is_file():
        raise ValueError("Missing independent Gemma trial review")
    _, _, _, signature = trial_inputs(root)
    candidates, path = out/"candidates.jsonl", out/"sample50.jsonl"
    if not cached(candidates, signature) or not cached(path, signature):
        raise ValueError("Changed Gemma trial artifacts")
    sample = signed_sample(read_rows(candidates), signature)
    votes = list(read_rows(out/"decisions.jsonl"))
    if (sample != list(read_rows(path)) or len({v.get("id") for v in votes}) != 50
            or not approved(sample, votes, sample[0]["signature"])):
        raise ValueError("Gemma trial review stale, leaked or below 48/50")


def run(root, *, execute=False, hourly=0):
    out = root/"wiki100_v5"/"gemma4_bf16"
    if out.exists():
        raise FileExistsError(f"Frozen trial: {out}")
    articles, config, sources, signature = trial_inputs(root)
    report = dict(scope=SCOPE, signature=signature, config=config, sources=sources, articles=len(articles))
    if not execute:
        return report
    if not math.isfinite(hourly) or hourly <= 0:
        raise ValueError("Supply the approved rate with --hourly")

    import torch
    start = monotonic()
    ask = gemma4.backend(config["revision"])
    out.mkdir()
    errors = []

    def record(text):
        try:
            return ask(text)
        except gemma4.OutputError as exc:
            errors.append(dict(prompt_sha256=digest(text), reason=str(exc)))
            return []

    queue = [dict(row, article_id=row["id"], kind="single") for row in articles]
    rows = generate.generate(queue, record, out/"shards", signature, model_id=gemma4.MODEL)
    seconds = monotonic() - start
    kept, exclusions = [], Counter()
    for row in rows:
        reason = wiki_strict.reject(row, row)
        if reason:
            exclusions[reason] += 1
        else:
            row.pop("split")
            kept.append(dict(row, scope=SCOPE, signature=signature))
    report.update(seconds=seconds, hourly=hourly, estimated_cost=seconds*hourly/3600,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  errors=len(errors), exclusions=exclusions, grounded=len(rows), kept=len(kept),
                  coverage=len({r["article_id"] for r in kept}))
    write_shard(out/"errors.jsonl", errors, signature)
    write_shard(out/"candidates.jsonl", kept, signature)
    save(out/"report.json", report)
    write_shard(out/"sample50.jsonl", signed_sample(kept, signature), signature)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run only after GPU budget approval")
    parser.add_argument("--hourly", type=float, default=0)
    args = parser.parse_args()
    try:
        print(run(run_dir("v4_inventory"), execute=args.execute, hourly=args.hourly))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
