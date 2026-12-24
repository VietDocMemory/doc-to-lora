"""Apply frozen Wikipedia QA diagnostics without writing any training artifacts."""
import argparse
from collections import Counter
from pathlib import Path

from .inventory import cached, checksum, digest, load, read_rows, run_dir, save, write_shard
from . import wiki_screen, wiki_strict


def screen(rows, articles, reject=wiki_screen.reject):
    kept, dropped, sample = [], [], []
    seen, ids = set(), set()
    for row in sorted(rows, key=lambda r: digest([42, r["id"]])):
        if row["id"] in ids:
            raise ValueError("duplicate QA id")
        ids.add(row["id"])
        article_id = row["article_id"]
        reason = reject(row, articles[article_id])
        if reason:
            dropped.append(dict(row, reason=reason))
            continue
        kept.append(row)
        if article_id not in seen and len(sample) < 50:
            sample.append(row)
            seen.add(article_id)
    return kept, dropped, sample


def run(root):
    strict = root.name == "wiki100_v4"
    if root.name not in {"wiki100_v3", "wiki100_v4"}:
        raise ValueError("Unknown diagnostic run")
    folder = root / "awq14"
    meta = load(folder / "generation.json")
    config = load(root / "screen_config.json")
    audit = load(root / "audit.json")
    base = checksum(Path(wiki_screen.__file__))
    expected = dict(sha=base, scope="diagnostic_only",
                    sample="sort survivors by digest([42,id]), first per article, first 50 unique articles")
    if strict:
        expected.update(base=base, sha=checksum(Path(wiki_strict.__file__)),
                        sample="digest([42,id]) sorted, one per article, 50; all surviving articles")
    if (config != expected or audit["status"] != "diagnostic_only"
            or meta["articles"] != audit["sha256"]
            or meta["articles"] != checksum(root / "articles.jsonl")
            or not cached(folder / "qa.jsonl", digest(meta))
            or meta["scope"] != "diagnostic_only"):
        raise ValueError("Changed screen or Wikipedia inputs")
    source = list(read_rows(root / "articles.jsonl"))
    articles = {r["id"]: r for r in source}
    if len(articles) != len(source):
        raise ValueError("duplicate article id")
    kept, dropped, sample = screen(read_rows(folder / "qa.jsonl"), articles,
                                   wiki_strict.reject if strict else wiki_screen.reject)
    signature = digest([meta, config, checksum(folder / "qa.jsonl")])
    out = folder / "screen"
    for name, batch in (("candidates", kept), ("excluded", dropped), ("sample50", sample)):
        write_shard(out / f"{name}.jsonl", batch, signature)
    fields = ("title", "url", "history", "license", "revision", "context")
    review = [dict(row, **{k: articles[row["article_id"]][k] for k in fields},
                   scope="diagnostic_only", signature=signature) for row in sample]
    write_shard(out / "review.jsonl", review, signature)
    report = dict(signature=signature, scope="diagnostic_only", kept=len(kept),
                  articles=len({r["article_id"] for r in kept}), sampled=len(sample),
                  exclusions=Counter(r["reason"] for r in dropped))
    save(out / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("wiki100_v3", "wiki100_v4"), default="wiki100_v3")
    print(run(run_dir("v4_inventory") / parser.parse_args().run))
