"""Speed and samples from a pilot of scripts/run_slurm_data.sh.

    python scripts/vi_meta/pilot_report.py RUN_DIR MARKER ANSWER_LIMIT

Only files newer than MARKER count, because earlier questions and answers come from the cache.
"""
import json
from pathlib import Path
import random
import sys


def rows(path):
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def hours(folder, since, total, per_file=1):
    """Hours for all items at the pace of the new files, or None when there are too few."""
    times = sorted(t for t in (p.stat().st_mtime for p in Path(folder).glob("*.jsonl")) if t > since)
    if len(times) < 3 or times[-1] == times[0]:
        return len(times), None
    return len(times), total / ((len(times) - 1) * per_file / (times[-1] - times[0])) / 3600


def main(run, marker, limit):
    run, since = Path(run), Path(marker).stat().st_mtime
    passages = rows(run / "passages.jsonl")
    questions = {q["id"]: q for q in rows(run / "gemma/questions.jsonl")}
    answers = rows(run / f"teacher/answers{limit}.jsonl")
    done = len(list((run / "gemma/raw").glob("*.jsonl")))
    new, ask = hours(run / "gemma/raw", since, max(0, len(passages) - done))
    expected = sum(p.get("questions", 5) for p in passages)
    shards, answer = hours(run / "teacher/cache", since, expected, 64)
    show = lambda h: "unknown (too few new files)" if h is None else f"about {h:.1f} h"
    print(f"Questions: {new} new passages, the rest takes {show(ask)}")
    print(f"Answers: {shards} new batches of 64, all {expected} take {show(answer)}")
    print(f"Answers cut off or unusable: {sum(not a['accepted'] for a in answers)}/{len(answers)}")
    for a in random.Random(42).sample(answers, min(20, len(answers))):
        q = questions[a["id"]]
        print(f"\n[{q['lang']}] {q['question']}\n  reference: {q['reference']}\n  Qwen: {a['answer'][:300]}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
