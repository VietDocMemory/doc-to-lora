"""Build, export and verify the Vietnamese and English tiered QA benchmarks."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

if __package__:
    from .prepare_vi_datasets import MODEL, REFUSAL, normalized, qa_row
    from .vi_pipeline import ROOT, load_env, required_env
else:
    from prepare_vi_datasets import MODEL, REFUSAL, normalized, qa_row
    from vi_pipeline import ROOT, load_env, required_env


REFUSALS = {
    "vi": REFUSAL,
    "en": "Based on the information provided in the context, there is insufficient data to answer this question.",
}
LEGAL = "NamSyntax/Vietnamese-Legal-QA-RAG"
STRESS = "daudaudinang/vn-enterprise-rag-bench300"
SQUAD = "rajpurkar/squad_v2"
QUAD = "namviet157/VietDoc"
QUAD_VAL = "taidng/UIT-ViQuAD2.0"
MLQA = "google/xtreme"
HERMES = "ura-hcmut/ViHERMES"
SEC = "Dainn98/ViSecQA"
LOOGLE = "bigai-nlco/LooGLE"
FINANCE = "PatronusAI/financebench"
NQ = "google-research-datasets/natural_questions"
QASPER = "allenai/qasper"
BID = "ntphuc149/ViBidLQA"
BID_V1 = "ntphuc149/ViBidLQA_v1"
HVU = "DANGDOCAO/GeneratingQuestions"
WIKI = "HienNGuit/Domain-ViWikiQA"
BKAI = "sailor2/Vietnamese_RAG"
TINY = {
    "vi": [(LEGAL, False, 142), (LEGAL, True, 175), (HERMES, False, 80), (SEC, False, 50)],
    "en": [(LOOGLE, False, 150), (FINANCE, False, 50), (SQUAD, True, 200)],
}
TARGETS = {
    "small": {"train": 3000, "test": 500},
    "medium": {"train": 15000, "validation": 1000, "test": 2000},
}
PREFERENCES = {
    ("vi", "small"): {BID: 1000, HVU: 1200, WIKI: 800, HERMES: 200, BKAI: 200, MLQA: 100},
    ("en", "small"): {NQ: 1500, SQUAD: 1200, LOOGLE: 400, QASPER: 300, MLQA: 100},
    ("vi", "medium"): {HVU: 5000, BID: 3500, WIKI: 2500, QUAD: 5000},
    ("en", "medium"): {NQ: 7000, SQUAD: 6000, QASPER: 2000},
}
MEDIUM_TEST = {
    "vi": {HVU: 700, WIKI: 500, BID: 400, QUAD_VAL: 250, "securities_news": 150},
    "en": {MLQA: 400, LOOGLE: 250, FINANCE: 50},
}
VI_TEST_CAPS = {HVU: 750, WIKI: 550, BID: 450, QUAD_VAL: 300, "securities_news": 150}
VI_SMALL_TRAIN = {BID: 700, HVU: 1000, WIKI: 750, QUAD: 550}
# Tiny explicitly sources these compact, independently annotated QA. Broad
# contexts remain mandatory for their use outside Tiny.
COMPACT_TINY = {HERMES, SEC}
REGROUP = {BID, BID_V1, HVU, WIKI, QUAD, QUAD_VAL, MLQA, SQUAD, HERMES, SEC, BKAI}


def digest(*parts):
    return sha256("\x1f".join(parts).encode()).hexdigest()


@dataclass(slots=True)
class Candidate:
    sample_id: str
    source: str
    domain: str
    group: str
    lang: str
    context: str
    question: str
    answer: str | None
    origin_split: str = ""
    evidence: str = ""
    prior_trap: bool | None = None


class Budget:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.overhead = self.chat_length("")

    def chat_length(self, text):
        return len(self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True,
            add_generation_prompt=True, return_dict=False,
        ))

    @lru_cache(maxsize=8192)
    def count(self, text):
        return self.chat_length(text) - self.overhead

    @lru_cache(maxsize=8192)
    def chunk_size(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    @lru_cache(maxsize=128)
    def chunks(self, text, preserve=False):
        offsets = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True,
            verbose=False,
        )["offset_mapping"]
        if preserve and self.chunk_size(text) <= 512:
            return (text,)
        chunks = []
        start = 0
        cursor = 0
        while start < len(offsets) and len(chunks) < 8:
            end = min(start + 490, len(offsets))
            if end < len(offsets):
                while end > start and offsets[end - 1][1] > offsets[end][0]:
                    end -= 1
            cut = offsets[end - 1][1] if end < len(offsets) else len(text)
            if preserve and end < len(offsets):
                cut = text.rfind("\n\n", cursor + 1, cut + 2)
                if cut < 0:
                    return ()
            elif cut < len(text):
                # Use an existing whitespace boundary where possible, so the
                # separator does not alter a source word or an answer span.
                window_start = max(cursor + 1, cut - 64)
                for position in range(cut, window_start - 1, -1):
                    if text[position].isspace() or text[position - 1].isspace():
                        cut = position
                        break
            chunk = text[cursor:cut] if preserve else text[cursor:cut].strip()
            if chunk and self.chunk_size(chunk) <= 512:
                chunks.append(chunk)
            else:
                return ()
            if cut >= len(text):
                break
            cursor = cut + (2 if preserve else 0)
            start = end
            while start and offsets[start - 1][0] >= cursor:
                start -= 1
            while start < len(offsets) and offsets[start][1] <= cursor:
                start += 1
        if preserve and "\n\n".join(chunks) != text:
            return ()
        return tuple(chunks)

    @lru_cache(maxsize=32)
    def token_offsets(self, text):
        return self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False,
        )["offset_mapping"]

    def pack(self, row, passages):
        if row.source == LEGAL:
            return self.chunks(row.context, preserve=True)
        # Keep the original evidence first when regrouping short passages.
        anchor = row.evidence or row.context
        window = None
        if row.answer is not None and row.source in REGROUP:
            window = passages.get(row.group, {}).get(row.context)
        if window is not None:
            chunks, normalized_context = self.wide_chunks(window)
            return chunks if normalized(anchor) in normalized_context else ()
        text = row.context
        if len(text.encode("utf-8")) < 2048:
            return ()
        offsets = self.token_offsets(text)
        if len(offsets) < 2040:
            return ()
        start = text.find(anchor) if anchor else 0
        if start < 0:
            return ()
        if len(offsets) > 3900:
            from bisect import bisect_left

            center = bisect_left(offsets, (start, 0))
            begin = max(0, min(center - 1250, len(offsets) - 3900))
            text = text[offsets[begin][0]:offsets[begin + 3899][1]]
        chunks, normalized_context = self.wide_chunks(text)
        if anchor and normalized(anchor) not in normalized_context:
            # Chunk boundaries may introduce whitespace, but must not break
            # the only gold span or an explicitly annotated evidence string.
            return ()
        return chunks

    @lru_cache(maxsize=1024)
    def wide_chunks(self, text):
        chunks = self.chunks(text)
        context = "\n\n".join(chunks)
        if not 2048 <= self.count(context) <= 4096:
            return (), ""
        return chunks, normalized(context)

    def compact(self, row):
        chunks = self.chunks(row.context)
        if not chunks:
            return ()
        rendered = "\n\n".join(chunks)
        if normalized(rendered) != normalized(row.context) or self.count(rendered) >= 2048:
            return ()
        return chunks

    def group_windows(self, candidates):
        groups = defaultdict(dict)
        for row in candidates:
            if row.answer is not None and row.source in REGROUP:
                groups[row.group][row.context] = None
        result = {}
        for group, passages in groups.items():
            windows = {}
            blocks = []
            parts, count = [], 0
            for text in passages:
                size = self.chunk_size(text) + 2
                if size >= 3700:
                    continue
                if parts and count + size > 3700:
                    blocks.append((parts, count))
                    parts, count = [], 0
                parts.append((text, size))
                count += size
            if parts:
                blocks.append((parts, count))
            for index, (parts, count) in enumerate(blocks):
                if count < 2080 and index:
                    extra = []
                    for text, size in reversed(blocks[index - 1][0]):
                        if count + size <= 3700:
                            count += size
                            extra.append((text, size))
                        if count >= 2400:
                            break
                else:
                    extra = []
                if count >= 2040:
                    context = "\n\n".join(text for text, _ in [*reversed(extra), *parts])
                    windows.update((text, context) for text, _ in parts)
            result[group] = windows
        return result


def assign_groups(rows, pilot, tiny, test_only):
    result = {}
    for row in rows:
        group = row.group
        if group in result:
            continue
        if group in pilot:
            split = "train"
        elif group in tiny or group in test_only:
            split = "test"
        else:
            bucket = int(digest("tiered-42", group)[:8], 16) % 100
            split = "train" if bucket < 79 else "validation" if bucket < 87 else "test"
        result[group] = split
    return result


def parquet_rows(rows, split):
    if split != "train":
        return [qa_row(row["context"], [(row["question"], row["answer"])]) for row in rows]
    groups = defaultdict(list)
    for row in rows:
        groups[row["context"]].append((row["question"], row["answer"]))
    return [qa_row(context, pairs) for context, pairs in groups.items()]


def rebalance_holdouts(rows, assignments, pilot):
    sizes = Counter(row["doc_group_id"] for row in rows if row["doc_group_id"] in assignments)
    totals = Counter()
    for group, count in sizes.items():
        totals[assignments[group]] += count
    movable = sorted(
        (group for group in sizes if assignments[group] == "train" and group not in pilot),
        key=lambda group: (sizes[group], group),
    )
    for split in ("validation", "test"):
        target = TARGETS["medium"][split]
        if totals[split] >= target:
            continue
        for group in movable:
            count = sizes[group]
            if assignments[group] != "train" or totals["train"] - count < TARGETS["medium"]["train"]:
                continue
            assignments[group] = split
            totals["train"] -= count
            totals[split] += count
            if totals[split] >= target:
                break


def select(rows, size, quotas, negative_target=None):
    selected = {}
    counts = Counter()
    by_source = defaultdict(list)
    for row in rows:
        source = BID if row["source"] == BID_V1 else row["source"]
        by_source[source].append(row)

    def take(row):
        impossible = row["is_impossible"]
        if len(selected) >= size or row["sample_id"] in selected:
            return
        if negative_target is not None:
            limit = negative_target if impossible else size - negative_target
            if counts[impossible] >= limit:
                return
        selected[row["sample_id"]] = row
        counts[impossible] += 1

    for source, quota in quotas.items():
        before = len(selected)
        for row in by_source[source]:
            if len(selected) - before >= quota:
                break
            take(row)
    for row in rows:
        take(row)
    # If the source labels cannot support the requested mix, fill the total
    # with verified rows and report the observed mix instead of relabeling.
    for row in rows:
        if len(selected) == size:
            break
        selected.setdefault(row["sample_id"], row)
    return list(selected.values())


def quota_source(source):
    if source in {SEC, BKAI}:
        return "securities_news"
    return BID if source == BID_V1 else source


def capped_test(rows, size, targets, caps):
    selected, ids, counts = [], set(), Counter()
    by_source = defaultdict(list)
    for row in rows:
        by_source[quota_source(row["source"])].append(row)
    for limits in (targets, caps):
        for source, limit in limits.items():
            for row in by_source[source]:
                if len(selected) == size:
                    return selected
                if counts[source] >= min(limit, caps[source]):
                    break
                if row["sample_id"] not in ids:
                    ids.add(row["sample_id"])
                    counts[source] += 1
                    selected.append(row)
    return selected


def bundle_vi_passages(candidates, budget, protected):
    """Pack nearby source units into disjoint topic/act groups before splitting."""
    units = defaultdict(dict)
    eligible = {WIKI, BID, BID_V1, SEC, BKAI}
    for row in candidates:
        if row.source in eligible and row.group not in protected and row.answer is not None:
            units[row.group][row.context] = None
    clusters = defaultdict(set)
    for row in candidates:
        if row.group in units and row.source in eligible:
            domain = row.group.rsplit(":", 1)[0] if row.source in {BID, BID_V1} else row.domain
            clusters[row.group].add((row.source, domain))
    buckets = defaultdict(list)
    for group, labels in clusters.items():
        if len(labels) == 1:
            buckets[next(iter(labels))].append(group)
    assigned = {}
    for key, groups in buckets.items():
        ordered = sorted(groups, key=lambda g: (int(g.rsplit(":", 1)[-1])
                         if key[0] in {BID, BID_V1} and g.rsplit(":", 1)[-1].isdigit() else 0, g))
        batch, size = [], 0
        for group in ordered:
            count = sum(budget.chunk_size(text) + 2 for text in units[group])
            if count >= 2800:
                continue
            batch.append(group)
            size += count
            if size >= 3400:
                combined = f"vi:bundle:{digest(*key, *batch)}"
                assigned.update((item, combined) for item in batch)
                batch, size = [], 0
        if size >= 2050:
            combined = f"vi:bundle:{digest(*key, *batch)}"
            assigned.update((item, combined) for item in batch)
    return [replace(row, group=assigned[row.group]) if row.group in assigned else row
            for row in candidates]


def vi_assignments(rows, pilot, reserved, test_only):
    by_group = defaultdict(Counter)
    for row in rows:
        if row["doc_group_id"] not in reserved and row["source"] not in {LEGAL, STRESS}:
            by_group[row["doc_group_id"]][quota_source(row["source"])] += 1
    assignments = {group: "test" if group in test_only and group not in pilot else "train"
                   for group in by_group}
    train_required = set(pilot)
    for source in (HVU, WIKI, BID):
        candidates = sorted(
            (group for group, counts in by_group.items()
             if counts[source] and assignments[group] == "train"),
            key=lambda group: (by_group[group][source], digest("train", group)),
        )
        capacity = sum(by_group[group][source] for group in candidates)
        # Reserve training evidence before taking whole groups for holdouts.
        # When the clean population is small, prioritize meeting the test cap
        # while retaining at least one original document group for training.
        count = max(1, min(VI_SMALL_TRAIN[source], capacity - VI_TEST_CAPS[source] - 100))
        kept = sum(by_group[group][source] for group in candidates if group in train_required)
        for group in candidates:
            if kept >= count:
                break
            if group not in train_required:
                train_required.add(group)
                kept += by_group[group][source]

    def allocate(split, quotas):
        have = Counter()
        for group, counts in by_group.items():
            if assignments[group] == split:
                have.update(counts)
        for source, quota in quotas.items():
            choices = sorted((group for group, counts in by_group.items()
                              if counts[source] and group not in train_required | test_only
                              and assignments[group] == "train"),
                             key=lambda group: (by_group[group][source], digest(split, group)))
            for group in choices:
                if have[source] >= quota:
                    break
                assignments[group] = split
                have.update(by_group[group])

    allocate("test", VI_TEST_CAPS)
    allocate("validation", {HVU: 500, WIKI: 400, BID: 200})
    rebalance_holdouts(rows, assignments, train_required)
    return assignments


def materialize(row, chunks):
    result = dict(sample_id=row.sample_id, source=row.source, domain=row.domain, lang=row.lang,
                  doc_group_id=row.group, chunks=chunks,
                  question=row.question, answer=row.answer if row.answer is not None else REFUSALS[row.lang],
                  is_impossible=row.answer is None)
    if row.prior_trap is not None:
        result["has_prior_trap"] = row.prior_trap
    return result


@lru_cache(maxsize=8192)
def join_chunks(chunks):
    return "\n\n".join(chunks)


def datasets_for(candidates, budget, pilot, test_only, fixed=None, vietnamese_only=False):
    if __package__:
        from .tiered_sources import FROZEN_PASSAGE_WORDS, link_vi_passages, passage_fingerprints
    else:
        from tiered_sources import FROZEN_PASSAGE_WORDS, link_vi_passages, passage_fingerprints

    fixed = fixed or {}
    reserved_fixed = {r["doc_group_id"] for splits in fixed.values() for rows in splits.values() for r in rows}
    frozen_ids = {r["sample_id"] for splits in fixed.values() for rows in splits.values() for r in rows}
    reserved_fixed.update(r.group for r in candidates if r.sample_id in frozen_ids)
    candidates = bundle_vi_passages(candidates, budget, pilot | test_only | reserved_fixed)
    groups = {row.sample_id: row for row in candidates}
    packed = defaultdict(list)
    compact = defaultdict(list)
    rejected = Counter()
    print("Assembling shared document windows", flush=True)
    passages = budget.group_windows(candidates)
    order = sorted(candidates, key=lambda r: (r.group, passages.get(r.group, {}).get(r.context, r.context),
                                              r.context, r.sample_id))
    for n, row in enumerate(order, 1):
        if n % 10000 == 0:
            print(f"Packed {n:,}/{len(candidates):,} candidate QA", flush=True)
        chunks = budget.pack(row, passages)
        if chunks:
            packed[row.lang].append(materialize(row, chunks))
        elif row.source in COMPACT_TINY and (chunks := budget.compact(row)):
            compact[row.lang].append(materialize(row, chunks))
        else:
            rejected[row.source] += 1
    # Re-check rendered windows: a matching span can cross paragraph or chunk
    # boundaries even if its source passages did not match individually.
    rendered = {}
    for row in packed["vi"] + compact["vi"]:
        rendered.setdefault((row["doc_group_id"], row["chunks"]), row["sample_id"])
    representatives = [replace(groups[sample_id], context=join_chunks(chunks))
                       for (_group, chunks), sample_id in rendered.items()]
    linked, pilot, test_only = link_vi_passages(representatives, fixed, pilot, test_only)
    mapped = {groups[row.sample_id].group: row.group for row in linked}

    def remap(rows):
        result = []
        for row in rows:
            group = mapped.get(row["doc_group_id"])
            if group is not None and not (row["source"] == QUAD_VAL and group in pilot):
                row["doc_group_id"] = group
                groups[row["sample_id"]] = replace(groups[row["sample_id"]], group=group)
                result.append(row)
        return result

    packed["vi"], compact["vi"] = remap(packed["vi"]), remap(compact["vi"])
    print("Rejected by context budget/evidence:", dict(rejected), flush=True)
    result = dict(fixed)
    for lang in (("vi",) if vietnamese_only else ("vi", "en")):
        prefix = "vietdoc" if lang == "vi" else "endoc"
        rows = sorted(packed[lang], key=lambda r: r["sample_id"])
        tiny_rows = rows + sorted(compact[lang], key=lambda r: r["sample_id"])
        initial = assign_groups((groups[r["sample_id"]] for r in rows), pilot, set(), test_only)
        tiny = {}
        tiny_progress = Counter()
        for source, impossible, quota in (TINY[lang] if not fixed else []):
            eligible = [r for r in tiny_rows if r["source"] == source and r["is_impossible"] == impossible
                        and r["doc_group_id"] not in pilot
                        and (source != SQUAD or groups[r["sample_id"]].origin_split == "validation")]
            for row in eligible[:quota]:
                tiny[row["sample_id"]] = row
            tiny_progress[(source, impossible)] += min(len(eligible), quota)
        for (_, impossible, quota), available in zip(TINY[lang] if not fixed else [],
                                                     tiny_progress.values(), strict=True):
            need = quota - available
            for row in sorted(rows, key=lambda r: initial[r["doc_group_id"]] != "test"):
                if need == 0:
                    break
                if (row["is_impossible"] == impossible and row["sample_id"] not in tiny
                        and row["doc_group_id"] not in pilot and row["source"] not in {STRESS, MLQA}):
                    tiny[row["sample_id"]] = row
                    need -= 1
        if not fixed:
            print(f"{prefix}_tiny contributions: {dict(Counter(r['source'] for r in tiny.values()))}",
                  flush=True)
        if f"{prefix}_tiny" not in fixed:
            result[f"{prefix}_tiny"] = {"test": list(tiny.values())}
        reserved = ({r["doc_group_id"] for r in tiny.values()} if f"{prefix}_tiny" not in fixed
                    else reserved_fixed)
        stress = [r for r in rows if r["source"] == STRESS]
        if lang == "vi" and "vietdoc_enterprise_stress" not in fixed:
            result["vietdoc_enterprise_stress"] = {"test": stress}
            frozen_passages = set()
            for row in [*tiny.values(), *stress]:
                frozen_passages.update(passage_fingerprints(join_chunks(row["chunks"]), FROZEN_PASSAGE_WORDS))
            windows = {(r["doc_group_id"], r["chunks"]) for r in rows if r["source"] not in {LEGAL, STRESS}}
            for group, chunks in windows:
                if frozen_passages.intersection(passage_fingerprints(join_chunks(chunks), FROZEN_PASSAGE_WORDS)):
                    reserved.add(group)
        remaining = [groups[r["sample_id"]] for r in rows if r["source"] not in {STRESS, LEGAL}]
        assignments = assign_groups(remaining, pilot, reserved, test_only)
        if lang == "vi":
            assignments = vi_assignments(rows, pilot, reserved, test_only)
        else:
            rebalance_holdouts([r for r in rows if r["doc_group_id"] not in reserved
                                and r["source"] not in {STRESS, LEGAL}], assignments, pilot)
        pools = defaultdict(list)
        for row in rows:
            group = row["doc_group_id"]
            if group not in reserved and group in assignments and row["source"] not in {LEGAL, STRESS}:
                pools[assignments[group]].append(row)
        for tier, targets in TARGETS.items():
            output = {}
            for split, size in targets.items():
                if tier == "medium" and split == "test":
                    quotas = MEDIUM_TEST[lang]
                else:
                    factor = size / sum(targets.values()) if tier == "small" else size / 15000
                    quotas = {source: round(count * factor) for source, count in PREFERENCES[lang, tier].items()}
                if tier == "small" and split == "test":
                    quotas = {MLQA: 100, **{k: v for k, v in quotas.items() if k != MLQA}}
                if lang == "vi" and tier == "small" and split == "train":
                    quotas = VI_SMALL_TRAIN
                options = pools[split]
                if tier == "small":
                    options = [r for r in options if not r["is_impossible"]]
                if lang == "vi" and tier == "medium" and split == "test":
                    output[split] = capped_test(options, size, quotas, VI_TEST_CAPS)
                else:
                    if lang == "vi" and tier == "small" and split == "test":
                        options = [r for r in options if r["source"] != QUAD_VAL]
                    output[split] = select(options, size, quotas, round(size * .2) if tier == "medium" else None)
                contribution = Counter(
                    quota_source(row["source"]) if lang == "vi" and tier == "medium" and split == "test"
                    else BID if row["source"] == BID_V1 else row["source"]
                    for row in output[split]
                )
                shortfalls = {k: v - contribution[k] for k, v in quotas.items() if contribution[k] < v}
                if shortfalls or len(output[split]) != size:
                    print(f"{prefix}_{tier}/{split}: {len(output[split])}/{size}; quota gaps {shortfalls}",
                          flush=True)
            result[f"{prefix}_{tier}"] = output
    return result, pilot


def verify(output, names, budget, pilot):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if __package__:
        from .tiered_sources import FROZEN_PASSAGE_WORDS, passage_fingerprints
    else:
        from tiered_sources import FROZEN_PASSAGE_WORDS, passage_fingerprints

    counts = []
    memberships = {}
    vi_passages, vi_contexts, frozen_passages = {}, set(), set()
    frozen_names = {"vietdoc_tiny", "vietdoc_enterprise_stress"}
    for name in frozen_names & set(names):
        with (output / "master_jsonl" / name / "test.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                frozen_passages.update(passage_fingerprints(json.loads(line)["context"], FROZEN_PASSAGE_WORDS))
    schema = pa.schema([("context", pa.string()), ("prompts", pa.list_(pa.string())),
                        ("responses", pa.list_(pa.string()))])
    for name, splits in names.items():
        for split in splits:
            with (output / "master_jsonl" / name / f"{split}.jsonl").open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            sizes, chunks, ids = [], [], set()
            for row in rows:
                context = row["context"]
                parts = row["chunks"]
                size = budget.count(context)
                compact_tiny = name.endswith("_tiny") and row["source"] in COMPACT_TINY
                bad = (row["sample_id"] in ids or row["split"] != split or not 1 <= len(parts) <= 8
                       or context != "\n\n".join(parts) or any(budget.chunk_size(x) > 512 for x in parts)
                       or (row["source"] != LEGAL and not compact_tiny and not 2048 <= size <= 4096)
                       or (row["is_impossible"] and row["answer"] != REFUSALS[row["lang"]])
                       or (split != "train" and row["doc_group_id"] in pilot)
                       or (split != "test" and row["source"] in {MLQA, STRESS}))
                if bad:
                    raise ValueError(f"Invalid row {name}/{split}: {row['sample_id']}")
                ids.add(row["sample_id"])
                group = row["doc_group_id"]
                if group.startswith(("en:wiki:", "vi:wiki:")):
                    group = group.replace("_", " ")
                for key in (("group", group), ("context", digest(normalized(context)))):
                    if memberships.setdefault(key, split) != split:
                        raise ValueError(f"Split leakage: {name}/{split}, {key[0]} {row['sample_id']}")
                if row["lang"] == "vi" and (split, key[1]) not in vi_contexts:
                    vi_contexts.add((split, key[1]))
                    for fingerprint in passage_fingerprints(context):
                        if vi_passages.setdefault(fingerprint, split) != split:
                            raise ValueError(f"Long source-passage overlap: {name}/{split} {row['sample_id']}")
                    if (name not in frozen_names and split != "test" and frozen_passages.intersection(
                            passage_fingerprints(context, FROZEN_PASSAGE_WORDS))):
                        raise ValueError(f"Overlap with frozen test passage: {name}/{split} {row['sample_id']}")
                sizes.append(size)
                chunks.append(len(parts))
            table = pq.read_table(output / "d2l_parquet" / name / f"{split}.parquet")
            if not table.schema.equals(schema) or table.to_pylist() != parquet_rows(rows, split):
                raise ValueError(f"Parquet differs from QA JSONL: {name}/{split}")
            negatives = sum(r["is_impossible"] for r in rows)
            tier = name.rsplit("_", 1)[-1]
            target = (TARGETS[tier][split] if tier in TARGETS else
                      sum(quota for _, _, quota in TINY["vi" if name.startswith("vietdoc") else "en"])
                      if tier == "tiny" else None)
            counts.append(dict(dataset=name, split=split, qa=len(rows), target_qa=target,
                               shortfall_qa=max(0, target - len(rows)) if target is not None else None,
                               parquet_rows=len(table),
                               answerable=len(rows) - negatives, unanswerable=negatives,
                               unanswerable_pct=round(100 * negatives / len(rows), 2) if rows else None,
                               tokens_mean=round(mean(sizes), 2) if sizes else None,
                               tokens_min=min(sizes, default=None), tokens_max=max(sizes, default=None),
                               chunks_mean=round(mean(chunks), 2) if chunks else None,
                               sources=dict(Counter(r["source"] for r in rows))))
    return counts


def export(output, datasets, budget, pilot, notes, retained=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("context", pa.string()), ("prompts", pa.list_(pa.string())),
                        ("responses", pa.list_(pa.string()))])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tiered-", dir=output.parent) as directory:
        stage = Path(directory)
        for name, splits in datasets.items():
            for split, rows in splits.items():
                prepared = [{**row, "context": join_chunks(tuple(row["chunks"]))}
                            if "context" not in row else row for row in rows]
                master = stage / "master_jsonl" / name / f"{split}.jsonl"
                parquet = stage / "d2l_parquet" / name / f"{split}.parquet"
                master.parent.mkdir(parents=True, exist_ok=True)
                parquet.parent.mkdir(parents=True, exist_ok=True)
                with master.open("w", encoding="utf-8", newline="\n") as stream:
                    for row in prepared:
                        stream.write(json.dumps({**row, "split": split}, ensure_ascii=False) + "\n")
                pq.write_table(pa.Table.from_pylist(parquet_rows(prepared, split), schema=schema), parquet)
        counts = verify(stage, datasets, budget, pilot) + (retained or [])
        report = dict(splits=counts, overlapping_doc_groups=0, overlapping_contexts=0,
                      parquet_readback=True, all_splits_nonempty=all(r["qa"] for r in counts),
                      all_size_targets_met=not any(r["shortfall_qa"] for r in counts), notes=notes)
        (stage / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
        for file in sorted(stage.rglob("*")):
            if file.is_file():
                destination = output / file.relative_to(stage)
                destination.parent.mkdir(parents=True, exist_ok=True)
                file.replace(destination)
    print("Dataset/Split | QA | Answerable | Unanswerable (%) | Tokens mean/min/max | Chunks mean")
    for row in counts:
        print(f"{row['dataset']}/{row['split']} | {row['qa']} | {row['answerable']} | "
              f"{row['unanswerable']} ({row['unanswerable_pct']}%) | {row['tokens_mean']}/"
              f"{row['tokens_min']}/{row['tokens_max']} | {row['chunks_mean']} | {row['sources']}")
    print("Verified: 0 cross-split document groups and context collisions; all Parquet files read back.",
          flush=True)


def main():
    from transformers import AutoTokenizer

    if __package__:
        from .tiered_sources import collect, link_vi_passages
        from .eval_tiered_baselines import INPUTS, check_input_digest
    else:
        from tiered_sources import collect, link_vi_passages
        from eval_tiered_baselines import INPUTS, check_input_digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/tiered_benchmarks")
    parser.add_argument("--nq-scan", type=int, default=38000, help="Maximum streamed NQ rows to examine")
    parser.add_argument("--rebalance-vi", action="store_true",
                        help="Rebuild VI Small/Medium against the existing frozen Tiny and Stress sets")
    args = parser.parse_args()
    load_env()
    token = required_env("HF_TOKEN")
    budget = Budget(AutoTokenizer.from_pretrained(MODEL, token=token))
    fixed, retained = {}, []
    if args.rebalance_vi:
        old = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
        for name in ("vietdoc_tiny", "vietdoc_enterprise_stress"):
            with (args.output / "master_jsonl" / name / "test.jsonl").open(encoding="utf-8") as stream:
                fixed[name] = {"test": [json.loads(line) for line in stream]}
        retained = [row for row in old["splits"] if row["dataset"].startswith("endoc_")]
    candidates, pilot, holdout, notes = collect(token, args.nq_scan, args.rebalance_vi)
    candidates, pilot, holdout = link_vi_passages(candidates, fixed, pilot, holdout)
    notes.append("Vietnamese splits exclude shared passages of 70 or more normalized words. "
                 "The check against frozen Tiny and Stress uses a stricter 45-word threshold.")
    datasets, pilot = datasets_for(candidates, budget, pilot, holdout, fixed, args.rebalance_vi)
    del candidates
    if args.rebalance_vi:
        notes += [note for note in old["notes"] if note.startswith("Natural Questions scan cap:")]
    for name, tier in (("vietdoc_small", "small"), ("vietdoc_medium", "medium")):
        for split, count in TARGETS[tier].items():
            rows = datasets[name][split]
            if len(rows) != count:
                raise ValueError(f"{name}/{split}: {len(rows)}/{count} eligible after split and source caps")
            if split == "train" and not {BID, HVU, WIKI, QUAD} <= {quota_source(r["source"]) for r in rows}:
                raise ValueError(f"{name}/train is missing required source coverage")
    actual = Counter(quota_source(row["source"]) for row in datasets["vietdoc_medium"]["test"])
    desired = MEDIUM_TEST["vi"]
    deviations = {source: {"target": count, "actual": actual[source]}
                  for source, count in desired.items() if actual[source] != count}
    if deviations:
        notes.append(f"VietDoc Medium test source deviations under caps: {json.dumps(deviations)}")
    export(args.output, datasets, budget, pilot, notes, retained)
    manifest = {name: check_input_digest(args.output / "master_jsonl" / folder / "test.jsonl")
                for name, (folder, _count) in INPUTS.items()}
    pending = args.output / "eval_inputs.json.tmp"
    pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending.replace(args.output / "eval_inputs.json")


if __name__ == "__main__":
    main()
