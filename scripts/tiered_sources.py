"""Source adapters for the tiered benchmarks; each yield carries its gold evidence."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
from itertools import islice
import json
import re
from urllib.parse import unquote
from zlib import crc32

if __package__:
    from . import build_tiered_datasets as b
    from .prepare_vi_hybrid import enterprise_class, jsonl
else:
    import build_tiered_datasets as b
    from prepare_vi_hybrid import enterprise_class, jsonl


UIT = "taidng/UIT-ViQuAD2.0"
PARQUET = "refs/convert/parquet"
def title_key(text):
    """Unify URL-style Wikipedia titles and human-readable page titles."""
    return " ".join(re.findall(r"\w+", b.normalized(unquote(text).replace("_", " "))))


def wiki_group(title, lang):
    return f"{lang}:wiki:{title_key(title)}"


def source_group(source, text):
    return f"{source}:{b.digest(b.normalized(text))}"


def candidate(source, group, lang, domain, text, question, answer, *, key="", split="", evidence="",
              prior_trap=None):
    identity = b.digest(source, lang, group, b.normalized(question), key)
    return b.Candidate(identity, source, domain, group, lang, text, question.strip(),
                       answer.strip() if answer is not None else None, split, evidence, prior_trap)


def grams(text):
    words = re.findall(r"\w+", b.normalized(text))
    return [hash(tuple(words[i:i + 5])) for i in range(len(words) - 4)]


def single_span(text, answers, *, literal_offset=True):
    """Conservatively accept one short span wholly inside one source sentence."""
    if isinstance(answers, dict):
        answers = (dict(text=a, answer_start=i)
                   for a, i in zip(answers["text"], answers["answer_start"], strict=True))
    for item in answers or ():
        answer = item["text"].strip()
        if not answer or len(answer.split()) > 30 or re.search(r"[.!?;]\s|\n", answer):
            continue
        start = item.get("answer_start")
        if literal_offset and (not isinstance(start, int) or start < 0
                               or text[start:start + len(answer)] != answer):
            continue
        if not literal_offset and b.normalized(answer) not in b.normalized(text):
            continue
        return answer
    return ""


class Hub:
    def __init__(self, token):
        from huggingface_hub import HfApi

        self.token = token
        self.api = HfApi(token=token)

    @lru_cache(maxsize=None)
    def revision(self, repo, revision=None):
        return self.api.dataset_info(repo, revision=revision).sha

    def file(self, repo, path, revision=None):
        from huggingface_hub import hf_hub_download
        from pathlib import Path

        return Path(hf_hub_download(repo, path, token=self.token, repo_type="dataset",
                                    revision=self.revision(repo, revision)))

    def load(self, repo, name=None, *, revision=None, streaming=False, **options):
        from datasets import load_dataset

        return load_dataset(repo, name, revision=self.revision(repo, revision), token=self.token,
                            streaming=streaming, **options)

    def parquet(self, repo, path, revision=None):
        import pyarrow.parquet as pq

        with pq.ParquetFile(self.file(repo, path, revision)) as parquet:
            for batch in parquet.iter_batches():
                yield from batch.to_pylist()


def legal(hub):
    for r in hub.parquet(b.LEGAL, "data/train-00000-of-00001.parquet"):
        label = r["question_type"]
        if label in {"factoid", "unanswerable"}:
            text = "\n\n".join(r["ground_truth_context"])
            yield candidate(b.LEGAL, source_group(b.LEGAL, text), "vi", "legal", text, r["question"],
                            r["ground_truth_answer"] if label == "factoid" else None)


def hermes(hub):
    corpus = {r["context_id"]: r for r in hub.parquet(b.HERMES, "corpus/corpus.parquet")}
    for r in hub.parquet(b.HERMES, "data/test.parquet"):
        if r["hop_level"] == 1 and len(r["context_ids"]) == 1:
            p = corpus[r["context_ids"][0]]
            passage = p["text"].strip()
            group = source_group(b.HERMES, p["title"])
            yield candidate(b.HERMES, group, "vi", "legal", passage, r["question"], r["answer"],
                            key=r["id"], evidence=passage)


def bid(hub):
    from huggingface_hub.errors import HfHubHTTPError

    try:
        ds = hub.load(b.BID)
        if not {"train", "test"} <= ds.keys() or sum(map(len, ds.values())) != 6298:
            raise ValueError("ViBidLQA release has missing or incorrect splits")
        repo, answer_key = b.BID, "extractive_answer"
    except (HfHubHTTPError, FileNotFoundError, ValueError) as exc:
        print(f"ViBidLQA split load failed ({type(exc).__name__}); trying v1", flush=True)
        ds = hub.load(b.BID_V1)
        repo, answer_key = b.BID_V1, "answer"
    for split, rows in ds.items():
        for r in rows:
            text = r["context"].strip()
            # The collection has two statutes. Article number alone is not unique.
            match = re.search(r"^(.*?)\s+Điều\s+(\d+[a-z]?)\b", text, re.I)
            if not match:
                continue
            statute = "24/2024/NĐ-CP" if "nghị định" in b.normalized(match[1]) else "22/2023/QH15"
            answer = single_span(text, [{"text": r[answer_key] or ""}], literal_offset=False)
            if answer:
                yield candidate(repo, f"vi:bidding:{statute}:{match[2]}", "vi", "bidding-law",
                                text, r["question"], answer, split=str(split), evidence=answer)


def hvu(hub):
    path = hub.file(b.HVU, "HVU_QA/40k_train.json")
    with path.open(encoding="utf-8-sig") as stream:
        articles = json.load(stream)["data"]
    for article in articles:
        for p in article["paragraphs"]:
            text = p["context"].strip()
            for qa in p["qas"]:
                if qa.get("is_impossible"):
                    continue
                answer = single_span(p["context"], qa["answers"])
                if answer:
                    yield candidate(b.HVU, source_group(b.HVU, article["title"]), "vi", "public-services",
                                    text, qa["question"], answer, key=str(qa["id"]), evidence=answer)


def sec(hub):
    with hub.file(b.SEC, "test_set/test_set.json").open(encoding="utf-8-sig") as stream:
        rows = json.load(stream)
    for r in rows:
        if r["level"] != 1:
            continue
        text = r["positive"].replace("_", " ").strip()
        answer = (r["answer"] or "").strip()
        canonical = title_key(answer)
        if (canonical and canonical in title_key(text) and len(answer.split()) <= 100
                and len(re.findall(r"[.!?;]\s|\n", answer)) <= 1
                and not re.search(r"và (?:vì sao|tại sao|phân tích|tác động|hậu quả|ưu nhược điểm)",
                                  b.normalized(r["question"]))):
            yield candidate(b.SEC, source_group(b.SEC, text), "vi", "securities",
                            text, r["question"], answer, key=r["id"], evidence=text)


def bkai(hub):
    for r in jsonl(hub.file(b.BKAI, "modified_data_BKAI.jsonl")):
        with_answer = [p.strip() for p in r["context"] if isinstance(p, str)
                       and single_span(p, [{"text": r["answer"] or ""}], literal_offset=False)]
        if len(set(with_answer)) == 1:
            text = with_answer[0]
            yield candidate(b.BKAI, source_group(b.BKAI, text), "vi", "news",
                            text, r["question"], r["answer"], evidence=r["answer"])


def wiki(hub):
    for path in ("train.jsonl", "val.jsonl", "test.jsonl"):
        for r in jsonl(hub.file(b.WIKI, path)):
            if r["final_reasoning_bucket"] != "extraction":
                continue
            text = r["context"].strip()
            answer = single_span(text, [{"text": r["answer"] or ""}], literal_offset=False)
            if answer:
                yield candidate(b.WIKI, wiki_group(r["title"], "vi"), "vi", r["domain"], text,
                                r["question"], answer, key=r["chunk_id"], evidence=answer)


def viquad(hub):
    raw = list(hub.parquet(UIT, "data/train-00000-of-00001.parquet"))
    metadata = {(r["context"].strip(), r["question"].strip()): r for r in raw}
    by_question = defaultdict(list)
    for r in raw:
        by_question[r["question"].strip()].append(r)
    for p in hub.parquet(b.QUAD, "vi_data/viquad_only/train/data.parquet"):
        text = p["context"]
        for question, response in zip(p["prompts"], p["responses"], strict=True):
            meta = metadata.get((text.strip(), question.strip()))
            if meta is None:
                choices = [r for r in by_question[question.strip()]
                           if text.strip() in r["context"]]
                if len(choices) != 1:
                    raise ValueError("Could not recover the original Wikipedia article for VietDoc train")
                meta = choices[0]
            answer = None if meta["is_impossible"] else single_span(meta["context"], meta["answers"])
            # Keep all original training contexts in the exclusion index, even
            # when a given QA fails the export filter.
            yield candidate(b.QUAD, wiki_group(meta["title"], "vi"), "vi", "wikipedia", text,
                            question, answer, key=meta["id"], split="train", evidence=answer or "")


def viquad_validation(hub):
    for row in hub.parquet(UIT, "data/validation-00000-of-00001.parquet"):
        if row["is_impossible"]:
            continue
        answer = single_span(row["context"], row["answers"])
        if answer:
            yield candidate(b.QUAD_VAL, wiki_group(row["title"], "vi"), "vi", "wikipedia",
                            row["context"].strip(), row["question"], answer, key=row["id"],
                            split="validation", evidence=answer)


def squad(hub):
    for split in ("validation", "train"):
        path = f"squad_v2/{split}-00000-of-00001.parquet"
        for r in hub.parquet(b.SQUAD, path):
            if not r["answers"]["text"] and len(r["context"].encode("utf-8")) < 2048:
                continue
            # Overfetch the 6k Medium quota while bounding repeated train QA
            # over the same paragraphs. Keep all original validation rows.
            if split == "train" and r["answers"]["text"] and int(b.digest(r["id"])[:4], 16) % 3:
                continue
            answer = single_span(r["context"], r["answers"]) if r["answers"]["text"] else None
            if answer != "":
                yield candidate(b.SQUAD, wiki_group(r["title"], "en"), "en", "wikipedia",
                                r["context"].strip(), r["question"], answer, key=r["id"],
                                split=split, evidence=answer or "")


def mlqa(hub, lang):
    # XTREME's conversion branch stores each configuration as a directory,
    # without listing these names as BuilderConfig objects on that revision.
    for split in ("validation", "test"):
        path = f"MLQA.{lang}.{lang}/{split}/0000.parquet"
        for r in hub.parquet(b.MLQA, path, PARQUET):
            text = r["context"].strip()
            answer = single_span(r["context"], r["answers"])
            if answer:
                group = (wiki_group(r["title"], lang) if r.get("title")
                         else source_group(f"{lang}:MLQA", text))
                yield candidate(b.MLQA, group, lang, "wikipedia", text, r["question"], answer,
                                key=r["id"], split=split, evidence=answer)


def loogle(hub):
    for r in jsonl(hub.file(b.LOOGLE, "data/shortdep_qa.jsonl")):
        text = r["context"].strip()
        evidence = r.get("evidence") or ""
        if evidence and b.normalized(evidence) in b.normalized(text):
            yield candidate(b.LOOGLE, source_group(b.LOOGLE, r["doc_id"]), "en", "long-documents",
                            text, r["question"], r["answer"], key=r["id"], evidence=evidence)


def finance(hub):
    rows = list(jsonl(hub.file(b.FINANCE, "financebench_merged.jsonl")))
    pages = defaultdict(dict)
    for r in rows:
        for e in r["evidence"]:
            text = e.get("evidence_text_full_page")
            if text:
                pages[e["doc_name"]][e["evidence_page_num"]] = text
    for r in rows:
        if r["question_reasoning"] != "Information extraction" or len(r["evidence"]) != 1:
            continue
        e = r["evidence"][0]
        page = e.get("evidence_text_full_page") or ""
        proof = e.get("evidence_text") or ""
        if proof and b.normalized(proof) in b.normalized(page):
            others = (text for _, text in sorted(pages[e["doc_name"]].items()) if text != page)
            text = "\n\n".join([page, *others])
            yield candidate(b.FINANCE, source_group(b.FINANCE, e["doc_name"]), "en", "finance",
                            text, r["question"], r["answer"], key=r["financebench_id"], evidence=proof)


def qasper(hub):
    dataset = hub.load(b.QASPER, revision=PARQUET)
    for split, rows in dataset.items():
        for r in rows:
            text = "\n\n".join(p for section in r["full_text"]["paragraphs"] for p in section)
            qas = r["qas"]
            for i, annotations in enumerate(qas["answers"]):
                labels = annotations["answer"]
                if not labels:
                    continue
                answer, evidence = None, ""
                if not all(a["unanswerable"] for a in labels):
                    if any(a["unanswerable"] or a["free_form_answer"] or a["yes_no"] is not None
                           or len(a["extractive_spans"]) != 1 or len(a["evidence"]) != 1
                           for a in labels):
                        continue
                    first = labels[0]
                    if any(b.normalized(a["extractive_spans"][0]) != b.normalized(first["extractive_spans"][0])
                           or b.normalized(a["evidence"][0]) != b.normalized(first["evidence"][0])
                           for a in labels[1:]):
                        continue
                    evidence = first["evidence"][0]
                    answer = single_span(evidence, [{"text": first["extractive_spans"][0]}],
                                         literal_offset=False)
                    if not answer or b.normalized(evidence) not in b.normalized(text):
                        continue
                yield candidate(b.QASPER, source_group(b.QASPER, r["id"]), "en", "research",
                                text, qas["question"][i], answer, key=qas["question_id"][i],
                                split=str(split), evidence=evidence)


def natural(hub, limit):
    dataset = hub.load(b.NQ, streaming=True)
    for split, quota in (("validation", min(3500, limit // 5)), ("train", limit - min(3500, limit // 5))):
        for index, r in enumerate(islice(dataset[split], quota), 1):
            if index % 2000 == 0:
                print(f"Natural Questions {split}: streamed {index:,}/{quota:,} rows", flush=True)
            annotations = r["annotations"]
            shorts = annotations["short_answers"]
            longs = annotations["long_answer"]
            labels = annotations["yes_no_answer"]
            if not longs or any(label != -1 for label in labels):
                continue
            if all(s["start_token"] == [] and long["candidate_index"] < 0
                   for s, long in zip(shorts, longs, strict=True)):
                answer, center = None, 0
            elif all(len(s["text"]) == 1 and long["candidate_index"] >= 0
                     for s, long in zip(shorts, longs, strict=True)):
                choices = Counter(s["text"][0].strip() for s in shorts)
                if len(choices) != 1:
                    continue
                answer, center = shorts[0]["text"][0].strip(), shorts[0]["start_token"][0]
                if not answer or len(answer.split()) > 30:
                    continue
            else:
                continue
            doc = r["document"]
            tokens = doc["tokens"]
            begin = max(0, min(center - 950, len(tokens["token"]) - 3500))
            end = begin + 3500
            text = " ".join(t for t, markup in zip(tokens["token"][begin:end],
                                                    tokens["is_html"][begin:end], strict=True) if not markup)
            if not doc["title"] or (answer and b.normalized(answer) not in b.normalized(text)):
                continue
            yield candidate(b.NQ, wiki_group(doc["title"], "en"), "en", "wikipedia", text,
                            r["question"]["text"], answer, key=r["id"], split=split, evidence=answer or "")


def enterprise(hub):
    repo = b.STRESS
    pages = defaultdict(dict)
    for r in jsonl(hub.file(repo, "pages.jsonl")):
        text = r.get("text") or ""
        if r.get("source") == "text_layer" and text.strip():
            pages[r["doc_id"]][r["page"]] = text.strip()
    for qa in jsonl(hub.file(repo, "questions/questions.jsonl")):
        if enterprise_class(qa) != "ViLongSingleHop":
            continue
        ref = qa["evidence"][0]
        document, index = ref["doc_id"], ref["page"]
        page = pages[document].get(index)
        if not page:
            continue
        neighbors = sorted(pages[document], key=lambda i: (abs(i - index), i))[:7]
        text = "\n\n".join([page, *(pages[document][i] for i in neighbors if i != index)])
        yield candidate(repo, source_group(repo, document), "vi", "enterprise", text, qa["question"],
                        qa["answer"], key=qa["qid"], evidence=page,
                        prior_trap=qa.get("has_prior_trap", qa.get("prior_trap")))


@lru_cache(maxsize=8192)
def context_fingerprint(context):
    return b.digest(b.normalized(context))


PASSAGE_WORDS = 64
PASSAGE_WINDOW = 7
FROZEN_PASSAGE_WORDS = 39
_HASH_BASE = 1_000_003
_HASH_MASK = 2**64 - 1


@lru_cache(maxsize=50000)
def word_hash(word):
    return crc32(word.encode("utf-8")) + 1


def passage_fingerprints(text, width=PASSAGE_WORDS):
    """Winnowed hashes guaranteeing a match at width + window - 1 words."""
    words = list(map(word_hash, re.findall(r"\w+", b.normalized(text))))
    if len(words) < width + PASSAGE_WINDOW - 1:
        return ()
    power = pow(_HASH_BASE, width - 1, 2**64)
    roll = 0
    for word in words[:width]:
        roll = (roll * _HASH_BASE + word) & _HASH_MASK
    hashes = [roll]
    for old, new in zip(words, words[width:]):
        roll = ((roll - old * power) * _HASH_BASE + new) & _HASH_MASK
        hashes.append(roll)
    return set(min(hashes[i:i + PASSAGE_WINDOW])
               for i in range(len(hashes) - PASSAGE_WINDOW + 1))


def link_vi_passages(rows, fixed, pilot, holdout):
    parents, owners = {}, {}

    def root(group):
        parents.setdefault(group, group)
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    def join(left, right):
        left, right = sorted((root(left), root(right)))
        parents[right] = left

    frozen, frozen_passages, blocked = {}, set(), set()
    for splits in fixed.values():
        for examples in splits.values():
            for row in examples:
                frozen[row["sample_id"]] = row["doc_group_id"]
                frozen_passages.update(passage_fingerprints(row["context"], FROZEN_PASSAGE_WORDS))
    seen = set()
    for row in rows:
        if row.lang != "vi":
            continue
        if row.sample_id in frozen:
            join(row.group, frozen[row.sample_id])
        pair = row.group, context_fingerprint(row.context)
        if pair in seen:
            continue
        seen.add(pair)
        if frozen_passages and frozen_passages.intersection(passage_fingerprints(row.context, FROZEN_PASSAGE_WORDS)):
            blocked.add(row.group)
        for key in passage_fingerprints(row.context):
            join(row.group, owners.setdefault(key, row.group))

    reserved = {root(group) for group in set(frozen.values()) | blocked}
    protected_pilot = {root(group) for group in pilot}
    test_only = {root(group) for group in holdout}
    clean = []
    for row in rows:
        group = root(row.group)
        if group not in reserved and not (row.source == b.QUAD_VAL and group in protected_pilot):
            clean.append(replace(row, group=group) if group != row.group else row)
    return clean, protected_pilot, test_only


def link_groups(rows):
    """Link identical source passages, even when upstream IDs differ."""
    parents, owner = {}, {}

    def root(group):
        parents.setdefault(group, group)
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    for row in rows:
        if len(row.context) >= 120:
            key = row.lang, context_fingerprint(row.context)
            parent = owner.setdefault(key, row.group)
            left, right = sorted((root(parent), root(row.group)))
            parents[right] = left
    return [replace(row, group=root(row.group)) for row in rows]


def collect(token, nq_scan, vietnamese_only=False):
    hub = Hub(token)
    loaders = [hermes, bid, hvu, sec, bkai, wiki, viquad, viquad_validation]
    if not vietnamese_only:
        loaders += [legal, squad, loogle, finance, qasper, lambda h: mlqa(h, "en"),
                    lambda h: natural(h, nq_scan), enterprise]
    notes = [
        "Extractive filters are operational single-evidence criteria where the source provides no hop labels.",
        "MLQA.vi.vi was inspected but excluded: the released questions were translated from English and "
        "the rows do not identify a native-question subset.",
        "Vietnamese Legal Tiny contexts are preserved exactly. Paragraph-level negative labels are not "
        "extended to neighboring passages; short negatives outside Legal are rejected.",
        "Compact original ViHERMES and ViSecQA evidence can be used for the named Tiny quotas only.",
        "Small and Medium can reuse a sample within the same split; split assignment is global.",
    ]

    def run(loader):
        rows = list(loader(hub))
        print(f"{loader.__name__}: {len(rows):,} candidates", flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        slices = list(pool.map(run, loaders))
    rows = [row for batch in slices for row in batch if row.context and row.question]
    pilot_rows = [row for row in rows if row.source == b.QUAD]
    pilot_titles = {row.group for row in pilot_rows}
    pilot_contexts = set(row.context for row in pilot_rows)
    fingerprint = set()
    for text in pilot_contexts:
        fingerprint.update(grams(text))

    @lru_cache(maxsize=12000)
    def overlaps_pilot(text):
        shingles = grams(text)
        # Check full passages and local windows: a long article section may
        # contain a pilot paragraph verbatim without an 80% whole-section match.
        width = 32
        if len(shingles) <= width:
            return sum(shingle in fingerprint for shingle in shingles) >= max(10, .80 * len(shingles))
        hits = [shingle in fingerprint for shingle in shingles]
        starts = range(0, len(hits) - width + 1, width // 2)
        return any(sum(hits[start:start + width]) >= 26 for start in starts) or sum(hits[-width:]) >= 26

    filtered = 0
    clean = {}
    for row in rows:
        if row.source in {b.WIKI, b.QUAD_VAL} and (row.group in pilot_titles or overlaps_pilot(row.context)):
            filtered += 1
            continue
        if row.answer != "":
            key = row.lang, context_fingerprint(row.context), b.normalized(row.question)
            clean.setdefault(key, row)
    rows = link_groups(list(clean.values()))
    pilot = {row.group for row in rows if row.source == b.QUAD or row.group in pilot_titles
             or (row.lang == "vi" and row.source not in {b.LEGAL, b.STRESS} and overlaps_pilot(row.context))}
    holdout = {row.group for row in rows if row.source in {b.MLQA, b.STRESS, b.QUAD_VAL}}
    notes.append(f"Removed {filtered} Domain-ViWikiQA/ViQuAD validation rows matching pilot titles or 5-grams.")
    notes.append("Short Vietnamese source units were bundled within their domain or statute before "
                 "splitting. Every original article belongs to at most one bundle.")
    if not vietnamese_only:
        notes.append(f"Natural Questions scan cap: {nq_scan:,}; streaming enabled for all splits.")
    return rows, pilot, holdout, notes
