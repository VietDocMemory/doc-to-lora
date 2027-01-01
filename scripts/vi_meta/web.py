"""New documents for a second D2L run: Vietnamese Wikipedia and FineWeb-2, plus unused EnDoc text.

VietDoc's own train splits are exhausted, so more passages need new sources. Every article is
checked in full: one shared 25-word window with an evaluation context, with run v1 or with an
article already taken drops it. Splits are therefore disjoint by document, as ShiftProbe needs.

    python -m scripts.vi_meta.web --run vietdoc_v2     # CPU: passages.jsonl, probe_pool.jsonl
    python -m scripts.vi_meta.vietdoc ask --run vietdoc_v2
    python -m scripts.vi_meta.vietdoc answer --run vietdoc_v2
    python -m scripts.vi_meta.vietdoc package --run vietdoc_v2
    python -m scripts.vi_meta.web --run vietdoc_v3 --rest-of vietdoc_v2   # every FineWeb-2 page left
"""
import argparse
from collections import Counter
import json
import re
import unicodedata
import zlib

from .inventory import atomic, checksum, digest, load, read_rows, run_dir, save
from .vietdoc import CONFIG, DATA, GATE_DOCS, RUN, TRAIN, norm, usable, windows

WIKI = dict(repo="wikimedia/wikipedia", revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
            files=[f"20231101.vi/train-{i:05d}-of-00004.parquet" for i in range(4)], license="CC BY-SA 3.0")
ENTERPRISE = dict(repo="daudaudinang/vn-enterprise-rag-bench300",
                  revision="4befb5fb96d0b26d6bc8cb2bbb421f722c679404", file="pages.jsonl")
SHARES = dict(wikipedia=.4, official=.2, web=.4)
LONG = .4                              # share of passages with more than two 512-token chunks
SHORT_TOKENS, LONG_TOKENS = (150, 450), (1000, 3500)  # 3,500 stays within eight chunks
HOST_CAP = 100
# Pages per host in the shard. Small hosts are mostly shops and machine-spun text.
HOST_MIN = dict(web=200, official=50)
CHECK = 25                             # words; stricter than v1, because articles are plentiful

FOOTER = re.compile(r"^\s*(?:tham khảo|chú thích|liên kết ngoài|xem thêm|nguồn|ghi chú)\s*:?\s*$", re.I | re.M)
STUB = re.compile(r"\b(danh sách|mô tả khoa học|miêu tả khoa học|phân loài|là một (?:loài|chi|xã|tiểu hành tinh))\b", re.I)
SPAM = re.compile(r"casino|nhà cái|cá cược|cá độ|soi cầu|lô đề|tỷ lệ kèo|slot game|khiêu dâm|\bsex\b|phim sex|thủ dâm"
                  r"|hotline|liên hệ ngay|mua ngay|đặt hàng|giá rẻ|khuyến mãi|freeship|miễn phí vận chuyển|thám tử"
                  r"|đăng ký ngay|inbox|zalo|bấm vào đây|click vào|vay tiền|quý khách|sản phẩm của chúng tôi|thải độc"
                  r"|\bprompt\b|chatgpt", re.I)
CONTACT = re.compile(r"\S+@\S+\.\w+|(?:\d[ .-]?){9,}")
BAD_HOST = re.compile(r"truyen|sach|tieuthuyet|hiep|forum|diendan|shop|store|\bsim|game|trochoi|bet|phim|nhac|mp3|blog"
                      r"|wordpress|wikipedia|tag|raovat|muaban|ban\.com|hotels|tiki|phone|down|seo|marketing|naungon")
SPEECH = re.compile(r"^[-–—\"“']")
OFFICIAL = re.compile(r"\.(gov|edu|org)\.vn$|thuvienphapluat|luatvietnam|vbpl|chinhphu\.vn|quochoi\.vn")


def host_of(url):
    return url.split("/")[2].lower().removeprefix("www.") if url.count("/") >= 2 else ""


def clean_wiki(row):
    text = FOOTER.split(unicodedata.normalize("NFC", row["text"]), maxsplit=1)[0].strip()
    key = norm(re.sub(r"\s*\([^()]+\)$", "", unicodedata.normalize("NFC", row["title"])))
    if len(text) < 900 or key not in norm(text[:400]) or STUB.search(row["title"] + " " + text[:300]):
        return None
    return text if prose(text) else None


def clean_web(row):
    text = unicodedata.normalize("NFC", row["text"]).strip()
    if (not 1000 <= len(text) <= 40000 or row["language_score"] < .95 or BAD_HOST.search(host_of(row["url"]))
            or SPAM.search(text) or CONTACT.search(text)):
        return None
    return text if prose(text) else None


def prose(text):
    """Sentences rather than menus, tables, link lists or tag pages."""
    lines = [s for s in map(str.strip, text.split("\n")) if s]
    ended = sum(len(s) for s in lines if s[-1] in ".!?…\"”:;)")
    if sum(bool(SPEECH.match(s)) for s in lines) > .3 * len(lines):
        return False  # fiction dialogue and bullet lists
    return ended >= .7 * sum(map(len, lines)) and len(re.findall(r"[.!?…](?:\s|$)", text)) >= 6


def wants_long(key):
    return int(digest([42, "long", key])[:8], 16) / 16 ** 8 < LONG


def cut(text, count, long, key):
    """One contiguous passage of whole lines, or None. Its position and length vary with the key."""
    lines = [s for s in map(str.strip, text.split("\n")) if s]
    sizes = [count(s) + 1 for s in lines]
    low, high = LONG_TOKENS if long else SHORT_TOKENS
    if sum(sizes) < low:
        return None
    seed = int(digest([42, "cut", key])[:8], 16)
    if long:
        high = (1500, 2200, 2900, high)[seed % 4]
    starts = [i for i in range(len(lines)) if sum(sizes[i:]) >= low]
    # Long passages start at the top, where the subject is introduced.
    start = 0 if long else starts[seed // 4 % len(starts)]
    end, total = start, 0
    while end < len(lines) and total + sizes[end] <= high:
        total += sizes[end]
        end += 1
    return "\n\n".join(lines[start:end]) if total >= low else None


def take(docs, quota, count, seen, *, long_share=LONG):
    """Accept documents in order until the quota is filled; `seen` grows by each whole document."""
    want = dict(zip((True, False), (round(quota * long_share), quota - round(quota * long_share))))
    rows, dropped = [], Counter()
    for doc in docs:
        if not any(want.values()):
            break
        long = want[True] > 0 and (wants_long(doc["key"]) or not want[False])
        if not want[long]:
            continue
        # A page crawled twice may change completely, so its address counts as text.
        w = windows(doc["text"], CHECK) | {doc["key"]}
        if w & seen:
            dropped["overlap"] += 1
            continue
        passage = cut(doc["text"], count, long, doc["key"])
        if passage is None:
            dropped["length"] += 1
            continue
        if not usable(passage, doc["lang"]):
            dropped["unusable"] += 1
            continue
        seen |= w
        want[long] -= 1
        tokens = count(passage)
        rows.append(dict(id=digest([doc["lang"], passage]), lang=doc["lang"], context=passage, tokens=tokens,
                         source=doc["source"], group=digest([doc["source"], doc["key"]]), url=doc["key"],
                         questions=6 if long else 5))
    return rows, dropped


def take_all(docs, count, seen):
    """Every usable document; one too short for a long passage gives a short one."""
    rows, dropped = [], Counter()
    for doc in docs:
        found, reasons = [], Counter()
        for long in (True, False) if wants_long(doc["key"]) else (False,):
            found, reasons = take([doc], 1, count, seen, long_share=float(long))
            if found or not reasons["length"]:
                break
        rows += found
        dropped += reasons
    return rows, dropped


def wikipedia(per_shard):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    docs = []
    for name in WIKI["files"]:
        path = hf_hub_download(WIKI["repo"], name, repo_type="dataset", revision=WIKI["revision"], local_files_only=True)
        rows = []
        for batch in pq.ParquetFile(path).iter_batches(2048):
            for r in batch.to_pylist():
                if len(r["text"]) >= 900 and zlib.crc32(r["id"].encode()) % 4 == 0 and (text := clean_wiki(r)):
                    rows.append(dict(key=r["url"], text=text, lang="vi", source="wikipedia"))
        rows.sort(key=lambda d: digest([42, d["key"]]))
        docs += rows[:per_shard]
        print(name, len(rows), flush=True)
    return sorted(docs, key=lambda d: digest([42, d["key"]]))


def fineweb(limit):
    import pyarrow.parquet as pq
    from .v4 import fineweb_file
    path, pages = fineweb_file()["path"], Counter()
    for batch in pq.ParquetFile(path).iter_batches(20000, columns=["url"]):
        pages.update(map(host_of, batch.column(0).to_pylist()))
    found, hosts = {"official": [], "web": []}, Counter()
    for batch in pq.ParquetFile(path).iter_batches(2048, columns=["text", "url", "language_score"]):
        for r in batch.to_pylist():
            host = host_of(r["url"])
            kind = "official" if OFFICIAL.search(host) else "web"
            if (len(found[kind]) >= limit or hosts[host] >= HOST_CAP or pages[host] < HOST_MIN[kind]
                    or kind == "web" and zlib.crc32(r["url"].encode()) % 8):
                continue
            text = clean_web(r)
            if text:
                hosts[host] += 1
                found[kind].append(dict(key=r["url"], text=text, lang="vi", source=kind))
    for docs in found.values():
        docs.sort(key=lambda d: digest([42, d["key"]]))
    print({k: len(v) for k, v in found.items()}, "hosts", len(hosts), flush=True)
    return found


def reserve(base):
    """Windows of every evaluation context, of the gate documents and of run v1's passages."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from scripts.gate_week5 import sample
    used = {name for names in TRAIN.values() for name in names} | {"viquad_only/train/data"}
    seen, files = set(), {}
    for path in sorted(DATA.rglob("*.parquet")):
        name = path.relative_to(DATA).with_suffix("").as_posix()
        if name in used or "context" not in pq.read_schema(path).names:
            continue
        files[name] = checksum(path)
        for text in set(pq.read_table(path, columns=["context"]).column(0).to_pylist()):
            seen |= windows(text, CHECK)
    for lang in TRAIN:
        for r in sample(lang, GATE_DOCS):
            seen |= windows(r["context"], CHECK)
    path = hf_hub_download(ENTERPRISE["repo"], ENTERPRISE["file"], repo_type="dataset", revision=ENTERPRISE["revision"])
    files["enterprise/pages"], pages = checksum(path), 0
    for r in read_rows(path):
        text = max((v for v in r.values() if isinstance(v, str)), key=len)
        pages += 1
        if len(norm(text).split()) >= CHECK:
            seen |= windows(text, CHECK)
    files["v1/passages"] = checksum(base / "passages.jsonl")
    for r in read_rows(base / "passages.jsonl"):
        seen |= windows(r["context"], CHECK)
    print("reserved windows", len(seen), "enterprise pages", pages, flush=True)
    return seen, files


def endoc():
    import pyarrow.parquet as pq
    texts = set()
    for name in TRAIN["en"]:
        texts |= set(pq.read_table(DATA / f"{name}.parquet", columns=["context"]).column(0).to_pylist())
    docs = [dict(key=digest(t), text=unicodedata.normalize("NFC", t), lang="en", source="endoc") for t in texts]
    return sorted(docs, key=lambda d: d["key"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="vietdoc_v2")
    parser.add_argument("--train", type=int, default=16000)
    parser.add_argument("--train-en", type=int, default=1200)
    parser.add_argument("--validation", type=int, default=150)
    parser.add_argument("--probe", type=int, default=2000, help="documents kept for ShiftProbe, never for D2L")
    parser.add_argument("--rest-of", metavar="RUN", help="take all FineWeb-2 pages that RUN did not use")
    args = parser.parse_args()
    run = run_dir(args.run)
    if (run / "passages.jsonl").exists():
        raise SystemExit("passages.jsonl exists; use a new --run")
    from .prepare import tokenizer_for
    tk = tokenizer_for(load(CONFIG))
    count = lambda s: len(tk.encode(s, add_special_tokens=False))
    seen, files = reserve(run_dir(RUN))
    splits, stats = {}, {}
    if args.rest_of:
        base, taken = run_dir(args.rest_of), set()
        for name in ("passages.jsonl", "probe_pool.jsonl"):
            files[f"{args.rest_of}/{name}"] = checksum(base / name)
            for r in read_rows(base / name):
                taken.add(r["url"])
                seen |= windows(r["context"], CHECK) | {r["url"]}
        docs = fineweb(10 ** 9)
        for d in (d for part in docs.values() for d in part if d["key"] in taken):
            seen |= windows(d["text"], CHECK)
        splits["train"] = []
        for source, part in docs.items():
            rows, dropped = take_all((d for d in part if d["key"] not in taken), count, seen)
            splits["train"] += rows
            stats[f"train/{source}"] = dict(passages=len(rows), dropped=dropped)
        return finish(run, splits, stats, files)
    docs = dict(fineweb(40000), wikipedia=wikipedia(12000))
    streams = {k: iter(v) for k, v in docs.items()}
    for split, total in (("validation", args.validation), ("probe", args.probe), ("train", args.train)):
        splits[split] = []
        for source, share in SHARES.items():
            rows, dropped = take(streams[source], round(total * share), count, seen)
            splits[split] += rows
            stats[f"{split}/{source}"] = dict(passages=len(rows), wanted=round(total * share), dropped=dropped)
    # EnDoc contexts are flat text cut at about 3,900 tokens; a small share against forgetting.
    rows, dropped = take(iter(endoc()), args.train_en, count, seen, long_share=.4)
    splits["train"] += rows
    stats["train/endoc"] = dict(passages=len(rows), wanted=args.train_en, dropped=dropped)
    finish(run, splits, stats, files)


def finish(run, splits, stats, files):
    for split, rows in splits.items():
        rows.sort(key=lambda r: digest([42, r["id"]]))
        for r in rows:
            r["split"] = split
        size = sorted(r["tokens"] for r in rows)
        stats[split] = dict(passages=len(rows), tokens=sum(size), median=size[len(size) // 2], max=size[-1],
                            long=sum(r["tokens"] >= LONG_TOKENS[0] for r in rows))
    groups = [{r["group"] for r in rows} for rows in splits.values()]
    assert sum(map(len, groups)) == len(set().union(*groups)) == sum(map(len, splits.values()))
    report = dict(files=files, stats=stats, sources=dict(wikipedia=WIKI, enterprise=ENTERPRISE))
    if "probe" in splits:
        atomic(run / "probe_pool.jsonl", splits["probe"])
        report["probe_pool"] = checksum(run / "probe_pool.jsonl")
    atomic(run / "passages.jsonl", splits.get("validation", []) + splits["train"])
    save(run / "report.json", dict(report, passages=checksum(run / "passages.jsonl")))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
