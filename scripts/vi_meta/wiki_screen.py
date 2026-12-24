"""Conservative diagnostic screen for single-hop Wikipedia QA. No training approvals."""
import re

from scripts.prepare_vi_datasets import normalized
from .generate import grounded


def _contains(text, phrase):
    return bool(phrase and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))


def reject(row, article):
    """Return the first exclusion reason; an empty result still requires human review."""
    item = dict(row, answer=row["reference"])
    if not grounded(item, article["context"], "single"):
        return "grounding"
    q = normalized(row["question"])
    a = normalized(row["reference"]).rstrip(".")
    e = normalized(row["evidence"][0])
    if not _contains(e, a) or not re.search(r"\w", a):
        return "span"
    if _contains(q, a):
        return "leak"
    if a in {"có", "không", "đúng", "sai"} or re.search(r"\b(không|chưa|đúng chứ)\s*\?$", q):
        return "binary"
    title = re.sub(r"\s*\([^()]+\)$", "", normalized(article["title"]))
    if not _contains(q, title) or len(title) < 2:
        return "subject"
    if re.search(r"tối đa|cao nhất|lớn nhất", q) and re.search(r"(hay|hoặc) hơn|ít nhất", e):
        return "bound"
    if any(_contains(q, x) and _contains(a, y) for x, y in
           (("triệu", "tỷ"), ("tỷ", "triệu"), ("triệu", "tỉ"), ("tỉ", "triệu"))):
        return "scale"
    if not q.endswith("?") or q.count("?") != 1 or len(a.split()) > 12:
        return "format"
    return ""
