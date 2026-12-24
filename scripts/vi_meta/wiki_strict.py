"""Additional exclusions for a new Wikipedia trial. Preserve the v3 diagnostic screen."""
import re

from scripts.prepare_vi_datasets import normalized
from .wiki_screen import reject as basic_reject

FOOTER = re.compile(r"^\s*(?:tham khảo|chú thích|liên kết ngoài|xem thêm)\s*:?\s*$", re.I | re.M)
QUALIFIER = re.compile(r"\b(?:hơn|khoảng|gần|trên|dưới|ít nhất|tối đa|tới|xấp xỉ|chưa đến|không quá)\s*$")


def reject(row, article):
    """Fail closed on ambiguous numeric spans, uncertain events and reference sections."""
    reason = basic_reject(row, article)
    if reason:
        return reason
    span = row["evidence"][0]
    body = FOOTER.split(article["context"], maxsplit=1)[0]
    if span not in body:
        return "footer"
    text = normalized(body)
    e = normalized(span)
    a = normalized(row["reference"]).rstrip(".")
    q = normalized(row["question"])
    if re.search(r"\btháng\s+[12]\d{3}\b", e):
        return "date"
    if re.search(r"\b(sẽ|dự kiến|dự định|theo kế hoạch|có thể sẽ)\b", e):
        return "future"
    # Inspect text immediately outside the quote too: the generator can omit a qualifier.
    offset = text.index(e)
    for match in re.finditer(r"(?<!\w)" + re.escape(a) + r"(?!\w)", e):
        before = text[:offset + match.start()]
        after = text[offset + match.end():]
        if ((a[0].isdigit() and re.search(r"\d[.,]$", before))
                or (a[-1].isdigit() and re.match(r"[.,]\d", after))):
            return "number"
        if a[0].isdigit() and QUALIFIER.search(before):
            return "qualifier"
    if re.search(r"\b(công nhận|thừa nhận)\b", q) and not re.search(r"\b(công nhận|thừa nhận)\b", e):
        return "recognition"
    return ""
