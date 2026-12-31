from collections import Counter

from scripts.vi_meta import vietdoc, web


def article(tag, lines=40, words=30):
    return "\n".join(" ".join(f"{tag}từ{i}x{j}" for j in range(words)) + "." for i in range(lines))


def doc(i):
    return dict(key=f"https://a.vn/{i}", text=article(f"d{i}"), lang="vi", source="web")


def count(s):
    return len(s.split())


def test_splits_never_share_a_document_and_skip_reserved_text(monkeypatch):
    monkeypatch.setattr(web, "usable", lambda text, lang: True)
    docs = [doc(i) for i in range(60)]
    docs.insert(5, dict(doc(99), text=docs[0]["text"][:900] + "\n" + article("mới")))
    docs.insert(9, dict(doc(98), key=docs[3]["key"]))
    seen = vietdoc.windows(docs[1]["text"], web.CHECK)
    stream = iter(docs)
    first, a = web.take(stream, 10, count, seen)
    second, b = web.take(stream, 20, count, seen)
    assert len(first) == 10 and len(second) == 20
    urls = [r["url"] for r in first + second]
    assert len(set(urls)) == 30
    assert "https://a.vn/1" not in urls and not {"https://a.vn/0", "https://a.vn/99"} <= set(urls)
    assert (a + b)["overlap"] >= 1
    assert sum(r["tokens"] >= web.LONG_TOKENS[0] for r in first) == 4


def test_take_all_falls_back_to_short_passages_once_per_document(monkeypatch):
    monkeypatch.setattr(web, "usable", lambda text, lang: True)
    docs = [dict(doc(i), text=article(f"d{i}", 10)) for i in range(20)]
    assert any(web.wants_long(d["key"]) for d in docs)
    rows, _ = web.take_all(docs + docs[:3], count, set())
    assert len(rows) == 20 and len({r["group"] for r in rows}) == 20
    assert all(r["questions"] == 5 for r in rows)


def test_cut_respects_token_limits_and_whole_lines():
    text = article("a", 200)
    for i in range(20):
        for long, (low, high) in ((True, web.LONG_TOKENS), (False, web.SHORT_TOKENS)):
            p = web.cut(text, count, long, str(i))
            assert low <= count(p) + p.count("\n\n") + 1 and count(p) <= high
            assert set(p.split("\n\n")) <= set(text.split("\n"))
    assert web.cut(article("a", 2), count, True, "k") is None


def test_web_filters():
    good = dict(url="https://bao.vn/a", language_score=.99, text="\n".join(["Thành phố mở thêm hai tuyến đường mới trong năm nay."] * 25))
    assert web.clean_web(good)
    assert not web.clean_web(dict(good, text=good["text"] + "\nGọi hotline để được tư vấn."))
    assert not web.clean_web(dict(good, text=good["text"] + "\nSố máy 0912 345 678."))
    assert not web.clean_web(dict(good, url="https://truyenhay.vn/a"))
    assert not web.prose("\n".join(["Trang chủ", "Giới thiệu", "Tin tức"] * 100))


def test_question_count_changes_prompt_but_not_v1_keys():
    p = dict(lang="vi", id="x")
    assert vietdoc.question_request(p) == (vietdoc.PROMPT["vi"], vietdoc.SCHEMA, [])
    for lang in ("vi", "en"):
        prompt, schema, extra = vietdoc.question_request(dict(p, lang=lang, questions=6))
        assert schema["minItems"] == schema["maxItems"] == 6 and extra
        assert "6 " in prompt and "\n6. " in prompt
    assert vietdoc.SCHEMA["minItems"] == 5
