def batch(n=50):
    from scripts.vi_meta.review import review_batch
    return review_batch([dict(id=str(i), kind="general") for i in range(n)], "questions", "v")


def votes(rows, count):
    return [dict(id=r["id"], signature="v", reviewer="A", ok=i<count, leak=False,
                 reason="" if i<count else "wrong") for i,r in enumerate(rows)]


def test_review_threshold():
    from scripts.vi_meta.review import approved
    rows = batch(51)
    assert len(rows) == 50 and approved(rows, votes(rows,48), "v")
    assert not approved(rows, votes(rows,47), "v")
    assert not approved(batch(10), votes(batch(10),9), "v")


def test_stale_review():
    from scripts.vi_meta.review import approved
    rows = batch()
    v = votes(rows, 50)
    assert not approved(rows, v[:-1], "v")
    assert not approved(rows, v, "changed")
    assert not approved(rows, v+v[:1], "v")
    assert not approved(rows, [dict(v[0],leak=True), *v[1:]], "v")
    assert not approved([], [], "v")


def test_two_pass_resume(tmp_path):
    from scripts.vi_meta.generate import generate
    queue = [dict(id="doc", kind="general", context="Một câu có bằng chứng.")]
    calls = []
    def answer(prompt):
        calls.append(prompt)
        return [dict(question=f"Đâu là dẫn chứng thứ {len(calls)}.{i}?", answer="câu",
                     evidence=["Một câu"]) for i in range(5)]
    rows = generate(queue,answer,tmp_path)
    assert len(rows) == 10 and len(calls) == 2 and "1.0?" in calls[1]
    assert generate(queue,answer,tmp_path) == rows and len(calls) == 2
    next(tmp_path.glob("*.jsonl")).write_bytes(b"broken")
    generate(queue,answer,tmp_path)
    assert len(calls) == 4


def test_bad_arithmetic():
    from scripts.vi_meta.generate import grounded
    item = dict(evidence=["3 apples","4 oranges"], op="+", operands=[3,4],
                question="Tổng số quả là bao nhiêu?", answer="8")
    assert not grounded(item, "3 apples 4 oranges", "reasoning")
    assert grounded(dict(item, answer="7"), "3 apples 4 oranges", "reasoning")
