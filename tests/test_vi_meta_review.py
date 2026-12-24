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


def test_sample_cannot_stop_after_first_success():
    from scripts.vi_meta.generate import sample_ready
    small = [dict(kind="general")]
    assert not sample_ready(small, {"general":1})
    assert sample_ready(small, {"general":0})
    assert sample_ready(small*50, {"general":12})
    assert not sample_ready([], {"general":0})


def test_expansion_bound_to_exact_reviewed_content(tmp_path):
    from scripts.vi_meta.review import issue, authorize, verify_reviewed
    from scripts.vi_meta.inventory import atomic, read_rows
    import pytest
    example = dict(id="qa", kind="general", reference="old")
    issue(tmp_path,[example],"questions","version",10)
    vote = dict(next(read_rows(tmp_path/"sample.jsonl")),ok=True, reviewer="vi",leak=False)
    atomic(tmp_path/"decisions.jsonl", [vote])
    assert not authorize(tmp_path,"version",{"general":100},1)
    with pytest.raises(ValueError):
        list(verify_reviewed(tmp_path,[dict(example,reference="new")]))
    issue(tmp_path,[dict(example,reference="new")],"questions","version",10)
    with pytest.raises(ValueError):
        authorize(tmp_path,"version",{"general":100},1)


def test_stale_provenance_blocks_teacher(tmp_path):
    from scripts.vi_meta.distill import input_rows
    from scripts.vi_meta.inventory import save, atomic, write_shard, checksum
    import pytest
    q = tmp_path/"questions"
    atomic(q/"decisions.jsonl",[])
    save(q/"approval.json",dict(signature="stale",decisions=checksum(q/"decisions.jsonl")))
    write_shard(q/"accepted.jsonl",[],"stale")
    atomic(tmp_path/"master.jsonl",[])
    atomic(tmp_path/"provenance.jsonl",[])
    with pytest.raises((ValueError,FileNotFoundError)):
        input_rows(tmp_path)
