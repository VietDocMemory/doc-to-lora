import math

from scripts.gate_week5 import pack
from scripts.vi_meta import vietdoc as v


def text(tag, n=300):
    return " ".join(f"{tag}từngữ{i}" for i in range(n))


def doc(context, lang="vi"):
    return dict(lang=lang, source="s", context=context, windows=v.windows(context))


def test_overlapping_documents_share_a_group():
    shared = text("chung", 60)
    a, b, c = (doc(x) for x in (text("a") + " " + shared, shared + " " + text("b"), text("c")))
    label = v.groups([a, b, c])
    assert label[0] == label[1] != label[2]


def test_validation_text_never_reaches_train():
    docs = [doc(text(f"d{i}x", 200)) for i in range(30)]
    docs += [doc(d["context"] + "\n\n" + text(f"e{i}x", 100)) for i, d in enumerate(docs[:10])]
    parts, _ = v.select(docs, lambda s: len(s.split()), pack, 100, 5)
    assert len(parts["validation"]) == 5 and parts["train"]
    held = set().union(*(v.windows(r["context"]) for r in parts["validation"]))
    assert not any(held & v.windows(r["context"]) for r in parts["train"])
    assert not {r["group"] for r in parts["train"]} & {r["group"] for r in parts["validation"]}


def test_question_checks():
    p = dict(lang="vi", context="Crazy House ở Đà Lạt đón khoảng 100.000 lượt khách mỗi năm.")
    good = dict(question="Crazy House đón bao nhiêu khách mỗi năm?", answer="Khoảng 100.000 lượt",
                evidence="đón khoảng 100.000 lượt khách mỗi năm")
    assert v.check(good, p, set()) is None
    assert v.check(good, p, {v.norm(good["question"])}) == "duplicate"
    assert v.check(dict(good, question="Theo tài liệu, Crazy House ở đâu?"), p, set()) == "mentions_document"
    assert v.check(dict(good, evidence="đón khoảng 200.000 lượt"), p, set()) == "evidence_not_in_document"
    assert v.check(dict(good, answer="Crazy House"), p, set()) == "answer_in_question"


def test_unnamed_subjects_and_tables_are_dropped():
    q = lambda s, lang: v.check(dict(question=s, answer="2010", evidence="x y z"), dict(lang=lang, context="x y z"), set())
    assert q("Ông nhận bằng thạc sĩ vào năm nào?", "vi") == "unnamed_subject"
    assert q("Ông Nguyễn Văn A nhận bằng thạc sĩ vào năm nào?", "vi") is None
    assert q("When did he receive the degree?", "en") == "unnamed_subject"
    assert not v.usable("Neymar Brazil Mexico R16 Harry Kane England Panama Diego Costa Spain", "en")
    assert v.usable("The city was founded in the north of the country by a group of settlers", "en")


def test_record_keeps_ranked_top16_and_drops_truncated_answers():
    steps = [{i: math.log(.5) - i for i in range(17)} for _ in range(2)]
    r = v.to_record({}, [1], [5, 6], [0, 9], steps, eos=9)
    assert r["input_ids"] == [[5, 6, 0, 9]] and r["response_start_end"] == [[2, 4]]
    assert r["logprobs_indices"][0][0] == list(range(16))
    assert v.to_record({}, [1], [5, 6], [0, 1], steps, eos=9) is None


def test_both_prompt_styles_keep_the_question():
    rows = [dict(id=str(i), lang="vi", question="Ai viết Truyện Kiều?") for i in range(40)]
    prompts = {v.student_prompt(r) for r in rows}
    assert len(prompts) == 4 and all("Ai viết Truyện Kiều?" in p for p in prompts)
