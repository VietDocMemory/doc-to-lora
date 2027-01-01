import pytest


@pytest.mark.parametrize("vi, en, rag, expected", [
    (.50, .60, .60, "green"),
    (.50, .60, .80, "undefined"),   # above 45% but under 0.75 x RAG
    (.30, .50, .70, "yellow"),
    (.30, .40, .70, "undefined"),   # English is not clearly ahead
    (.10, .30, .70, "red"),
    (.10, .50, .70, "undefined"),   # the guide has no action for this case
])
def test_verdict(vi, en, rag, expected):
    from scripts.gate_week5 import verdict
    assert verdict(vi, en, rag) == expected


def test_pack_keeps_all_words_within_limit():
    from scripts.gate_week5 import pack
    count = lambda s: len(s.split())
    parts = ["a b c", "", "d e", " ".join(f"w{i}" for i in range(25)), "z"]
    chunks = pack(parts, count, limit=10)
    assert all(count(c) <= 10 for c in chunks)
    assert " ".join(chunks).split() == " ".join(parts).split()


def test_report_separates_languages_and_uses_answerable_only():
    from scripts.gate_week5 import report
    def row(lang, d2l, rag, impossible=False):
        cell = lambda f1: dict(prediction="a b", f1=f1, em=0., refused=False, answer_retrieved=True)
        return dict(lang=lang, answer="a c", is_impossible=impossible, methods={
            "Doc-to-LoRA": cell(d2l), "D2L 1 chunk": cell(0.), "D2L top-1": cell(0.), "D2L top-3": cell(0.), "RAG": cell(rag)})
    result = report([row("vi", .1, .8), row("vi", 1., 1., True), row("en", .3, .8)])
    assert result["stats"]["vi"]["Doc-to-LoRA"]["n"] == 1
    assert result["stats"]["vi"]["RAG"]["rouge_l_recall"] == .5
    assert result["verdict"] == "red"
    assert report([row("vi", .1, .8)])["verdict"] is None
