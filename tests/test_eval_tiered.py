from contextlib import nullcontext

from scripts.eval_tiered_baselines import Evaluator, REFUSAL, choose_trusted, metrics, summarize


def test_dummy_run_is_marked_and_has_nonzero_false_refusal_cases():
    from scripts.eval_tiered_baselines import METHODS, dummy_row

    row = {"sample_id": "a", "source": "src", "question": "Q?", "answer": "Đáp án",
           "is_impossible": False, "has_prior_trap": True}
    result = dummy_row(row, 0)
    assert result["has_prior_trap"] and result["dry_run"]
    assert set(result["methods"]) == set(METHODS)
    assert any(m["refused"] for m in result["methods"].values())


def test_trust_margin_chooses_grounded_answer_or_refuses():
    assert choose_trusted([("A", -0.2), ("B", 0.7)], threshold=0.1) == "B"
    assert choose_trusted([("A", 0.1), ("B", 0.0)], threshold=0.1) == REFUSAL
    assert choose_trusted([(REFUSAL, 4.0), ("B", 0.0)], threshold=0.1) == REFUSAL


def test_false_refusal_denominator_excludes_unanswerable_rows():
    rows = [
        metrics(REFUSAL, {"answer": "Tháng Tám", "is_impossible": False}, 10),
        metrics(REFUSAL, {"answer": REFUSAL, "is_impossible": True}, 20),
    ]
    result = summarize(rows)
    assert result["false_refusal_rate"] == 1.0
    assert result["answerability_accuracy"] == 0.5
    assert result["latency_ms"] == 15.0
    assert summarize(rows[1:])["false_refusal_rate"] is None


def test_english_refusal_is_scored_and_returned_in_english():
    from scripts.eval_tiered_baselines import REFUSALS

    answer = REFUSALS["en"]
    row = {"lang": "en", "answer": answer, "is_impossible": True}
    result = metrics(choose_trusted([], 0.0, "en"), row, None)
    assert result["prediction"] == answer
    assert result["em"] == result["f1"] == result["rouge_l"] == 1.0


def test_eval_digest_check_rejects_replaced_file(tmp_path):
    from hashlib import sha256
    import pytest
    from scripts.eval_tiered_baselines import check_input_digest

    path = tmp_path / "test.jsonl"
    path.write_bytes(b"abcd")
    expected = sha256(b"abcd").hexdigest()
    assert check_input_digest(path, expected) == expected
    path.write_bytes(b"dcba")
    with pytest.raises(ValueError, match="SHA-256"):
        check_input_digest(path, expected)


def test_each_baseline_gets_its_intended_context_and_trust_reuses_branches():
    evaluator = Evaluator.__new__(Evaluator)
    calls = []
    evaluator.torch = type("InferenceScope", (), {"inference_mode": staticmethod(nullcontext)})
    evaluator.base = object()
    evaluator.timed = lambda run, *args: (run(*args), 5)
    evaluator.prompt = lambda question, context=None, lang="vi": (question, context)
    evaluator.retrieve = lambda question, chunks: ([2, 1, 0], "C\n\nB\n\nA")

    def generate(model, ids):
        assert model is evaluator.base
        calls.append(("base", ids))
        return ids[1]

    def compressed(ids, chunks):
        calls.append(("compressed", ids, chunks))
        return "D2L"

    def trust(candidates, rag_ids, question_ids, lang):
        calls.append(("trust", candidates, rag_ids, question_ids))
        return "D2L", {"D2L": 0.5}

    evaluator.generate = generate
    evaluator.compressed = compressed
    evaluator.trust = trust
    row = {"sample_id": "test", "source": "test", "question": "Which?", "context": "A\n\nB\n\nC\n\nD",
           "chunks": ["A", "B", "C", "D"], "answer": "D2L", "is_impossible": False}
    result = evaluator.run_row(row)

    assert calls == [
        ("base", ("Which?", "A\n\nB\n\nC\n\nD")),
        ("base", ("Which?", "C\n\nB\n\nA")),
        ("compressed", ("Which?", None), ["A", "B", "C", "D"]),
        ("trust", ("C\n\nB\n\nA", "D2L"), ("Which?", "C\n\nB\n\nA"), ("Which?", None)),
    ]
    assert result["methods"]["TrustMargin"]["latency_ms"] == 15
