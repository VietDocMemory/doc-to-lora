import pytest


class Tokenizer:
    eos_token_id = 15

    def __len__(self):
        return 128

    def apply_chat_template(self, messages, **kwargs):
        return [72 if "secret" in messages[-1]["content"] else 64]

    def decode(self, ids, **kwargs):
        return "answer"


def target():
    from scripts.vi_meta.distill import encode_pair
    def backend(prompt):
        assert prompt == [72]
        return [2,15], [{i:-3.0 for i in range(16)} for _ in range(2)]
    return encode_pair(dict(context="secret", question="question"), backend, Tokenizer())


def test_teacher_alignment():
    r = target()
    assert r["input_ids"] == [[64,2,15]] and r["response_start_end"] == [[1,3]]
    assert len(r["logprobs_vals"][0]) == 2 and all(len(v)==16 for v in r["logprobs_vals"][0])
    assert r["ctx_ids"] == [72]


@pytest.mark.parametrize("bad", ["end","nan","positive","mass","dup","vocab","empty","token"])
def test_bad_targets(bad):
    from scripts.vi_meta.distill import validate_targets
    r = target()
    if bad == "end": r["response_start_end"][0][1] -= 1
    if bad == "nan": r["logprobs_vals"][0][0][0] = float("nan")
    if bad == "positive": r["logprobs_vals"][0][0][0] = 1
    if bad == "mass": r["logprobs_vals"][0][0] = [-1.0]*16
    if bad == "dup": r["logprobs_indices"][0][0][0] = 1
    if bad == "vocab": r["logprobs_indices"][0][0][0] = 128
    if bad == "empty": r["response_start_end"][0][0] = 3
    if bad == "token": r["input_ids"][0][1] = 77
    with pytest.raises(ValueError):
        validate_targets(r,128)


def test_count_after_review(tmp_path):
    from scripts.vi_meta.distill import publish
    items = [dict(id=str(i), source="bid", split="train" if i<3 else "validation",
                  accepted=i!=1, data=target()) for i in range(4)]
    report = publish(items, tmp_path, {"bid":3}, 128)
    assert report["approved_train"] == 2 and report["validation"] == 1
    assert report["shortfalls"] == {"bid":1} and not report["ready"]


@pytest.mark.parametrize("bad", ["eos","underflow","non_greedy","tail"])
def test_impossible_teacher_distribution(bad):
    from scripts.vi_meta.distill import validate_targets
    row = target()
    if bad == "eos": row["input_ids"][0][-1] = 4
    if bad == "underflow": row["logprobs_vals"][0][0] = [-1000.]*16
    if bad == "non_greedy": row["logprobs_vals"][0][0][2] = -4.
    if bad == "tail": row["logprobs_vals"][0][0][-1] = -1000.
    with pytest.raises(ValueError):
        validate_targets(row, 128, eos=15)
