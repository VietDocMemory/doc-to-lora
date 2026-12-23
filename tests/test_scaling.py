import math
import pytest
import torch

from ctx_to_lora.modeling import lora_merger, lora_layer
from scripts.eval_tiered_baselines import abstains


@pytest.mark.parametrize("mode,small,large", [
    ("none", 1, 1), ("inv_sqrt", 1/math.sqrt(2), 1/math.sqrt(8)),
    ("inv_n", .5, .125), ("thresh_sqrt", 1, math.sqrt(.5)),
    ("thresh_linear", 1, .5),
])
def test_scale_one_side_after_merge(mode, small, large):
    weights = {"p": {k: torch.ones(10, 1, 1, 1) for k in "AB"}}
    bias = {"p": {k: torch.full((1, 1, 1), 2.) for k in "AB"}}
    counts = torch.tensor([2, 8])
    out = lora_merger.combine_lora(weights, counts, bias, lora_scaling_mode=mode)["p"]
    original = lora_merger.combine_lora(weights, counts, bias)["p"]
    assert torch.equal(out["A"], original["A"])
    assert torch.allclose((out["A"] * out["B"]).sum((1, 2, 3)), torch.tensor([6.*small, 12.*large]))


def test_rho_on_prompt_only():
    from types import SimpleNamespace
    layer = SimpleNamespace(base_layer=torch.nn.Identity(), training=False)
    with lora_layer.measure_rho() as ratios:
        for length in [3, 1]:
            lora_layer.lora_forward(torch.ones(1, length, 2), torch.tensor([1]), 1,
                                    torch.ones(1, 1, 2), torch.ones(1, 1, 2), 0, .25, layer)
    assert len(ratios) == 1 and ratios[0].item() == pytest.approx(.5)


def test_refusal_variants():
    for text in ["**Không có đủ dữ liệu để trả lời**.", "Không đủ dữ liệu",
                 "Theo tài liệu, không đủ thông tin để trả lời."]:
        assert abstains(text, "vi")
    assert not abstains("Nhà thầu không đủ điều kiện.", "vi")


def test_repetition_and_group_report():
    from scripts.eval_scaling import repetition, aggregate
    assert repetition("a b c d a b c d") == (False, .2)
    assert repetition("a b c d " * 3)[0]
    assert repetition("ngắn") == (False, 0)
    sample = dict(chunks=7, rho=.5, repeated=True, repeat_fraction=.2, peak_vram_mib=100,
                  latency_ms=20, em=0, f1=.2, rouge_l=.2, answerability_accuracy=True)
    result = aggregate([sample, dict(sample, repeated=False, peak_vram_mib=150, rho=1)])
    assert result["repetition_rate"] == .5 and result["rho"] == .75
    assert result["peak_vram_mib"] == 150


def test_report_rejects_misaligned_or_incomplete_rows():
    from scripts.report_scaling import check_pairs
    sample = dict(sample_id="x", split="validation", chunks=7, question="?", answer="a")
    for predictions in ([], [dict(sample, chunks=6)], [dict(sample, sample_id="y")]):
        with pytest.raises(ValueError):
            check_pairs([sample], predictions)
