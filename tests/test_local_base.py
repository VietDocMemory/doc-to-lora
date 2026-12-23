import json
import pytest
from scripts import eval_tiered_baselines as ev


def test_local_resume_preserves_only_complete_rows(tmp_path):
    path = tmp_path / "predictions.jsonl"
    good = json.dumps({"sample_id": "vietdoc_tiny:0"}) + "\n"
    path.write_bytes((good + '{"sam').encode())
    assert ev.resume_rows(path, "vietdoc_tiny") == [{"sample_id": "vietdoc_tiny:0"}]
    assert path.read_bytes() == good.encode()
    with pytest.raises(ValueError):
        ev.resume_rows(path, "endoc_tiny")


def test_base_test_rows_preserve_refusals_and_nfc():
    row = ev.base_row("vietdoc_tiny", 2, dict(context="x", prompts=["?"], responses=["Huế"]))
    assert ev.metrics("Hue\u0302\u0301", row, 8)["f1"] == 1
    neg = ev.base_row("endoc_tiny", 1, dict(context="x", prompts=["?"], responses=[ev.REFUSALS["en"]]))
    assert neg["is_impossible"] and neg["lang"] == "en"


def test_quantized_projection_uses_its_native_forward():
    import torch
    from ctx_to_lora.modeling.lora_layer import lora_forward

    class Projection(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x) + 3

    layer = Projection(2, 2, bias=False)
    from types import SimpleNamespace
    wrapper = SimpleNamespace(base_layer=layer, training=False)
    layer.weight.data.zero_()
    actual = lora_forward(torch.ones(1, 1, 2), torch.tensor([1]), 1,
                          torch.ones(1, 1, 2), torch.ones(1, 1, 2), 0, 1, wrapper)
    assert actual.tolist() == [[[5, 5]]]
