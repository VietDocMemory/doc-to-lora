import sys
from types import SimpleNamespace

import pytest

from scripts.vi_meta import generate, v4
from scripts.vi_meta.inventory import atomic, read_rows, save

MODEL = "google/gemma-4-12B-it"
REV = "43c9d014b231474fa7212dbb48a762566c2b255d"
DOC = dict(id="doc", kind="single", context="Hội An thuộc Quảng Nam. Hội An có Chùa Cầu.")
FIRST = dict(question="Hội An thuộc tỉnh nào?", answer="Quảng Nam", evidence=["Hội An thuộc Quảng Nam."])
SECOND = dict(question="Hội An có ngôi chùa nào?", answer="Chùa Cầu", evidence=["Hội An có Chùa Cầu."])


def test_bad_spans_and_leaks_never_enter_repeat(tmp_path):
    calls = []
    doc = dict(DOC, context="Dân số là 125 người.")
    item = dict(question="Dân số là bao nhiêu?", answer="25", evidence=[doc["context"]])
    def ask(text):
        calls.append(text)
        return [item, dict(item, question="Dân số là 125 người phải không?", answer="125")]
    assert not generate.generate([doc], ask, tmp_path, model_id=MODEL)
    assert item["question"] not in calls[1]


def test_config_cannot_pin_main(tmp_path, monkeypatch):
    from scripts.vi_meta import gemma4
    from scripts.vi_meta.inventory import load
    path = tmp_path/"changed.json"
    save(path, dict(load(gemma4.CONFIG), revision="main"))
    monkeypatch.setattr(gemma4, "CONFIG", path)
    with pytest.raises(ValueError, match="revision"):
        gemma4.backend("main")


def test_two_turns(tmp_path):
    calls = []

    def ask(text):
        calls.append(text)
        return ([FIRST, dict(SECOND, evidence=["Bịa"])] if len(calls) == 1
                else [FIRST, SECOND])

    rows = generate.generate([DOC], ask, tmp_path, "sig", model_id=MODEL)
    assert [r["question"] for r in rows] == [FIRST["question"], SECOND["question"]]
    assert len(calls) == 2 and FIRST["question"] not in calls[0]
    assert FIRST["question"] in calls[1] and SECOND["question"] not in calls[1]
    assert "JSON" in calls[0] and "/no_think" not in calls[0]
    assert generate.generate([DOC], ask, tmp_path, "sig", model_id=MODEL) == rows
    assert len(calls) == 2


def test_empty_first_turn_still_uses_repeat_prompt(tmp_path):
    calls = []
    generate.generate([DOC], lambda text: calls.append(text) or [], tmp_path, model_id=MODEL)
    assert len(calls) == 2 and calls[0] != calls[1] and DOC["context"] in calls[1]


@pytest.mark.parametrize("text", ["[", "{}", "[1,2,3,4,5,6]", "[] more text"])
def test_bad_output(text):
    from scripts.vi_meta import gemma4
    with pytest.raises(gemma4.OutputError):
        gemma4.parse(text)


def test_signature(tmp_path, monkeypatch):
    from scripts.vi_meta import gemma4
    atomic(tmp_path/"queue.jsonl", [DOC])
    atomic(tmp_path/"provenance.jsonl", [dict(id="doc", native_vi=True, reviewer="test", basis="test")])
    save(tmp_path/"report.json", {})
    _, original = generate.inputs(tmp_path, REV)
    assert generate.inputs(tmp_path, "other")[1] != original
    monkeypatch.setattr(gemma4, "PROMPT", "changed")
    assert generate.inputs(tmp_path, REV)[1] != original


def test_mismatched_manifest_refused_before_loading(monkeypatch, tmp_path):
    cfg = v4.config("pilot")
    cfg["generation"]["max_new_tokens"] = 3
    monkeypatch.setattr(generate, "checked_run", lambda root: cfg)
    monkeypatch.setattr(generate, "run_dir", lambda name: tmp_path/name)
    monkeypatch.setattr(sys, "argv", ["generate", "--run", "v4_pilot", "--mode", "sample"])
    with pytest.raises(ValueError, match="manifest"):
        generate.main()


def test_production_sample_requires_50_and_preserves_review(monkeypatch, tmp_path):
    root = tmp_path/"v4_pilot"
    monkeypatch.setattr(generate, "checked_run", lambda root: v4.config("pilot"))
    monkeypatch.setattr(generate, "run_dir", lambda name: root)
    monkeypatch.setattr(sys, "argv", ["generate", "--run", "v4_pilot", "--mode", "sample"])
    monkeypatch.setattr(generate, "question_backend", lambda rev, model: lambda text: [FIRST])
    docs = [dict(DOC, id=str(i), context=DOC["context"] + str(i)) for i in range(50)]
    save(root/"report.json", {})
    for n in (49, 50):
        atomic(root/"queue.jsonl", docs[:n])
        atomic(root/"provenance.jsonl", [dict(id=r["id"], native_vi=True, reviewer="test", basis="test")
                                        for r in docs[:n]])
        if n == 49:
            with pytest.raises(ValueError, match="50"):
                generate.main()
    generate.main()
    assert len(list(read_rows(root/"questions/sample.jsonl"))) == 50
    with pytest.raises(ValueError, match="Frozen"):
        generate.main()
    monkeypatch.setattr(sys, "argv", ["generate", "--run", "v4_pilot", "--mode", "expand"])
    with pytest.raises(ValueError, match="hourly"):
        generate.main()
    sys.argv.extend(["--hourly", "1"])
    with pytest.raises(ValueError, match="trial"):
        generate.main()


def test_requires_pinned_revision_and_native_bf16(monkeypatch):
    from scripts.vi_meta import gemma4
    import torch
    with pytest.raises(ValueError, match="revision"):
        gemma4.backend("main")
    for available in (False, True):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: including_emulation)
        with pytest.raises(RuntimeError, match="BF16"):
            gemma4.backend(REV)


def test_backend(monkeypatch):
    from scripts.vi_meta import gemma4
    import torch
    loads = []
    output = torch.tensor([[7, 8, 9, 106]])

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def apply_chat_template(self, messages, **options):
            assert options["enable_thinking"] is False
            return Inputs(input_ids=torch.tensor([[7, 8]]))

        def decode(self, tokens, **kwargs):
            assert tokens.tolist() == [9]
            return "[]"

    class Model:
        device = "cuda"
        generation_config = SimpleNamespace(eos_token_id=[1, 106, 50])

        def generate(self, **kwargs):
            assert kwargs["do_sample"] is False and kwargs["max_new_tokens"] == 1024
            return output

    def loader(obj):
        def load(name, **options):
            loads.append((name, options["revision"], options.get("dtype")))
            return obj
        return SimpleNamespace(from_pretrained=load)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_: True)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        __version__="5.27.1", AutoProcessor=loader(Processor()), AutoModelForMultimodalLM=loader(Model())))
    ask = generate.question_backend(REV, MODEL)
    assert ask("test") == []
    assert loads == [(MODEL, REV, None), (MODEL, REV, torch.bfloat16)]
    output[0, -1] = 42
    with pytest.raises(gemma4.OutputError):
        ask("truncated")
