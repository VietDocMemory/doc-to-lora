from pathlib import Path

import pytest
import yaml


CONFIG = Path("configs/qwen_4b_d2l_vi_meta.yaml").absolute()


def test_config():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    weights = cfg["num_chunk_probs"]
    assert sum(weights.values()) == 1 and weights[2] == .125 and not cfg["push_to_hub"]
    assert cfg["use_kl_loss"] and cfg["strict_ctx_chunk_len"]
    assert cfg["max_packed_ctx_len"] == cfg["max_packed_inp_len"] == 6144


def test_smoke_runs_validation_without_tracking():
    from scripts.vi_meta.preflight import schedule
    from scripts.vi_meta.reporting import pop_trackio
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    assert schedule(cfg,1)["eval_steps"] == 1
    assert pop_trackio(cfg["report_to"]) == ([], False)
    assert pop_trackio(["trackio", "tensorboard"]) == (["tensorboard"], True)


def test_preflight_blocks_invalid_run(tmp_path):
    from scripts.vi_meta.preflight import preflight
    report = preflight(tmp_path, CONFIG)
    assert not report["ready"]
    assert {"cpu_snapshot","checkpoint","teacher_report","steps"} <= set(report["blockers"])


def example(n):
    return dict(input_ids=[42]+[2]*n, labels=[-100]+[2]*n, ctx_ids=[[1,2]],
                logprobs_vals=[[[-3.0]*16 for _ in range(n)]],
                logprobs_indices=[[list(range(16)) for _ in range(n)]])


@pytest.mark.parametrize("lens", [[1],[2,3]])
def test_eval_preserves_targets(lens):
    from ctx_to_lora.data.collator import flatten_if_not_packed
    batch = flatten_if_not_packed([example(n) for n in lens])
    assert batch["logprobs_vals"].shape == batch["logprobs_indices"].shape == (1,sum(lens),16)


@pytest.mark.parametrize("compact", [False, True])
def test_packed_targets(tmp_path, monkeypatch, compact):
    from ctx_to_lora.data import processing
    from scripts.vi_meta.prepare import PREFIX, SUFFIX, parquet, QWEN
    from scripts.vi_meta.preflight import inspect_data
    monkeypatch.chdir(tmp_path)
    # Exercise actual transforms serially on Windows; avoid 16 child processes per map.
    def serial(method):
        def run(*a, **kw):
            return method(*a, **dict(kw, num_proc=None))
        return run
    for name in ("map","filter","save_to_disk"):
        monkeypatch.setattr(processing.Dataset, name, serial(getattr(processing.Dataset,name)))
    row = example(2)
    row.pop("labels")
    row.update(ctx_ids=PREFIX+[10]*600+SUFFIX, input_ids=[[42,2,15]], response_start_end=[[1,3]])
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    for split in ("train","validation"):
        path = cfg["train_ds_names" if split=="train" else "val_ds_names"][0]
        if compact:
            from scripts.vi_meta.distill import publish
            publish([dict(id=split, split=split, accepted=True, source="bid", data=row)],
                    (Path("data/raw_datasets")/path).parent.parent, {"bid":1}, 128, compact=True)
        else:
            parquet(Path("data/raw_datasets")/path.replace("*","one"), [row])
    class Tokenizer:
        name_or_path = QWEN
        eos_token_id = 15
        def __len__(self):
            return 128
    result = inspect_data(cfg, Tokenizer())
    assert result["packed_qa"] == result["validation"] == 1
    assert result["labels"] == result["teacher_positions"] == 2
    assert 0 < result["max_chunk"] <= 512
