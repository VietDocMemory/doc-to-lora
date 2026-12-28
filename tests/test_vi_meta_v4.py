import pytest


def test_only_smoke_limits_vllm_to_one_1024_token_request():
    from scripts.vi_meta.distill import teacher_options
    assert teacher_options("v4_smoke") == dict(
        enforce_eager=True, max_model_len=1024, max_num_seqs=1,
        max_num_batched_tokens=1024, gpu_memory_utilization=.84, swap_space=0)
    for run in ("v3", "v4_pilot", "v4_full"):
        assert teacher_options(run) == {}


def test_expansion_reuses_reviewed_tensor_and_refuses_corruption(tmp_path):
    from scripts.vi_meta import distill
    from scripts.vi_meta.inventory import write_shard, digest
    qa = dict(id="a", question="Q", context="C", reference="A", source="bid")
    item = dict(qa, data={"ctx_ids":[42]}, accepted=True)
    path = tmp_path/"sample_targets.jsonl"
    write_shard(path, [item], "sig")
    reviewed = [dict(qa, teacher_hash=digest(item["data"]), accepted=True)]
    assert distill.reviewed_targets(tmp_path, "sig", reviewed)["a"]["data"] == item["data"]
    path.write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="targets"):
        distill.reviewed_targets(tmp_path, "sig", reviewed)


def test_expansion_skips_inference_for_reviewed_examples(tmp_path):
    from scripts.vi_meta.distill import evaluated
    qa = dict(id="a", question="Q", context="C", reference="A")
    reviewed = dict(qa, accepted=False, error="incomplete")
    assert list(evaluated([qa], None, None, tmp_path, "sig", reviewed={"a":reviewed})) == [reviewed]


def test_failed_smoke_preflight_invalidates_previous_yaml(tmp_path):
    from scripts.vi_meta.preflight import preflight
    root = tmp_path/"v4_smoke"
    root.mkdir()
    path = root/"train.yaml"
    path.write_text("max_steps: 20")
    assert not preflight(root, None, 21)["ready"]
    assert not path.exists()


def test_windows_snapshot_on_linux(tmp_path):
    from scripts.vi_meta.prepare import template_matches
    from scripts.vi_meta.inventory import checksum
    p = tmp_path/"template.jinja"
    p.write_bytes(b"qwen\r\n")
    sha = checksum(p)
    p.write_bytes(b"qwen\n")
    assert template_matches(p, sha)
    p.write_bytes(b"changed\n")
    assert not template_matches(p, sha)


def test_smoke_requires_pinned_master():
    from scripts.vi_meta.smoke import settings
    assert settings()["levels"]["smoke"]["master_sha256"] == (
        "8b1e7355021d5c7a36622fcea59faee44b19ef89bba21f97464b0c10515d9c4b")


def test_holdout_roles_follow_published_protocol():
    from scripts.vi_meta import smoke
    assert smoke.roles()["vietdoc_medium"] == "reserved"
    assert smoke.roles()["vietdoc_tiny"] == smoke.roles()["vietdoc_enterprise_stress"] == "frozen"


def test_preflight_never_promotes_smoke_to_full(tmp_path):
    from scripts.vi_meta.preflight import preflight
    assert "steps" in preflight(tmp_path/"v4_smoke", None, 21)["blockers"]


def test_rounded_uniform_logprobs_are_valid():
    from scripts.vi_meta.distill import validate_targets
    # log(1/16) rounded to binary16
    row = dict(ctx_ids=[1], input_ids=[[1, 2]], response_start_end=[[1, 2]],
               logprobs_vals=[[[-2.7734375]*16]], logprobs_indices=[[list(range(16))]])
    validate_targets(row, 16)


def example(i, group="a", split="train"):
    return dict(id=str(i), group_id=group, context="Đoạn văn " + group,
                question=f"Câu hỏi số {i}?", reference="Đoạn", split=split, source="bid")


def test_smoke_rejects_cross_split_groups():
    from scripts.vi_meta import smoke
    with pytest.raises(ValueError, match="overlap"):
        smoke.select([example(1), example(2, split="validation")])


def test_smoke_caps_questions_and_filters_other_sources():
    from scripts.vi_meta import smoke
    rows = [example(i) for i in range(12)] + [dict(example(13, "c"), source="vimqa"),
                                             example(14, "b", "validation")]
    parts = smoke.select(rows)
    assert len(parts["train"]) == 8 and len(parts["validation"]) == 1
    assert parts == smoke.select(rows[::-1])


def test_smoke_config_keeps_sakana_and_limits_steps():
    from scripts.vi_meta import smoke
    cfg = smoke.training_config()
    assert cfg["from_pretrained_checkpoint"] == "qwen_4b_d2l/checkpoint-20000/pytorch_model.bin"
    assert cfg["use_kl_loss"] and cfg["learning_rate"] == 1e-5
    assert cfg["save_strategy"] == "no" and not cfg["push_to_hub"]
    assert smoke.settings()["targets"] == {"bid": 500}


def test_single_span_only():
    from scripts.vi_meta.generate import grounded
    item = dict(question="Năm nào ban hành?", answer="2020", evidence=["Năm 2020"])
    assert grounded(item, "Năm 2020", "single")
    item["evidence"].append("2020")
    assert not grounded(item, "Năm 2020", "single")


def test_kl_storage_types(tmp_path):
    import pyarrow.parquet as pq
    from scripts.vi_meta.distill import publish
    data = dict(ctx_ids=[1], input_ids=[[1, 2]], response_start_end=[[1, 2]],
                logprobs_vals=[[[-3.] * 16]], logprobs_indices=[[list(range(16))]])
    publish([dict(id="a", accepted=True, split="train", source="bid", data=data)],
            tmp_path, {"bid": 1}, 128, compact=True)
    schema = pq.read_schema(next(tmp_path.glob("train/*.parquet")))
    for key, kind in [("logprobs_vals", "halffloat"), ("logprobs_indices", "int32")]:
        assert str(schema.field(key).type.value_type.value_type.value_type) == kind


def test_v4_source_filters_and_context_bands():
    from scripts.vi_meta import v4
    assert v4.band(127) is None and v4.band(2049) is None
    assert [v4.band(n) for n in (128, 257, 513, 1025, 1537)] == list(range(5))
    assert v4.eligible("wikiqa", {"final_reasoning_bucket":"extraction"})
    assert not v4.eligible("wikiqa", {"final_reasoning_bucket":"comparison"})
    assert not v4.eligible("vimqa", {})


def test_preview_cannot_be_used_for_training(tmp_path):
    from scripts.vi_meta import v4
    with pytest.raises(ValueError, match="audit"):
        v4.require_audit({"ready":False, "missing":["tier/vietdoc_medium/test"]})


def test_v4_levels_use_sakana_and_total_qa_after_filtering():
    from scripts.vi_meta import v4
    for level, n in (("pilot", 10000), ("full", 100000)):
        cfg = v4.config(level)
        assert v4.training_config(level)["from_pretrained_checkpoint"] == cfg["checkpoint"]["path"]
        assert cfg["generator"] == "google/gemma-4-12B-it"
        assert cfg["models"][cfg["generator"]] == "43c9d014b231474fa7212dbb48a762566c2b255d"
        assert cfg["generation"]["dtype"] == "bfloat16"
        assert "vimqa" not in cfg["research_basis"]
        assert cfg["levels"][level]["min_qa"] == n


def test_generator_does_not_change_smoke():
    from scripts.vi_meta import smoke, v4
    from scripts.vi_meta.inventory import QWEN
    original = smoke.settings()
    assert original["generator"] == "Qwen/Qwen3-14B"
    assert "generation" not in original
    for level in ("pilot", "full"):
        cfg = v4.config(level)
        assert cfg["models"][QWEN] == original["models"][QWEN]
        assert cfg["checkpoint"] == original["checkpoint"]
        assert cfg["profile"] == f"v4_{level}"


def test_smoke_accepts_more_than_minimum_without_discarding_contexts(tmp_path):
    from scripts.vi_meta.distill import publish
    row = dict(ctx_ids=[1], input_ids=[[1,2]], response_start_end=[[1,2]],
               logprobs_vals=[[[-3.]*16]], logprobs_indices=[[list(range(16))]])
    items = [dict(id=str(i), source="bid", split="train" if i < 2 else "validation",
                  accepted=True, data=row) for i in range(3)]
    report = publish(items, tmp_path, {"bid":1}, 128, minimum=1)
    assert report["approved_train"] == 2 and report["ready"]


def test_kl_backward_on_compact_teacher_data(tmp_path):
    from types import SimpleNamespace
    import torch
    import pyarrow.parquet as pq
    from scripts.vi_meta.distill import publish
    from ctx_to_lora.trainer import DistillationTrainer
    row = dict(ctx_ids=[1], input_ids=[[1,2,3]], response_start_end=[[1,3]],
               logprobs_vals=[[[-3.]*16]*2], logprobs_indices=[[list(range(16))]*2])
    publish([dict(id="q", accepted=True, split="train", source="bid", data=row)],
            tmp_path, {"bid":1}, 128, compact=True)
    data = pq.read_table(next(tmp_path.glob("train/*.parquet"))).to_pylist()[0]
    inputs = {k:torch.tensor(data[k]) for k in ("logprobs_vals", "logprobs_indices")}
    inputs.update(labels=torch.tensor([[-100,2,3]]), position_ids=torch.arange(3)[None],
                  n_queries=torch.tensor([1]))
    logits = torch.zeros(1,3,128, requires_grad=True)
    def model(**kwargs):
        return SimpleNamespace(logits=logits), ({"down_proj":dict(A=logits, B=logits)}, None)
    trainer = SimpleNamespace(use_per_ctx_average_loss=True, gen_lora_l1_reg_coef=.1,
                              state=SimpleNamespace(global_step=0),
                              args=SimpleNamespace(gradient_accumulation_steps=1,
                                                   average_tokens_across_devices=False, logging_strategy="no"))
    loss = DistillationTrainer.compute_loss(trainer, model, inputs, num_items_in_batch={"ctx":1})
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0
    assert logits.grad[0,0,2] < 0 and logits.grad[0,0,20] > 0
