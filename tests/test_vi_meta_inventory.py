import json
from pathlib import Path

import pytest


def test_inventory_blocks_incomplete_snapshot(tmp_path):
    from scripts.vi_meta.inventory import snapshot
    config = json.loads(Path("configs/vi_meta_sources.json").read_text())
    for meta in config["sources"].values():
        meta["revision"] = "0" * 40  # empty snapshot independent of the real download cache
    m = snapshot(tmp_path, config, tmp_path / "unavailable")
    assert not m["ready"] and "pilot" in m["unverified"]
    assert "loogle/longdep_qa" in m["missing"]
    assert len([s for s in m["missing"] if s.startswith("tier/")]) == 13


def test_shared_task_aliases():
    from scripts.vi_meta.inventory import aliases
    a = {"task": "shortdep_qa", "id": 1, "doc_id": "one", "context": "original"}
    b = {**a, "task": "longdep_qa", "doc_id": "two"}
    keys = aliases([a, b], [{**b, "context": ""}])
    assert len(set(keys.values())) == 1
    with pytest.raises(ValueError):
        aliases([a, b], [{**b, "id": 2}])


def test_shard_invalidated(tmp_path):
    from scripts.vi_meta.inventory import write_shard, cached
    p = tmp_path / "nested/a.jsonl"
    write_shard(p, [{"id": 1}], "first")
    assert cached(p, "first") and not cached(p, "other")
    p.write_bytes(b"partial")
    assert not cached(p, "first")


def test_unverified_pilot_history():
    from scripts.vi_meta.inventory import pilot_evidence
    assert not pilot_evidence({"global_step":3000}, {"train_ds_names":["wrong"]})
    assert not pilot_evidence({"global_step":2999}, {"train_ds_names":["vi_data/viquad_only/train/data.parquet"]})
