import pyarrow.parquet as pq
from scripts.vi_meta.inventory import read_rows


def test_formatted_boundary():
    from scripts.vi_meta.prepare import feasible
    assert feasible(8*499) == [8]
    assert not feasible(8*499+1)


def test_unlabelled_viquad_test_still_protects_context():
    from scripts.vi_meta.sources import adapt
    text, keys, answer, evidence = adapt("viquad", dict(title="A", context="kept",
                                                       is_impossible=False, answers=None))
    assert text == "kept" and keys and not answer


def example(i, text, **values):
    return dict(dict(id=i, question=i, reference="yes", context=text, role="candidate",
                     source="vimqa", source_split="train", kind="multi-hop",
                     doc_keys=[text], evidence=["yes"]), **values)


def test_missing_second_evidence():
    from scripts.vi_meta.prepare import fit
    r = example("lost", "yes", evidence=["yes","absent"])
    assert fit(r, None)["reason"] == "missing_evidence"


def test_cpu_roundtrip(tmp_path):
    from scripts.vi_meta.prepare import export
    from scripts.vi_meta.split import partition
    rows = [example("a", "yes1"), example("b", "yes1"), example("c", "yes2"),
            example("d", "yes2"), example("p", "yes1", role="pilot"),
            example("q", "yes3", question="", kind="general", source="wikipedia")]
    out = export(partition(rows), tmp_path, {"vimqa": 5})
    assert out["counts"]["train"]["qa"] == 2
    for split, counts in (("train", [2]), ("validation", [1,1])):
        data = pq.read_table(tmp_path / "reference" / f"{split}.parquet").to_pylist()
        assert [len(r["prompts"]) for r in data] == counts
    assert {r["id"] for r in read_rows(tmp_path/"queue.jsonl")} == {"q"}
    assert all(r["id"] != "q" for r in read_rows(tmp_path/"master.jsonl"))


def test_provisional(tmp_path):
    from scripts.vi_meta.prepare import prepare
    report = prepare({"ready": False}, tmp_path, None)
    assert report["status"] == "provisional" and not (tmp_path/"reference").exists()
