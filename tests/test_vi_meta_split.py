import pytest


def row(i, *keys, role="candidate", text=None):
    return dict(id=i, role=role, source="bid", source_split="train", kind="qa",
                doc_keys=list(keys), context=text or i, question=i, evidence=[i], reference=i)


def test_transitive_holdout_and_pilot():
    from scripts.vi_meta.split import partition
    rows = [row("a", "x"), row("b", "x", "y"), row("c", "y", "z"),
            row("test", "z", role="reserved"), row("pilot", "p", role="pilot"),
            row("d", "p"), row("e", "free")]
    out = partition(rows)
    assert out == partition(reversed(rows))
    assert [r["id"] for r in out["train"]] == ["d"] and out["train"][0]["pilot_seen"]
    assert [r["id"] for r in out["validation"]] == ["e"]
    assert {r["id"] for r in out["rejected"]} == {"a", "b", "c"}


@pytest.mark.parametrize("role,n", [("frozen", 45), ("reserved", 70)])
def test_rendered_overlap(role, n):
    from scripts.vi_meta.split import audit_windows
    text = " ".join(f"token{i}" for i in range(n))
    for count in (n-1, n):
        r = row("a", text="start " + " ".join(text.split()[:count]) + " end")
        out = audit_windows({"train": [dict(r, group_id="g"), dict(row("b"), group_id="g")],
                             "validation": [], "queue": [], "rejected": [],
                             "protected": [row("test", role=role, text=text+" foo")]})
        assert len(out["rejected"]) == (2 if count == n else 0)


def test_unverified_source_and_original_test():
    from scripts.vi_meta.split import partition
    out = partition([dict(row("a"), reason="license"), dict(row("b"), source_split="test"),
                     dict(row("c"), source="loogle")])
    assert not out["train"] and not out["validation"]


def test_pilot_to_reserved_link_is_transitive():
    from scripts.vi_meta.split import partition
    common = " ".join(f"word{i}" for i in range(70))
    out = partition([row("a","doc"),row("p","doc",role="pilot",text="abc "+common),
                     row("z",role="reserved",text=common+" end")])
    assert not out["train"] and out["rejected"][0]["id"] == "a"


def test_endoc_train_maps_to_reserved_original(tmp_path):
    from scripts.vi_meta.inventory import atomic, checksum
    from scripts.vi_meta.sources import candidates
    from scripts.tiered_sources import source_group
    src = "bigai-nlco/LooGLE"
    p = tmp_path/"train.jsonl"
    atomic(p,[dict(source=src,doc_group_id=source_group(src,"42"),context="excerpt")])
    rows = list(candidates(dict(ready=True,loogle_keys={"doc_id:42":"original"},
        files={"tier/endoc_medium/train":dict(path=str(p),sha256=checksum(p),role="seen")})))
    assert rows[0]["role"] == "reserved" and "original" in rows[0]["doc_keys"]


def test_incomplete_bridge_quarantined():
    from scripts.vi_meta.sources import adapt
    r = dict(type="bridge",context=dict(title=["t"],sentences=[["a"]]),
             supporting_facts=dict(title=["t"],sent_id=[0]),answer="a")
    assert not adapt("vimqa",r)[3]


def test_disk_index_preserves_shifted_windows_and_short_controls(tmp_path):
    from scripts.vi_meta.split import passage_pairs
    terms = [f"câu{i}" for i in range(70)]
    docs = [" ".join(terms), "khác " + ", ".join(terms).upper(),
            " ".join(terms[:69]), " ".join(terms[:45]), " ".join(terms[:44])]
    assert set(passage_pairs(docs, set(), tmp_path)) == {(0,1)}
    pairs = set(passage_pairs(docs, {3}, tmp_path))
    # Adjacent links suffice: all four documents must form one component.
    assert {(0,1),(1,2),(2,3)} <= pairs and all(4 not in pair for pair in pairs)
