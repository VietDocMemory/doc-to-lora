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
