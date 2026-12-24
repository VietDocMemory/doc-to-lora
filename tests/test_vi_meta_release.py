import pytest


def test_release_only_cleared_qa():
    from scripts.vi_meta.release import reference
    def qa(src,split,q):
        return dict(id=q,source=src,split=split,question=q,reference="a",context=src+split,
                    group_id=src+split, pilot_seen=False,reason="", evidence=["a"])
    rows = [qa("bid","train","q1"), qa("bid","train","q2"), qa("vimqa","validation","q3"),
            qa("wikiqa","train","private"),qa("viquad","train","unclear")]
    data,counts = reference(rows)
    assert data["train"] == [{"context":"bidtrain","prompts":["q1","q2"],"responses":["a","a"]}]
    assert counts == {"train":{"bid":2},"validation":{"vimqa":1}}
    with pytest.raises(ValueError):
        reference(rows + [dict(rows[0],id="q4",split="validation")])
    with pytest.raises(ValueError):
        reference(rows + [dict(rows[2],id="q5",pilot_seen=True)])


def test_old_inventory_cannot_be_published(tmp_path):
    from scripts.vi_meta.prepare import checked_run
    from scripts.vi_meta.inventory import save,digest,checksum
    from scripts.vi_meta.prepare import TEMPLATE
    manifest = dict(ready=True,config={})
    save(tmp_path/"manifest.json",manifest)
    save(tmp_path/"report.json",dict(status="cpu_only",manifest=digest(manifest),
         template=checksum(TEMPLATE),leaks=0,checksums={}))
    with pytest.raises(ValueError):
        checked_run(tmp_path)
