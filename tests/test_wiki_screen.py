import pytest


@pytest.mark.parametrize("q,a,e,reason", [
    ("Hồ Sen rộng bao nhiêu?", "5 ha", "Hồ Sen rộng 5 ha.", ""),
    ("Hồ Sen rộng bao nhiêu?", "5 ha", "Hồ Sen rộng 15 ha.", "span"),
    ("Hồ Sen có rộng 5 ha không?", "5 ha", "Hồ Sen rộng 5 ha.", "leak"),
    ("Hồ Sen có nước ngọt không?", "nước ngọt", "Hồ Sen có nước ngọt.", "leak"),
    ("Hồ Sen có bị cạn không?", "khô", "Hồ Sen khô.", "binary"),
    ("Hồ này rộng bao nhiêu?", "5 ha", "Hồ Sen rộng 5 ha.", "subject"),
    ("Hồ Sen rộng tối đa bao nhiêu?", "5 ha", "Hồ Sen rộng 5 ha hoặc hơn.", "bound"),
    ("Hồ Sen rộng bao nhiêu triệu mét vuông?", "1 tỷ", "Hồ Sen rộng 1 tỷ mét vuông.", "scale"),
    ("Hồ Sen năm 2015 có bao nhiêu đảo?", "5", "Hồ Sen năm 2015 có 5 đảo.", ""),
    ("Hồ Sen rộng bao nhiêu?", "5 ha", "Hồ Sen rộng hơn 5 ha.", "qualifier"),
    ("Hồ Sen rộng bao nhiêu?", "hơn 5 ha", "Hồ Sen rộng hơn 5 ha.", ""),
    ("Hồ Sen rộng bao nhiêu?", "5 ha", "Hồ Sen rộng 1,5 ha.", "number"),
    ("Hồ Sen rộng bao nhiêu?", "5", "Hồ Sen rộng 5.000 ha.", "number"),
    ("Hồ Sen khánh thành năm nào?", "2027", "Hồ Sen dự kiến khánh thành năm 2027.", "future"),
    ("Hồ Sen xây dựng năm nào?", "2014", "Hồ Sen xây dựng tháng 2014.", "date"),
    ("Hồ Sen có diện tích bao nhiêu?", "2 ha", "Hồ Sen rộng 2 ha.", ""),
])
def test_wiki_screen(q,a,e,reason):
    from scripts.vi_meta.wiki_strict import reject
    assert reject(dict(question=q,reference=a,evidence=[e]),dict(title="Hồ Sen",context=e)) == reason


def test_screen_retains_all_candidates_but_samples_once_per_article():
    from scripts.vi_meta.wiki_sample import screen
    articles = {k: dict(title="Hồ Sen",context="Hồ Sen rộng 5 ha.") for k in ("a","b")}
    rows = [dict(id=str(i),article_id=k,question=q,reference="5 ha",evidence=["Hồ Sen rộng 5 ha."])
            for i,(k,q) in enumerate([("a","Hồ Sen rộng bao nhiêu?"),("a","Diện tích Hồ Sen là bao nhiêu?"),
                                      ("b","Hồ Sen có rộng 5 ha không?")])]
    kept, dropped, sample = screen(rows, articles)
    assert len(kept)==2 and len(sample)==1 and dropped[0]["reason"]=="leak"
    assert screen(rows[::-1], articles)[2] == sample
    with pytest.raises(ValueError, match="duplicate"):
        screen(rows+rows, articles)


def test_footer_is_not_evidence():
    from scripts.vi_meta.wiki_strict import reject
    row = dict(question="Hồ Sen xây dựng năm nào?", reference="1888", evidence=["Công trình xây dựng năm 1888"])
    assert reject(row, dict(title="Hồ Sen",context="Hồ Sen.\nTham khảo\n"+row["evidence"][0])) == "footer"


def test_strict_run_rejects_clipped_qualifier_and_pins_both_screens(tmp_path):
    from pathlib import Path
    from scripts.vi_meta import wiki_screen, wiki_strict, wiki_sample
    from scripts.vi_meta.inventory import checksum, digest, read_rows, save, write_shard

    root = tmp_path / "wiki100_v4"
    folder = root / "awq14"
    article = dict(id="lake", title="Hồ Sen", context="Hồ Sen rộng hơn 5 ha.",
                   url="https://vi.wikipedia.org/wiki/Hồ_Sen", revision="v1",
                   history="history", license="CC BY-SA 3.0")
    save(root / "articles.jsonl", article)
    sha = checksum(root / "articles.jsonl")
    save(root / "audit.json", dict(sha256=sha, status="diagnostic_only"))
    meta = dict(articles=sha, scope="diagnostic_only")
    save(folder / "generation.json", meta)
    config = dict(sha=checksum(Path(wiki_strict.__file__)), base=checksum(Path(wiki_screen.__file__)),
                  scope="diagnostic_only", sample="digest([42,id]) sorted, one per article, 50; all surviving articles")
    save(root / "screen_config.json", config)
    row = dict(id="x", article_id="lake", question="Hồ Sen rộng bao nhiêu?",
               reference="5 ha", evidence=["5 ha"], scope="diagnostic_only")
    good = dict(row, id="y", reference="hơn 5 ha", evidence=[article["context"]])
    write_shard(folder / "qa.jsonl", [row, good], digest(meta))
    report = wiki_sample.run(root)
    assert report["exclusions"] == {"qualifier": 1}
    review, = read_rows(folder / "screen/review.jsonl")
    assert review["context"] == article["context"] and review["id"] == "y"
    assert review["url"] == article["url"] and "ok" not in review
    for field in ("base", "sha", "sample"):
        save(root / "screen_config.json", {**config, field: "changed"})
        with pytest.raises(ValueError, match="Changed"):
            wiki_sample.run(root)
