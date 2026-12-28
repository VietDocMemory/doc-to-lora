import pytest

from scripts.vi_meta.inventory import CONFIG, atomic, checksum, load, read_rows, save


def article(i):
    return dict(id=str(i), url=f"https://vi.wikipedia.org/wiki/Tỉnh_{i}", title=f"Tỉnh {i}",
                history=f"https://vi.wikipedia.org/w/index.php?curid={i}&action=history",
                context=f"Tỉnh {i} có thành phố Hoa.", shard=f"{i % 4:05d}",
                revision=load(CONFIG)["sources"]["wikipedia"]["revision"], license="CC BY-SA 3.0")


def test_fresh_articles():
    from scripts.vi_meta.gemma4_trial import validate_articles
    articles = [article(i) for i in range(100)]
    old = [article(i) for i in range(100, 500)]
    validate_articles(articles, old)
    for current, history in [(articles[:-1], old), (articles, []), (articles, old[:-1])]:
        with pytest.raises(ValueError):
            validate_articles(current, history)
    for change in (dict(url=old[0]["url"]), dict(id=old[0]["id"]), dict(id=articles[1]["id"]),
                   dict(context="  " + old[0]["context"].upper()), dict(revision="main"),
                   dict(shard="00002"), dict(license=""), dict(title=" ")):
        with pytest.raises(ValueError):
            validate_articles([dict(articles[0], **change), *articles[1:]], old)
    old[0]["context"] = "Từ " * 45 + "cuối"
    with pytest.raises(ValueError):
        validate_articles([dict(articles[0], context="đầu " + "từ " * 45), *articles[1:]], old)


def test_review_sample():
    from scripts.vi_meta.gemma4_trial import review_sample
    rows = [dict(article(i), article_id=str(i)) for i in range(60)]
    rows.append(dict(rows[0], id="repeat"))
    sample = review_sample(rows)
    assert len(sample) == len({row["url"] for row in sample}) == 50
    assert review_sample(rows[::-1]) == sample
    with pytest.raises(ValueError, match="50"):
        review_sample(rows[:49])


def fixture_inventory(root):
    for i, name in enumerate(("wiki100_v5", "wiki100", "wiki100_v2", "wiki100_v3", "wiki100_v4")):
        folder = root/name
        path = folder/"articles.jsonl"
        atomic(path, [article(100*i + n) for n in range(100)])
        save(folder/"audit.json", dict(status="diagnostic_only", sha256=checksum(path), overlaps=0))
    atomic(root/"wiki100_v5/provenance.jsonl",
           [dict(id=str(i), native_vi=True, reviewer="test", basis="fixture") for i in range(100)])


def test_trial_isolation(tmp_path, monkeypatch):
    from scripts.vi_meta import gemma4_trial as trial
    fixture_inventory(tmp_path)
    out = tmp_path/"wiki100_v5/gemma4_bf16"
    calls = []

    def ask(text):
        calls.append(text)
        if len(calls) == 1:
            raise trial.gemma4.OutputError("Invalid Gemma JSON")
        span = text.split("Tài liệu:\n")[1].splitlines()[0]
        return [dict(question=span.split(" có ")[0]+" có thành phố nào?",
                     answer="Hoa", evidence=[span])]

    monkeypatch.setattr(trial.gemma4, "backend", lambda rev: ask)
    assert trial.run(tmp_path)["articles"] == 100
    assert not out.exists() and not calls
    with pytest.raises(ValueError, match="hourly"):
        trial.run(tmp_path, execute=True)
    report = trial.run(tmp_path, execute=True, hourly=1.5)
    assert report["scope"] == "diagnostic_only" and report["errors"] == 1
    assert len(calls) == 200 and report["kept"] == 100
    assert len(list(read_rows(out/"sample50.jsonl"))) == 50
    assert not (out/"approval.json").exists() and not (out/"decisions.jsonl").exists()
    votes = [dict(id=r["id"], signature=r["signature"], reviewer="test", ok=i<48,
                  leak=False, reason="fixture") for i,r in enumerate(read_rows(out/"sample50.jsonl"))]
    atomic(out/"decisions.jsonl", votes)
    trial.require_review(tmp_path)
    votes[47]["ok"] = False
    atomic(out/"decisions.jsonl", votes)
    with pytest.raises(ValueError, match="trial"):
        trial.require_review(tmp_path)
    atomic(out/"decisions.jsonl", [dict(v, ok=True, signature="stale") for v in votes])
    with pytest.raises(ValueError, match="trial"):
        trial.require_review(tmp_path)
    with pytest.raises(FileExistsError):
        trial.run(tmp_path, execute=True, hourly=1.5)
    assert len(calls) == 200


@pytest.mark.parametrize("bad_file", ["provenance.jsonl", "audit.json", "articles.jsonl"])
def test_trial_rejects_unverified_inputs(tmp_path, bad_file):
    from scripts.vi_meta.gemma4_trial import run
    fixture_inventory(tmp_path)
    save(tmp_path/"wiki100_v5"/bad_file, {})
    with pytest.raises(ValueError):
        run(tmp_path)
