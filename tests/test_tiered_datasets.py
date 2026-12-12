import unittest


def test_balanced_test_never_exceeds_a_source_cap_when_backfilling():
    from collections import Counter
    from scripts.build_tiered_datasets import capped_test

    rows = [{"sample_id": f"{source}{i}", "source": source, "is_impossible": False}
            for source, count in [("major", 10), ("minor", 5), ("reserve", 2)] for i in range(count)]
    selected = capped_test(rows, 6, {"major": 3, "minor": 3}, {"major": 3, "minor": 3, "reserve": 2})
    assert Counter(r["source"] for r in selected) == {"major": 3, "minor": 3}
    selected = capped_test([r for r in rows if r["source"] != "minor"], 6,
                           {"major": 3, "minor": 3}, {"major": 3, "minor": 3, "reserve": 2})
    assert Counter(r["source"] for r in selected) == {"major": 3, "reserve": 2}


class TieredDatasetsTest(unittest.TestCase):
    def test_tier_assignment_respects_pilot_holdout_and_reserved_tiny(self):
        from scripts import build_tiered_datasets as build

        train = build.Candidate("p", "quad", "wiki", "pilot", "vi", "ctx", "first?", "first")
        also_pilot = build.Candidate("q", "wiki", "wiki", "pilot", "vi", "alt", "second?", "second")
        tiny = build.Candidate("r", "hermes", "legal", "tiny", "vi", "test", "third?", "third")
        result = build.assign_groups([train, also_pilot, tiny], {"pilot"}, {"tiny"}, set())
        self.assertEqual(result, {"pilot": "train", "tiny": "test"})

    def test_parquet_projection_groups_only_training_questions(self):
        from scripts import build_tiered_datasets as build

        rows = [
            {"context": "shared", "question": "one?", "answer": "first"},
            {"context": "shared", "question": "two?", "answer": "second"},
        ]
        self.assertEqual(build.parquet_rows(rows, "train"), [
            {"context": "shared", "prompts": ["one?", "two?"], "responses": ["first", "second"]}
        ])
        self.assertEqual(build.parquet_rows(rows, "test"), [
            {"context": "shared", "prompts": ["one?"], "responses": ["first"]},
            {"context": "shared", "prompts": ["two?"], "responses": ["second"]},
        ])

    def test_negative_without_original_long_context_cannot_gain_distractors(self):
        from scripts import build_tiered_datasets as build

        row = build.Candidate("a", build.QUAD, "wiki", "g", "vi", "origin", "why?", None)
        budget = build.Budget.__new__(build.Budget)
        windows = {"g": {"origin": "unreviewed added passage " * 500}}
        self.assertEqual(budget.pack(row, windows), ())

    def test_wikipedia_article_keys_match_human_and_url_titles(self):
        from scripts.tiered_sources import wiki_group

        self.assertEqual(wiki_group("Super_Bowl_50", "en"), wiki_group("Super Bowl 50", "en"))
        self.assertEqual(wiki_group("Tr%C3%A1i_%C4%90%E1%BA%A5t", "vi"),
                         wiki_group("Trái Đất", "vi"))


if __name__ == "__main__":
    unittest.main()
