import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.prepare_vi_datasets import group_viquad, group_vinewsqa, split_document_groups
from scripts.translate_vi_loong import blocks, infer_evidence, read_progress, two_sentences
from scripts.vi_pipeline import dataset_configs
from ctx_to_lora.data.chunking import chunk_counts, split_context


class PipelineTests(unittest.TestCase):
    def test_hub_names_reuse_published_parquet(self):
        full = "vi_data/full/train/data.parquet"
        quad = "vi_data/viquad_only/test/data.parquet"
        self.assertEqual(dataset_configs([{"config_name": "full"}], {full, quad}), [
            {"config_name": "ViQuAD2.0", "data_files": [{"split": "test", "path": quad}]},
            {"config_name": "ViSingleMultiHop", "data_files": [{"split": "train", "path": full}]},
        ])

    def test_vinewsqa_exports_only_reviewed_questions_and_checks_offsets(self):
        paragraph = {"context": "Hà Nội là thủ đô.", "qas": [
            {"id": "reviewed", "question": "Thủ đô ở đâu?",
             "answers": [{"text": "Hà Nội", "answer_start": 0}]},
            {"id": "unreviewed", "question": "Câu chưa duyệt",
             "answers": [{"text": "Hà Nội", "answer_start": 0}]},
        ]}
        data = {"data": [{"paragraphs": [paragraph]}]}
        rows = group_vinewsqa(data, {"reviewed"}, "validation")
        self.assertEqual(rows, [
            {"context": "Hà Nội là thủ đô.", "prompts": ["Thủ đô ở đâu?"], "responses": ["Hà Nội"]},
        ])
        paragraph["qas"][0]["answers"][0]["answer_start"] = 1
        with self.assertRaisesRegex(ValueError, "reviewed"):
            group_vinewsqa(data, {"reviewed"}, "validation")
    def test_unanswerable_and_one_qa_per_validation_row(self):
        rows = [
            dict(context="Nguồn", question="Q1", is_impossible=False, answers={"text": ["A"]}),
            dict(context="Nguồn", question="Q2", is_impossible=True, answers={"text": []}),
        ]
        train = group_viquad(rows, "train")
        validation = group_viquad(rows, "validation")
        self.assertEqual([x["prompts"] for x in train], [["Q1", "Q2"]])
        self.assertEqual([x["prompts"] for x in validation], [["Q1"], ["Q2"]])
        self.assertEqual(validation[1]["responses"], [
            "Dựa trên thông tin được cung cấp trong ngữ cảnh, không có đủ dữ liệu để trả lời câu hỏi này."
        ])

    def test_transitive_document_overlap_stays_in_same_split(self):
        records = [({"a"}, 1), ({"a", "b"}, 2), ({"b"}, 3), ({"c"}, 4)]
        train, validation = split_document_groups(records)
        self.assertTrue(train and validation)
        self.assertTrue({1, 2, 3}.issubset(train) or {1, 2, 3}.issubset(validation))

    def test_hidden_viquad_test_labels_are_not_fabricated(self):
        rows = [
            dict(context="Nguồn", question="Q", is_impossible=False, answers=None),
        ]
        self.assertEqual(group_viquad(rows, "test"), [
            dict(context="Nguồn", prompts=["Q"], responses=[]),
        ])

    def test_chunk_budget_includes_affixes(self):
        ids = [1] * 8 + list(range(3987)) + [2] * 5
        self.assertEqual(chunk_counts(len(ids), 512, 8, 8, 5), [8])
        chunks = split_context(ids, 8, [1] * 8, [2] * 5)
        self.assertTrue(all(len(chunk) <= 512 for chunk in chunks))
        self.assertLessEqual(sum(map(len, chunks)), 4096)

    def test_protected_table_round_trips_verbatim(self):
        table = "| A | B |\n| --- | --- |\n| 1 | 2 |\n"
        source = "Intro.\n\n" + table + "\nAfter."
        pieces = list(blocks(source))
        self.assertEqual("".join(text for _, text in pieces), source)
        self.assertIn((True, table), pieces)

    def test_latex_math_environments_are_protected_verbatim(self):
        for environment in ("cases", "aligned", "gather*", "pmatrix"):
            with self.subTest(environment=environment):
                math = rf"\begin{{{environment}}} x & y \\ z \end{{{environment}}}"
                self.assertIn((True, math), list(blocks(f"Text.\n{math}\nText.")))

    def test_reference_keeps_two_complete_sentences(self):
        long_sentence = "word " * 300 + "ends."
        self.assertEqual(two_sentences(f"Old. {long_sentence} Last."), f"{long_sentence} Last.")

    def test_journal_keeps_complete_rows_and_recovers_partial_tail(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "progress.jsonl"
            file.write_bytes(b'{"id":"one","run":"run"}\n{"id":')
            self.assertEqual(read_progress(file, "run"), {"one"})
            self.assertEqual(file.read_bytes(), b'{"id":"one","run":"run"}\n')

    def test_evidence_offsets_reproduce_source_and_skip_stopword_only_matches(self):
        source = "The park closes at sunset.\nThe refinery opened in 2017."
        found = infer_evidence(
            {"question": "What opened?", "answer": "The refinery"},
            [("document", source)],
        )
        self.assertEqual([source[r["start"]:r["end"]] for r in found], [
            "The refinery opened in 2017.",
        ])
