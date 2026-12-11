import unittest

from scripts.prepare_vi_hybrid import enterprise_class, vimqa_pair


class HybridDatasetTests(unittest.TestCase):
    def test_vimqa_pair_changes_context_not_answerability_of_corpus(self):
        row = {
            "id": "one", "answer": "Hà Nội",
            "context": {"title": ["A", "B", "Distractor"],
                        "sentences": [["Đáp án là Hà Nội."], ["Đoạn nối."], ["Không liên quan."]]},
            "supporting_facts": {"title": ["A", "B"], "sent_id": [0, 0]},
        }
        positive, negative = vimqa_pair(row, [0, 1, 2])
        self.assertEqual(positive["passage_indices"], [0, 1, 2])
        self.assertEqual(negative["passage_indices"], [1, 2])
        self.assertTrue(negative["corpus_answerable"])
        self.assertFalse(negative["context_sufficient"])

    def test_single_document_category_is_not_automatically_single_hop(self):
        row = {
            "category": "single", "retrieval_type": "exact_lookup",
            "answerable": True, "qc": {"oracle_text_correct": True},
            "evidence": [{"doc_id": "A", "page": 10}, {"doc_id": "A", "page": 30}],
        }
        self.assertIsNone(enterprise_class(row))

    def test_multihop_requires_multiple_documents_with_text_evidence(self):
        row = {
            "category": "multi_hop", "retrieval_type": "multi_hop",
            "answerable": True, "qc": {"oracle_text_correct": True},
            "evidence": [{"doc_id": "A", "page": 10}, {"doc_id": "B", "page": 30}],
        }
        self.assertEqual(enterprise_class(row), "ViLongMultiHop")
        del row["evidence"][1]["page"]
        self.assertIsNone(enterprise_class(row))
        row["evidence"][1]["page"] = 30
        row["evidence"][1]["doc_id"] = "A"
        self.assertIsNone(enterprise_class(row))
