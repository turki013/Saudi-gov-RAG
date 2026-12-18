"""Pure unit tests for retrieval.py (no Ollama/ChromaDB/Streamlit).

Run from the repo root:  python -m unittest discover -s tests
"""

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from retrieval import (  # noqa: E402
    DISTANCE_THRESHOLD,
    aggregate_entity_scores,
    classify_entity,
    is_in_scope,
    normalize_arabic,
    pick_entity,
    rrf_merge,
    tokenize,
)


class TestArabicNormalization(unittest.TestCase):
    def test_removes_diacritics_and_tatweel(self):
        self.assertEqual(normalize_arabic("الإجازةُ السنويــة"), "الاجازة السنوية")

    def test_unifies_alef_variants_and_alef_maqsura(self):
        self.assertEqual(tokenize("أشتكي إلى الهيئة"), ["اشتكي", "الي", "الهيئة"])
        self.assertEqual(tokenize("آلية الإلغاء"), ["الية", "الالغاء"])

    def test_tokenize_drops_punctuation(self):
        self.assertEqual(tokenize("راتبي تأخر، وين أشتكي؟"), ["راتبي", "تاخر", "وين", "اشتكي"])


class TestRrfMerge(unittest.TestCase):
    def test_strong_bm25_hit_reaches_top_even_if_absent_from_vector_top(self):
        # Regression test: the old app appended BM25 hits after the 4
        # vector hits and then sliced [:4], so BM25 never reached the
        # context. With RRF, a rank-1 BM25 chunk must make the top 4.
        vector_ranking = [f"v{i}" for i in range(10)]
        bm25_ranking = ["bm25-only", "v3", "v7"]
        merged = rrf_merge([vector_ranking, bm25_ranking], top_k=4)
        merged_ids = [chunk_id for chunk_id, _ in merged]
        self.assertIn("bm25-only", merged_ids)

    def test_chunk_in_both_rankings_outranks_single_list_hits(self):
        merged = rrf_merge([["a", "shared"], ["b", "shared"]])
        self.assertEqual(merged[0][0], "shared")

    def test_merge_is_by_id_not_text(self):
        # Two chunks with identical text but different ids stay separate.
        merged = rrf_merge([["chunk-1"], ["chunk-2"]])
        self.assertEqual({chunk_id for chunk_id, _ in merged}, {"chunk-1", "chunk-2"})


class TestEntityAggregation(unittest.TestCase):
    def test_entity_with_more_evidence_wins_over_single_top_chunk(self):
        scored = rrf_merge([
            ["a1", "b1", "b2", "b3"],
            ["b2", "b1", "a1"],
        ])
        id_to_entity = {"a1": "جهة أ", "b1": "جهة ب", "b2": "جهة ب", "b3": "جهة ب"}
        self.assertEqual(pick_entity(scored, id_to_entity), "جهة ب")
        ranked = aggregate_entity_scores(scored, id_to_entity)
        self.assertEqual(ranked[0][0], "جهة ب")
        self.assertGreater(ranked[0][1], ranked[1][1])

    def test_pick_entity_empty(self):
        self.assertIsNone(pick_entity([], {}))


class TestThreshold(unittest.TestCase):
    def test_threshold_is_a_positive_number(self):
        self.assertGreater(DISTANCE_THRESHOLD, 0)


class TestEntityClassification(unittest.TestCase):
    @patch("retrieval.ollama.chat")
    def test_classifies_to_official_entity_name(self, chat):
        chat.return_value = {"message": {"content": "2"}}

        self.assertEqual(classify_entity("شكوى على متجر"), "وزارة التجارة")
        self.assertEqual(chat.call_args.kwargs["options"], {
            "temperature": 0.0,
            "num_predict": 3,
        })

    @patch("retrieval.ollama.chat")
    def test_out_of_scope_classification_returns_none(self, chat):
        chat.return_value = {"message": {"content": "0"}}

        self.assertIsNone(classify_entity("تجديد جواز"))
        self.assertFalse(is_in_scope("تجديد جواز"))


if __name__ == "__main__":
    unittest.main()
