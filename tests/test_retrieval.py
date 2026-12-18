"""Unit tests for retrieval.py using fakes (no Ollama/ChromaDB/Streamlit).

Run from the repo root:  python -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from retrieval import (  # noqa: E402
    DISTANCE_THRESHOLD,
    aggregate_entity_scores,
    classify_entity,
    is_in_scope,
    normalize_arabic,
    parse_scope_code,
    pick_entity,
    route_query,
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
    def test_classifies_to_official_entity_name(self):
        calls = []

        def fake_chat(**kwargs):
            calls.append(kwargs)
            return {"message": {"content": "2"}}

        self.assertEqual(
            classify_entity("شكوى على متجر", chat=fake_chat), "وزارة التجارة")
        self.assertEqual(calls[0]["options"], {
            "temperature": 0.0,
            "num_predict": 3,
        })

    def test_out_of_scope_classification_returns_none(self):
        def fake_chat(**kwargs):
            return {"message": {"content": "0"}}

        self.assertIsNone(classify_entity("تجديد جواز", chat=fake_chat))
        self.assertFalse(is_in_scope("تجديد جواز", chat=fake_chat))


class TestParseScopeCode(unittest.TestCase):
    def test_plain_and_embedded_standalone_codes(self):
        self.assertEqual(parse_scope_code("1"), "وزارة الموارد البشرية والتنمية الاجتماعية")
        self.assertEqual(parse_scope_code("الرقم: 3."), "هيئة الاتصالات والفضاء والتقنية")
        self.assertEqual(parse_scope_code("2 أو 3"), "وزارة التجارة")

    def test_arabic_indic_digits(self):
        self.assertEqual(parse_scope_code("٢"), "وزارة التجارة")

    def test_digits_inside_longer_numbers_do_not_parse(self):
        # Regression test: substring matching read "10" and "12" as
        # code 1, and "30" as code 3.
        self.assertIsNone(parse_scope_code("10"))
        self.assertIsNone(parse_scope_code("12"))
        self.assertIsNone(parse_scope_code("30"))

    def test_zero_empty_and_missing_codes_return_none(self):
        self.assertIsNone(parse_scope_code("0"))
        self.assertIsNone(parse_scope_code(""))
        self.assertIsNone(parse_scope_code("لا أعرف"))
        self.assertIsNone(parse_scope_code(None))


class FakeCollection:
    """ChromaDB stand-in recording the entity filter it was given."""

    def __init__(self, ids, distances):
        self._ids = ids
        self._distances = distances
        self.where = "not called"

    def query(self, query_embeddings, n_results, where, include):
        self.where = where
        return {"ids": [self._ids[:n_results]],
                "distances": [self._distances[:n_results]]}


class FakeBm25:
    def __init__(self, scores):
        self._scores = scores

    def get_scores(self, tokens):
        return self._scores


class TestRouteQuery(unittest.TestCase):
    def setUp(self):
        self.chunk_ids = ["mc-1", "hrsd-1", "mc-2"]
        self.documents = ["نص تجارة أول", "نص موارد بشرية", "نص تجارة ثانٍ"]
        self.metadatas = [
            {"entity": "وزارة التجارة", "channel": "بلاغ تجاري", "url": "https://mc.gov.sa"},
            {"entity": "وزارة الموارد البشرية والتنمية الاجتماعية",
             "channel": "قوى", "url": "https://www.hrsd.gov.sa"},
            {"entity": "وزارة التجارة", "channel": "بلاغ تجاري", "url": "https://mc.gov.sa"},
        ]

    def route(self, collection, classify, bm25=None):
        return route_query(
            "شكوى على متجر",
            collection=collection,
            chunk_ids=self.chunk_ids,
            documents=self.documents,
            metadatas=self.metadatas,
            bm25=bm25,
            classify=classify,
            embed=lambda query: [0.0],
        )

    def test_search_is_restricted_to_classified_entity(self):
        collection = FakeCollection(["mc-1", "mc-2"], [0.40, 0.50])
        # BM25 ranks the HRSD chunk first; the entity filter must
        # keep it out of the merged results.
        bm25 = FakeBm25([1.0, 9.0, 2.0])
        routing = self.route(collection, classify=lambda q: "وزارة التجارة", bm25=bm25)

        self.assertEqual(collection.where, {"entity": "وزارة التجارة"})
        self.assertEqual(routing["entity"], "وزارة التجارة")
        self.assertEqual(routing["channel"], "بلاغ تجاري")
        self.assertEqual(routing["url"], "https://mc.gov.sa")
        self.assertEqual(routing["best_distance"], 0.40)
        result_entities = {meta["entity"] for _doc, meta in routing["results"]}
        self.assertEqual(result_entities, {"وزارة التجارة"})

    def test_out_of_scope_classification_returns_no_entity(self):
        collection = FakeCollection(["mc-1"], [0.45])
        routing = self.route(collection, classify=lambda q: None)

        self.assertIsNone(collection.where)
        self.assertIsNone(routing["entity"])
        self.assertEqual(routing["results"], [])
        self.assertEqual(routing["best_distance"], 0.45)

    def test_distance_above_threshold_is_out_of_scope(self):
        collection = FakeCollection(["mc-1"], [0.95])
        routing = self.route(collection, classify=lambda q: "وزارة التجارة")

        self.assertIsNone(routing["entity"])
        self.assertEqual(routing["results"], [])
        self.assertEqual(routing["best_distance"], 0.95)


if __name__ == "__main__":
    unittest.main()
