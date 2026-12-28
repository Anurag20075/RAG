import unittest
from unittest.mock import patch

from app.services import rag_service
from app.retrieval import reranker
from app.retrieval.service import Hit


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.hits = [Hit(str(i), str(i), {"source": "guide", "page_number": i}, i / 10)
                     for i in range(1, 5)]

    @patch.object(reranker, "_scores")
    def test_skip_small_inputs(self, scores):
        for hits in ([], self.hits[:1]):
            self.assertIs(reranker.rerank("q", hits), hits)
        scores.assert_not_called()

    @patch.object(reranker, "_scores")
    def test_invalid_or_missing_model_preserves_order(self, scores):
        scores.side_effect = [OSError("private"), [1], [1, 2, 3, float("nan")]]
        for _ in range(3):
            with self.assertLogs(reranker._log, level="WARNING") as logs:
                self.assertIs(reranker.rerank("q", self.hits), self.hits)
            self.assertNotIn("private", str(logs.output))

    @patch.object(rag_service, "get_collection")
    @patch.object(rag_service, "search")
    @patch.object(reranker, "_scores", return_value=[0, 2, 2, 4])
    def test_candidate_depth_stable_ties_and_sources(self, scores, search, collection):
        search.return_value = self.hits
        for mode in ("dense", "bm25", "hybrid"):
            with patch.multiple(rag_service, RETRIEVAL_MODE=mode, RERANK_ENABLED=True,
                                RERANK_CANDIDATE_K=10):
                texts, original, sources = rag_service.retrieve_context("q", 3)
                self.assertEqual(search.call_args.args[2:4], (mode, 10))
                self.assertEqual(texts, ["4", "2", "3"])
                self.assertEqual(original, [.4, .2, .3])
                self.assertEqual([m["page_number"] for m in sources], [4, 2, 3])

    @patch.object(rag_service, "get_collection")
    @patch.object(rag_service, "search")
    @patch.object(rag_service, "rerank")
    def test_disabled(self, rerank, search, collection):
        search.return_value = self.hits[:2]
        with patch.object(rag_service, "RERANK_ENABLED", False):
            self.assertEqual(rag_service.retrieve_context("q", 2)[0], ["1", "2"])
            self.assertEqual(search.call_args.args[3], 2)
            rerank.assert_not_called()
