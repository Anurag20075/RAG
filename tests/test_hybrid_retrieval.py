import unittest
from unittest.mock import Mock, patch

from app.services import rag_service
from app.retrieval.index import snapshot, updating
from app.retrieval.service import search


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.db = Mock()
        self.db.count.return_value = 3
        self.db.configuration = {"hnsw": {"space": "l2"}}
        self.db.get.return_value = {
            "ids": ["legacy", "new", "shared"],
            "documents": ["old memory", "TPX-REJ-05", "Rejected TPX-REJ-05"],
            "metadatas": [{"source": "old"}, {"source": "b", "page_number": 3},
                          {"source": "c", "page_number": 9}]}
        self.db.query.return_value = {
            "ids": [["legacy", "shared", "new"]],
            "documents": [["old memory", "Rejected TPX-REJ-05", "TPX-REJ-05"]],
            "distances": [[.1, .2, .99]],
            "metadatas": [[{"source": "old"}, {"source": "c", "page_number": 9},
                           {"source": "b", "page_number": 3}]]}
        self.embed = Mock(return_value=[1.0])

    def query(self, mode):
        return search(self.db, "TPX-REJ-05", mode, 3, .45, self.embed)

    def test_dense_skips_index(self):
        self.assertEqual([h.key for h in self.query("dense")], ["legacy", "shared"])
        self.db.get.assert_not_called()

    def test_bm25_no_provider_and_lazy_index(self):
        self.assertEqual(self.query("bm25")[0].metadata["page_number"], 3)
        self.query("bm25")
        self.db.get.assert_called_once()
        self.db.query.assert_not_called()
        self.embed.assert_not_called()

    def test_hybrid_admits_keyword_only_and_dense_only(self):
        hits = self.query("hybrid")
        self.assertEqual(hits[0].key, "shared")
        self.assertEqual(hits[0].metadata["page_number"], 9)
        self.assertEqual({h.key for h in hits}, {"legacy", "new", "shared"})
        self.embed.assert_called_once()

    def test_rebuild_after_write_or_rollback(self):
        first = snapshot(self.db)
        with updating(self.db):
            self.db.get.return_value["documents"][0] = "updated"
        second = snapshot(self.db)
        self.assertEqual(first.rows["legacy"][0], "old memory")
        self.assertEqual(second.rows["legacy"][0], "updated")
        with self.assertRaises(RuntimeError), updating(self.db):
            raise RuntimeError()
        self.assertIsNot(second, snapshot(self.db))

    def test_application_bm25_fallback(self):
        with patch.object(rag_service, "RETRIEVAL_MODE", "bm25"), patch.object(
            rag_service, "get_collection", return_value=self.db
        ), patch.object(rag_service, "embed_query") as embed, patch.object(
            rag_service, "generate_answer"
        ) as answer:
            response = rag_service.ask_question("unknown")
            self.assertEqual(response["answer"], rag_service.FALLBACK)
            self.assertEqual(response["sources"], [])
            embed.assert_not_called()
            answer.assert_not_called()
