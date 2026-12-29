import unittest
from unittest.mock import patch

from app.core.config import CHUNK_SIZE, OVERLAP
from app.retrieval.bm25 import BM25
from app.retrieval.evidence import finalize
from app.retrieval.service import Hit
from app.services import rag_service


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.first = Hit("a", "A useful fact. The compiler includes".rjust(CHUNK_SIZE),
                         {"source": "guide", "document_id": "doc", "page_number": 2,
                          "chunk_index": 8}, .25)
        self.tail = self.first.text[-OVERLAP:] + " a debugger."
        self.meta = dict(self.first.metadata, chunk_index=9)
        self.rows = {"b": (self.tail, self.meta)}
        self.enterContext(patch("app.retrieval.evidence.snapshot")).return_value.rows = self.rows

    def choose(self, scope=None):
        return finalize(None, "compiler", [self.first], 3, scope)

    def test_continuation_is_cited_and_scoped(self):
        self.assertEqual(self.choose(["a"]), [self.first])
        pair = self.choose(["a", "b"])
        self.assertEqual([h.key for h in pair], ["a", "b"])
        self.assertIsNone(pair[1].score)
        self.assertEqual(pair[1].metadata["chunk_index"], 9)
        self.assertEqual(finalize(None, "compiler", pair, 3), pair)
        self.assertEqual(finalize(None, "compiler", pair, 1), [self.first])
        self.assertEqual(finalize(None, "unrelated", [self.first], 3), [self.first])

    def test_no_crossing_boundaries(self):
        for key, value in [("document_id", "other"), ("source", "other"),
                           ("chunk_index", 10), ("page_number", 3)]:
            with self.subTest(key=key), patch.dict(self.meta, {key: value}):
                self.assertEqual(self.choose(), [self.first])
        self.rows["b"] = ("different text", self.meta)
        self.assertEqual(self.choose(), [self.first])

    def test_partial_identifier_does_not_trigger_expansion(self):
        text = "First definition. LinkedHashSet maintains".rjust(CHUNK_SIZE)
        hit = Hit("a", text, self.first.metadata, .2)
        self.rows["b"] = text[-OVERLAP:] + " order.", self.meta
        self.assertEqual(finalize(None, "Compare LinkedList and ArrayList", [hit], 3), [hit])

    def test_preserve_distinct_terms_in_last_result(self):
        other = Hit("c", "A debugger is useful.", {"source": "other"}, .4)
        pair = [self.first, other]
        self.assertEqual(finalize(None, "compiler and debugger", pair, 2), pair)

    def test_ambiguous_legacy_overlap(self):
        self.first.metadata.clear()
        self.first.metadata["source"] = "legacy"
        self.rows["b"] = self.tail, {"source": "legacy"}
        self.assertEqual(len(self.choose()), 2)
        self.rows["c"] = self.rows["b"]
        self.assertEqual(self.choose(), [self.first])

    def test_exact_release_required(self):
        query = "Which features shipped in Tool v3.1?"
        for text in ("Tool 3.10", "Other 3.1", "Tool 3.1.2", "Tool 3 and 1"):
            self.assertFalse(finalize(None, query, [Hit("b", text, {}, .1)], 3))
        hits = [Hit("a", "Tool version 3.1.", {}, .1)]
        self.assertEqual(finalize(None, query, hits, 3), hits)
        self.assertEqual(finalize(None, "List 3 features of Tool", hits, 3), hits)

    def test_missing_version_skips_generation(self):
        with patch.object(rag_service, "get_collection"), patch.object(
            rag_service, "search", return_value=[Hit("a", "Tool 9", {}, .15)]
        ), patch.object(rag_service, "generate_answer") as generate:
            result = rag_service.ask_question("New features in Tool 10?")
            self.assertEqual(result["answer"], rag_service.FALLBACK)
            self.assertFalse(result["sources"])
            generate.assert_not_called()

    def test_acronym_comparison(self):
        index = BM25([("a", "UDP transport"), ("b", "TCP transport")])
        self.assertEqual({k for k, _ in index.search("Compare TCP versus UDP", 3)}, {"a", "b"})
