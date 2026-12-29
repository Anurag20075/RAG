import unittest

from app.retrieval.bm25 import BM25


class BM25Tests(unittest.TestCase):
    def test_long_questions_need_independent_selective_terms(self):
        index = BM25([("a", "BlueWidget handles purchases"), ("b", "silver copper"),
                      ("c", "zinc"), ("d", "iron"), ("e", "steel")])
        self.assertEqual(index.search("BlueWidget unknown missing absent", 3), [])
        self.assertEqual(index.search("silver copper unknown missing absent", 3)[0][0], "b")
        self.assertEqual(index.search("silver copper unknown missing absent extra more", 3), [])

    def test_comparison_finds_both_named_types(self):
        index = BM25([("a", "RedBox"), ("b", "GreenBox"), ("c", "Box")])
        hits = index.search("Compare RedBox versus GreenBox performance", 3)
        self.assertEqual({key for key, _ in hits}, {"a", "b"})

    def test_inflection_fallback_preserves_exact_words(self):
        index = BM25([("a", "widget backed"), ("b", "widgets")])
        self.assertEqual(index.search("widgets", 3)[0][0], "b")
        self.assertEqual(index.search("backs", 3)[0][0], "a")

    def test_idf_and_length(self):
        index = BM25([("a", "common rare"), ("b", "common other"), ("c", "common other extra")])
        self.assertGreater(index.search("rare", 3)[0][1], index.search("common", 3)[0][1])
        self.assertEqual([k for k, _ in index.search("common", 3)], ["a", "b", "c"])

    def test_saturation(self):
        index = BM25([("a", "heap"), ("b", "heap heap"), ("c", "heap heap heap")], b=0)
        scores = dict(index.search("heap", 3))
        self.assertGreater(scores["c"], scores["b"])
        self.assertLess(scores["c"] - scores["b"], scores["b"] - scores["a"])

    def test_id_and_no_evidence(self):
        index = BM25([("a", "TPX-REJ-05"), ("b", "TPX-REJ-08")])
        self.assertEqual([k for k, _ in index.search("Explain TPX-REJ-05", 3)], ["a"])
        for q in ["", "unknown", "TPX-REJ-99", "TPX-REJ-05s", "the of and"]:
            self.assertEqual(index.search(q, 3), [])
        self.assertEqual(BM25([]).search("java", 3), [])

    def test_acronym(self):
        index = BM25([("a", "Compare-And-Swap (CAS)")])
        self.assertEqual(index.search("What does CAS stand for?", 1)[0][0], "a")

    def test_coverage_and_exact_identifier(self):
        index = BM25([("guide", "alpha beta gamma TPX-QUE-04")])
        self.assertFalse(index.search("alpha beta delta epsilon", 3))
        self.assertTrue(index.search("alpha beta gamma delta epsilon", 3))
        self.assertTrue(index.search("Which parameter has internal code TPX-QUE-04?", 3))
