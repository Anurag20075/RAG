import unittest
from app.retrieval.fusion import rrf


class FusionTests(unittest.TestCase):
    def test_duplicate_votes_and_missing_results(self):
        results = rrf([["a", "a", "b"], ["b", "c"]])
        self.assertEqual([k for k, score in results], ["b", "a", "c"])
        self.assertAlmostEqual(results[0][1], 1/62 + 1/61)
        self.assertAlmostEqual(results[1][1], 1/61)

    def test_ties_and_empty(self):
        self.assertEqual(rrf([["b", "a"], ["a", "b"]]), rrf([["a", "b"], ["b", "a"]]))
        self.assertEqual(rrf([[], []]), [])
        with self.assertRaises(ValueError):
            rrf([], 0)
