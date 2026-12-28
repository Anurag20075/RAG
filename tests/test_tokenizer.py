import unittest

from app.retrieval.tokenizer import tokenize, query_terms


class TokenTests(unittest.TestCase):
    def test_technical_forms(self):
        tokens = tokenize("TPX-REJ-05 ConcurrentHashMap java.util.concurrent count++ C++ C# O(log n)")
        for term in ("tpx-rej-05", "tpx", "rej", "05", "concurrenthashmap", "hash", "map",
                     "java.util.concurrent", "util", "count++", "count", "c++", "c#", "o(log n)"):
            self.assertIn(term, tokens)

    def test_normalization_and_repetition(self):
        self.assertEqual(tokenize("ＣＡＳ, CAS!"), ["cas", "cas"])
        self.assertEqual(query_terms("what is the"), set())
        self.assertEqual(tokenize(""), [])
