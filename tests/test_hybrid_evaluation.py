from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluate import run
from evaluation.cache import Store, vector_key
from evaluation.comparison import compare
from evaluation.metrics import ranking_metrics
from evaluation.runner import fixtures
from evaluation.settings import Settings


class ComparisonTests(unittest.TestCase):
    def test_reciprocal_rank_and_rejection(self):
        rows = [
            {"expected_page": ["J1:1"], "sources": ["R1:1", "J1:1"]},
            {"expected_page": ["J1:2"], "sources": []},
            {"expected_page": None, "sources": []},
        ]
        metrics = ranking_metrics(rows)
        self.assertEqual(metrics["mrr@3"], .25)
        self.assertEqual(metrics["unsupported_rejection"], 1)
        self.assertEqual(metrics["hit@3"], .5)

    def test_no_live_entry(self):
        with self.assertRaises(PermissionError):
            run(live=True, comparison=True)
        with self.assertRaises(ValueError):
            compare(Settings(mode="full_live", allow_live=True))

    def test_missing_cache_creates_nothing(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "absent.sqlite3"
            result = compare(Settings(mode="cached"), path=path)
            self.assertEqual(result["paired"], 0)
            self.assertFalse(path.exists())

    def test_bm25_without_vectors(self):
        with patch("evaluation.comparison.cached_vectors") as lookup:
            result = compare(Settings(mode="cached"), methods=("bm25",))
            self.assertEqual(result["paired"], 5)
            lookup.assert_not_called()

    def test_cached_pairing_and_immutable_storage(self):
        data, texts, _ = fixtures(False)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"
            db = Store(path)
            for n, text in enumerate(texts.values()):
                db.put(vector_key("document", text), [float(i == n) for i in range(768)])
            query = data["holdout"][0][0]
            db.put(vector_key("query", query), [float(i == 1) for i in range(768)])
            db.db.close()
            before = path.read_bytes()
            with patch("evaluation.runner.Providers") as providers:
                result = compare(Settings(mode="cached"), split="both", path=path)
                providers.assert_not_called()
            self.assertEqual(result["paired"], 1)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["calibration"], [])
            self.assertEqual(len(result["holdout"]), 3)
            self.assertEqual(result["holdout"][0]["sources"], [2])
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(folder).iterdir()), [path])
