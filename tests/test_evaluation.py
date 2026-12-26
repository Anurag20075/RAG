import json
from pathlib import Path
import subprocess
import sys
import unittest

from evaluate import calibrate, retrieval, summarize


class EvaluationTests(unittest.TestCase):
    def test_rank_three_and_cutoff(self):
        rows = [
            dict(expected_page=3, neighbors=[(1, .2), (2, .3), (3, .4)]),
            dict(expected_page=None, neighbors=[(1, .5)]),
        ]
        self.assertEqual(retrieval(rows, .39)["recall@3"], 0)
        self.assertEqual(retrieval(rows, .4)["precision@3"], 1 / 3)
        self.assertEqual(retrieval(rows, .5)["unsupported_rejection"], 0)
        self.assertEqual(calibrate(rows, .2), .4)
        self.assertEqual(calibrate(rows, .45), .45)

    def test_fallback_is_not_a_supported_answer(self):
        rows = [
            dict(expected_page=1, sources=[], fallback=True, supported_fact=False, ms=1),
            dict(expected_page=None, sources=[], fallback=True, ms=3),
        ]
        scores = summarize(rows)
        self.assertEqual(scores["false_fallback_rate"], 1)
        self.assertEqual(scores["unsupported_fallback_rate"], 1)
        self.assertEqual(scores["supported_fact_rate"], 0)
        self.assertEqual(scores["mean_question_ms"], 2)

    def test_offline_pipeline(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-B", str(root / "evaluate.py"), "--details"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["mode"], "offline simulation")
        training = {row["question"] for row in report["calibration"]}
        self.assertTrue(training.isdisjoint(row["question"] for row in report["holdout"]))
        for row in report["holdout"]:
            self.assertEqual(len(row["neighbors"]), 3)
            self.assertEqual(row["sources"], [
                page for page, distance in row["neighbors"] if distance <= report["current_cutoff"]
            ])
            self.assertEqual(row["fallback"], not row["sources"])
