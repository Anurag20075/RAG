import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from evaluate import calibrate, pdf_cases, retrieval, summarize


class EvaluationTests(unittest.TestCase):
    def test_guide_labels_and_splits(self):
        dataset = pdf_cases()
        cases = dataset["calibration"] + dataset["holdout"]
        self.assertEqual(len(cases), 60)
        self.assertEqual(len({q.casefold() for q, _, _ in cases}), 60)
        for split in dataset.values():
            self.assertEqual(len(split), 30)
            self.assertTrue(any(not labels for _, labels, _ in split))
            for _, labels, fact in split:
                self.assertEqual(bool(labels), bool(fact))
                for label in labels or []:
                    self.assertRegex(label, r"^[JR]\d+:\d+$")

    def test_guide_retrieval_distinguishes_documents_and_chunks(self):
        rows = [
            dict(expected_page=["J1:1", "J1:2"], neighbors=[("R1:1", .1), ("J1:2", .2)]),
            dict(expected_page=None, neighbors=[("J1:2", .4)]),
        ]
        scores = retrieval(rows, .3)
        self.assertEqual(scores["hit@3"], 1)
        self.assertEqual(scores["recall@3"], .5)
        self.assertEqual(scores["precision@3"], 1 / 3)
        self.assertEqual(scores["unsupported_rejection"], 1)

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
            env=dict(os.environ, EVAL_MODE="offline", EVAL_ALLOW_LIVE_API="false",
                     EVAL_STAGE="retrieval"),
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
