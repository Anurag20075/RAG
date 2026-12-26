import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import evaluate
from evaluation.runner import evaluate as benchmark
from evaluation.settings import Settings


class ModeTests(unittest.TestCase):
    def test_example_defaults(self):
        lines = Path(".env.example").read_text().splitlines()
        with patch.dict(os.environ, dict(line.split("=", 1) for line in lines if "=" in line),
                        clear=True):
            self.assertEqual(Settings.load(), Settings())

    def test_live_requires_all_gates(self):
        with patch("evaluate.evaluate") as run:
            for mode, allow, confirm in (("offline", "true", True), ("cached", "true", True),
                                         ("limited_live", "false", True), ("full_live", "true", False)):
                with patch.dict(os.environ, EVAL_MODE=mode, EVAL_ALLOW_LIVE_API=allow):
                    with self.assertRaises(PermissionError):
                        evaluate.run(confirm)
            run.assert_not_called()

    def test_dry_run_no_network_or_files(self):
        with TemporaryDirectory() as folder, patch("evaluation.runner.Providers") as clients:
            path = Path(folder) / "state.sqlite3"
            report = benchmark(Settings(mode="full_live", allow_live=True, stage="answers"),
                               dry_run=True, path=path)
            self.assertFalse(path.exists())
            self.assertEqual(report["live_cost_estimate"]["gemini"]["estimated_requests"], 13)
            self.assertEqual(report["live_cost_estimate"]["groq"]["estimated_requests"], 5)
            self.assertTrue(report["live_cost_estimate"]["gemini"]["exceeds_budget"])
            clients.return_value.embed.assert_not_called()
            clients.return_value.answer.assert_not_called()

    def test_incomplete_metrics(self):
        self.assertIsNone(evaluate.calibrate([], .45))
        self.assertIsNone(evaluate.retrieval([], .45)["recall@3"])
        self.assertIsNone(evaluate.summarize([])["false_fallback_rate"])
