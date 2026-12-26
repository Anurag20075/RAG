from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.cache import Store, vector_key
from evaluation.runner import evaluate
from evaluation.settings import Settings, Limits
from test_evaluation_quota import error


class ResumeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "db"
        self.cfg = Settings(mode="limited_live", allow_live=True, delay=0, questions=2,
                            gemini=Limits(10, 10000, 50, 50))
        mock = patch("evaluation.runner.Providers")
        self.provider = mock.start().return_value
        self.addCleanup(mock.stop)
        self.vector = [1.0] + [0.0] * 767
        self.ok = (self.vector, None, {})
        self.provider.embed.return_value = self.ok
        self.provider.answer.return_value = ("14 days", 22, {})

    def run_eval(self, **settings):
        return evaluate(replace(self.cfg, **settings), path=self.path)

    def test_missing_cached_never_calls_provider(self):
        result = self.run_eval(mode="cached")
        self.assertEqual(result["status"], "partial")
        self.provider.embed.assert_not_called()
        self.provider.answer.assert_not_called()

    def test_cache_survives_without_checkpoints(self):
        first = self.run_eval(resume=False)
        self.assertEqual(first["status"], "complete", first)
        self.assertEqual(self.provider.embed.call_count, 10)
        self.provider.embed.reset_mock()
        second = self.run_eval(mode="cached", resume=False)
        self.assertEqual(second["summary"]["holdout"]["retrieved"], 2)
        self.assertEqual(second["live_cost_estimate"]["query_hits"], 2)
        self.provider.embed.assert_not_called()
        self.provider.answer.assert_not_called()

    def test_mid_document_resume(self):
        result = self.run_eval(gemini=Limits(3, 10000, 50, 50))
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["usage"]["gemini"]["requests"], 3)
        preview = evaluate(self.cfg, path=self.path, dry_run=True)
        self.assertEqual(preview["live_cost_estimate"]["gemini"]["estimated_requests"], 7)
        resumed = self.run_eval()
        self.assertEqual(resumed["status"], "complete", resumed)
        self.assertEqual(resumed["usage"]["gemini"]["requests"], 7)

    def test_distinct_splits_and_cached_origins(self):
        self.run_eval(questions=1)
        report = evaluate(replace(self.cfg, questions=2), split="both", path=self.path)
        self.assertEqual(report["calibration"][0]["retrieval_origin"], "live")
        self.assertEqual(report["holdout"][0]["retrieval_origin"], "checkpoint")
        self.assertIsNone(report["candidate_cutoff"])

    def test_retrieval_then_answers_and_resume(self):
        result = self.run_eval()
        self.assertEqual(result["status"], "complete")
        self.provider.answer.assert_not_called()
        partial = self.run_eval(stage="answers", groq=Limits(1, 5000, 10, 5))
        self.assertEqual(partial["status"], "partial")
        self.assertEqual(partial["summary"]["holdout"]["answers_scored"], 1)
        resumed = self.run_eval(stage="answers")
        self.assertEqual(resumed["usage"]["gemini"]["requests"], 0)
        self.assertEqual(resumed["usage"]["groq"]["requests"], 1)
        self.assertEqual(resumed["reused_answers"], 1)
        self.assertEqual(self.provider.answer.call_count, 2)

    def test_rate_limit_retains_retrieval(self):
        self.provider.answer.side_effect = error(429)
        result = self.run_eval(stage="answers")
        self.assertEqual(result["status"], "partial")
        self.assertIn("429", result["reason"])
        self.assertNotIn("private provider detail", str(result))
        self.assertEqual(result["summary"]["holdout"]["retrieved"], 1)
        self.assertEqual(self.run_eval(questions=1)["resumed_retrievals"], 1)
        self.provider.answer.assert_called_once()

    def test_malformed_cache_vector_is_ignored(self):
        db = Store(self.path)
        db.put(vector_key("query", "How many days are Juniper archive backup snapshots kept?"), [1])
        db.db.close()
        self.assertEqual(self.run_eval()["live_cost_estimate"]["query_hits"], 0)

    def test_production_vector_reuse(self):
        def reuse(wanted):
            return {vector_key("document", text): self.vector for text in wanted.values()}

        with patch("evaluation.runner.existing_vectors", side_effect=reuse):
            result = self.run_eval()
        self.assertEqual(result["usage"]["gemini"]["requests"], 2)
