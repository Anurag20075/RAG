from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import os

import httpx
from evaluation.providers import Providers

from evaluation.cache import Store
from evaluation.settings import Limits, Settings
from evaluation.quota import Quota, Stop, cooldown


def error(status, headers=None):
    exc = RuntimeError("private provider detail")
    exc.response = SimpleNamespace(status_code=status, headers=headers or {})
    return exc


class QuotaTests(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.addCleanup(self.store.db.close)
        self.cfg = Settings(mode="limited_live", allow_live=True, delay=0)
        self.now = 100000

    def sleep(self, delay):
        self.now += delay

    def quota(self, **changes):
        return Quota(replace(self.cfg, **changes), self.store, lambda: self.now, self.sleep)

    def test_retry_reservation_and_actual(self):
        q = self.quota()
        op = Mock(side_effect=[error(503), ("ok", 4, {})])
        self.assertEqual(q.call("groq", 25, op), "ok")
        self.assertEqual(q.usage["groq"]["requests"], 2)
        self.assertEqual(q.usage["groq"]["reserved_tokens"], 50)
        self.assertEqual(q.usage["groq"]["reported_tokens"], 4)
        self.assertEqual(q.usage["groq"]["retries"], 1)

    def test_retry_blocked_at_cap(self):
        op = Mock(side_effect=error(503))
        q = self.quota(gemini=Limits(1, 500, 4, 10))
        with self.assertRaisesRegex(Stop, "request budget"):
            q.call("gemini", 10, op)
        op.assert_called_once()

    def test_no_call_without_budget(self):
        op = Mock()
        for limits in (Limits(0, 100, 1, 1), Limits(1, 9, 1, 1), Limits(1, 10, 1, 0)):
            with self.assertRaises(Stop):
                self.quota(groq=limits).call("groq", 10, op)
        op.assert_not_called()

    def test_rate_limit_persists_across_runs(self):
        op = Mock(side_effect=error(429, {"Retry-After": "90"}))
        with self.assertRaisesRegex(Stop, "429"):
            self.quota().call("gemini", 10, op)
        with self.assertRaisesRegex(Stop, "cooldown"):
            self.quota().call("gemini", 10, op)
        op.assert_called_once()
        self.assertEqual(self.quota().available("gemini"), (9, 90))

    def test_header_units(self):
        self.assertAlmostEqual(cooldown({"X-RateLimit-Remaining-Tokens": "0",
                                         "X-RateLimit-Reset-Tokens": "1m2.5s"}, 0, False), 62.5)

    def test_no_sdk_retries_on_http_429(self):
        def reject(request, **kwargs):
            return httpx.Response(429, request=request, headers={"retry-after": "123"},
                                  json={"error": {"code": 429, "message": "limited"}})

        clients = Providers()
        self.addCleanup(clients.close)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test", "GROQ_API_KEY": "test"},
                        clear=True), patch.object(httpx.Client, "send", side_effect=reject) as send:
            for name, call in (("gemini", lambda: clients.embed("test")),
                               ("groq", lambda: clients.answer("rules", "test", 100))):
                send.reset_mock()
                with self.assertRaisesRegex(Stop, "429"):
                    self.quota().call(name, 50, call)
                self.assertEqual(send.call_count, 1)
                self.assertEqual(self.quota().available(name)[1], 123)

    def test_single_attempt_adapters_with_mock_http(self):
        def respond(request, **kwargs):
            if "groq" in request.url.host:
                data = {"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}
            else:
                data = {"embeddings": [{"values": [0.1] * 768}]}
            return httpx.Response(200, request=request, json=data)

        clients = Providers()
        self.addCleanup(clients.close)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test", "GROQ_API_KEY": "test"},
                        clear=True), patch.object(httpx.Client, "send", side_effect=respond) as send:
            self.assertEqual(len(clients.embed("question")[0]), 768)
            self.assertEqual(clients.answer("rules", "question", 256)[:2], ("ok", 7))
            self.assertEqual(send.call_count, 2)

    def test_delays_rpm_and_daily_caps(self):
        cfg = dict(gemini=Limits(10, 200, 2, 3), delay=15)
        q = self.quota(**cfg)
        op = Mock(return_value=("ok", None, {}))
        for _ in range(3):
            q.call("gemini", 1, op)
        self.assertEqual(self.now, 100060)
        with self.assertRaisesRegex(Stop, "daily"):
            self.quota(**cfg).call("gemini", 1, op)
        self.now += 86400
        self.quota(**cfg).call("gemini", 1, op)
        self.assertEqual(op.call_count, 4)
