import os
from importlib import import_module
import sys
import unittest
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import httpx


class ProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modules = patch.dict(sys.modules)
        modules.start()
        cls.addClassCleanup(modules.stop)
        for name in ("app.services.embedding_service", "app.services.llm_service"):
            sys.modules.pop(name, None)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test", "GROQ_API_KEY": "test"},
                        clear=True), patch("dotenv.load_dotenv"):
            embedding_service = import_module("app.services.embedding_service")
            llm_service = import_module("app.services.llm_service")
            cls.addClassCleanup(embedding_service.get_client().close)
            cls.addClassCleanup(llm_service.get_client().close)
        cls.emb = embedding_service
        cls.llm = llm_service

    def test_order_and_concurrency(self):
        barrier = Barrier(4, timeout=3)

        def embed(text):
            barrier.wait()
            return [float(text)] * 768

        with patch.object(self.emb, "get_embedding", side_effect=embed):
            vectors = self.emb.embed_documents(list("01234567"))
        self.assertEqual([v[0] for v in vectors], list(range(8)))

    def test_system_and_user_messages(self):
        with patch.object(self.llm.get_client().chat.completions, "create") as create:
            create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content="ok"))]
            self.llm.generate_answer("evidence", system_prompt="trusted rules")
            self.assertEqual(create.call_args.kwargs["messages"], [
                {"role": "system", "content": "trusted rules"},
                {"role": "user", "content": "evidence"},
            ])

    def test_invalid_vectors(self):
        for values in ([], [[1.0]], [[0.0] * 768] * 2, [[float("nan")] * 768]):
            response = SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in values])
            with patch.object(type(self.emb.get_client().models), "embed_content", return_value=response):
                with self.assertRaises(ValueError):
                    self.emb.get_embedding("question")

    @staticmethod
    def error(request, **kwargs):
        return httpx.Response(503, request=request, json={
            "error": {"code": 503, "message": "unavailable", "status": "UNAVAILABLE"}
        })

    @patch("time.sleep")
    def test_retry_limits(self, sleep):
        for call in (self.emb.get_embedding, self.llm.generate_answer):
            with self.subTest(provider=call.__module__), patch.object(
                httpx.Client, "send", side_effect=self.error
            ) as send:
                with self.assertRaises(Exception):
                    call("question")
                self.assertEqual(send.call_count, 3)
                self.assertEqual(send.call_args.args[0].extensions["timeout"]["read"], 30)

    def test_permanent_errors(self):
        def reject(request, **kwargs):
            return httpx.Response(400, request=request,
                                  json={"error": {"code": 400, "message": "invalid"}})

        for call in (self.emb.get_embedding, self.llm.generate_answer):
            with patch.object(httpx.Client, "send", side_effect=reject) as send:
                with self.assertRaises(Exception):
                    call("question")
                self.assertEqual(send.call_count, 1)
