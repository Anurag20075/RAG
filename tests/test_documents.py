import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from fastapi.testclient import TestClient

from app.services import document_service
import main
from app.api import documents
from app.services import rag_service
from app.retrieval.index import snapshot


class DocumentTests(unittest.TestCase):
    def setUp(self):
        client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        db = self.db = client.create_collection("test-" + uuid4().hex, embedding_function=None)
        self.addCleanup(client.delete_collection, db.name)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "a.pdf"
        self.path.write_bytes(b"temporary PDF")
        self.key = sha256(self.path.read_bytes()).hexdigest()
        meta = dict(source="uploads/a.pdf", document_id=self.key, page_number=2)
        db.add(ids=["a1", "a2", "b", "old"], embeddings=[[.1, .1], [.2, .1], [0., .1], [.1, .2]],
               documents=["coffee first", "coffee second", "coffee third", "coffee legacy"],
               metadatas=[meta, meta, dict(source="uploads/b.pdf", document_id="b"),
                          dict(source="uploads/old.pdf")])
        self.enterContext(patch.object(document_service, "UPLOAD_DIR", self.path.parent))
        self.enterContext(patch.object(documents, "get_collection", return_value=db))
        self.enterContext(patch.object(rag_service, "get_collection", return_value=db))
        self.embed = self.enterContext(patch.object(rag_service, "embed_query", return_value=[0., .1]))
        self.answer = self.enterContext(patch.object(rag_service, "generate_answer", return_value="ok"))
        self.enterContext(patch.object(rag_service, "RERANK_ENABLED", False))
        self.api = self.enterContext(TestClient(main.app))

    def test_list_and_details(self):
        docs = self.api.get("/documents").json()
        self.assertEqual(len(docs), 3)
        info = self.api.get("/documents/" + self.key).json()
        self.assertIn(info, docs)
        self.assertEqual(info, dict(document_id=self.key, filename="a.pdf",
                                    indexed_pages=[2], chunk_count=2))
        self.assertEqual(self.api.get("/documents/missing").status_code, 404)

    def test_selected_before_ranking(self):
        for mode in ("dense", "bm25", "hybrid"):
            with self.subTest(mode=mode), patch.object(rag_service, "RETRIEVAL_MODE", mode):
                response = self.api.post("/ask", json={"question": "coffee", "document_ids": [self.key]})
                self.assertEqual(response.status_code, 200)
                self.assertEqual([s["document_id"] for s in response.json()["sources"]], [self.key]*2)
                self.assertNotIn("third", self.answer.call_args.args[0])

    def test_multiple_and_legacy(self):
        legacy = next(d["document_id"] for d in self.api.get("/documents").json()
                      if d["filename"] == "old.pdf")
        query = dict(question="coffee", document_ids=[legacy, "b", "b"])
        with patch.object(rag_service, "RETRIEVAL_MODE", "hybrid"):
            sources = self.api.post("/ask", json=query).json()["sources"]
        self.assertCountEqual([s["source"] for s in sources], ["uploads/old.pdf", "uploads/b.pdf"])
        self.assertEqual(self.api.delete("/documents/" + legacy).json()["file_status"], "retained")
        self.assertEqual(self.db.count(), 3)

    def test_invalid_selection_never_broadens(self):
        for ids, status in [([], 422), ([" "], 422), ([self.key, "missing"], 404)]:
            response = self.api.post("/ask", json=dict(question="coffee", document_ids=ids))
            self.assertEqual(response.status_code, status)
        self.embed.assert_not_called()
        self.answer.assert_not_called()

    def test_delete_updates_snapshot(self):
        self.assertIn("a1", snapshot(self.db).rows)
        url = "/documents/" + self.key
        self.assertEqual(self.api.delete(url).json(),
                         dict(document_id=self.key, chunks_deleted=2, file_status="deleted"))
        self.assertFalse(self.path.exists())
        self.assertEqual(set(snapshot(self.db).rows), {"old", "b"})
        self.assertEqual(self.api.delete(url).status_code, 404)

    def test_failed_delete_keeps_pdf(self):
        with patch.object(self.db, "delete", return_value=None):
            self.assertEqual(self.api.delete("/documents/" + self.key).status_code, 500)
        self.assertTrue(self.path.exists())

    def test_changed_file_kept(self):
        self.path.write_bytes(b"new owner")
        self.assertEqual(self.api.delete("/documents/" + self.key).json()["file_status"], "retained")
        self.assertTrue(self.path.exists())

    def test_shared_file_kept(self):
        self.db.update(ids=["b"], metadatas=[dict(source="uploads/a.pdf")])
        self.assertEqual(self.api.delete("/documents/" + self.key).json()["file_status"], "retained")
        self.assertTrue(self.path.exists())

    def test_cleanup_error_reported_after_index_removal(self):
        with patch.object(Path, "unlink", side_effect=PermissionError):
            result = self.api.delete("/documents/" + self.key)
        self.assertEqual(result.json()["file_status"], "cleanup_failed")
        self.assertTrue(self.path.exists())
        self.assertEqual(self.db.count(), 2)

    def test_reranker_only_sees_selected_chunks(self):
        with patch.object(rag_service, "RERANK_ENABLED", True), patch.object(
                rag_service, "rerank", side_effect=lambda q, hits: hits) as rank:
            self.api.post("/ask", json=dict(question="coffee", document_ids=[self.key]))
        self.assertCountEqual([hit.key for hit in rank.call_args.args[1]], ["a1", "a2"])

    def test_unsafe_source_kept(self):
        self.db.update(ids=["a1", "a2"], metadatas=[dict(source="uploads/../a.pdf")]*2)
        self.assertEqual(self.api.delete("/documents/" + self.key).json()["file_status"], "retained")
        self.assertTrue(self.path.exists())
