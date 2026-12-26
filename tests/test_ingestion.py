from hashlib import sha256
from io import BytesIO
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from fastapi.testclient import TestClient

from pypdf import PdfWriter, PdfReader

from test_security import UploadTestCase, pdf


def multipage():
    writer = PdfWriter()
    for text in ("First", "", "Last"):
        writer.add_page(PdfReader(BytesIO(pdf(text))).pages[0])
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


class IngestionTests(UploadTestCase):
    def setUp(self):
        super().setUp()
        self.db = self.service.get_collection()
        self.rows = {"legacy": {"source": "old.pdf"}}
        self.db.get.side_effect = self.lookup
        self.db.add.side_effect = self.insert
        self.db.count.side_effect = lambda: len(self.rows)
        self.service.embed_documents.side_effect = lambda texts: [[0.0] * 768 for _ in texts]

    def lookup(self, include, ids=None, limit=None, offset=0):
        if ids is None:
            return {"metadatas": list(self.rows.values())[offset:offset + limit]}
        found = [key for key in ids if key in self.rows]
        return {"ids": found, "metadatas": [self.rows[key] for key in found]}

    def insert(self, ids, documents, embeddings, metadatas):
        self.assertEqual(len(ids), len(embeddings))
        self.assertFalse(self.rows.keys() & set(ids))
        self.rows.update(zip(ids, metadatas))

    def test_boundaries(self):
        chunk = self.service.chunk_text
        for size, expected in [(0, 0), (451, 1), (500, 1), (501, 2), (950, 2), (1000, 3)]:
            self.assertEqual(len(chunk("x" * size)), expected)
        self.assertEqual(chunk("abcdef", 4, 2), ["abcd", "cdef"])
        for args in [(0, 0), (-1, 0), (4, -1), (4, 4), (4, 5)]:
            with self.assertRaises(ValueError):
                chunk("abc", *args)

    def test_duplicate_and_versions(self):
        data = pdf("A")
        first = self.upload(data).json()
        self.assertEqual(first["document_id"], sha256(data).hexdigest())
        for name in ("notes.pdf", "renamed.pdf"):
            duplicate = self.upload(data, name).json()
            self.assertTrue(duplicate["duplicate"])
            self.assertEqual(duplicate["filename"], first["filename"])
            self.assertEqual(duplicate["chunks_created"], 0)
        self.service.embed_documents.assert_called_once_with(["A"])
        self.db.add.assert_called_once()
        second = self.upload(pdf("B")).json()
        self.assertNotEqual(first["document_id"], second["document_id"])
        self.assertEqual(Path(first["filename"]).read_bytes(), data)
        self.assertEqual(len(list(self.uploads.iterdir())), 2)
        self.assertIn("legacy", self.rows)

    def test_page_numbers_and_partial_retry(self):
        data = multipage()
        first = self.upload(data).json()
        self.assertEqual(first["total_chunks_in_db"], 3)
        self.assertEqual(first["documents_in_db"], 3)
        self.assertEqual(first["total_documents_in_db"], 2)
        added = self.db.add.call_args.kwargs
        self.assertEqual([m["page_number"] for m in added["metadatas"]], [1, 3])
        key = added["ids"][1]
        del self.rows[key]
        retry = self.upload(data).json()
        self.assertEqual(retry["chunks_created"], 1)
        self.assertEqual(self.rows[key]["source"], first["filename"])
        self.service.embed_documents.assert_called_with(["Last"])
        self.assertEqual(len(list(self.uploads.iterdir())), 1)

    def test_embedding_failure(self):
        self.service.embed_documents.side_effect = RuntimeError()
        self.assertEqual(self.upload(pdf("A")).status_code, 500)
        self.db.add.assert_not_called()
        self.assertEqual(list(self.uploads.iterdir()), [])

    def test_partial_write_rollback_and_retry(self):
        self.service.WRITE_BATCH_SIZE = 1

        def fail(ids, metadatas, **kwargs):
            self.rows[ids[0]] = metadatas[0]
            if self.db.add.call_count == 2:
                raise RuntimeError()

        def rollback(where):
            for key, row in list(self.rows.items()):
                if row.get("ingestion_attempt") == where["ingestion_attempt"]:
                    del self.rows[key]

        self.db.add.side_effect = fail
        self.db.delete.side_effect = rollback
        data = multipage()
        self.assertEqual(self.upload(data).status_code, 500)
        self.assertEqual(self.db.add.call_count, 2)
        self.assertEqual(list(self.rows), ["legacy"])
        self.assertEqual(list(self.uploads.iterdir()), [])
        self.db.add.side_effect = self.insert
        self.assertEqual(self.upload(data).json()["chunks_created"], 2)

    def test_embedding_count_mismatch(self):
        self.service.embed_documents.side_effect = lambda texts: [[1.0] * 768]
        self.assertEqual(self.upload(multipage()).status_code, 500)
        self.db.add.assert_not_called()

    def test_busy_upload_capacity(self):
        with self.api._upload_slots, self.api._upload_slots:
            self.assertEqual(self.upload(pdf("A")).status_code, 503)
            self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.upload(pdf("A")).status_code, 200)

    def test_question_during_upload(self):
        started, release = Event(), Event()

        def slow_embedding(texts):
            started.set()
            if not release.wait(5):
                raise TimeoutError()
            return [[1.0] * 768]

        self.service.embed_documents.side_effect = slow_embedding
        self.api.ask_question.return_value = {"question": "Hi", "answer": "Hello", "sources": []}
        # Use one running event loop for both requests.
        with TestClient(self.api.app) as client, ThreadPoolExecutor(1) as pool:
            upload = pool.submit(client.post, "/upload", files={"file": ("a.pdf", pdf("A"))})
            try:
                self.assertTrue(started.wait(3))
                self.assertEqual(client.post("/ask", json={"question": "Hi"}).status_code, 200)
            finally:
                release.set()
            self.assertEqual(upload.result().status_code, 200)

    def test_uncertain_rollback_preserves_source(self):
        self.db.add.side_effect = RuntimeError()
        self.db.delete.side_effect = RuntimeError()
        self.assertEqual(self.upload(pdf("A")).status_code, 500)
        self.assertEqual(len(list(self.uploads.iterdir())), 1)
