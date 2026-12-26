import sys
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def pdf(text="", encrypted=False):
    writer = PdfWriter()
    page = writer.add_blank_page(200, 200)
    if text:
        stream = DecodedStreamObject()
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
        stream.set_data(f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = stream
    if encrypted:
        writer.encrypt("test")
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class UploadTestCase(unittest.TestCase):
    def setUp(self):
        # Replace client factories before loading the application.
        modules = patch.dict(sys.modules, {
            "chroma": Mock(), "embedding_service": Mock(), "rag_service": Mock()
        })
        modules.start()
        self.addCleanup(modules.stop)
        for name in ("main", "pdf_service"):
            sys.modules.pop(name, None)
        import main
        import pdf_service
        self.api = main
        self.service = pdf_service
        self.service.get_collection().get.return_value = {"ids": [], "metadatas": []}
        self.service.embed_documents.return_value = [[0.0] * 768]
        self.service.get_collection().count.return_value = 1
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.uploads = self.root / "uploads"
        main.UPLOAD_DIR = self.uploads
        self.client = TestClient(main.app)
        self.addCleanup(self.client.close)

    def upload(self, data, name="notes.pdf"):
        return self.client.post("/upload", files={"file": (name, data, "application/pdf")})

    def assert_rejected(self):
        self.service.embed_documents.assert_not_called()
        self.service.get_collection().add.assert_not_called()
        self.assertEqual(list(self.uploads.glob("*")), [])


class SecurityTests(UploadTestCase):
    def test_safe_unique_paths(self):
        existing = self.root / "notes.pdf"
        existing.write_bytes(b"original")
        names = ["../notes.pdf", r"..\notes.pdf", str(existing), "notes.pdf", "notes.pdf"]
        paths = set()
        for name in names:
            response = self.upload(pdf("Hello"), name)
            self.assertEqual(response.status_code, 200, response.text)
            path = Path(response.json()["filename"])
            self.assertEqual(path.resolve().parent, self.uploads.resolve())
            self.assertTrue(path.is_file())
            paths.add(path)
        self.assertEqual(len(paths), len(names))
        self.assertEqual(existing.read_bytes(), b"original")

    def test_invalid_documents(self):
        self.assertEqual(self.upload(pdf(), "notes.txt").status_code, 400)
        for data in (b"", b"invalid", b"%PDF-1.7\nbroken", pdf(), pdf(encrypted=True)):
            with self.subTest(size=len(data)):
                self.assertEqual(self.upload(data).status_code, 422)
        self.assert_rejected()

    def test_limits_before_embedding(self):
        data = pdf("Hello")
        for module, setting, limit in (
            (self.api, "MAX_UPLOAD_BYTES", len(data) - 1),
            (self.service, "MAX_PDF_PAGES", 0),
            (self.service, "MAX_PDF_CHARACTERS", 4),
            (self.service, "MAX_PDF_CHUNKS", 0),
        ):
            with self.subTest(setting=setting), patch.object(module, setting, limit):
                self.assertEqual(self.upload(data).status_code, 413)
        self.assert_rejected()

    def test_exact_size_allowed(self):
        data = pdf("Hello")
        with patch.object(self.api, "MAX_UPLOAD_BYTES", len(data)):
            self.assertEqual(self.upload(data).status_code, 200)
        self.service.embed_documents.assert_called_once_with(["Hello"])

    def test_question_validation(self):
        for question in ("", " \t\n", "a" * 2001):
            response = self.client.post("/ask", json={"question": question})
            self.assertEqual(response.status_code, 422)
        self.api.ask_question.assert_not_called()
        self.api.ask_question.return_value = {"question": "Hi", "answer": "Hello", "sources": []}
        response = self.client.post("/ask", json={"question": "  Hi "})
        self.assertEqual(response.status_code, 200)
        self.api.ask_question.assert_called_once_with("Hi")

    def test_count_failure_preserves_indexed_source(self):
        self.service.get_collection().count.side_effect = RuntimeError("private details")
        response = self.upload(pdf("Hello"))
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private details", response.text)
        metadata = self.service.get_collection().add.call_args.kwargs["metadatas"][0]
        self.assertTrue(Path(metadata["source"]).is_file())

    def test_private_errors(self):
        self.api.ask_question.side_effect = RuntimeError("private details")
        self.service.embed_documents.side_effect = RuntimeError("private details")
        for response in (self.client.post("/ask", json={"question": "Hi"}), self.upload(pdf("Hello"))):
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("private details", response.text)
