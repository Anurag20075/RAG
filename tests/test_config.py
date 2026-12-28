import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from app.core import config


class ConfigurationTests(unittest.TestCase):
    def test_numeric_settings(self):
        for invalid in ("0", "-1", "invalid"):
            with patch.dict(os.environ, {"TEST_LIMIT": invalid}):
                with self.assertRaisesRegex(ValueError, "TEST_LIMIT"):
                    config.positive_int("TEST_LIMIT", 1)

    def test_single_initialization(self):
        factory = Mock(return_value=object())
        get = config.lazy_resource(factory)
        factory.assert_not_called()
        with ThreadPoolExecutor(4) as pool:
            resources = list(pool.map(lambda _: get(), range(12)))
        factory.assert_called_once_with()
        self.assertTrue(all(resource is resources[0] for resource in resources))

    def test_import_from_another_directory(self):
        with TemporaryDirectory() as directory:
            env = dict(os.environ, PYTHONPATH=str(config.ROOT),
                       CHROMA_DB_PATH=str(Path(directory) / "unused-db"),
                       UPLOAD_DIR="relative-uploads", MAX_PDF_PAGES="17")
            subprocess.run([sys.executable, "-B", "-c", """
from unittest.mock import patch
with patch("dotenv.load_dotenv"), patch("google.genai.Client") as gemini, patch("groq.Groq") as groq:
    import main
    from app.api import documents
    from app.core import config
    from app.services import pdf_service
    assert config.ROOT == config.Path(main.__file__).resolve().parent
    assert documents.UPLOAD_DIR == config.ROOT / "relative-uploads"
    assert pdf_service.MAX_PDF_PAGES == 17
    assert not config.CHROMA_DB_PATH.exists()
    assert config.source_name(documents.UPLOAD_DIR / "a.pdf") == str(config.Path("uploads/a.pdf"))
    gemini.assert_not_called()
    groq.assert_not_called()
"""], cwd=directory, env=env, check=True)
