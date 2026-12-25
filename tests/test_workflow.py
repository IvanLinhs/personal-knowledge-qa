import os
import tempfile
import unittest
from zipfile import ZipFile
from io import BytesIO
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.main import app


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {"DATABASE_URL": "", "KB_EMBED_MODEL": "",
                                     "KB_PATH": str(Path(tmp.name) / "notes.db")})
        env.start()
        self.addCleanup(env.stop)
        client = TestClient(app)
        self.client = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.lib = self.library("Blender")
        self.note = "# 展台模型\n## 交付记录\n展台模型最终交付目录为 delivery/v1。"

    def library(self, name):
        return self.client.post("/libraries", json={"name": name}).json()["id"]

    def upload(self, note=None, name="booth.md"):
        return self.client.post(f"/libraries/{self.lib}/documents",
                                files={"file": (name, self.note if note is None else note)})

    def ask(self, lib=None, question="展台模型最终交付目录是什么？"):
        return self.client.post(f"/libraries/{lib or self.lib}/questions", json={"question": question})

    def test_import_and_resolve_citation(self):
        self.assertEqual(self.upload().status_code, 200)
        result = self.ask().json()
        self.assertIn("delivery/v1", result["answer"])
        ref = result["sources"][0]
        self.assertEqual(ref["heading"], "展台模型 / 交付记录")
        saved = self.client.get(f"/libraries/{self.lib}/sources/{ref['id']}").json()
        self.assertEqual(saved, ref)

    def test_isolation(self):
        self.upload()
        ref = self.ask().json()["sources"][0]["id"]
        other = self.library("摄影")
        self.assertEqual(self.ask(other).json()["sources"], [])
        self.assertEqual(self.client.get(f"/libraries/{other}/sources/{ref}").status_code, 404)

    def test_update_and_duplicate(self):
        first = self.upload().json()
        ref = self.ask().json()["sources"][0]
        again = self.upload().json()
        self.assertTrue(again["reused"])
        self.assertEqual(again["version"], first["version"])
        self.upload(self.note.replace("v1", "final"))
        self.assertIn("delivery/final", self.ask().json()["answer"])
        self.assertIn("delivery/v1", self.client.get(f"/libraries/{self.lib}/sources/{ref['id']}").json()["body"])
        self.assertEqual(len(self.client.get(f"/libraries/{self.lib}/documents").json()), 1)

    def test_invalid_replacement_preserves_document(self):
        self.upload()
        for invalid, status in [(b"\xff", 422), ("# 空标题", 422), (b"x"*1048577, 413)]:
            self.assertEqual(self.upload(invalid).status_code, status)
        self.assertEqual(self.upload(name="test.pdf").status_code, 415)
        self.assertIn("delivery/v1", self.ask().json()["answer"])

    def test_pdf_location_and_failed_update(self):
        writer = PdfWriter()
        writer.add_blank_page(300, 300)
        blank = BytesIO()
        writer.write(blank)
        page = writer.add_blank_page(300, 300)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 20 50 Td (Blender export booth.glb) Tj ET")
        page[NameObject("/Contents")] = stream
        pdf = BytesIO()
        writer.write(pdf)
        self.assertEqual(self.upload(pdf.getvalue(), "guide.pdf").status_code, 200)
        self.assertEqual(self.upload(blank.getvalue(), "guide.pdf").status_code, 422)
        result = self.ask(question="Blender export").json()
        self.assertEqual(result["sources"][0]["heading"], "第 2 页")
        self.assertIn("booth.glb", result["answer"])

    def test_html_and_offline_html_zip_import(self):
        html = b"""<html><head><style>ignore</style></head><body>
        <nav>Navigation should not be searchable</nav><h1>Blender Manual</h1>
        <h2>Export</h2><p>Export selected objects to booth.glb.</p>
        <script>secret_should_not_be_found</script></body></html>"""
        self.assertEqual(self.upload(html, "manual.html").status_code, 200)
        result = self.ask(question="How do I export selected objects?").json()
        self.assertIn("booth.glb", result["answer"])
        self.assertEqual(result["sources"][0]["heading"], "Blender Manual / Export")
        self.assertEqual(self.ask(question="Navigation should not be searchable").json()["sources"], [])
        bundle = BytesIO()
        with ZipFile(bundle, "w") as archive:
            archive.writestr("manual/index.html", html)
            archive.writestr("manual/empty.txt", "ignored")
        self.assertEqual(self.upload(bundle.getvalue(), "blender-manual.zip").status_code, 200)
        result = self.ask(question="How do I export selected objects?").json()
        self.assertTrue(result["sources"][0]["heading"].startswith("manual/index.html /"))

    def test_delete_all_versions_within_library(self):
        doc = self.upload().json()["id"]
        ref = self.ask().json()["sources"][0]["id"]
        self.upload(self.note + "更新")
        other = self.library("Other")
        self.assertEqual(self.client.delete(f"/libraries/{other}/documents/{doc}").status_code, 404)
        self.assertTrue(self.ask().json()["sources"])
        self.assertEqual(self.client.delete(f"/libraries/{self.lib}/documents/{doc}").status_code, 200)
        self.assertEqual(self.ask().json()["sources"], [])
        self.assertEqual(self.client.get(f"/libraries/{self.lib}/sources/{ref}").status_code, 404)

    def test_no_evidence(self):
        self.upload()
        self.assertEqual(self.ask(question="富士镜头焦距").json()["sources"], [])

    def test_model_service_failure_and_recovery(self):
        import requests
        with patch.dict(os.environ, {"KB_EMBED_MODEL": "example"}), patch(
                "backend.engine.requests.post") as post:
            post.return_value.json.return_value = {"embeddings": [[1, 0]]}
            self.assertEqual(self.upload().status_code, 200)
            post.side_effect = requests.ConnectionError()
            self.assertEqual(self.upload(self.note+"修改").status_code, 503)
            self.assertEqual(self.ask().status_code, 503)
            post.side_effect = None
            post.return_value.json.side_effect = [{"embeddings": [[1, 0]]},
                {"response": '{"answer":"delivery/v1","sources":[1]}'}]
            self.assertEqual(self.ask().json()["sources"][0]["body"], self.note.splitlines()[-1])

    def test_invalid_generated_citation(self):
        with patch.dict(os.environ, {"KB_EMBED_MODEL": "example"}), patch(
                "backend.engine.requests.post") as post:
            post.return_value.json.side_effect = [{"embeddings": [[1, 0]]}, {"embeddings": [[1, 0]]},
                {"response": '{"answer":"答复","sources":[9]}'}]
            self.upload()
            self.assertEqual(self.ask().status_code, 502)
