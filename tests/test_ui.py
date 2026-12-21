import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import uvicorn
from streamlit.testing.v1 import AppTest
from backend.main import app


class PageTests(unittest.TestCase):
    def test_load_sample_and_ask_from_page(self):
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            config = {"KB_PATH": str(Path(tmp) / "ui.sqlite3"), "DATABASE_URL": "",
                      "KB_EMBED_MODEL": "", "KB_API": f"http://127.0.0.1:{port}"}
            with patch.dict(os.environ, config):
                server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
                thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
                thread.start()
                try:
                    for _ in range(100):
                        if server.started:
                            break
                        time.sleep(0.05)
                    self.assertTrue(server.started)
                    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui/app.py"))
                    page.run(timeout=20)
                    next(b for b in page.button if b.label == "载入 Blender 示例").click().run()
                    self.assertFalse(page.exception)
                    next(t for t in page.text_input if t.label == "向当前知识库提问").input("展台模型最终交付目录是什么？")
                    next(b for b in page.button if b.label == "查询").click().run()
                    self.assertFalse(page.exception)
                    self.assertTrue(any("delivery/final" in m.value for m in page.markdown))
                    self.assertIn("交付记录", page.expander[0].label)
                    self.assertIn("booth.glb", page.expander[0].text[0].value)
                finally:
                    server.should_exit = True
                    thread.join(timeout=10)
