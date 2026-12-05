import json
import io
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

from rich.console import Console

from frontier.providers.ollama import ModelDescriptor, OllamaProvider
from frontier.terminal import FrontierTerminal


class _Handler(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *_args):
        pass

    def do_GET(self):
        if self.path == "/api/version":
            body = {"version": "test"}
        elif self.path == "/api/ps":
            body = {"models": [{"name": "sample:latest", "size_vram": 1000}]}
        elif self.path == "/api/tags":
            body = {"models": [{"name": "sample:latest", "size": 2048,
                                "details": {"quantization_level": "Q4_K_M", "context_length": 4096},
                                "capabilities": ["completion", "tools", "thinking"]}]}
        else:
            self.send_error(404)
            return
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        self.requests.append((self.path, payload))
        if self.path == "/api/pull":
            body = b'{"status":"success"}\n'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            data = json.dumps({"done": True}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


class OllamaManagementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.provider = OllamaProvider(f"http://127.0.0.1:{cls.server.server_port}")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        _Handler.requests.clear()

    def test_inventory_and_resident_models(self):
        model, = self.provider.list_models()
        self.assertEqual(model.name, "sample:latest")
        self.assertEqual(model.quantization, "Q4_K_M")
        self.assertEqual(model.context_length, 4096)
        self.assertIn("tools", model.capabilities)
        self.assertIn("thinking", model.capabilities)
        self.assertEqual(self.provider.running_models()[0]["name"], "sample:latest")
        self.assertTrue(self.provider.health())
        self.assertEqual(self.provider.version(), "test")

    def test_provider_endpoint_is_restricted_to_http_loopback_roots(self):
        for endpoint in ("https://127.0.0.1:11435", "http://203.0.113.5:11435",
                         "http://127.0.0.1:11435/path", "http://user@127.0.0.1:11435"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                OllamaProvider(base_url=endpoint)

    def test_pull_stream_and_safe_local_restriction(self):
        self.assertEqual(list(self.provider.pull_model("sample:latest"))[0]["status"], "success")
        self.assertEqual(_Handler.requests[0][0], "/api/pull")
        with self.assertRaises(ValueError):
            list(self.provider.pull_model("sample:cloud"))

    def test_load_and_unload_payloads(self):
        self.provider.load_model("sample:latest", keep_alive="2m", num_ctx=4096)
        self.provider.unload_model("sample:latest")
        self.assertEqual(_Handler.requests[0], ("/api/chat", {
            "model": "sample:latest", "messages": [], "keep_alive": "2m", "options": {"num_ctx": 4096}
        }))
        self.assertEqual(_Handler.requests[1], ("/api/generate", {"model": "sample:latest", "keep_alive": 0}))

    def test_refresh_preserves_exact_manual_model_and_does_not_route(self):
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=io.StringIO()))
            fake = Mock()
            fake.list_models.return_value = [ModelDescriptor(
                "chosen:tag", "digest", 100, "family", "8B", "Q4_K_M")]
            terminal.provider = fake
            terminal.model = "chosen:tag"
            terminal._refresh_models()
            self.assertEqual(terminal.model, "chosen:tag")
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()


if __name__ == "__main__":
    unittest.main()
