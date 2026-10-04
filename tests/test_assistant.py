import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from brovis.assistant import AssistantSession


class FakeLlamaHandler(BaseHTTPRequestHandler):
    requests = []
    status = 200
    response = {"choices": [{"message": {"content": " local reply "}}]}

    def do_GET(self):
        body = json.dumps(
            {"object": "list", "data": [{"id": "local-model", "object": "model"}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        type(self).requests.append((self.path, payload))
        body = json.dumps(type(self).response).encode("utf-8")
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


class AssistantSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        FakeLlamaHandler.requests = []
        FakeLlamaHandler.status = 200
        FakeLlamaHandler.response = {
            "choices": [{"message": {"content": " local reply "}}]
        }
        self.temp_dir = tempfile.TemporaryDirectory()
        self.prompt_path = Path(self.temp_dir.name) / "system.txt"
        self.prompt_path.write_text("Answer briefly.", encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_session(self, model="local-model"):
        return AssistantSession(
            backend="llama-cpp",
            base_url=self.base_url,
            model=model,
            system_prompt_path=str(self.prompt_path),
            timeout_sec=2,
            max_tokens=64,
            temperature=0.2,
        )

    def test_chat_completions_request_and_conversation_history(self):
        session = self.make_session()

        self.assertEqual(session.ask("hello"), "local reply")
        self.assertEqual(session.ask("continue"), "local reply")

        path, first = FakeLlamaHandler.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(first["model"], "local-model")
        self.assertEqual(first["max_tokens"], 64)
        self.assertEqual(first["temperature"], 0.2)
        self.assertEqual(
            [message["role"] for message in first["messages"]],
            ["system", "user"],
        )
        second = FakeLlamaHandler.requests[1][1]
        self.assertEqual(
            [message["role"] for message in second["messages"]],
            ["system", "user", "assistant", "user"],
        )

    def test_failed_request_does_not_pollute_history(self):
        session = self.make_session()
        FakeLlamaHandler.status = 503
        FakeLlamaHandler.response = {"error": {"message": "model unavailable"}}

        with self.assertRaisesRegex(RuntimeError, "HTTP 503.*model unavailable"):
            session.ask("failed turn")

        self.assertEqual([message.role for message in session.messages], ["system"])

    def test_reset_preserves_only_system_prompt(self):
        session = self.make_session()
        session.ask("hello")

        session.reset()

        self.assertEqual(
            [(message.role, message.content) for message in session.messages],
            [("system", "Answer briefly.")],
        )

    def test_empty_prompt_is_rejected_without_request(self):
        session = self.make_session()

        with self.assertRaises(ValueError):
            session.ask("   ")

        self.assertEqual(FakeLlamaHandler.requests, [])

    def test_list_models_reads_openai_compatible_endpoint(self):
        self.assertEqual(self.make_session().list_models(), ["local-model"])

    def test_auto_model_uses_only_advertised_model(self):
        session = self.make_session(model="auto")

        session.ask("hello")

        self.assertEqual(session.model, "local-model")
        self.assertEqual(FakeLlamaHandler.requests[0][1]["model"], "local-model")


if __name__ == "__main__":
    unittest.main()
