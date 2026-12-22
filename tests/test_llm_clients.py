"""Runs the real SDKs against a local stub server: checks the request we send and the
reply we parse. No API key and no network access."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from alphaagents.llm import make_client

STANCE = '{"score": 0.4, "confidence": 0.7, "rationale": "ok", "evidence": [1]}'


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if self.path.endswith("/messages"):
                reply = {"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                         "content": [{"type": "text", "text": STANCE}], "stop_reason": "end_turn",
                         "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}
            else:
                reply = {"id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
                         "choices": [{"index": 0, "finish_reason": "stop",
                                      "message": {"role": "assistant", "content": STANCE}}]}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.delenv("ALPHAAGENTS_MODEL", raising=False)


def test_anthropic_client(server, monkeypatch):
    pytest.importorskip("anthropic")
    url, seen = server
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert make_client("anthropic", "some-model").complete("sys", "hello", 50) == STANCE
    path, body = seen[0]
    assert path == "/v1/messages" and body["system"] == "sys" and body["max_tokens"] == 50
    assert body["messages"] == [{"role": "user", "content": "hello"}]


def test_openai_client_honours_base_url(server, monkeypatch):
    pytest.importorskip("openai")
    url, seen = server
    monkeypatch.setenv("OPENAI_BASE_URL", url + "/openai/v1")  # how Groq and others are used
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    assert make_client("openai", "some-model").complete("sys", "hello") == STANCE
    path, body = seen[0]
    assert path == "/openai/v1/chat/completions" and body["model"] == "some-model"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_openai_client_requires_a_model(monkeypatch):
    pytest.importorskip("openai")
    with pytest.raises(ValueError, match="model"):
        make_client("openai")
