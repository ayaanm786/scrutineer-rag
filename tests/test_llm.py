"""Talk to a real local HTTP server that behaves like an OpenAI-compatible API."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from scrutineer import llm
from scrutineer.config import OLLAMA_URL, settings
from scrutineer.llm import LLMError, llm_status, start_ollama, stream_chat


@pytest.fixture
def server(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        status = 200
        received: dict = {}

        def do_POST(self):
            Handler.received = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(Handler.status)
            self.end_headers()
            if Handler.status != 200:
                self.wfile.write(b"too many requests")
                return
            for text in ("80 ", "km/h"):
                piece = json.dumps({"choices": [{"delta": {"content": text}}]})
                self.wfile.write(f"data: {piece}\n\n".encode())
            self.wfile.write(b'data: {"choices": []}\n\ndata: [DONE]\n\n')

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": settings.llm_model}]}).encode())

        def log_message(self, *_):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setattr(settings, "llm_base_url", f"http://127.0.0.1:{http.server_port}/v1")
    yield Handler
    http.shutdown()
    http.server_close()


def test_streams_the_answer(server):
    assert list(stream_chat([{"role": "user", "content": "hi"}])) == ["80 ", "km/h"]
    assert server.received["temperature"] == 0
    assert server.received["stream"] is True


def test_missing_model_error_says_what_to_do(server):
    server.status = 404
    with pytest.raises(LLMError, match="ollama pull"):
        list(stream_chat([]))


def test_other_errors_are_passed_on(server):
    server.status = 429
    with pytest.raises(LLMError, match="429: too many requests"):
        list(stream_chat([]))


def test_server_that_is_not_running(monkeypatch):
    monkeypatch.setattr(settings, "llm_base_url", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(settings, "llm_timeout", 3)
    with pytest.raises(LLMError):
        list(stream_chat([]))
    assert llm_status()["reachable"] is False


def test_status_when_the_model_is_installed(server):
    assert llm_status() == {"model": settings.llm_model, "reachable": True, "installed": True}


@pytest.fixture
def started(monkeypatch):
    """Record which programs would be started. The server answers once one has been."""
    calls = []

    class Process:
        def __init__(self, command, env, **_):
            calls.append((command, env))

        def terminate(self):
            pass

    monkeypatch.setattr(llm.subprocess, "Popen", Process)
    monkeypatch.setattr(llm.shutil, "which", lambda name: name)
    monkeypatch.setattr(llm, "llm_status", lambda: {"reachable": bool(calls)})
    return calls


def test_own_ollama_server_starts_once_without_prompt_cache(monkeypatch, started):
    monkeypatch.setattr(settings, "llm_base_url", OLLAMA_URL)
    start_ollama()
    start_ollama()
    [(command, env)] = started
    assert command == ["ollama", "serve"]
    assert env["LLAMA_ARG_CACHE_RAM"] == "0"


def test_no_ollama_server_for_another_endpoint(monkeypatch, started):
    monkeypatch.setattr(settings, "llm_base_url", "https://api.example.com/v1")
    start_ollama()
    assert started == []
