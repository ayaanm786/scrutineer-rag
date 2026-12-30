import json

import pytest
from fastapi.testclient import TestClient

from scrutineer.api import create_app
from scrutineer.llm import LLMError


@pytest.fixture
def client(make_assistant):
    with TestClient(create_app(make_assistant("The limit is 80 km/h [1]."))) as client:
        yield client


def read_events(response) -> list[dict]:
    return [json.loads(line[6:]) for line in response.text.split("\n\n") if line]


def test_ask_streams_events(client):
    response = client.post("/api/ask", json={"question": "Speed limit in the pit lane?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = read_events(response)
    assert events[0]["type"] == "sources"
    assert events[-1]["type"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == "token") == "The limit is 80 km/h [1]."


@pytest.mark.parametrize("question", ["", "  a ", "x" * 501])
def test_bad_questions_are_rejected(client, question):
    assert client.post("/api/ask", json={"question": question}).status_code == 422


def test_language_model_problem_becomes_an_error_event(make_assistant):
    def broken(_messages):
        raise LLMError("No language model is running")
        yield

    assistant = make_assistant("")
    assistant.chat = broken
    with TestClient(create_app(assistant)) as client:
        events = read_events(client.post("/api/ask", json={"question": "pit lane speed limit"}))
    assert events[-1] == {"type": "error", "message": "No language model is running"}


def test_health_reports_index_and_model(client):
    body = client.get("/api/health").json()
    assert body["chunks"] == 5
    assert set(body["llm"]) == {"model", "reachable", "installed"}


def test_page_image_exists_only_for_pages_of_the_chunk(client, monkeypatch):
    monkeypatch.setattr("scrutineer.api.render_page", lambda *_: b"png")
    assert client.get("/api/chunks/0/pages/1.png").content == b"png"
    assert client.get("/api/chunks/0/pages/2.png").status_code == 404
    assert client.get("/api/chunks/99/pages/1.png").status_code == 404


def test_web_page_is_served(client):
    assert "Scrutineer" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
