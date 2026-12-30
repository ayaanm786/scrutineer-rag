"""The web server: a small JSON API and the single page that uses it."""

import json
import threading
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from .llm import LLMError, llm_status, stream_chat
from .pages import render_page
from .rag import Assistant
from .retrieve import Retriever

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


def _warm_up() -> None:
    """Load the language model into memory now, so the first question is not the slow one."""
    try:
        for _ in stream_chat([{"role": "user", "content": "Reply with: ok"}]):
            pass
    except LLMError as error:
        print(f"Warning: {error}")


def _as_events(events: Iterator[dict]) -> Iterator[str]:
    """Server-sent events: one "data: {...}" line per event, followed by an empty line."""
    try:
        for event in events:
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    except LLMError as error:
        yield f"data: {json.dumps({'type': 'error', 'message': str(error)})}\n\n"


def create_app(assistant: Assistant | None = None) -> FastAPI:
    """Tests pass in an assistant with fake models. Otherwise the real one is loaded at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if assistant is None:
            app.state.assistant = Assistant(Retriever.load())
            threading.Thread(target=_warm_up, daemon=True).start()
        else:
            app.state.assistant = assistant
        yield

    app = FastAPI(title="Scrutineer", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict:
        chunks = app.state.assistant.retriever.index.chunks
        return {"rules": len({c.label for c in chunks}), "chunks": len(chunks), "llm": llm_status()}

    @app.post("/api/ask")
    def ask(request: AskRequest) -> StreamingResponse:
        events = app.state.assistant.ask(request.question)
        return StreamingResponse(_as_events(events), media_type="text/event-stream")

    @app.get("/api/chunks/{chunk_id}/pages/{page}.png")
    def page_image(chunk_id: int, page: int) -> Response:
        chunks = app.state.assistant.retriever.index.chunks
        if not 0 <= chunk_id < len(chunks):
            raise HTTPException(404, "No such chunk")
        chunk = chunks[chunk_id]
        for box_page, top, bottom in chunk.boxes:
            if int(box_page) == page:
                png = render_page(chunk.section, page, top, bottom)
                return Response(png, media_type="image/png")
        raise HTTPException(404, "This chunk is not on that page")

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
