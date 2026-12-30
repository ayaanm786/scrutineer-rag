"""A small client for any OpenAI-compatible chat API: Ollama on this machine, Groq, vLLM, ..."""

import atexit
import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator

import httpx

from .config import OLLAMA_URL, settings


class LLMError(RuntimeError):
    """The language model could not answer. The message is safe to show to the user."""


def _headers() -> dict:
    return {"Authorization": f"Bearer {settings.llm_api_key}"}


def stream_chat(messages: list[dict]) -> Iterator[str]:
    """Send the messages and yield the answer piece by piece as it is written."""
    body = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": 0,  # the same question should get the same answer
        "presence_penalty": 0,  # the model must be free to repeat words and numbers from the rules
        "max_tokens": settings.llm_max_tokens,
        "stream": True,
    }
    if settings.llm_reasoning_effort:
        body["reasoning_effort"] = settings.llm_reasoning_effort

    url = f"{settings.llm_base_url}/chat/completions"
    try:
        with httpx.stream(
            "POST", url, json=body, headers=_headers(), timeout=settings.llm_timeout
        ) as response:
            if response.status_code == 404:
                raise LLMError(
                    f"The model {settings.llm_model} is not installed. "
                    f"In a terminal, run: ollama pull {settings.llm_model}"
                )
            if response.status_code != 200:
                detail = response.read().decode(errors="replace")[:300]
                raise LLMError(f"The language model returned {response.status_code}: {detail}")
            for line in response.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choices = json.loads(line[6:]).get("choices") or []
                text = choices[0]["delta"].get("content") if choices else None
                if text:
                    yield text
    except httpx.TimeoutException as error:
        raise LLMError("The language model took too long to answer.") from error
    except httpx.TransportError as error:
        raise LLMError(
            f"No language model is running at {settings.llm_base_url}. Is Ollama started?"
        ) from error


def start_ollama() -> None:
    """Start a private Ollama server that stops together with this program.

    By default Ollama keeps every old prompt in memory, up to 8 GB. After about 80 questions that
    was too much for a 16 GB laptop. Every question brings other passages, so old prompts are of
    no use here and the cache is turned off.
    """
    if settings.llm_base_url != OLLAMA_URL or llm_status()["reachable"]:
        return
    program = shutil.which("ollama")
    if not program:
        print("Ollama is missing. Install it from https://ollama.com/download")
        return
    options = {
        "OLLAMA_HOST": "127.0.0.1:11435",
        "OLLAMA_KEEP_ALIVE": "2h",  # loading the model again takes several seconds
        "LLAMA_ARG_CACHE_RAM": "0",
    }
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    server = subprocess.Popen([program, "serve"], env={**os.environ, **options}, **quiet)
    atexit.register(server.terminate)
    for _ in range(40):
        if llm_status()["reachable"]:
            return
        time.sleep(0.25)


def llm_status() -> dict:
    """Is the endpoint reachable, and does it have the model we want?"""
    try:
        response = httpx.get(f"{settings.llm_base_url}/models", headers=_headers(), timeout=3)
        names = [m["id"] for m in response.json()["data"]]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {"model": settings.llm_model, "reachable": False, "installed": False}
    return {
        "model": settings.llm_model,
        "reachable": True,
        "installed": settings.llm_model in names,
    }
