"""Command line: python -m scrutineer build | ask "question" | serve"""

import argparse
import threading
import time
import webbrowser

import httpx


def build() -> None:
    from .download import download_pdfs
    from .index import build_index

    download_pdfs()
    print("Parsing, chunking and embedding. This takes a few minutes the first time.")
    print("Done:", build_index())


def ask(question: str) -> None:
    from .llm import start_ollama
    from .rag import Assistant
    from .retrieve import Retriever

    start_ollama()
    sources: list[dict] = []
    for event in Assistant(Retriever.load()).ask(question):
        if event["type"] == "sources":
            sources = event["sources"]
        elif event["type"] == "token":
            print(event["text"], end="", flush=True)
        else:
            print("\n")
            cited = event["check"]["cited"] if event["check"] else []
            for source in sources:
                mark = "*" if source["n"] in cited else " "
                page = f"Section {source['section']}, page {source['pages'][0]['page']}"
                print(f" {mark} [{source['n']}] {source['label']} ({page})")
            if event["check"]:
                print("\nCheck passed." if event["check"]["passed"] else f"\n{event['check']}")


def open_when_ready(url: str) -> None:
    while True:
        try:
            httpx.get(f"{url}/api/health", timeout=10)
            break
        except httpx.TransportError:
            time.sleep(0.5)
    webbrowser.open(url)


def serve(port: int, open_browser: bool) -> None:
    import uvicorn

    from .api import create_app
    from .llm import start_ollama

    url = f"http://127.0.0.1:{port}"
    print(f"Loading models. The app will be at {url}")
    start_ollama()
    if open_browser:
        threading.Thread(target=open_when_ready, args=[url], daemon=True).start()
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")


def main() -> None:
    parser = argparse.ArgumentParser(prog="scrutineer", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="download the regulations and build the search index")
    commands.add_parser("ask", help="answer one question").add_argument("question")
    server = commands.add_parser("serve", help="start the web app")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--open", action="store_true", help="open the browser when ready")
    args = parser.parse_args()

    if args.command == "build":
        build()
    elif args.command == "ask":
        ask(args.question)
    else:
        serve(args.port, args.open)


if __name__ == "__main__":
    main()
