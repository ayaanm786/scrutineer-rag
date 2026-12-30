"""Run the whole pipeline on the test questions and score the answers.

An answer counts as correct when it contains the expected fact (a pattern in questions.jsonl).
Scoring is plain pattern matching, so it is repeatable and needs no second model as a judge.

python -m eval.answers         takes several minutes with a local model
"""

import argparse
import re

from scrutineer.config import settings
from scrutineer.llm import start_ollama
from scrutineer.rag import Assistant
from scrutineer.retrieve import Retriever

from .common import load_questions, percent, save


def has_fact(answer: str, pattern: str) -> bool:
    spaced = re.sub(r"(?<=\d)(?=[A-Za-z])", " ", answer)  # 80km/h -> 80 km/h
    return bool(re.search(pattern, spaced, re.IGNORECASE))


def run(assistant: Assistant, question: dict) -> dict:
    events = list(assistant.ask(question["question"]))
    sources, done = events[0]["sources"], events[-1]
    cited = [sources[n - 1]["label"] for n in (done["check"] or {}).get("cited", [])]
    row = {
        "question": question["question"],
        "answer": done["answer"],
        "refused_by": done["refused_by"],
        "cited": cited,
        "check": done["check"],
        "seconds": round(done["total_ms"] / 1000, 1),
    }
    if question["article"]:
        row["expected"] = question["article"]
        row["retrieved"] = any(question["article"] in s["label"] for s in sources)
        row["cites_expected"] = any(question["article"] in label for label in cited)
        row["correct"] = not done["refused_by"] and has_fact(done["answer"], question["answer"])
    return row


def summarise(answerable: list[dict], unanswerable: list[dict]) -> dict:
    answered = [r for r in answerable if not r["refused_by"]]
    seconds = sorted(r["seconds"] for r in answered)
    return {
        "Correct answers": percent(sum(r["correct"] for r in answerable), len(answerable)),
        "Cites the expected article": percent(
            sum(r["cites_expected"] for r in answered), len(answered)
        ),
        "Passes the citation and number check": percent(
            sum(r["check"]["passed"] for r in answered), len(answered)
        ),
        "Refuses questions the rules do not cover": percent(
            sum(bool(r["refused_by"]) for r in unanswerable), len(unanswerable)
        ),
        "Wrongly refuses": percent(len(answerable) - len(answered), len(answerable)),
        "Median time per answer": f"{seconds[len(seconds) // 2]} s",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    split = parser.parse_args().split

    start_ollama()
    assistant = Assistant(Retriever.load())
    list(assistant.ask("What is parc fermé?"))  # loads the language model, so timings are fair
    rows: dict[bool, list[dict]] = {True: [], False: []}
    for question in load_questions(split):
        row = run(assistant, question)
        rows[bool(question["article"])].append(row)
        good = row.get("correct", bool(row["refused_by"]))
        print("ok  " if good else "FAIL", row["question"], "->", row["answer"][:110], flush=True)

    summary = summarise(rows[True], rows[False])
    print(f"\nModel: {settings.llm_model}\n\n| Measure | Result |\n|---|---|")
    for name, value in summary.items():
        print(f"| {name} | {value} |")
    model = settings.llm_model
    save(f"answers_{split}", {"model": model, "summary": summary, "rows": rows[True] + rows[False]})
