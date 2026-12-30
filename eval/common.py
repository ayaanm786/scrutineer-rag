"""Shared by the evaluation scripts: the questions and where results are saved."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parent))  # so the scripts run without installing the package


def load_questions(split: str) -> list[dict]:
    """Splits: "dev" was used to choose settings, "test" only to report results."""
    lines = (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [q for q in map(json.loads, lines) if q["split"] == split]


def save(name: str, data) -> None:
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf-8")


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}% ({part}/{whole})"
