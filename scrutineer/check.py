"""Check a finished answer against the passages it cites. Plain code, no second LLM call.

A language model can copy a number wrongly or cite a passage that does not exist. Both are easy
to detect afterwards, and in a rulebook a wrong number is the worst mistake to make.
"""

import re

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
ARTICLE_NUMBER = re.compile(r"\b[A-F]\d+(?:\.\d+)*\b")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
THOUSANDS = re.compile(r"(?<=\d)[, '’‘](?=\d{3}(?!\d))")  # 1,000 and 1 000 and 1’000
IN_THOUSANDS = "(‘000)"  # in the head of a table: 215 means 215,000
WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
).split()
NUMBER_WORD = re.compile(rf"\b({'|'.join(WORDS)})\b", re.IGNORECASE)


def cited_numbers(answer: str) -> list[int]:
    """The passage numbers an answer cites: "... [1]. ... [2, 3]" gives [1, 2, 3]."""
    found = [int(n) for group in CITATION.findall(answer) for n in group.split(",")]
    return sorted(set(found))


def numbers_in(text: str) -> set[str]:
    """Every number in a text, written one way: 1,000 -> 1000, 0.70 -> 0.7, six -> 6."""
    text = ARTICLE_NUMBER.sub(" ", CITATION.sub(" ", text))
    text = NUMBER_WORD.sub(lambda m: str(WORDS.index(m[0].lower())), text)
    text = THOUSANDS.sub("", text)
    return {f"{float(n):.12g}" for n in NUMBER.findall(text) if n.count(".") < 2 and "," not in n}


def check_answer(answer: str, question: str, passages: list[str]) -> dict:
    """Return what is wrong with an answer. `passages` are in citation order: [1] is the first."""
    cited = cited_numbers(answer)
    valid = [n for n in cited if 1 <= n <= len(passages)]
    source = " ".join([question, *(passages[n - 1] for n in valid)])
    known = numbers_in(source)
    if IN_THOUSANDS in source:
        known |= {f"{float(n) * 1000:.12g}" for n in known}
    unsupported = sorted(numbers_in(answer) - known, key=float)
    invalid = [n for n in cited if n not in valid]
    return {
        "cited": valid,
        "invalid_citations": invalid,
        "unsupported_numbers": unsupported,
        "passed": bool(valid) and not invalid and not unsupported,
    }
