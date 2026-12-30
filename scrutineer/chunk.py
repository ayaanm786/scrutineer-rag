"""Turn articles into chunks: one chunk per article, long articles split between paragraphs.

Every chunk starts with a header that says where it comes from. "It may be amended by the Race
Director" means nothing alone, but does under "Pit Lane > Driving in the Pit Lane".
"""

import re
from dataclasses import asdict, dataclass

from .config import SEASON, SECTIONS
from .parse import Article, Paragraph

MAX_WORDS = 260  # about 400 tokens, which leaves room for the header in a 512-token model
SENTENCE_END = re.compile(r"(?<=[.;:]) ")


@dataclass
class Chunk:
    id: int
    article: str  # "B1.6.3"
    label: str  # "Article B1.6.3" or "Appendix B2, 1.1": what the user sees as the citation
    section: str
    year: int
    header: str
    text: str
    boxes: list[list[float]]  # [page, top, bottom] areas to highlight in the PDF

    @property
    def page(self) -> int:
        return int(self.boxes[0][0])

    @property
    def search_text(self) -> str:
        """What gets embedded and keyword-indexed."""
        return f"{self.header}\n{self.text}"

    @property
    def rerank_text(self) -> str:
        """What the cross-encoder reads: only the two closest headings, then the text."""
        headings = " > ".join(self.header.split(" > ")[-2:])
        if self.year > SEASON:
            headings += f" ({self.year})"
        return f"{headings}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def words(text: str) -> int:
    return len(text.split())


def _split_long_paragraph(paragraph: Paragraph) -> list[Paragraph]:
    if words(paragraph.text) <= MAX_WORDS:
        return [paragraph]
    is_table = "\n" in paragraph.text
    space = "\n" if is_table else " "
    sentences = paragraph.text.split("\n") if is_table else SENTENCE_END.split(paragraph.text)
    if max(words(s) for s in sentences) > MAX_WORDS:  # e.g. a long list without punctuation
        tokens = paragraph.text.split()
        sentences = [" ".join(tokens[i : i + 50]) for i in range(0, len(tokens), 50)]
    pieces, current = [], ""
    for sentence in sentences:
        if current and words(current) + words(sentence) > MAX_WORDS:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current}{space}{sentence}".strip()
    pieces.append(current)
    return [Paragraph(piece, paragraph.boxes) for piece in pieces]


def split_article(article: Article) -> list[list[Paragraph]]:
    """Pack paragraphs into groups of at most MAX_WORDS words."""
    groups: list[list[Paragraph]] = [[]]
    for paragraph in (p for long in article.paragraphs for p in _split_long_paragraph(long)):
        size = sum(words(p.text) for p in groups[-1])
        if groups[-1] and size + words(paragraph.text) > MAX_WORDS:
            groups.append([])
        groups[-1].append(paragraph)
    return groups


def group_text(group: list[Paragraph], article: Article) -> str:
    """Join a group. Later groups repeat a short opening line such as "Excluded costs are:"."""
    lines = [p.text for p in group]
    opening = article.paragraphs[0].text
    if lines[0] != opening and opening.endswith(":") and words(opening) <= 40:
        lines.insert(0, opening)
    return "\n".join(lines)


def highlight_boxes(group: list[Paragraph]) -> list[list[float]]:
    """One area per page that covers every paragraph of the group."""
    areas: dict[float, list[float]] = {}
    for page, top, bottom in (box for p in group for box in p.boxes):
        area = areas.setdefault(page, [page, top, bottom])
        area[1], area[2] = min(area[1], top), max(area[2], bottom)
    return list(areas.values())


def make_header(article: Article) -> str:
    parts = [f"Section {article.section} ({SECTIONS[article.section][0]})", article.chapter]
    if article.parent:
        parts.append(article.parent)
    parts.append(f"{article.number} {article.title}".strip())
    header = " > ".join(parts)
    if article.year > SEASON:
        header = f"Approved change for {article.year}, not in force in {SEASON}. {header}"
    return header


def make_chunks(articles: list[Article]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for article in articles:
        header = make_header(article)
        named = article.number.startswith(("Appendix", "Article"))
        label = article.number if named else f"Article {article.number}"
        if article.title.startswith("“"):  # a definition
            label = f"{label}, {article.title}"
        if article.year > SEASON:
            label = f"{label} ({article.year})"
        for group in split_article(article):
            chunks.append(
                Chunk(
                    id=len(chunks),
                    article=article.number,
                    label=label,
                    section=article.section,
                    year=article.year,
                    header=header,
                    text=group_text(group, article),
                    boxes=highlight_boxes(group),
                )
            )
    return chunks
