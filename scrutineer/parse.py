"""Turn a regulation PDF into a list of articles, each with its number, title and page.

The PDFs have a strict layout, and the parser relies on it:
  * article numbers (B1.6.3) sit alone in the left column
  * chapter headings (ARTICLE B1: ..., APPENDIX B2: ...) are bold and 12pt
  * lines inside a paragraph are about 15pt apart, paragraphs are further apart
  * text colour has a meaning: red (governance) and green (comments) text is not a rule
  * tables have grid lines (see tables.py)
"""

import re
from dataclasses import dataclass, field

import pymupdf

from .config import SEASON
from .tables import may_have_table, take_tables

BODY_TOP, BODY_BOTTOM = 60, 772  # outside this band are the page header and footer
LEFT_COLUMN = 62  # x position: article numbers start left of this
LINE_GAP = 15.6  # y distance between two rows of the same paragraph, at most
PARAGRAPH_GAP = 18  # y distance between two rows that starts a new paragraph
ROW_HEIGHT = 14
MIN_WORDS = 4  # anything shorter is a leftover heading, not a rule

# Governance notes, non-binding comments and "..." fillers.
IGNORED_COLOURS = {0xC00000, 0xB02418, 0x00B050, 0xA6A6A6}

CHAPTER = re.compile(r"^(ARTICLE|APPENDIX) ([A-F]\d+)\s*[:\-–]\s*(.*)$")
ARTICLE = re.compile(r"^[A-F]\d+(\.\d+){1,3}$")
APPENDIX_ITEM = re.compile(r"^(\d+(?:\.\d+)*)\.?$")
# A number and its text in one piece: "C14.4.1 Wheel Tethers", "1.2 The brake system may be bled."
GLUED = re.compile(r"^([A-F]\d+(?:\.\d+){1,3}|\d{1,2}\.\d{0,2}) ([A-Z“].*)$")
FUTURE = re.compile(r"^(?:Approved )?Changes for .*?(20\d\d)( onwards)?:?$", re.IGNORECASE)
DEFINITION = re.compile(r"^[“\"]([^”\"]{2,80})[”\"]")
FILLER = re.compile(r"^(•\s*)?(None|\.\./\.\.|…/…|\[?…\]?)$")  # "nothing changed here" marks
LIST_MARKER = re.compile(r"^(\(?[a-z]{1,2}[.)]|\(?[ivx]{1,5}[.)]|•|-)(\s|$)")


@dataclass
class Paragraph:
    text: str
    boxes: list[list[float]]  # [page, top, bottom], one per page the paragraph touches

    def add(self, row: "Row") -> None:
        self.text += ("\n" if row.table else " ") + row.text
        if self.boxes[-1][0] == row.page:
            self.boxes[-1][2] = row.box[2]
        else:
            self.boxes.append(row.box)


@dataclass
class Article:
    """One numbered rule. `number` is what we cite, e.g. "B1.6.3" or "Appendix B2, 1.1"."""

    section: str
    number: str
    title: str
    chapter: str  # "Article B1: Organisation of a Competition"
    parent: str  # title of the enclosing X.Y article, or ""
    box: list[float]  # where the article starts: [page, top, bottom], pages count from 1
    year: int = SEASON  # later than SEASON for rules that are approved but not in force yet
    paragraphs: list[Paragraph] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.paragraphs)


@dataclass
class Row:
    """Everything printed at the same height on the page."""

    page: int
    y: float
    x: float
    size: float
    bold: bool
    left: str  # text in the left (number) column, or ""
    text: str  # the rest of the row
    glued: bool = False  # number and text were one piece, so this row starts the rule
    table: bool = False
    height: float = ROW_HEIGHT

    @property
    def box(self) -> list[float]:
        return [self.page, self.y, self.y + self.height]


def _is_struck_out(span: dict) -> bool:
    return bool(span.get("char_flags", 0) & 1)


def read_rows(page: pymupdf.Page, page_number: int) -> list[Row]:
    """Read the page body as rows, joining pieces of text that share a baseline."""
    flags = pymupdf.TEXTFLAGS_DICT | pymupdf.TEXT_COLLECT_STYLES
    pieces = []
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            x, y = line["bbox"][0], line["bbox"][1]
            if not BODY_TOP < y < BODY_BOTTOM:
                continue
            spans = [
                s
                for s in line["spans"]
                if s["color"] not in IGNORED_COLOURS and not _is_struck_out(s)
            ]
            text = " ".join("".join(s["text"] for s in spans).split())
            size, bold = (spans[0]["size"], "Bold" in spans[0]["font"]) if text else (0, False)
            pieces.append((y, x, text, size, bold))

    table_rows = []
    if may_have_table(pieces):
        for y, bottom, text in take_tables(page, pieces):
            row = Row(page_number, y, LEFT_COLUMN, 10, False, "", text, table=True)
            row.height = bottom - y + ROW_HEIGHT
            table_rows.append(row)
    pieces = sorted(p for p in pieces if p[2])
    rows: list[list[tuple]] = []
    for piece in pieces:
        if rows and piece[0] - rows[-1][0][0] < 4:
            rows[-1].append(piece)
        else:
            rows.append([piece])

    result = []
    for row in rows:
        row.sort(key=lambda p: p[1])
        y, x, first, size, bold = row[0]
        glued = GLUED.match(first) if x < LEFT_COLUMN else None
        if glued and (bold or glued.group(1)[0].isdigit()):
            first = glued.group(1)
            row.insert(1, (y, x, glued.group(2), size, bold))
        in_left = x < LEFT_COLUMN and (ARTICLE.match(first) or APPENDIX_ITEM.match(first))
        left = first if in_left else ""
        rest = row[1:] if in_left else row
        text = " ".join(p[2] for p in rest)
        result.append(Row(page_number, y, x, size, bold, left, text, bool(glued and left)))
    return _lift_centred_numbers(sorted(result + table_rows, key=lambda row: row.y))


def _lift_centred_numbers(rows: list[Row]) -> list[Row]:
    """In some tables the number is centred against its text. Move it up to the first line."""
    for i, row in enumerate(rows):
        if row.glued or not APPENDIX_ITEM.match(row.left) or (i and rows[i - 1].left):
            continue
        first = i
        while first and not rows[first - 1].left and rows[first].y - rows[first - 1].y < LINE_GAP:
            first -= 1
        if first < i and rows[first].x > LEFT_COLUMN:
            rows[first].left, row.left = row.left, ""
    return [row for row in rows if row.left or row.text]


def _looks_like_title(row: Row, next_row: Row | None) -> bool:
    """A title is one short row, without closing punctuation, followed by a paragraph gap."""
    if not row.text or len(row.text) > 90 or row.text[-1] in ".;:,":
        return False
    if next_row is None or next_row.page != row.page:
        return row.bold
    return next_row.y - row.y > PARAGRAPH_GAP


def parse_pdf(path: str, section: str) -> list[Article]:
    doc = pymupdf.open(path)
    rows = [r for i, page in enumerate(doc, start=1) for r in read_rows(page, i)]
    doc.close()

    articles: list[Article] = []
    current: Article | None = None
    chapter, chapter_id, is_appendix = "", "", False
    parent, year, started = "", SEASON, False
    previous: Row | None = None

    def start(number: str, title: str, row: Row) -> Article:
        above = "" if number.count(".") == 1 else parent  # X.Y is its own parent
        article = Article(section, number, title, chapter, above, row.box, year)
        articles.append(article)
        return article

    for i, row in enumerate(rows):
        next_row = rows[i + 1] if i + 1 < len(rows) else None
        heading = CHAPTER.match(row.text) if row.bold and row.size > 11.5 and not row.left else None

        if heading:
            started = True
            kind, chapter_id, name = heading.groups()
            is_appendix = kind == "APPENDIX"
            chapter = f"{kind.title()} {chapter_id}: {name.strip()}"
            parent = ""
            current = start(f"Appendix {chapter_id}", name.strip(), row) if is_appendix else None
            previous = None
            continue
        if not started:  # cover page and table of contents
            continue

        future = FUTURE.match(row.text)
        if future and not row.left:
            year, current, previous = int(future.group(1)), None, None
            continue

        number = ""
        if ARTICLE.match(row.left):
            number = row.left
        elif row.left and is_appendix:
            number = f"Appendix {chapter_id}, {row.left.rstrip('.')}"

        if number:
            title = row.text if _looks_like_title(row, next_row) else ""
            if number.count(".") == 1 and not is_appendix:
                parent = title
            current = start(number, title, row)
            if not title and row.text:
                current.paragraphs.append(Paragraph(row.text, [row.box]))
            previous = None if title else row
            continue

        new_paragraph = (
            previous is None or row.page != previous.page or row.y - previous.y > PARAGRAPH_GAP
        )
        if row.table or (previous and previous.table):  # a table is a paragraph of its own
            new_paragraph = not (row.table and previous and previous.table)
        definition = DEFINITION.match(row.text)
        if definition and new_paragraph and is_appendix and "DEFINITIONS" in chapter.upper():
            current = start(f"Appendix {chapter_id}", f"“{definition.group(1)}”", row)
            current.paragraphs.append(Paragraph(row.text, [row.box]))
            previous = row
            continue

        if current is None:
            if not chapter or not row.text:
                continue
            current = start(chapter.split(":")[0], chapter.split(": ", 1)[-1], row)

        same_paragraph = (
            previous is not None
            and current.paragraphs
            and not LIST_MARKER.match(row.text)
            and (
                not new_paragraph
                or (
                    row.page != previous.page
                    and not previous.table
                    and current.paragraphs[-1].text[-1] not in ".;:"
                )
            )
        )
        if same_paragraph:
            current.paragraphs[-1].add(row)
        else:
            text = f"{row.left} {row.text}".strip()
            current.paragraphs.append(Paragraph(text, [row.box]))
        previous = row

    for article in articles:
        article.paragraphs = [p for p in article.paragraphs if not FILLER.match(p.text)]
        if not article.paragraphs and article.number.count(".") > 1:
            # A one-line rule without a full stop looks exactly like a title. It is the rule.
            article.paragraphs, article.title = [Paragraph(article.title, [article.box])], ""
    return [a for a in articles if len(a.text.split()) >= MIN_WORDS]
