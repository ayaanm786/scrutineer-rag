"""Read tables so that every value keeps its row and column name.

Plain text extraction turns a table into one long line of numbers, and the language model then mixes
up the columns. Here each table row becomes one line with the column name next to each value:

    2nd | Points Col. 1 ≥ 2L: 4 | Points Col. 2 ≥25%: 10 | ...
"""

import re
from collections import Counter

import pymupdf

LEFT_EDGE = 62  # tables that start left of this are frames around numbered rules
IN_THOUSANDS = " (‘000)"  # in the head of a column of money
NUMBER = re.compile(r"[\d.,’' ]+[*%]*")

Piece = tuple[float, float, str, float, bool]  # y, x, text, font size, bold
Cell = tuple[float, float, float, float]  # x0, y0, x1, y1


def may_have_table(pieces: list[Piece]) -> bool:
    """Looking for grid lines is slow, so do it only where rows have several columns."""
    columns = Counter(round(y / 4) for y, x, text, *_ in pieces if text and x > LEFT_EDGE)
    return sum(count >= 3 for count in columns.values()) >= 2


def take_tables(page: pymupdf.Page, pieces: list[Piece]) -> list[tuple[float, float, str]]:
    """Remove the text of all tables from `pieces` and return it as (top, bottom, line)."""
    result = []
    for cells in _find_grids(page):
        filled: dict[Cell, list[Piece]] = {}
        for piece in sorted(p for p in pieces if p[2]):
            y, x = piece[0] + 6, piece[1] + 1
            cell = next((c for c in cells if c[0] <= x < c[2] and c[1] <= y < c[3]), None)
            if cell:
                filled.setdefault(cell, []).append(piece)

        rows = [
            sorted(cell for cell in filled if cell[1] == top)
            for top in sorted({cell[1] for cell in filled})
        ]
        if sum(len(row) >= 2 for row in rows) < 2:  # a text box, not a table
            continue
        texts = {cell: " ".join(p[2] for p in found) for cell, found in filled.items()}
        for row, line in _to_lines(rows, texts):
            heights = [p[0] for cell in row for p in filled[cell]]
            result.append((min(heights), max(heights), line))
        used = {id(p) for found in filled.values() for p in found}
        pieces[:] = [p for p in pieces if id(p) not in used]
    return result


def _find_grids(page: pymupdf.Page) -> list[list[Cell]]:
    """The cells of each table. Tables that touch each other are parts of one table."""
    grids: list[list[Cell]] = []
    bottom = -100.0
    for table in sorted(page.find_tables().tables, key=lambda t: t.bbox[1]):
        if table.bbox[0] < LEFT_EDGE:
            continue
        if table.bbox[1] - bottom < 5 and grids:
            grids[-1] += table.cells
        else:
            grids.append(list(table.cells))
        bottom = table.bbox[3]
    return grids


def _to_lines(rows: list[list[Cell]], texts: dict[Cell, str]) -> list[tuple[list[Cell], str]]:
    left = min(cell[0] for row in rows for cell in row) + 10

    def has_name(row: list[Cell]) -> bool:
        return row[0][0] < left

    # The head is the first row with several cells, plus the rows below it without a name.
    start = next(i for i, row in enumerate(rows) if len(row) >= 2)
    end = start + 1
    while end < len(rows) and not has_name(rows[end]):
        end += 1
    no_head = has_name(rows[start]) and any(NUMBER.fullmatch(texts[c]) for c in rows[start][1:])
    if no_head or end == len(rows):
        return [(row, " | ".join(texts[c] for c in row)) for row in rows]

    head = [cell for row in rows[start:end] for cell in row]

    def labelled(cell: Cell, is_name: bool) -> str:
        middle = (cell[0] + cell[2]) / 2
        label = " ".join(texts[h] for h in head if h[0] <= middle < h[2]).rstrip(": ")
        text = texts[cell]
        if not label or (is_name and not NUMBER.fullmatch(text)):
            return text
        if IN_THOUSANDS in label and NUMBER.fullmatch(text):  # 215’000 -> 215,000,000
            label, text = label.replace(IN_THOUSANDS, ""), text.replace("’", ",") + ",000"
        return f"{label}: {text}"

    lines = [(row, texts[row[0]]) for row in rows[:start]]
    if has_name(rows[start]) and not NUMBER.fullmatch(texts[rows[end][0]]):
        lines.append((rows[start], texts[rows[start][0]]))  # what the first column is about
    for row in rows[end:]:
        if len(row) == 1 and has_name(row):  # a line of text across the table
            lines.append((row, texts[row[0]]))
        else:
            cells = [labelled(c, i == 0 and has_name(row)) for i, c in enumerate(row)]
            lines.append((row, " | ".join(cells)))
    return lines
