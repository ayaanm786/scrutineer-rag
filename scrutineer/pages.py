"""Render a page of the regulations with the cited rule marked, so the user can check the answer."""

from functools import lru_cache
from threading import Lock

import pymupdf

from .config import pdf_path

MARKER = (1.0, 0.84, 0.1)
_lock = Lock()  # PyMuPDF must not be used from two threads at once


@lru_cache(maxsize=64)
def render_page(section: str, page: int, top: float, bottom: float) -> bytes:
    """Return a PNG of one page (counted from 1) with the area between top and bottom marked."""
    with _lock, pymupdf.open(pdf_path(section)) as doc:
        sheet = doc[page - 1]
        area = pymupdf.Rect(36, top - 3, sheet.rect.width - 30, bottom + 3)
        sheet.draw_rect(area, color=None, fill=MARKER, fill_opacity=0.28)
        return sheet.get_pixmap(dpi=130).tobytes("png")
