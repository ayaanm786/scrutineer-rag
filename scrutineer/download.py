"""Download the six regulation PDFs from fia.com. They are not stored in this repository."""

import httpx

from .config import PDF_DIR, SECTIONS, pdf_path


def download_pdfs() -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for section, (name, url) in SECTIONS.items():
            target = pdf_path(section)
            if target.exists():
                print(f"Section {section} ({name}): already here")
                continue
            response = client.get(url)
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                raise RuntimeError(f"{url} did not return a PDF")
            target.write_bytes(response.content)
            print(f"Section {section} ({name}): {len(response.content) / 1e6:.1f} MB")
