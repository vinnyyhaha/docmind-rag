"""Load documents into a list of pages, keeping the file name and page number for citations."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Page:
    source: str   # file name, e.g. "handbook.pdf"
    page: int     # 1-based page number (text files count as one page)
    text: str


def load_file(path: str | Path) -> list[Page]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for i, pdf_page in enumerate(reader.pages, start=1):
            text = (pdf_page.extract_text() or "").strip()
            if text:  # skip blank or image-only pages
                pages.append(Page(path.name, i, text))
        return pages
    if suffix in {".txt", ".md"}:
        return [Page(path.name, 1, path.read_text(encoding="utf-8"))]
    raise ValueError(f"Unsupported file type: {suffix} (use .pdf, .txt or .md)")


def load_folder(folder: str | Path) -> list[Page]:
    pages: list[Page] = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in {".pdf", ".txt", ".md"}:
            pages.extend(load_file(path))
    return pages
