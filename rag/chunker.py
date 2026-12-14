"""Split pages into overlapping chunks small enough to embed and to fit in the LLM prompt."""
import re
from dataclasses import dataclass

from .loader import Page

HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    section: str = ""


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Pack whole sentences into chunks of about `chunk_size` characters.

    Neighbouring chunks share about `overlap` characters, so an answer that
    falls on a chunk boundary still appears whole in at least one chunk.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        # A single sentence longer than a chunk is cut into fixed-size pieces.
        while len(sentence) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:chunk_size])
            sentence = sentence[chunk_size - overlap:]
        if len(current) + len(sentence) + 1 <= chunk_size:
            current = f"{current} {sentence}".strip()
        else:
            chunks.append(current)
            tail = current[-overlap:]
            # start the overlap at a word boundary
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = f"{tail} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown-style text at headings into (heading, body) pairs.

    Text without headings (most PDFs) comes back as one section with an empty heading.
    """
    sections: list[tuple[str, str]] = []
    heading, lines = "", []
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            if "".join(lines).strip():
                sections.append((heading, "\n".join(lines)))
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append((heading, "\n".join(lines)))
    return sections


def chunk_pages(pages: list[Page], chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Chunk each section on its own, so a chunk never mixes two topics.

    The section heading is put in front of each chunk ("Hostel: ..."), which gives
    both the embedding and the keyword search the topic of the passage.
    """
    chunks = []
    for p in pages:
        for heading, body in split_sections(p.text):
            for piece in split_text(body, chunk_size, overlap):
                text = f"{heading}: {piece}" if heading else piece
                chunks.append(Chunk(text=text, source=p.source, page=p.page, section=heading))
    return chunks
