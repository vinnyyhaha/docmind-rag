"""The full RAG pipeline: ingest documents, then retrieve and answer."""
from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunk, chunk_pages
from .config import Settings, settings as default_settings
from .hybrid import KeywordIndex, reciprocal_rank_fusion
from .llm import LLM
from .loader import load_file
from .vector_store import VectorStore


@dataclass
class Source:
    number: int
    source: str
    page: int
    score: float
    text: str


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source]


class RAGPipeline:
    def __init__(self, settings: Settings = default_settings, embedder=None, llm=None):
        self.settings = settings
        if embedder is None:
            from .embedder import Embedder

            embedder = Embedder(settings.embedding_model)
        self.embedder = embedder
        self.llm = llm or LLM(settings.llm_api_key, settings.llm_base_url, settings.llm_model)
        if VectorStore.exists(settings.index_dir):
            self.store = VectorStore.load(settings.index_dir)
        else:
            self.store = VectorStore(embedder.dim)
        self._keywords: KeywordIndex | None = None

    def ingest(self, path: str | Path) -> int:
        """Add one file to the index. Returns how many chunks were added."""
        pages = load_file(path)
        chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        if chunks:
            self.store.add(self.embedder.embed([c.text for c in chunks]), chunks)
            self.store.save(self.settings.index_dir)
        return len(chunks)

    def _keyword_index(self) -> KeywordIndex:
        # Rebuilt only when chunks were added or removed since the last question.
        if self._keywords is None or self._keywords.size != len(self.store):
            self._keywords = KeywordIndex([c.text for c in self.store.chunks])
        return self._keywords

    def retrieve(self, question: str, k: int | None = None, mode: str | None = None) -> list[tuple[Chunk, float]]:
        """Find the k best chunks. mode: "dense" (vectors only, the default), "hybrid" or "keyword" (BM25 only).

        The score returned with each chunk is its cosine similarity to the question.
        """
        k = k or self.settings.top_k
        mode = mode or self.settings.retrieval_mode
        query_vector = self.embedder.embed([question])[0]
        pool = max(k * 5, 20)  # each retriever proposes more candidates than we keep
        if mode == "dense":
            ids = self.store.search_ids(query_vector, k)
        elif mode == "keyword":
            ids = self._keyword_index().search(question, k)
        elif mode == "hybrid":
            ids = reciprocal_rank_fusion([
                self.store.search_ids(query_vector, pool),
                self._keyword_index().search(question, pool),
            ])[:k]
        else:
            raise ValueError(f"unknown retrieval mode: {mode}")
        return [(self.store.chunks[i], self.store.similarity(query_vector, i)) for i in ids]

    def ask(self, question: str) -> Answer:
        hits = self.retrieve(question)
        text = self.llm.answer(question, [chunk for chunk, _ in hits])
        sources = [
            Source(i, c.source, c.page, round(score, 3), c.text)
            for i, (c, score) in enumerate(hits, start=1)
        ]
        return Answer(question, text, sources)

    def reset(self) -> None:
        self.store = VectorStore(self.embedder.dim)
        self.store.save(self.settings.index_dir)
