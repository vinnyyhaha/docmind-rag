"""FAISS vector index plus the chunk text and citations that belong to each vector."""
import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .chunker import Chunk


class VectorStore:
    def __init__(self, dim: int):
        # Exact search by inner product. With normalized vectors this is cosine similarity.
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []

    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        if len(vectors) != len(chunks):
            raise ValueError("need one vector per chunk")
        if len(chunks):
            self.index.add(vectors)
            self.chunks.extend(chunks)

    def search_ids(self, query_vector: np.ndarray, k: int) -> list[int]:
        """Ids of the k most similar chunks, best first."""
        if not self.chunks:
            return []
        _, ids = self.index.search(query_vector.reshape(1, -1), min(k, len(self.chunks)))
        return [int(i) for i in ids[0] if i != -1]

    def similarity(self, query_vector: np.ndarray, chunk_id: int) -> float:
        """Cosine similarity between the query and one stored chunk."""
        return float(np.dot(self.index.reconstruct(chunk_id), query_vector))

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        return [(self.chunks[i], self.similarity(query_vector, i)) for i in self.search_ids(query_vector, k)]

    def __len__(self) -> int:
        return len(self.chunks)

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        (folder / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))

    @classmethod
    def load(cls, folder: str | Path) -> "VectorStore":
        folder = Path(folder)
        index = faiss.read_index(str(folder / "index.faiss"))
        store = cls(index.d)
        store.index = index
        store.chunks = [Chunk(**c) for c in json.loads((folder / "chunks.json").read_text())]
        return store

    @staticmethod
    def exists(folder: str | Path) -> bool:
        return (Path(folder) / "index.faiss").exists()
