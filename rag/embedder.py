"""Turn text into vectors with a sentence-transformer model."""
import numpy as np


class Embedder:
    def __init__(self, model_name: str):
        # Imported here so tests can use a fake embedder without loading PyTorch.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        # Newer sentence-transformers versions renamed this method.
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()

    def embed(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings=True makes the inner product equal cosine similarity.
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")
