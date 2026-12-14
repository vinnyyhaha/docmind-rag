"""Settings, read from environment variables (or a .env file)."""
import os
from pathlib import Path
from dataclasses import dataclass

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # Sentence-embedding model from Hugging Face (small, fast, runs on CPU).
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    # Chunking: size and overlap are in characters.
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    # How many chunks to retrieve for each question.
    top_k: int = int(os.getenv("TOP_K", "4"))
    # "dense" = vector search (the default: it scored best in eval/), "keyword" = BM25,
    # "hybrid" = both, merged with Reciprocal Rank Fusion.
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "dense")
    # Any OpenAI-compatible chat API works (Gemini, Groq, OpenAI, a local Ollama server...).
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    # Where the vector index is saved between runs (relative paths are inside the project).
    index_dir: str = str(PROJECT_ROOT / os.getenv("INDEX_DIR", "storage"))


settings = Settings()
