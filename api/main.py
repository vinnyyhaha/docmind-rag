"""REST API for DocMind. Run with: uvicorn api.main:app --reload"""
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.pipeline import RAGPipeline

app = FastAPI(title="DocMind RAG API", version="1.0.0")
pipeline = RAGPipeline()  # load the embedding model once, at startup

ALLOWED = {".pdf", ".txt", ".md"}


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(pipeline.store), "llm_enabled": pipeline.llm.available}


@app.post("/documents")
def upload(file: UploadFile):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"Only {', '.join(sorted(ALLOWED))} files are supported")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name  # keep the real name for citations
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        added = pipeline.ingest(path)
    if added == 0:
        raise HTTPException(422, "No text found. Scanned PDFs need OCR first.")
    return {"file": file.filename, "chunks_added": added, "chunks_indexed": len(pipeline.store)}


@app.post("/ask")
def ask(body: Question):
    if len(pipeline.store) == 0:
        raise HTTPException(409, "Upload a document first")
    return asdict(pipeline.ask(body.question))


@app.delete("/documents")
def reset():
    pipeline.reset()
    return {"chunks_indexed": 0}
