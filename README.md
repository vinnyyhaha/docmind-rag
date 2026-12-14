# DocMind: chat with your documents (RAG)

**▶ Live demo:** https://huggingface.co/spaces/vinnyyhaha/docmind (try the sample handbook or upload your own PDF)

Upload PDFs or text files and ask questions about them. DocMind finds the relevant passages and has an LLM answer **only from those passages**, citing the file and page of every fact. If the answer isn't in the documents, it says so instead of guessing.

**Stack:** Python · Sentence-Transformers · FAISS · BM25 · OpenAI-compatible LLM API (Gemini / Groq / OpenAI / Ollama) · FastAPI · Streamlit · Docker · pytest

## How it works

```
                 INGEST                                         ASK
PDF / TXT / MD                                  question
     │                                              │
     ▼                                              ▼
 extract text per page (pypdf)              embed the question
     │                                              │
     ▼                                              ▼
 split at headings, then into               FAISS: top-k most similar chunks
 ~800-char chunks with 150-char overlap     (optional: + BM25 keyword search,
     │                                       merged with Reciprocal Rank Fusion)
     ▼                                              │
 embed each chunk (all-MiniLM-L6-v2,                ▼
 384-dim, normalized)                       prompt = rules + numbered chunks
     │                                              │
     ▼                                              ▼
 FAISS index + chunk metadata saved         LLM answer with [1][2] citations
 (file name, page, section)                 + the source passages
```

**Design choices**
- **Section-aware chunking.** Chunks never cross a heading, and each chunk starts with its section title. Before this change, the question "How late can I return to the hostel?" retrieved a library passage about "late returns" first. Afterwards it ranks the hostel passage first.
- **Overlap between chunks** so a fact split across a chunk boundary is still whole in one chunk.
- **Normalized embeddings + inner-product index**, so FAISS scores equal cosine similarity.
- **Grounded prompt:** temperature 0, answer only from the numbered passages, cite them, and refuse when the answer is missing. This limits hallucination.
- **Provider-agnostic LLM:** any OpenAI-compatible endpoint, set in `.env`. With no key, the app still works and shows the best-matching passage.

## Evaluation

`eval/` contains 30 questions about a sample handbook (`sample_docs/`), each with the phrase its correct passage must contain. 20 reuse the document's wording, and 10 are paraphrases that use different words ("dorm" for "hostel", "cheat" for "unfair means").

```
python -m eval.evaluate_retrieval
```

| Retrieval | Hit@1 (all) | Hit@4 (all) | MRR (all) | Hit@1 (paraphrases) |
|---|---|---|---|---|
| Keyword (BM25+) | 0.90 | 0.90 | 0.90 | 0.70 |
| **Dense (embeddings), default** | **0.97** | **1.00** | **0.98** | **0.90** |
| Hybrid (dense + BM25, RRF) | 0.93 | 1.00 | 0.97 | 0.80 |

- **Hit@k** is the share of questions whose correct passage is in the top k results.
- **MRR** (mean reciprocal rank) is 1.0 when the correct passage is always ranked first.

**What this shows:** keyword search fails on paraphrases, as expected. On this data, hybrid search didn't beat dense search, so dense is the default and hybrid is an option (`RETRIEVAL_MODE=hybrid`). Hybrid tends to pay off when questions contain exact codes or names, which this handbook doesn't have. The test set is small (30 questions on one document), so treat these numbers as a sanity check, not a benchmark.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your LLM API key into .env (optional)

streamlit run app/streamlit_app.py      # chat UI at http://localhost:8501
uvicorn api.main:app --reload            # REST API, docs at http://localhost:8000/docs
pytest                                   # unit tests (no model download needed)
```

**API**

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status, number of indexed chunks, whether the LLM is enabled |
| POST | `/documents` | Upload a `.pdf`, `.txt` or `.md` file (multipart form field `file`) |
| POST | `/ask` | `{"question": "..."}` → answer + sources with file, page and similarity |
| DELETE | `/documents` | Clear the knowledge base |

**Docker**

```bash
docker build -t docmind .
docker run -p 8000:8000 --env-file .env docmind
```

## Project layout

```
rag/          chunking, embeddings, FAISS store, BM25 + fusion, LLM prompt, pipeline
api/          FastAPI service
app/          Streamlit chat UI
eval/         retrieval evaluation + test questions
tests/        unit tests (fake embedder, run in under a second)
sample_docs/  fictional student handbook used for the evaluation
```

## Limitations and next steps
- Scanned PDFs (images of text) need OCR before they can be indexed.
- `IndexFlatIP` is exact search, which is fine up to roughly a million chunks. Beyond that, an approximate index (IVF or HNSW) would be faster.
- A cross-encoder re-ranker could reorder the top 20 results for better precision.
- The evaluation covers retrieval only. Grading the written answers (faithfulness to sources) would be the next step.
