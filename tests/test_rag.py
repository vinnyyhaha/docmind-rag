"""Fast unit tests. They use a fake embedder, so no model download is needed."""
import numpy as np
import pytest

from rag.chunker import Chunk, chunk_pages, split_text
from rag.config import Settings
from rag.llm import LLM, build_prompt
from rag.loader import Page
from rag.pipeline import RAGPipeline
from rag.vector_store import VectorStore


class FakeEmbedder:
    """Bag-of-words vectors: texts that share words end up close together."""
    dim = 64

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, sum(map(ord, word.strip(".,?!"))) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def test_split_text_respects_size_and_keeps_all_words():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert "Sentence number 99 is here." in chunks[-1]
    for i in range(100):
        assert any(f"number {i} " in c for c in chunks)


def test_split_text_overlaps_neighbours():
    text = " ".join(f"Fact {i} matters." for i in range(60))
    chunks = split_text(text, chunk_size=150, overlap=50)
    first_words_of_next = chunks[1].split()[:2]
    assert " ".join(first_words_of_next) in chunks[0]


def test_split_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=100, overlap=100)


def test_chunks_keep_citation():
    chunks = chunk_pages([Page("guide.pdf", 7, "Some text. More text.")])
    assert chunks[0].source == "guide.pdf" and chunks[0].page == 7


def test_vector_store_search_and_reload(tmp_path):
    emb = FakeEmbedder()
    chunks = [Chunk("cats purr softly", "a.txt", 1), Chunk("rockets need fuel", "b.txt", 2)]
    store = VectorStore(emb.dim)
    store.add(emb.embed([c.text for c in chunks]), chunks)
    store.save(tmp_path)
    reloaded = VectorStore.load(tmp_path)
    best, score = reloaded.search(emb.embed(["what do rockets need"])[0], k=1)[0]
    assert best.source == "b.txt" and score > 0


def test_prompt_numbers_and_cites_passages():
    prompt = build_prompt("Q?", [Chunk("alpha", "x.pdf", 3), Chunk("beta", "y.pdf", 1)])
    assert "[1] (source: x.pdf, page 3)" in prompt and "[2] (source: y.pdf, page 1)" in prompt


def test_pipeline_end_to_end_without_llm_key(tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text("Employees get 24 days of paid leave per year. The office opens at 9 am.")
    settings = Settings(index_dir=str(tmp_path / "idx"), llm_api_key="")
    pipeline = RAGPipeline(settings, embedder=FakeEmbedder(), llm=LLM("", "", ""))
    assert pipeline.ingest(doc) == 1
    result = pipeline.ask("How many days of paid leave do employees get?")
    assert "24 days" in result.answer
    assert result.sources[0].source == "policy.txt"


def test_sections_never_mix_and_get_heading_prefix():
    text = "# Library\nBooks are due in 14 days.\n\n# Hostel\nGates close at 9:30 pm."
    chunks = chunk_pages([Page("h.md", 1, text)], chunk_size=500, overlap=50)
    assert [c.section for c in chunks] == ["Library", "Hostel"]
    assert chunks[1].text.startswith("Hostel: ") and "Books" not in chunks[1].text


def test_reciprocal_rank_fusion_rewards_agreement():
    from rag.hybrid import reciprocal_rank_fusion
    # id 2 is second in both lists, so it beats ids that are first in only one list
    assert reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_keyword_index_ignores_stopwords():
    from rag.hybrid import KeywordIndex
    index = KeywordIndex(["the library closes at ten", "hostel gates close at night", "fees are due in july"])
    assert index.search("when do the hostel gates close", k=1) == [1]
    assert index.search("the of and", k=3) == []


def test_all_retrieval_modes_work(tmp_path):
    doc = tmp_path / "h.md"
    doc.write_text("# Library\nBooks are due in 14 days.\n\n# Hostel\nGates close at 9:30 pm.")
    pipeline = RAGPipeline(Settings(index_dir=str(tmp_path / "i")), embedder=FakeEmbedder(), llm=LLM("", "", ""))
    pipeline.ingest(doc)
    for mode in ["dense", "keyword", "hybrid"]:
        top, _ = pipeline.retrieve("When do hostel gates close?", k=1, mode=mode)[0]
        assert top.section == "Hostel", mode
