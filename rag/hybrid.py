"""Keyword search (BM25) and Reciprocal Rank Fusion, to combine it with vector search.

Vector search understands meaning ("leave" ~ "holiday") but can be fooled by
look-alike wording. BM25 rewards exact, rare words ("hostel", "GPU", "revaluation").
Fusing the two rankings often helps when questions contain exact terms
(codes, product names, IDs). See eval/ for how it compares on the sample data.
"""
import re

from rank_bm25 import BM25Plus

STOPWORDS = set(
    "a an the is are was were be been do does did i my me we our you your it its of to in on at for "
    "and or but if can could should would will how what when where which who why with from by as "
    "this that these those there their they he she them his her so not no any all".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class KeywordIndex:
    def __init__(self, texts: list[str]):
        self.size = len(texts)
        tokens = [tokenize(t) for t in texts]
        # BM25+ rather than classic BM25 (Okapi): Okapi gives a word that appears in half the
        # chunks a weight of 0, which breaks keyword search on short documents.
        self.bm25 = BM25Plus(tokens) if texts else None
        self.bm25_docs = [set(t) for t in tokens]

    def search(self, query: str, k: int) -> list[int]:
        """Return the ids of the top k chunks by BM25 score (only ones that share a word)."""
        if not self.bm25:
            return []
        terms = tokenize(query)
        scores = self.bm25.get_scores(terms)
        # BM25+ gives every chunk a small base score, so keep only chunks that share a query word.
        matches = [i for i, doc in enumerate(self.bm25_docs) if set(terms) & doc]
        return sorted(matches, key=lambda i: scores[i], reverse=True)[:k]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Merge several ranked lists of ids. Each list adds 1 / (k + rank) to an id's score.

    k=60 is the value from the original RRF paper (Cormack et al., 2009); it stops
    a single first place from outweighing agreement between the lists.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)
