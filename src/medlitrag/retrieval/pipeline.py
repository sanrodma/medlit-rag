from medlitrag.models import Passage
from medlitrag.retrieval.bm25 import BM25Index
from medlitrag.retrieval.rerank import rerank


class RetrievalPipeline:
    def __init__(self, passages: list[Passage], threshold: float = 0.01):
        self.passages = passages
        self.lexical = BM25Index(passages)
        self.threshold = threshold

    def retrieve(
        self,
        query: str,
        limit: int = 6,
        source: str | None = None,
        publication_year: int | None = None,
    ) -> tuple[list[tuple[Passage, float]], bool]:
        lexical = self.lexical.search(
            query,
            top_k=50,
            source=source,
            publication_year=publication_year,
        )
        reranked = rerank(query, lexical, limit)
        evidence_ok = bool(reranked and reranked[0][1] >= self.threshold)
        return reranked, evidence_ok
