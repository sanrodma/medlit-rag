from medlitrag.config import get_config
from medlitrag.models import Passage
from medlitrag.retrieval.bm25 import BM25Index
from medlitrag.retrieval.dense import HashEmbeddingDenseIndex
from medlitrag.retrieval.fusion import reciprocal_rank_fusion
from medlitrag.retrieval.rerank import rerank


class RetrievalPipeline:
    def __init__(
        self,
        passages: list[Passage],
        threshold: float | None = None,
        config_path: str | None = None,
    ):
        self.passages = passages
        self.lexical = BM25Index(passages)
        self.config = get_config(config_path)
        retrieval_config = self.config["retrieval"]
        self.top_k = int(retrieval_config["top_k"])
        self.threshold = (
            float(threshold)
            if threshold is not None
            else float(retrieval_config["abstention_threshold"])
        )
        self.rrf_k = int(self.config["fusion"]["rrf_k"])
        self.dense = HashEmbeddingDenseIndex(passages)

    def retrieve(
        self,
        query: str,
        limit: int = 6,
        source: str | None = None,
        publication_year: int | None = None,
        language: str | None = None,
    ) -> tuple[list[tuple[Passage, float]], bool]:
        lexical = self.lexical.search(
            query,
            top_k=self.top_k,
            source=source,
            publication_year=publication_year,
            language=language,
        )
        dense = self.dense.search(
            query,
            top_k=self.top_k,
            source=source,
            publication_year=publication_year,
            language=language,
        )
        hybrid = reciprocal_rank_fusion(dense, lexical, k=self.rrf_k)
        reranked = rerank(query, hybrid, limit)
        evidence_ok = bool(reranked and reranked[0][1] >= self.threshold)
        return reranked, evidence_ok
