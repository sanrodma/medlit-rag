import hashlib
import re

import numpy as np

from medlitrag.models import Passage


class HashEmbeddingDenseIndex:
    """Deterministic local dense baseline for exact flat-search testing.

    Production snapshots may replace this implementation with a published embedder.
    """

    dimensions = 512

    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self.vectors = (
            np.vstack([self.embed(p.header() + " " + p.text) for p in passages])
            if passages
            else np.empty((0, self.dimensions))
        )

    def embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = (
                int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:4], "little")
                % self.dimensions
            )
            vector[bucket] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def search(
        self,
        query: str,
        top_k: int = 50,
        source: str | None = None,
        publication_year: int | None = None,
        language: str | None = None,
    ) -> list[tuple[Passage, float]]:
        if not self.passages:
            return []
        query_vector = self.embed(query)
        scores = self.vectors @ query_vector
        ranked = []
        for passage, score in zip(self.passages, scores):
            if (
                (source is None or passage.source == source)
                and (publication_year is None or passage.publication_year == publication_year)
                and (language is None or passage.language == language)
            ):
                ranked.append((passage, float(score)))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]
