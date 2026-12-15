import re
from rank_bm25 import BM25Okapi
from medlitrag.models import Passage


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        corpus = [tokenize(f"{p.header()} {p.text}") for p in passages]
        self.index = BM25Okapi(corpus)

    def search(
        self,
        query: str,
        top_k: int = 50,
        source: str | None = None,
        publication_year: int | None = None,
    ) -> list[tuple[Passage, float]]:
        scores = self.index.get_scores(tokenize(query))
        ranked = [
            (passage, score)
            for passage, score in zip(self.passages, scores)
            if (source is None or passage.source == source)
            and (publication_year is None or passage.publication_year == publication_year)
        ]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return ranked[:top_k]
