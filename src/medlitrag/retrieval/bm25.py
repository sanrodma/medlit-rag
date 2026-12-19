import re

from rank_bm25 import BM25Okapi

from medlitrag.models import Passage

QUERY_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "because",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "may",
    "might",
    "of",
    "on",
    "or",
    "our",
    "should",
    "that",
    "the",
    "their",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "disease",
    "condition",
    "syndrome",
    "disorder",
    "type",
    "cause",
    "causes",
    "symptom",
    "symptoms",
    "mean",
    "means",
    "overview",
    "definition",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def tokenize_query(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in QUERY_STOPWORDS]


class BM25Index:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self.corpus_tokens = [tokenize(f"{p.header()} {p.text}") for p in passages]
        self.index = BM25Okapi(self.corpus_tokens)

    def search(
        self,
        query: str,
        top_k: int = 50,
        source: str | None = None,
        publication_year: int | None = None,
        language: str | None = None,
    ) -> list[tuple[Passage, float]]:
        query_tokens = tokenize_query(query)
        if not query_tokens:
            return []

        query_terms = set(query_tokens)
        scores = self.index.get_scores(query_tokens)
        ranked = [
            (passage, score)
            for passage, score, document_tokens in zip(self.passages, scores, self.corpus_tokens)
            if (source is None or passage.source == source)
            and (publication_year is None or passage.publication_year == publication_year)
            and (language is None or passage.language == language)
            and query_terms.intersection(document_tokens)
        ]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return ranked[:top_k]
