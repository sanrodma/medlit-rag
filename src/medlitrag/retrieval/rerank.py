from medlitrag.models import Passage
from medlitrag.retrieval.bm25 import tokenize, tokenize_query


def rerank(query: str, candidates: list[tuple[Passage, float]], limit: int = 6) -> list[tuple[Passage, float]]:
    terms = set(tokenize_query(query))
    reranked = []
    for passage, fusion_score in candidates:
        lexical_overlap = len(
            terms.intersection(tokenize(f"{passage.header()} {passage.text}"))
        )
        score = fusion_score + 0.02 * lexical_overlap
        reranked.append((passage, score))
    reranked.sort(key=lambda pair: pair[1], reverse=True)
    return reranked[:limit]
