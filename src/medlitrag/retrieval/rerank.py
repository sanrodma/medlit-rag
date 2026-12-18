from medlitrag.models import Passage
from medlitrag.retrieval.bm25 import tokenize, tokenize_query


def rerank(
    query: str, candidates: list[tuple[Passage, float]], limit: int = 6
) -> list[tuple[Passage, float]]:
    terms = set(tokenize_query(query))
    reranked = []
    normalized_query = " ".join(tokenize_query(query))
    for passage, fusion_score in candidates:
        lexical_overlap = len(terms.intersection(tokenize(f"{passage.header()} {passage.text}")))
        exact_title_bonus = (
            1.0 if normalized_query and normalized_query in passage.title.lower() else 0.0
        )
        if lexical_overlap == 0 and exact_title_bonus == 0:
            continue
        score = fusion_score + 0.02 * lexical_overlap + exact_title_bonus
        reranked.append((passage, score))
    reranked.sort(key=lambda pair: pair[1], reverse=True)
    return reranked[:limit]
