from medlitrag.models import Passage


def rerank(query: str, candidates: list[tuple[Passage, float]], limit: int = 6) -> list[tuple[Passage, float]]:
    terms = set(query.lower().replace("?", " ").split())
    reranked = []
    for passage, fusion_score in candidates:
        lexical_overlap = len(terms.intersection(set(passage.text.lower().replace(".", " ").split())))
        score = fusion_score + 0.02 * lexical_overlap
        reranked.append((passage, score))
    reranked.sort(key=lambda pair: pair[1], reverse=True)
    return reranked[:limit]
