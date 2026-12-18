from medlitrag.models import Passage


def reciprocal_rank_fusion(
    dense: list[tuple[Passage, float]],
    lexical: list[tuple[Passage, float]],
    k: int = 60,
) -> list[tuple[Passage, float]]:
    scores: dict[str, float] = {}
    passages: dict[str, Passage] = {}
    for rank, (passage, _) in enumerate(dense, start=1):
        scores[passage.id] = scores.get(passage.id, 0.0) + 1.0 / (k + rank)
        passages[passage.id] = passage
    for rank, (passage, _) in enumerate(lexical, start=1):
        scores[passage.id] = scores.get(passage.id, 0.0) + 1.0 / (k + rank)
        passages[passage.id] = passage
    return [
        (passages[passage_id], score)
        for passage_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ]
