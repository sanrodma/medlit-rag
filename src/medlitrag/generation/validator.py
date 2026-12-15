import re
from medlitrag.models import Passage


def validate_citations(answer: str, passages: list[tuple[Passage, float]]) -> list[str]:
    valid_ids = {str(number) for number in range(1, len(passages) + 1)}
    referenced = set(re.findall(r"\[(\d+)\]", answer))
    unknown = sorted(referenced - valid_ids)
    errors = [f"Unknown citation [{number}]" for number in unknown]

    for sentence in re.split(r"(?<=[.!?])\s+", answer.strip()):
        sentence = sentence.strip()
        if (
            sentence
            and not re.search(r"\[\d+\]", sentence)
            and sentence != "I could not find sufficient evidence in the indexed sources."
        ):
            errors.append(f"Unsupported sentence (no citation): {sentence}")
    return errors


def extractive_answer(query: str, passages: list[tuple[Passage, float]]) -> str:
    if not passages:
        return "I could not find sufficient evidence in the indexed sources."
    sentences = []
    for number, (passage, _) in enumerate(passages[:3], start=1):
        text = passage.text.strip()
        if text and not text.endswith((".", "!", "?")):
            text += "."
        sentences.append(f"{text} [{number}]")
    return " ".join(sentences)
