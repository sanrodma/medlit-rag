import re

from medlitrag.models import Passage


def validate_citations(answer: str, passages: list[tuple[Passage, float]]) -> list[str]:
    valid_ids = {str(number) for number in range(1, len(passages) + 1)}
    referenced = set(re.findall(r"\[(\d+)\]", answer))
    unknown = sorted(referenced - valid_ids)
    errors = [f"Unknown citation [{number}]" for number in unknown]

    normalized_answer = re.sub(
        r"([.!?])[ \t]*(\[\d+\](?:[ \t]*\[\d+\])*)([ \t]*)",
        lambda match: f" {match.group(2)}{match.group(1)}{match.group(3)}",
        answer,
    )
    for sentence in re.split(r"(?<=[.!?])\s+", normalized_answer.strip()):
        sentence = sentence.strip()
        if (
            sentence
            and not re.search(r"\[\d+\]", sentence)
            and sentence != "I could not find sufficient evidence in the indexed sources."
        ):
            errors.append(f"Sentence has no citation marker: {sentence}")
    return errors


def extractive_answer(query: str, passages: list[tuple[Passage, float]]) -> str:
    if not passages:
        return "I could not find sufficient evidence in the indexed sources."
    cited_sentences = []
    for number, (passage, _) in enumerate(passages[:3], start=1):
        for sentence in re.split(r"(?<=[.!?])\s+", passage.text.strip()):
            sentence = sentence.strip()
            if not sentence:
                continue
            punctuation = sentence[-1] if sentence[-1] in ".!?" else "."
            body = sentence[:-1].rstrip() if sentence[-1] in ".!?" else sentence
            cited_sentences.append(f"{body} [{number}]{punctuation}")
    return " ".join(cited_sentences)
