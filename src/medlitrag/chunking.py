import re
from collections.abc import Iterable

DEFAULT_EXCLUDED_SECTION_WORDS = (
    "dose",
    "dosage",
    "dosing",
    "drug",
    "drugs",
    "medication",
    "medications",
    "pharmacolog",
)


def is_excluded_section(
    section: str,
    excluded_words: Iterable[str] = DEFAULT_EXCLUDED_SECTION_WORDS,
) -> bool:
    normalized = (section or "").casefold()
    words = re.findall(r"[a-z]+", normalized)
    return any(
        word.startswith(term.casefold())
        if term.casefold() == "pharmacolog"
        else word == term.casefold()
        for word in words
        for term in excluded_words
    )


def chunk_section(
    document_id: str,
    title: str,
    section: str,
    text: str,
    max_chars: int = 1200,
    excluded_words: Iterable[str] = DEFAULT_EXCLUDED_SECTION_WORDS,
) -> list[str]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if is_excluded_section(section, excluded_words):
        return []
    sentences = re.findall(r".+?(?:[.!?](?=\s|$)|$)", " ".join(text.split()))
    chunks: list[str] = []
    current = ""
    for sentence in (item.strip() for item in sentences):
        if not sentence:
            continue
        if len(sentence) > max_chars:
            words = sentence.split()
            parts: list[str] = []
            fragment = ""
            for word in words:
                candidate = f"{fragment} {word}".strip()
                if fragment and len(candidate) > max_chars:
                    parts.append(fragment)
                    fragment = word
                else:
                    fragment = candidate
            if fragment:
                parts.append(fragment)
        else:
            parts = [sentence]
        for part in parts:
            candidate = f"{current} {part}".strip()
            if current and len(candidate) > max_chars:
                chunks.append(current)
                current = part
            else:
                current = candidate
    if current:
        chunks.append(current)
    return chunks
