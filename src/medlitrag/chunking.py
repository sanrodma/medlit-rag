import re

DOSAGE_OR_DRUG_SECTION = re.compile(
    r"\b(?:dosage|dosing|dose|drug monograph|medication guide|how to take)\b",
    re.IGNORECASE,
)


def is_excluded_section(section: str) -> bool:
    return bool(DOSAGE_OR_DRUG_SECTION.search(section or ""))


def chunk_section(
    document_id: str, title: str, section: str, text: str, max_chars: int = 1200
) -> list[str]:
    if is_excluded_section(section):
        return []
    words = text.split()
    chunks = []
    current = []
    current_length = 0
    for word in words:
        add_length = len(word) + 1
        if current and current_length + add_length > max_chars:
            chunks.append(" ".join(current))
            overlap = current[-8:] if len(current) > 8 else []
            current = overlap.copy()
            current_length = sum(len(item) + 1 for item in current)
        current.append(word)
        current_length += add_length
    if current:
        chunks.append(" ".join(current))
    return chunks
