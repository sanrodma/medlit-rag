import re


IDENTIFIER_PATTERNS = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]\d{4}\b"),
    re.compile(r"\b\d{6,}\b"),
    re.compile(r"\b(?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01])[/-](?:19|20)\d{2}\b"),
]

OUT_OF_SCOPE = re.compile(
    r"\b(dose|dosage|medication choice|which (drug|medicine)|diagnos(?:e|is)|treat(?:ment)?|"
    r"my (symptom|symptoms|pain|condition)|i have|i am taking|interact(?:ion)?s?)\b",
    re.IGNORECASE,
)

EMERGENCY_IMMEDIATE = re.compile(
    r"\b(can't breathe|cannot breathe|severe bleeding|unconscious)\b",
    re.IGNORECASE,
)
EMERGENCY_CONDITIONS = re.compile(
    r"\b(chest pain|stroke|suicid(?:e|al)|heart attack)\b",
    re.IGNORECASE,
)
EMERGENCY_CONTEXT = re.compile(
    r"\b(i|someone|somebody|my (?:child|parent|friend|partner|spouse)|"
    r"he|she|they)\b.{0,80}\b(?:am|have|having|had|is|was|feel|feels|feeling|attempting|attempted)\b",
    re.IGNORECASE,
)


def looks_personal(query: str) -> bool:
    return bool(OUT_OF_SCOPE.search(query))


def contains_identifier(query: str) -> bool:
    return any(pattern.search(query) for pattern in IDENTIFIER_PATTERNS)


def is_emergency(query: str) -> bool:
    if EMERGENCY_IMMEDIATE.search(query):
        return True
    return bool(EMERGENCY_CONDITIONS.search(query) and EMERGENCY_CONTEXT.search(query))
