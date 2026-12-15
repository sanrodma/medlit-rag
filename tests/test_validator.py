from medlitrag.fallback_corpus import load_demo_passages
from medlitrag.generation.validator import validate_citations


def test_validator_accepts_valid_citations():
    passages = [(passage, 1.0) for passage in load_demo_passages()[:3]]
    assert validate_citations("Hypertension is high pressure [1].", passages) == []


def test_validator_rejects_unknown_citation():
    passages = [(passage, 1.0) for passage in load_demo_passages()[:3]]
    assert validate_citations("Unsupported claim [99].", passages)


def test_validator_flags_uncited_sentence():
    passages = [(passage, 1.0) for passage in load_demo_passages()[:3]]
    errors = validate_citations("Hypertension is common [1]. It affects arteries.", passages)
    assert any("Unsupported sentence" in error for error in errors)
