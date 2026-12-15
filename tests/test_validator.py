from medlitrag.fallback_corpus import load_demo_passages
from medlitrag.generation.validator import extractive_answer, validate_citations


def test_validator_accepts_valid_citations():
    passages = [(passage, 1.0) for passage in load_demo_passages()[:3]]
    assert validate_citations("Hypertension is high pressure [1].", passages) == []


def test_validator_rejects_unknown_citation():
    passages = [(passage, 1.0) for passage in load_demo_passages()[:3]]
    assert validate_citations("Unsupported claim [99].", passages)


def test_validator_flags_uncited_sentence():
    passages = [(passage, 1.0) for passage in load_demo_passages()[:3]]
    errors = validate_citations("Hypertension is common [1]. It affects arteries.", passages)
    assert any("Sentence has no citation marker" in error for error in errors)


def test_validator_accepts_citations_after_sentence_punctuation():
    passages = [(passage, 1.0) for passage in load_demo_passages()[:3]]
    answer = "First claim. [1] Second claim. [1]"

    assert validate_citations(answer, passages) == []


def test_extractive_answer_cites_each_sentence_before_punctuation():
    passage = next(
        passage for passage in load_demo_passages() if passage.id == "genetics-alkaptonuria-1"
    )

    answer = extractive_answer("What is alkaptonuria?", [(passage, 1.0)])

    assert "tissues [1]. MedlinePlus Genetics reports" in answer
    assert "population [1]." in answer
    assert validate_citations(answer, [(passage, 1.0)]) == []
