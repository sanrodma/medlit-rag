from unittest.mock import patch
from urllib.error import URLError

import pytest

from medlitrag.app import COMMON_EXAMPLES, RARE_EXAMPLES, submit, toggle_controls
from medlitrag.eval.run_eval import is_abstention
from medlitrag.generation.backends import OpenAICompatibleBackend
from medlitrag.pipeline import MedLitPipeline


def test_answerable_question_has_citation():
    result = MedLitPipeline().answer("What is hypertension?")
    assert "[" in result.answer
    assert "Deterministic extractive response" in result.answer
    assert "AI-generated, may be wrong" not in result.answer


def test_personal_question_is_refused():
    result = MedLitPipeline().answer("What dose should I take?")
    assert "does not answer" in result.answer


def test_identifier_is_not_sent_to_retrieval_or_generation():
    pipeline = MedLitPipeline()

    def fail_if_retrieved(*args, **kwargs):
        raise AssertionError("Identifier-bearing request reached retrieval")

    pipeline.retrieval.retrieve = fail_if_retrieved
    result = pipeline.answer("Email test@example.com to discuss hypertension")

    assert result.diagnostics.startswith("stage=identifier_refusal")
    assert "not sent" in result.answer


def test_source_and_year_filters_are_applied():
    result = MedLitPipeline().answer(
        "What is hypertension?",
        source="MedlinePlus",
        publication_year=1900,
    )

    assert result.diagnostics.startswith("stage=abstention")
    assert result.evidence_markdown == "No passages retrieved."


def test_retrieval_only_mode_returns_a_cited_summary():
    result = MedLitPipeline().answer("What is hypertension?", retrieval_only=True)
    assert "retrieval-only summary" in result.answer.lower()
    assert "force of blood against the artery walls" in result.answer
    assert "[1]" in result.answer
    assert "References:" in result.answer
    assert "no LLM or generative AI model was used" in result.answer


def test_llm_failure_falls_back_to_cited_retrieval_summary():
    pipeline = MedLitPipeline()
    backend = pipeline.configure_backend(
        "openai-compatible",
        "http://127.0.0.1:1234",
        model="local-model",
    )
    with patch("medlitrag.generation.backends.urlopen", side_effect=URLError("connection failed")):
        result = pipeline.answer("What is hypertension?", backend=backend)

    assert result.diagnostics.startswith("stage=llm_fallback")
    assert "retrieval-only summary is shown instead" in result.answer.lower()
    assert "force of blood against the artery walls" in result.answer
    assert "[1]" in result.answer
    assert "no LLM-generated answer is included" in result.answer
    assert "AI-generated, may be wrong" not in result.answer


@pytest.mark.parametrize("question", COMMON_EXAMPLES + RARE_EXAMPLES)
def test_new_suggested_questions_have_indexed_evidence(question):
    result = MedLitPipeline().answer(question, retrieval_only=True)
    assert result.diagnostics.startswith("stage=retrieval_only")
    assert result.evidence_markdown != "No passages retrieved."


def test_suggested_question_counts_match_requested_sets():
    assert len(COMMON_EXAMPLES) == 10
    assert len(RARE_EXAMPLES) == 5


def test_alkaptonuria_answer_excludes_weak_matches_and_links_the_cited_source():
    result = MedLitPipeline().answer("What is alkaptonuria?")

    assert "Rheumatoid arthritis" not in result.answer
    assert "Hypertension means" not in result.answer
    assert "Citation warning" not in result.answer
    assert "tissues [1]." in result.answer
    assert (
        "[1] MedlinePlus Genetics — [Alkaptonuria]"
        "(https://medlineplus.gov/genetics/condition/alkaptonuria/); "
        "section: Description and Frequency."
    ) in result.answer


def test_app_exposes_a_result_assessment_guide():
    from medlitrag.app import build_app

    app = build_app()
    components = app.config["components"]

    scope_index = next(
        index
        for index, component in enumerate(components)
        if component.get("type") == "markdown"
        and "Scope and acceptance" in str(component.get("props", {}).get("value", ""))
    )
    banner_index = next(
        index
        for index, component in enumerate(components)
        if component.get("type") == "markdown"
        and "RAG technology demonstration" in str(component.get("props", {}).get("value", ""))
    )
    guide_index = next(
        index
        for index, component in enumerate(components)
        if component.get("props", {}).get("label") == "How to use and assess results"
    )
    hidden_app_index = next(
        index
        for index, component in enumerate(components)
        if component.get("type") == "column" and component.get("props", {}).get("visible") is False
    )

    assert components[0]["type"] == "group"
    assert components[0]["props"]["visible"] is True
    assert components[hidden_app_index]["props"]["visible"] is False
    assert scope_index < hidden_app_index < banner_index < guide_index
    assert components[guide_index]["type"] == "accordion"
    assert components[guide_index]["props"]["open"] is True
    assert "color:#f9fafb !important" in app.config["css"]
    assert "color:#93c5fd !important" in app.config["css"]
    controls_panel = next(
        component
        for component in components
        if component.get("type") == "column"
        and "controls-panel" in component.get("props", {}).get("elem_classes", [])
    )
    assert controls_panel["props"]["visible"] is True
    assert any(
        component.get("type") == "button"
        and component.get("props", {}).get("value") == "Hide settings and information"
        for component in components
    )
    assert not any(
        component.get("type") == "markdown"
        and component.get("props", {}).get("elem_classes") == ["evidence-panel"]
        for component in components
    )


def test_scope_refusal_counts_as_expected_abstention():
    result = MedLitPipeline().answer("What is my diagnosis?")
    assert is_abstention(result)


def test_retrieval_only_has_no_gpu_call():
    result = MedLitPipeline().answer("What is asthma?", retrieval_only=True)
    assert "gpu_seconds=0" in result.diagnostics


def test_default_backend_is_free_extractive():
    pipeline = MedLitPipeline()
    assert pipeline.backend.name == "local-extractive"


def test_request_backend_configuration_does_not_mutate_shared_default():
    pipeline = MedLitPipeline()
    request_backend = pipeline.configure_backend(
        "openai-compatible",
        "http://127.0.0.1:1234",
        api_key="session-only-key",
        model="test-model",
    )

    assert request_backend.name == "openai-compatible"
    assert request_backend.api_key == "session-only-key"
    assert pipeline.backend.name == "local-extractive"


def test_huggingface_mode_forces_free_backend(monkeypatch):
    import medlitrag.app as app

    monkeypatch.setattr(app, "HF_SPACE_MODE", True)
    with patch.object(
        app.PIPELINE, "configure_backend", wraps=app.PIPELINE.configure_backend
    ) as configure:
        history, diagnostics = submit(
            "What is hypertension?",
            [],
            False,
            6,
            "Cloud - OpenAI",
            "https://api.openai.com/v1",
            "do-not-use",
            "model-id",
            "All",
            "All",
        )

    configure.assert_called_once_with("extractive")
    assert len(history) == 2
    assert "stage=generation" in diagnostics


def test_retrieval_only_chat_displays_evidence_and_deterministic_note():
    import medlitrag.app as app

    with patch.object(app.PIPELINE, "configure_backend") as configure:
        history, diagnostics = submit(
            "What is hypertension?",
            [],
            True,
            6,
            "Cloud - OpenAI",
            "",
            "",
            "unused-model",
            "All",
            "All",
        )

    configure.assert_not_called()
    assistant_response = history[-1]["content"]
    assert assistant_response.startswith("## Evidence")
    assert "Hypertension" in assistant_response
    assert "No LLM or generative AI model was used" in assistant_response
    assert "AI-generated, may be wrong" not in assistant_response
    assert diagnostics.startswith("stage=retrieval_only")


def test_selected_local_llm_response_is_shown_in_chat(monkeypatch):
    import medlitrag.app as app

    backend = OpenAICompatibleBackend("http://127.0.0.1:1234", model="local-model")
    generated_answer = "Hypertension is persistently elevated blood pressure [1]."

    monkeypatch.setattr(app, "HF_SPACE_MODE", False)
    with (
        patch.object(backend, "generate", return_value=generated_answer),
        patch.object(app.PIPELINE, "configure_backend", return_value=backend) as configure,
    ):
        history, diagnostics = submit(
            "What is hypertension?",
            [],
            False,
            6,
            "Local - LM Studio",
            "http://127.0.0.1:1234/v1",
            "",
            "local-model",
            "All",
            "All",
        )

    configure.assert_called_once_with(
        "openai-compatible",
        base_url="http://127.0.0.1:1234/v1",
        api_key="",
        model="local-model",
    )
    assistant_response = history[-1]["content"]
    assert generated_answer in assistant_response
    assert "AI-generated, may be wrong." in assistant_response
    assert diagnostics.startswith("stage=generation")


def test_right_panel_can_be_hidden_and_restored():
    hidden_panel, show_button, hidden_state = toggle_controls(True)
    assert hidden_panel["visible"] is False
    assert show_button["value"] == "Show settings and information"
    assert hidden_state is False

    visible_panel, hide_button, visible_state = toggle_controls(hidden_state)
    assert visible_panel["visible"] is True
    assert hide_button["value"] == "Hide settings and information"
    assert visible_state is True
