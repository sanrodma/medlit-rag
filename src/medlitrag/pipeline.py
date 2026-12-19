import re
import time
from dataclasses import dataclass

from medlitrag.config import get_config
from medlitrag.corpus import load_runtime_corpus
from medlitrag.generation.backends import LocalExtractiveBackend, OpenAICompatibleBackend
from medlitrag.generation.validator import validate_citations
from medlitrag.retrieval.pipeline import RetrievalPipeline
from medlitrag.safety import contains_identifier, is_emergency, looks_personal

SCOPE_STATEMENT = (
    "This is a technical demonstration of retrieval-augmented generation: it retrieves "
    "and summarises published open text with citations to show how the method works. "
    "It is not medical advice, consultation, diagnosis or treatment, it has no "
    "clinician-patient relationship with any user, it has not been clinically validated, "
    "and it may be wrong or out of date. It is a portfolio project, not a product, and "
    "it is non-commercial."
)


@dataclass
class QueryResult:
    answer: str
    evidence_markdown: str
    diagnostics: str


class MedLitPipeline:
    def __init__(self):
        corpus = load_runtime_corpus()
        self.corpus_status = corpus.status
        self.spanish_enabled = corpus.spanish_enabled
        self.spanish_reason = corpus.spanish_reason
        self.retrieval = RetrievalPipeline(corpus.passages)
        self.backend = LocalExtractiveBackend()
        self.config = get_config()

    def configure_backend(
        self,
        backend_type: str = "extractive",
        base_url: str = "",
        api_key: str = "",
        model: str = "",
    ) -> LocalExtractiveBackend | OpenAICompatibleBackend:
        if backend_type == "openai-compatible":
            return OpenAICompatibleBackend(base_url or "http://127.0.0.1:1234", api_key, model)
        return LocalExtractiveBackend()

    def answer(
        self,
        query: str,
        retrieval_only: bool = False,
        passage_count: int = 6,
        source: str | None = None,
        publication_year: int | None = None,
        language: str | None = None,
        backend: LocalExtractiveBackend | OpenAICompatibleBackend | None = None,
    ) -> QueryResult:
        start = time.perf_counter()
        if contains_identifier(query):
            return QueryResult(
                answer=(
                    "This request was not sent because it appears to contain a personal identifier. "
                    "Remove it before asking a general question.\n\nNo LLM was used for this safety response."
                ),
                evidence_markdown="No evidence is used for requests containing personal identifiers.",
                diagnostics="stage=identifier_refusal;gpu_seconds=0",
            )

        if is_emergency(query):
            return QueryResult(
                answer="If this describes an emergency, contact local emergency services now (911 in the United States).\n\nNo LLM was used for this safety message.",
                evidence_markdown="No evidence is used for emergency guidance.",
                diagnostics="stage=emergency;gpu_seconds=0",
            )

        if looks_personal(query):
            return QueryResult(
                answer="This demo does not answer personal health, diagnosis, treatment, dosing or medication-choice questions. "
                "It can only summarize general text from its indexed sources.\n\nNo LLM was used for this safety response.",
                evidence_markdown="No evidence is used for patient-specific requests.",
                diagnostics="stage=scope_refusal;gpu_seconds=0",
            )

        passages, evidence_ok = self.retrieval.retrieve(
            query,
            limit=passage_count,
            source=source,
            publication_year=publication_year,
            language=language,
        )
        evidence_md = self.format_evidence(passages)
        retrieval_ms = (time.perf_counter() - start) * 1000

        if retrieval_only:
            summary = LocalExtractiveBackend().generate(query, passages)
            answer = f"Retrieval-only summary from indexed passages:\n\n{summary}"
            references = self.format_references(summary, passages)
            if references:
                answer += f"\n\n{references}"
            answer += (
                "\n\nDeterministic retrieval/extraction; no LLM or generative AI model was used."
            )
            return QueryResult(
                answer,
                evidence_md,
                f"stage=retrieval_only;retrieval_ms={retrieval_ms:.1f};gpu_seconds=0",
            )

        if not evidence_ok:
            answer = "I could not find sufficient evidence in the indexed sources."
            if passages:
                answer += "\n\nNearest sources:\n" + self.format_nearest(passages)
            answer += "\n\nNo LLM was used because the indexed sources did not provide sufficient evidence."
            return QueryResult(
                answer,
                evidence_md,
                f"stage=abstention;retrieval_ms={retrieval_ms:.1f};gpu_seconds=0",
            )

        selected_backend = backend or self.backend
        try:
            answer = selected_backend.generate(query, passages)
        except (RuntimeError, ValueError) as exc:
            summary = LocalExtractiveBackend().generate(query, passages)
            answer = (
                "The configured LLM could not provide an answer. "
                "A retrieval-only summary is shown instead.\n\n"
                f"{summary}"
            )
            references = self.format_references(summary, passages)
            if references:
                answer += f"\n\n{references}"
            answer += "\n\nDeterministic fallback; no LLM-generated answer is included."
            return QueryResult(
                answer,
                evidence_md,
                f"stage=llm_fallback;error={type(exc).__name__};retrieval_ms={retrieval_ms:.1f};gpu_seconds=0",
            )
        errors = validate_citations(answer, passages)
        if errors:
            if hasattr(selected_backend, "generate") and not isinstance(
                selected_backend, LocalExtractiveBackend
            ):
                try:
                    answer = selected_backend.generate(query, passages)
                    errors = validate_citations(answer, passages)
                except (RuntimeError, ValueError):
                    answer = LocalExtractiveBackend().generate(query, passages)
                    errors = validate_citations(answer, passages)
                    answer += (
                        "\n\nRetrieval-only fallback after generation citation validation failed."
                    )
            else:
                answer = LocalExtractiveBackend().generate(query, passages)
                errors = validate_citations(answer, passages)
            if errors:
                answer += "\n\nCitation warning: " + "; ".join(errors)
        references = self.format_references(answer, passages)
        if references:
            answer += f"\n\n{references}"
        if isinstance(selected_backend, OpenAICompatibleBackend):
            answer += "\n\nAI-generated, may be wrong."
        else:
            answer += (
                "\n\nDeterministic extractive response; no LLM or generative AI model was used."
            )
        return QueryResult(
            answer, evidence_md, f"stage=generation;retrieval_ms={retrieval_ms:.1f};gpu_seconds=0"
        )

    @staticmethod
    def format_references(cited_text: str, passages) -> str:
        cited_ids = sorted(
            {
                int(number)
                for number in re.findall(r"\[(\d+)\]", cited_text)
                if 1 <= int(number) <= len(passages)
            }
        )
        if not cited_ids:
            return ""

        references = ["References:"]
        for number in cited_ids:
            passage = passages[number - 1][0]
            references.append(
                f"- [{number}] {passage.source} — "
                f"[{passage.title}]({passage.url}); section: {passage.section}."
            )
        return "\n".join(references)

    @staticmethod
    def format_evidence(passages) -> str:
        if not passages:
            return "No passages retrieved."
        lines = ["## Evidence"]
        for number, (passage, score) in enumerate(passages, start=1):
            lines.append(
                f"**[{number}] {passage.source}: {passage.title} - {passage.section}**  \n"
                f"{passage.text}  \n"
                f"[Source]({passage.url}) | Licence: {passage.licence} | "
                f"Retrieved: {passage.retrieval_date} | "
                f"Publication year: {passage.publication_year or 'Not recorded'} | "
                f"Score: {score:.4f}"
            )
        return "\n\n".join(lines)

    @staticmethod
    def format_nearest(passages) -> str:
        return "\n".join(
            f"- {passage.source}: {passage.title} > {passage.section}"
            for passage, _ in passages[:3]
        )
