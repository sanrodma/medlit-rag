import os

import gradio as gr
from medlitrag.generation.backends import OpenAICompatibleBackend
from medlitrag.pipeline import MedLitPipeline, SCOPE_STATEMENT
from medlitrag.safety import contains_identifier

HF_SPACE_MODE = bool(os.getenv("HF_SPACE_ID"))
try:
    import spaces
except ModuleNotFoundError:
    if HF_SPACE_MODE:
        raise

    def zero_gpu(function):
        return function
else:
    zero_gpu = spaces.GPU

try:
    from medlitrag.repository import REPOSITORY_URL
except ImportError:
    REPOSITORY_URL = ""


PIPELINE = MedLitPipeline()
BANNER = "RAG technology demonstration — not medical advice or a medical tool. Do not enter personal or health information."
LLM_PROVIDERS = [
    "Free extractive demo",
    "Local - LM Studio",
    "Local - Ollama",
    "Cloud - OpenAI",
    "Cloud - Claude via OpenAI-compatible gateway",
    "Custom OpenAI-compatible endpoint",
]
BASE_EXAMPLES = [
    "What is hypertension?",
    "What is migraine?",
    "What causes asthma?",
    "What is chronic kidney disease?",
    "What is rheumatoid arthritis?",
]
COMMON_EXAMPLES = [
    "What is type 2 diabetes?",
    "What is obesity?",
    "What is heart disease?",
    "What is cancer?",
    "What is a stroke?",
    "What is osteoarthritis?",
    "What is GERD?",
    "What is depression?",
    "What is COPD?",
    "What is coronary artery disease?",
]
RARE_EXAMPLES = [
    "What is Hutchinson-Gilford progeria syndrome?",
    "What is fibrodysplasia ossificans progressiva?",
    "What is alkaptonuria?",
    "What is Niemann-Pick disease type C?",
    "What is Gaucher disease?",
]
PROVIDER_DEFAULTS = {
    "Local - LM Studio": "http://127.0.0.1:1234/v1",
    "Local - Ollama": "http://127.0.0.1:11434/v1",
    "Cloud - OpenAI": "https://api.openai.com/v1",
    "Cloud - Claude via OpenAI-compatible gateway": "",
    "Custom OpenAI-compatible endpoint": "",
}
SOURCES = sorted({passage.source for passage in PIPELINE.retrieval.passages})
REPOSITORY_LINK = (
    f"[medlit-rag]({REPOSITORY_URL})"
    if REPOSITORY_URL
    else "The GitHub repository link is shown on the Hugging Face Space card."
)
YEARS = sorted(
    {passage.publication_year for passage in PIPELINE.retrieval.passages if passage.publication_year is not None},
    reverse=True,
)

CSS = """
.scope-page {max-width: 760px; margin: 6rem auto;}
.banner {background-color:#fff3cd !important; color:#111827 !important; border:2px solid #8a4b08; border-radius:.5rem; padding:1rem; font-size:1.05rem; font-weight:700;}
.banner * {color:#111827 !important;}
.guide {background-color:#e8f4ff !important; color:#102a43 !important; border:2px solid #005a9c !important; border-radius:.5rem; margin:.5rem 0 1rem;}
.guide * {color:#102a43 !important;}
.dark .chatbot .bot,
.dark .chatbot .bot .prose,
.dark .chatbot .bot .prose *,
[data-theme="dark"] .chatbot .bot,
[data-theme="dark"] .chatbot .bot .prose,
[data-theme="dark"] .chatbot .bot .prose * {
    color:#f9fafb !important;
}
.dark .chatbot .bot .prose a,
[data-theme="dark"] .chatbot .bot .prose a {
    color:#93c5fd !important;
    text-decoration:underline;
}
.dark .evidence-panel,
.dark .evidence-panel :not(a),
[data-theme="dark"] .evidence-panel,
[data-theme="dark"] .evidence-panel :not(a) {
    color:#f9fafb !important;
}
.dark .evidence-panel a,
[data-theme="dark"] .evidence-panel a {
    color:#93c5fd !important;
}
"""


@zero_gpu
def submit(message, history, retrieval_only, passage_count, provider, base_url, api_key, model, source, publication_year):
    if not message.strip():
        return history, "No evidence.", "No request submitted."
    if contains_identifier(message):
        result = PIPELINE.answer(message, retrieval_only=retrieval_only, passage_count=passage_count)
        history = history + [
            {"role": "assistant", "content": result.answer},
        ]
        return history, result.evidence_markdown, result.diagnostics

    if HF_SPACE_MODE:
        backend = PIPELINE.configure_backend("extractive")
    elif provider == "Free extractive demo":
        backend = PIPELINE.configure_backend("extractive")
    else:
        try:
            backend = PIPELINE.configure_backend(
                "openai-compatible",
                base_url=base_url,
                api_key=api_key,
                model=model,
            )
        except ValueError as exc:
            return history, "No evidence.", f"LLM configuration error: {exc}"
    selected_year = None if publication_year == "All" else int(publication_year)
    result = PIPELINE.answer(
        message,
        retrieval_only=retrieval_only,
        passage_count=passage_count,
        source=None if source == "All" else source,
        publication_year=selected_year,
        backend=backend,
    )
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": result.answer},
    ]
    return history, result.evidence_markdown, result.diagnostics


def discover_models(provider, base_url, api_key):
    if HF_SPACE_MODE:
        return (
            gr.update(choices=["free-extractive"], value="free-extractive"),
            "Hugging Face demo uses the free extractive backend; external model discovery is disabled.",
        )
    if provider == "Free extractive demo":
        return gr.update(choices=["free-extractive"], value="free-extractive"), "Free extractive backend selected."
    if not base_url.strip():
        return gr.update(choices=[], value=None), "Enter a compatible API base URL first."
    try:
        backend = OpenAICompatibleBackend(base_url, api_key)
        models = backend.discover_models()
    except (RuntimeError, ValueError) as exc:
        return gr.update(choices=[], value=None), str(exc)
    return (
        gr.update(choices=models, value=models[0] if models else None),
        f"Discovered {len(models)} model(s)." if models else "The endpoint returned no models.",
    )


def apply_provider(provider):
    return gr.update(value=PROVIDER_DEFAULTS.get(provider, "")), gr.update(choices=[], value=None)


def accept_scope(accepted):
    return gr.update(visible=not accepted), gr.update(visible=accepted)


def build_app():
    with gr.Blocks(title="MedLit RAG: a RAG demo over open health texts", css=CSS) as demo:
        with gr.Group(visible=True) as scope_page:
            with gr.Column(elem_classes=["scope-page"]):
                gr.Markdown("## Scope and acceptance")
                gr.Markdown(SCOPE_STATEMENT)
                accepted = gr.Checkbox(
                    label="I understand this, I accept that I use it at my own risk, and I release the author from liability to the extent the law allows."
                )
                continue_button = gr.Button("Continue", variant="primary", interactive=False)

        with gr.Column(visible=False) as chat_page:
            gr.Markdown(f"<div class='banner' role='note'>{BANNER}</div>")
            with gr.Accordion(
                "How to use and assess results",
                open=True,
                elem_classes=["guide"],
            ):
                gr.Markdown(
                    """
**Ask general questions** about the indexed sources. Do not enter personal or health information.
Use the suggested questions to see what this small demo corpus can answer.

**Read citations and references**
- Each `[n]` in the answer points to a numbered passage in the **Evidence** panel and a linked document in **References** below the answer.
- Check the linked source title and section against the specific claim. The section identifies the part of the article used; the link opens the source document.
- The passage text and its source details are also shown in the Evidence panel.

**Interpret the result carefully**
- Retrieval scores rank passages for this query. They are not probabilities, confidence scores, or measures of medical accuracy.
- A citation warning means the automatic checker could not find a citation marker for a sentence, or found an invalid citation number. It checks citation formatting, not whether a claim is medically true.
- The Hugging Face demo uses extractive answers from a small sample corpus. Missing or weak evidence means the demo may not answer well; verify claims in the linked source.

**Settings**
- Retrieval-only mode shows an extractive summary without a configured LLM.
- The Passages control limits how many matching passages are retrieved. Source and publication-year filters narrow the evidence set.
"""
                )
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="Chat",
                        height=430,
                        type="messages",
                        elem_classes=["chatbot"],
                    )
                    message = gr.Textbox(label="Question", lines=2, placeholder="Ask a general question from the indexed sources")
                    send = gr.Button("Submit", variant="primary")
                    gr.Markdown(
                        "Common-topic prompts cover conditions in U.S. and Mexican public-health data; they are "
                        "not ranked by search frequency. Rare-disease prompts are selected from NIH MedlinePlus "
                        "Genetics. Prevalence estimates vary by population and are not a definitive ranking. "
                        "[CDC/NCHS](https://www.cdc.gov/nchs/fastats/leading-causes-of-death.htm) · "
                        "[INEGI mortality data](https://www.inegi.org.mx/temas/mortalidad/) · "
                        "[MedlinePlus Genetics](https://medlineplus.gov/genetics/)"
                    )
                    gr.Examples(
                        examples=BASE_EXAMPLES + COMMON_EXAMPLES + RARE_EXAMPLES,
                        inputs=message,
                        label="Suggested questions",
                    )
                with gr.Column(scale=2):
                    evidence = gr.Markdown(
                        "## Evidence\nNo evidence yet.",
                        elem_classes=["evidence-panel"],
                    )
                    with gr.Accordion("Settings", open=False):
                        retrieval_only = gr.Checkbox(label="Retrieval-only mode")
                        passage_count = gr.Slider(1, 8, value=6, step=1, label="Passages")
                        provider = gr.Dropdown(
                            ["Free extractive demo"] if HF_SPACE_MODE else LLM_PROVIDERS,
                            value="Free extractive demo",
                            label="LLM backend",
                            interactive=not HF_SPACE_MODE,
                        )
                        if HF_SPACE_MODE:
                            gr.Markdown(
                                "Hugging Face mode uses the free extractive backend. Local endpoints cannot reach your "
                                "computer from the Space, and cloud/provider models can require credentials or paid "
                                "credits, so LLM selection and discovery are disabled here."
                            )
                        base_url = gr.Textbox(
                            value="",
                            label="OpenAI-compatible API base URL",
                            interactive=not HF_SPACE_MODE,
                            info=(
                                "Editable. The endpoint must expose /v1/models and /v1/chat/completions. "
                                "Local endpoints work only when this app runs on the same machine as the model. "
                                "On Hugging Face, localhost refers to the Space container. Claude requires an "
                                "OpenAI-compatible gateway; its native API is not OpenAI-compatible."
                            ),
                        )
                        api_key = gr.Textbox(
                            value="",
                            label="API key",
                            type="password",
                            info="Session-only; never stored by the demo.",
                            interactive=not HF_SPACE_MODE,
                        )
                        model = gr.Dropdown(
                            label="Model",
                            choices=["free-extractive"],
                            value="free-extractive",
                            allow_custom_value=True,
                            interactive=not HF_SPACE_MODE,
                        )
                        discover = gr.Button("Discover / refresh models", interactive=not HF_SPACE_MODE)
                        discovery_status = gr.Markdown("Free extractive backend selected.")
                        source = gr.Dropdown(["All"] + SOURCES, value="All", label="Source filter")
                        publication_year = gr.Dropdown(
                            ["All"] + [str(year) for year in YEARS],
                            value="All",
                            label="Publication year",
                        )
                    with gr.Accordion("Language", open=False):
                        gr.Markdown("English only. Spanish mode is disabled because source readiness has not been measured.")
                    diagnostics = gr.Textbox(label="Diagnostics", lines=3, interactive=False)
                    with gr.Accordion("About", open=False):
                        gr.Markdown(
                            "Current demo: BM25 retrieval with a lightweight lexical reranker and a built-in sample corpus. "
                            "The sample corpus does not include a published MedlinePlus/PMC snapshot. "
                            f"Source code: {REPOSITORY_LINK}\n\n"
                            + SCOPE_STATEMENT
                        )

        def update_continue(checked):
            return gr.update(interactive=bool(checked))

        accepted.change(update_continue, accepted, continue_button)
        continue_button.click(
            lambda: (gr.update(visible=False), gr.update(visible=True)),
            outputs=[scope_page, chat_page],
        )
        provider.change(apply_provider, provider, [base_url, model])
        discover.click(discover_models, [provider, base_url, api_key], [model, discovery_status])
        submit_inputs = [
            message,
            chatbot,
            retrieval_only,
            passage_count,
            provider,
            base_url,
            api_key,
            model,
            source,
            publication_year,
        ]
        send.click(submit, submit_inputs, [chatbot, evidence, diagnostics])
        message.submit(submit, submit_inputs, [chatbot, evidence, diagnostics])
    return demo


if __name__ == "__main__":
    build_app().launch()
