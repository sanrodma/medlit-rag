import os

import gradio as gr

from medlitrag.generation.backends import OpenAICompatibleBackend
from medlitrag.pipeline import SCOPE_STATEMENT, MedLitPipeline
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

    def zero_gpu(function):
        return spaces.GPU(duration=5)(function)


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
HAS_SPANISH = any(passage.language == "es" for passage in PIPELINE.retrieval.passages)
REPOSITORY_LINK = (
    f"[medlit-rag]({REPOSITORY_URL})"
    if REPOSITORY_URL
    else "The GitHub repository link is shown on the Hugging Face Space card."
)
YEARS = sorted(
    {
        passage.publication_year
        for passage in PIPELINE.retrieval.passages
        if passage.publication_year is not None
    },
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
"""


@zero_gpu
def submit(
    message,
    history,
    retrieval_only,
    passage_count,
    provider,
    base_url,
    api_key,
    model,
    source,
    publication_year,
    language="en",
):
    if not message.strip():
        return history, "No request submitted."
    if contains_identifier(message):
        result = PIPELINE.answer(
            message, retrieval_only=retrieval_only, passage_count=passage_count
        )
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": result.answer},
        ]
        return history, result.diagnostics

    backend = None
    if not retrieval_only:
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
                error = f"LLM configuration error: {exc}"
                history = history + [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": error},
                ]
                return history, error
    selected_year = None if publication_year == "All" else int(publication_year)
    result = PIPELINE.answer(
        message,
        retrieval_only=retrieval_only,
        passage_count=passage_count,
        source=None if source == "All" else source,
        publication_year=selected_year,
        language=language if language in {"en", "es"} else None,
        backend=backend,
    )
    response = result.answer
    if retrieval_only and result.diagnostics.startswith("stage=retrieval_only"):
        response = (
            f"{result.evidence_markdown}\n\n---\n\n"
            "**Method note:** This is deterministic lexical retrieval and evidence display. "
            "No LLM or generative AI model was used."
        )
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": response},
    ]
    return history, result.diagnostics


def toggle_controls(panel_visible):
    panel_visible = not bool(panel_visible)
    label = "Hide settings and information" if panel_visible else "Show settings and information"
    return gr.update(visible=panel_visible), gr.update(value=label), panel_visible


def discover_models(provider, base_url, api_key):
    if HF_SPACE_MODE:
        return (
            gr.update(choices=["free-extractive"], value="free-extractive"),
            "Hugging Face demo uses the free extractive backend; external model discovery is disabled.",
        )
    if provider == "Free extractive demo":
        return gr.update(
            choices=["free-extractive"], value="free-extractive"
        ), "Free extractive backend selected."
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
                gr.Markdown("[Read the disclaimer and acceptable-use terms](DISCLAIMER.md).")
                accepted = gr.Checkbox(
                    label="I understand this, I accept that I use it at my own risk, and I release the author from liability to the extent the law allows."
                )
                continue_button = gr.Button("Continue", variant="primary", interactive=False)

        with gr.Column(visible=False) as chat_page:
            gr.Markdown(f"**{PIPELINE.corpus_status}**")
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
- In retrieval-only mode, the chat shows the retrieved passages with numbered citations and source links.
- In LLM mode, each `[n]` in the answer maps to a source in **References** below it; links identify the document and section used.
- Check the linked source title and section against the specific claim. The section identifies the part of the article used; the link opens the source document.
- Hide or show the settings and information panel with the button above the chat; it is open by default and hiding it expands the chat.

**Interpret the result carefully**
- Retrieval scores rank passages for this query. They are not probabilities, confidence scores, or measures of medical accuracy.
- A citation warning means the automatic checker could not find a citation marker for a sentence, or found an invalid citation number. It checks citation formatting, not whether a claim is medically true.
- The Hugging Face demo uses extractive answers from a small sample corpus. Missing or weak evidence means the demo may not answer well; verify claims in the linked source.

**Settings**
- Retrieval-only mode shows retrieved evidence; it uses deterministic lexical retrieval and does not call an LLM. A configured LLM, when available, generates an augmented answer.
- The Passages control limits how many matching passages are retrieved. Source and publication-year filters narrow the evidence set.
"""
                )
            panel_visible = gr.State(True)
            panel_toggle = gr.Button("Hide settings and information")
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="Chat",
                        height=430,
                        type="messages",
                        elem_classes=["chatbot"],
                    )
                    message = gr.Textbox(
                        label="Question",
                        lines=2,
                        placeholder="Ask a general question from the indexed sources",
                    )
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
                with gr.Column(scale=2, elem_classes=["controls-panel"]) as controls_panel:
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
                        discover = gr.Button(
                            "Discover / refresh models", interactive=not HF_SPACE_MODE
                        )
                        discovery_status = gr.Markdown("Free extractive backend selected.")
                        source = gr.Dropdown(["All"] + SOURCES, value="All", label="Source filter")
                        publication_year = gr.Dropdown(
                            ["All"] + [str(year) for year in YEARS],
                            value="All",
                            label="Publication year",
                        )
                    with gr.Accordion("Language", open=False):
                        if HAS_SPANISH:
                            language_filter = gr.Dropdown(
                                choices=[("English", "en")]
                                + ([("Spanish", "es")] if PIPELINE.spanish_enabled else []),
                                value="en",
                                label="Answer language",
                                info=(
                                    "Spanish uses only its passing Spanish source partition."
                                    if PIPELINE.spanish_enabled
                                    else f"Spanish is disabled: {PIPELINE.spanish_reason}"
                                ),
                            )
                        else:
                            language_filter = None
                            gr.Markdown(
                                "English only. Spanish mode is disabled because this corpus has no "
                                "Spanish passages or has not passed readiness."
                            )
                    diagnostics = gr.Textbox(label="Diagnostics", lines=3, interactive=False)
                    with gr.Accordion("About", open=False):
                        gr.Markdown(
                            "## Acceptable use\n\n"
                            "Nothing the demo shows is medical advice, and the author is not furnishing "
                            "medical, legal or other professional advice.\n\n"
                            "Each user is solely responsible for how they use the outputs.\n\n"
                            "You may not use this demo, its code, its data or its outputs:\n\n"
                            "- for clinical use, meaning to diagnose, treat, monitor or make decisions "
                            "about the health or care of any person, including in research studies;\n"
                            "- to make automated decisions that affect a person's health, safety or legal "
                            "rights;\n"
                            "- to claim medical, legal or other professional expertise, or to present "
                            "outputs as professional advice;\n"
                            "- to enter, infer or reveal personal, patient or other sensitive information "
                            "about any individual;\n"
                            "- to present AI-generated output as written by a human or by a professional;\n"
                            "- to bypass the demo's safety checks or refusals.\n\n"
                            "If you think you or someone else has a medical emergency, call your local "
                            "emergency number. This demo is provided as is, with no warranty.\n\n"
                            "The author may change, suspend or withdraw the demo, the code and the dataset "
                            "at any time without notice.\n\n"
                            "## Model and data card\n\n"
                            f"{PIPELINE.corpus_status}\n\n"
                            "Sources and licences: MedlinePlus health topics and Genetics summaries "
                            "are U.S. federal public domain with attribution; PMC Open Access records "
                            "are CC0 or CC BY only with per-record attribution. No external model is used; "
                            "retrieval uses a deterministic built-in hash-vector stand-in. No quality "
                            "figures are reported for this phase.\n\n"
                            f"Intended use: technical RAG demonstration only. Out of scope: clinical "
                            "use, personal or sensitive information, and individual health advice.\n\n"
                            f"Source code: {REPOSITORY_LINK}\n\n{SCOPE_STATEMENT}"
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
        panel_toggle.click(
            toggle_controls,
            inputs=panel_visible,
            outputs=[controls_panel, panel_toggle, panel_visible],
        )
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
        if language_filter is not None:
            submit_inputs.append(language_filter)
        send.click(submit, submit_inputs, [chatbot, diagnostics])
        message.submit(submit, submit_inputs, [chatbot, diagnostics])
    return demo


if __name__ == "__main__":
    build_app().launch()
