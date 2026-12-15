---
title: MedLit RAG
emoji: "\U0001F9EC"
colorFrom: blue
colorTo: blue
sdk: gradio
sdk_version: "5.50.0"
app_file: app.py
pinned: false
---

# MedLit RAG

MedLit RAG is a prototype of a retrieval-augmented generation demonstration. The current build uses a small built-in sample corpus; it does not yet ship a full MedlinePlus/PMC corpus snapshot. It is not a medical tool and is not for any health decision.

## Scope and limitations

This is a technical demonstration of retrieval-augmented generation: it retrieves and summarises published open text with citations to show how the method works. It is not medical advice, consultation, diagnosis or treatment, it has no clinician-patient relationship with any user, it has not been clinically validated, and it may be wrong or out of date. It is a portfolio project, not a product, and it is non-commercial.

## Quick start

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev]"
python -m medlitrag.app
```

Open <http://127.0.0.1:7860>.

## Commands

```powershell
medlit-ingest
medlit-index
medlit-evaluate
pytest
```

`medlit-ingest` currently reports that live ingestion is not implemented. Full
MedlinePlus/PMC acquisition, dense retrieval, Spanish support and model-based
ZeroGPU generation described by the FRD are not yet implemented. The hosted
extractive answer function is ZeroGPU-decorated to run on a free ZeroGPU Space;
it does not load a model or call a paid inference provider. See
[DISCLAIMER.md](DISCLAIMER.md).

## Hugging Face and LLM configuration

The Hugging Face demo uses the free extractive backend by default and makes no
paid LLM calls. Local runs can use LM Studio (`http://127.0.0.1:1234/v1`) or
Ollama (`http://127.0.0.1:11434/v1`); OpenAI and Claude-compatible gateways are
configurable in Settings. Claude requires a gateway exposing the OpenAI
`/v1/models` and `/v1/chat/completions` endpoints. Model discovery uses
`/v1/models`. API keys are session-only. The Hugging Face deployment stages
only the runtime package and required metadata; GitHub Actions adds a link to
the source repository. Local model requests allow up to three minutes and 4096
output tokens for slower reasoning models. If generation still returns no
usable answer or the model is unavailable, the chat shows a cited extractive
summary of the retrieved passages.
