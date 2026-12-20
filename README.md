---
title: MedLit RAG
emoji: "\U0001F9EC"
colorFrom: blue
colorTo: blue
sdk: gradio
sdk_version: "5.50.0"
python_version: "3.12"
app_file: app.py
pinned: false
---

# MedLit RAG

MedLit RAG is a technical retrieval-augmented generation demonstration. Its
runtime loads a pinned MedlinePlus/Genetics/PMC snapshot when configured and
otherwise displays an explicitly labelled 21-passage fixture corpus.

## Scope and limitations

This is a technical demonstration of retrieval-augmented generation: it retrieves and summarises published open text with citations to show how the method works. It is not medical advice, consultation, diagnosis or treatment, it has no clinician-patient relationship with any user, it has not been clinically validated, and it may be wrong or out of date. It is a portfolio project, not a product, and it is non-commercial.

## Acceptable use

Nothing the demo shows is medical advice, and the author is not furnishing medical,
legal or other professional advice.

Each user is solely responsible for how they use the outputs.

You may not use this demo, its code, its data or its outputs:

- for clinical use, meaning to diagnose, treat, monitor or make decisions about the
  health or care of any person, including in research studies;
- to make automated decisions that affect a person's health, safety or legal rights;
- to claim medical, legal or other professional expertise, or to present outputs as
  professional advice;
- to enter, infer or reveal personal, patient or other sensitive information about
  any individual;
- to present AI-generated output as written by a human or by a professional;
- to bypass the demo's safety checks or refusals.

If you think you or someone else has a medical emergency, call your local emergency
number. This demo is provided as is, with no warranty.

The author may change, suspend or withdraw the demo, the code and the dataset at
any time without notice.

See [DISCLAIMER.md](DISCLAIMER.md) for the full acceptable-use terms.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m medlitrag.app
```

Open <http://127.0.0.1:7860>.

## Commands

```powershell
medlit-ingest
medlit-index
medlit-evaluate
medlit-coverage --snapshot data\snapshots\<version>
medlit-spanish-readiness --snapshot data\snapshots\<version>
medlit-publish --snapshot data\snapshots\<version>
pytest
```

Corpus fetching requires `MEDLIT_CONTACT_EMAIL`; an NCBI key is optional and is
read only from `NCBI_API_KEY`. Start with
`medlit-ingest --draft-map --stage fetch`, review the generated
`config/topic_map.yaml`, and set `approved: true` only after human review.
Fetch/build will refuse an absent or unapproved map. `--stage build --snapshot
data\raw` is offline and writes a versioned snapshot under `data\snapshots`.
Publishing requires `HF_TOKEN`; `medlit-publish` uploads only a completed
snapshot and prints its commit. Pin that 40-character commit in
`config/default.yaml` before deploying the Space. Raw files and snapshots are
ignored by git and are not staged for the Space.

Ingestion and corpus filters use an offline deterministic hash-vector stand-in;
no external model is downloaded or used. No quality figures are reported for
this phase. The demo keeps the 21-passage corpus as a fixture and labelled
fallback. The hosted answer remains extractive. See [DISCLAIMER.md](DISCLAIMER.md).

## Models used

| Name | Revision | Licence | Source URL | Date read |
|---|---|---|---|---|
| Deterministic SHA-256 token-hash dense stand-in | built-in | Project code | https://github.com/sanrodma/medlit-rag | Not applicable |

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
