---
license: other
---

# MedLit RAG Corpus Snapshot

This dataset contains versioned MedlinePlus, MedlinePlus Genetics and licence-
filtered PubMed Central Open Access records for a technical RAG demonstration.

## Scope and limitations

This is a technical demonstration of retrieval-augmented generation: it retrieves
and summarises published open text with citations to show how the method works.
It is not medical advice, consultation, diagnosis or treatment, it has no
clinician-patient relationship with any user, it has not been clinically validated,
and it may be wrong or out of date. It is a portfolio project, not a product, and
it is non-commercial.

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

## Licence and attribution

MedlinePlus health topics and Genetics summaries are U.S. federal public-domain
content with source attribution. PMC article versions are included only when
their bucket metadata records CC0 or CC BY and they are not author manuscripts.
Other licences are rejected. Source names, authors, titles, journal, PMCID,
article version, licence link and retrieval date remain attached to passages.

The published snapshot README and `manifest.json` provide the exact snapshot
counts and retrieval dates. This repository does not include raw data or a
published snapshot until the author approves the topic map and publishes one.

## Models used

| Name | Revision | Licence | Source | Date read |
|---|---|---|---|---|
| Deterministic SHA-256 token-hash dense stand-in | built-in | Project code | https://github.com/sanrodma/medlit-rag | Not applicable |

No external model is used. No corpus quality figures are reported at this phase.

The source set is retrieved from the MedlinePlus daily XML files, Genetics data
files and PMC Open Access dataset. Per-snapshot retrieval dates, counts and
licence histograms are in `manifest.json`.
