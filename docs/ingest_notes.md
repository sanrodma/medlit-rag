# Phase 2 ingestion source notes

Source formats were checked against the live public files and descriptions on
2026-12-19. No corpus fetch was run as part of this implementation.

## Existing components reused

The ingestion pipeline reuses the existing `Passage` model, sentence-bounded
`chunk_section` helper, condition tiers, configuration, and app retrieval
pipeline. The previous 21 passages remain as a labelled fallback. New fetch,
parse, snapshot, coverage, readiness and publishing code is separated from the
Space runtime; only the runtime corpus loader is staged to the Space. Offline
parser tests use synthetic XML/JATS shaped like the documented schemas and do
not copy article text.

## MedlinePlus health topics

- `https://medlineplus.gov/xml.html` links the six most recent dated compressed
  health-topic ZIP archives; the selected URL is resolved from that page rather
  than constructing a date-based URL.
- The linked DTD, `mplus_topics_2012-06-01.dtd`, identifies topic attributes
  `title`, `url`, `language`, `date-created`, and `id`, and the `full-summary`
  element. Its declared language values are `English` and `Spanish`.
- The parser reads only health-topic full summaries. It does not follow topic
  links to encyclopedia, drug-monograph, or herb/supplement pages.

## MedlinePlus Genetics

- The data-files page documents the all-summary file
  `https://medlineplus.gov/download/ghr-summaries.xml`, the topic index
  `https://medlineplus.gov/download/TopicIndex.xml`, and per-condition XML or
  JSON URLs under `/download/genetics/condition/<slug>`.
- The live topic index uses topic `title`, `url`, and `other_names`; condition
  URLs have `/genetics/condition/<slug>`. The compendium has
  `health-condition-summary`, `name`, `ghr-page`, `text-list`, `text-role`,
  `reviewed`, and `published` elements.
- XML/JSON review/publish dates are preferred. The fetcher retrieves the linked
  Genetics HTML page only when the mapped XML/JSON has no date and extracts its
  “Last updated” date if present.
- Per-condition JSON has `name`, `ghr_page`, `text-list` records with nested
  `text-role`/`html`, and `reviewed`/`published` dates; an XML 404 is retried
  using the documented JSON export before the page-date fallback.

## PMC Open Access bucket and ESearch

- `https://pmc-oa-opendata.s3.amazonaws.com/README.txt` describes article
  version prefixes such as `PMC10009416.1/`, with matching `.json` metadata and
  `.xml` JATS files. The metadata includes `pmcid`, `version`, `is_manuscript`,
  `license_code`, and `xml_url`; object URLs may carry an `md5` query parameter.
- Prefix listings use S3 ListObjectsV2 (`list-type=2`, `prefix`, and
  `delimiter=/`). The implementation reads metadata before downloading XML,
  rejects author manuscripts and all licences except CC0/CC BY, and validates
  the metadata URL's MD5 when present.
- The PMC AWS README includes the ESearch filter expression
  `(open_access[Filter] OR author_manuscript[Filter])`. The E-utilities
  documentation endpoint was not accessible to the documentation reader during
  this pass (it returned an anti-bot challenge); the first live run must verify
  the configured review-type query against NCBI before a full corpus fetch.
- The exact README SHA-256 is recorded in each raw source manifest when the
  fetch stage runs.

## Human review and live-run boundary

`--draft-map` produces an unapproved `config/topic_map.yaml`; it must be
reviewed and explicitly marked `approved: true` before fetch/build can proceed.
Frequency figures and sources remain blank for author research. The target
dataset commit is not pinned in `config/default.yaml` until a snapshot has been
published and the commit hash returned. No live fetch, map approval, dataset
publication, or Space deployment was performed during code implementation.
