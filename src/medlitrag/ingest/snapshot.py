import hashlib
import json
import platform
import re
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

from medlitrag.ingest.mapping import load_topic_map
from medlitrag.ingest.parsers import (
    parse_genetics_compendium,
    parse_genetics_json,
    parse_medlineplus_topics,
    parse_pmc_article,
)
from medlitrag.models import Passage


def _json_line(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _load_raw_articles(raw_root: Path):
    articles = raw_root / "pmc" / "articles"
    if not articles.exists():
        return
    for metadata_path in sorted(articles.glob("PMC*.json")):
        if metadata_path.name.endswith(".topics.json"):
            continue
        prefix = metadata_path.stem
        xml_path = metadata_path.with_suffix(".xml")
        if not xml_path.is_file():
            continue
        topic_path = metadata_path.with_suffix(".topics.json")
        topics = json.loads(topic_path.read_text(encoding="utf-8")) if topic_path.is_file() else []
        yield (
            json.loads(metadata_path.read_text(encoding="utf-8")),
            xml_path.read_bytes(),
            topics,
            prefix,
        )


def _document(passage: Passage, topics: list[str], article_type: str = "") -> dict:
    return {
        "document_id": passage.document_id,
        "source": passage.source,
        "title": passage.title,
        "url": passage.url,
        "licence": passage.licence,
        "credit": passage.credit,
        "retrieval_date": passage.retrieval_date,
        "publication_date": passage.publication_date,
        "publication_year": passage.publication_year,
        "language": passage.language,
        "topic_names": sorted(set(topics)),
        "authors": passage.authors,
        "journal": passage.journal,
        "pmcid": passage.pmcid,
        "article_version": passage.article_version,
        "article_type": article_type,
        "heldout": passage.heldout,
    }


def _snapshot_card(version: str, counts: dict, retrieval_dates: list[str]) -> str:
    dates = ", ".join(sorted(set(retrieval_dates))) or "Not recorded"
    return f"""---
license: other
---

# MedLit RAG Corpus Snapshot {version}

## Intended use and limitations

This corpus supports a technical retrieval-augmented generation demonstration only.
It is not validated for clinical or other professional use. Personal or sensitive
information and requests for individual advice are out of scope. No quality figures
are reported for this phase.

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

## Sources and licences

- MedlinePlus health topics and Genetics: U.S. federal public domain; attribution
  retained as Source: MedlinePlus, National Library of Medicine.
- PubMed Central Open Access: only recorded CC0 or CC BY versions, with per-record
  attribution and licence details. Other licences and author manuscripts are rejected.

Retrieval dates: {dates}.

## Snapshot counts

```json
{json.dumps(counts, indent=2, sort_keys=True)}
```

## Models used

| Name | Revision | Licence | Source | Date read |
|---|---|---|---|---|
| Hash-vector | built-in | Project code | https://github.com/sanrodma/medlit-rag | N/A |

No external model is downloaded or used by this corpus build.
"""


def build_snapshot(
    raw_root: Path,
    output_root: Path,
    config_path: Path,
    conditions_path: Path,
    topic_map_path: Path,
    language: str = "all",
) -> Path:
    raw_root = Path(raw_root)
    output_root = Path(output_root)
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    topic_map = load_topic_map(Path(topic_map_path), Path(conditions_path))
    sources_path = raw_root / "sources.json"
    if not sources_path.is_file():
        raise FileNotFoundError(f"Raw source manifest not found: {sources_path}")
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    retrieval_date = sources.get("run_date", date.today().isoformat())
    ingest_config = config["ingestion"]
    allowed_titles = {
        topic: {
            entry["topic"],
            *(entry.get("medlineplus_titles", {}).get("en", []) or []),
            *(entry.get("medlineplus_titles", {}).get("es", []) or []),
        }
        for topic, entry in topic_map.items()
    }
    all_titles = {
        title.casefold() for titles in allowed_titles.values() for title in titles if title
    }
    mplus_candidates = []
    mplus_paths = sorted((raw_root / "medlineplus").glob("topics-*.xml"))
    for xml_path in mplus_paths:
        parsed = parse_medlineplus_topics(
            xml_path.read_bytes(),
            retrieval_date,
            max_chars=int(ingest_config.get("max_chunk_chars", 1200)),
        )
        selected = [
            passage
            for passage in parsed
            if passage.title.casefold() in all_titles
            and (language == "all" or passage.language == language)
        ]
        mplus_candidates.extend(selected)
    topic_names_by_title: dict[str, list[str]] = defaultdict(list)
    for topic, titles in allowed_titles.items():
        for title in titles:
            topic_names_by_title[title.casefold()].append(topic)

    genetics_slugs = {
        entry["genetics_slug"]: topic
        for topic, entry in topic_map.items()
        if entry.get("genetics_slug")
    }
    genetics_path = raw_root / "genetics" / "ghr-summaries.xml"
    genetics_dates_path = raw_root / "page_dates.json"
    page_dates = (
        json.loads(genetics_dates_path.read_text(encoding="utf-8"))
        if genetics_dates_path.exists()
        else {}
    )
    genetics_inputs = (
        [genetics_path]
        + sorted((raw_root / "genetics" / "conditions").glob("*.xml"))
        + sorted((raw_root / "genetics" / "conditions").glob("*.json"))
        if genetics_path.exists()
        else sorted((raw_root / "genetics" / "conditions").glob("*.xml"))
        + sorted((raw_root / "genetics" / "conditions").glob("*.json"))
    )
    genetics_by_document: dict[str, list[Passage]] = {}
    for genetics_input in genetics_inputs:
        genetics_data = genetics_input.read_bytes()
        if genetics_input.suffix == ".json":
            parsed_genetics = parse_genetics_json(
                genetics_data,
                retrieval_date,
                max_chars=int(ingest_config.get("max_chunk_chars", 1200)),
                page_dates=page_dates,
            )
        else:
            parsed_genetics = parse_genetics_compendium(
                genetics_data,
                retrieval_date,
                slugs=set(genetics_slugs),
                max_chars=int(ingest_config.get("max_chunk_chars", 1200)),
                page_dates=page_dates,
            )
        for passage in parsed_genetics:
            existing = genetics_by_document.get(passage.document_id)
            if existing is None:
                genetics_by_document[passage.document_id] = [passage]
            elif passage.publication_date and not existing[0].publication_date:
                genetics_by_document[passage.document_id] = [
                    replace(
                        item,
                        publication_date=passage.publication_date,
                        publication_year=passage.publication_year,
                    )
                    for item in existing
                ]
    passages: dict[str, Passage] = {}
    documents: dict[str, dict] = {}
    passage_topics: dict[str, list[str]] = {}
    for passage in mplus_candidates:
        topics = topic_names_by_title.get(passage.title.casefold(), [])
        passages[passage.id] = passage
        documents[passage.document_id] = _document(passage, topics)
        passage_topics[passage.id] = topics
    for genetics_passages in genetics_by_document.values():
        for passage in genetics_passages:
            slug = passage.document_id.removeprefix("medlineplus-genetics-")
            topics = [genetics_slugs[slug]] if slug in genetics_slugs else []
            passages[passage.id] = passage
            documents[passage.document_id] = _document(passage, topics)
            passage_topics[passage.id] = topics

    section_counts: Counter = Counter()
    dose_drops = 0
    table_figure_drops = 0
    for metadata, xml_data, topics, prefix in _load_raw_articles(raw_root) or ():
        parsed, stats = parse_pmc_article(
            metadata,
            xml_data,
            retrieval_date,
            max_chars=int(ingest_config.get("max_chunk_chars", 1200)),
            excluded_words=ingest_config.get("excluded_section_words", []),
            excluded_section_names=ingest_config.get("excluded_section_names", []),
            dose_pattern=ingest_config.get("dose_pattern"),
        )
        section_counts.update(stats.get("excluded_sections", {}))
        dose_drops += int(stats.get("dose_drops", 0))
        table_figure_drops += int(stats.get("tables_figures_dropped", 0))
        for passage in parsed:
            if language != "all" and passage.language != language:
                continue
            passages[passage.id] = passage
            documents[passage.document_id] = _document(
                passage, topics, article_type=stats.get("article_type", "")
            )
            passage_topics[passage.id] = topics

    passage_rows = [passage.evidence() for passage in sorted(passages.values(), key=lambda p: p.id)]
    document_rows = [documents[key] for key in sorted(documents)]
    canonical = "\n".join(_json_line(row) for row in passage_rows).encode("utf-8")
    content_hash = hashlib.sha256(canonical).hexdigest()
    date_version = re.sub(r"[^0-9]", "", sources.get("medlineplus", {}).get("date", "")) or (
        retrieval_date.replace("-", "")
    )
    version = f"{date_version}-{content_hash[:8]}"
    output_dir = output_root / "snapshots" / version
    output_dir.mkdir(parents=True, exist_ok=True)

    rejections_path = raw_root / "rejections.jsonl"
    rejections = (
        [
            json.loads(line)
            for line in rejections_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if rejections_path.exists()
        else []
    )
    from medlitrag.coverage import build_coverage_report
    from medlitrag.language import build_partition_readiness

    coverage = build_coverage_report(
        passage_rows,
        conditions_path,
        documents=document_rows,
        rejections=rejections,
        topic_map=topic_map,
        swaps_path=Path(config_path).parent / "swaps.yaml",
    )
    source_counts = Counter(row["source"] for row in document_rows)
    passage_counts = Counter(row["source"] for row in passage_rows)
    document_language_counts = Counter(row["language"] for row in document_rows)
    language_counts = Counter(row["language"] for row in passage_rows)
    licence_counts = Counter(row["licence"] for row in document_rows if row["source"] == "PMC")
    rejection_license_counts = Counter(row.get("licence") or "unknown" for row in rejections)
    rejection_reason_counts = Counter(row.get("reason", "unknown") for row in rejections)
    missing_dates = Counter(
        row["source"] for row in document_rows if not row.get("publication_date")
    )
    language_readiness = build_partition_readiness(document_rows)
    counts = {
        "documents_by_source": dict(sorted(source_counts.items())),
        "documents_by_language": dict(sorted(document_language_counts.items())),
        "passages_by_source": dict(sorted(passage_counts.items())),
        "passages_by_language": dict(sorted(language_counts.items())),
    }
    build_time = datetime.now(timezone.utc).isoformat()
    manifest = {
        "version": version,
        "content_hash": content_hash,
        "source_files": sources,
        "pmc_readme_sha256": sources.get("pmc_readme_sha256"),
        "counts": counts,
        "pmc_licence_histogram": dict(sorted(licence_counts.items())),
        "rejected_by_licence": dict(sorted(rejection_license_counts.items())),
        "rejected_by_reason": dict(sorted(rejection_reason_counts.items())),
        "excluded_sections_by_word": dict(sorted(section_counts.items())),
        "dropped_passages": {
            "dose_pattern": dose_drops,
            "tables_figures_supplementary": table_figure_drops,
        },
        "missing_publication_dates_by_source": dict(sorted(missing_dates.items())),
        "language_readiness": language_readiness,
        "topic_counts": coverage["topics"],
        "models_used": [
            {
                "name": "Deterministic SHA-256 token-hash dense stand-in",
                "revision": "built-in",
                "licence": "Project code",
                "source_url": "https://github.com/sanrodma/medlit-rag",
                "date_read": "Not applicable",
            }
        ],
        "tool_versions": {
            "python": platform.python_version(),
            "medlit_rag": "0.1.0",
        },
        "build": {"started_at": build_time, "completed_at": datetime.now(timezone.utc).isoformat()},
    }
    outputs = {
        "passages.jsonl": "".join(_json_line(row) + "\n" for row in passage_rows),
        "documents.jsonl": "".join(_json_line(row) + "\n" for row in document_rows),
        "manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        "rejections.jsonl": "".join(_json_line(row) + "\n" for row in rejections),
        "coverage.json": json.dumps(coverage, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        "spanish_readiness.json": json.dumps(
            language_readiness, ensure_ascii=False, indent=2, sort_keys=True
        )
        + "\n",
        "README.md": _snapshot_card(
            version, counts, [row["retrieval_date"] for row in document_rows]
        ),
    }
    for filename, contents in outputs.items():
        (output_dir / filename).write_text(contents, encoding="utf-8", newline="\n")
    return output_dir


def load_snapshot(snapshot_dir: Path) -> tuple[list[Passage], dict]:
    snapshot_dir = Path(snapshot_dir)
    manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (snapshot_dir / "passages.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [Passage(**row) for row in rows], manifest
