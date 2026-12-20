import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import yaml


def _validate_swaps(swaps: object, tiers: dict) -> list[dict]:
    if not isinstance(swaps, list):
        raise ValueError("config/swaps.yaml must contain a 'swaps' list.")
    topic_tiers = {
        topic: tier for tier, topics in tiers.items() for topic in topics if isinstance(topic, str)
    }
    validated = []
    seen_old_topics = set()
    required = {"old_topic", "new_topic", "tier", "reason", "date"}
    for index, swap in enumerate(swaps):
        if not isinstance(swap, dict) or not required.issubset(swap):
            raise ValueError(f"Swap {index + 1} must include {', '.join(sorted(required))}.")
        old_topic = swap["old_topic"]
        new_topic = swap["new_topic"]
        tier = swap["tier"]
        if not all(
            isinstance(value, str) and value.strip() for value in (old_topic, new_topic, tier)
        ):
            raise ValueError(f"Swap {index + 1} has an empty topic or tier.")
        if not isinstance(swap["reason"], str) or not swap["reason"].strip():
            raise ValueError(f"Swap {index + 1} must include a reason.")
        swap_date = swap["date"]
        try:
            if not isinstance(swap_date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", swap_date):
                raise ValueError
            date.fromisoformat(swap_date)
        except ValueError as exc:
            raise ValueError(f"Swap {index + 1} date must use YYYY-MM-DD.") from exc
        if old_topic == new_topic:
            raise ValueError(f"Swap {index + 1} cannot replace a topic with itself.")
        if old_topic in seen_old_topics:
            raise ValueError(f"Topic {old_topic!r} has more than one swap.")
        old_tier = topic_tiers.get(old_topic)
        new_tier = topic_tiers.get(new_topic)
        if old_tier is None or new_tier is None:
            raise ValueError(f"Swap {index + 1} topics must both exist in conditions.yaml.")
        if old_tier != new_tier or tier != old_tier:
            raise ValueError(
                f"Swap {index + 1} must replace a topic with another topic in the same tier."
            )
        seen_old_topics.add(old_topic)
        validated.append(dict(swap))
    return validated


def build_coverage_report(
    records: list[dict],
    conditions_path: str | Path | None = None,
    *,
    documents: list[dict] | None = None,
    rejections: list[dict] | None = None,
    topic_map: dict | None = None,
    swaps_path: str | Path | None = None,
) -> dict:
    root = Path(__file__).resolve().parents[2]
    path = Path(conditions_path) if conditions_path else root / "config" / "conditions.yaml"
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    tiers = config.get("tiers", {})
    frequency_metadata = config.get("frequency_metadata", {})
    docs = documents or records
    rejected = rejections or []
    passage_counts: dict[str, Counter] = defaultdict(Counter)
    docs_by_topic: dict[str, list[dict]] = defaultdict(list)
    docs_by_id = {}
    for doc in docs:
        docs_by_id[doc.get("document_id")] = doc
        for topic in doc.get("topic_names", []):
            docs_by_topic[topic].append(doc)
    for passage in records:
        doc = docs_by_id.get(passage.get("document_id"))
        if doc:
            for topic in doc.get("topic_names", []):
                passage_counts[topic][passage.get("source", "unknown")] += 1

    rejected_by_topic: dict[str, Counter] = defaultdict(Counter)
    for row in rejected:
        topic = row.get("topic")
        if topic:
            rejected_by_topic[topic][row.get("licence") or "unknown"] += 1
    report_topics = {}
    tier_summaries = {}
    warnings = []
    for tier, topics in tiers.items():
        tier_summary = {
            "topic_count": len(topics),
            "passing_topics": 0,
            "failing_topics": 0,
            "accepted_pmc_review_articles": 0,
        }
        for topic in topics:
            related_docs = docs_by_topic.get(topic, [])
            health_en = [
                doc
                for doc in related_docs
                if doc.get("source") == "MedlinePlus" and doc.get("language") == "en"
            ]
            health_es = [
                doc
                for doc in related_docs
                if doc.get("source") == "MedlinePlus" and doc.get("language") == "es"
            ]
            genetics_docs = [
                doc for doc in related_docs if doc.get("source") == "MedlinePlus Genetics"
            ]
            pmc_docs = [doc for doc in related_docs if doc.get("source") == "PMC"]
            pmc_reviews = [
                doc for doc in pmc_docs if "review" in str(doc.get("article_type", "")).casefold()
            ]
            topic_rejections = [row for row in rejected if row.get("topic") == topic]
            freq = frequency_metadata.get(topic, {}) or {}
            topic_warnings = []
            if not all(
                freq.get(key)
                for key in ("frequency_per_10k", "frequency_source_url", "frequency_source_date")
            ):
                topic_warnings.append("Frequency source metadata is incomplete.")
            if not health_en and not health_es and not genetics_docs:
                topic_warnings.append("No mapped MedlinePlus or Genetics page; PMC-only topic.")
            if len(pmc_reviews) < 10:
                topic_warnings.append(
                    f"Below the floor of 10 accepted PMC review articles ({len(pmc_reviews)})."
                )
            missing_date = sum(not doc.get("publication_date") for doc in related_docs)
            if missing_date:
                topic_warnings.append(f"{missing_date} document(s) have no publication date.")
            topic_result = {
                "tier": tier,
                "medlineplus_pages_en": len({doc["document_id"] for doc in health_en}),
                "medlineplus_pages_es": len({doc["document_id"] for doc in health_es}),
                "genetics_pages": len({doc["document_id"] for doc in genetics_docs}),
                "pmc_accepted_articles": len({doc["document_id"] for doc in pmc_docs}),
                "pmc_accepted_review_articles": len({doc["document_id"] for doc in pmc_reviews}),
                "pmc_rejected_by_licence": dict(
                    sorted(
                        Counter(row.get("licence") or "unknown" for row in topic_rejections).items()
                    )
                ),
                "passages_by_source": dict(sorted(passage_counts.get(topic, {}).items())),
                "frequency_per_10k": freq.get("frequency_per_10k"),
                "frequency_source_url": freq.get("frequency_source_url"),
                "frequency_source_date": freq.get("frequency_source_date"),
                "warnings": topic_warnings,
                "passes_pmc_floor": len(pmc_reviews) >= 10,
            }
            report_topics[topic] = topic_result
            tier_summary["accepted_pmc_review_articles"] += len(pmc_reviews)
            if topic_result["passes_pmc_floor"]:
                tier_summary["passing_topics"] += 1
            else:
                tier_summary["failing_topics"] += 1
            for warning in topic_warnings:
                warnings.append({"topic": topic, "tier": tier, "warning": warning})
        tier_summaries[tier] = tier_summary

    swaps = []
    swap_file = Path(swaps_path) if swaps_path else root / "config" / "swaps.yaml"
    if swap_file.exists():
        swap_data = yaml.safe_load(swap_file.read_text(encoding="utf-8")) or {}
        if not isinstance(swap_data, dict):
            raise ValueError("config/swaps.yaml must contain a mapping.")
        swaps = _validate_swaps(swap_data.get("swaps", []), tiers)
    for topic, entry in (topic_map or {}).items():
        if entry.get("coverage_warning") and topic in report_topics:
            report_topics[topic]["warnings"].append(entry["coverage_warning"])
            warnings.append(
                {
                    "topic": topic,
                    "tier": report_topics[topic]["tier"],
                    "warning": entry["coverage_warning"],
                }
            )
    return {
        "topics": report_topics,
        "tiers": tier_summaries,
        "failing_topics": [
            {
                "topic": topic,
                "tier": result["tier"],
                "count": result["pmc_accepted_review_articles"],
            }
            for topic, result in report_topics.items()
            if not result["passes_pmc_floor"]
        ],
        "warnings": warnings,
        "swaps": swaps,
        "missing_publication_dates_by_source": dict(
            sorted(
                Counter(
                    doc.get("source", "unknown") for doc in docs if not doc.get("publication_date")
                ).items()
            )
        ),
    }


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Report coverage for a MedLit RAG snapshot")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, default=Path("config/conditions.yaml"))
    args = parser.parse_args()
    snapshot = args.snapshot
    documents = [
        json.loads(line)
        for line in (snapshot / "documents.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    passages = [
        json.loads(line)
        for line in (snapshot / "passages.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rejections = [
        json.loads(line)
        for line in (snapshot / "rejections.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(
        json.dumps(
            build_coverage_report(
                passages, args.conditions, documents=documents, rejections=rejections
            ),
            indent=2,
        )
    )
