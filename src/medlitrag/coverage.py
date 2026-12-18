from pathlib import Path

import yaml


def build_coverage_report(records: list[dict], conditions_path: str | Path | None = None) -> dict:
    root = Path(__file__).resolve().parents[2]
    path = Path(conditions_path) if conditions_path else root / "config" / "conditions.yaml"
    with path.open("r", encoding="utf-8") as handle:
        tiers = yaml.safe_load(handle)["tiers"]

    report = {"topics": {}, "tiers": {}}
    for tier, topics in tiers.items():
        tier_topics = {}
        for topic in topics:
            matching = [
                record
                for record in records
                if topic.lower() in f"{record.get('title', '')} {record.get('text', '')}".lower()
            ]
            document_ids = sorted({record.get("document_id", "") for record in matching})
            tier_topics[topic] = {
                "document_count": len(document_ids),
                "passage_count": len(matching),
                "licence_counts": {},
            }
            for record in matching:
                licence = record.get("licence", "unknown")
                counts = tier_topics[topic]["licence_counts"]
                counts[licence] = counts.get(licence, 0) + 1
        report["tiers"][tier] = tier_topics
        report["topics"].update(tier_topics)
    return report
