import argparse
import json
from pathlib import Path


def spanish_readiness_report(
    native_spanish_ratio: float = 0.0,
    licence_confirmed: bool = False,
    english_recall_at_10: float = 0.0,
    spanish_recall_at_10: float = 0.0,
) -> dict:
    report = {
        "native_spanish_ratio": native_spanish_ratio,
        "licence_confirmed": licence_confirmed,
        "recall_at_10_gap": english_recall_at_10 - spanish_recall_at_10,
        "native_spanish_pass": native_spanish_ratio >= 0.95,
        "licence_pass": licence_confirmed,
        "recall_pass": (english_recall_at_10 - spanish_recall_at_10) <= 0.10,
    }
    report["enabled"] = (
        report["native_spanish_pass"] and report["licence_pass"] and report["recall_pass"]
    )
    return report


def spanish_readiness_main() -> None:
    parser = argparse.ArgumentParser(description="Check Spanish partition readiness")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--native-spanish-ratio", type=float, default=0.0)
    parser.add_argument("--licence-confirmed", action="store_true")
    parser.add_argument("--english-recall-at-10", type=float, default=0.0)
    parser.add_argument("--spanish-recall-at-10", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.snapshot:
        documents = [
            json.loads(line)
            for line in (args.snapshot / "documents.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        report = build_partition_readiness(
            documents,
            args.english_recall_at_10,
            args.spanish_recall_at_10,
        )
        output = args.output or args.snapshot / "spanish_readiness.json"
    else:
        report = spanish_readiness_report(
            args.native_spanish_ratio,
            args.licence_confirmed,
            args.english_recall_at_10,
            args.spanish_recall_at_10,
        )
        output = args.output
    content = json.dumps(report, indent=2, sort_keys=True)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content + "\n", encoding="utf-8")
    print(content)


def build_partition_readiness(
    documents: list[dict],
    english_recall_at_10: float | None = None,
    spanish_recall_at_10: float | None = None,
) -> dict:
    by_source: dict[str, list[dict]] = {}
    for document in documents:
        if document.get("language") == "es":
            by_source.setdefault(document.get("source", "unknown"), []).append(document)
    partitions = {}
    for source, rows in sorted(by_source.items()):
        native_ratio = sum(row.get("language") == "es" for row in rows) / len(rows)
        license_ok = all(
            row.get("licence") == "U.S. federal public domain"
            or row.get("licence", "").strip().upper().replace("-", " ") == "CC0"
            or row.get("licence", "").strip().upper().replace("-", " ").startswith("CC BY")
            for row in rows
        )
        measured_recall = english_recall_at_10 is not None and spanish_recall_at_10 is not None
        recall_gap = english_recall_at_10 - spanish_recall_at_10 if measured_recall else None
        reasons = []
        if native_ratio < 0.95:
            reasons.append("Fewer than 95% of partition documents are tagged native Spanish.")
        if not license_ok:
            reasons.append("One or more documents lack an approved licence.")
        if not measured_recall:
            reasons.append("English/Spanish Recall@10 has not been measured.")
        elif recall_gap > 0.10:
            reasons.append("Spanish Recall@10 is more than 10 points below English.")
        partitions[source] = {
            "document_count": len(rows),
            "native_spanish_ratio": native_ratio,
            "licence_confirmed": license_ok,
            "english_recall_at_10": english_recall_at_10,
            "spanish_recall_at_10": spanish_recall_at_10,
            "recall_gap": recall_gap,
            "enabled": not reasons,
            "reason": "; ".join(reasons) if reasons else "All Spanish readiness thresholds passed.",
        }
    if not partitions:
        return {
            "enabled": False,
            "partitions": {},
            "reason": "No Spanish source partition is present.",
        }
    return {
        "enabled": all(item["enabled"] for item in partitions.values()),
        "partitions": partitions,
        "reason": "All source partitions passed."
        if all(item["enabled"] for item in partitions.values())
        else "One or more source partitions failed or are not yet measured.",
    }
