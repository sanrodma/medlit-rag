import argparse
import json
from pathlib import Path

import yaml

from medlitrag.ingest.fetch import fetch_sources
from medlitrag.ingest.mapping import draft_topic_map
from medlitrag.ingest.snapshot import build_snapshot

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the MedLit RAG corpus snapshot")
    parser.add_argument("--snapshot", type=Path, help="Raw cache directory for an offline build")
    parser.add_argument("--output", type=Path, default=Path("data"), help="Output data directory")
    parser.add_argument("--language", choices=("en", "es", "all"), default="all")
    parser.add_argument("--stage", choices=("fetch", "build", "all"))
    parser.add_argument(
        "--refresh", action="store_true", help="Force replacement of cached downloads"
    )
    parser.add_argument(
        "--draft-map",
        action="store_true",
        help="Fetch MedlinePlus/Genetics source files and write a human-reviewable draft topic map",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "default.yaml")
    parser.add_argument(
        "--conditions", type=Path, default=PROJECT_ROOT / "config" / "conditions.yaml"
    )
    parser.add_argument(
        "--topic-map", type=Path, default=PROJECT_ROOT / "config" / "topic_map.yaml"
    )
    return parser.parse_args()


def _raw_path(args: argparse.Namespace) -> Path:
    return args.snapshot or args.output / "raw"


def main() -> None:
    args = _arguments()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage = args.stage or ("build" if args.snapshot else "all")
    raw_root = _raw_path(args)

    if args.draft_map:
        if stage == "build":
            raise ValueError("--draft-map requires a fetch stage.")
        fetched = fetch_sources(
            raw_root,
            config,
            args.conditions,
            args.topic_map,
            language=args.language,
            refresh=args.refresh,
            draft_map_only=True,
        )
        if args.topic_map.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing topic map: {args.topic_map}. "
                "Review or move it explicitly first."
            )
        mapping, report = draft_topic_map(
            args.conditions,
            fetched["medlineplus_xml"],
            fetched["genetics_xml"],
            fetched["genetics_index_xml"],
        )
        args.topic_map.parent.mkdir(parents=True, exist_ok=True)
        args.topic_map.write_text(
            yaml.safe_dump(mapping, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"Fetch summary: {json.dumps(fetched['fetch_summary'], sort_keys=True)}")
        print(
            f"Wrote draft map to {args.topic_map}; inspect it and set "
            "approved: true only after review."
        )
        return

    if stage in {"fetch", "all"}:
        fetch_summary = fetch_sources(
            raw_root,
            config,
            args.conditions,
            args.topic_map,
            language=args.language,
            refresh=args.refresh,
        )
        print(f"Fetch summary: {json.dumps(fetch_summary['fetch_summary'], sort_keys=True)}")
        print(f"Fetch complete. Raw files and fetch log are under {raw_root}.")
        if stage == "fetch":
            return

    snapshot_dir = build_snapshot(
        raw_root,
        args.output,
        args.config,
        args.conditions,
        args.topic_map,
        language=args.language,
    )
    print(f"Built snapshot: {snapshot_dir}")
    coverage_path = snapshot_dir / "coverage.json"
    report = json.loads(coverage_path.read_text(encoding="utf-8"))
    print(f"Coverage report: {coverage_path}")
    print(f"Topics below the PMC article floor: {len(report['failing_topics'])}")
