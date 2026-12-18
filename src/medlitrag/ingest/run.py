import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

ALLOWED_PMC_LICENCES = {"CC0", "CC BY"}


def licence_allowed(licence: str) -> bool:
    return licence.strip().upper().replace("-", " ") in {"CC0", "CC BY"}


def build_manifest(records: list[dict], source: str = "snapshot") -> dict:
    licences: dict[str, int] = {}
    for record in records:
        licence = record.get("licence", "unknown")
        licences[licence] = licences.get(licence, 0) + 1
    snapshot = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "source": source,
        "date": date.today().isoformat(),
        "passage_count": len(records),
        "licence_histogram": licences,
        "snapshot_sha256": hashlib.sha256(snapshot).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest open MedlinePlus and PMC content")
    parser.add_argument(
        "--snapshot", type=Path, help="Existing snapshot directory for offline rebuild"
    )
    parser.add_argument("--output", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument("--language", choices=("en", "es"), default="en")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.snapshot:
        records = []
        index = args.snapshot / "index.json"
        if index.exists():
            records = json.loads(index.read_text(encoding="utf-8"))
        manifest = build_manifest(records, source=f"offline-snapshot:{args.snapshot}")
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"Offline rebuild found {len(records)} passages; wrote {args.output / 'manifest.json'}"
        )
        return

    print(
        "Live ingestion is not enabled in this build. Provide --snapshot for an offline "
        "rebuild; the 21-passage corpus remains a test fixture and fallback."
    )
