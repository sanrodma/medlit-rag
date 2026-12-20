import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from medlitrag.config import get_config
from medlitrag.models import Passage


@dataclass(frozen=True)
class Corpus:
    passages: list[Passage]
    status: str
    snapshot_version: str | None = None
    spanish_enabled: bool = False
    spanish_reason: str = "Spanish readiness has not been measured."


def _read_passages(folder: Path) -> tuple[list[Passage], dict]:
    manifest_path = folder / "manifest.json"
    passages_path = folder / "passages.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in passages_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [Passage(**row) for row in rows], manifest


def _resolve_snapshot_directory(root: Path) -> Path:
    if (root / "manifest.json").is_file() and (root / "passages.jsonl").is_file():
        return root
    candidates = [
        path.parent
        for path in root.rglob("manifest.json")
        if (path.parent / "passages.jsonl").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"No passages.jsonl and manifest.json found under {root}")
    return sorted(candidates, key=lambda path: path.name)[-1]


def _spanish_state(folder: Path, passages: list[Passage]) -> tuple[bool, str]:
    if not any(passage.language == "es" for passage in passages):
        return False, "The selected snapshot contains no Spanish passages."
    readiness = folder / "spanish_readiness.json"
    if not readiness.is_file():
        return False, "Spanish partition is disabled until all readiness thresholds pass."
    report = json.loads(readiness.read_text(encoding="utf-8"))
    results = report.get("partitions", {})
    failed = [
        f"{source}: {details.get('reason', 'readiness failed')}"
        for source, details in results.items()
        if not details.get("enabled")
    ]
    return report.get("enabled", False), "; ".join(failed) or "Spanish readiness passed."


def _snapshot_status(folder: Path, manifest: dict, passages: list[Passage]) -> str:
    version = manifest.get("version") or folder.name
    retrieved = manifest.get("source_files", {}).get("run_date", "date not recorded")
    return f"Snapshot corpus: {version} — {len(passages)} passages; retrieved {retrieved}."


def load_runtime_corpus() -> Corpus:
    config = get_config()
    local_dir = os.getenv("MEDLIT_SNAPSHOT_DIR")
    if local_dir:
        folder = _resolve_snapshot_directory(Path(local_dir))
        passages, manifest = _read_passages(folder)
        version = manifest.get("version")
        status = _snapshot_status(folder, manifest, passages)
        enabled, reason = _spanish_state(folder, passages)
        return Corpus(passages, status, version, enabled, reason)

    dataset = config.get("dataset", {})
    repo_id = dataset.get("repository_id")
    revision = dataset.get("revision")
    if repo_id and isinstance(revision, str) and re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        try:
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import HfHubHTTPError

            folder = Path(
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    revision=revision,
                    allow_patterns=[
                        "snapshots/*/passages.jsonl",
                        "snapshots/*/manifest.json",
                        "snapshots/*/spanish_readiness.json",
                    ],
                )
            )
        except (HfHubHTTPError, OSError) as exc:
            return _fixture_corpus(f"Dataset snapshot unavailable ({type(exc).__name__}).")
        folder = _resolve_snapshot_directory(folder)
        passages, manifest = _read_passages(folder)
        version = manifest.get("version")
        status = _snapshot_status(folder, manifest, passages)
        enabled, reason = _spanish_state(folder, passages)
        return Corpus(passages, status, version, enabled, reason)

    pin_reason = "Dataset revision is not pinned to a commit."
    return _fixture_corpus(pin_reason)


def _fixture_corpus(reason: str) -> Corpus:
    from medlitrag.fallback_corpus import load_demo_passages

    passages = load_demo_passages()
    return Corpus(
        passages,
        f"Demo fixture corpus: {len(passages)} passages. {reason}",
        spanish_reason=reason,
    )
