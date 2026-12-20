import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

DATASET_REPOSITORY = "chicotillox/medlit-rag-corpus"
REQUIRED_SNAPSHOT_FILES = {
    "passages.jsonl",
    "documents.jsonl",
    "manifest.json",
    "rejections.jsonl",
    "coverage.json",
    "README.md",
}


def publish_snapshot(snapshot: Path, repository_id: str = DATASET_REPOSITORY) -> str:
    snapshot = Path(snapshot).resolve()
    if not snapshot.is_dir() or not (snapshot / "manifest.json").is_file():
        raise ValueError(f"Expected a built snapshot directory, not raw data: {snapshot}")
    missing = sorted(name for name in REQUIRED_SNAPSHOT_FILES if not (snapshot / name).is_file())
    if missing:
        raise FileNotFoundError(f"Snapshot is incomplete: missing {', '.join(missing)}")
    if "raw" in {part.casefold() for part in snapshot.parts}:
        raise ValueError("Raw ingestion data must never be published.")
    manifest = __import__("json").loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    version = manifest.get("version")
    if not version or snapshot.name != version:
        raise ValueError("Snapshot folder name must match manifest version.")
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN in the environment to publish the dataset.")
    api = HfApi(token=token)
    api.create_repo(repo_id=repository_id, repo_type="dataset", private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(snapshot / "README.md"),
        path_in_repo="README.md",
        repo_id=repository_id,
        repo_type="dataset",
        commit_message=f"Update dataset card for snapshot {version}",
    )
    commit = api.upload_folder(
        repo_id=repository_id,
        repo_type="dataset",
        folder_path=str(snapshot),
        path_in_repo=f"snapshots/{version}",
        commit_message=f"Publish MedLit corpus snapshot {version}",
    )
    return commit.oid


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish a built snapshot, never a raw cache")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--repo-id", default=DATASET_REPOSITORY)
    args = parser.parse_args()
    revision = publish_snapshot(args.snapshot, args.repo_id)
    print(f"Published {args.snapshot.name} to {args.repo_id} at commit {revision}")
    print("Pin this commit in config/default.yaml before deploying the Space.")
