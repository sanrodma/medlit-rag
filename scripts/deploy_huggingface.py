import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

ALLOWED_ROOT_FILES = (
    "app.py",
    "requirements.txt",
    "LICENSE",
    "NOTICE",
    "DISCLAIMER.md",
)
RUNTIME_FILES = (
    "app.py",
    "config.py",
    "coverage.py",
    "corpus.py",
    "fallback_corpus.py",
    "language.py",
    "models.py",
    "pipeline.py",
    "safety.py",
    "__init__.py",
)
RUNTIME_PACKAGES = {
    "generation": ("__init__.py", "backends.py", "prompt.py", "validator.py"),
    "retrieval": ("__init__.py", "bm25.py", "dense.py", "fusion.py", "pipeline.py", "rerank.py"),
}
UPLOAD_ALLOW_PATTERNS = [
    "app.py",
    "README.md",
    "requirements.txt",
    "config/*.yaml",
    "LICENSE",
    "NOTICE",
    "DISCLAIMER.md",
    "medlitrag/*.py",
    "medlitrag/generation/*.py",
    "medlitrag/retrieval/*.py",
    "config/default.yaml",
]


def build_demo_staging(source: Path, repository_url: str) -> Path:
    parsed_repository_url = urlsplit(repository_url)
    if parsed_repository_url.scheme != "https" or not parsed_repository_url.netloc:
        raise ValueError("A valid HTTPS source repository URL is required")
    required_files = [source / name for name in ALLOWED_ROOT_FILES]
    required_files.append(source / "README.md")
    required_files.append(source / "config" / "default.yaml")
    package_source = source / "src" / "medlitrag"
    required_files.extend(package_source / name for name in RUNTIME_FILES)
    for package, files in RUNTIME_PACKAGES.items():
        required_files.extend(package_source / package / name for name in files)
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required demo files are missing: " + ", ".join(missing))

    staging = Path(tempfile.mkdtemp(prefix="medlit-hf-demo-"))
    for name in ALLOWED_ROOT_FILES:
        shutil.copy2(source / name, staging / name)

    package_target = staging / "medlitrag"
    package_target.mkdir()
    for name in RUNTIME_FILES:
        shutil.copy2(package_source / name, package_target / name)
    for package, files in RUNTIME_PACKAGES.items():
        target = package_target / package
        target.mkdir()
        for name in files:
            shutil.copy2(package_source / package / name, target / name)
    config_target = staging / "config"
    config_target.mkdir()
    shutil.copy2(source / "config" / "default.yaml", config_target / "default.yaml")
    (package_target / "repository.py").write_text(
        f"REPOSITORY_URL = {json.dumps(repository_url)}\n",
        encoding="utf-8",
    )

    readme_text = (source / "README.md").read_text(encoding="utf-8")
    readme_text += f"\n\n## Source repository\n\n[{repository_url}]({repository_url})\n"
    (staging / "README.md").write_text(readme_text, encoding="utf-8")
    return staging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--source-repo-url", required=True)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required")

    from huggingface_hub import HfApi

    source = Path(__file__).resolve().parents[1]
    staging = build_demo_staging(source, args.source_repo_url)
    try:
        api = HfApi(token=token)
        api.repo_info(repo_id=args.repo_id, repo_type="space")
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="space",
            folder_path=str(staging),
            revision=args.revision,
            allow_patterns=UPLOAD_ALLOW_PATTERNS,
            delete_patterns=["*"],
        )
        print(f"Deployed demo files to https://huggingface.co/spaces/{args.repo_id}")
    finally:
        shutil.rmtree(staging)


if __name__ == "__main__":
    main()
