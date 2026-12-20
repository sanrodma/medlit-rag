import ast
import shutil
import sys
from fnmatch import fnmatch
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

import scripts.deploy_huggingface as deploy_huggingface
from scripts.deploy_huggingface import (
    ALLOWED_ROOT_FILES,
    RUNTIME_FILES,
    RUNTIME_PACKAGES,
    UPLOAD_ALLOW_PATTERNS,
    build_demo_staging,
)


def test_huggingface_staging_contains_only_runtime_and_demo_files(tmp_path):
    source = tmp_path / "source"
    package = source / "src" / "medlitrag"
    package.mkdir(parents=True)

    for name in ALLOWED_ROOT_FILES + ("README.md",):
        (source / name).write_text(name, encoding="utf-8")
    (source / "config").mkdir()
    (source / "config" / "default.yaml").write_text("embedder: x\n", encoding="utf-8")
    for name in RUNTIME_FILES:
        (package / name).write_text(name, encoding="utf-8")
    for folder, files in RUNTIME_PACKAGES.items():
        target = package / folder
        target.mkdir()
        for name in files:
            (target / name).write_text(name, encoding="utf-8")
    (source / "FRD MedLit RAG.pdf").write_text("private planning document", encoding="utf-8")
    (source / "eval").mkdir()

    staging = build_demo_staging(source, "https://github.com/example/medlit-rag")
    try:
        paths = {
            path.relative_to(staging).as_posix() for path in staging.rglob("*") if path.is_file()
        }
        unmatched = [p for p in paths if not any(fnmatch(p, pat) for pat in UPLOAD_ALLOW_PATTERNS)]
        assert not unmatched, f"Staged but never uploaded: {unmatched}"
        expected = set(ALLOWED_ROOT_FILES) | {
            "README.md",
            "config/default.yaml",
            "medlitrag/repository.py",
        }
        expected.update(f"medlitrag/{name}" for name in RUNTIME_FILES)
        for folder, files in RUNTIME_PACKAGES.items():
            expected.update(f"medlitrag/{folder}/{name}" for name in files)

        assert paths == expected
        assert "https://github.com/example/medlit-rag" in (staging / "README.md").read_text(
            encoding="utf-8"
        )
        assert "https://github.com/example/medlit-rag" in (
            staging / "medlitrag" / "repository.py"
        ).read_text(encoding="utf-8")
    finally:
        shutil.rmtree(staging)


def test_huggingface_staging_requires_https_repository_url(tmp_path):
    with pytest.raises(ValueError, match="valid HTTPS"):
        build_demo_staging(tmp_path, "http://github.com/example/medlit-rag")


def test_space_readme_metadata_uses_supported_colors():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    front_matter = readme.read_text(encoding="utf-8").split("---", 2)[1]
    metadata = yaml.safe_load(front_matter)
    supported_colors = {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}

    assert metadata["colorFrom"] in supported_colors
    assert metadata["colorTo"] in supported_colors
    assert metadata["python_version"] == "3.12"


def test_huggingface_numpy_pin_supports_python_310():
    root = Path(__file__).resolve().parents[1]
    requirements = (root / "requirements.txt").read_text(encoding="utf-8")
    workflow = (root / ".github" / "workflows" / "deploy-huggingface.yml").read_text(
        encoding="utf-8"
    )

    assert "numpy==2.2.6" in requirements.splitlines()
    assert "huggingface_hub==0.36.0" in requirements.splitlines()
    assert 'python -m pip install "huggingface_hub==0.36.0"' in workflow


def test_staged_gradio_submit_callback_is_zero_gpu_decorated(tmp_path):
    source = Path(__file__).resolve().parents[1]
    staging = build_demo_staging(source, "https://github.com/sanrodma/medlit-rag")
    try:
        app_source = (staging / "medlitrag" / "app.py").read_text(encoding="utf-8")
        disclaimer = (staging / "DISCLAIMER.md").read_text(encoding="utf-8")
        assert "## Acceptable use" in disclaimer
        assert "## Acceptable use" in app_source
        module = ast.parse(app_source)
        submit = next(
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "submit"
        )

        assert any(
            isinstance(decorator, ast.Name) and decorator.id == "zero_gpu"
            for decorator in submit.decorator_list
        )
    finally:
        shutil.rmtree(staging)


def test_deployment_uploads_to_existing_space_without_creating_it(monkeypatch, tmp_path):
    api = Mock()
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=Mock(return_value=api)),
    )
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "deploy_huggingface.py",
            "--repo-id",
            "chicotillox/medlit-reg-demo",
            "--source-repo-url",
            "https://github.com/sanrodma/medlit-rag",
        ],
    )
    monkeypatch.setattr(deploy_huggingface, "build_demo_staging", lambda *_: tmp_path)
    monkeypatch.setattr(deploy_huggingface.shutil, "rmtree", Mock())

    deploy_huggingface.main()

    api.repo_info.assert_called_once_with(
        repo_id="chicotillox/medlit-reg-demo",
        repo_type="space",
    )
    api.create_repo.assert_not_called()
    assert api.upload_folder.call_args.kwargs["repo_id"] == "chicotillox/medlit-reg-demo"
    assert api.upload_folder.call_args.kwargs["repo_type"] == "space"
