import re
from pathlib import Path

from medlitrag.pipeline import SCOPE_STATEMENT

ROOT = Path(__file__).resolve().parents[1]


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def test_scope_statement_matches_readme_and_dataset_card():
    scope = normalize(SCOPE_STATEMENT)
    for path in (ROOT / "README.md", ROOT / "dataset_card.md", ROOT / "DISCLAIMER.md"):
        assert scope in normalize(path.read_text(encoding="utf-8"))


def test_acceptable_use_statements_are_identical_across_project_surfaces():
    required = (
        "Nothing the demo shows is medical advice, and the author is not furnishing "
        "medical, legal or other professional advice."
    )
    responsibility = "Each user is solely responsible for how they use the outputs."
    suspension = (
        "The author may change, suspend or withdraw the demo, the code and the dataset at any "
        "time without notice."
    )
    paths = (ROOT / "DISCLAIMER.md", ROOT / "README.md", ROOT / "dataset_card.md")
    for path in paths:
        content = normalize(path.read_text(encoding="utf-8"))
        assert "## Acceptable use" in content
        assert required in content
        assert responsibility in content
        assert suspension in content

    from medlitrag.app import build_app

    app = build_app()
    about_sections = [
        normalize(str(component.get("props", {}).get("value", "")))
        for component in app.config["components"]
        if component.get("type") == "markdown"
    ]
    about = next(section for section in about_sections if "## Model and data card" in section)
    assert "## Acceptable use" in about
    assert required in about
    assert responsibility in about
    assert suspension in about
    for prohibited_use in (
        "for clinical use, meaning to diagnose, treat, monitor or make decisions about the "
        "health or care of any person, including in research studies;",
        "to make automated decisions that affect a person's health, safety or legal rights;",
        "to claim medical, legal or other professional expertise, or to present outputs as "
        "professional advice;",
        "to enter, infer or reveal personal, patient or other sensitive information about "
        "any individual;",
        "to present AI-generated output as written by a human or by a professional;",
        "to bypass the demo's safety checks or refusals.",
    ):
        assert prohibited_use in about
