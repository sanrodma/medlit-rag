import re
from pathlib import Path

from medlitrag.pipeline import SCOPE_STATEMENT


ROOT = Path(__file__).resolve().parents[1]


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def test_scope_statement_matches_readme_and_dataset_card():
    scope = normalize(SCOPE_STATEMENT)
    for path in (ROOT / "README.md", ROOT / "dataset_card.md"):
        assert scope in normalize(path.read_text(encoding="utf-8"))
