import json
from pathlib import Path

from medlitrag.fallback_corpus import load_demo_passages


def main():
    output = Path("data/index.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    records = [passage.evidence() for passage in load_demo_passages()]
    output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} passages to {output}")
