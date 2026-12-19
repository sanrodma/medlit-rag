import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

from medlitrag.ingest.parsers import clean_markup, local_name


def condition_topics(conditions_path: Path) -> list[tuple[str, str]]:
    data = yaml.safe_load(conditions_path.read_text(encoding="utf-8"))
    return [(topic, tier) for tier, topics in data.get("tiers", {}).items() for topic in topics]


def _normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _load_mplus_titles(xml_path: Path) -> list[dict[str, Any]]:
    root = ET.parse(xml_path).getroot()
    rows = []
    for node in root.iter():
        if local_name(node.tag) != "health-topic":
            continue
        aliases = [
            clean_markup(" ".join(child.itertext()))
            for child in node
            if local_name(child.tag) in {"also-called", "language-mapped-topic"}
        ]
        rows.append(
            {
                "title": node.get("title", ""),
                "language": "es" if node.get("language", "").casefold() == "spanish" else "en",
                "url": node.get("url", ""),
                "aliases": aliases,
            }
        )
    return rows


def _load_genetics_index(xml_path: Path) -> list[dict[str, Any]]:
    root = ET.parse(xml_path).getroot()
    rows = []
    for node in root.iter():
        kind = local_name(node.tag)
        if kind not in {"health-condition-summary", "condition", "topic"}:
            continue
        title_tag = "name" if kind != "topic" else "title"
        url_tag = "ghr-page" if kind != "topic" else "url"
        name = next((child for child in node if local_name(child.tag) == title_tag), None)
        page = next((child for child in node if local_name(child.tag) == url_tag), None)
        if name is None or page is None:
            continue
        url = clean_markup(" ".join(page.itertext()))
        if not re.search(r"/genetics/condition/[^/?#]+/?$", url):
            continue
        aliases = [
            clean_markup(" ".join(child.itertext()))
            for child in node.iter()
            if local_name(child.tag) in {"synonym", "other_name", "other_names"}
        ]
        rows.append(
            {"title": clean_markup(" ".join(name.itertext())), "url": url, "aliases": aliases}
        )
    return rows


def draft_topic_map(
    conditions_path: Path,
    medlineplus_xml: Path,
    genetics_xml: Path,
    genetics_index_xml: Path | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    topics = condition_topics(conditions_path)
    mplus = _load_mplus_titles(medlineplus_xml)
    genetics = _load_genetics_index(genetics_xml)
    if genetics_index_xml and Path(genetics_index_xml).is_file():
        genetics.extend(_load_genetics_index(Path(genetics_index_xml)))
    genetics = list({row["url"]: row for row in genetics}.values())
    mapping: dict[str, Any] = {"approved": False, "topics": {}}
    report: dict[str, list[str]] = {"matched": [], "ambiguous": [], "unmatched": []}

    for topic, tier in topics:
        normalized = _normalize(topic)
        english = [
            row
            for row in mplus
            if row["language"] == "en"
            and any(_normalize(alias) == normalized for alias in [row["title"], *row["aliases"]])
        ]
        spanish = [
            row
            for row in mplus
            if row["language"] == "es"
            and any(_normalize(alias) == normalized for alias in [row["title"], *row["aliases"]])
        ]
        genetics_matches = [
            row
            for row in genetics
            if any(_normalize(alias) == normalized for alias in [row["title"], *row["aliases"]])
        ]
        synonyms = sorted(
            {
                alias
                for row in [*english, *spanish, *genetics_matches]
                for alias in [row["title"], *row["aliases"]]
                if alias and _normalize(alias) != normalized
            }
        )
        entry = {
            "topic": topic,
            "tier": tier,
            "medlineplus_titles": {
                "en": sorted({row["title"] for row in english}),
                "es": sorted({row["title"] for row in spanish}),
            },
            "genetics_slug": (
                genetics_matches[0]["url"].rstrip("/").rsplit("/", 1)[-1]
                if len(genetics_matches) == 1
                else None
            ),
            "pmc_query_override": None,
            "synonyms": synonyms,
        }
        mapping["topics"][topic] = entry
        counts = (len(english), len(spanish), len(genetics_matches))
        if any(count > 1 for count in counts):
            report["ambiguous"].append(topic)
        elif any(counts):
            report["matched"].append(topic)
        else:
            report["unmatched"].append(topic)
    return mapping, report


def load_topic_map(
    path: Path,
    conditions_path: Path,
    *,
    require_approved: bool = True,
) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Topic map is missing: {path}. Run medlit-ingest --draft-map first.")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if require_approved and data.get("approved") is not True:
        raise ValueError(
            f"Topic map {path} is a draft. Review it, set approved: true, and commit it before "
            "fetch or build."
        )
    entries = data.get("topics")
    if not isinstance(entries, dict):
        raise ValueError("Topic map must contain a 'topics' mapping.")
    topic_tiers = dict(condition_topics(conditions_path))
    required_topics = set(topic_tiers)
    missing = sorted(required_topics - entries.keys())
    extra = sorted(entries.keys() - required_topics)
    if missing or extra:
        raise ValueError(f"Topic map mismatch; missing={missing}, extra={extra}")
    for topic, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Topic map entry is not a mapping: {topic}")
        if entry.get("topic") != topic or entry.get("tier") != topic_tiers[topic]:
            raise ValueError(f"Topic map topic/tier does not match conditions.yaml: {topic}")
        health_titles = entry.get("medlineplus_titles") or {}
        if not (health_titles.get("en") or health_titles.get("es") or entry.get("genetics_slug")):
            entry["coverage_warning"] = "No MedlinePlus or Genetics mapping; PMC-only topic."
    return entries
