import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

from medlitrag.ingest.http import CachedHTTPClient, FetchError
from medlitrag.ingest.mapping import load_topic_map
from medlitrag.ingest.parsers import local_name, pmc_rejection_reason


def _latest_medlineplus_archive(index_html: bytes, index_url: str, pattern: str) -> tuple[str, str]:
    text = index_html.decode("utf-8", errors="replace")
    matches = [
        match.group(1)
        for match in re.finditer(rf"""href=["']([^"']*{pattern})["']""", text, flags=re.IGNORECASE)
    ]
    if not matches:
        raise ValueError(
            f"No MedlinePlus compressed topic XML link matching {pattern!r} was found."
        )
    archives = []
    for link in matches:
        filename = link.rsplit("/", 1)[-1]
        date_match = re.search(pattern, filename, re.IGNORECASE)
        if date_match:
            archives.append((date_match.group(1), urljoin(index_url, link)))
    if not archives:
        raise ValueError("MedlinePlus index links did not contain a dated topic archive.")
    archive_date, archive_url = max(archives)
    return archive_url, archive_date


def _extract_mplus_archive(
    raw_root: Path, archive_path: Path, archive_date: str, refresh: bool = False
) -> Path:
    target = raw_root / "medlineplus" / f"topics-{archive_date}.xml"
    if target.exists() and not refresh:
        return target
    with zipfile.ZipFile(archive_path) as archive:
        candidates = [
            name
            for name in archive.namelist()
            if name.casefold().endswith(".xml") and "topic" in name.casefold()
        ]
        if not candidates:
            raise ValueError(f"No MedlinePlus topics XML was found in {archive_path.name}.")
        target.write_bytes(archive.read(candidates[0]))
    return target


def _pmc_search(
    client: CachedHTTPClient,
    config: dict,
    topic: str,
    entry: dict,
    retmax: int,
) -> tuple[list[str], Path]:
    term = entry.get("pmc_query_override") or topic
    synonyms = list(entry.get("synonyms") or [])
    if synonyms and not entry.get("pmc_query_override"):
        term = "(" + " OR ".join([topic, *synonyms]) + ")"
    query = config["ingestion"]["pmc_query_template"].format(term=term)
    params = {"db": "pmc", "term": query, "retmax": str(retmax), "retmode": "json"}
    api_key = os.getenv("NCBI_API_KEY")
    if api_key:
        params["api_key"] = api_key
    url = config["ingestion"]["ncbi_esearch_url"] + "?" + urlencode(params)
    cache_name = re.sub(r"[^a-z0-9]+", "-", topic.casefold()).strip("-")
    response_path = Path("ncbi") / f"esearch-{cache_name}.json"
    data = client.fetch(url, response_path)
    response = json.loads(data)
    ids = response.get("esearchresult", {}).get("idlist", [])
    return [f"PMC{value}" if not str(value).startswith("PMC") else str(value) for value in ids], (
        client.raw_root / response_path
    )


def _pmc_versions(client: CachedHTTPClient, base_url: str, pmcid: str) -> list[str]:
    params = {"list-type": "2", "prefix": f"{pmcid}.", "delimiter": "/"}
    url = base_url + "?" + urlencode(params)
    data = client.fetch(url, Path("pmc") / "listings" / f"{pmcid}.xml")
    root = ET.fromstring(data)
    versions = [
        node.text.rstrip("/").rsplit(".", 1)[-1]
        for node in root.iter()
        if local_name(node.tag) == "Prefix"
        and node.text
        and node.text.rstrip("/").startswith(pmcid + ".")
    ]
    return sorted(set(versions), key=lambda value: int(value) if value.isdigit() else -1)


def _fetch_pmc_metadata(
    client: CachedHTTPClient,
    base_url: str,
    pmcid: str,
    version: str,
) -> tuple[dict, Path]:
    prefix = f"{pmcid}.{version}"
    metadata_url = urljoin(base_url, f"{prefix}/{prefix}.json")
    raw_base = Path("pmc") / "articles"
    metadata_path = client.raw_root / raw_base / f"{prefix}.json"
    metadata = json.loads(client.fetch(metadata_url, raw_base / f"{prefix}.json"))
    return metadata, metadata_path


def _fetch_pmc_xml(
    client: CachedHTTPClient,
    base_url: str,
    pmcid: str,
    version: str,
    metadata: dict,
) -> bytes:
    prefix = f"{pmcid}.{version}"
    raw_base = Path("pmc") / "articles"
    xml_url = metadata.get("xml_url") or urljoin(base_url, f"{prefix}/{prefix}.xml")
    expected_md5 = parse_qs(urlsplit(xml_url).query).get("md5", [None])[0]
    return client.fetch(xml_url, raw_base / f"{prefix}.xml", expected_md5=expected_md5)


def _last_updated_date(page: bytes) -> str | None:
    text = page.decode("utf-8", errors="replace")
    match = re.search(
        r"Last updated\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})",
        re.sub(r"<[^>]+>", " ", text),
        re.IGNORECASE,
    )
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%B %d, %Y").date().isoformat()
    except ValueError:
        return None


def _cached_source_files(raw_root: Path) -> list[dict]:
    records = []
    for metadata_path in sorted(raw_root.rglob("*.cache.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        relative = metadata_path.relative_to(raw_root).as_posix()
        records.append(
            {
                "path": relative.removesuffix(".cache.json"),
                "url": metadata.get("url"),
                "size": metadata.get("size"),
                "md5": metadata.get("md5"),
                "last_modified": metadata.get("last_modified"),
            }
        )
    return records


def _fetch_optional_genetics_resource(
    client: CachedHTTPClient,
    url: str,
    relative_path: Path,
    slug: str,
    resource: str,
    missing: list[dict],
) -> bytes | None:
    try:
        return client.fetch(url, relative_path)
    except FetchError as exc:
        if exc.status_code != 404:
            raise
        missing.append({"slug": slug, "resource": resource, "status": 404})
        return None


def _fetch_genetics_condition(
    client: CachedHTTPClient, slug: str, missing: list[dict]
) -> tuple[Path, bytes] | None:
    for suffix in ("xml", "json"):
        relative_path = Path("genetics") / "conditions" / f"{slug}.{suffix}"
        url = f"https://medlineplus.gov/download/genetics/condition/{slug}.{suffix}"
        data = _fetch_optional_genetics_resource(
            client,
            url,
            relative_path,
            slug,
            f"per-condition-{suffix}",
            missing,
        )
        if data is not None:
            return relative_path, data
    return None


def fetch_sources(
    raw_root: Path,
    config: dict,
    conditions_path: Path,
    topic_map_path: Path,
    language: str = "all",
    refresh: bool = False,
    draft_map_only: bool = False,
) -> dict:
    raw_root = Path(raw_root)
    client = CachedHTTPClient(
        raw_root,
        refresh=refresh,
        minimum_gaps={
            "eutils.ncbi.nlm.nih.gov": config["ingestion"]["minimum_gap_seconds"].get(
                "ncbi.nlm.nih.gov", 0.5
            ),
            "default": config["ingestion"]["minimum_gap_seconds"].get("default", 0.2),
        },
        retries=int(config["ingestion"].get("retries", 4)),
        timeout_seconds=int(config["ingestion"].get("timeout_seconds", 30)),
    )
    ingestion = config["ingestion"]
    topic_map = None if draft_map_only else load_topic_map(topic_map_path, conditions_path)
    sources_path = raw_root / "sources.json"
    sources = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.exists() else {}
    previous_archive_date = sources.get("medlineplus", {}).get("date")
    if not sources.get("run_date") or refresh:
        sources["run_date"] = date.today().isoformat()

    index = client.fetch(ingestion["medlineplus_index_url"], Path("medlineplus") / "xml-index.html")
    archive_url, archive_date = _latest_medlineplus_archive(
        index, ingestion["medlineplus_index_url"], ingestion["medlineplus_xml_pattern"]
    )
    archive_path = Path("medlineplus") / f"topics-{archive_date}.zip"
    client.fetch(archive_url, archive_path)
    if previous_archive_date != archive_date:
        sources["run_date"] = date.today().isoformat()
    mplus_xml = _extract_mplus_archive(
        raw_root, raw_root / archive_path, archive_date, refresh=refresh
    )
    sources["medlineplus"] = {"archive": archive_path.name, "date": archive_date}

    genetics_url = ingestion["genetics_compendium_url"]
    genetics_path = Path("genetics") / "ghr-summaries.xml"
    client.fetch(genetics_url, genetics_path)
    genetics_index_path = Path("genetics") / "TopicIndex.xml"
    client.fetch(ingestion["genetics_topic_index_url"], genetics_index_path)
    sources["genetics"] = {"compendium": genetics_path.name}

    if draft_map_only:
        sources["files"] = _cached_source_files(raw_root)
        sources_path.write_text(json.dumps(sources, sort_keys=True, indent=2), encoding="utf-8")
        fetch_summary = client.write_summary()
        return {
            "sources": sources,
            "medlineplus_xml": mplus_xml,
            "genetics_xml": raw_root / genetics_path,
            "genetics_index_xml": raw_root / genetics_index_path,
            "fetch_summary": fetch_summary,
        }

    readme_url = ingestion["pmc_bucket_url"].rstrip("/") + "/README.txt"
    readme_bytes = client.fetch(readme_url, Path("pmc") / "README.txt")
    sources["pmc_readme_sha256"] = hashlib.sha256(readme_bytes).hexdigest()
    cap = int(ingestion["pmc_cap_per_topic"])
    retmax = cap * int(ingestion["pmc_search_multiplier"])
    rejected: list[dict] = []
    article_topics: dict[str, list[str]] = {}
    examined: dict[str, int] = {}
    page_dates: dict[str, str] = {}
    missing_genetics: list[dict] = []

    genetics_root = ET.parse(raw_root / genetics_path).getroot()
    genetics_records = {}
    for condition in genetics_root.iter():
        if local_name(condition.tag) != "health-condition-summary":
            continue
        url_node = next(
            (node for node in condition.iter() if local_name(node.tag) == "ghr-page"), None
        )
        review_node = next(
            (node for node in condition.iter() if local_name(node.tag) == "reviewed"), None
        )
        published_node = next(
            (node for node in condition.iter() if local_name(node.tag) == "published"), None
        )
        if url_node is not None:
            slug = " ".join(url_node.itertext()).rstrip("/").rsplit("/", 1)[-1]
            genetics_records[slug] = bool(
                (review_node is not None and review_node.text)
                or (published_node is not None and published_node.text)
            )

    condition_files = []
    for topic, entry in topic_map.items():
        slug = entry.get("genetics_slug")
        if slug and slug not in genetics_records:
            fetched_condition = _fetch_genetics_condition(client, slug, missing_genetics)
            if fetched_condition is not None:
                condition_path, condition_xml = fetched_condition
                condition_files.append(condition_path.as_posix())
                if condition_path.suffix == ".json":
                    condition_data = json.loads(condition_xml)
                    has_date = bool(
                        condition_data.get("reviewed") or condition_data.get("published")
                    )
                else:
                    condition_root = ET.fromstring(condition_xml)
                    has_date = any(
                        local_name(node.tag) in {"reviewed", "published"}
                        and bool((node.text or "").strip())
                        for node in condition_root.iter()
                    )
                genetics_records[slug] = has_date
        if slug and not genetics_records.get(slug, False):
            page_url = f"https://medlineplus.gov/genetics/condition/{slug}/"
            page = _fetch_optional_genetics_resource(
                client,
                page_url,
                Path("genetics") / "pages" / f"{slug}.html",
                slug,
                "html-page",
                missing_genetics,
            )
            if page is not None:
                page_date = _last_updated_date(page)
                if page_date:
                    page_dates[slug] = page_date

        candidates, search_path = _pmc_search(client, config, topic, entry, retmax)
        accepted = 0
        examined[topic] = 0
        for pmcid in candidates:
            if accepted >= cap:
                break
            examined[topic] += 1
            versions = _pmc_versions(client, ingestion["pmc_bucket_url"], pmcid)
            if not versions:
                rejected.append(
                    {"pmcid": pmcid, "licence": None, "reason": "no_version_prefix", "topic": topic}
                )
                continue
            version = versions[-1]
            metadata, metadata_path = _fetch_pmc_metadata(
                client, ingestion["pmc_bucket_url"], pmcid, version
            )
            reason = pmc_rejection_reason(
                metadata.get("license_code"), metadata.get("is_manuscript")
            )
            key = f"{pmcid}.{version}"
            if reason:
                rejected.append(
                    {
                        "pmcid": pmcid,
                        "licence": metadata.get("license_code"),
                        "reason": reason,
                        "topic": topic,
                    }
                )
                continue
            _fetch_pmc_xml(client, ingestion["pmc_bucket_url"], pmcid, version, metadata)
            accepted += 1
            article_topics.setdefault(key, [])
            if topic not in article_topics[key]:
                article_topics[key].append(topic)
            metadata_path.with_suffix(".topics.json").write_text(
                json.dumps(article_topics[key], ensure_ascii=False), encoding="utf-8"
            )
        sources.setdefault("pmc_queries", {})[topic] = {
            "search_cache": search_path.relative_to(raw_root).as_posix(),
            "candidates_examined": examined[topic],
            "accepted": accepted,
        }

    (raw_root / "rejections.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rejected),
        encoding="utf-8",
    )
    (raw_root / "page_dates.json").write_text(
        json.dumps(page_dates, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    sources["pmc_articles_by_topic"] = article_topics
    genetics_sources = sources.setdefault("genetics", {})
    genetics_sources["per_condition_files"] = condition_files
    genetics_sources["missing_conditions"] = missing_genetics
    sources["rejections"] = rejected
    sources["files"] = _cached_source_files(raw_root)
    sources_path.write_text(json.dumps(sources, sort_keys=True, indent=2), encoding="utf-8")
    fetch_summary = client.write_summary()
    return {
        "sources": sources,
        "examined": examined,
        "rejections": rejected,
        "fetch_summary": fetch_summary,
    }
