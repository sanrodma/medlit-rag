import json
import shutil
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest
import yaml

from medlitrag.chunking import chunk_section, is_excluded_section
from medlitrag.corpus import load_runtime_corpus
from medlitrag.coverage import build_coverage_report
from medlitrag.fallback_corpus import GENETICS_FIXTURE_DATE_EXCEPTIONS, load_demo_passages
from medlitrag.ingest.fetch import (
    _fetch_genetics_condition,
    _fetch_optional_genetics_resource,
    _latest_medlineplus_archive,
)
from medlitrag.ingest.http import CachedHTTPClient, FetchError
from medlitrag.ingest.mapping import draft_topic_map, load_topic_map
from medlitrag.ingest.parsers import (
    parse_date,
    parse_genetics_compendium,
    parse_genetics_json,
    parse_medlineplus_topics,
    parse_pmc_article,
    pmc_licence_allowed,
    pmc_rejection_reason,
)
from medlitrag.ingest.snapshot import build_snapshot, load_snapshot
from medlitrag.pipeline import MedLitPipeline

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "ingest"


@pytest.mark.parametrize(
    ("licence", "manuscript", "allowed"),
    [
        ("CC0", False, True),
        ("CC BY", False, True),
        ("CC BY 4.0", False, True),
        ("CC BY-NC", False, False),
        ("CC BY-NC-ND", False, False),
        ("CC BY-SA", False, False),
        ("", False, False),
        (None, False, False),
        ("CC0", True, False),
    ],
)
def test_pmc_license_filter(licence, manuscript, allowed):
    assert pmc_licence_allowed(licence, manuscript) is allowed
    assert (pmc_rejection_reason(licence, manuscript) is None) is allowed


def test_section_exclusions_and_sentence_bounded_chunking():
    assert is_excluded_section("Pharmacological treatment")
    assert is_excluded_section("Patient drug interactions")
    assert not is_excluded_section("Treatment outcomes")
    chunks = chunk_section(
        "doc",
        "Title",
        "Overview",
        "One complete sentence. " + " ".join(["word"] * 400),
        max_chars=1200,
    )
    assert chunks
    assert all(len(chunk) <= 1200 for chunk in chunks)
    assert chunks[0].startswith("One complete sentence.")
    assert chunk_section("doc", "Title", "Dosage", "10 mg daily") == []


def test_medlineplus_parser_keeps_english_spanish_and_rejects_restricted_urls():
    xml = (FIXTURES / "medlineplus_topics.xml").read_bytes()
    passages = parse_medlineplus_topics(xml, "2026-12-18", max_chars=50)
    assert {passage.language for passage in passages} == {"en", "es"}
    assert all("Blocked" not in passage.title for passage in passages)
    assert all(
        not any(part in passage.url for part in ("/druginfo/", "/ency/", "/natural/"))
        for passage in passages
    )
    assert all("<p>" not in passage.text for passage in passages)
    assert all(passage.licence == "U.S. federal public domain" for passage in passages)
    assert all(
        passage.credit == "Source: MedlinePlus, National Library of Medicine"
        for passage in passages
    )
    assert all(len(passage.text) <= 50 for passage in passages)


def test_genetics_parser_uses_review_date_and_html_date_fallback():
    xml = (FIXTURES / "genetics.xml").read_bytes()
    passages = parse_genetics_compendium(
        xml,
        "2026-12-18",
        page_dates={"condition-without-date": "2022-11-01"},
    )
    dated = [passage for passage in passages if passage.title == "Condition With Date"]
    fallback = [passage for passage in passages if passage.title == "Condition Without Date"]
    assert dated and all(passage.publication_date == "2025-03" for passage in dated)
    assert fallback and all(passage.publication_year == 2022 for passage in fallback)
    assert all(passage.section in {"Description", "Frequency"} for passage in passages)
    assert all(passage.language == "en" for passage in passages)


def test_genetics_json_fallback_keeps_dated_sections_and_filters_other_roles():
    passages = parse_genetics_json(
        (FIXTURES / "genetics_condition.json").read_bytes(),
        "2026-12-18",
    )
    assert passages
    assert all(passage.title == "Synthetic JSON Condition" for passage in passages)
    assert all(passage.publication_date == "2024-02" for passage in passages)
    assert all(passage.section == "Description" for passage in passages)
    assert all("unrelated" not in passage.text for passage in passages)


def test_full_dates_are_normalized_without_a_time_component():
    assert parse_date("2025-03-10") == "2025-03-10"
    assert parse_date("March 10, 2025") == "2025-03-10"


def test_pmc_parser_carries_attribution_filters_sections_and_dose_text():
    metadata = json.loads((FIXTURES / "pmc" / "PMC900001.1.json").read_text())
    xml = (FIXTURES / "pmc" / "PMC900001.1.xml").read_bytes()
    passages, stats = parse_pmc_article(
        metadata,
        xml,
        "2026-12-18",
        topic="Sample Condition",
        excluded_words=["dose", "drug"],
    )
    assert passages
    assert all(passage.pmcid == "PMC900001" for passage in passages)
    assert all(passage.article_version == "1" for passage in passages)
    assert all(passage.publication_year == 2025 for passage in passages)
    assert all(
        "Example" in passage.credit and "creativecommons.org" in passage.credit
        for passage in passages
    )
    assert all("References" not in passage.section for passage in passages)
    assert all("Drug dosage" not in passage.section for passage in passages)
    assert all("dose is 10 mg" not in passage.text for passage in passages)
    assert stats["excluded_sections"]["drug"] >= 1
    assert stats["excluded_sections"]["references"] == 1
    assert stats["dose_drops"] == 1
    assert stats["tables_figures_dropped"] == 2
    assert all(passage.heldout == passages[0].heldout for passage in passages)
    repeat, _ = parse_pmc_article(metadata, xml, "2026-12-18")
    assert [passage.heldout for passage in passages] == [passage.heldout for passage in repeat]


def test_pmc_parser_rejects_metadata_before_parsing_xml():
    metadata = json.loads((FIXTURES / "pmc" / "PMC900003.1.json").read_text())
    passages, stats = parse_pmc_article(
        metadata, (FIXTURES / "pmc" / "PMC900003.1.xml").read_bytes(), "2026-12-18"
    )
    assert passages == []
    assert stats["rejection"] == "missing_or_unapproved_licence"


class _FakeResponse:
    status = 200
    headers = {"Content-Length": "7"}

    def __init__(self, content):
        self.content = content

    def read(self):
        return self.content

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


def test_http_client_retries_caches_and_redacts_secrets(tmp_path):
    calls = []

    def opener(request, timeout):
        calls.append((request, timeout))
        if len(calls) == 1:
            raise HTTPError(
                request.full_url,
                429,
                "rate limited",
                {"Retry-After": "0"},
                None,
            )
        return _FakeResponse(b"payload")

    client = CachedHTTPClient(
        tmp_path,
        contact_email="secret@example.test",
        opener=opener,
        sleep=lambda _: None,
    )
    url = "https://example.test/data?api_key=topsecret"
    result = client.fetch(url, Path("cache") / "data.bin")
    assert result == b"payload"
    assert calls[-1][0].get_header("User-agent").startswith("medlit-rag/0.1.0")
    assert calls[-1][1] == 30
    assert client.fetch(url, Path("cache") / "data.bin") == b"payload"
    assert len(calls) == 2
    client.write_summary()
    logs = (tmp_path / "fetch_log.jsonl").read_text(encoding="utf-8")
    assert "secret@example.test" not in logs
    assert "topsecret" not in logs
    assert '"event": "run_summary"' in logs


def test_http_client_requires_contact_and_checks_md5(tmp_path):
    with pytest.raises(FetchError, match="MEDLIT_CONTACT_EMAIL"):
        CachedHTTPClient(tmp_path, contact_email="").fetch("https://example.test", "file")
    payload = b"payload"
    client = CachedHTTPClient(
        tmp_path,
        contact_email="test@example.test",
        opener=lambda *_args, **_kwargs: _FakeResponse(payload),
    )
    with pytest.raises(FetchError, match="MD5 mismatch"):
        client.fetch(
            "https://example.test/file",
            "file.bin",
            expected_md5="00000000000000000000000000000000",
        )


def test_missing_optional_genetics_resources_are_logged_but_other_errors_propagate():
    class Client:
        def __init__(self, status_code):
            self.status_code = status_code

        def fetch(self, *_):
            raise FetchError("source unavailable", status_code=self.status_code)

    missing = []
    assert (
        _fetch_optional_genetics_resource(
            Client(404),
            "https://example.test/condition.xml",
            Path("condition.xml"),
            "condition",
            "per-condition-xml",
            missing,
        )
        is None
    )
    assert missing == [{"slug": "condition", "resource": "per-condition-xml", "status": 404}]
    with pytest.raises(FetchError, match="source unavailable"):
        _fetch_optional_genetics_resource(
            Client(503),
            "https://example.test/condition.xml",
            Path("condition.xml"),
            "condition",
            "per-condition-xml",
            missing,
        )


def test_genetics_condition_fetch_tries_json_after_xml_404():
    class Client:
        def __init__(self):
            self.urls = []

        def fetch(self, url, _):
            self.urls.append(url)
            if url.endswith(".xml"):
                raise FetchError("not found", status_code=404)
            return b'{"name":"Synthetic"}'

    client = Client()
    missing = []
    result = _fetch_genetics_condition(client, "synthetic-condition", missing)

    assert result is not None
    assert result[0].suffix == ".json"
    assert client.urls[0].endswith(".xml")
    assert client.urls[1].endswith(".json")
    assert missing == [
        {"slug": "synthetic-condition", "resource": "per-condition-xml", "status": 404}
    ]


def test_latest_medlineplus_archive_uses_newest_published_link():
    index = (
        b'<a href="/xml/mplus_topics_compressed_2026-12-17.zip">old</a>'
        b'<a href="/xml/mplus_topics_compressed_2026-12-19.zip">new</a>'
    )
    url, archive_date = _latest_medlineplus_archive(
        index,
        "https://medlineplus.gov/xml.html",
        r"mplus_topics_compressed_([0-9]{4}-[0-9]{2}-[0-9]{2})\.zip",
    )
    assert url.endswith("mplus_topics_compressed_2026-12-19.zip")
    assert archive_date == "2026-12-19"


def test_topic_map_draft_is_complete_but_requires_author_approval(tmp_path):
    conditions = tmp_path / "conditions.yaml"
    conditions.write_text(
        "tiers:\n  common:\n    - Sample Condition\n    - Unmatched Topic\n", encoding="utf-8"
    )
    draft, report = draft_topic_map(
        conditions,
        FIXTURES / "medlineplus_topics.xml",
        FIXTURES / "genetics.xml",
    )
    assert set(draft["topics"]) == {"Sample Condition", "Unmatched Topic"}
    assert report["matched"] == ["Sample Condition"]
    assert report["unmatched"] == ["Unmatched Topic"]
    topic_map_path = tmp_path / "topic_map.yaml"
    topic_map_path.write_text(yaml.safe_dump(draft), encoding="utf-8")
    with pytest.raises(ValueError, match="draft"):
        load_topic_map(topic_map_path, conditions)
    draft["approved"] = True
    topic_map_path.write_text(yaml.safe_dump(draft), encoding="utf-8")
    assert len(load_topic_map(topic_map_path, conditions)) == 2


def test_topic_map_uses_genetics_topic_index_other_names(tmp_path):
    conditions = tmp_path / "conditions.yaml"
    conditions.write_text("tiers:\n  rare:\n    - Sample Condition\n", encoding="utf-8")
    index = tmp_path / "TopicIndex.xml"
    index.write_text(
        "<topics><topic><url>https://medlineplus.gov/genetics/condition/sample-condition</url>"
        "<title>Alternate name</title><other_names>Sample Condition</other_names></topic></topics>",
        encoding="utf-8",
    )
    draft, report = draft_topic_map(
        conditions,
        FIXTURES / "medlineplus_topics.xml",
        FIXTURES / "genetics.xml",
        index,
    )
    assert draft["topics"]["Sample Condition"]["genetics_slug"] == "sample-condition"
    assert report["matched"] == ["Sample Condition"]


def _create_small_build_inputs(tmp_path):
    raw = tmp_path / "raw"
    (raw / "medlineplus").mkdir(parents=True)
    (raw / "genetics").mkdir()
    (raw / "pmc" / "articles").mkdir(parents=True)
    shutil.copyfile(
        FIXTURES / "medlineplus_topics.xml", raw / "medlineplus" / "topics-2026-12-18.xml"
    )
    shutil.copyfile(FIXTURES / "genetics.xml", raw / "genetics" / "ghr-summaries.xml")
    sources = {
        "run_date": "2026-12-18",
        "medlineplus": {"archive": "topics-2026-12-18.zip", "date": "2026-12-18"},
        "pmc_readme_sha256": "abc123",
    }
    (raw / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    for source_file in (FIXTURES / "pmc").glob("*"):
        shutil.copyfile(source_file, raw / "pmc" / "articles" / source_file.name)
    (raw / "pmc" / "articles" / "PMC900001.1.topics.json").write_text(
        '["Sample Condition"]', encoding="utf-8"
    )
    config = tmp_path / "default.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "ingestion": {
                    "max_chunk_chars": 1200,
                    "excluded_section_words": ["dose", "dosage", "drug"],
                    "excluded_section_names": ["references", "funding"],
                    "dose_pattern": None,
                }
            }
        ),
        encoding="utf-8",
    )
    conditions = tmp_path / "conditions.yaml"
    conditions.write_text(
        "tiers:\n  common:\n    - Sample Condition\n    - Condicion de muestra\n",
        encoding="utf-8",
    )
    topic_map = tmp_path / "topic_map.yaml"
    topic_map.write_text(
        yaml.safe_dump(
            {
                "approved": True,
                "topics": {
                    "Sample Condition": {
                        "topic": "Sample Condition",
                        "tier": "common",
                        "medlineplus_titles": {"en": ["Sample Condition"], "es": []},
                        "genetics_slug": None,
                    },
                    "Condicion de muestra": {
                        "topic": "Condicion de muestra",
                        "tier": "common",
                        "medlineplus_titles": {"en": [], "es": ["Condicion de muestra"]},
                        "genetics_slug": None,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return raw, tmp_path / "data", config, conditions, topic_map


def test_snapshot_build_is_offline_deterministic_and_loadable(tmp_path, monkeypatch):
    raw, output, config, conditions, topic_map = _create_small_build_inputs(tmp_path)
    monkeypatch.setattr(
        "medlitrag.ingest.http.urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("network used")),
    )
    first = build_snapshot(raw, output, config, conditions, topic_map)
    first_files = {
        path.name: path.read_bytes()
        for path in first.iterdir()
        if path.is_file() and path.name != "manifest.json"
    }
    first_manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    second = build_snapshot(raw, output, config, conditions, topic_map)
    second_files = {
        path.name: path.read_bytes()
        for path in second.iterdir()
        if path.is_file() and path.name != "manifest.json"
    }
    second_manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    assert first == second
    assert first_files == second_files
    assert first_manifest["content_hash"] == second_manifest["content_hash"]
    assert first_manifest["counts"]["documents_by_language"]
    first_manifest.pop("build")
    second_manifest.pop("build")
    assert first_manifest == second_manifest
    passages, manifest = load_snapshot(first)
    assert passages
    assert manifest["version"] == first.name
    assert (first / "spanish_readiness.json").is_file()
    card = (first / "README.md").read_text(encoding="utf-8")
    assert "## Acceptable use" in card
    assert "Each user is solely responsible for how they use the outputs." in card


def test_snapshot_prefers_date_from_per_condition_genetics_file(tmp_path):
    raw, output, config, conditions, topic_map = _create_small_build_inputs(tmp_path)
    compendium = raw / "genetics" / "ghr-summaries.xml"
    compendium.write_text(
        compendium.read_text(encoding="utf-8").replace("<reviewed>2025-03</reviewed>", ""),
        encoding="utf-8",
    )
    (raw / "genetics" / "conditions").mkdir()
    (raw / "genetics" / "conditions" / "condition-with-date.xml").write_text(
        "<summaries><health-condition-summary><name>Condition With Date</name>"
        "<ghr-page>https://medlineplus.gov/genetics/condition/condition-with-date</ghr-page>"
        "<reviewed>2025-03-10</reviewed><text-list><text><text-role>description</text-role>"
        "<html><p>A condition page with its reviewed date.</p></html></text></text-list>"
        "</health-condition-summary></summaries>",
        encoding="utf-8",
    )
    mapping = yaml.safe_load(topic_map.read_text(encoding="utf-8"))
    mapping["topics"]["Sample Condition"]["genetics_slug"] = "condition-with-date"
    topic_map.write_text(yaml.safe_dump(mapping), encoding="utf-8")

    snapshot = build_snapshot(raw, output, config, conditions, topic_map)
    rows = [
        json.loads(line)
        for line in (snapshot / "passages.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    genetics = [row for row in rows if row["source"] == "MedlinePlus Genetics"]
    assert genetics
    assert all(row["publication_date"] == "2025-03-10" for row in genetics)


def test_snapshot_loads_per_condition_genetics_json_fallback(tmp_path):
    raw, output, config, conditions, topic_map = _create_small_build_inputs(tmp_path)
    (raw / "genetics" / "conditions").mkdir()
    shutil.copyfile(
        FIXTURES / "genetics_condition.json",
        raw / "genetics" / "conditions" / "synthetic-json-condition.json",
    )
    mapping = yaml.safe_load(topic_map.read_text(encoding="utf-8"))
    mapping["topics"]["Sample Condition"]["genetics_slug"] = "synthetic-json-condition"
    topic_map.write_text(yaml.safe_dump(mapping), encoding="utf-8")

    snapshot = build_snapshot(raw, output, config, conditions, topic_map)
    rows = [
        json.loads(line)
        for line in (snapshot / "passages.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    genetics = [row for row in rows if row["source"] == "MedlinePlus Genetics"]
    assert genetics
    assert all(row["publication_date"] == "2024-02" for row in genetics)
    assert all(row["title"] == "Synthetic JSON Condition" for row in genetics)


def test_coverage_reports_floor_warnings_and_swap_footer(tmp_path):
    conditions = tmp_path / "conditions.yaml"
    conditions.write_text(
        "tiers:\n  rare:\n    - Old Topic\n    - Sample Condition\n    - Another Topic\n"
        "frequency_metadata:\n  Sample Condition: "
        "{frequency_per_10k: null, frequency_source_url: null, frequency_source_date: null}\n",
        encoding="utf-8",
    )
    swaps = tmp_path / "swaps.yaml"
    swaps.write_text(
        "swaps:\n"
        "  - {old_topic: Old Topic, new_topic: Another Topic, tier: rare, "
        "reason: test, date: '2026-12-18'}\n",
        encoding="utf-8",
    )
    report = build_coverage_report([], conditions, documents=[], swaps_path=swaps)
    topic = report["topics"]["Sample Condition"]
    assert not topic["passes_pmc_floor"]
    assert any("Frequency" in warning for warning in topic["warnings"])
    assert report["swaps"][0]["new_topic"] == "Another Topic"


def test_coverage_rejects_cross_tier_swaps(tmp_path):
    conditions = tmp_path / "conditions.yaml"
    conditions.write_text("tiers:\n  rare:\n    - Old Topic\n  common:\n    - New Topic\n")
    swaps = tmp_path / "swaps.yaml"
    swaps.write_text(
        "swaps:\n"
        "  - {old_topic: Old Topic, new_topic: New Topic, tier: rare, "
        "reason: test, date: '2026-12-18'}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="same tier"):
        build_coverage_report([], conditions, documents=[], swaps_path=swaps)


def test_app_corpus_loader_uses_local_snapshot_then_fixture(tmp_path, monkeypatch):
    raw, output, config, conditions, topic_map = _create_small_build_inputs(tmp_path)
    snapshot = build_snapshot(raw, output, config, conditions, topic_map)
    import medlitrag.corpus as corpus_module

    monkeypatch.setattr(
        corpus_module,
        "get_config",
        lambda: {"dataset": {"repository_id": "example/corpus", "revision": "a" * 40}},
    )
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("local snapshot was not preferred")),
    )
    monkeypatch.setenv("MEDLIT_SNAPSHOT_DIR", str(snapshot))
    corpus = load_runtime_corpus()
    assert corpus.snapshot_version == snapshot.name
    assert "Snapshot corpus:" in corpus.status
    assert "retrieved 2026-12-18" in corpus.status
    monkeypatch.delenv("MEDLIT_SNAPSHOT_DIR")
    downloaded = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda **kwargs: downloaded.append(kwargs) or str(snapshot),
    )
    corpus = load_runtime_corpus()
    assert corpus.snapshot_version == snapshot.name
    assert downloaded[0]["revision"] == "a" * 40
    assert downloaded[0]["allow_patterns"] == [
        "snapshots/*/passages.jsonl",
        "snapshots/*/manifest.json",
        "snapshots/*/spanish_readiness.json",
    ]
    monkeypatch.setattr(corpus_module, "get_config", lambda: {"dataset": {}})
    fixture = load_runtime_corpus()
    assert "Demo fixture corpus: 21 passages" in fixture.status


def test_publish_uploads_snapshot_card_to_dataset_root(tmp_path, monkeypatch):
    from medlitrag.publish import REQUIRED_SNAPSHOT_FILES, publish_snapshot

    snapshot = tmp_path / "20261218-12345678"
    snapshot.mkdir()
    for name in REQUIRED_SNAPSHOT_FILES:
        (snapshot / name).write_text(
            '{"version":"20261218-12345678"}' if name == "manifest.json" else "snapshot",
            encoding="utf-8",
        )
    api = Mock()
    api.upload_folder.return_value.oid = "a" * 40
    monkeypatch.setattr("medlitrag.publish.HfApi", lambda **_: api)
    monkeypatch.setenv("HF_TOKEN", "test-token")

    revision = publish_snapshot(snapshot, "example/corpus")

    assert revision == "a" * 40
    assert api.upload_file.call_args.kwargs["path_in_repo"] == "README.md"
    assert api.upload_folder.call_args.kwargs["path_in_repo"] == "snapshots/20261218-12345678"


def test_abstention_omits_empty_nearest_sources_heading(monkeypatch):
    pipeline = MedLitPipeline()
    monkeypatch.setattr(pipeline.retrieval, "retrieve", lambda *args, **kwargs: ([], False))
    result = pipeline.answer("unmatched question")
    assert "Nearest sources:" not in result.answer
    assert "No LLM was used" in result.answer


def test_fixture_genetics_publication_years_or_documented_exceptions():
    genetics = [p for p in load_demo_passages() if p.source == "MedlinePlus Genetics"]
    assert all(
        passage.publication_year is not None or passage.id in GENETICS_FIXTURE_DATE_EXCEPTIONS
        for passage in genetics
    )
    assert next(p for p in genetics if p.title == "Alkaptonuria").publication_year == 2025
    assert next(p for p in genetics if p.title == "Gaucher Disease").publication_year == 2022
