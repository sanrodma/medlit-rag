import hashlib
import html
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from html.parser import HTMLParser
from typing import Iterable

from medlitrag.chunking import DEFAULT_EXCLUDED_SECTION_WORDS, chunk_section, is_excluded_section
from medlitrag.models import Passage

MEDLINEPLUS_CREDIT = "Source: MedlinePlus, National Library of Medicine"
PMC_EXCLUDED_SECTION_NAMES = {
    "acknowledgment",
    "acknowledgments",
    "acknowledgement",
    "acknowledgements",
    "author contributions",
    "author contribution",
    "conflict of interest",
    "conflicts of interest",
    "data availability",
    "funding",
    "references",
    "reference",
    "supplementary material",
    "supplemental material",
}
PMC_DROPPED_TAGS = {
    "table-wrap",
    "fig",
    "disp-formula",
    "inline-formula",
    "supplementary-material",
    "supplementary-materials",
}
DOSE_EXPRESSION = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|[µμ]g|g|mL|IU|units?)"
    r"(?:\s*(?:/|per)\s*(?:kg|day|dose))?\b",
    re.IGNORECASE,
)
FORBIDDEN_MEDLINEPLUS_URL_PARTS = ("/druginfo/", "/ency/", "/natural/")


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def clean_markup(value: str) -> str:
    extractor = _TextExtractor()
    extractor.feed(html.unescape(value))
    return " ".join(" ".join(extractor.parts).split())


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child_text(element: ET.Element, name: str) -> str:
    child = next((item for item in element.iter() if local_name(item.tag) == name), None)
    if child is None:
        return ""
    return clean_markup(" ".join(child.itertext()))


def parse_date(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}", value) or re.fullmatch(r"\d{4}", value):
        return value
    for pattern in ("%m/%d/%Y", "%Y-%m-%d", "%B %d, %Y", "%b %d, %Y"):
        try:
            parsed = datetime.strptime(value, pattern)
            return parsed.date().isoformat()
        except ValueError:
            continue
    return None


def _passage_id(source: str, document_id: str, section: str, text: str) -> str:
    digest = hashlib.sha256(f"{source}\0{document_id}\0{section}\0{text}".encode()).hexdigest()[:16]
    return f"{source.casefold().replace(' ', '-')}-{digest}"


def _chunk_passages(
    *,
    source: str,
    document_id: str,
    title: str,
    section: str,
    text: str,
    url: str,
    licence: str,
    credit: str,
    retrieval_date: str,
    language: str,
    publication_date: str | None,
    authors: str | None = None,
    journal: str | None = None,
    pmcid: str | None = None,
    article_version: str | None = None,
    heldout: bool = False,
    max_chars: int = 1200,
    excluded_words: Iterable[str] = DEFAULT_EXCLUDED_SECTION_WORDS,
) -> list[Passage]:
    result = []
    for chunk in chunk_section(
        document_id, title, section, text, max_chars=max_chars, excluded_words=excluded_words
    ):
        result.append(
            Passage(
                id=_passage_id(source, document_id, section, chunk),
                source=source,
                title=title,
                section=section,
                text=chunk,
                url=url,
                licence=licence,
                credit=credit,
                retrieval_date=retrieval_date,
                document_id=document_id,
                publication_date=publication_date,
                publication_year=int(publication_date[:4]) if publication_date else None,
                language=language,
                authors=authors,
                journal=journal,
                pmcid=pmcid,
                article_version=article_version,
                heldout=heldout,
            )
        )
    return result


def parse_medlineplus_topics(
    xml_data: bytes,
    retrieval_date: str,
    max_chars: int = 1200,
) -> list[Passage]:
    root = ET.fromstring(xml_data)
    passages = []
    for topic in (item for item in root.iter() if local_name(item.tag) == "health-topic"):
        title = topic.get("title", "").strip()
        url = topic.get("url", "").strip()
        if (
            not title
            or not url
            or any(part in url.casefold() for part in FORBIDDEN_MEDLINEPLUS_URL_PARTS)
        ):
            continue
        summary = child_text(topic, "full-summary")
        language = "es" if topic.get("language", "").casefold() == "spanish" else "en"
        publication_date = parse_date(topic.get("date-updated") or topic.get("date-created"))
        document_id = (
            f"medlineplus-{topic.get('id') or title.casefold().replace(' ', '-')}-{language}"
        )
        passages.extend(
            _chunk_passages(
                source="MedlinePlus",
                document_id=document_id,
                title=title,
                section="Overview",
                text=summary,
                url=url,
                licence="U.S. federal public domain",
                credit=MEDLINEPLUS_CREDIT,
                retrieval_date=retrieval_date,
                language=language,
                publication_date=publication_date,
                max_chars=max_chars,
            )
        )
    return passages


def parse_genetics_compendium(
    xml_data: bytes,
    retrieval_date: str,
    slugs: set[str] | None = None,
    max_chars: int = 1200,
    page_dates: dict[str, str] | None = None,
) -> list[Passage]:
    root = ET.fromstring(xml_data)
    selected_slugs = {slug.casefold().rstrip("/") for slug in slugs} if slugs else None
    passages = []
    allowed_roles = {"description", "frequency", "causes", "inheritance", "other names"}
    for condition in (
        item for item in root.iter() if local_name(item.tag) == "health-condition-summary"
    ):
        url = child_text(condition, "ghr-page")
        slug = url.rstrip("/").rsplit("/", 1)[-1].casefold()
        if selected_slugs is not None and slug not in selected_slugs:
            continue
        title = child_text(condition, "name")
        if not title or "/condition/" not in url:
            continue
        publication_date = (
            parse_date(child_text(condition, "reviewed"))
            or parse_date(child_text(condition, "published"))
            or (page_dates or {}).get(slug)
        )
        document_id = f"medlineplus-genetics-{slug}"
        text_list = next(
            (element for element in condition if local_name(element.tag) == "text-list"), None
        )
        if text_list is None:
            continue
        for section_node in text_list:
            if local_name(section_node.tag) != "text":
                continue
            role = child_text(section_node, "text-role").strip()
            if role.casefold() not in allowed_roles:
                continue
            body = " ".join(
                clean_markup(" ".join(node.itertext()))
                for node in section_node
                if local_name(node.tag) != "text-role"
            ).strip()
            passages.extend(
                _chunk_passages(
                    source="MedlinePlus Genetics",
                    document_id=document_id,
                    title=title,
                    section=role.title(),
                    text=body,
                    url=url,
                    licence="U.S. federal public domain",
                    credit=MEDLINEPLUS_CREDIT,
                    retrieval_date=retrieval_date,
                    language="en",
                    publication_date=publication_date,
                    max_chars=max_chars,
                )
            )
    return passages


def parse_genetics_json(
    json_data: bytes,
    retrieval_date: str,
    max_chars: int = 1200,
    page_dates: dict[str, str] | None = None,
) -> list[Passage]:
    condition = json.loads(json_data)
    url = str(condition.get("ghr_page", "")).strip()
    slug = url.rstrip("/").rsplit("/", 1)[-1].casefold()
    title = str(condition.get("name", "")).strip()
    if not title or "/condition/" not in url:
        return []
    publication_date = (
        parse_date(condition.get("reviewed"))
        or parse_date(condition.get("published"))
        or (page_dates or {}).get(slug)
    )
    document_id = f"medlineplus-genetics-{slug}"
    passages = []
    for item in condition.get("text-list", []):
        section = item.get("text", {})
        role = str(section.get("text-role", "")).strip()
        if role.casefold() not in {
            "description",
            "frequency",
            "causes",
            "inheritance",
            "other names",
        }:
            continue
        passages.extend(
            _chunk_passages(
                source="MedlinePlus Genetics",
                document_id=document_id,
                title=title,
                section=role.title(),
                text=clean_markup(str(section.get("html", ""))),
                url=url,
                licence="U.S. federal public domain",
                credit=MEDLINEPLUS_CREDIT,
                retrieval_date=retrieval_date,
                language="en",
                publication_date=publication_date,
                max_chars=max_chars,
            )
        )
    return passages


def pmc_licence_allowed(licence: str | None, is_manuscript: object = False) -> bool:
    if str(is_manuscript).strip().casefold() in {"yes", "true", "1"}:
        return False
    normalized = (licence or "").strip().upper().replace("-", " ")
    return normalized == "CC0" or bool(re.fullmatch(r"CC BY(?:\s+\d+(?:\.\d+)?)?", normalized))


def pmc_rejection_reason(licence: str | None, is_manuscript: object = False) -> str | None:
    if str(is_manuscript).strip().casefold() in {"yes", "true", "1"}:
        return "author_manuscript"
    if not pmc_licence_allowed(licence, is_manuscript):
        return "missing_or_unapproved_licence"
    return None


def _text_without_dropped_nodes(element: ET.Element) -> str:
    pieces: list[str] = []

    def visit(node: ET.Element) -> None:
        if local_name(node.tag) in PMC_DROPPED_TAGS:
            return
        if node.text:
            pieces.append(node.text)
        for child in node:
            visit(child)
            if child.tail:
                pieces.append(child.tail)

    visit(element)
    return clean_markup(" ".join(pieces))


def _section_label(section: ET.Element) -> str:
    title = next((node for node in section if local_name(node.tag) == "title"), None)
    return clean_markup(" ".join(title.itertext())) if title is not None else "Untitled section"


def _section_content(section: ET.Element) -> str:
    return " ".join(
        _text_without_dropped_nodes(node)
        for node in section
        if local_name(node.tag) not in {"title", "sec"}
    ).strip()


def _iter_pmc_sections(
    parent: ET.Element, parent_path: tuple[str, ...] = ()
) -> Iterable[tuple[str, ET.Element]]:
    for section in parent:
        if local_name(section.tag) != "sec":
            continue
        label = _section_label(section)
        path = parent_path + (label,)
        yield " > ".join(path), section
        yield from _iter_pmc_sections(section, path)


def _pmc_authors(article_meta: ET.Element) -> str:
    names = []
    for group in article_meta.iter():
        if local_name(group.tag) != "contrib" or group.get("contrib-type") not in (None, "author"):
            continue
        surname = child_text(group, "surname")
        given = child_text(group, "given-names")
        name = " ".join(part for part in (given, surname) if part)
        if name:
            names.append(name)
    return "; ".join(names)


def _pmc_date(article_meta: ET.Element) -> str | None:
    for pub_date in article_meta.iter():
        if local_name(pub_date.tag) != "pub-date":
            continue
        year = child_text(pub_date, "year")
        month = child_text(pub_date, "month")
        day = child_text(pub_date, "day")
        if year:
            if month.isdigit():
                month = month.zfill(2)
            elif month:
                try:
                    month = datetime.strptime(month[:3], "%b").strftime("%m")
                except ValueError:
                    month = ""
            if day.isdigit():
                day = day.zfill(2)
            return parse_date("-".join(part for part in (year, month, day) if part))
    return None


def is_dose_text(text: str, pattern: str | None = None) -> bool:
    matcher = re.compile(pattern, re.IGNORECASE) if pattern else DOSE_EXPRESSION
    return len(matcher.findall(text)) >= 2


def _is_excluded_pmc_heading(
    section: str,
    excluded_words: Iterable[str],
    excluded_section_names: Iterable[str] = PMC_EXCLUDED_SECTION_NAMES,
) -> str | None:
    normalized = " ".join(re.findall(r"[a-z]+", section.casefold()))
    if normalized in {name.casefold() for name in excluded_section_names}:
        return normalized
    if is_excluded_section(section, excluded_words):
        return next(
            (
                term.casefold()
                for term in excluded_words
                if term.casefold() == "pharmacolog"
                and "pharmacolog" in normalized
                or term.casefold() != "pharmacolog"
                and term.casefold() in normalized.split()
            ),
            normalized,
        )
    if normalized.startswith("appendix") or "appendix " in normalized:
        return "appendix"
    if normalized.startswith("conflict") or normalized.startswith("acknowledg"):
        return normalized.split()[0]
    return None


def parse_pmc_article(
    metadata: dict,
    xml_data: bytes,
    retrieval_date: str,
    topic: str = "",
    max_chars: int = 1200,
    excluded_words: Iterable[str] = DEFAULT_EXCLUDED_SECTION_WORDS,
    excluded_section_names: Iterable[str] = PMC_EXCLUDED_SECTION_NAMES,
    dose_pattern: str | None = None,
) -> tuple[list[Passage], dict]:
    licence = metadata.get("license_code") or metadata.get("license") or ""
    manuscript = metadata.get("is_manuscript", False)
    reason = pmc_rejection_reason(str(licence), manuscript)
    if reason:
        return [], {
            "rejection": reason,
            "licence": str(licence),
            "excluded_sections": {},
            "dose_drops": 0,
        }

    root = ET.fromstring(xml_data)
    article = next((node for node in root.iter() if local_name(node.tag) == "article"), root)
    article_meta = next(
        (node for node in article.iter() if local_name(node.tag) == "article-meta"), article
    )
    journal_meta = next(
        (node for node in article.iter() if local_name(node.tag) == "journal-meta"), article
    )
    title = child_text(article_meta, "article-title") or str(
        metadata.get("title", "Untitled PMC article")
    )
    pmcid = str(metadata.get("pmcid") or child_text(article_meta, "article-id"))
    if not pmcid.startswith("PMC"):
        pmcid = "PMC" + pmcid
    version = str(metadata.get("version", "1"))
    document_id = f"{pmcid}.{version}"
    authors = _pmc_authors(article_meta)
    journal = child_text(journal_meta, "journal-title") or str(metadata.get("journal", ""))
    publication_date = _pmc_date(article_meta)
    language = (
        article.get("{http://www.w3.org/XML/1998/namespace}lang", "en").casefold().split("-", 1)[0]
    )
    article_type = article.get("article-type", "")
    year = publication_date[:4] if publication_date else ""
    license_version = re.search(r"(\d+(?:\.\d+)?)", str(licence))
    by_version = license_version.group(1) if license_version else "4.0"
    licence_url = (
        str(metadata.get("license_url") or "https://creativecommons.org/publicdomain/zero/1.0/")
        if str(licence).upper() == "CC0"
        else str(
            metadata.get("license_url") or f"https://creativecommons.org/licenses/by/{by_version}/"
        )
    )
    credit = (
        f"{authors or 'Unknown author'}, {title}, {journal}, {year or 'n.d.'}, "
        f"{pmcid}, {licence} ({licence_url})."
    )
    abstract = next((node for node in article_meta if local_name(node.tag) == "abstract"), None)
    bodies: list[tuple[str, str]] = []
    if abstract is not None:
        bodies.append(("Abstract", _text_without_dropped_nodes(abstract)))
    body = next((node for node in article if local_name(node.tag) == "body"), None)
    excluded_counts: dict[str, int] = {}
    dose_drops = 0
    if body is not None:
        for section_path, section_node in _iter_pmc_sections(body):
            excluded = _is_excluded_pmc_heading(
                section_path, excluded_words, excluded_section_names
            )
            if excluded:
                excluded_counts[excluded] = excluded_counts.get(excluded, 0) + 1
                continue
            text = _section_content(section_node)
            if text:
                bodies.append((section_path, text))

    passages = []
    for section, text in bodies:
        chunks = chunk_section(
            document_id,
            title,
            section,
            text,
            max_chars=max_chars,
            excluded_words=excluded_words,
        )
        for chunk in chunks:
            if is_dose_text(chunk, dose_pattern):
                dose_drops += 1
                continue
            passages.extend(
                _chunk_passages(
                    source="PMC",
                    document_id=document_id,
                    title=title,
                    section=section,
                    text=chunk,
                    url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                    licence=str(licence),
                    credit=credit,
                    retrieval_date=retrieval_date,
                    language=language,
                    publication_date=publication_date,
                    authors=authors,
                    journal=journal,
                    pmcid=pmcid,
                    article_version=version,
                    heldout=int(hashlib.sha256(pmcid.encode()).hexdigest()[:8], 16) % 5 == 0,
                    max_chars=max_chars,
                    excluded_words=excluded_words,
                )
            )
    return passages, {
        "rejection": None,
        "licence": str(licence),
        "article_type": article_type,
        "excluded_sections": excluded_counts,
        "dose_drops": dose_drops,
        "tables_figures_dropped": sum(
            1 for node in article.iter() if local_name(node.tag) in PMC_DROPPED_TAGS
        ),
    }
