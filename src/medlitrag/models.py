from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class Passage:
    id: str
    source: str
    title: str
    section: str
    text: str
    url: str
    licence: str
    credit: str
    retrieval_date: str
    document_id: str
    publication_year: Optional[int] = None
    language: str = "en"
    publication_date: Optional[str] = None
    authors: Optional[str] = None
    journal: Optional[str] = None
    pmcid: Optional[str] = None
    article_version: Optional[str] = None
    heldout: bool = False

    def header(self) -> str:
        return f"{self.title} > {self.section}"

    def evidence(self) -> dict:
        return asdict(self)
