from dataclasses import dataclass, asdict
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

    def header(self) -> str:
        return f"{self.title} > {self.section}"

    def evidence(self) -> dict:
        return asdict(self)
