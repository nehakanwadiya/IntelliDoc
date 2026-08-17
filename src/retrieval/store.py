"""Evidence-first in-memory retrieval for a processed document."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import re
from typing import Any


@dataclass
class Evidence:
    text: str
    page: int
    field: str | None = None


class DocumentStore:
    def __init__(self) -> None:
        self._documents: dict[str, list[Evidence]] = {}

    def index(self, document_id: str, fields: dict[str, Any], ocr_text: str, page: int = 1) -> None:
        entries = [Evidence(text=f"{key}: {value}", page=page, field=key) for key, value in fields.items() if value is not None]
        entries.extend(Evidence(text=line, page=page) for line in ocr_text.splitlines() if line.strip())
        self._documents[document_id] = entries

    def answer(self, document_id: str, question: str) -> tuple[str, list[dict[str, Any]], float]:
        started = perf_counter()
        entries = self._documents.get(document_id)
        if not entries:
            raise KeyError(document_id)
        terms = {term.lower() for term in re.findall(r"[A-Za-z0-9]+", question) if len(term) > 2}
        ranked = sorted(entries, key=lambda item: sum(term in item.text.lower() for term in terms), reverse=True)
        selected = [item for item in ranked[:3] if any(term in item.text.lower() for term in terms)]
        if not selected:
            return "I could not find that information in this document.", [], (perf_counter() - started) * 1000
        sources = [{"page": item.page, "field": item.field, "evidence": item.text} for item in selected]
        return selected[0].text, sources, (perf_counter() - started) * 1000
