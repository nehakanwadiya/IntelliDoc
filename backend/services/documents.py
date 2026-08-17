"""Upload processing service with OCR and evidence-preserving extraction."""

from __future__ import annotations

import io
import re
import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from pypdf import PdfReader

from src.retrieval import DocumentStore
from src.validation import validate_fields


class DocumentService:
    def __init__(self, upload_dir: str = "uploads") -> None:
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.documents: dict[str, dict[str, Any]] = {}
        self.retrieval = DocumentStore()

    @staticmethod
    def _ocr(image: Image.Image) -> tuple[str, list[dict[str, Any]]]:
        try:
            import pytesseract

            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
            rows = []
            for index, word in enumerate(data["text"]):
                if word.strip():
                    rows.append({"text": word, "bbox": [data["left"][index], data["top"][index], data["left"][index] + data["width"][index], data["top"][index] + data["height"][index]], "confidence": max(0.0, float(data["conf"][index]) / 100)})
            return " ".join(row["text"] for row in rows), rows
        except Exception:
            return "", []

    @staticmethod
    def _fields(text: str) -> dict[str, Any]:
        def match(pattern: str) -> str | None:
            found = re.search(pattern, text, re.IGNORECASE)
            return found.group(1).strip() if found else None

        total = match(r"(?:grand\s*)?total\s*[:#]?\s*(?:RM|\$|₹)?\s*([0-9]+(?:[.,][0-9]{2})?)")
        date = match(r"(?:date|dated)\s*[:#]?\s*([0-3]?\d[/-][01]?\d[/-](?:\d{2})?\d{2})")
        invoice = match(r"(?:invoice|receipt|bill)\s*(?:no|number|#)?\s*[:#]?\s*([A-Z0-9-]{4,})")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return {"vendor": lines[0] if lines else None, "invoice_number": invoice, "invoice_date": date, "subtotal": None, "tax": None, "total": float(total.replace(",", "")) if total else None, "line_items": []}

    def process(self, content: bytes, filename: str, content_type: str) -> dict[str, Any]:
        doc_id = uuid.uuid4().hex
        saved = self.upload_dir / f"{doc_id}{Path(filename).suffix.lower()}"
        saved.write_bytes(content)
        if Path(filename).suffix.lower() == ".pdf":
            reader = PdfReader(io.BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            words = []
            if not text.strip():
                raise ValueError("Scanned PDF OCR rendering is not available in this runtime")
        else:
            text, words = self._ocr(Image.open(io.BytesIO(content)))
        fields = self._fields(text)
        confidence = {name: (max((word["confidence"] for word in words), default=0.0) if value is not None else 0.0) for name, value in fields.items() if name != "line_items"}
        evidence = {name: {"page": 1, "text": str(value)} for name, value in fields.items() if value is not None and name != "line_items"}
        result = {"document_id": doc_id, "document_type": "receipt", "fields": fields, "confidence": confidence, "validation": validate_fields(fields), "evidence": evidence, "ocr_text": text}
        self.documents[doc_id] = result
        self.retrieval.index(doc_id, fields, text)
        return result
