from typing import Any

from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    document_id: str
    document_type: str = "receipt"
    fields: dict[str, Any]
    confidence: dict[str, float]
    validation: dict[str, Any]
    evidence: dict[str, Any]


class QARequest(BaseModel):
    document_id: str = Field(min_length=1)
    question: str = Field(min_length=3, max_length=500)


class QAResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    latency_ms: float
