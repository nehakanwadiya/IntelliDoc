import logging
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import DocumentResponse, QARequest, QAResponse
from backend.services import DocumentService

logging.basicConfig(level=logging.INFO)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
ALLOWED_TYPES = {"image/png", "image/jpeg", "application/pdf"}
app = FastAPI(title="IntelliDoc", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","), allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
service = DocumentService(os.getenv("UPLOAD_DIR", "uploads"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/process", response_model=DocumentResponse)
async def process(document: UploadFile = File(...)) -> dict:
    suffix = Path(document.filename or "").suffix.lower()
    if document.content_type not in ALLOWED_TYPES or suffix not in {".png", ".jpg", ".jpeg", ".pdf"}:
        raise HTTPException(415, "Only PDF, PNG, JPG, and JPEG files are supported")
    content = await document.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds upload limit")
    try:
        return service.process(content, document.filename or "document", document.content_type)
    except Exception as exc:
        logging.exception("Document processing failed")
        raise HTTPException(422, "Unable to process document") from exc


@app.get("/document/{document_id}", response_model=DocumentResponse)
def get_document(document_id: str) -> dict:
    result = service.documents.get(document_id)
    if result is None:
        raise HTTPException(404, "Document not found")
    return result


@app.post("/qa", response_model=QAResponse)
def qa(request: QARequest) -> dict:
    try:
        answer, sources, latency = service.retrieval.answer(request.document_id, request.question)
    except KeyError as exc:
        raise HTTPException(404, "Document not found") from exc
    return {"answer": answer, "sources": sources, "latency_ms": round(latency, 2)}


@app.get("/model-info")
def model_info() -> dict:
    return {"base_model": "microsoft/layoutlmv3-base", "task": "receipt entity extraction", "training_dataset": "jsdnrs/ICDAR2019-SROIE", "training_enabled": Path("data/raw/sroie/verification_report.json").exists()}
