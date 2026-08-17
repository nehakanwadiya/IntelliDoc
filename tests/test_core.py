from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import io

from backend.main import app
from src.preprocessing.sroie import build_bio_labels, normalize_bbox
from src.retrieval import DocumentStore
from src.validation import validate_fields

def test_bbox_and_labels():
    assert normalize_bbox([0, 0, 50, 100], 100, 200) == [0, 0, 500, 500]
    labels = build_bio_labels(["ACME", "SHOP", "TOTAL", "10.00"], {"company":"ACME SHOP", "total":"10.00"})
    assert labels[0] != 0 and labels[3] != 0

def test_validation_flags_missing_fields():
    result = validate_fields({"vendor": "ACME", "invoice_number": None, "invoice_date": "2025-12-31", "total": 5})
    assert not result["invoice_number"]["valid"]

def test_grounded_qa():
    store = DocumentStore(); store.index("one", {"total": 25.50}, "TOTAL 25.50")
    answer, sources, _ = store.answer("one", "What is the total?")
    assert "25.5" in answer and sources[0]["field"] == "total"

def test_api_health_and_invalid_upload():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    response = client.post("/process", files={"document": ("bad.txt", b"no", "text/plain")})
    assert response.status_code == 415
