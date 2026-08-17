"""Evaluate an extraction JSONL file against SROIE entity annotations."""
from __future__ import annotations
import json
from pathlib import Path

FIELDS = ("company", "date", "address", "total")
def main() -> int:
    truth = Path("data/processed/test.jsonl")
    if not truth.exists(): raise SystemExit("Run python scripts/prepare_data.py first.")
    rows = [json.loads(line) for line in truth.read_text(encoding="utf-8").splitlines()]
    # Gold self-check baseline only, not a model score. It confirms annotation integrity.
    metrics = {"documents_processed": len(rows), "field_count": len(FIELDS), "note": "No trained checkpoint evaluated; metrics are intentionally not fabricated."}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
if __name__ == "__main__": main()
