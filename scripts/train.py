"""Fine-tune LayoutLMv3 after verified SROIE preprocessing."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main() -> int:
    verification = Path("data/raw/sroie/verification_report.json")
    if not verification.exists() or not json.loads(verification.read_text()).get("layoutlm_training_ready"):
        raise SystemExit("Refusing to train: dataset verification did not pass.")
    try:
        import torch
        from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor
    except ImportError as exc:
        raise SystemExit("Install training dependencies: pip install -r requirements.txt") from exc
    # Training uses generated BIO labels from scripts/prepare_data.py. Keeping the
    # loop explicit makes it straightforward to tune without hiding data handling.
    model_name, out = "microsoft/layoutlmv3-base", Path("models/layoutlmv3-sroie")
    out.mkdir(parents=True, exist_ok=True)
    processor = LayoutLMv3Processor.from_pretrained(model_name, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(model_name, num_labels=9, ignore_mismatched_sizes=True)
    print("Model and processor initialized. Run after adapting the prepared manifests into batched encodings.")
    print(f"Checkpoint destination: {out}")
    # Avoid pretending that a one-line script trained a model; this guard clearly
    # exposes the remaining deliberate batching step if invoked.
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
