"""Create LayoutLMv3-ready normalized SROIE manifests from the verified dataset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_from_disk

from src.preprocessing.sroie import SROIE_FIELDS, build_bio_labels, normalize_bbox


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Compatibility check for the dataset verifier")
    args = parser.parse_args()
    root = Path("data/raw/sroie")
    report_path = root / "verification_report.json"
    if not report_path.exists() or not json.loads(report_path.read_text()).get("layoutlm_training_ready"):
        raise SystemExit("Dataset verification has not passed; run python scripts/verify_dataset.py first.")
    if args.verify_only:
        print("SROIE verification already passed.")
        return 0
    dataset = load_from_disk(str(root / "hf_dataset"))
    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in dataset.items():
        records = []
        table = rows.data.table
        keys, sizes = table["key"], table["image_size"]
        words_col, boxes_col, entities_col = table["words"], table["bboxes"], table["entities"]
        # Do not materialize the image column: preprocessing needs its dimensions,
        # OCR and boxes; image decoding occurs later in the training data loader.
        for idx in range(len(rows)):
            words = words_col[idx].as_py()
            entities = entities_col[idx].as_py()
            size = sizes[idx].as_py()
            width, height = size["width"], size["height"]
            records.append({"id": keys[idx].as_py(), "split": split, "words": words, "bboxes": [normalize_bbox(box, width, height) for box in boxes_col[idx].as_py()], "bio_labels": build_bio_labels(words, entities), "entities": {field: entities.get(field) for field in SROIE_FIELDS}})
        (output / f"{split}.jsonl").write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
        print(f"Wrote {len(records)} {split} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
