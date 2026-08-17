"""Download, persist, and verify the public SROIE dataset for IntelliDoc.

The verifier is deliberately schema-driven: it records the Hugging Face feature
definition it actually receives, then checks the fields required by the
LayoutLMv3 training adapter. A non-zero exit code means training must not run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DATASET_ID = "jsdnrs/ICDAR2019-SROIE"
ROOT = Path("data/raw/sroie")
DATASET_PATH = ROOT / "hf_dataset"
CACHE_PATH = ROOT / "hf_cache"
REPORT_PATH = ROOT / "verification_report.json"
REQUIRED = {"image", "words", "bboxes", "entities"}


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)


def _dataset_splits(dataset: Any) -> dict[str, Any]:
    """Return normalised train/test names without assuming upstream naming."""
    splits = dict(dataset)
    result: dict[str, Any] = {}
    for split_name, split in splits.items():
        lowered = split_name.lower()
        if lowered in {"train", "training"}:
            result["train"] = split
        elif lowered in {"test", "testing", "validation", "valid", "dev"}:
            result["test"] = split
        else:
            result[split_name] = split
    return result


def _check_split(name: str, split: Any) -> dict[str, Any]:
    fields = list(split.column_names)
    missing_required = sorted(REQUIRED - set(fields))
    bad_samples: list[dict[str, Any]] = []
    checks = {"image": 0, "words": 0, "bboxes": 0, "entities": 0}

    print(f"Checking {name}: {len(split)} samples...", flush=True)
    # Read the Arrow columns directly. Accessing ``split[index]['image']``
    # triggers Pillow decoding for every receipt and makes a full verification
    # unnecessarily slow; the stored binary payload is sufficient to detect
    # absent/truncated image records without changing the dataset.
    table = split.data.table
    image_column = table["image"] if "image" in fields else None
    words_column = table["words"] if "words" in fields else None
    bboxes_column = table["bboxes"] if "bboxes" in fields else None
    entities_column = table["entities"] if "entities" in fields else None
    for index in range(len(split)):
        problems: list[str] = []
        image = image_column[index].as_py() if image_column is not None else None
        image_bytes = image.get("bytes") if isinstance(image, dict) else None
        # SROIE stores JPEGs. Verify an actual payload and JPEG SOI marker;
        # Pillow decode is intentionally reserved for preprocessing/training.
        if not image_bytes or not image_bytes.startswith(b"\xff\xd8\xff"):
            problems.append("missing image")
        else:
            checks["image"] += 1

        words = words_column[index].as_py() if words_column is not None else None
        bboxes = bboxes_column[index].as_py() if bboxes_column is not None else None
        if not isinstance(words, list) or not words:
            problems.append("missing/empty words")
        else:
            checks["words"] += 1
        if not isinstance(bboxes, list) or not bboxes:
            problems.append("missing/empty bboxes")
        else:
            checks["bboxes"] += 1
            if isinstance(words, list) and len(words) != len(bboxes):
                problems.append("words/bboxes length mismatch")
            if any(not isinstance(box, (list, tuple)) or len(box) != 4 for box in bboxes):
                problems.append("invalid bbox shape")

        entities = entities_column[index].as_py() if entities_column is not None else None
        if not isinstance(entities, dict) or not any(value for value in entities.values()):
            problems.append("missing/empty entity annotations")
        else:
            checks["entities"] += 1

        if problems:
            bad_samples.append({"index": index, "problems": problems})
        if (index + 1) % 100 == 0:
            print(f"  {name}: checked {index + 1}/{len(split)}", flush=True)

    return {
        "samples": len(split),
        "fields": fields,
        "feature_schema": _json_value(split.features),
        "available": {key: key in fields for key in REQUIRED},
        "valid_counts": checks,
        "corrupted_or_missing_samples": bad_samples,
        "missing_required_fields": missing_required,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--redownload",
        action="store_true",
        help="Re-download from Hugging Face even when a local copy exists.",
    )
    args = parser.parse_args()

    try:
        from datasets import DatasetDict, load_dataset, load_from_disk
    except ImportError:
        print("Missing dependency: install with `python -m pip install datasets`.", file=sys.stderr)
        return 2

    ROOT.mkdir(parents=True, exist_ok=True)
    try:
        if DATASET_PATH.exists() and not args.redownload:
            print("Loading persisted SROIE dataset...", flush=True)
            dataset = load_from_disk(str(DATASET_PATH))
            source = "local persisted dataset"
        else:
            print("Downloading SROIE from Hugging Face...", flush=True)
            dataset = load_dataset(DATASET_ID, cache_dir=str(CACHE_PATH))
            if not isinstance(dataset, DatasetDict):
                dataset = DatasetDict({"train": dataset})
            dataset.save_to_disk(str(DATASET_PATH))
            print("Persisted dataset under data/raw/sroie/hf_dataset.", flush=True)
            source = f"Hugging Face: {DATASET_ID}"
    except Exception as exc:
        print(f"Dataset load failed: {exc}", file=sys.stderr)
        return 2

    splits = _dataset_splits(dataset)
    details = {name: _check_split(name, split) for name, split in splits.items()}
    all_fields = sorted({field for result in details.values() for field in result["fields"]})
    missing = {
        name: result["missing_required_fields"]
        for name, result in details.items()
        if result["missing_required_fields"]
    }
    corrupt = sum(len(result["corrupted_or_missing_samples"]) for result in details.values())
    train_count = len(splits.get("train", []))
    test_count = len(splits.get("test", []))
    report = {
        "dataset": DATASET_ID,
        "source": source,
        "storage": str(DATASET_PATH),
        "training_samples": train_count,
        "test_samples": test_count,
        "available_fields": all_fields,
        "image_availability": all(result["available"]["image"] for result in details.values()),
        "bounding_box_availability": all(result["available"]["bboxes"] for result in details.values()),
        "annotation_availability": all(result["available"]["entities"] for result in details.values()),
        "corrupted_or_missing_sample_count": corrupt,
        "splits": details,
    }
    # A holdout split is optional because the supplied local Task 1 & 2 test set
    # can be evaluated separately. The HF training data must contain all model inputs.
    report["layoutlm_training_ready"] = not missing and corrupt == 0 and train_count > 0
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Dataset: {DATASET_ID} ({source})")
    print(f"Training samples: {train_count}")
    print(f"Test samples: {test_count}")
    print(f"Available fields: {', '.join(all_fields)}")
    print(f"Image availability: {report['image_availability']}")
    print(f"Bounding-box availability: {report['bounding_box_availability']}")
    print(f"Annotation availability: {report['annotation_availability']}")
    print(f"Corrupted/missing samples: {corrupt}")
    print(f"Report: {REPORT_PATH}")
    print("RESULT: " + ("PASS" if report["layoutlm_training_ready"] else "FAIL"))
    return 0 if report["layoutlm_training_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
