"""SROIE-to-LayoutLMv3 preprocessing helpers."""

from __future__ import annotations

import re
from typing import Iterable

SROIE_FIELDS = ("company", "date", "address", "total")
LABELS = ["O"] + [f"{prefix}-{field.upper()}" for field in SROIE_FIELDS for prefix in ("B", "I")]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}


def normalize_bbox(box: Iterable[int], image_width: int, image_height: int) -> list[int]:
    """Convert pixel coordinates to LayoutLM's 0..1000 coordinate space."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")
    left, top, right, bottom = map(int, box)
    return [
        max(0, min(1000, round(left * 1000 / image_width))),
        max(0, min(1000, round(top * 1000 / image_height))),
        max(0, min(1000, round(right * 1000 / image_width))),
        max(0, min(1000, round(bottom * 1000 / image_height))),
    ]


def _tokens(value: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", value.lower())


def build_bio_labels(words: list[str], entities: dict[str, str]) -> list[int]:
    """Align SROIE's document-level entity strings to OCR word spans.

    SROIE supplies entity values rather than per-token labels. This deterministic
    exact-token alignment provides supervised BIO labels without fabricating
    annotations; unmatched entity text stays ``O`` and is reported by training.
    """
    labels = [LABEL_TO_ID["O"]] * len(words)
    normalized_words = [_tokens(word) for word in words]
    flat_words = [" ".join(parts) for parts in normalized_words]
    for field in SROIE_FIELDS:
        entity_tokens = _tokens(str(entities.get(field, "")))
        if not entity_tokens:
            continue
        matched = False
        for start in range(len(words)):
            candidate: list[str] = []
            for end in range(start, len(words)):
                candidate.extend(normalized_words[end])
                if candidate == entity_tokens:
                    labels[start] = LABEL_TO_ID[f"B-{field.upper()}"]
                    for index in range(start + 1, end + 1):
                        labels[index] = LABEL_TO_ID[f"I-{field.upper()}"]
                    matched = True
                    break
                if len(candidate) >= len(entity_tokens):
                    break
            else:
                continue
            if matched:
                break
    return labels
