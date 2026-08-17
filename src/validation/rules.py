"""Deterministic validation for receipt extraction results."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any


def _valid_date(value: str) -> bool:
    for pattern in ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%y", "%d-%m-%y"):
        try:
            datetime.strptime(value, pattern)
            return True
        except (TypeError, ValueError):
            pass
    return False


def _number(value: Any) -> float | None:
    try:
        return float(re.sub(r"[^0-9.-]", "", str(value)))
    except ValueError:
        return None


def validate_fields(fields: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for field in ("vendor", "invoice_number", "invoice_date", "total"):
        value = fields.get(field)
        result[field] = {"valid": value is not None and str(value).strip() != "", "warnings": []}
        if not result[field]["valid"]:
            result[field]["warnings"].append("required field missing")
    if fields.get("invoice_date") and not _valid_date(str(fields["invoice_date"])):
        result["invoice_date"] = {"valid": False, "warnings": ["unrecognized date format"]}
    if fields.get("total") is not None and _number(fields["total"]) is None:
        result["total"] = {"valid": False, "warnings": ["total is not numeric"]}
    subtotal, tax, total = (_number(fields.get(name)) for name in ("subtotal", "tax", "total"))
    if subtotal is not None and tax is not None and total is not None and abs(subtotal + tax - total) > 0.02:
        result["total"] = {"valid": False, "warnings": ["subtotal + tax does not match total"]}
    return result
