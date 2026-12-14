"""Post-validation for composed messages (URLs, taboos, numbers, CTA, anti-repetition)."""

from __future__ import annotations

import re
from typing import Any, Optional

VALID_CTAS = {
    "open_ended",
    "binary_yes_no",
    "binary_confirm_cancel",
    "multi_choice_slot",
    "none",
}

URL_PATTERN = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(com|in|org|net|io)\b|wa\.me/\S+)",
    re.IGNORECASE,
)

PREAMBLE_PATTERNS = (
    "i hope you're doing well",
    "i hope you are doing well",
    "hope this finds you well",
    "hope you are having a great day",
)


def _collect_numbers(obj: Any, out: set[str]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        s = str(obj)
        out.add(s)
        if isinstance(obj, float):
            out.add(f"{obj:.1f}")
            out.add(f"{obj:.2f}")
            out.add(str(int(round(obj * 100))))
        return
    if isinstance(obj, str):
        for m in re.findall(r"\d+(?:\.\d+)?", obj):
            out.add(m)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_numbers(item, out)


def extract_allowed_numbers(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> set[str]:
    allowed: set[str] = {"1", "2", "3", "24", "30", "90"}
    for ctx in (category, merchant, trigger, customer):
        if ctx:
            _collect_numbers(ctx, allowed)
    return allowed


def validate_output(
    result: dict[str, Any],
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    prior_bodies: Optional[list[str]] = None,
) -> list[str]:
    violations: list[str] = []
    required = ("body", "cta", "send_as", "suppression_key", "rationale")
    for field in required:
        if not result.get(field):
            violations.append(f"missing_field:{field}")

    body = str(result.get("body", ""))
    cta = str(result.get("cta", ""))

    if cta not in VALID_CTAS:
        violations.append(f"invalid_cta:{cta}")

    if URL_PATTERN.search(body):
        violations.append("contains_url")

    lower_body = body.lower()
    for p in PREAMBLE_PATTERNS:
        if p in lower_body:
            violations.append(f"contains_preamble:{p}")

    voice = category.get("voice", {})
    taboos = voice.get("taboos", []) or voice.get("vocab_taboo", [])
    for taboo in taboos:
        if taboo and taboo.lower() in lower_body:
            violations.append(f"taboo_word:{taboo}")

    if prior_bodies:
        norm = body.strip().lower()
        if any(norm == b.strip().lower() for b in prior_bodies):
            violations.append("duplicate_body")

    allowed_nums = extract_allowed_numbers(category, merchant, trigger, customer)
    for num in re.findall(r"\b\d+(?:\.\d+)?\b", body):
        if num not in allowed_nums:
            violations.append(f"ungrounded_number:{num}")

    return violations
