"""Entrypoint exposing FastAPI app and direct compose() function."""

from __future__ import annotations

from typing import Any, Optional

from composer import compose_message
from main import app  # noqa: F401


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compose a single message from the 4-context framework."""
    res = compose_message(category=category, merchant=merchant, trigger=trigger, customer=customer)
    return {
        "body": res["body"],
        "cta": res["cta"],
        "send_as": res["send_as"],
        "suppression_key": res["suppression_key"],
        "rationale": res["rationale"],
    }
