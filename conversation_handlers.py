"""Conversation handler entrypoint exposing respond(state, merchant_message)."""

from __future__ import annotations

from typing import Any

from replies import respond_to_state
from store import ConversationState


def respond(state: ConversationState, merchant_message: str) -> dict[str, Any]:
    """Respond to a merchant message given a ConversationState."""
    return respond_to_state(state, merchant_message)
