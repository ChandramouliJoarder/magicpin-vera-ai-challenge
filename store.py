"""Thread-safe in-memory context store and conversation state manager."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}


class InvalidScopeError(ValueError):
    """Raised when an unknown context scope is pushed."""


class StaleVersionError(Exception):
    """Raised when an incoming context version is strictly older than stored."""

    def __init__(self, current_version: int) -> None:
        self.current_version = current_version
        super().__init__(f"Stale version; current_version={current_version}")


@dataclass
class ContextEntry:
    version: int
    payload: dict[str, Any]
    stored_at: str
    ack_id: str


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    trigger_id: Optional[str] = None
    turns: int = 0
    last_bodies: list[str] = field(default_factory=list)
    prior_merchant_messages: list[str] = field(default_factory=list)
    auto_reply_count: int = 0
    intent_state: str = "initial"  # initial | engaged | action_delivered | ended
    ended: bool = False


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_iso(dt_str: str) -> datetime:
    if dt_str.endswith("Z"):
        dt_str = dt_str[:-1] + "+00:00"
    dt = datetime.fromisoformat(dt_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class ContextStore:
    """Thread-safe in-memory store for all 4 context layers and conversation state."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.started_at = datetime.now(timezone.utc)
        self._contexts: dict[str, dict[str, ContextEntry]] = {
            scope: {} for scope in VALID_SCOPES
        }
        self._conversations: dict[str, ConversationState] = {}
        self._used_suppression_keys: set[str] = set()
        self._merchant_suppressed_until: dict[str, datetime] = {}
        self._merchant_wait_until: dict[str, datetime] = {}
        self._compose_cache: dict[str, dict[str, Any]] = {}

    def teardown(self) -> None:
        with self._lock:
            for scope in VALID_SCOPES:
                self._contexts[scope].clear()
            self._conversations.clear()
            self._used_suppression_keys.clear()
            self._merchant_suppressed_until.clear()
            self._merchant_wait_until.clear()
            self._compose_cache.clear()

    def upsert_context(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: dict[str, Any],
    ) -> tuple[str, str]:
        if scope not in VALID_SCOPES:
            raise InvalidScopeError(f"Invalid scope: {scope}")

        with self._lock:
            bucket = self._contexts[scope]
            existing = bucket.get(context_id)
            if existing is not None:
                if version < existing.version:
                    raise StaleVersionError(existing.version)
                if version == existing.version:
                    return existing.ack_id, existing.stored_at

            ack_id = f"ack_{uuid.uuid4().hex[:12]}"
            stored_at = utc_now_iso()
            bucket[context_id] = ContextEntry(
                version=version,
                payload=payload,
                stored_at=stored_at,
                ack_id=ack_id,
            )
            return ack_id, stored_at

    def get_entry(self, scope: str, context_id: str) -> Optional[ContextEntry]:
        with self._lock:
            return self._contexts.get(scope, {}).get(context_id)

    def get_payload(self, scope: str, context_id: str) -> Optional[dict[str, Any]]:
        entry = self.get_entry(scope, context_id)
        return entry.payload if entry else None

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {scope: len(self._contexts[scope]) for scope in VALID_SCOPES}

    def uptime_seconds(self) -> int:
        return int((datetime.now(timezone.utc) - self.started_at).total_seconds())

    def is_suppression_used(self, key: str) -> bool:
        with self._lock:
            return key in self._used_suppression_keys

    def mark_suppression_used(self, key: str) -> None:
        with self._lock:
            self._used_suppression_keys.add(key)

    def is_merchant_suppressed(self, merchant_id: str, now: datetime) -> bool:
        with self._lock:
            until = self._merchant_suppressed_until.get(merchant_id)
            if until and now < until:
                return True
            wait_until = self._merchant_wait_until.get(merchant_id)
            if wait_until and now < wait_until:
                return True
            return False

    def suppress_merchant_days(self, merchant_id: str, now: datetime, days: int = 30) -> None:
        with self._lock:
            self._merchant_suppressed_until[merchant_id] = now + timedelta(days=days)

    def set_merchant_wait(self, merchant_id: str, now: datetime, seconds: int) -> None:
        with self._lock:
            self._merchant_wait_until[merchant_id] = now + timedelta(seconds=seconds)

    def has_conversation(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._conversations

    def get_or_create_conversation(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: Optional[str] = None,
        trigger_id: Optional[str] = None,
    ) -> ConversationState:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                conv = ConversationState(
                    conversation_id=conversation_id,
                    merchant_id=merchant_id,
                    customer_id=customer_id,
                    trigger_id=trigger_id,
                )
                self._conversations[conversation_id] = conv
            return conv

    def cache_key(
        self,
        cat_ver: int,
        merch_ver: int,
        trigger_id: str,
        cust_ver: Optional[int],
    ) -> str:
        raw = json.dumps([cat_ver, merch_ver, trigger_id, cust_ver], sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_cached_compose(self, key: str) -> Optional[dict[str, Any]]:
        with self._lock:
            val = self._compose_cache.get(key)
            return dict(val) if val is not None else None

    def set_cached_compose(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._compose_cache[key] = dict(value)
