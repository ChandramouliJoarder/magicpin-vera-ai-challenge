"""Rule-based detectors for auto-replies, intent, hostility, off-topic, and language."""

from __future__ import annotations

import re

AUTO_REPLY_PHRASES = (
    "thank you for contacting",
    "thanks for contacting",
    "our team will respond",
    "our team will get back",
    "we will get back to you",
    "automated assistant",
    "auto-reply",
    "auto reply",
    "currently unavailable",
    "out of office",
    "we are closed",
    "hamari team tak pahuncha",
    "aapka sandesh",
    "hum jald hi",
    "jaldi sampark karegi",
)

HOSTILE_OR_STOP_PHRASES = (
    "stop",
    "unsubscribe",
    "opt out",
    "opt-out",
    "band karo",
    "mat bhejo",
    "don't message",
    "do not message",
    "never message",
    "block",
    "spam",
    "harass",
    "bakwas",
    "faltu",
    "get lost",
)

EXPLICIT_INTENT_PHRASES = (
    "ok let's do it",
    "ok lets do it",
    "let's do it",
    "lets do it",
    "yes go ahead",
    "go ahead",
    "mujhe judna hai",
    "haan karo",
    "kar do",
    "bhejo",
    "send it",
    "send me",
    "yes please",
    "sounds good",
    "activate",
    "let's start",
    "lets start",
    "i want to join",
)

LATER_BUSY_PHRASES = (
    "later",
    "busy",
    "baad mein",
    "abhi nahi",
    "not now",
    "call me tomorrow",
    "next week",
    "thodi der",
)

OFF_TOPIC_PHRASES = (
    "gst",
    "income tax",
    "tax filing",
    "legal notice",
    "court",
    "police",
    "loan",
    "aadhar",
    "pan card",
)

ARTIFACT_QUESTION_PHRASES = (
    "what would it look like",
    "how will it look",
    "kaisa dikhega",
    "dikhao",
    "show me",
    "sample",
    "example",
    "preview",
    "draft",
)

HINGLISH_MARKERS = (
    "haan",
    "nahi",
    "karo",
    "bhejo",
    "abhi",
    "baad",
    "mujhe",
    "aap",
    "hum",
    "kya",
    "kaise",
    "kaisa",
    "hai",
    "hain",
    "mein",
    "theek",
    "chahiye",
    "ji",
    "namaste",
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def detect_auto_reply(message: str, prior_merchant_messages: list[str]) -> bool:
    norm = _normalize(message)
    if any(phrase in norm for phrase in AUTO_REPLY_PHRASES):
        return True
    if prior_merchant_messages and any(_normalize(m) == norm for m in prior_merchant_messages):
        return True
    return False


def detect_hostile_or_stop(message: str) -> bool:
    norm = _normalize(message)
    if norm in {"stop", "no", "end", "unsubscribe"}:
        return True
    return any(phrase in norm for phrase in HOSTILE_OR_STOP_PHRASES)


def detect_explicit_intent(message: str) -> bool:
    norm = _normalize(message)
    if norm in {"yes", "haan", "ok", "sure", "yep", "yeah", "go"}:
        return True
    return any(phrase in norm for phrase in EXPLICIT_INTENT_PHRASES)


def detect_later_busy(message: str) -> bool:
    norm = _normalize(message)
    return any(phrase in norm for phrase in LATER_BUSY_PHRASES)


def detect_off_topic(message: str) -> bool:
    norm = _normalize(message)
    return any(phrase in norm for phrase in OFF_TOPIC_PHRASES)


def detect_artifact_question(message: str) -> bool:
    norm = _normalize(message)
    return any(phrase in norm for phrase in ARTIFACT_QUESTION_PHRASES)


def detect_language(message: str) -> str:
    if re.search(r"[\u0900-\u097F]", message):
        return "hi-en"
    tokens = set(re.findall(r"[a-z]+", message.lower()))
    if tokens.intersection(HINGLISH_MARKERS):
        return "hi-en"
    return "en"
