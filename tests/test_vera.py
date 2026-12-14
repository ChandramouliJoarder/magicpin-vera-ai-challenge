"""Unit tests for Vera merchant-AI bot."""

from __future__ import annotations

import time
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app, store
from validators import validate_output

client = TestClient(app)


def setup_function() -> None:
    store.teardown()


def _sample_contexts():
    cat = {
        "slug": "dentists",
        "voice": {"tone": "peer_clinical", "vocab_allowed": ["fluoride"], "taboos": ["cure", "guaranteed"]},
        "offer_catalog": [{"title": "Dental Cleaning @ ₹299", "value": "299"}],
        "digest": [{"id": "d_2026W17_jida_fluoride", "title": "3-mo fluoride recall", "source": "JIDA Oct 2026, p.14"}],
    }
    merch = {
        "merchant_id": "m_001_drmeera",
        "category_slug": "dentists",
        "identity": {"name": "Dr. Meera's Dental Clinic", "owner_first_name": "Meera", "languages": ["en"]},
        "subscription": {"status": "active", "plan": "Pro", "days_remaining": 82},
        "performance": {"views": 2410, "calls": 18},
        "offers": [{"id": "o1", "title": "Dental Cleaning @ ₹299", "status": "active"}],
    }
    trg = {
        "id": "trg_001",
        "scope": "merchant",
        "kind": "research_digest",
        "merchant_id": "m_001_drmeera",
        "urgency": 4,
        "suppression_key": "research:dentists:2026-W17",
        "expires_at": "2026-04-30T00:00:00Z",
        "payload": {"top_item_id": "d_2026W17_jida_fluoride"},
    }
    return cat, merch, trg


def test_context_versioning_409_and_400() -> None:
    cat, _, _ = _sample_contexts()
    r1 = client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 2, "payload": cat})
    assert r1.status_code == 200
    assert r1.json()["accepted"] is True

    # Idempotent same version
    r2 = client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 2, "payload": cat})
    assert r2.status_code == 200

    # Stale version -> 409
    r3 = client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat})
    assert r3.status_code == 409
    assert r3.json()["reason"] == "stale_version"
    assert r3.json()["current_version"] == 2

    # Bad scope -> 400
    r4 = client.post("/v1/context", json={"scope": "unknown", "context_id": "x", "version": 1, "payload": {}})
    assert r4.status_code == 400


def test_tick_suppression_expiry_and_consent() -> None:
    cat, merch, trg = _sample_contexts()
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat})
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera", "version": 1, "payload": merch})
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_001", "version": 1, "payload": trg})

    # Expired tick
    r_exp = client.post("/v1/tick", json={"now": "2026-05-01T00:00:00Z", "available_triggers": ["trg_001"]})
    assert r_exp.json()["actions"] == []

    # Valid tick
    r_ok = client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": ["trg_001"]})
    assert len(r_ok.json()["actions"]) == 1

    # Suppressed on second tick
    r_dup = client.post("/v1/tick", json={"now": "2026-04-26T10:05:00Z", "available_triggers": ["trg_001"]})
    assert r_dup.json()["actions"] == []

    # Customer without consent (e.g. c_015)
    cust_no_consent = {"customer_id": "c_015", "merchant_id": "m_001_drmeera", "consent": {"reminder_opt_in": False}}
    trg_cust = {
        "id": "trg_c15",
        "scope": "customer",
        "kind": "recall_due",
        "merchant_id": "m_001_drmeera",
        "customer_id": "c_015",
        "expires_at": "2026-04-30T00:00:00Z",
    }
    client.post("/v1/context", json={"scope": "customer", "context_id": "c_015", "version": 1, "payload": cust_no_consent})
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_c15", "version": 1, "payload": trg_cust})
    r_cust = client.post("/v1/tick", json={"now": "2026-04-26T10:05:00Z", "available_triggers": ["trg_c15"]})
    assert r_cust.json()["actions"] == []


def test_auto_reply_3_strike_and_hostile_and_intent() -> None:
    # 3-strike auto-reply
    for idx, expected_action in enumerate(["send", "wait", "end"], start=1):
        res = client.post(
            "/v1/reply",
            json={
                "conversation_id": "conv_ar",
                "merchant_id": "m_001_drmeera",
                "message": "Thank you for contacting us. Our team will respond soon.",
                "turn_number": idx,
            },
        ).json()
        assert res["action"] == expected_action

    # Explicit intent -> immediate action mode
    res_intent = client.post(
        "/v1/reply",
        json={"conversation_id": "conv_intent", "merchant_id": "m_001_drmeera", "message": "ok let's do it", "turn_number": 2},
    ).json()
    assert res_intent["action"] == "send"
    assert res_intent["cta"] == "binary_confirm_cancel"

    # Hostile / stop -> end + 30d suppression
    res_stop = client.post(
        "/v1/reply",
        json={"conversation_id": "conv_stop", "merchant_id": "m_001_drmeera", "message": "STOP messaging me", "turn_number": 2},
    ).json()
    assert res_stop["action"] == "end"


def test_validators_url_taboo_number() -> None:
    cat, merch, trg = _sample_contexts()
    bad = {
        "body": "Visit https://example.com for a guaranteed cure! Save 9999 today.",
        "cta": "open_ended",
        "send_as": "vera",
        "suppression_key": "k",
        "rationale": "r",
    }
    violations = validate_output(bad, cat, merch, trg)
    assert "contains_url" in violations
    assert any(v.startswith("taboo_word:") for v in violations)
    assert "ungrounded_number:9999" in violations


def test_budget_fallback_on_hanging_llm() -> None:
    cat, merch, trg = _sample_contexts()
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat})
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera", "version": 1, "payload": merch})
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_001", "version": 1, "payload": trg})

    with patch("composer._call_anthropic", return_value=None):
        t0 = time.time()
        r = client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": ["trg_001"]})
        assert time.time() - t0 < 5.0
        assert len(r.json()["actions"]) == 1
