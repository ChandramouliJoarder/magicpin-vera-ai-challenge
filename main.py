"""FastAPI server for the Vera merchant-AI bot."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from composer import DEFAULT_MODEL, compose_message
from replies import handle_reply
from store import ContextStore, InvalidScopeError, StaleVersionError, parse_iso

app = FastAPI(title="Vera Merchant-AI Bot", version="1.0.0")
store = ContextStore()


class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: Optional[str] = None


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: Optional[str] = None
    turn_number: int = 1


@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": store.uptime_seconds(),
        "contexts_loaded": store.counts(),
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    return {
        "team_name": "Vera AI",
        "team_members": ["Antigravity Engineer"],
        "model": DEFAULT_MODEL,
        "approach": "4-context composer_v1 with per-kind prompts, strict post-validation, 3-strike auto-reply state machine, and deterministic fallback",
        "contact_email": "team@example.com",
        "version": "1.0.0",
        "submitted_at": "2026-04-26T08:00:00Z",
    }


@app.post("/v1/context")
async def push_context(req: ContextPushRequest) -> JSONResponse:
    try:
        ack_id, stored_at = store.upsert_context(
            scope=req.scope,
            context_id=req.context_id,
            version=req.version,
            payload=req.payload,
        )
        return JSONResponse(
            status_code=200,
            content={"accepted": True, "ack_id": ack_id, "stored_at": stored_at},
        )
    except InvalidScopeError as exc:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": str(exc)},
        )
    except StaleVersionError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "accepted": False,
                "reason": "stale_version",
                "current_version": exc.current_version,
            },
        )


def _has_customer_consent(customer: dict[str, Any]) -> bool:
    consent = customer.get("consent", {})
    if not consent.get("reminder_opt_in", False):
        return False
    if not customer.get("phone") and not customer.get("channel"):
        return False
    return True


@app.post("/v1/tick")
async def tick(req: TickRequest) -> dict[str, Any]:
    now = parse_iso(req.now)
    candidates: list[tuple[int, dict[str, Any], dict[str, Any], dict[str, Any], Optional[dict[str, Any]], int, int, Optional[int]]] = []

    for trg_id in req.available_triggers:
        trg_entry = store.get_entry("trigger", trg_id)
        if not trg_entry:
            continue
        trg = trg_entry.payload

        expires_at = trg.get("expires_at")
        if expires_at and now > parse_iso(expires_at):
            continue

        supp_key = trg.get("suppression_key") or f"{trg.get('kind')}:{trg.get('merchant_id')}:{trg_id}"
        if store.is_suppression_used(supp_key):
            continue

        merchant_id = trg.get("merchant_id")
        if not merchant_id or store.is_merchant_suppressed(merchant_id, now):
            continue

        merch_entry = store.get_entry("merchant", merchant_id)
        if not merch_entry:
            continue
        merch = merch_entry.payload

        cat_slug = merch.get("category_slug")
        cat_entry = store.get_entry("category", cat_slug) if cat_slug else None
        if not cat_entry:
            continue
        cat = cat_entry.payload

        cust = None
        cust_ver = None
        if trg.get("scope") == "customer":
            cust_id = trg.get("customer_id")
            cust_entry = store.get_entry("customer", cust_id) if cust_id else None
            if not cust_entry:
                continue
            cust = cust_entry.payload
            cust_ver = cust_entry.version
            if not _has_customer_consent(cust):
                continue

        urgency = int(trg.get("urgency", 3))
        candidates.append((urgency, cat, merch, trg, cust, cat_entry.version, merch_entry.version, cust_ver))

    # Rank by urgency descending, cap at 20 actions, max 1 per merchant_id per tick
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = []
    seen_merchants: set[str] = set()
    for item in candidates:
        m_id = item[2]["merchant_id"]
        if m_id in seen_merchants:
            continue
        seen_merchants.add(m_id)
        selected.append(item)
        if len(selected) >= 20:
            break

    async def _compose_one(item: Any) -> dict[str, Any]:
        _, cat, merch, trg, cust, cat_v, merch_v, cust_v = item
        composed = await asyncio.to_thread(
            compose_message,
            cat,
            merch,
            trg,
            cust,
            req.now,
            None,
            store,
            cat_v,
            merch_v,
            cust_v,
        )
        conv_id = f"conv_{trg.get('id', 'trg')}_{uuid.uuid4().hex[:8]}"
        while store.has_conversation(conv_id):
            conv_id = f"conv_{trg.get('id', 'trg')}_{uuid.uuid4().hex[:8]}"

        supp_key = composed["suppression_key"]
        store.mark_suppression_used(supp_key)
        conv = store.get_or_create_conversation(
            conv_id,
            merch["merchant_id"],
            cust.get("customer_id") if cust else None,
            trg.get("id"),
        )
        conv.last_bodies.append(composed["body"])

        return {
            "conversation_id": conv_id,
            "merchant_id": merch["merchant_id"],
            "customer_id": cust.get("customer_id") if cust else None,
            "send_as": composed["send_as"],
            "trigger_id": trg.get("id"),
            "template_name": composed["template_name"],
            "template_params": composed["template_params"],
            "body": composed["body"],
            "cta": composed["cta"],
            "suppression_key": supp_key,
            "rationale": composed["rationale"],
        }

    if not selected:
        return {"actions": []}

    actions = await asyncio.gather(*[_compose_one(item) for item in selected])
    return {"actions": list(actions)}


@app.post("/v1/reply")
async def reply(req: ReplyRequest) -> dict[str, Any]:
    return await asyncio.to_thread(handle_reply, store, req.model_dump())


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    store.teardown()
    return {"status": "ok", "teardown": True}
