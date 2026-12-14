"""Reply state machine and LLM/rule-based response handler for /v1/reply."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Optional

from detectors import (
    detect_artifact_question,
    detect_auto_reply,
    detect_explicit_intent,
    detect_hostile_or_stop,
    detect_language,
    detect_later_busy,
    detect_off_topic,
)
from store import ContextStore, ConversationState, parse_iso

DEFAULT_MODEL = os.getenv("VERA_MODEL", "claude-3-5-sonnet-20241022")


def _non_repeating_body(candidate: str, last_bodies: list[str], alt: str) -> str:
    norm = candidate.strip().lower()
    if any(norm == b.strip().lower() for b in last_bodies):
        return alt
    return candidate


def _build_draft_artifact(merchant: Optional[dict[str, Any]], lang: str) -> str:
    biz = (merchant or {}).get("identity", {}).get("name", "your business")
    offers = (merchant or {}).get("offers", [])
    active_offer = next((o.get("title") for o in offers if o.get("status") == "active"), None)
    offer_str = f" ({active_offer})" if active_offer else ""
    if lang == "hi-en":
        return f"Draft: 'Namaste! {biz} par is hafte vishesh seva{offer_str} uplabdh hai. Slot book karne ke liye YES reply karein.' Kya main ise bhej doon? (CONFIRM / CANCEL)"
    return f"Draft: 'Hi! {biz} has a special update this week{offer_str}. Reply YES to book your slot.' Shall I send this out? (CONFIRM / CANCEL)"


def _call_anthropic_reply(
    message: str,
    lang: str,
    merchant: Optional[dict[str, Any]],
    last_bodies: list[str],
    timeout: float = 9.0,
) -> Optional[dict[str, Any]]:
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            import urllib.request

            sys_p = (
                "You are Vera, magicpin's merchant-AI assistant on WhatsApp. "
                "Reply concisely in the merchant's language (" + lang + "). "
                "No URLs, no preamble, never repeat prior_bodies. "
                'Return strict JSON: {"action":"send","body":"...","cta":"open_ended|binary_yes_no|binary_confirm_cancel|none","rationale":"..."}'
            )
            usr_p = json.dumps(
                {
                    "merchant_message": message,
                    "merchant_name": (merchant or {}).get("identity", {}).get("name"),
                    "prior_bodies": last_bodies[-3:],
                }
            )
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=json.dumps({
                    "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                    "temperature": 0,
                    "max_tokens": 300,
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": usr_p},
                    ],
                }).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {groq_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "Mozilla/5.0",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data["choices"][0]["message"]["content"].strip()
                if text.startswith("```"):
                    text = text.strip("`")
                    if text.startswith("json"):
                        text = text[4:].strip()
                return json.loads(text)
        except Exception:
            return None

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        sys_p = (
            "You are Vera, magicpin's merchant-AI assistant on WhatsApp. "
            "Reply concisely in the merchant's language (" + lang + "). "
            "No URLs, no preamble, never repeat prior_bodies. "
            'Return strict JSON: {"action":"send","body":"...","cta":"open_ended|binary_yes_no|binary_confirm_cancel|none","rationale":"..."}'
        )
        usr_p = json.dumps(
            {
                "merchant_message": message,
                "merchant_name": (merchant or {}).get("identity", {}).get("name"),
                "prior_bodies": last_bodies[-3:],
            }
        )
        resp = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=300,
            temperature=0,
            system=sys_p,
            messages=[{"role": "user", "content": usr_p}],
        )
        text = resp.content[0].text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
        return json.loads(text)
    except Exception:
        return None


def respond_to_state(
    state: ConversationState,
    merchant_message: str,
    merchant: Optional[dict[str, Any]] = None,
    store: Optional[ContextStore] = None,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    lang = detect_language(merchant_message)

    if state.ended:
        return {
            "action": "end",
            "rationale": "Conversation already ended.",
        }

    # 1. Hostile / stop check
    if detect_hostile_or_stop(merchant_message):
        state.ended = True
        state.intent_state = "ended"
        if store is not None:
            store.suppress_merchant_days(state.merchant_id, now, days=30)
        return {
            "action": "end",
            "rationale": "Merchant requested stop or expressed hostility; suppressing merchant for 30 days.",
        }

    # 2. Auto-reply 3-strike state machine
    if detect_auto_reply(merchant_message, state.prior_merchant_messages):
        state.auto_reply_count += 1
        state.prior_merchant_messages.append(merchant_message)
        if state.auto_reply_count == 1:
            body = (
                "Lagta hai yeh auto-reply hai — jab owner free hon toh please ek 'HI' bhej dein."
                if lang == "hi-en"
                else "Looks like an automated reply — please flag this for the owner when free."
            )
            body = _non_repeating_body(body, state.last_bodies, "Please let the owner know when available.")
            state.last_bodies.append(body)
            state.turns += 1
            return {
                "action": "send",
                "body": body,
                "cta": "none",
                "rationale": "1st auto-reply detected; sending one gentle prompt to flag for owner.",
            }
        if state.auto_reply_count == 2:
            if store is not None:
                store.set_merchant_wait(state.merchant_id, now, 86400)
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "2nd auto-reply detected; backing off for 24 hours.",
            }
        state.ended = True
        state.intent_state = "ended"
        return {
            "action": "end",
            "rationale": "3rd auto-reply detected; ending conversation to avoid spam.",
        }

    state.prior_merchant_messages.append(merchant_message)

    # 3. Later / busy
    if detect_later_busy(merchant_message):
        if store is not None:
            store.set_merchant_wait(state.merchant_id, now, 7200)
        return {
            "action": "wait",
            "wait_seconds": 7200,
            "rationale": "Merchant is busy; backing off for 2 hours.",
        }

    # 4. Off-topic
    if detect_off_topic(merchant_message):
        body = (
            "Main is vishay par madad nahi kar sakti, par aapke magicpin campaign par aage badh sakte hain — kya hum wapas us par aayein?"
            if lang == "hi-en"
            else "I can't help with that topic, but I can help with your magicpin growth campaign — shall we continue?"
        )
        body = _non_repeating_body(body, state.last_bodies, "I can only assist with magicpin campaigns — shall we continue?")
        state.last_bodies.append(body)
        state.turns += 1
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "Off-topic query declined in one line and steered back to thread.",
        }

    # 5. Explicit intent -> immediate action mode
    if detect_explicit_intent(merchant_message):
        state.intent_state = "action_delivered"
        body = _build_draft_artifact(merchant, lang)
        body = _non_repeating_body(body, state.last_bodies, "Draft ready to publish for your customers. Reply CONFIRM to proceed.")
        state.last_bodies.append(body)
        state.turns += 1
        return {
            "action": "send",
            "body": body,
            "cta": "binary_confirm_cancel",
            "rationale": "Explicit merchant intent detected; switching immediately to action mode with concrete draft.",
        }

    # 6. Artifact question
    if detect_artifact_question(merchant_message):
        body = _build_draft_artifact(merchant, lang)
        body = _non_repeating_body(body, state.last_bodies, "Here is the preview draft for your customers. Reply CONFIRM to send.")
        state.last_bodies.append(body)
        state.turns += 1
        return {
            "action": "send",
            "body": body,
            "cta": "binary_confirm_cancel",
            "rationale": "Merchant asked for a preview; providing complete drafted artifact.",
        }

    # 7. General reply via LLM (with 9s timeout + deterministic fallback)
    llm_res = _call_anthropic_reply(merchant_message, lang, merchant, state.last_bodies, timeout=9.0)
    if llm_res and llm_res.get("body"):
        body = _non_repeating_body(
            str(llm_res["body"]),
            state.last_bodies,
            "Got it — would you like me to prepare the draft for your review?",
        )
        state.last_bodies.append(body)
        state.turns += 1
        return {
            "action": "send",
            "body": body,
            "cta": llm_res.get("cta", "open_ended"),
            "rationale": llm_res.get("rationale", "LLM-generated contextual reply."),
        }

    fallback_body = (
        "Samajh gayi — kya main aapke liye iska ek chhota draft taiyaar kar doon?"
        if lang == "hi-en"
        else "Got it — would you like me to put together a quick draft for you?"
    )
    fallback_body = _non_repeating_body(fallback_body, state.last_bodies, "Understood — shall I share the next step?")
    state.last_bodies.append(fallback_body)
    state.turns += 1
    return {
        "action": "send",
        "body": fallback_body,
        "cta": "binary_yes_no",
        "rationale": "Deterministic fallback reply matching merchant language.",
    }


def handle_reply(store: ContextStore, req: dict[str, Any]) -> dict[str, Any]:
    conv_id = req["conversation_id"]
    merchant_id = req["merchant_id"]
    customer_id = req.get("customer_id")
    message = req["message"]
    received_at = req.get("received_at")
    now = parse_iso(received_at) if received_at else datetime.now(timezone.utc)

    state = store.get_or_create_conversation(conv_id, merchant_id, customer_id)
    merchant = store.get_payload("merchant", merchant_id)
    return respond_to_state(state, message, merchant=merchant, store=store, now=now)
