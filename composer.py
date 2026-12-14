"""Message composer with Anthropic LLM, 12s timeout, 1 retry, caching, and deterministic fallback."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from prompts.composer_v1 import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from store import ContextStore
from validators import validate_output

DEFAULT_MODEL = os.getenv("VERA_MODEL", "claude-3-5-sonnet-20241022")


def _owner_greeting(merchant: dict[str, Any], category_slug: str) -> str:
    identity = merchant.get("identity", {})
    first = identity.get("owner_first_name") or identity.get("name", "Partner").split()[0]
    if category_slug == "dentists" and not first.lower().startswith("dr"):
        return f"Dr. {first}"
    return first


def _pick_digest_item(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    digest = category.get("digest", [])
    if not digest:
        return None
    payload = trigger.get("payload", {})
    target_id = payload.get("top_item_id") or payload.get("digest_item_id")
    if target_id:
        for item in digest:
            if item.get("id") == target_id:
                return item
    return digest[-1]


def _pick_active_offer(merchant: dict[str, Any], category: dict[str, Any]) -> Optional[str]:
    for offer in merchant.get("offers", []):
        if offer.get("status") == "active" and offer.get("title"):
            return offer["title"]
    for offer in category.get("offer_catalog", []):
        if offer.get("title"):
            return offer["title"]
    return None


def _deterministic_fallback(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    kind = trigger.get("kind", "generic")
    scope = trigger.get("scope", "merchant")
    cat_slug = category.get("slug", "business")
    owner = _owner_greeting(merchant, cat_slug)
    offer = _pick_active_offer(merchant, category)
    digest_item = _pick_digest_item(category, trigger)
    perf = merchant.get("performance", {})
    sub = merchant.get("subscription", {})
    send_as = "merchant_on_behalf" if scope == "customer" else "vera"
    suppression_key = trigger.get("suppression_key") or f"{kind}:{merchant.get('merchant_id')}:{trigger.get('id')}"

    if scope == "customer" and customer:
        cust_name = customer.get("name", "there")
        biz_name = merchant.get("identity", {}).get("name", "our clinic")
        if "son" in str(customer.get("channel", "")).lower():
            body = f"Namaste, this is a gentle reminder from {biz_name} regarding {cust_name}'s upcoming care. Would you like us to confirm a convenient slot?"
        else:
            body = f"Hi {cust_name}, {biz_name} here with a quick reminder for your next visit. Would you like to book a slot?"
        cta = "binary_yes_no"
        params = [cust_name, biz_name, kind]
    elif kind in ("research_digest", "regulation_change", "cde_opportunity") and digest_item:
        title = digest_item.get("title", "new industry update")
        source = digest_item.get("source", "latest digest")
        body = f"{owner}, {source} highlights: {title}. Want me to draft a short customer-ready WhatsApp note from this?"
        cta = "binary_yes_no"
        params = [owner, source, title[:40]]
    elif kind in ("perf_dip", "seasonal_perf_dip"):
        views = perf.get("views", "your recent")
        offer_part = f" featuring {offer}" if offer else ""
        body = f"{owner}, your 30-day profile views are at {views}. Shifting focus to existing-customer retention{offer_part} can help steady footfall — shall I draft a quick campaign?"
        cta = "binary_yes_no"
        params = [owner, str(views), offer or "retention"]
    elif kind == "perf_spike":
        views = perf.get("views", "your recent")
        body = f"{owner}, great momentum — your 30-day views reached {views}. Want to pin an active offer to convert this extra traffic?"
        cta = "binary_yes_no"
        params = [owner, str(views), offer or "active offer"]
    elif kind == "renewal_due":
        days = sub.get("days_remaining", "a few")
        body = f"{owner}, your magicpin plan has {days} days remaining. Would you like a quick summary of your 30-day performance before renewing?"
        cta = "binary_yes_no"
        params = [owner, str(days), sub.get("plan", "Pro")]
    elif kind == "supply_alert":
        body = f"{owner}, an urgent supply/recall notice was flagged for your category. Shall I draft a clear customer advisory for your active list?"
        cta = "binary_yes_no"
        params = [owner, cat_slug, "supply_alert"]
    else:
        offer_part = f" around {offer}" if offer else ""
        body = f"{owner}, quick update for {merchant.get('identity', {}).get('name', 'your business')}: we can run a focused WhatsApp/GBP push{offer_part} this week. Should I share a draft?"
        cta = "open_ended"
        params = [owner, merchant.get("identity", {}).get("name", "business"), offer or kind]

    prefix = "merchant" if scope == "customer" else "vera"
    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "template_name": f"{prefix}_{kind}_v1",
        "template_params": params[:5],
        "rationale": f"Deterministic {PROMPT_VERSION} fallback grounded in {cat_slug} and {merchant.get('merchant_id')} context.",
    }


def _call_anthropic(system: str, user: str, timeout: float = 12.0) -> Optional[dict[str, Any]]:
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            import urllib.request

            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=json.dumps({
                    "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                    "temperature": 0,
                    "max_tokens": 500,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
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
        resp = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=500,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = resp.content[0].text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
        return json.loads(text)
    except Exception:
        return None


def compose_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    now_iso: str = "2026-04-26T10:00:00Z",
    prior_bodies: Optional[list[str]] = None,
    store: Optional[ContextStore] = None,
    cat_ver: int = 1,
    merch_ver: int = 1,
    cust_ver: Optional[int] = None,
) -> dict[str, Any]:
    cache_key = None
    if store is not None:
        cache_key = store.cache_key(cat_ver, merch_ver, trigger.get("id", ""), cust_ver)
        cached = store.get_cached_compose(cache_key)
        if cached is not None:
            return cached

    send_as = "merchant_on_behalf" if trigger.get("scope") == "customer" else "vera"
    suppression_key = (
        trigger.get("suppression_key")
        or f"{trigger.get('kind', 'generic')}:{merchant.get('merchant_id')}:{trigger.get('id')}"
    )

    violations: Optional[list[str]] = None
    for _ in range(2):
        user_prompt = build_user_prompt(
            category_summary=category,
            merchant_summary=merchant,
            trigger=trigger,
            customer_summary=customer,
            now_iso=now_iso,
            violations=violations,
        )
        llm_out = _call_anthropic(SYSTEM_PROMPT, user_prompt, timeout=12.0)
        if not llm_out:
            break
        llm_out.setdefault("send_as", send_as)
        llm_out.setdefault("suppression_key", suppression_key)
        llm_out.setdefault("template_name", f"vera_{trigger.get('kind', 'generic')}_v1")
        llm_out.setdefault("template_params", [merchant.get("identity", {}).get("name", "Partner"), trigger.get("kind", "update"), "magicpin"])

        violations = validate_output(llm_out, category, merchant, trigger, customer, prior_bodies)
        if not violations:
            if store is not None and cache_key is not None:
                store.set_cached_compose(cache_key, llm_out)
            return llm_out

    fallback = _deterministic_fallback(category, merchant, trigger, customer)
    if store is not None and cache_key is not None:
        store.set_cached_compose(cache_key, fallback)
    return fallback
