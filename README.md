# Vera Merchant-AI Bot (magicpin AI Challenge)

## Approach
Vera is built around the 4-context framework (`category`, `merchant`, `trigger`, `customer`) with a thread-safe in-memory store (`store.py`), versioned per-kind prompts (`prompts/composer_v1.py`), strict post-validation (`validators.py`), and a stateful reply engine (`replies.py`).
- **Composition**: Calls Anthropic (`temperature=0`, 12s timeout, max 1 retry) with strict JSON output, cached by `(cat_ver, merch_ver, trigger_id, cust_ver)`. Any timeout, API error, or repeated validation failure falls back deterministically to a category- and trigger-specific template.
- **Safety & Restraint**: Enforces `expires_at`, `suppression_key` deduplication, 30-day hostile/stop suppression, customer consent gating, URL/taboo/number-grounding checks, and a 20-action cap per tick.
- **Reply State Machine**: Handles 3-strike auto-reply detection (`send` -> `wait 86400s` -> `end`), immediate action-mode handoff on explicit intent, off-topic deflection, and language mirroring (`en` vs `hi-en`).

## Tradeoffs
- **In-memory store**: Zero-latency atomic updates and simple teardown, at the cost of non-persistence across process restarts.
- **Strict number whitelist**: Prevents hallucinated stats, though derived percentages must be pre-computed or phrased qualitatively if not in the context.

## Extra Context That Would Help
- Explicit merchant holiday/closed-hours calendar to avoid waking merchants during off-hours.
- Historical offer conversion rates per locality to rank `offer_catalog` items by expected ROI.

## Run Instructions
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."
uvicorn main:app --host 0.0.0.0 --port 8080
```

## Deploy Notes (Public URL)
- **Render / Fly.io**: Deploy using the included `Dockerfile` (exposes port `8080`, set `ANTHROPIC_API_KEY` in environment secrets).
- **ngrok**: `ngrok http 8080` for quick local tunneling.
