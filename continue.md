# Marquee — Session Continuity Notes

Working dir: `/home/asus/HomeCrowd`  ·  Stack: FastAPI + local Nemotron (Ollama) + vanilla-JS dashboard
Project: **Marquee / Homecrowd** — Toronto small-business event intelligence (NVIDIA Spark Hack 2026,
runs entirely on the ASUS GX10 / DGX Spark, no cloud).

---

## What I asked for this session (chronological)

1. **"Get the project running."**
   - FastAPI app at `marquee/main.py`, served on `http://localhost:8000`.

2. **"It shouldn't need a Claude API key. All the AI should run on local Nemotron."**
   - Removed hard dependency on `ANTHROPIC_API_KEY` / `GOOGLE_MAPS_API_KEY` (config keys now optional, default `""`).
   - All agents route through local Nemotron via Ollama's OpenAI-compatible endpoint
     (`http://localhost:11434/v1`). Shared helper: `marquee/agents/llm.py` `complete()`.
   - Claude fallback is disabled unless a real key is set (it isn't).

3. **"It's super slow."**
   - `nemotron-3-super:latest` (86 GB) was ~1.4 tok/s → unusable. Switched the default model down to
     `nemotron3:33b`, then finally to **`nemotron-mini:4b`** (current default; must be `ollama pull`ed).
   - Added in-memory result cache (`_CACHE` in `routes.py`), `keep_alive:"30m"`, and a startup prewarm.

4. **"I'm also not getting any events."**
   - Pulse was filtering out the hero events: Café Roncesvalles → BMO Field is ~1.9 km but the search
     radius was 1.5 km. Fixed by using `radius_m=2500` in the routes' Pulse calls.

5. **"Pre-generate and cache all three [demo businesses]."**
   - Startup task in `main.py` (`_prewarm_cache`) warms the model + caches panels.
     (Later changed to Signal-only — see perf section.)

6. **Build a new onboarding agent called "Scout" (the big feature).**  ← main body of work
   - Scrape a business by name + city, build a structured profile, then run Signal + Cue on it.

7. **"It's taking a long time when trying to use the onboarding."**
   - Profiled and fixed the slowness (see "Onboarding performance" below).

8. **Current ask: restart the server + write this `continue.md`.**

---

## Scout feature — what was built (spec point-by-point)

1. **Scraper** — `marquee/agents/scout.py` · `run_scout(business_name, city="Toronto")`
   - Geocode / address / neighbourhood / website via **OpenStreetMap Nominatim** (no key).
   - Website discovery via DuckDuckGo HTML; site scrape with **httpx + BeautifulSoup4** (added to `requirements.txt`).
   - **Local Nemotron** (`llm.complete`) infers category_label / price_tier / brand_voice / products / review themes.
   - Google Places used ONLY if a real key exists (it's the disabled legacy API, so it cleanly skips).
   - Degrades gracefully at every step; never crashes the pipeline.

2. **ScoutProfile model** — `marquee/models.py` (distinct from the old place_id `BusinessProfile`).
   Fields: business_id (slug), name, address, lat/lng, neighbourhood, category (normalized to
   cafe|restaurant|retail), category_label, products_or_menu, price_tier, brand_voice,
   top_review_themes, opening_hours, website, rating, review_snippets, sources, scraped_at.
   - Persisted to `marquee/data/businesses/<slug>.json` via `marquee/data/business_store.py`
     (returning businesses load from disk, no re-scrape).

3. **Signal integration** — `marquee/agents/scout_bridge.py` · `register_scout_business(profile)`
   - Synthesizes a `BusinessConfig` (category→avg_order map, price_tier→revenue multiplier, default
     hourly_peaks + event_lifts per category, hours parsed from scraped opening_hours).
   - Registers it in `BUSINESSES` and appends the id to `HISTORICAL_EVENTS` +
     `signal.DEMO_UPCOMING_EVENTS` of matching types so correlations/forecast/DNA-radar form. Idempotent.

4. **Cue integration** — `marquee/agents/cue.py` · `run_cue_scout(profile, signal_summary, disruptions)`
   - Profile-aware prompt → on-brand marketing assets + ops headline + summary using real
     name/products/brand voice/neighbourhood.
   - `_to_json_dict` extended (additively) with marketing_assets / ops_brief / language fields.
   - Deterministic fallback (`_fallback_scout_assets` / `_fallback_scout_headline`) so the Cue panel is
     never empty when the small model returns off-schema JSON.

5. **API route** — `POST /api/onboard-scout` in `marquee/api/routes.py`
   - Body `{"business_name": "...", "city": "Toronto"}`.
   - Pipeline: `run_scout` → `register_scout_business` → Signal‖Pulse (concurrent) → Cue.
   - Caches signal/cue/pulse in `_CACHE`; returning business short-circuits to cache (instant).
   - Returns `{business_id, business_profile, signal_result, cue_result, pulse_result}`.
   - `_ensure_registered()` rehydrates a saved Scout business from disk on cache miss, so scraped
     businesses survive server restarts. The demo pulse/signal/cue routes call it too.

6. **UI** — `static/dashboard.html`
   - `#scout-overlay` onboarding screen is the entry point: name input + "Analyze My Business".
   - Optimistic Scanning→Forecasting→Generating steps + a **live elapsed counter** ("Working on local
     Nemotron… 14s", with a "first run is slower" note past 20s) so it never looks frozen.
   - `onScoutComplete` adds the business to the switcher and renders all 3 panels from the response (no reload).
   - "Explore the demo dashboard instead →" link runs `loadBusiness('cafe_roncesvalles')`.
   - Cue panel renders marketing-asset cards.

---

## Onboarding performance (where the "long time" went, and the fixes)

Profiled stage timings (warm model): Scout ~4.4s · Signal ~1.5s · Pulse ~3.5s · Cue ~8.5s.

**Root cause of slowness:** `nemotron-mini:4b` runs ~33 tok/s clean but ~9 tok/s (3.6× slower) when two
generations hit the single GPU at once. The startup prewarm was generating model-heavy panels for all
demos at boot, so onboarding in that window queued behind it.

Fixes applied:
- Prewarm now does **Signal only** (pure CPU, no model) over a `list(BUSINESSES)` snapshot. (Iterating
  the live dict crashed with "dictionary changed size during iteration" when onboarding registered a
  new business mid-loop.) Pulse + Cue load lazily on first view.
- Onboard route runs **Signal‖Pulse concurrently** (`asyncio.gather`).
- **Returning business → instant** (cache short-circuit).
- Scout: tighter timeouts (website 9s, discovery 7s), parallel geocode, `verify=False` for small-biz SSL certs.
- Cue: deterministic on-brand fallback so the panel is never empty.
- UI: live elapsed counter + reassurance.

**Result:** fresh onboard ~14–18s (was ~28s under contention); returning business instant.

---

## Current state / what I'm doing right now

- **Trying to keep the server running.** It keeps getting SIGTERM'd when the harness cycles background
  tasks (it detaches and often keeps serving, but the task is reported "failed"). Last confirmed healthy
  on PID 737943, then a restart task reported exit 1 — need to re-verify it's actually up.
- The codebase is being **edited in parallel** (by the user / linter): `routes.py` (new `get_signal` that
  reuses cached Pulse events + 14-day forecast), `cue.py` (`_build_full_prompt`, disruption mode),
  `main.py` (`/chat` page), `dashboard.html`. My Scout changes are integrated with the current versions.

## How to run
```bash
cd /home/asus/HomeCrowd
# model must be present:
ollama pull nemotron-mini:4b
# clear any orphan, then start (no --reload):
pkill -9 -f "uvicorn marquee"; \
python3 -m uvicorn marquee.main:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000 → Scout onboarding screen (type any Toronto business), or click
"Explore the demo dashboard instead". To restart cleanly: `ss -ltnp | grep :8000` → `kill -9 <pid>` →
confirm port free → relaunch. Code changes need a manual restart (no `--reload`).

## Known issues / possible next steps
- Cue (one ~400-token call on the 4B model) is the dominant remaining cost — about as fast as this model goes.
- To make onboarding feel faster: **stream** the response so Pulse+Signal render at ~5s while Cue fills in
  after (note: `StreamingResponse` was imported into `routes.py` — streaming may be in progress on the user's side).
- Scout quality on a weak 4B model is variable: scraped `products` can include nav cruft; the model
  sometimes echoes the neighbourhood % into `language_selected`. Fallbacks keep output usable.
- `marquee/data/businesses/` currently holds several test profiles (sam-james-coffee-bar, bar-raval,
  etc.) — safe to delete to force re-scrape.
- Server lifecycle is fragile in this environment (orphaned uvicorn processes, SIGTERM on task cycling).
