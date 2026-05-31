# Scout Path Audit — read-only, as-built (2026-05-30)

Honest end-to-end trace of the "type your own business" flow. No code was
changed. Line citations are to the files as they exist today.

Entry point: `POST /api/onboard-scout` → `marquee/api/routes.py:460` →
`run_scout` → `register_scout_business` → Pulse / Signal / `run_cue_scout`.

> Note: there are **two** onboarding flows in the repo. The Scout flow
> (`/api/onboard-scout`, name-based, this audit) and an older
> `POST /api/onboard` (`marquee/onboarding/flow.py`, Google-Places `place_id` +
> the `*_agent.py` agents + Claude). They are independent. The dashboard's
> "type a business" path is **Scout**; the legacy `/onboard` flow is not part of
> it and uses a different model set (Claude). This audit covers Scout.

---

## 1. Input — what the user provides

- **Request shape:** `ScoutOnboardRequest` (`models.py:71`):
  `{"business_name": "...", "city": "Toronto"}`. Only `business_name` is
  required; `city` defaults to `"Toronto"` (`routes.py:474-476`).
- **Entry point:** `onboard_scout` (`routes.py:461`) → `run_scout(name, city)`
  (`scout.py:351`).
- **Validation:** minimal — only a non-empty `business_name` is enforced
  (`routes.py:475-476`). No address/website is taken from the user; everything
  else is discovered.
- **Location determination** (`run_scout`, `scout.py:369-383`): two lookups run
  concurrently (`asyncio.gather`):
  1. `_try_google_places` (`scout.py:129`) — **only if** a real
     `GOOGLE_MAPS_API_KEY` is set and doesn't start with `your_`
     (`scout.py:134-135`); otherwise returns `{}` immediately.
  2. `_geocode_nominatim` (`scout.py:79`) — OpenStreetMap Nominatim search for
     `"{name}, {city}, Ontario, Canada"`, no API key. Always-on backstop.
  - Coordinates fall back to **downtown Toronto `43.6532, -79.3832`** if both
    miss (`scout.py:380-381`). So an un-geocodable name still "works" but is
    pinned to City Hall — a silent, unflagged default.
  - `business_id` is `slugify(name)` (`business_store.py:22`), e.g.
    `"Sam James Coffee Bar"` → `sam-james-coffee-bar`. **This slug is the key
    everything downstream is looked up by** — remember this for §5.

---

## 2. Scraping — what actually happens

The scraper is **real and runs live** (httpx + BeautifulSoup), but every stage
degrades to `{}` on failure and the profile is then built from defaults.

- **Geocode/place data:** Nominatim (real HTTP, `scout.py:90-96`). Pulls
  lat/lng, `display_name` address, neighbourhood (`addr.neighbourhood/suburb/…`,
  `scout.py:106-109`), a `website` from OSM `extratags`, a free-text
  `category_hint`, and raw `opening_hours` if OSM has them.
- **Google Places** (`scout.py:129`): richer (rating, review snippets, weekday
  hours, price level) **but dormant** — gated on a real `GOOGLE_MAPS_API_KEY`.
  Without the key (the default state), **no rating/reviews/Places hours exist**.
- **Website discovery** (`_discover_website`, `scout.py:183`): if no website
  came from Places/OSM, it scrapes **DuckDuckGo's HTML endpoint** for the first
  external result. Brittle (depends on DDG markup `a.result__url/result__a`,
  `scout.py:193`) and easily returns the wrong site.
- **Website scrape** (`_scrape_website`, `scout.py:206`): fetches the site
  (`verify=False`, `scout.py:211`), strips script/style, extracts:
  - `title`, `meta description` (`scout.py:226-231`)
  - candidate **products/menu lines** = `<li>/<h2-4>` text 3–60 chars, deduped,
    capped at 25 (`scout.py:234-248`) — **crude**: picks up nav items, footer
    links, etc. as "menu".
  - `$`-price regex → `price_values` (`scout.py:251-252`)
  - 4000-char body excerpt.
- **Failure behaviour:** any stage that throws logs `[scout] …` to stderr and
  returns `{}`; the pipeline continues. If the site is JS-rendered (most modern
  small-biz sites), the `<li>/<h>` heuristic yields little or junk.

**Net:** the fetch layer is genuine, but extraction quality is heuristic and
unreliable for arbitrary sites. The real intelligence comes from the model step
(§3), which is given whatever text was gathered.

---

## 3. Nemotron extraction — distilling the profile

- `_infer_with_model` (`scout.py:282`) builds a prompt from the gathered text
  (title, meta, product lines, body excerpt, any review snippets) and calls
  `complete(...)` from `marquee/agents/llm.py` (`scout.py:322`) — the **local
  Nemotron via NIM/Ollama**, synchronous, run in a thread (`scout.py:409`).
- Asks for JSON: `category_label`, `price_tier`, `brand_voice`,
  `products_or_menu` (5–8), `top_review_themes` (3–5) (`scout.py:313-319`).
- **The prompt explicitly tells the model to guess** when unknown: *"make a
  reasonable, specific guess based on the business type — never leave fields
  empty"* (`scout.py:307-308`). So `products_or_menu` and `top_review_themes`
  may be **plausible fabrications** when the scrape found nothing, not
  ground-truth from the business. This is an honesty risk — the panel presents
  them as the business's real menu/reviews.
- Returns `{}` on any failure (`scout.py:325-327`); caller then falls back to
  scraped/heuristic values.

---

## 4. The ScoutProfile — every field and its source

Model: `ScoutProfile` (`models.py:42-68`). Assembled in `run_scout`
(`scout.py:413-449`):

| Field | Source (in priority order) | Real vs default |
|---|---|---|
| `business_id` | `slugify(name)` | derived, always real |
| `name` | user input | real |
| `address` | Places → Nominatim → `"{city}, Ontario"` | real if geocoded, else generic |
| `lat`/`lng` | Places → Nominatim → **`43.6532,-79.3832`** (`scout.py:380-381`) | real if geocoded, else **silent Toronto-centre default** |
| `neighbourhood` | Nominatim `neighbourhood/suburb/…` → `"Toronto"` (`scout.py:383`) | real if OSM has it |
| `category` | `normalize_category(...)` keyword match → **`retail`** default (`scout.py:55-72,399`) | heuristic; collapses everything to cafe/restaurant/retail |
| `category_label` | model → `category_hint.title()` → `"Local Business"` (`scout.py:414`) | model-inferred / default |
| `products_or_menu` | model → website `<li>/<h>` lines (`scout.py:424`) | **model may fabricate** (§3) |
| `price_tier` | Places price_level → model → `$`-regex inference → **`mid`** (`scout.py:415-420`) | default-heavy |
| `brand_voice` | model → meta_desc → `"Warm, local {cat} serving {hood}"` (`scout.py:425-428`) | template default common |
| `top_review_themes` | model → **`[]`** (`scout.py:429`) | empty unless model guessed/Places reviews |
| `opening_hours` | **Google Places only** (`scout.py:386`) | **empty without the Places key** |
| `website` | Places/OSM → DuckDuckGo discovery (`scout.py:389-391`) | often real, sometimes wrong |
| `rating` | **Google Places only** (`scout.py:384`) | **None without the key** |
| `review_snippets` | **Google Places only** (`scout.py:385`) | **empty without the key** |
| `sources` | which stages succeeded; `["fallback"]` if none (`scout.py:448`) | honest provenance flag — good |

- **Caching:** profiles are written to
  `marquee/data/businesses/<id>.json` (`business_store.save_profile`) and
  re-loaded on return without re-scraping (`scout.py:360-364`). `force=True`
  bypasses.
- **Genuinely real for an arbitrary business (typical, no Places key):** name,
  business_id, lat/lng + neighbourhood + address (if Nominatim matches),
  website (often), category (heuristic). **Default/model-inferred:**
  opening_hours, rating, review_snippets (all empty without Places),
  products_or_menu & review_themes & brand_voice (model, may be invented),
  price_tier (usually `mid`).

---

## 5. Pipeline — how Scout drives Pulse / Signal / Cue

`register_scout_business` (`scout_bridge.py:169`) synthesizes a Signal-ready
`BusinessConfig` from the profile and registers it in the live `BUSINESSES`
dict, then wires the new id into the historical/upcoming event calendars
(idempotent).

### Pulse — fully generic (works for any business)
- Called as `run_pulse(cfg.lat, cfg.lng, cfg.name, radius_m=2500)`
  (`routes.py:512`). Pulse is **purely coordinate + radius driven** against
  Toronto Open Data (road restrictions live, Bike Share live, festivals/film
  live-or-seeded). **No business-specific event fixtures** — events are matched
  by distance from the geocoded point. This is the strongest part of the Scout
  path: it genuinely works for any Toronto location.

### Signal — synthetic POS, category-driven, NOT real data
- `build_business_config` (`scout_bridge.py:129`) fabricates the config from
  category + price tier:
  - base daily revenue from `_BASE_DAILY` (cafe 2200 / restaurant 3600 / retail
    1900) × `_PRICE_MULT` (budget .7 / mid 1.0 / upscale 1.5) (`scout_bridge.py:28-31`)
  - hourly demand shape, seasonal curve, and **per-event-type lift defaults**
    all from category templates (`_HOURLY_PEAKS`, `_SEASONAL`, `_EVENT_LIFTS`,
    `scout_bridge.py:34-85`).
- `generate_pos_data` (`pos_generator.py:303`) then synthesizes 12 months of
  hourly POS, seeded deterministically by business_id (`rng = Random(42 + …)`,
  `pos_generator.py:321`), embedding the category's `event_lifts` during
  historical events the bridge wired in (`scout_bridge.py:159-166`).
- **There is NO real POS / sales data for a scraped business** — it is 100%
  synthetic, derived only from category + price tier. Two different cafés in
  different neighbourhoods get the *same* lift DNA (only the revenue scale and
  the deterministic noise seed differ). The "type" is the only real lever.
- Events are matched automatically: Pulse's dated events →
  `normalize_pulse_events` (`signal.py:173`) → only event types the category
  models survive (`signal.py:200`), distance-attenuated. Falls back to
  `DEMO_UPCOMING_EVENTS` only if Pulse surfaced nothing (`signal.py:569,721`).

### Cue — `run_cue_scout` (distinct from the demo `run_cue`)
- Routed in `get_cue` (`routes.py:424-451`): if a saved profile exists →
  `run_cue_scout`; else demo `run_cue`. Also called directly in
  `onboard_scout` (`routes.py:562`).
- Builds a profile-aware prompt (`_build_scout_prompt`, `cue.py:1638`) with the
  real name, products, brand voice, neighbourhood; asks for marketing assets +
  ops notes + summary. Parses, with deterministic fallbacks
  (`_fallback_scout_assets`/`_fallback_scout_headline`, `cue.py:1718-1753`).
- Day-by-day plan: `_deterministic_daily_plan` (`cue.py:1860`) using the
  **category SKU baselines** `_SKU_BASELINE` (cafe: cold brew/pastries/espresso;
  restaurant: mains/proteins/beer; retail: best-sellers/etc., `cue.py:460-482`)
  — generic but category-appropriate, scaled by forecast lift.

---

## 6. Cue output for a Scout business — what it produces

`run_cue_scout` returns a `CueResult` (`cue.py:1882-1901`) with:

- **Marketing assets** (real, on-brand): model-generated Instagram /
  window_sign / email_subject using the scraped name + products + brand voice;
  deterministic on-brand fallback from the profile if the model output is empty
  (`cue.py:1848-1851`). This is the most genuinely "real-business" output.
- **Ops brief**: headline + `ops_notes` as opportunity alerts + the
  deterministic **`daily_plan`** day-switcher (`cue.py:1870-1876`). Concrete
  numbers, but the SKUs/quantities are **category templates**, not the scraped
  menu.
- **Phone mockup: `None`** for Scout (`cue.py:1896`). The side-by-side
  Marquee-vs-generic phone is a **demo-path-only** feature — a scraped business
  does not get it.
- **Permit advice — hardcoded category→permit mapping.** `run_cue_scout` does
  **NOT** populate `permit_opportunity` at all (the `OpsBrief` it builds,
  `cue.py:1870-1876`, omits it → `None`). The permit logic lives only in the
  demo path's `_deterministic_plan` via `_PERMIT_BY_CAT` (`cue.py:423-445`):
  cafe/restaurant → CaféTO patio URL, retail → sidewalk-sale/sign-permit URL,
  with a static 3-step guide. Quoting the real source:
  ```python
  _PERMIT_BY_CAT = {
    "cafe": ("Temporary patio / CaféTO sidewalk café extension",
             "https://www.toronto.ca/explore-enjoy/festivals-events/cafeto/", [...]),
    "restaurant": ( … same CaféTO … ),
    "retail": ("Sidewalk sale / temporary sign permit",
               "https://www.toronto.ca/services-payments/permits-licences-bylaws/sign-permits/", [...]),
  }
  ```
  So for a **Scout business, permit advice is effectively absent** (the model
  isn't asked for it and the deterministic permit block isn't wired into the
  scout brief). It is neither LLM-generated nor shown.

**Real/computed vs generic for a scraped business:**
- Real/computed: Pulse events & disruptions (live), neighbourhood/coords,
  marketing copy (names real products), forecast revenue *scale*.
- Generic/templated: forecast lift DNA (category default), daily-plan SKUs &
  quantities (category template), staffing counts, hours, permit (absent),
  cultural/language register (see §7).

---

## 7. NVIDIA / model usage on the Scout path

- **Pulse:** same accelerated paths as the demo — live road restrictions via
  cuDF aggregation, cuSpatial-or-CPU haversine join, live Bike Share. Identical.
- **Signal:** same `run_signal` → tries cuML `RandomForestRegressor` first, then
  sklearn, then the statistical model. Same path as demo (just on synthetic POS).
- **cuOpt:** **Diverges.** `run_cue_scout` does **NOT** call the ops optimizer —
  no `_solve_ops_plan`/`_apply_ops_plan` (those are only in the demo `run_cue`,
  `cue.py:1575-1576`). So the **main Scout Cue panel never runs cuOpt**; its
  staffing/inventory come from the deterministic category template.
  - However, the **per-event deep-dive** route `/api/signal/event/...`
    (`routes.py:340-349`) *does* call `optimize_for_business` for any business,
    including scout ones. ⚠️ See §8 — it falls back to **demo café SKUs**.
- **Nemotron model:** Scout uses the **same** chain as everything else —
  `_generate` → `NEMOTRON_MODEL` (`nemotron-3-nano:30b`) → fallback
  `nemotron-mini:4b` → deterministic template (`cue.py:942-978`). The scraping
  step (`scout.py`) uses `llm.complete` (the insight model, `NIM_MODEL`).

---

## 8. Gaps, stubs & honesty risks

1. **Cultural/language localization is dead for Scout businesses.** ⚠️ Biggest
   gap. `get_profile`/`get_event_register` are keyed by **business_id**
   (`neighbourhood_profiles.py:270-298`), and the hardcoded profiles only exist
   for the three demo ids (`cafe_roncesvalles`, etc.). A scraped business_id is
   the name-slug → **never matches** → always the generic English fallback
   (`neighbourhood_profiles.py:272-290`, `top_language_pct=0`). So even though
   Scout correctly geocodes "Little Portugal," the much-advertised
   "neighbourhood top non-English language → localized post" never fires for a
   real business. The phone-mockup language badge is also `None` (phone mockup
   itself is `None`, §6).
2. **`/api/signal/event/...` uses demo café SKUs for any scraped business.** ⚠️
   `build_problem` does `_DEMO_SKUS.get(business_id, _DEMO_SKUS["cafe_roncesvalles"])`
   (`ops_optimizer.py:246`) and `_DEMO_STAFFING.get(business_id, {})`
   (`ops_optimizer.py:228`). A judge who onboards their own shop and clicks an
   event will see **"pastel_de_nata", "sagres_case", "espresso_kg"** as the
   optimized prep — a hard-to-explain Portuguese-café artifact.
3. **Synthetic POS presented as forecasting.** Signal's lift "DNA" is a category
   constant (`scout_bridge._EVENT_LIFTS`); there is no real sales data. Honest
   internally (`pos_generator` docstring says "synthetic"), but the dashboard
   doesn't surface that the correlation came from a template, not the business.
4. **Model may invent the menu/reviews.** §3 — the scout prompt instructs the
   model to guess products/themes when the scrape is thin; these render as the
   business's real offerings.
5. **Silent geocode fallback to City Hall** (`scout.py:380-381`) — a misspelled
   or non-Toronto name yields a confident map pinned downtown, unflagged.
6. **Website discovery via DuckDuckGo HTML** (`scout.py:183-203`) is brittle and
   can scrape the wrong site, poisoning products/brand_voice.
7. **No `opening_hours`/`rating`/`reviews` without a Google Places key** — the
   default deployment state. Hours then come entirely from `_DEFAULT_HOURS`
   category templates (`scout.py:40-44`, `scout_bridge._hours_for`).
8. **Permit advice absent on the Scout path** (§6) despite being a headline demo
   feature on the fixture businesses.

### What only works because the demo businesses are special
- Cultural register / language localization / phone-mockup comparison (keyed to
  the 3 demo ids).
- cuOpt-authoritative staffing/inventory in the main Cue brief (demo `run_cue`
  only).
- Real per-business curated event (`DEMO_EVENTS`, `cue.py:99`) and tuned SKU/
  staffing catalogues (`_DEMO_SKUS`, `_DEMO_STAFFING`).

### What genuinely works for any business
- Live Pulse event/disruption map (radius-based, real Toronto Open Data).
- Geocoding + neighbourhood + website scrape (when the site is scrapeable).
- On-brand marketing copy naming the real (scraped/inferred) products.
- A complete, concrete deterministic day-by-day ops plan (category-templated).
- The whole pipeline never crashes — every stage has a fallback.

---

## What's solid / weak / missing — Scout path

**Solid**
- Pulse: genuinely live and location-generic; the map is real for any Toronto address.
- Robustness: layered fallbacks mean an arbitrary business always returns a full, non-empty result.
- Marketing copy: real name + products + brand voice; on-brand and specific.
- Honest provenance flag (`ScoutProfile.sources`).

**Weak**
- Signal is synthetic, category-templated — no real sales data; identical DNA across same-category businesses.
- Extraction heuristics (menu via `<li>/<h>`, DDG website discovery) are fragile; model is allowed to fabricate menu/review fields.
- Silent defaults (City-Hall coords, `mid` price tier, template hours) presented as findings.

**Missing**
- Cultural/language localization for scraped businesses (keyed by business_id → always generic English).
- Phone-mockup comparison (None for Scout).
- Permit advice on the Scout brief (only the demo path has it).
- cuOpt in the main Scout Cue brief; and where cuOpt *is* reachable (event
  deep-dive) it serves demo café SKUs for everyone.

**Single biggest live-demo embarrassment risk:** a judge onboards their own shop,
opens an event, and sees `pastel_de_nata` / `sagres_case` as the recommended
prep (gap #2), plus generic English "localization" in a non-English
neighbourhood (gap #1).
