# Marquee — Agents: Current State (Honest Audit)

**Scope:** what the code in this repo *actually does today*, traced from source — not the PRD/aspirational design. Where behavior is mocked, seeded, hardcoded, or running on a fallback, it is called out plainly.

**Audit date:** 2026-05-30. **Dev box reality (verified by import probe):** `numpy`, `scikit-learn`, `cudf`, `cuml`, `cuspatial`, `cuopt`, `pulp` are **all NOT installed** here. Nemotron **is** live (Ollama serving `nemotron-mini:4b` — a real `/api/pulse` call returned `cue_model: nemotron-mini:4b`). So today every NVIDIA-accelerated *compute* path is on its CPU/stdlib fallback, and the only live NVIDIA-stack piece is the Nemotron LLM.

> Note: `SKILL.md` was requested but **does not exist** in this repo (searched whole tree). This audit is based on `CLAUDE.md` + the source files.

There are effectively **two pipelines** in the repo:
- **Legacy 5-agent onboarding** (`/api/onboard` → `run_onboarding` → `match_maker`, `demand_forecaster`, `ops_planner`, `marketing_mate`, `research_agent` → `OnboardingResult`). The dashboard does **not** use this.
- **The live 3-agent dashboard pipeline: Pulse → Signal → Cue**, exposed at `/api/pulse`, `/api/signal`, `/api/cue`. This document covers these three.

---

## PULSE — Event Intelligence Layer
`marquee/agents/pulse.py`, data via `marquee/data/toronto_open_data.py`, spatial join via `marquee/data/gpu_compute.py`.

### 1. What it currently does
`run_pulse(lat, lng, name, radius_m=5000, window_days=14)` (the `/api/pulse` route overrides `radius_m=2500`):
1. Calls `gpu_compute.log_data_layer()` (logs GPU vs CPU).
2. Fetches three sources concurrently (`asyncio.gather`): festivals-events, film-permits, road-restrictions.
3. For each source, a `_process_*` function runs a **two-pass** spatial join: pass 1 resolves coordinates (record lat/lng, else Nominatim/OpenStreetMap geocode); pass 2 computes all distances in **one batched `gpu_compute.haversine_distances` call** and radius-filters.
4. Classifies each record (`_classify_event_type`), estimates attendance tier from keyword tables, computes a demand-bubble radius, an `opportunity_score` (0–10) and `mobility_score` (0–10), and raises disruption/opportunity flags.
5. `_build_street_congestion()` generates synthetic weighted scatter points around each venue (and an ambient ring around the business) for the heatmap — with a coarse Lake-Ontario mask so points don't land in the water. **These congestion points are procedurally generated, not measured foot-traffic data.**
6. Splits events into `opportunities` / `disruptions` / `dual_signal` buckets and attaches `_all_events` + `_street_congestion`.

The `/api/pulse` route then adds two **Nemotron** calls (via `pulse.synthesize_insights` and `pulse.synthesize_disruption_overview`) for the rail "mini insights" and the bottom "disruption outlook" — each with a deterministic template fallback.

### 2. Inputs it consumes
- Business `lat/lng/name` from `BUSINESSES` (`marquee/data/pos_generator.py`), or a Scout-onboarded profile rehydrated by `_ensure_registered` in routes.
- Live/seeded Toronto Open Data records (see §4).
- Nominatim geocoding API (only for records lacking coordinates — seeded records already have coords, so this rarely fires).
- Nemotron (Ollama) for the two insight strings (route layer).

### 3. Information it outputs
`PulseResult` (`models.py`), serialized by `_to_json_dict` to the JSON the frontend consumes. Key fields:
- `business_name/lat/lng`, `scan_date`, `window_days`, `total_events`, `event_count`.
- `events` — **festivals only** (`source == "festivals"`); this is the "scheduled events" list the dashboard shows.
- `opportunities`, `disruptions`, `dual_signal` — lists of event dicts (`event_id`, `event_name`, `type`, `date`, `venue`, `lat`, `lng`, `distance_m`, `attendance_tier`, `bubble_radius_m`, `mobility_score`, `disruption_flag/reason`, `opportunity_flag/score`, `source`).
- `street_congestion` — list of `{lat, lng, weight, event_id, event_name, date}` for the heatmap.
- Added by the route: `insights` (list[str]), `cue_model` (model label), `disruption_overview` (str).

### 4. Data sources feeding it
| Source | `package_id` | Status | Detail |
|--------|--------------|--------|--------|
| **Road restrictions** | `road-restrictions` | 🟢 **LIVE-bypass** | Direct JSON at `https://secure.toronto.ca/opendata/cart/road_restrictions/v3?format=json` (bypasses the broken CKAN datastore). Verified live this session: `http_status=200`, ~2,672 raw records, capped to 300 (`limit`). Shape `{"Closure":[...]}`, normalized to `ROAD/DESCRIPTION/latitude/...`. |
| **Festivals & events** | `festivals-events` | 🟡 **Seeded / date-shifted** | Tries CKAN `datastore_search` first; it returns nothing (no `datastore_active` resource), so it falls to `_demo_festivals()` — **18 hardcoded real Toronto events** (real names/venues/coords) with dates shifted into the demo window. Verified: log line `festivals source=seeded_fallback … records=18`. |
| **Film permits** | `film-permits` | 🟡 **Seeded / date-shifted** | Same pattern → `_demo_film_permits()` — **3 hardcoded permits** with real addresses/coords, demo-window dates. |

So on the map: **road restrictions are genuinely live; festivals and film permits are authentic-but-seeded fixtures, not a live feed.** Street-congestion heat is fully synthetic.

### 5. NVIDIA technology wired to Pulse
- **cuDF / cudf.pandas** — `gpu_compute` calls `cudf.pandas.install()` on import to set `GPU_AVAILABLE`, **but ingestion uses `csv`/`httpx` JSON, not Pandas, so cuDF is a documented no-op** even when installed. Today: not installed → `GPU_AVAILABLE=False`.
- **cuSpatial** — the one real GPU target: `gpu_compute.haversine_distances` uses `cuspatial.haversine_distance` (batched) when `CUSPATIAL_AVAILABLE`, else a pure-Python haversine loop. **Today: CPU haversine** (cuspatial not installed). Flips on the GX10 when `cuspatial-cu12` imports.
- **cuML / cuOpt / Nemotron** — Pulse's *core* doesn't use these. (Nemotron touches the route-layer insight strings only.)
- **Flag that flips it:** `gpu_compute.CUSPATIAL_AVAILABLE` (set by a guarded `import cuspatial`).

---

## SIGNAL — Correlation & Forecast Engine
`marquee/agents/signal.py`; ML backend `marquee/agents/signal_model.py`.

### 1. What it currently does
`run_signal(business_id, upcoming_events=None, days=7)`:
1. Generates **12 months of synthetic POS history** deterministically (`pos_generator.generate_pos_data`).
2. Builds a per-event-type correlation model. It **tries the ML backend first** (`signal_model.build_correlation_model_ml`) and falls back to the hand-rolled statistical model (`build_correlation_model`) on any failure. **Today the ML call raises immediately** (no `cuml`/`sklearn`/`numpy` installed → `BACKEND=None`), so **the statistical event-window-vs-matched-control model is what actually runs.**
3. Computes a 6-axis `dna_radar`.
4. Generates an hour-by-hour forecast for `days` (operating hours only), applying event lifts to the seasonal × dow × hourly baseline, with 80/90% confidence bands.
5. Assembles totals, a "Marquee vs generic" delta, a peak-event summary, and narrative insights.

**Important:** Signal does **not** consume Pulse's live/seeded events. When `upcoming_events` is `None` (the `/api/signal` route passes nothing), it uses the **hardcoded `DEMO_UPCOMING_EVENTS`** list (FIFA matches, a film permit, a road restriction, Doors Open). The docstring says "in production these come from Pulse" — that wiring does not exist today.

### 2. Inputs it consumes
- `business_id` → `BUSINESSES` config.
- Synthetic POS rows from `pos_generator` (+ `HISTORICAL_EVENTS` for training).
- `DEMO_UPCOMING_EVENTS` (hardcoded) as the forward calendar.
- Neighbourhood income/age (only inside the ML path, via `neighbourhood_profiles.get_profile`).

### 3. Information it outputs
`SignalResult` (`models.py`) → `_to_json_dict`:
- `correlation_model` — list of `BusinessCorrelation` (`event_type`, `revenue_lift_pct`, `revenue_lift_std_pct`, `confidence`, `sample_count`, `peak_hours`, `customer_mix_shift`, `radar_score`).
- `dna_radar` — 6 named dims → score.
- `hourly_forecast` — list of `HourlyPoint` (`datetime_utc`, `date`, `hour`, `day_of_week`, `base_revenue`, `predicted_revenue`, `lower/upper_80/90`, `revenue_index`, `generic_baseline`, `active_events`, `event_lift_pct`).
- `total_forecast_revenue`, `total_generic_revenue`, `marquee_vs_generic_delta_pct`, `peak_event`, `insights`.

### 4. Data sources feeding it
**No external data.** 100% synthetic/deterministic: `pos_generator` POS history + `HISTORICAL_EVENTS` (training) + `DEMO_UPCOMING_EVENTS` (forecast). Honest framing: Signal demonstrates the modelling on **simulated** data, not real POS.

### 5. NVIDIA technology wired to Signal
- **cuML** — `signal_model.build_correlation_model_ml` trains a `RandomForestRegressor`. Backend resolves **cuML → scikit-learn → none**. Feature set `[event_type_encoded, attendance_tier, distance_m, mobility_score, neighbourhood_income, neighbourhood_age_median, hour_of_day, day_of_week]`, target `revenue_index`; per-event lift read out by contrasting event-on vs event-off predictions; bands from residual 10/90 quantiles.
  - **Today's active path: statistical fallback** (neither `cuml` nor `sklearn` import). With `scikit-learn`+`numpy` installed it would run **sklearn RF on CPU**; on the GX10 with `cuml-cu12` it runs **cuML RF on GPU**.
  - **Flag that flips it:** `signal_model.BACKEND` (`"cuml"` / `"sklearn"` / `None`).
- **cuDF/cuSpatial/cuOpt:** not used by Signal. **Nemotron:** not used by Signal.

---

## CUE — Nemotron Output Layer
`marquee/agents/cue.py`.

### 1. What it currently does
Two entry points; the dashboard's `/api/cue` route uses **`run_cue`**:
1. Picks the event to plan around from the **hardcoded `DEMO_EVENTS` fixture** per business (FIFA / Caribana / TIFF). For unknown businesses it synthesizes a generic "busy week."
2. Pulls neighbourhood profile + cultural register, and a **Signal summary by running Signal inline** (`_build_signal_summary` → `run_signal`).
3. Builds a full prompt and calls **`_generate` → `_call_nim`** (Nemotron via NIM/Ollama). Parses the JSON into an ops brief + marketing assets; **fills any gap with `_deterministic_plan`** so staffing/inventory/hours/asset are always present. Builds the phone-mockup payload.
4. The `/api/cue` route additionally runs `run_pulse` first and passes its **disruptions** into `run_cue`.

**Mock/fallback honesty:**
- Cue's LLM call is **live Nemotron today** (verified `nemotron-mini:4b` responds). It is **not** a hardcoded mock.
- **The "Claude fallback" is effectively dead code in the current path.** `_generate` tries `_call_nim` and, on failure, returns a **deterministic template** (`"template_fallback"`) — it **never calls `_call_claude`**. `_call_claude` exists but is unreachable from `_generate`, and would raise anyway unless `ANTHROPIC_API_KEY` is set. The module docstring's "falls back to Claude automatically" is inaccurate vs. the code.
- Much of the ops brief can come from `_deterministic_plan` rather than the model whenever the model's JSON is partial/truncated.

### 2. Inputs it consumes
- `business_id`; `disruptions` list (from the route's `run_pulse` call — `event_name/date/disruption_reason`).
- `DEMO_EVENTS` fixture (the event); Signal summary (inline run); neighbourhood profile + register (`neighbourhood_profiles`).

### 3. Information it outputs
`CueResult` (`models.py`) → `_to_json_dict`:
- `disruption_summary` (the field the dashboard's Cue tab shows), `insights`, `model_used`, `generated_at`.
- `language_selected`, `language_reason`, `cultural_register`.
- `marketing_assets[]` (`platform`, `language`, `content`, `hashtags`, `char_count`, `cultural_notes`).
- `ops_brief` (`headline`, `staffing[]`, `inventory[]`, `hours_recommendation/reason`, `alerts[]`, `permit_opportunity?`).
- `phone_mockup` (Marquee vs generic post contract).

### 4. Data sources feeding it
No external data feeds. Inputs are the `DEMO_EVENTS` fixture, inline Signal output (synthetic), Pulse disruptions (live road-restrictions + seeded), and static `neighbourhood_profiles`.

### 5. NVIDIA technology wired to Cue
- **Nemotron (NIM)** — `_call_nim` POSTs to `${NIM_BASE_URL}/chat/completions`. Defaults: `NIM_BASE_URL=http://localhost:11434/v1` (Ollama), `NEMOTRON_MODEL=nemotron-mini:4b`, `NIM_API_KEY=not-required-for-local`, `temperature=0.25`, `max_tokens=6144`, `keep_alive=30m`. **Active today: live Nemotron**, else deterministic template (not Claude).
- **cuOpt** — **NOT wired into Cue.** `ops_optimizer.py` (the cuOpt/PuLP/greedy MIP) is a **standalone CLI module**; no route and no part of Cue imports or calls it, and **Cue never reads `marquee/optimize/solutions/<id>.json`** (verified). Cue's staffing/inventory come from the LLM + `_deterministic_plan`, not from cuOpt.
- **cuDF/cuSpatial/cuML:** not used by Cue.

---

## Pipeline flow (current, real)

1. **Frontend** (`static/dashboard.html`) calls `/api/pulse`, `/api/signal`, `/api/cue` per business (results cached in-memory per business).
2. **`/api/pulse`** → `run_pulse` (radius 2,500 m, 14-day window): road restrictions **live** from `secure.toronto.ca`; festivals + film permits **seeded/date-shifted**; spatial join on **CPU haversine** (cuSpatial not installed); synthetic congestion points. Route adds Nemotron `insights` + `disruption_overview` (template fallback if Nemo down).
3. **`/api/signal`** → `run_signal` (independent of Pulse): synthetic 12-mo POS → correlation model (**statistical fallback today**; cuML/sklearn when installed) → 7-day hourly forecast using **hardcoded `DEMO_UPCOMING_EVENTS`** → DNA radar + insights.
4. **`/api/cue`** → route runs `run_pulse` for disruptions → `run_cue`: event from **`DEMO_EVENTS` fixture**, Signal run **inline**, **live Nemotron** generates ops brief + marketing (gaps filled by `_deterministic_plan`); `disruption_summary` shown on the Cue tab.
5. **cuOpt optimizer is OUT of this path.** `optimize_for_business` only runs via `python -m marquee.optimize.ops_optimizer`, writing `marquee/optimize/solutions/<id>.json`. Those files exist but are **stale CLI artifacts** nothing reads at request time (one even records `"solver": "cuopt"` though cuOpt isn't installed here — produced by an earlier/elsewhere run or edit).
6. **`nvidia_status.py`** badges are **not wired** into any route or the dashboard (CLI-only today).

## NVIDIA stack status table (honest "what's green on the GX10 right now")
Active path = what runs **today** (this box: no NVIDIA wheels, no numpy/sklearn; Nemotron live). "Flips to GPU when" = the install that turns the badge green.

| Component | Wired in? | Agent / module | Active path **today** | Flips to GPU when | Notes |
|-----------|-----------|----------------|------------------------|-------------------|-------|
| **cuDF / cudf.pandas** | Yes (detection only) | `data/gpu_compute.py` | CPU (`csv`/`httpx` JSON) | `cudf-cu12==26.4.*` imports | **No-op even when installed** — ingestion uses no Pandas; import only sets `GPU_AVAILABLE`. |
| **cuSpatial** | Yes (real target) | `gpu_compute.haversine_distances` ← Pulse | **CPU haversine loop** | `cuspatial-cu12` imports (`CUSPATIAL_AVAILABLE`) | The one genuine GPU compute path; batched haversine. |
| **cuML** | Yes | `agents/signal_model.py` ← Signal | **Statistical fallback** (no `cuml`/`sklearn`/`numpy`) | `cuml-cu12==26.4.*`; sklearn = CPU middle tier | `BACKEND` resolves cuML→sklearn→none. |
| **cuOpt** | **Not in request path** | `optimize/ops_optimizer.py` (CLI only) | **greedy** (no `pulp`/`cuopt`) | `cuopt-cu12==26.4.*` + `pulp` | Not called by Cue/routes; Cue doesn't read its output. |
| **Nemotron (NIM)** | Yes | `agents/cue.py`, `agents/pulse.py` (insights) | 🟢 **LIVE** `nemotron-mini:4b` @ `localhost:11434/v1` (Ollama) | already live | Failure → deterministic **template** (NOT Claude; Claude fallback is unreachable code). |
| **NeMo Retriever** | No | — | n/a | n/a | Intentionally skipped (no RAG/vector store to migrate). |

Library pins (`requirements-nvidia.txt`): `cudf-cu12==26.4.*`, `cuml-cu12==26.4.*`, `cuopt-cu12==26.4.*`, `pulp>=2.8`. Base `requirements.txt` ML-relevant: `fastapi==0.115.5`, `anthropic>=0.49.0`, `httpx==0.27.2` (no `numpy`/`scikit-learn`/`pandas` pinned — so the Signal ML path needs the NVIDIA extras or a manual sklearn+numpy install to leave the statistical fallback).

---

## Discrepancies / things worth fixing (noted, not fixed)
1. **Cue's "Claude fallback" is unreachable.** `_generate` only does NIM → deterministic template; `_call_claude` is never invoked. The docstring claims automatic Claude fallback. Either wire it in or correct the docs/`model_used` semantics.
2. **Cue docstring endpoint is wrong.** Docstring says `NIM_BASE_URL` default `http://localhost:8000/v1`; code default is `http://localhost:11434/v1` (Ollama).
3. **Signal does not actually consume Pulse.** It uses hardcoded `DEMO_UPCOMING_EVENTS`, while its docstring says these come from Pulse. The dashboard therefore shows Pulse's (live+seeded) events and Signal's (separate, hardcoded) events — they can diverge.
4. **cuOpt is demoable but not integrated.** The optimizer never runs in the live pipeline and Cue never reads `solutions/<id>.json`. The persisted `cafe_roncesvalles.json` records `"solver": "cuopt"` despite cuOpt not being installed on this box — a stale artifact that could mislead a "what's live" claim.
5. **cuDF is cosmetic.** Installing it turns a badge green but accelerates nothing (no Pandas in the ingestion path); be careful claiming "GPU dataframes" to judges.
6. **`nvidia_status` badges aren't surfaced** anywhere (no route/dashboard wiring), so the dashboard's NVIDIA status is not actually driven by the live availability flags yet.
7. **Festivals/film permits are seeded**, not live — accurate to say "real Toronto event data, date-shifted" but **not** "live Toronto Open Data feed." Only road restrictions are a live fetch.
8. **`compute_dna_radar`'s "Seasonal Variance"** is a hardcoded `50.0` (the `BUSINESSES.get(...) and 50.0 or 50.0` expression always yields 50.0) — placeholder, not computed.
