# Marquee — Project Notes for Claude

Event-driven intelligence for Toronto small businesses. Three-agent pipeline:

- **Pulse** (`marquee/agents/pulse.py`) — ingests Toronto Open Data (festivals,
  film permits, road restrictions), geocodes + scores events within a business
  radius.
- **Signal** (`marquee/agents/signal.py`) — learns per-business event→revenue
  correlations from synthetic POS history and emits a 7-day hourly forecast with
  confidence bands.
- **Cue** (`marquee/agents/cue.py`) — turns Signal + Pulse context into a 48-hour
  ops brief + culturally-aware marketing via a fully **local** Nemotron chain:
  **Nemotron 30B → Nemotron 4B → deterministic template** (no cloud, no Claude
  fallback — a stronger privacy story, and the only chain the code actually runs).

> **Ownership note (updated 2026-05-30):** the earlier "owned by a teammate — do
> not edit Cue/the other agents/`dashboard.html`" restriction has been lifted —
> ownership transferred. Cue and the dashboard are now actively extended (see the
> **Owner console** section below).

> **Launch ONLY via `scripts/run_app.sh`.** The system `python3` has none of the
> RAPIDS/cuOpt wheels — running the app under it silently uses CPU fallbacks. The
> GPU paths (cuDF / cuML / cuOpt) only run through the `.venv-nvidia` interpreter,
> so the supported (and only documented) launch command is:
>
> ```bash
> bash scripts/run_app.sh            # serves http://localhost:8000 via .venv-nvidia
> bash scripts/run_app.sh --reload   # dev mode; extra uvicorn args pass through
> ```
>
> **Never** run a bare `uvicorn marquee.main:app` or `python3 -m uvicorn …` — those
> use system Python → CPU fallbacks. On startup the app prints
> `[Homecrowd][nvidia] GPU paths live …`; if you see the
> `[Homecrowd][WARNING] GPU LIBRARIES NOT FOUND` banner, you launched the wrong
> way. Confirm at runtime: `GET /api/health` → the `interpreter` block reports
> `executable`, `on_gpu_venv`, and `gpu_core_live`. Routes under `/api`
> (`/pulse`, `/signal`, `/cue`, `/onboard`, `/health`, `/nvidia`).
>
> **Before a live demo, pre-warm the cache:** `bash scripts/prewarm_demo.sh`
> (after the server is up) generates Pulse/Signal/Cue for the demo businesses
> once, so every click during the demo is served from cache with no model wait.

---

# Map data diagnosis

**Root cause (2026-05-30):** all three Toronto Open Data sources used by Pulse
have **zero `datastore_active` resources** in the CKAN portal.  The previous
code called `datastore_search` which requires `datastore_active=True` on at
least one resource — it silently returned `[]` for every source.

| Source | `package_show` | `datastore_active` | Live data URL | Status |
|--------|---------------|--------------------|----|--------|
| `festivals-events` | 200 OK, 3 resources | **NONE** | JSON feed redirects to `secure.toronto.ca` → "Access Denied" | 🔴 Dead |
| `film-permits` | Returns non-JSON (endpoint moved) | N/A | N/A | 🔴 Dead |
| `road-restrictions` | 200 OK, 4 resources | **NONE** | `secure.toronto.ca/opendata/cart/road_restrictions/v3?format=json` → ~1,963 live records | 🟢 Works |

**Fix applied:**
- `road-restrictions`: now fetched from the working direct URL at
  `secure.toronto.ca` (bypasses CKAN datastore entirely).  The response shape
  is `{Closure: [...]}` with lat/lng, road name, severity, and time window per
  record.
- `festivals-events` and `film-permits`: seeded with **real Toronto event data**
  — actual event names, venues, and coordinates from the Toronto Open Data
  historical archive — with dates shifted to the current demo window.  This
  keeps the data authentic while guaranteeing the map populates for the
  hackathon demo.
- All fetch stages logged with `[Homecrowd][data]` prefix: URL, HTTP status,
  raw record count, post-filter count.

**Demo note:** the map uses live road restrictions + date-shifted real Toronto
events.  The Pulse log line
`[Homecrowd][data] events_loaded=N for business=X window=Y..Z`
confirms event flow before recording.

### Live CKAN resolution chain (2026-05-30, `toronto_open_data.py`)

`fetch_dataset` now resolves data the **live** way and only seeds as a last
resort. Generic helper `fetch_toronto_dataset(package_id, client, limit)` tries,
in order, stopping at the first that yields records:

1. **`package_show`** — resolve resources LIVE (no hardcoded/stale resource ids).
   Logs `{pkg}: N resources, datastore_active_ids=[...], file_formats=[...]`.
2. **`datastore_search`** on the first `datastore_active` resource →
   `source=ckan_datastore resource_id=… records=N`.
3. **Direct file download** of the best resource (GeoJSON/JSON → CSV → XLSX),
   parsed with stdlib `csv`/`json` (GeoJSON `features[]`: coords from `geometry`,
   fields from `properties`) → `source=ckan_file format=… url=… records=N`.
   HTML/Access-Denied responses are detected and rejected (not parsed as data).
4. **Seeded date-shifted fixtures** (`_demo_festivals`/`_demo_film_permits`) —
   LAST resort, logged loudly: `source=seeded_fallback (LIVE FETCH FAILED: <reason>)`.

**Provenance** is tagged on every record (`_provenance`): `live_direct` (road
restrictions) | `ckan_datastore` | `ckan_file` | `seeded_fallback`
(+`date_aligned` when real live events were shifted into the window). Never
present seeded/aligned data as raw live.

**Field mapping** (so Pulse consumes any source identically): festivals map
likely live columns → `Event Name` / `Start Date` / `End Date` /
`Location Description`; film → `Title` / `StartDate` / `EndDate` / `Address`;
coords via `extract_lat_lng`. Records lacking coords keep the Nominatim geocode.

**Date alignment:** after a successful LIVE fetch, if `< 3` real events fall in
the 14-day demo window, the REAL events are date-aligned into the window
(provenance `+date_aligned`) — authentic data, demo-window-aligned — instead of
being replaced by seeded fixtures. Seeded is used ONLY when live yields nothing.

**Verified status on this box (2026-05-30), honest:**
- `road-restrictions`: 🟢 genuinely **live** (`live_direct`), ~2,600+ records.
- `festivals-events`: `package_show` resolves (3 resources, none `datastore_active`);
  its data resource proxies to `secure.toronto.ca/c3api_data`, which is Akamai
  **"Access Denied"** — an **edge block**, not a request-shape/UA issue (fails with
  proper `Accept` headers and OData variants too). Falls to `seeded_fallback` here;
  goes live automatically wherever that endpoint is reachable. UA spoofing is NOT
  the fix and is not relied on.
- `film-permits`: **removed from this CKAN portal** — `package_show` 403/404s and a
  search for "film permit" returns 0 datasets. Falls to `seeded_fallback` until/unless
  it reappears under a known id.
- The live machinery is proven working: a control run against
  `cultural-hotspot-points-of-interest` returned real records via `ckan_datastore`.

### Map and Event Fixes (Dashboard Updates)
- **Basemap Choice:** Switched to MapTiler `dataviz-dark` style (`MAPTILER_API_KEY` required in `dashboard.html`) to support true 3D building extrusions via the `maptiler_planet` source, as the CARTO dark-matter style lacked a building layer with height data.
- **Event Radius:** Widened the default event radius to `5000` meters in `pulse.py` to ensure a dense representation of events and road restrictions (which are now treated as first-class disruption signals).
- **Per-Event Congestion:** `pulse.py` now tags every generated street congestion point with its source `event_id`. The frontend (`dashboard.html`) uses an event-switcher UI under the map to filter the `HeatmapLayer` (which replaced the 3D HexagonLayer for a flat street-level heat glow) to show either all ambient congestion or specific event impacts without a backend round-trip.
- **Nemotron Insights:** The Cue agent now generates the "Mini Insights" directly under the map via a live call to `NEMOTRON_MODEL` (defaulting to `nemotron-mini:4b` for safe GX10 fit), with a deterministic template fallback in place to protect the demo against timeouts or OOM crashes.

---

# NVIDIA Stack

The data + intelligence layers are accelerated with the NVIDIA stack on the
**GX10 (GB10 Grace Blackwell, aarch64, driver CUDA 13.0)**. **Every accelerated
path has a CPU/stdlib fallback and logs which path is active** (all logs are
`[Marquee]`-prefixed). The app runs end-to-end with none of these installed.

Install the stack (GX10 only):

```bash
pip install -r requirements-nvidia.txt --extra-index-url=https://pypi.nvidia.com
```

> **CUDA-version caveat:** the box reports driver CUDA **13.0**; RAPIDS/cuOpt
> ship `-cu12` wheels (CUDA 12.x runtime, forward-compatible with a 13.x
> driver). If a wheel errors at install, comment it in `requirements-nvidia.txt`,
> note the error, and substitute the exact version from the RAPIDS install
> matrix (https://docs.rapids.ai/install) for aarch64 — don't guess. The app
> stays functional on the fallback meanwhile.

Check live status any time (run through `.venv-nvidia` to see the GPU paths):

```bash
.venv-nvidia/bin/python -m marquee.nvidia_status        # 🟢 = GPU/active, ⚪ = CPU/fallback
.venv-nvidia/bin/python -m marquee.nvidia_status --json # badge list for the dashboard footer
```

> **Install state on this box (corrected 2026-05-30 — supersedes the older
> "nothing is installed" notes below):** `cudf-cu12`, `cuml-cu12`,
> `cuopt-cu12` (**26.4.0**), `pulp`, `scikit-learn`, `numpy`, and `pandas` ARE
> installed and importable in **`.venv-nvidia`**, and the GPU paths run when the
> app uses that interpreter. The system `python3` has NONE of these — running
> under it silently falls back to CPU. **cuSpatial is intentionally OMITTED**
> (see its row) — that's a deliberate trade, not a failure. Earlier text in this
> file saying "this box has none of the NVIDIA wheels installed" was written in a
> pre-install session and is now stale; the installed-and-GPU-live state here is
> the current truth.

## Components

(GPU columns below are live **in `.venv-nvidia`**; under system `python3` every
row uses its CPU fallback.)

| Component | Library / wheel | Version pin | Used in | Endpoint / model | Fallback |
|-----------|-----------------|-------------|---------|------------------|----------|
| **cuDF** (Pandas-on-GPU) | `cudf-cu12` | `26.4` (installed) | `marquee/data/gpu_compute.py` (`cudf.pandas.install()` at ingestion import; road-restriction aggregation) | — | pandas / stdlib `csv`. **🟢 installed + GPU-live in `.venv-nvidia`** (light workload — honest) |
| **cuSpatial** | `cuspatial-cu12` | **OMITTED** | `marquee/data/gpu_compute.py` → `haversine_distances` (Pulse spatial join) | — | pure-Python haversine. **⚪ intentionally NOT installed** — cuSpatial 25.04 vs cuOpt 25.5+ libcudf pin conflict; we kept cuOpt and run the haversine on CPU by design (deliberate trade, not a failure) |
| **cuML** | `cuml-cu12` | `26.4` (installed) | `marquee/agents/signal_model.py` (`RandomForestRegressor`) | — | scikit-learn `RandomForestRegressor`, then the statistical model. **🟢 installed + GPU-live** (`correlation_backend=cuml`) |
| **cuOpt** | `cuopt-cu12` | **26.4.0** (installed) | `marquee/optimize/ops_optimizer.py` (staffing+inventory MIP, **native `cuopt.linear_programming` API**) | — | PuLP/CBC, then greedy. **🟢 installed + GPU-live** (`solver=cuopt`) |
| **PuLP** | `pulp` | installed | `marquee/optimize/ops_optimizer.py` (CPU fallback MIP) | — | greedy heuristic |
| **Nemotron** (NIM) | — (teammate-owned) | — | `marquee/agents/llm.py`, `cue.py` | `NIM_BASE_URL` (default `http://localhost:11434/v1`), `NEMOTRON_MODEL` (`nemotron-3-nano:30b`) | **Nemotron 4B (`nemotron-mini:4b`) → deterministic template — all LOCAL, no cloud/Claude fallback** |
| **NeMo Retriever** | — | — | **Not integrated (PART 2 skipped)** | — | — |

## PART 1 — RAPIDS data layer

- **`marquee/data/gpu_compute.py`** is the single GPU/CPU decision point. On
  import it runs `cudf.pandas.install()` and sets `GPU_AVAILABLE` /
  `CUSPATIAL_AVAILABLE`. `toronto_open_data.py` imports it first (before any
  Pandas import, per the accelerator requirement).
- **`cudf.pandas` is a no-op today**: the ingestion path uses `csv.DictReader` +
  httpx JSON, not Pandas. It's installed so any future Pandas ingestion runs on
  GPU automatically, and a successful import is how we detect a working cuDF
  runtime. (The migration prompt's "add `cudf.pandas.install()` before
  `import pandas`" assumed Pandas-based ingestion that doesn't exist here.)
- **cuSpatial does the hot spatial join**: Pulse distance-tests every Open Data
  record against the business location. The three `_process_*` functions in
  `pulse.py` resolve coordinates (pass 1) then compute all distances in one
  batched `cuspatial.haversine_distance` call (pass 2) — `gpu_compute.haversine_distances`,
  which falls back to the pure-Python loop. cuSpatial returns km; we convert to
  metres to match the existing scalar `haversine`.
- **`cuspatial.point_in_polygon` is not wired**: neighbourhoods are assigned by
  static business config (no GeoJSON polygons are loaded), so there's no
  point-in-polygon target. `gpu_compute.point_in_polygon_assign` is a documented
  stub for when polygons are introduced.
- **cuML correlation regressor** (`signal_model.py`): trains a per-business
  `RandomForestRegressor` on the synthetic POS history. Features:
  `[event_type_encoded, attendance_tier, distance_m, mobility_score,
  neighbourhood_income, neighbourhood_age_median, hour_of_day, day_of_week]`;
  target `revenue_index`. Per-event-type lift is read out by contrasting
  event-on vs matched event-off predictions; confidence bands come from
  residual 10th/90th quantiles, surfaced as `revenue_lift_std_pct` so the
  existing forecast CI machinery is reused. **Additive**: `run_signal` tries
  this first and falls back to the original statistical `build_correlation_model`
  on any failure. Output JSON shape is identical either way.

## PART 2 — NeMo Retriever: **SKIPPED (no migration target)**

The codebase has **no RAG pipeline** — no ChromaDB/FAISS, no embeddings, no
vector store, no chunk corpus. `neighbourhood_profiles.py` is a static Python
dict consumed directly by Cue. There is nothing to migrate to NeMo Retriever
embeddings, so PART 2 was intentionally skipped (decision recorded with the
team). If a RAG layer is added later, embed via a NeMo Retriever embedding NIM
(OpenAI-compatible `/v1/embeddings`) with a local-embedder fallback; the
`nvidia_status.py` badge for NeMo Retriever already reports it inactive.

## PART 3 — cuOpt ops optimizer

- **`marquee/optimize/ops_optimizer.py`** formulates the per-business,
  per-event-window staffing + inventory decision as a small MIP and solves it
  with **cuOpt (native GPU) → PuLP/CBC → greedy**, all emitting the same solution
  object. (Path note: the prompt said `src/optimize/`; this repo is a `marquee/`
  package, so it lives at `marquee/optimize/` to match conventions.)
- **cuOpt runs via its NATIVE API, not a PuLP plugin.** `cuopt_solve` builds the
  MIP directly as a `cuopt.linear_programming.DataModel` (sparse CSR matrix +
  variable/row metadata) and calls `Solve` — which executes on the GPU. (The
  earlier `pulp.getSolver("CUOPT_CMD")` did NOT resolve to a real cuOpt backend:
  it silently fell through to CBC while still labelling the result `cuopt`. That
  claim-vs-reality gap is fixed — **only a genuine native cuOpt solve is ever
  labelled `solver=cuopt`**; CBC is labelled `pulp-cbc`, greedy is `greedy`.)
- **Tie-break penalty for determinism:** the capture-maximising objective is
  degenerate when a plan is inventory-/demand-bound (extra staff/stock leave the
  objective flat). A tiny `EPS_RESOURCE` penalty on labour-hours + inventory
  spend selects the MINIMAL-resource optimum, which (a) is the sensible ops
  recommendation and (b) makes the cuOpt and CBC solutions match exactly on the
  same inputs (sanity-checked: Parkdale 2+2 staff, identical prep, captured 1231,
  binding `labour_budget`+`inventory_budget` from both solvers). The penalty is
  never surfaced — `binding_constraints` and captured revenue are recomputed from
  the chosen plan by `_evaluate`.
- **Decision vars:** integer staff per shift block, integer prep per top-N SKU,
  integer hours extension. **Objective:** maximise captured revenue (bounded by
  Signal demand, staffing throughput, prepped stock). **Constraints:** labour-hour
  budget, inventory-spend budget, staff in `[min,max]`, prep ≤ supplier max,
  can't sell more than prepped.
- **Output** (computed LIVE in-memory and returned — NOT written to disk; see the
  "NVIDIA depth" section on why stale solution files were removed) matches the
  agreed shape: `staff_by_shift`, `prep_by_sku`, `hours_extension`,
  `expected_captured_revenue_index`, `binding_constraints`, plus `solver`/budgets.
  **Cue consumes this object; this module does not edit Cue.**
- **`binding_constraints`** reports *why* the plan is shaped as it is
  (e.g. `labour_budget` vs `inventory_budget` vs `demand`) — the demo's
  non-obvious insight. Verified: changing `--labour-budget` changes the optimal
  staffing (e.g. Parkdale 2+2 → 6+4).
- Run (through the NVIDIA venv so the cuOpt GPU path is used):
  `.venv-nvidia/bin/python -m marquee.optimize.ops_optimizer --business cafe_roncesvalles --labour-budget 28`.

## PART 4 — dashboard badges (partial, safe)

`marquee/nvidia_status.py` exposes `nvidia_badges()` / `status()` reporting each
component green/grey from the live `*_AVAILABLE` flags. The dashboard footer
strip itself was **not** added because `dashboard.html` has active uncommitted
teammate work — wire `nvidia_status` in from that side to avoid clobbering. No
Nemotron badge is emitted (teammate-owned layer).

## What runs where (UPDATED — wheels now installed in `.venv-nvidia`)

The NVIDIA wheels ARE installed in **`.venv-nvidia`** (cudf/cuml/cuopt 26.4 +
pulp/scikit-learn/numpy/pandas), so running the pipeline through that interpreter
exercises the **GPU paths** end-to-end: cuDF road-restriction aggregation, cuML
RandomForest correlation (`correlation_backend=cuml`), and the native cuOpt MIP
solve (`solver=cuopt`). cuSpatial is deliberately omitted, so the Pulse haversine
join runs on CPU by design. Run via `.venv-nvidia/bin/python …` (or activate the
venv) — under the **system `python3`** none of these wheels exist and every path
silently uses its CPU/stdlib fallback (still correct, just not GPU). The older
"nothing is installed, only fallbacks run" wording elsewhere in this file is
pre-install and superseded by this section.

## Redesign port plan

**Copy Directly**:
- `/design/css/homecrowd.css` and `/design/css/dashboard.css` into `static/css/theme.css` and `static/css/dashboard.css` (or combined).
- `/design/assets/homecrowd-logo.png` into `static/assets/`.
- `/design/index.html` into `static/index.html` (the landing page requires no live data wiring).
- The 14-Day Revenue Impact Calendar logic from `/design/js/calendar.js`, adapted into a clean `renderImpactCalendar(forecastData)` function inside `static/dashboard.html` without the mock `HOMECROWD` data object.

**Restyle-in-place**:
- Transform `static/dashboard.html` layout into the new tabbed layout from `/design/dashboard.html`.
- Wrap the existing map elements (`#map-wrap`, `#basemap`, `#deck-canvas`, `#biz-pulse`, `.map-hud`) inside the new `.pulse-stage` container.
- Update the forecast line chart and radar chart configurations in `static/dashboard.html`'s `<script>` to use the new Poppins font and pastel colors (mint, coral, periwinkle).
- Build the impact calendar using vanilla JS to dynamically create `.cal-cell` buttons based on live `signal` data, mirroring the styles in `dashboard.css`.

**Existing Element IDs and JS Hooks to Preserve**:
- **Global**: `#loading-overlay`, `#loading-sub`, `.biz-tab` and `data-biz` (for the business switcher).
- **Header**: `#hd-biz-name`, `#hd-event-name`, `#hd-window`.
- **Pulse Panel**: `#pulse-total`, `#pulse-opp`, `#pulse-disrupt`, `#pulse-sub`, `#map-wrap`, `#basemap`, `#deck-canvas`, `#biz-pulse`, `.map-hud`, `#hud-coords`, `#hud-biz-label`, `#event-ticker`.
- **Signal Panel**: `#fc-s1-key`, `#fc-s1-val`, `#fc-s1-sub`, `#fc-s2-val`, `#fc-s2-sub`, `#fc-s3-val`, `#fc-s3-sub`, `canvas#forecast-chart`, `canvas#radar-chart`, `#fc-insight`.
- **Cue Panel**: `#cue-sub`, `#phone-screen-hero`, `#phone-avatar`, `#phone-biz-name`, `#lang-badge`, `#ig-copy`, `#ig-tags`, `#char-fill`, `#char-txt`, `#gs-text`, `#gs-tags`, `#ops-brief-rows`, `#permit-card`, `#pc-body`, `#pc-rev`.

---

# Cue — detailed per-day operations plan (2026-05-30)

Cue no longer emits a single thin blob of advice ("increase staff, add
ingredients"). It now produces a **day-by-day operational playbook** across the
event window — one entry per day from **event date − 3 … event date + 1** — that
the dashboard exposes through a **day-switcher** (date pills under the Cue
summary; the event day is starred and selected by default).

### Larger Nemotron model + pull command

`nemotron-mini:4b` is too small for rich multi-day reasoning, so the **primary**
model is now a larger Nemotron, env-configurable, with the 4B kept as a fallback:

| Env var | Default | Role |
|---------|---------|------|
| `NEMOTRON_MODEL` | `nemotron-3-nano:30b` | **Primary** — 30B-class at Q4 (~24 GB), fits the GX10's 128 GB unified memory |
| `NEMOTRON_FALLBACK_MODEL` | `nemotron-mini:4b` | Fallback if the larger model isn't pulled / OOMs |
| `NIM_MAX_TOKENS` | `12288` | Headroom so a full multi-day plan isn't truncated mid-JSON |
| `NIM_TIMEOUT` | `300` | Larger model is slower per token |

`_generate` tries **primary → fallback → deterministic template**, and logs
which model actually served: `[Homecrowd][cue] model=<name> served …` (or
`model=template_fallback`). **Pull the model before the demo:**

```bash
ollama pull nemotron-3-nano:30b
```

(If that exact tag isn't available in your Ollama, point `NEMOTRON_MODEL` at
whatever larger Nemotron you have pulled; the fallback chain keeps the app
working regardless.)

### 30B latency & demo robustness (it's the model size, not a bug)

The 30B Cue generation genuinely takes **~60–85s per business** — that's the
model size, not a regression or a code change. PERF.md records the real number
(e.g. `nemotron 2073 tokens → 83723 ms`). Make the demo robust to it without
faking speed:

- **`keep_alive` keeps it resident.** `_call_nim` sends `keep_alive: "30m"`, and
  `main._warm_model` warms every model (incl. the 30B) at startup with a
  1-token request, so the 24 GB model is loaded and stays hot — you pay the cold
  ~24 GB load once, not per request. The FIRST call after launch (or after 30m
  idle) pays the cold load and is logged: `[Homecrowd][cue] model=<name> COLD
  LOAD (first call this session) …`.
- **Pre-warm the cache for live demos.** `/api/{pulse,signal,cue}` results are
  cached per business. Run `bash scripts/prewarm_demo.sh` after launch to
  generate the demo businesses once — then every demo click is served from cache
  with zero model latency. (We deliberately do NOT pre-generate panels in the
  startup hook — that saturates the single GPU during onboarding; see
  `main._prewarm_cache`. The script is the explicit pre-demo step instead.)
- **Speed vs depth — switch the model trivially.** `NEMOTRON_MODEL` is env-driven
  (set it in `scripts/run_app.sh` or the environment). A **mid-size Nemotron**
  (smaller than 30B) is dramatically faster with still-good plan quality — choose
  it for a snappy live demo, keep the 30B for maximum depth. The default is left
  at `nemotron-3-nano:30b` **unless the team decides** to change it; the switch
  is one env var and the fallback chain protects either choice.
- **Confirm the 30B is actually on GPU.** During a Cue generation, run
  `nvidia-smi` (or `ollama ps`) — GPU utilization should spike. If it's flat, the
  model spilled to CPU (usually memory pressure from other large models resident
  in Ollama), which explains extreme slowness. **Unload unused models before the
  demo**, e.g. `ollama stop <model>` for anything in `ollama list` you're not
  serving, so the 30B has the GPU to itself.

### `daily_plan` JSON shape (additive to `ops_brief`)

`/api/cue` → `ops_brief.daily_plan` is a list of day objects. Legacy
`ops_brief.staffing/inventory/hours_recommendation/permit_opportunity` are still
populated for backward compatibility; the day-switcher reads `daily_plan` and
falls back to the legacy single block when it's empty.

```json
{
  "date": "2026-08-02",
  "day_label": "2 days before — prep day",
  "focus": "Pre-stock and schedule for the Caribana surge",
  "is_event_day": false,
  "lift_pct": 0.0,
  "staffing": [
    {"shift": "11:00–16:00", "headcount": 3, "roles": "2 line cooks, 1 server", "why": "…"}
  ],
  "inventory": [
    {"item": "Carnitas (pork shoulder)", "quantity": "18 kg", "priority": "high", "why": "…"}
  ],
  "hours": {"recommendation": "Open 11:00, close 22:00", "change_from_normal": "+1h evening", "why": "…"},
  "prep_tasks": ["Marinate carnitas tonight", "Confirm tortilla delivery for Friday AM"],
  "alerts": ["Lakeshore Blvd closed Sat — reroute deliveries to Queen St, schedule before 9am"]
}
```

### Grounding + robustness

- The plan is **grounded in real upstream data**: Signal's per-day forecast lift
  / peak hours / customer-mix (`_build_signal_summary` now returns a
  `daily_forecast` breakdown) and Pulse's per-day named disruptions. Nemotron
  phrases/structures it; it does not invent events or fabricate figures.
- **`_deterministic_daily_plan`** computes a full per-day plan with the SAME
  shape (real shift times, numeric SKU quantities scaled by the day's lift,
  hours, prep tasks, disruption alerts). `run_cue` validates each model day with
  `_is_detailed_day` (must carry real times + numeric quantities, no echoed
  placeholders) and **backfills any missing/vague day** from the deterministic
  plan — so every day in the window always has a fully detailed entry and the
  panel never renders empty. Log: `[Homecrowd][cue] daily_plan days=N
  from_model=X backfilled=Y`.
- New per-day pydantic models live in `models.py`: `DayStaffing`,
  `DayInventory`, `DayHours`, `DayPlan` (and `OpsBrief.daily_plan`).
- Dashboard hooks added (preserve these): `#cue-day-switcher`, `#cue-day-focus`,
  `#cue-prep`, `#cue-day-alerts`, `#cue-plan-title`; JS `renderCueDays()` /
  `selectCueDay()`. The phone comparison, permit card, and priority dots are
  unchanged.

---

# NVIDIA depth — made real (2026-05-30)

This round closed the gap between "NVIDIA libraries are imported" and "NVIDIA
work actually runs in the live pipeline and emits measured numbers." Every
change keeps the CPU fallback working end-to-end, and runs on the GPU through
the **`.venv-nvidia`** interpreter (cudf/cuml/cuopt 26.4 are installed there).

> **Install-state update (2026-05-30):** an earlier draft of this section said
> this box "has **none** of the NVIDIA/ML wheels — not even numpy/pandas." That
> is no longer true: the wheels are installed in `.venv-nvidia` and the GPU paths
> run when the app uses that interpreter. The system `python3` is still
> wheel-less and uses CPU fallbacks — so always launch via `.venv-nvidia`.

## cuOpt is in the LIVE request path (not CLI-only)

- `marquee/agents/cue.py` `run_cue` now calls `_solve_ops_plan` →
  `ops_optimizer.optimize_for_business(...)` for the event window and
  `_apply_ops_plan` makes the solver solution the **source of truth** for the
  ops brief's staffing headcounts (`staff_by_shift`) and inventory quantities
  (`prep_by_sku`). The LLM only phrases/explains — it no longer invents the
  numbers. (The `/api/signal/event/...` deep-dive route already consumed the
  optimizer; Cue's main brief now does too.)
- Solver chain **cuOpt (native GPU) → PuLP/CBC → greedy** is intact and logged:
  `ops_optimizer.solve` emits `[Homecrowd][optimize] solver=… binding=…` and a
  `[Homecrowd][perf] ops_optimizer … path=…` row. Through `.venv-nvidia` →
  `solver=cuopt` (genuine native solve); if cuOpt errors → `pulp-cbc`; if CBC is
  unavailable → `greedy`. Identical output shape across all three, and the label
  always matches the solver that actually ran.
- **No stale solution files.** `optimize_for_business` computes live in-memory
  and writes nothing to disk (a stale `solutions/*.json` once falsely recorded
  `"solver":"cuopt"`). The `marquee/optimize/solutions/` directory was deleted.
- `binding_constraints` is surfaced in the Cue JSON
  (`ops_brief.optimizer_solver`, `ops_brief.binding_constraints`,
  `ops_brief.expected_captured_revenue`) and as an insight line
  ("you're labour-constrained, not demand-constrained") — the demo's non-obvious
  point. New `OpsBrief` fields are additive; the dashboard renders unchanged.

## Congestion model (PART 2) — replaces random scatter

`pulse._build_street_congestion` is now a **computed distance-decay / gravity
model**, not `random()` scatter. Formula (also in the code docstring):

    congestion(p) = [ Σ_e A_e·exp(−d(p,venue_e)²/2σ_e²)
                      + Σ_s B·activity_s·exp(−d(p,station_s)²/2σ_s²) ]
                    · [ 1 + Σ_c K·exp(−d(p,closure_c)²/2σ_c²) ]

- First bracket — crowd density (superposed gravity wells):
  - `Σ_e`: each event venue radiates a Gaussian bump (amplitude `A_e` from
    attendance tier + opportunity score; spread `σ_e = bubble_radius/2`).
    Overlapping events **superpose** (sum) → emergent shared hotspots.
  - `Σ_s`: **LIVE Bike Share Toronto** (GBFS). Each station within the business
    radius adds a smaller bump scaled by its real `activity` proxy (`B=30`,
    `σ_s=200 m`). `activity = 1 − bikes_available/capacity` (0..1) from GBFS
    `station_status` — a near-empty station means bikes are being taken = live
    rider/pedestrian density. `B` sits below event amplitudes so a busy station
    enriches without overpowering a major event (dense clusters can still
    saturate — real downtown congestion).
- Second bracket: **live road closures** (real Open Data coordinates) each add a
  localized bump (`K=0.45`, `σ_c=220 m`) because a closure redistributes flow —
  closures are a first-class signal, not a constant.
- Sampling is a **deterministic** polar grid (rings × spokes) around each venue
  AND around the busiest live bike stations (activity ≥ 0.35, top-40 capped) —
  no randomness, fully reproducible. Event-venue points keep their home
  `event_id` (per-event heatmap switcher); bike-driven points are tagged
  `event_id="bikeshare"` so the switcher can isolate the live-bike layer.
  Lake-Ontario mask retained. Output shape unchanged. **Bike Share is optional**
  — feed down → model is exactly its prior event+closure form (no crash).

### Live data sources (honesty)
Three genuinely-LIVE public feeds back the map, all `[Homecrowd][data]`-logged:
1. **Road restrictions** — `secure.toronto.ca` direct JSON (`live_direct`).
2. **Bike Share Toronto** — GBFS auto-discovery (`gbfs.json` → `station_information`
   + `station_status`) via `fetch_bike_share_stations()` in `toronto_open_data.py`.
   Logs `bike_share source=gbfs_live stations=N`, or `source=unavailable reason=…`
   on failure (returns `[]`; never fabricates stations). Verified live on this box:
   ~1000 stations, ~220 within a 2.5 km radius.
3. Festivals/film: live where the `c3api` endpoint is reachable, else seeded
   (loudly logged). TTC is intentionally NOT wired (historical, out of scope).

### Mobility score now uses live Bike Share
`pulse._mobility_score(event_type, tier, distance_m, bubble_radius_m,
bike_activity=0.0)` blends two real signals, 0–10:

    mobility = 0.70·event_component + 0.30·(bike_activity·10)

- `event_component` = tier base × type penalty × distance decay (as before;
  film/road/construction ×0.4 since they suppress foot traffic).
- `bike_activity` (0..1) = distance-weighted strongest live Bike Share station
  within ~400 m (`_bike_activity_near`). Higher nearby live ridership → higher
  mobility. No feed → `bike_activity=0` → identical to the prior event-only score.

## GPU paths are primary + a startup self-check (PART 3)

- **cuSpatial** (`gpu_compute.haversine_distances`): batched
  `cuspatial.haversine_distance` is the active path when `CUSPATIAL_AVAILABLE`;
  the per-record CPU loop is the fallback. Both timed `[Homecrowd][perf] haversine`.
- **cuML** (`signal.run_signal`): tries `build_correlation_model_ml` FIRST and
  only falls back to the statistical model on a genuine failure; logs
  `[Homecrowd][signal] correlation_backend=cuml|sklearn|statistical` and a
  `[Homecrowd][perf] signal_correlation … path=<backend>` row.
- **cuOpt**: the MIP is solved on the GPU via the **native
  `cuopt.linear_programming` API** (`cuopt_solve` — DataModel + `Solve`), not a
  PuLP plugin. Falls back to PuLP/CBC (`pulp_solve`), then greedy.
- **cuDF now does one real job** (option (a), the honest choice):
  `gpu_compute.aggregate_road_restrictions` loads the ~2,600 road-restriction
  records into a (cuDF-backed) DataFrame and does the per-road filtering +
  aggregation there when the runtime is present; pure-Python `Counter`
  otherwise (this box ships no Pandas). Wired into `run_pulse`; logged
  `[Homecrowd][data] road_restrictions …` and `[Homecrowd][perf] road_agg …`.
- **Self-check at startup** (`gpu_compute.log_nvidia_selfcheck`, called from
  `main._schedule_warmup`): one honest line
  `[Homecrowd][nvidia] cudf=… cuspatial=… cuml=… cuopt=… nemotron=…` so the team
  instantly sees which paths are live.

## Performance instrumentation (PART 4)

- `marquee/perf.py` is the uniform timer: `perf.timed(op, n, path)` context
  manager (and `perf.record(...)`). Every completed op logs
  `[Homecrowd][perf] <op> n=<count> ms=<elapsed> path=<gpu|cpu|backend>` and
  rewrites **`PERF.md`** (latest measurement per op) at the repo root.
- Instrumented heavy ops: `haversine` (Pulse spatial join), `signal_correlation`
  (cuml|sklearn|statistical), `ops_optimizer` (cuopt|pulp-cbc|greedy),
  `congestion_model` (n = points), `nemotron` (n = tokens, path = model). Only
  **measured** numbers are ever logged/written — never fabricated. For a
  GPU-vs-CPU speedup, run the same op once without and once with the wheels and
  compare the `ms` for the matching `op`.

## Install / verify flow (PART 5 — human-run on the GX10)

1. `bash scripts/install_nvidia_gx10.sh` — venv (`--system-site-packages`) +
   `requirements-nvidia.txt` (cudf/cuml/cuopt 26.4 + pulp) from
   `pypi.nvidia.com`; documents the cuSpatial-vs-cuOpt 25.04/25.5 conflict
   (cuSpatial omitted in the cuOpt-priority env) and the conda/NGC-container
   alternative if CUDA-13 wheels fail; pulls the larger Nemotron via `ollama`.
2. `python scripts/verify_nvidia.py` — PASS/FAIL per component + ONE real GPU
   call each (haversine batch, cuML fit, live cuOpt solve, cuDF aggregation) and
   prints whether it executed on GPU.
3. Confirm the startup `[Homecrowd][nvidia]` line shows the expected paths green,
   then read GPU timings from `PERF.md` / `[Homecrowd][perf]` logs.

> **Claude does not run the install/verify** — the multi-GB wheel install is a
> human task on the GX10. The scripts are written; the human runs them.

---

# Owner console (2026-05-30) — interactive Cue

Cue is no longer read-only. The dashboard's Cue tab now hosts an **owner console**
with a strict three-way data-ownership model:

- **Scraped (no owner input):** business category/permit activity/events come from
  the Pulse pipeline + Toronto Open Data, provenance-tagged as before.
- **Owner-entered private data (the AI never invents it):** employees, shifts,
  inventory — persisted per-business via `marquee/data/owner_store.py` to
  `marquee/data/businesses/<id>/{employees,shifts,inventory}.json` (a subdir, so
  `business_store.list_profiles()` — top-level `*.json` only — is unaffected).
- **AI-suggested, owner-confirmed:** cuOpt staffing skeleton, Nemotron shopping
  list, Nemotron permit reasoning. Every AI panel is visibly labelled.

**New models** (`marquee/models.py`): `Employee`, `Shift`, `InventoryRecord`;
`ScoutProfile.category_confident`; `ScoutOnboardRequest.address`.

**New / changed endpoints** (`marquee/api/routes.py`, all additive):
`GET /api/businesses`, `PATCH /api/business/{id}` (category override),
`GET/POST/PUT/DELETE /api/employees`, `GET/POST/PUT/DELETE /api/shifts`,
`GET /api/shifts/skeleton` (cuOpt recommended slots),
`GET/POST/PUT/DELETE /api/inventory`, `GET /api/inventory/shopping-list`
(Nemotron + deterministic fallback), `GET /api/permits` (Nemotron-reasoned
allowlisted permits + scraped nearby activity), and `GET /api/cue?event_id=…`
(event selector — **omitting `event_id` reproduces the old behaviour exactly**).

**cuOpt now takes real owner constraints:** when the owner has a roster,
`_owner_optimizer_constraints` in `cue.py` derives `labour_budget_hours` /
`max_staff` (headcount) / `inventory_budget` and passes them through
`optimize_for_business` (which gained `min_staff`/`max_staff` overrides). Nemotron
is given the roster/inventory as grounding via `_inject_owner_context`.

**Permit reasoning** (`cue.reason_permits_for_event`): URLs are validated against
`PERMIT_URL_ALLOWLIST` — the model can never invent a destination; deterministic
fallback per category on model failure. New scraped fetchers
`fetch_building_permits` / `fetch_sidewalk_cafe` in `toronto_open_data.py` back
the context-only "Nearby Permit Activity" card.

**Onboarding** extends the existing **Scout** flow (name + optional address →
geocode-anchored scrape → persist → pipeline), not a separate
`business_profile.json`. Frontend lives in `static/dashboard.html` (owner-console
script block + `#owner-console` markup), matching the live pastel/Poppins theme.
