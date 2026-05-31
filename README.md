# HomeCrowd — Marquee

**Event-driven economic intelligence for Toronto small businesses, running fully
local on the NVIDIA DGX Spark / ASUS GX10 (GB10 Grace Blackwell).**

When a festival, match, or road closure hits a neighbourhood, HomeCrowd tells a
small-business owner *exactly* how it will move their revenue and *what to do
about it* — staffing, prep, hours, marketing — with the staffing/inventory plan
solved as a real optimization problem on the GPU. No cloud, no API keys for the
core demo: every model runs on-device via local Nemotron.

- **Challenge / track:** Economic Systems (human + economic impact for SF/Toronto residents — small-business resilience)
- **Live demo:** `http://localhost:8000` (see Quick start)

---

## The core loop

A four-agent pipeline, each step grounded in the one before it:

1. **Pulse** — ingests Toronto Open Data (festivals, film permits, road
   restrictions), geocodes + scores every event against the business location,
   and produces per-event congestion/foot-traffic signals.
2. **Signal** — learns per-business **event → revenue** correlations from POS
   history (cuML RandomForest on GPU) and emits a 7/14-day hourly forecast with
   confidence bands, a "business DNA" radar, and per-event impact summaries.
3. **cuOpt optimizer** — formulates staffing + inventory + hours as a
   mixed-integer program and **solves it on the GPU (NVIDIA cuOpt)**, reporting
   the *binding constraint* — the lever actually limiting the owner's capture.
4. **Cue** — turns all of the above into a culturally-aware, day-by-day ops brief
   + marketing via local **Nemotron**, with a deterministic fallback so it never
   renders empty.

Plus **Scout**: type any Toronto business name → it scrapes the web (no paid API)
to build a profile and runs the whole pipeline on it live.

---

## Quick start

The app is accelerated with the NVIDIA stack (cuDF / cuML / cuOpt) installed in
the **`.venv-nvidia`** virtualenv. It MUST be launched through that interpreter,
or every GPU path silently falls back to CPU. One supported launch command:

```bash
bash scripts/run_app.sh            # serves on http://localhost:8000
bash scripts/run_app.sh --reload   # dev mode (extra uvicorn args pass through)
```

> ⚠️ Do NOT run a bare `uvicorn marquee.main:app` — system Python has none of the
> GPU wheels, so the demo runs entirely on CPU fallbacks. On startup the app
> prints `[Homecrowd][nvidia] GPU paths live …`; if you instead see
> `[Homecrowd][WARNING] GPU LIBRARIES NOT FOUND` you launched the wrong way.

**Confirm it's GPU-live** (one URL):
```bash
curl localhost:8000/api/health      # interpreter.gpu_core_live == true
curl localhost:8000/api/nvidia      # per-component green/grey badges
```

**Pre-warm before a live demo** (the 30B Cue model is ~60–85s cold per business;
results cache, so warm once and every click is instant):
```bash
bash scripts/prewarm_demo.sh        # after the server is up
```

### Demo script (the "money shot")
1. Open `http://localhost:8000` → green **GB10** badges in the nav confirm GPU-live.
2. Click an event card → **"3D impact →"** → the deep-dive page (3D scene of the
   event's draw radius + crowd→door foot-traffic).
3. In the **cuOpt action plan**, drag the **Labour** and **Inventory** budget
   sliders → the MIP **re-solves on the GPU live**, and the *binding constraint*
   shows which dollar actually matters (e.g. "you're inventory-bound — adding
   staff won't help").
4. Or hit **Scout**: type any Toronto business → full live analysis.

---

## GPU install (GX10 only, human-run)

```bash
bash scripts/install_nvidia_gx10.sh                 # builds .venv-nvidia + RAPIDS/cuOpt wheels
.venv-nvidia/bin/python scripts/verify_nvidia.py    # PASS/FAIL per component
```

---

## Tech stack & architecture

**Stack:** FastAPI · local **Nemotron** via Ollama (OpenAI-compatible) ·
**RAPIDS cuDF / cuML** · **NVIDIA cuOpt** · PuLP/CBC + greedy fallbacks ·
vanilla-JS dashboard with **deck.gl + MapLibre** 3D · Chart.js ·
Prime Intellect **Verifiers** agent-eval harness.

```
                         Toronto Open Data            web (OSM / sites)
                       (festivals, film,                    │
                        road restrictions)                  ▼
                                │                      ┌───────────┐
                                ▼                      │   Scout   │  scrape any
                          ┌───────────┐                │ (Nemotron)│  business → profile
                          │   Pulse   │ geocode+score  └─────┬─────┘
                          │ cuSpatial*│◄─────────────────────┘
                          └─────┬─────┘
              events + congestion │ (per-event)
                                ▼
        synthetic POS ─────► ┌───────────┐  cuML RandomForest (GPU)
        (pos_generator)      │  Signal   │  → 7/14-day forecast + CIs
                             └─────┬─────┘  → DNA radar + event summaries
                                   │ forecast (demand)
                     ┌─────────────┼──────────────┐
                     ▼                              ▼
              ┌───────────┐                   ┌───────────┐
              │  cuOpt    │ staffing+inventory│    Cue    │ ops brief + marketing
              │  MIP (GPU)│ MIP + binding     │ (Nemotron)│ (deterministic fallback)
              └─────┬─────┘ constraint        └─────┬─────┘
                    └───────────────┬───────────────┘
                                    ▼
              FastAPI  /api/{pulse,signal,signal/event,optimize,cue,onboard-scout,
                              health,nvidia,verify}
                                    │
                                    ▼
              Dashboard (deck.gl/MapLibre 3D) · /event deep-dive · live cuOpt sliders
              · GB10 acceleration badges · Verifiers "agents %" badge

   * cuSpatial currently on CPU-haversine fallback (see Known limitations).
```

**Where the NVIDIA stack actually runs** (verify with `/api/nvidia`):

| Component | Used in | GPU path | Fallback |
|-----------|---------|----------|----------|
| cuDF | road-restriction aggregation | ✅ | pandas / stdlib csv |
| cuML | Signal correlation (RandomForest) | ✅ | scikit-learn → statistical |
| cuOpt | staffing/inventory MIP (`marquee/optimize`) | ✅ | PuLP/CBC → greedy |
| cuSpatial | Pulse haversine join | ⚪ (not installed) | pure-Python haversine |
| Nemotron (NIM) | Cue, Signal/Pulse insight, Scout | ✅ local | Claude (only if key set) |

---

## Reproduce the demo

**No API keys are required** for the core Pulse/Signal/Cue/cuOpt/Scout demo —
everything runs on local Nemotron + local data. Two *optional* keys only improve
the map basemap and (legacy) Google onboarding.

**Prerequisites:** Ollama running locally with the models pulled
(`ollama pull nemotron-mini:4b` and, for the rich Cue plan,
`ollama pull nemotron-3-nano:30b`). The GPU paths need `.venv-nvidia`
(`scripts/install_nvidia_gx10.sh`); without it the app still runs on CPU
fallbacks and is fully functional, just not GPU-accelerated.

```bash
ollama pull nemotron-mini:4b
ollama pull nemotron-3-nano:30b
bash scripts/run_app.sh
# open http://localhost:8000
```

---

## Datasets & synthetic data (provenance)

- **Toronto Open Data** (real):
  - *Road restrictions* — fetched **live** from
    `secure.toronto.ca/opendata/cart/road_restrictions/v3` (~1,900+ records:
    lat/lng, road, severity, time window).
  - *Festivals & events* and *Film permits* — the CKAN datastore for these is
    inactive, so they are **seeded with real Toronto event data** (actual event
    names, venues, coordinates from the Toronto Open Data historical archive),
    **date-shifted into the current demo window**. Authentic content, guaranteed
    to populate. See `marquee/data/toronto_open_data.py` and `CLAUDE.md`.
- **Synthetic POS history** (clearly synthetic): generated per business by
  `marquee/data/pos_generator.py` from a config (avg order value, hourly peak
  curve, day-of-week + seasonal factors, and event-lift multipliers). This is
  what Signal's correlation model trains on. **It is simulated, not real sales
  data** — the model demonstrates the methodology; plugging in a real POS export
  (Square/Toast) is a one-file swap. (See Known limitations.)
- **Scout business profiles** (real, scraped live): OpenStreetMap **Nominatim**
  (geocode/address/neighbourhood), DuckDuckGo HTML (website discovery), the
  business's own site via httpx + BeautifulSoup, and local Nemotron to structure
  it. Cached to `marquee/data/businesses/<slug>.json`.
- **Neighbourhood profiles**: a small static dict (income/age/density) used by
  Cue for culturally-aware copy.

---

## Agent evaluation (Verifiers)

`marquee/verify/` scores the live agents with Prime Intellect **Verifiers**-style
rubrics — forecast invariants (confidence-band ordering, lift direction vs.
learned correlations) and narrative grounding (no fabricated events/figures, plus
a Nemotron-as-judge groundedness score). Run it:

```bash
.venv-nvidia/bin/python -m marquee.verify          # human-readable
curl localhost:8000/api/verify                     # JSON pass-rate (cached)
```

---

## Known limitations & next steps

**Limitations**
- **Forecast trains on synthetic POS, not real sales.** The cuOpt optimization is
  real math over *simulated* demand. This is a methodology demo; real ground
  truth requires a POS integration.
- **cuSpatial runs on CPU fallback** — RAPIDS 26.04 (cuDF/cuML/cuOpt installed
  here) has no published `cuspatial-cu12` wheel yet, and mixing 25.x would risk
  an ABI conflict. Pulse's haversine join uses the pure-Python path; it's correct,
  just not GPU-accelerated.
- **Cue cold-generation latency** (~60–85s on the 30B model) — mitigated by
  prewarm + caching; first-ever click per business is slow.
- **Single GPU contention** — running two large model jobs at once slows both;
  the heavy agent-eval suite is deliberately kept off the request path.

**Next steps**
- Real POS integration (Square/Toast export) to replace synthetic history.
- Stream the onboarding response (Pulse+Signal at ~10s, Cue fills in) so it feels
  instant.
- Install cuSpatial once a 26.x `-cu12` wheel ships for aarch64.
- NeMo Retriever RAG over neighbourhood/business knowledge (currently a static
  dict; no vector store yet).

---