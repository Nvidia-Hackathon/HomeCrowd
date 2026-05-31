# Marquee Agents: Deep Audit

This document is a precise, honest account of how output numbers are calculated, which NVIDIA technology touches the path today, and the Toronto Open Data lineage for the Pulse, Signal, and Cue agents.

---

## 1. Pulse Agent (`marquee/agents/pulse.py`)

### A. Calculation Math
- **Haversine Distance (`distance_m`)**: Computes great-circle distance between the business and event locations.
- **Attendance Tier**: Estimated from keywords in the event name (XS to XL, e.g., XL for "caribana", XS for "walk").
- **Opportunity Score (0-10)**: Calculated from a base tier score, multiplied by an event-type modifier, and decayed linearly by distance based on a hardcoded `bubble_radius_m` per event type.
- **Mobility Score (0-10)**: A proxy for street-level pedestrian pressure. Similar to opportunity score but penalized (multiplied by 0.4) for road closures and film permits.
- **Heatmap Congestion Points**: Synthetically generated points scattered uniformly within a radius of the event. The `weight` (0-100) is determined by the event's attendance tier, boosted by its opportunity score, or penalized for disruptions. A coarse Lake Ontario check prevents points from landing in the water.

### B. NVIDIA Technology
- **cuSpatial**: The `haversine_distances` function in `gpu_compute.py` targets `cuspatial.haversine_distance` for batched GPU execution.
  - **Active Path Today**: `cuspatial` is not installed, so it gracefully falls back to a pure-Python CPU haversine loop.
- **cuDF**: Detects `cudf.pandas` on import, but ingestion uses standard Python `csv` and `json`, making cuDF a no-op even if present.
- **Nemotron LLM**: Live inference via Ollama (`nemotron-mini:4b`) handles mini insights on the `/api/pulse` route.

### C. Toronto Open Data Lineage
- **Road Restrictions**: **LIVE**. Fetched directly from the working endpoint `https://secure.toronto.ca/opendata/cart/road_restrictions/v3?format=json`, bypassing the broken CKAN datastore.
- **Festivals & Events**: **SEEDED**. The CKAN datastore returns "Access Denied", so the agent falls back to 18 real historical Toronto events with dates shifted to the current demo window.
- **Film Permits**: **SEEDED**. The CKAN package is broken, falling back to 3 hardcoded historical film permits date-shifted to the demo window.

---

## 2. Signal Agent (`marquee/agents/signal.py` & `signal_model.py`)

### A. Calculation Math
- **Synthetic POS Data**: 12 months of deterministic revenue records are generated using a cosine seasonal curve, day-of-week factors, and a Gaussian mixture model for hourly weights, injected with hardcoded `HISTORICAL_EVENTS` lifts.
- **Event Lift % (Correlation Model)**: Compares the normalized revenue index during an event against a matched control group (same hour, same day-of-week, +/- 2 months). `Lift = (event_norm / ctrl_norm) - 1.0`.
- **Confidence**: `1.0 / (1.0 + CV)` where CV is the Coefficient of Variation (standard deviation / absolute mean lift).
- **Hourly Forecast**: Projects the `base_revenue` forward and applies `net_lift = base_revenue * (1.0 + (lift_pct * distance_attenuation_scale * peak_hour_boost))`. 
- **Confidence Bands (80/90%)**: Calculated by combining baseline historical variance and lift uncertainty.
- **DNA Radar Scores**: Maps percentage lifts directly to a 0-100 scale. The "Seasonal Variance" axis is the coefficient of variation of non-event monthly revenues scaled by 650.

### B. NVIDIA Technology
- **cuML (RandomForestRegressor)**: Part 1 of the NVIDIA migration intends to learn correlation lifts via `cuml.ensemble.RandomForestRegressor` on GPU.
  - **Active Path Today**: `cuml` and `scikit-learn` are not installed. The ML backend raises an exception and the agent defaults to the hand-rolled statistical fallback (CPU).

### C. Toronto Open Data Lineage
- **Forecast Events**: Does **NOT** consume Pulse's live/seeded events in the primary path. It uses a hardcoded `DEMO_UPCOMING_EVENTS` fixture.
- **POS Data**: Entirely synthetic and driven by hardcoded configurations in `pos_generator.py`. No external open data feeds the Signal agent.

---

## 3. Cue Agent (`marquee/agents/cue.py` & `optimize/ops_optimizer.py`)

### A. Calculation Math
- **LLM Synthesis**: Cue builds a prompt incorporating Signal's forecast lifts and Pulse's disruptions to generate an operations plan and marketing copy matching the language/tone of the neighbourhood.
- **Ops Brief Fallback**: If the LLM fails, a deterministic plan allocates headcount based on attendance tier (e.g. `XS=1`, `XL=4`) and greedily allocates a fixed set of top SKUs.
- **MIP Ops Optimizer (Standalone)**: A separate module (`ops_optimizer.py`) formulates a Mixed-Integer Program to maximize captured revenue bound by staff throughput and an inventory budget.
  - *Note*: Cue does **NOT** read the output of `ops_optimizer.py` during a request. It relies entirely on the LLM or the deterministic fallback.

### B. NVIDIA Technology
- **Nemotron (NIM)**: Live Ollama LLM (`nemotron-mini:4b`) handles prompt synthesis. If Ollama fails, it defaults to the deterministic template. The "Claude fallback" is unreachable code.
- **cuOpt**: The standalone `ops_optimizer.py` script attempts to use the NVIDIA cuOpt backend for PuLP.
  - **Active Path Today**: `cuOpt` and `PuLP` are not installed. The optimizer defaults to a pure-Python greedy heuristic.

### C. Toronto Open Data Lineage
- **Marketing Register**: Uses hardcoded 2021 Census profiles (e.g., Portuguese in Roncesvalles) mapped in `neighbourhood_profiles.py`, rather than a live fetch.
- **Events**: Driven by the `DEMO_EVENTS` fixture, alongside the list of disruptions passed in from the `/api/cue` route's inline Pulse run (which contains live road closures + seeded film permits).
