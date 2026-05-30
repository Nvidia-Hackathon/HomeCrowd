# MARQUEE
### Product Requirements Document
**NVIDIA Spark Hack Toronto 2026 | Track: Economic Systems**

> *"Toronto runs on 8,000 events a year. Chains have analytics teams for them. Marquee is that team in a box for the 100,000 small businesses that don't."*

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [Product Overview](#3-product-overview)
4. [Agent Specifications](#4-agent-specifications)
   - 4.1 [Pulse — Event Intelligence Layer](#41-agent-1-pulse--event-intelligence-layer)
   - 4.2 [Pulse Visual — Live 3D Congestion Map](#42-pulse-visual--live-3d-congestion-heatmap-feature)
   - 4.3 [Signal — Correlation & Forecast Engine](#43-agent-2-signal--correlation--forecast-engine)
   - 4.4 [Signal Visual 1 — Revenue Forecast Timeline](#44-signal-visual-1--revenue-forecast-timeline)
   - 4.5 [Signal Visual 2 — Business DNA Radar Chart](#45-signal-visual-2--business-dna-radar-chart)
   - 4.6 [Signal Visual 3 — 14-Day Revenue Impact Calendar](#46-signal-visual-3--14-day-revenue-impact-calendar)
   - 4.7 [Cue — Nemotron Output Layer](#47-agent-3-cue--nemotron-output-layer)
   - 4.8 [Cue Visual — Live Marketing Asset Phone Mockup](#48-cue-visual--live-marketing-asset-phone-mockup)
5. [System Architecture](#5-system-architecture)
6. [Judging Rubric Alignment](#6-judging-rubric-alignment)
7. [Demo Script](#7-demo-script-10-minutes)
8. [Weekend Build Plan](#8-weekend-build-plan)
9. [Open Data Sources](#9-open-data-sources)

---

## 1. Executive Summary

### The Problem

Every event in Toronto — a World Cup match, a Leafs game, Caribana, Pride, TIFF, a road closure — creates a **200 to 1,500-metre demand bubble**. Small businesses inside it almost never capitalize on it. They don't know it's coming, can't forecast their specific business's response to it, can't staff or stock for it, and don't have the marketing capacity to reach attendees.

### The Gap

Big chains have analytics teams that solve this. The corner cafe on Roncesvalles does not.

### What Marquee Does

Marquee is a **local-first multi-agent operating system** that runs entirely on the NVIDIA DGX Spark (ASUS GX10). It ingests Toronto Open Data CSVs, cross-references with synthetic POS history, and produces a rolling 14-day forward operations brief — specific to each business, running on-device, with **zero data leaving the building**.

| Field | Detail |
|---|---|
| **Product Name** | Marquee |
| **Hackathon Track** | Economic Systems |
| **Hardware** | NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 Grace Blackwell) |
| **Core Model** | NVIDIA Nemotron (local inference via NIM) |
| **Data Source** | City of Toronto Open Data Portal (CSV) |
| **Target User** | Small business owners within Toronto BIA boundaries |
| **Bounty Target** | Best Use of NVIDIA Nemotron (RTX 5080) |

---

## 2. Problem Statement

### 2.1 The Opportunity Gap

Toronto hosts approximately **8,000 permitted events per year** — festivals, sports events, film shoots, parades, road races, and cultural celebrations. Each creates a temporary, localized spike in foot traffic and consumer spending within a defined radius.

- **World Cup match at BMO Field**: 30,000+ attendees, demand bubble extends to King St W corridor
- **Caribana parade**: 1M+ attendees along the Lakeshore, affects Parkdale and Liberty Village
- **TIFF screenings**: 500,000+ attendees concentrated in the Entertainment District
- **Film permit shoots**: block streets for 8–12 hours, suppress or redirect foot traffic with zero public notice

Large chain retailers have dedicated analytics teams monitoring these events. They adjust staffing, inventory, and marketing hours before the event begins. **The independent cafe finds out it happened by looking at their POS data the next morning.**

### 2.2 Why Local-First Compute Changes Everything

The most valuable data a small business has is its POS history. It contains revenue patterns, customer mix signals, peak hours, and product preferences. This data is sensitive and **legally cannot be uploaded to a third-party cloud service** without significant compliance overhead.

> **The NVIDIA DGX Spark with its 128GB unified memory changes this equation entirely. Marquee holds a full year of POS history, the entire Toronto Open Data corpus, and runs multi-agent inference — all on-device. No data leaves the building. No cloud subscription. No compliance risk.**

---

## 3. Product Overview

### 3.1 The Three-Agent Pipeline

Marquee is built as **three tightly integrated layers** — not a collection of features, but a complete intelligence loop:

```
PULSE  →  sees the city
SIGNAL →  learns the business  
CUE    →  acts on the insight
```

| Agent | Name | Role | Visuals |
|---|---|---|---|
| Agent 1 | **Pulse** | Event Intelligence Layer | Live 3D Congestion Heatmap |
| Agent 2 | **Signal** | Correlation & Forecast Engine | Revenue Timeline + DNA Radar + Impact Calendar |
| Agent 3 | **Cue** | Nemotron Marketing & Ops Output Layer | Live Phone Mockup |

### 3.2 What Makes This a System, Not a Wrapper

The judging criteria specifically reward **systems engineering**. Marquee is not a prompt sent to an LLM. It is:

- A **data ingestion pipeline** processing 9 real Toronto Open Data CSV sources
- A **RAG architecture** with local vector embeddings queried at inference time
- A **per-business correlation model** that learns revenue response by event type
- A **local Nemotron inference layer** generating culturally-aware outputs
- A **real-time 3D visualization layer** rendering predicted street congestion on a live Toronto map
- A **forecast timeline + DNA radar + impact calendar** making Signal's intelligence tangible and interactive
- A **phone mockup layer** rendering Cue's marketing output exactly as it appears to a real customer

---

## 4. Agent Specifications

---

### 4.1 Agent 1: Pulse — Event Intelligence Layer

> **Core Job:** Build and maintain a rolling 14-day forward calendar of every event, closure, and construction zone within a configurable radius of the business. Output a structured event object with demand bubble geometry, mobility pressure score, and disruption flags.

#### Data Sources

| Dataset | How Pulse Uses It |
|---|---|
| **Festivals & Events** | Primary feed. Establishes what events are coming, where, and at what scale. |
| **Film Permits** | Catches micro-events the festivals feed misses — filming closures block streets with zero public warning. |
| **Road Restrictions** | Ground-truth for any closure. Confirms events AND flags anti-events (delivery trucks can't reach you). |
| **Bike Share Ridership** | Mobility proxy. Station-level flow data signals neighbourhood pedestrian activity before and during events. |
| **TTC Delay Data** | Transit disruption signal. When subway breaks near the business address, demand redistributes. |

#### Key Technical Outputs

- **Dynamic demand bubble radius** — not hardcoded. Film permit: 200m. Caribana: 1,500m. Radius is calculated from event type and predicted attendance tier.
- **Mobility pressure score** — cross-references Bike Share station volume + TTC delay data to quantify physical movement toward the business location. Scored 0–10.
- **Dual signal flag** — every event is classified as OPPORTUNITY, DISRUPTION, or both. A road closure during a festival = opportunity on one side, disruption on the other. Most systems model upside only.
- **Structured JSON output per event:**

```json
{
  "event_name": "FIFA World Cup – Portugal vs Morocco",
  "type": "major_sporting",
  "date": "2026-06-10",
  "venue": "BMO Field",
  "distance_m": 1100,
  "attendance_tier": "XL",
  "bubble_radius_m": 1200,
  "mobility_score": 8.7,
  "disruption_flag": true,
  "disruption_reason": "King St W closure 4PM–midnight",
  "opportunity_score": 9.2
}
```

---

### 4.2 Pulse Visual — Live 3D Congestion Heatmap Feature

> **What it is:** A live 3D map of Toronto rendered in the Marquee dashboard that visualizes **predicted street-level congestion and foot traffic density** for each upcoming event. Small businesses can see exactly where people will be flowing, where streets will be crowded, and where the demand pressure is highest — before it happens.

#### Why This Feature Exists

A text-based ops brief tells a business owner *that* an event is coming. The 3D congestion map tells them *where the crowd flows*, *which streets fill up*, and *which corner of their neighbourhood becomes a choke point*. It makes the invisible visible.

A cafe owner on Roncesvalles can look at the map, see the crowd flowing east from BMO Field along King St W, and understand immediately: **people will be walking right past my door**.

#### Data Sources for the Map

| Dataset | How It Feeds the Map |
|---|---|
| **Festivals & Events** | Event location and footprint polygon — defines where the crowd originates |
| **Road Restrictions** | Street-level closure data — shows blocked routes and redirected flow corridors |
| **Bike Share Station Status** | Real station activity — proxy for pedestrian density at street intersections |
| **TTC GTFS-RT / Delay Data** | Transit load and disruption — shows where crowds pile up due to service changes |
| **Neighbourhoods GeoJSON** | 140 official Toronto polygon boundaries — the geographic base layer of the map |
| **Traffic Volumes** | Historical street-level traffic counts — baseline layer under the event-driven congestion model |

#### Technical Implementation

**Rendering Stack:**
- **Deck.gl** (built on WebGL) — industry-standard for large-scale geospatial visualization
- **Three.js** — 3D extrusion layer for building heights and terrain depth
- **MapLibre GL** — base map tile rendering (Toronto street network)
- **React + Tailwind** — dashboard shell and UI controls

**Congestion Model:**
The congestion layer is not raw data — it is a **predicted congestion surface** computed by Pulse:

1. Load event footprint + road restriction polygons from CSVs
2. Compute expected crowd dispersion using a distance-decay model radiating from the event venue
3. Cross-reference with Bike Share station density and TTC delay feeds to adjust flow corridors
4. Output a street-segment-level congestion score (0–100) for each hour of the event window
5. Render as a **3D hexagonal heatmap** extruded by congestion intensity — taller hexagons = more people

**Visual Design:**
- Dark basemap (NVIDIA green accent palette)
- Hexagonal H3 grid cells extruded in 3D — height = predicted foot traffic intensity
- Color gradient: deep green (low) → amber → red (peak congestion)
- Business location pinned with a glowing marker
- Time scrubber slider — scroll through hour-by-hour congestion prediction across the 14-day window
- Click any hexagon to see: congestion score, contributing event, estimated pedestrian volume

#### What This Looks Like in the Demo

```
[14-day calendar on left] → [select "World Cup Match – June 10th"] 
→ [3D Toronto map animates to life]
→ [Hexagons rise along King St W corridor, BMO Field area blazing red]
→ [Roncesvalles neighbourhood lights up amber at 5PM, peaks at 7PM]
→ [Business marker glowing — sitting inside a high-density zone]
→ [Owner sees: "My cafe is in the path of 30,000 fans walking east"]
```

**This is the moment that wins the room.** Not a table. Not a forecast number. A 3D map of Toronto that shows exactly where the city is about to come alive — and exactly where the business sits inside it.

#### Why This Wins on the Judging Criteria

| Criterion | How the Map Helps |
|---|---|
| **Technical Execution** | Deck.gl + Three.js 3D rendering over real geospatial data is genuinely hard to build well in a weekend |
| **NVIDIA Ecosystem** | The congestion surface computation runs on the GX10 — the heavy spatial math happens locally |
| **Value & Impact** | A small business owner understands a map instantly. They do not understand a confidence interval. |
| **Innovation** | Predictive street-level congestion visualization from open data + event forecasting hasn't been done for small business use cases |

---

### 4.3 Agent 2: Signal — Correlation & Forecast Engine

> **Core Job:** Take Pulse's event calendar and synthetic POS history to produce hour-by-hour revenue and foot traffic forecasts with confidence intervals. Learn which event types lift THIS business's revenue, by how much, and what the customer mix shift looks like — using neighbourhood demographics as contextual features.

#### Data Sources

| Dataset | How Signal Uses It |
|---|---|
| **Synthetic POS History** | 12 months of realistic hourly revenue data for 3–5 fictional Toronto businesses. Generated with natural variance, seasonal patterns, and event-correlated spikes. |
| **Festivals & Events (historical archive)** | Training signal. Past events correlated against POS history to learn revenue response by event type. |
| **Neighbourhood Profiles** | Contextual feature set. Income, age distribution, top languages spoken at home per neighbourhood — explains why two cafes 500m apart respond differently to the same event. |
| **Business Licences & Permits** | Provides business category (restaurant, retail, salon) to apply category-level priors before personalizing. |
| **Neighbourhoods (GeoJSON)** | 140 official polygon boundaries for all spatial joins. Without this, "events near me" is geometrically undefined. |

#### Technical Architecture

- **RAG pipeline over CSVs**: all Toronto Open Data is chunked, embedded, and stored in a local vector database (ChromaDB or FAISS) on the GX10
- **Nemotron queries the vector store** at inference time — no cloud calls, no latency, no data egress
- **Correlation model**: per-business lookup table mapping `event_type → (revenue_delta, customer_mix_shift, confidence)`
- **Hour-by-hour forecast** with confidence intervals — not a point estimate. Uncertainty is modelled, not hidden.
- **Neighbourhood demographic features** as model inputs — the insight that makes Signal genuinely personalized

#### The Privacy-First Architecture Argument

> POS data legally cannot leave the building without significant compliance overhead. Signal's entire value proposition rests on local inference: the sensitive data stays on-device, Nemotron reasons over it via RAG, and the output is a forecast — not raw financial data. **This is not a technical workaround. It is the product.**

#### Demo Proof Point

Show a **before/after comparison**:

- **Generic forecast**: "Revenue up 12% during major sporting events"
- **Marquee Signal output**: "Revenue up 31% on World Cup match days, specifically 4–8PM. Customer mix shifts toward takeout. Beer outperforms coffee 3:1. Confidence: 87%."

The delta is Signal's entire value.

---

### 4.4 Signal Visual 1 — Revenue Forecast Timeline

> **What it is:** An animated line chart showing the hour-by-hour revenue forecast for the next 7 days, with a **shaded confidence band** around the prediction line. Every spike is clickable — hovering reveals the event driving it. A faint second line underneath shows the generic industry forecast. The gap between the two lines *is* the product's value, visible without a single word of explanation.

#### Why This Visual Exists

A number ("revenue up 31%") is forgettable. A chart where you can see the forecast line spike at 5PM on match day, watch the confidence band narrow as the event approaches, and trace the widening gap between the Marquee line and the flat industry average — that is something a judge remembers at 3PM Sunday when deciding who wins.

#### Technical Implementation

- **Recharts or Chart.js** — animated line chart with area fill for confidence band
- **Two series rendered simultaneously**: Marquee personalized forecast (NVIDIA green) vs. generic industry baseline (grey, faint)
- **Confidence band**: shaded area between 10th and 90th percentile bounds from Signal's correlation model
- **Event markers**: vertical dashed lines on the x-axis at each event date, labelled with event name and attendance tier
- **Hover tooltip**: predicted revenue, confidence %, contributing event, customer mix breakdown
- **Animated on load**: line draws left to right over 1.2 seconds, confidence band fills after

**Visual Design:**
- Dark background consistent with NVIDIA palette
- Marquee forecast line: `#76B900` (NVIDIA green), 2px stroke, smooth curve
- Confidence band: green fill at 15% opacity
- Generic baseline: `#555555`, dashed, 1px stroke
- Event markers: amber vertical lines with label chips
- Y-axis: revenue index (normalized, not raw dollar — keeps synthetic data credible)

#### What This Looks Like in the Demo

```
[Select business: "Café Roncesvalles"]
→ [7-day forecast timeline animates onto screen]
→ [Friday June 10 — a spike. Green line surges. Grey line stays flat.]
→ [Hover on spike → "FIFA World Cup | +31% revenue | 87% confidence | Peak: 5–9PM"]
→ [The gap between green and grey is visible. That gap is Marquee.]
```

#### Why This Wins on Judging Criteria

| Criterion | How the Timeline Helps |
|---|---|
| **Technical Execution** | Confidence intervals rendered from a real correlation model — not a static mockup |
| **Value & Impact** | The Marquee vs. generic gap is the product's entire value proposition, made instantly visual |
| **Innovation** | Per-business event-correlated forecasting with uncertainty bands is not something small businesses have ever had access to |

---

### 4.5 Signal Visual 2 — Business DNA Radar Chart

> **What it is:** A radar (spider) chart showing each business's **event response profile** across 6 dimensions — Sporting Events, Cultural Festivals, Film Shoots, Road Closures, Transit Disruptions, and Seasonal Patterns. Every business gets a unique shape. Two businesses in different neighbourhoods look visually different — proving Signal personalizes, not generalizes.

#### Why This Visual Exists

Judges will ask: "How is this actually personalized?" The DNA chart answers without a single sentence of explanation. Put two businesses side by side — their radar shapes are completely different. One peaks on sporting events, the other on cultural festivals. That is the model working.

#### Technical Implementation

- **Recharts RadarChart** or **D3.js radar** — 6-axis spider chart
- **Multi-business overlay**: up to 3 businesses rendered simultaneously with transparency
- **6 Axes**:
  1. Sporting Events response score (0–100)
  2. Cultural Festivals response score
  3. Film Shoot impact (positive or negative)
  4. Road Closure sensitivity
  5. Transit Disruption sensitivity
  6. Seasonal baseline variance
- Each score derived directly from Signal's per-business correlation model output
- **Animated fill**: polygon fills in on load with 0.8s ease-in
- **Click a business** to highlight its polygon and show the top 3 event types driving its revenue

**Visual Design:**
- Dark radial background with subtle grid lines in `#333333`
- Business polygons: NVIDIA green, amber, and white at 60% opacity — overlapping shapes show contrast
- Business selector tabs above the chart
- Axis labels: clean white, small

#### What This Looks Like in the Demo

```
[Select "Café Roncesvalles" + "Boutique King West"]
→ [Two radar shapes materialize — completely different profiles]
→ [Café: spiked on Sporting Events and Cultural Festivals]
→ [Boutique: flat on sports, strong on TIFF and film shoots]
→ ["Same city, same data, completely different intelligence. That's Signal."]
```

#### Why This Wins on Judging Criteria

| Criterion | How the Radar Helps |
|---|---|
| **Technical Execution** | Per-business model outputs as a multi-dimensional profile — not a table, a real visual artifact |
| **Innovation** | No small business tool has ever shown them their own event response fingerprint |
| **Value & Impact** | Makes the personalization claim undeniable — a judge sees with their own eyes that two businesses are different |

---

### 4.6 Signal Visual 3 — 14-Day Revenue Impact Calendar

> **What it is:** A calendar heatmap — like GitHub's contribution graph — showing the **next 14 days** where each cell is colored by predicted revenue lift. Green = normal day, amber = elevated opportunity, red = major event window. Click any cell and it expands to show the driving event, forecast lift %, and customer mix shift for that day.

#### Why This Visual Exists

The forecast timeline shows depth (hour-by-hour). The calendar shows breadth (the full 14-day picture at a glance). A business owner looks at this in 2 seconds and knows: next Friday is massive, I need to prep by Thursday. No scrolling, no interpreting — one look, one decision.

#### Technical Implementation

- **Custom React component** — 14 cells in a grid (2 rows of 7)
- **Cell color mapping**:
  - `0–5% lift`: dark green (near-baseline)
  - `5–15% lift`: medium green
  - `15–30% lift`: `#76B900` NVIDIA green (strong opportunity)
  - `30–50% lift`: `#f59e0b` amber (major opportunity)
  - `50%+ lift`: `#ef4444` red (peak event)
  - Disruption day: pulsing red border overlay
- **Click to expand**: cell opens a mini-card — event name, lift %, peak hours, customer mix shift, one-line ops recommendation
- **Event badges**: icon chips on cells with events (🏟️ sporting, 🎭 cultural, 🎬 film, 🚧 closure)
- **Animated on load**: cells fade in left to right with 40ms stagger per cell

**Visual Design:**
- Dark background, calendar grid with `2px` gap between rounded cells
- Date number in corner of each cell, lift % as a badge inside
- Expanded card slides down below selected cell with smooth 200ms animation

#### What This Looks Like in the Demo

```
[Calendar renders — 14 days visible at once]
→ [Most days: dark green. June 10: blazing NVIDIA green. June 13: amber.]
→ [Click June 10 → "FIFA World Cup | +31% | Peak 5–9PM | Takeout ↑ | Beer ↑"]
→ ["In two seconds you know your whole next two weeks. No spreadsheet. No analyst."]
```

#### Why This Wins on Judging Criteria

| Criterion | How the Calendar Helps |
|---|---|
| **Value & Impact** | The most immediately useful visual in the demo — a business owner would use this every morning |
| **Technical Execution** | Custom interactive React component with event-correlated color mapping from real Signal output |
| **Innovation** | GitHub-style contribution heatmap repurposed for small business revenue intelligence is genuinely novel framing |

---

### 4.7 Agent 3: Cue — Nemotron Output Layer

> **Core Job:** Take Signal's forecast and Pulse's event context, feed it to Nemotron running locally on the GX10, and generate a complete 48-hour operations brief + culturally-aware marketing assets.

#### Data Sources

| Dataset | How Cue Uses It |
|---|---|
| **Signal Output** | Forecast data (revenue delta, peak hours, customer mix) becomes structured prompt context for Nemotron |
| **Pulse Output** | Event metadata (type, distance, audience profile) sets cultural and operational context |
| **Neighbourhood Profiles** | Language + demographic data drives which language to write in, what tone, and what price points to reference |

#### What Cue Generates (Per Business, Per Event)

**48-Hour Operations Brief:**
- Staffing headcount by shift
- Inventory prep volumes for top 5 SKUs
- Hours adjustment recommendation
- Delivery route alert if road closures affect the business
- Permit opportunity flag with direct city URL + 3-step application guide

**2–3 Culturally-Aware Marketing Assets:**
- Social post copy
- In-store signage text
- Email subject line

**Cultural Register Switching:**

Neighbourhood Profiles drive language selection. This is not translation — it is a tone, register, and cultural reference shift.

| Event | Neighbourhood | Cue Output |
|---|---|---|
| World Cup – Portugal vs Morocco | Roncesvalles (Little Portugal) | Portuguese copy, soccer cultural register, pastéis reference |
| Caribana | Parkdale | Caribbean-Canadian register, patois-inflected tone, jerk chicken reference |
| TIFF premiere | Entertainment District | English, upscale casual, film-adjacent references |

#### Nemotron Integration — The Bounty Case

> Nemotron runs **entirely locally on the GX10**. No API calls. No rate limits. No latency spikes.
>
> Cue's prompt construction passes Pulse event context + Signal forecast data + Neighbourhood Profile demographics to Nemotron in a single structured prompt. The cultural register switching is driven by a demographic context block injected before the generation instruction — a genuinely novel application of the model that goes beyond basic summarization.

#### Demo Proof Point

Show three outputs side by side:

**Generic AI copy:**
> "Big game tonight! Come watch with us. Food and drinks available."

**Marquee Cue output (World Cup, Little Portugal):**
> "Vem celebrar o Brasil com a gente! 🇧🇷 Pasteis frescos, cerveja gelada — portas abertas às 15h. 20% off em toda a comida até o apito final. Vai Brasil!"

The judge reads both. No explanation needed. That is the product.

---

### 4.8 Cue Visual — Live Marketing Asset Phone Mockup

> **What it is:** A **phone frame mockup** rendered in the dashboard that shows the Nemotron-generated social post exactly as it would appear on Instagram or WhatsApp — right font, character count, emoji placement, cultural register intact. Next to it, a greyed-out second phone showing what a generic AI would have written. The contrast is immediate and visceral. No explanation needed.

#### Why This Visual Exists

Text output on a white background looks like every other AI demo. A social post rendered inside an iPhone frame, with the Instagram UI chrome around it, looking exactly like something a real person would see on their phone — that feels real. That feels like a product. Judges respond to things that feel real.

It also makes the cultural register switching impossible to miss. The Portuguese post looks and feels completely different from the generic English one, not just in words but in energy. You read it and feel it.

#### Technical Implementation

- **Pure React + CSS** — no external library needed, phone frame built with CSS border-radius and box-shadow
- **Two phones rendered side by side**: Marquee output (full color) vs. generic AI output (desaturated, greyed)
- **Phone frame elements**:
  - Instagram-style header: profile avatar circle, business name, "Sponsored" label
  - Post image area: event-themed gradient background (World Cup = Portuguese flag colors, Caribana = Caribbean gradient)
  - Caption text: the Nemotron-generated copy, rendered in correct font, with emojis
  - Like/comment/share icons below
  - Character count badge in corner
- **Language detection badge**: small chip above the Marquee phone showing which language/register was selected and why — "Portuguese — Roncesvalles top language (34%)"
- **Animated reveal**: Marquee phone slides in from the right after a 0.5s delay, generic phone fades out simultaneously

**Visual Design:**
- Phone frames: dark matte black, minimal bezels, realistic proportions
- Marquee phone: subtle NVIDIA green glow around the frame
- Generic phone: `#888888` tint, slightly blurred — visually "lesser"
- Label below each phone: "Marquee — Nemotron (local)" vs. "Generic AI"
- Background: dark gradient so the phones float

#### What This Looks Like in the Demo

```
[Cue runs for the World Cup match, Roncesvalles cafe]
→ [Two phones materialize side by side]
→ [Left phone (grey): "Big game tonight! Come watch with us. Food and drinks available."]
→ [Right phone (glowing green): "Vem celebrar o Brasil com a gente! 🇧🇷 Pasteis frescos, cerveja gelada..."]
→ [Language badge: "Portuguese — Roncesvalles top language (34%)"]
→ [Nobody needs to explain what just happened. The room already gets it.]
```

**This is the second moment that wins the room** — after the 3D map. The map shows where the people are. The phone shows what to say to them, in the language they speak, in the register they respond to. Together they are a complete story.

#### Why This Wins on Judging Criteria

| Criterion | How the Phone Mockup Helps |
|---|---|
| **Value & Impact** | The most emotionally resonant output in the demo — a business owner sees something they could actually post right now |
| **NVIDIA Ecosystem** | Makes Nemotron's cultural register capability tangible and human — not abstract "AI generation" |
| **Innovation** | Demographic-driven register switching rendered in a real social media frame is a genuinely novel demo format |
| **Technical Execution** | Realistic phone mockup with dynamic content shows frontend craftsmanship that most hackathon teams skip |

---

## 5. System Architecture

### 5.1 Full Data Flow

```
Toronto Open Data CSVs (9 sources)
          │
          ▼
    ┌─────────────────────────────────────────────────┐
    │  PULSE — Event Intelligence Layer               │
    │  • CSV ingestion + GeoPandas spatial joins      │
    │  • Dynamic demand bubble radius calculation     │
    │  • Mobility pressure score (Bike Share + TTC)   │
    │  • Dual opportunity / disruption flag           │
    │  • Street-level congestion surface computation  │
    └─────────────┬───────────────────────┬───────────┘
                  │                       │
                  ▼                       ▼
    ┌─────────────────────┐   ┌─────────────────────────┐
    │  SIGNAL             │   │  PULSE VISUAL           │
    │  Forecast Engine    │   │  Live 3D Congestion Map │
    │  • RAG over CSVs    │   │  • Deck.gl + Three.js   │
    │  • ChromaDB/FAISS   │   │  • H3 hexagonal grid    │
    │  • Correlation model│   │  • Time scrubber        │
    │  • Confidence bands │   │  • Hour-by-hour render  │
    └─────────┬───────────┘   └─────────────────────────┘
              │
              ▼
    ┌─────────────────────────────────────────────────┐
    │  CUE — Nemotron Output Layer (local on GX10)   │
    │  • Structured prompt: event + forecast + demo   │
    │  • Cultural register switching via demographics │
    │  • 48-hour ops brief generation                 │
    │  • Marketing asset generation (2-3 per event)   │
    │  • Permit opportunity flag + application guide  │
    └─────────────────────────────────────────────────┘
```

### 5.2 Why RAG, Not Fine-Tuning

Marquee uses **Retrieval Augmented Generation (RAG)** — a deliberate architectural choice:

| Approach | Reasoning |
|---|---|
| RAG over embedded CSVs | Toronto Open Data updates frequently. RAG allows new CSVs without retraining. Model stays current with zero compute overhead. |
| Local vector store (ChromaDB/FAISS) | All embeddings computed and stored on the GX10. Zero cloud dependency. Sub-second retrieval at inference time. |
| Nemotron for generation | Pre-trained model handles reasoning, language generation, and cultural register — tasks RAG cannot do alone. |

### 5.3 Tech Stack

| Layer | Technology |
|---|---|
| **Hardware** | NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 Grace Blackwell, 128GB unified memory) |
| **Language Model** | NVIDIA Nemotron (local inference via NIM) |
| **Vector Store** | ChromaDB or FAISS (local, on-device) |
| **Agent Orchestration** | LangGraph or custom Python agent loop |
| **Data Ingestion** | Pandas + GeoPandas for CSV processing and spatial joins |
| **3D Map Rendering** | Deck.gl + Three.js + MapLibre GL |
| **Congestion Grid** | Uber H3 hexagonal grid library |
| **Synthetic POS Generator** | Custom Python script with seasonal + event-correlated variance |
| **Dashboard** | React + Tailwind (or Streamlit for speed) |

---

## 6. Judging Rubric Alignment

| Judging Criterion | Score | Key Evidence |
|---|---|---|
| **Technical Execution & Completeness** | 9/10 | Three working agents + 3D map visualization, real data pipeline, RAG architecture, live demo |
| **NVIDIA Ecosystem & Spark Utility** | 10/10 | GX10 justified by 128GB memory, local Nemotron inference, congestion computation on-device |
| **Value & Impact** | 10/10 | Directly addresses 100,000 Toronto small businesses, World Cup hero case, BIA white-label path |
| **Innovation & Execution** | 10/10 | Cultural register switching + predictive 3D congestion map from open data is genuinely novel |

### 6.1 The Nemotron Bounty Case

> Cue uses Nemotron as the **generation engine for all human-facing output** — not as a feature, but as the entire output layer of the system. The cultural register switching (language, tone, price point calibration by neighbourhood demographics) is a novel application that goes beyond basic prompt completion. Marquee runs Nemotron locally on the GX10 with zero cloud calls. This is the strongest possible bounty case.

### 6.2 The 3D Map as a Differentiator

Most teams will demo a dashboard with charts and a text output. Marquee demos a **living 3D map of Toronto lighting up with predicted congestion** alongside those outputs. It is the one thing judges will remember when they walk away from your station at the Hack Fair.

---

## 7. Demo Script (10 Minutes)

### Narrative Arc

The demo tells a story, not a technical walkthrough. **The business owner is the protagonist. The event is the opportunity. Marquee is the intelligence layer that closes the gap.**

| Time | What Happens |
|---|---|
| **0:00 – 1:30** | Problem setup. *"It's 6PM Friday. World Cup match starts at 8PM at BMO Field. 30,000 fans are walking through the King West corridor. The corner cafe on Roncesvalles has no idea. The Starbucks two blocks away does."* |
| **1:30 – 4:00** | **Show the 3D Map.** Toronto materializes on screen. Select the World Cup match. Hexagonal towers rise along the King St W corridor — red at BMO Field, amber spreading east. The Roncesvalles business marker glows inside a high-density zone. *"This is where the people are going to be. Your cafe is in the path."* |
| **4:00 – 5:30** | **Pulse details.** Show the 14-day event calendar feeding the map. Scrub the time slider — watch the congestion surface evolve hour by hour from 4PM to midnight. Show the disruption flag on King St (road closure) and the opportunity score (9.2/10). |
| **5:30 – 7:30** | **Signal forecast.** Hour-by-hour revenue forecast with confidence intervals. Show the neighbourhood demographic context — why this cafe responds 31% vs. a generic 12% industry estimate. Show the customer mix shift: takeout 60%, beer 3:1 over coffee. |
| **7:30 – 9:30** | **Cue output.** The complete 48-hour brief. Staff +2 for the 4–10PM shift. Pre-make 40 pasteis. Stock 3 extra cases of Sagres. Then — show the Portuguese social post. Read it aloud. Then show what a generic AI would have written. Let the room feel the difference. |
| **9:30 – 10:00** | Closing. *"This runs entirely on the NVIDIA DGX Spark. No data leaves the building. No cloud subscription. $80/month. This is the analytics team every small business deserves."* |

### Critical: Record the Demo Video Saturday Night

> The submission deadline is **11AM Sunday**. The video must be **3–5 minutes**. Record it Saturday night when the system is working and the team is coherent. Do not attempt to record Sunday morning under time pressure. **Late submissions are not accepted.**

---

## 8. Weekend Build Plan

### Friday Night (Tonight) — Foundation

- [ ] Download all 9 Toronto Open Data CSVs from open.toronto.ca
- [ ] Run synthetic POS data generator — 12 months, 3–5 fictional Toronto businesses
- [ ] Set up ChromaDB or FAISS locally on GX10, begin embedding CSV chunks
- [ ] Scaffold LangGraph agent orchestration structure
- [ ] Get Deck.gl + MapLibre rendering a basic Toronto basemap

### Saturday — Build Day

- [ ] **Pulse**: Complete event ingestion, geocoding, bubble radius calculation, disruption/opportunity flags
- [ ] **Pulse Visual**: H3 hexagonal grid congestion surface computation, 3D extrusion rendering in Deck.gl, time scrubber
- [ ] **Signal**: Correlation model over synthetic POS + embedded CSVs, hour-by-hour forecast with confidence intervals
- [ ] **Cue**: Nemotron prompt construction, ops brief generation, cultural register switching, marketing asset output
- [ ] Connect all three agents into a single end-to-end pipeline
- [ ] Polish demo UI
- [ ] **Record demo video Saturday evening**

### Sunday Morning — Polish Only

- [ ] Fix any broken demo edges
- [ ] Clean GitHub repository: README, architecture diagram, data source attribution
- [ ] Submit by 11AM: GitHub link, project description, demo video
- [ ] Set up Hack Fair station

### Team Split (3 People)

| Person | Owns |
|---|---|
| **Person 1 — Data Engineer** | CSV ingestion, GeoPandas spatial joins, ChromaDB embedding pipeline, synthetic POS generator, H3 congestion surface computation. Owns Pulse data layer completely. |
| **Person 2 — ML / Agent** | Correlation model, RAG query logic, Signal forecast engine, LangGraph orchestration, Nemotron prompt engineering. Owns Signal + Cue backend. |
| **Person 3 — Viz + Demo** | Deck.gl 3D map rendering, time scrubber UI, React dashboard shell, demo narrative, video recording. Owns the visual layer and the story. |

---

## 9. Open Data Sources

All data sourced from the **City of Toronto Open Data Portal** under the Open Government Licence – Toronto.

| Dataset | URL | Used By |
|---|---|---|
| Festivals & Events | open.toronto.ca/dataset/festivals-events/ | Pulse, Signal, Map |
| Film Permits | open.toronto.ca/dataset/film-permits/ | Pulse, Map |
| Road Restrictions | open.toronto.ca/dataset/road-restrictions/ | Pulse, Map |
| Building Permits – Active | open.toronto.ca/dataset/building-permits-active-permits/ | Pulse |
| Bike Share Ridership | open.toronto.ca/dataset/bike-share-toronto-ridership-data/ | Pulse, Map |
| TTC Delay Data | open.toronto.ca/dataset/ttc-subway-delay-data/ | Pulse, Map |
| Business Licences & Permits | open.toronto.ca/dataset/municipal-licensing-and-standards-business-licences-and-permits/ | Signal |
| Neighbourhood Profiles | open.toronto.ca/dataset/neighbourhood-profiles/ | Signal, Cue |
| Neighbourhoods (GeoJSON) | open.toronto.ca/dataset/neighbourhoods/ | Pulse, Signal, Map |
| Traffic Volumes | open.toronto.ca/dataset/traffic-volumes-at-intersections-for-all-modes/ | Map |

---

> **"Toronto runs on 8,000 events a year. Chains have analytics teams for them.**
> **Marquee is that team in a box for the 100,000 small businesses that don't."**

---

*Marquee — NVIDIA Spark Hack Toronto 2026 | Economic Systems Track*
