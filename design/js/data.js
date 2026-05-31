/* ============================================================
   Homecrowd — Demo data layer
   Citywide events + per-business forecast engine.
   In production these objects arrive from the FastAPI pipeline;
   the render functions read the same shapes.
   ============================================================ */

// Anchor the demo clock so the 14-day grid is deterministic.
const DEMO_TODAY = new Date(2026, 4, 30); // Sat May 30 2026

const EVENT_TYPES = {
  sporting: { label: 'Sporting', chip: 'chip-sporting', color: '#98B7ED', icon: 'trophy' },
  cultural: { label: 'Cultural', chip: 'chip-cultural', color: '#FD937B', icon: 'party' },
  film:     { label: 'Film shoot', chip: 'chip-film',   color: '#FDC75B', icon: 'clapper' },
  closure:  { label: 'Road closure', chip: 'chip-closure', color: '#B6B6B6', icon: 'cone' },
};

// Businesses the selector switches between. Café Roncesvalles is the demo hero.
const BUSINESSES = [
  { id: 'cafe-ronces', name: 'Café Roncesvalles', kind: 'Independent café', area: 'Roncesvalles Village',
    lat: 43.6477, lng: -79.4486, baseRev: 2400, scale: 1.0,
    topLang: { name: 'Portuguese', pct: 34 },
    dna: [82, 91, 74, 58, 88, 79] },
  { id: 'liberty-brew', name: 'Liberty Brewhouse', kind: 'Brewpub', area: 'Liberty Village',
    lat: 43.6378, lng: -79.4202, baseRev: 5200, scale: 1.35,
    topLang: { name: 'English', pct: 71 },
    dna: [76, 84, 92, 46, 63, 40] },
  { id: 'leslie-bake', name: 'Leslieville Bakehouse', kind: 'Bakery', area: 'Leslieville',
    lat: 43.6629, lng: -79.3402, baseRev: 1850, scale: 0.8,
    topLang: { name: 'English', pct: 64 },
    dna: [88, 67, 70, 72, 81, 52] },
];

const DNA_AXES = ['Walk-in traffic', 'Event sensitivity', 'Weekend lift', 'Weather resilience', 'Repeat customers', 'Local-language match'];
const CITY_DNA = [60, 55, 58, 55, 50, 45];

// Citywide events over the next 14 days. `day` is the index 0..13 from DEMO_TODAY.
// `lift` is the café-baseline predicted revenue lift %; other businesses scale it.
const EVENTS = [
  { id: 'e1', day: 1, type: 'closure', name: 'Sporting Life 10K Route', venue: 'Lakeshore Blvd W',
    lat: 43.6360, lng: -79.4280, attendance: 27000, radius: 1400, mobility: 38,
    lift: 14, opportunity: true, disruption: true,
    peak: '7–10 AM', mix: '+ runners & families, − commuters',
    rec: 'Open early, push grab-and-go cold brew + pastries near the route.' },
  { id: 'e2', day: 2, type: 'sporting', name: 'Blue Jays vs. Yankees', venue: 'Rogers Centre',
    lat: 43.6414, lng: -79.3894, attendance: 41000, radius: 900, mobility: 72,
    lift: 9, opportunity: true, disruption: false,
    peak: '5–7 PM', mix: '+ pre-game crowd', 
    rec: 'Light evening bump only — staff normally, prep extra cold drinks.' },
  { id: 'e3', day: 4, type: 'cultural', name: 'Roncesvalles Polish Festival', venue: 'Roncesvalles Ave',
    lat: 43.6485, lng: -79.4490, attendance: 250000, radius: 1700, mobility: 88,
    lift: 63, opportunity: true, disruption: false,
    peak: '11 AM–4 PM', mix: '+ families, + Portuguese & Polish speakers',
    rec: 'All hands on deck. Double pastry prep, set up a sidewalk espresso bar.' },
  { id: 'e4', day: 5, type: 'cultural', name: 'Polish Festival — Day 2', venue: 'Roncesvalles Ave',
    lat: 43.6479, lng: -79.4488, attendance: 210000, radius: 1700, mobility: 85,
    lift: 57, opportunity: true, disruption: false,
    peak: '12–5 PM', mix: '+ families, + repeat visitors',
    rec: 'Repeat Saturday plan; pre-bake 20% more, reorder oat milk tonight.' },
  { id: 'e5', day: 7, type: 'film', name: '"Station Eleven" Reshoot', venue: 'Queen St W',
    lat: 43.6430, lng: -79.4200, attendance: 600, radius: 500, mobility: 24,
    lift: 11, opportunity: true, disruption: true,
    peak: '6 AM–2 PM', mix: '+ crew catering runs',
    rec: 'Crew orders coffee in bulk early — offer a 12-cup box, expect parking loss.' },
  { id: 'e6', day: 9, type: 'sporting', name: 'Toronto FC vs. CF Montréal', venue: 'BMO Field',
    lat: 43.6332, lng: -79.4185, attendance: 28000, radius: 800, mobility: 69,
    lift: 8, opportunity: true, disruption: false,
    peak: '6–8 PM', mix: '+ supporters heading west',
    rec: 'Modest evening lift; keep one extra barista to 8 PM.' },
  { id: 'e7', day: 11, type: 'cultural', name: 'Taste of Little Italy', venue: 'College St',
    lat: 43.6547, lng: -79.4140, attendance: 300000, radius: 1500, mobility: 90,
    lift: 22, opportunity: true, disruption: false,
    peak: '1–6 PM', mix: '+ foodie crowd, slight spillover',
    rec: 'Some westward spillover — feature a festival special, push it on social.' },
  { id: 'e8', day: 12, type: 'closure', name: 'TTC Track Work — Howard Park', venue: 'Roncesvalles & Howard Park',
    lat: 43.6520, lng: -79.4500, attendance: 0, radius: 700, mobility: 20,
    lift: -8, opportunity: false, disruption: true,
    peak: 'All day', mix: '− transit walk-ins',
    rec: 'Quiet day expected. Trim afternoon shift, run a loyalty push to regulars.' },
];

// ---- Forecast engine -------------------------------------------------------
function eventsForBusiness(biz) {
  return EVENTS.map(ev => {
    let lift = Math.round(ev.lift * (ev.lift > 0 ? biz.scale : 1));
    // Liberty Brewhouse leans sporting; Bakehouse leans morning/cultural.
    if (biz.id === 'liberty-brew' && ev.type === 'sporting') lift = Math.round(lift * 2.4);
    if (biz.id === 'liberty-brew' && ev.type === 'cultural') lift = Math.round(lift * 0.55);
    if (biz.id === 'leslie-bake' && ev.type === 'sporting') lift = Math.round(lift * 0.4);
    return { ...ev, lift };
  });
}

function buildForecast(biz) {
  const evs = eventsForBusiness(biz);
  const byDay = {};
  evs.forEach(e => { (byDay[e.day] = byDay[e.day] || []).push(e); });

  const days = [];
  for (let i = 0; i < 14; i++) {
    const date = new Date(DEMO_TODAY); date.setDate(date.getDate() + i);
    const dow = date.getDay();
    const weekend = dow === 0 || dow === 6;
    const dayEvents = byDay[i] || [];
    // Base lift: mild weekend uplift even with no event.
    let lift = weekend ? 6 : 0;
    let disruption = false, opportunity = false;
    dayEvents.forEach(e => {
      lift += e.lift;
      if (e.disruption) disruption = true;
      if (e.opportunity) opportunity = true;
    });
    const headline = dayEvents.slice().sort((a, b) => Math.abs(b.lift) - Math.abs(a.lift))[0] || null;
    days.push({
      i, date, dow, weekend, lift,
      events: dayEvents, headline, disruption, opportunity,
      revenue: Math.round(biz.baseRev * (1 + lift / 100)),
    });
  }
  return { biz, days, events: evs };
}

// Synthetic congestion point cloud for the flat heatmap. Each point is
// [lng, lat, weight] — weight drives the "warmer = more" zone heating.
function congestionPoints(biz) {
  const pts = [];
  const blob = (lat, lng, n, spread, w) => {
    for (let k = 0; k < n; k++) {
      const r = Math.sqrt(Math.random()) * spread;
      const a = Math.random() * Math.PI * 2;
      // weight tapers toward the edge of the blob for soft zones
      const falloff = w * (0.45 + 0.55 * (1 - r / spread));
      pts.push([lng + Math.cos(a) * r / Math.cos(lat * Math.PI / 180), lat + Math.sin(a) * r, falloff]);
    }
  };
  // ambient city baseline — low, even warmth
  blob(biz.lat, biz.lng, 90, 0.011, 1);
  // event hotspots, weighted by attendance → hotter zones
  eventsForBusiness(biz).forEach(e => {
    const n = Math.max(24, Math.round(e.attendance / 1100));
    const w = 2 + Math.min(9, e.attendance / 30000) + Math.max(0, e.lift) / 12;
    blob(e.lat, e.lng, n, (e.radius / 111000) * 1.15, w);
  });
  return pts;
}

window.HOMECROWD = {
  EVENT_TYPES, EVENTS, BUSINESSES, DNA_AXES, CITY_DNA, DEMO_TODAY,
  buildForecast, congestionPoints, eventsForBusiness,
  fmtDate: (d, opt) => d.toLocaleDateString('en-CA', opt || { weekday: 'short', month: 'short', day: 'numeric' }),
};
