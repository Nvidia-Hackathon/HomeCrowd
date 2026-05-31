from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class BusinessHours(BaseModel):
    monday: Optional[str] = None
    tuesday: Optional[str] = None
    wednesday: Optional[str] = None
    thursday: Optional[str] = None
    friday: Optional[str] = None
    saturday: Optional[str] = None
    sunday: Optional[str] = None


class BusinessProfile(BaseModel):
    place_id: str
    name: str
    address: str
    lat: float
    lng: float
    category: str
    subcategory: Optional[str] = None
    hours: Optional[BusinessHours] = None
    website: Optional[str] = None
    phone: Optional[str] = None
    price_level: Optional[int] = None
    rating: Optional[float] = None
    description: Optional[str] = None
    target_demographic: Optional[str] = None
    typical_busy_periods: list[str] = []
    revenue_drivers: list[str] = []
    social_media: dict[str, str] = {}
    neighbourhood: Optional[str] = None
    search_radius_meters: int = 1500
    onboarded_at: datetime = Field(default_factory=datetime.utcnow)


class ScoutProfile(BaseModel):
    """
    Structured business profile produced by the Scout onboarding agent from a
    business name + city. Distinct from BusinessProfile (the older place_id
    onboarding flow) so neither breaks the other.
    """
    business_id: str                       # slugified name, e.g. "sam-james-coffee-bar"
    name: str
    address: str = ""
    lat: float = 0.0
    lng: float = 0.0
    neighbourhood: str = "Toronto"
    # `category` is normalized to one of cafe | restaurant | retail so it is safe
    # to feed straight into Signal's POS generator. `category_label` keeps the
    # human-readable original (e.g. "Coffee Shop", "Wine Bar").
    category: str = "retail"
    category_label: str = "Local Business"
    # True when the category was resolved from a real source (google_places /
    # nemotron / website), not just a default guess. Drives the onboarding
    # confirmation's fallback category dropdown.
    category_confident: bool = False
    products_or_menu: list[str] = []
    price_tier: str = "mid"                # budget | mid | upscale
    brand_voice: str = ""
    top_review_themes: list[str] = []
    opening_hours: dict[str, str] = {}     # day name -> "9:00 AM – 5:00 PM"
    website: Optional[str] = None
    rating: Optional[float] = None
    review_snippets: list[str] = []
    sources: list[str] = []                # which data sources succeeded
    scraped_at: datetime = Field(default_factory=datetime.utcnow)


class ScoutOnboardRequest(BaseModel):
    business_name: str
    city: str = "Toronto"
    # Optional street address. When provided it anchors the geocode for a more
    # precise lat/lng (Scout queries "{name}, {address}" instead of "{name}, {city}").
    address: str = ""


class TorontoEvent(BaseModel):
    event_id: str
    name: str
    event_type: str
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    location: str = ""
    lat: Optional[float] = None
    lng: Optional[float] = None
    distance_meters: Optional[float] = None
    predicted_attendance: Optional[int] = None
    disruption_flag: bool = False
    description: Optional[str] = None
    source: str


class EventScannerResult(BaseModel):
    business_name: str
    scan_date: datetime
    radius_meters: int
    events: list[TorontoEvent] = []
    disruptions: list[TorontoEvent] = []


class CorrelationProfile(BaseModel):
    event_type: str
    revenue_lift_pct: float
    customer_mix_shift: str
    confidence: float
    note: str = ""


class MatchMakerResult(BaseModel):
    business_name: str
    correlations: list[CorrelationProfile] = []
    top_opportunities: list[str] = []
    pos_data_connected: bool = False
    summary: str


class DemandForecastResult(BaseModel):
    business_name: str
    forecast_start: datetime
    forecast_end: datetime
    peak_windows: list[str] = []
    low_windows: list[str] = []
    key_dates: list[dict] = []
    summary: str


class OpsAction(BaseModel):
    category: str
    action: str
    priority: str
    deadline: Optional[str] = None


class OpsPlannerResult(BaseModel):
    business_name: str
    brief_date: datetime
    headline: str
    actions: list[OpsAction] = []
    permit_opportunities: list[str] = []
    staffing_note: str = ""
    inventory_note: str = ""


class MarketingPost(BaseModel):
    platform: str
    content: str
    language: str = "English"
    hashtags: list[str] = []


class MarketingMateResult(BaseModel):
    business_name: str
    target_event: str
    posts: list[MarketingPost] = []
    in_store_offers: list[str] = []
    tone_rationale: str = ""


class HourlyPoint(BaseModel):
    """One operating hour in the 7-day Signal forecast."""
    datetime_utc: str          # ISO-8601
    date: str                  # YYYY-MM-DD
    hour: int                  # 0–23
    day_of_week: str
    base_revenue: float        # seasonal+dow baseline, no events
    predicted_revenue: float   # base * (1 + event_lift)
    lower_80: float
    upper_80: float
    lower_90: float
    upper_90: float
    revenue_index: float       # normalized: 1.0 = avg for this hour across the year
    generic_baseline_revenue: float  # flat industry-average lift (for the "gap" visualization)
    active_events: list[dict] = []
    event_lift_pct: float = 0.0  # net lift applied (may be negative)


class BusinessCorrelation(BaseModel):
    """Per-event-type learned correlation for one business."""
    event_type: str
    revenue_lift_pct: float       # mean lift, e.g. 0.31 = +31%
    revenue_lift_std_pct: float   # std across historical instances
    confidence: float             # 0–1, derived from CV of lift measurements
    sample_count: int
    peak_hours: list[int] = []    # hours of day where lift is strongest
    customer_mix_shift: str = ""
    notes: str = ""
    radar_score: float = 0.0      # 0–100, for the DNA radar chart


class SignalResult(BaseModel):
    """Full output of one Signal agent run."""
    business_id: str
    business_name: str
    forecast_generated: datetime
    forecast_start: datetime
    forecast_end: datetime
    pos_months_of_data: int = 12
    correlation_model: list[BusinessCorrelation] = []
    dna_radar: dict[str, float] = {}   # 6 named dimensions → 0–100 scores
    hourly_forecast: list[HourlyPoint] = []
    total_forecast_revenue: float = 0.0
    total_generic_revenue: float = 0.0   # no-event baseline total (kept name for contract back-compat)
    marquee_vs_generic_delta_pct: float = 0.0   # whole-window net event impact %, consistent with the totals
    opportunity_edge_pct: float = 0.0           # lift on event days only (net lift > 5%)
    peak_event: Optional[dict] = None
    insights: list[str] = []
    # One row per upcoming event Signal forecast against (synced from Pulse),
    # including far/low-impact ones. Powers the detailed insight panel.
    event_summaries: list[dict] = []


class PulseEvent(BaseModel):
    """Structured event object output by the Pulse agent."""
    event_id: str
    event_name: str
    type: str  # film_permit | road_restriction | construction | festival | cultural_festival | major_sporting | parade
    date: Optional[str] = None  # ISO date of first day, or None for ongoing
    end_date: Optional[str] = None
    venue: str = ""
    lat: Optional[float] = None
    lng: Optional[float] = None
    distance_m: Optional[float] = None
    attendance_estimate: Optional[int] = None
    attendance_tier: str = "S"  # XS | S | M | L | XL
    bubble_radius_m: int = 500
    mobility_score: float = 0.0  # 0–10
    disruption_flag: bool = False
    disruption_reason: str = ""
    opportunity_flag: bool = False
    opportunity_score: float = 0.0  # 0–10
    source: str = ""
    raw_address: str = ""


class PulseResult(BaseModel):
    """Full output of one Pulse agent run for a business."""
    business_name: str
    business_lat: float
    business_lng: float
    scan_date: datetime
    window_days: int = 14
    total_events: int = 0
    opportunities: list[PulseEvent] = []
    disruptions: list[PulseEvent] = []
    dual_signal: list[PulseEvent] = []  # both flags set


class OpsShift(BaseModel):
    date: str        # YYYY-MM-DD
    shift: str       # "HH:MM–HH:MM"
    headcount: int
    role: str = ""
    note: str = ""


class InventoryItem(BaseModel):
    item: str
    action: str
    priority: str    # high | medium | low
    quantity: str = ""


class OpsAlert(BaseModel):
    type: str        # opportunity | disruption | permit
    message: str
    urgency: str = "medium"


class PermitOpportunity(BaseModel):
    permit_type: str
    projected_revenue: str = ""
    apply_at: str = ""
    steps: list[str] = []
    apply_by: str = ""
    # City of Toronto permits already active near the business, pulled from
    # Toronto Open Data (film permits, road-occupancy / closure permits) — what
    # the owner needs to be aware of and plan around. "{name} — {date}".
    city_permits_nearby: list[str] = []


# --- Per-day operational plan (the detailed, day-by-day playbook) ----------
# These power Cue's day-switcher: one DayPlan per day in the event window
# (event date − 3 … event date + 1). Every recommendation carries a number AND
# a reason tied to Signal's forecast and Pulse's events. Additive — the legacy
# single-shot OpsBrief.staffing/inventory fields are still populated.

class DayStaffing(BaseModel):
    shift: str            # "HH:MM–HH:MM"
    headcount: int
    roles: str = ""       # e.g. "2 line cooks, 1 server"
    why: str = ""         # reason tied to forecast / peak window


class DayInventory(BaseModel):
    item: str
    quantity: str = ""    # exact quantity with units, e.g. "18 kg"
    priority: str = "medium"  # high | medium | low
    why: str = ""


class DayHours(BaseModel):
    recommendation: str = ""
    change_from_normal: str = ""   # e.g. "+1h evening" | "none"
    why: str = ""


class DayPlan(BaseModel):
    date: str             # YYYY-MM-DD
    day_label: str = ""   # "2 days before — prep day" | "Event day — …"
    focus: str = ""
    is_event_day: bool = False
    lift_pct: float = 0.0
    staffing: list[DayStaffing] = []
    inventory: list[DayInventory] = []
    hours: Optional[DayHours] = None
    prep_tasks: list[str] = []
    alerts: list[str] = []


class OpsBrief(BaseModel):
    headline: str
    event_name: str
    event_date: str
    peak_window: str = ""
    staffing: list[OpsShift] = []
    inventory: list[InventoryItem] = []
    hours_recommendation: str = ""
    hours_reason: str = ""
    alerts: list[OpsAlert] = []
    permit_opportunity: Optional[PermitOpportunity] = None
    # Detailed day-by-day plan across the event window (the centrepiece).
    daily_plan: list[DayPlan] = []
    # cuOpt optimizer provenance (PART 1): when the staffing headcounts and
    # inventory quantities above were computed by the ops optimizer, these record
    # which solver ran (cuopt|pulp-cbc|greedy) and WHY the plan is shaped as it is
    # (e.g. labour-constrained vs demand-constrained). Empty when the LLM/
    # deterministic plan supplied the numbers (no optimizer solution available).
    optimizer_solver: str = ""
    binding_constraints: list[str] = []
    expected_captured_revenue: float = 0.0


class MarketingAsset(BaseModel):
    platform: str    # instagram | whatsapp_community | window_sign | email_subject
    language: str
    content: str
    hashtags: list[str] = []
    char_count: int = 0
    cultural_notes: str = ""


class PhoneMockup(BaseModel):
    """Data contract for the phone-frame React component."""
    # The Marquee (culturally-aware) phone
    marquee_platform: str
    marquee_gradient: str           # CSS gradient key, e.g. "portugal_red_green"
    marquee_avatar: str             # initials
    marquee_business_name: str
    marquee_post_text: str
    marquee_hashtags: str
    marquee_language_badge: str     # "Portuguese — Roncesvalles top language (34%)"
    marquee_char_count: int
    # The generic (bland) comparison phone
    generic_post_text: str
    generic_hashtags: str
    generic_char_count: int


class CueResult(BaseModel):
    """Full output of one Cue agent run."""
    business_id: str
    business_name: str
    target_event_name: str
    target_event_type: str
    target_event_date: str
    generated_at: datetime
    neighbourhood: str
    language_selected: str
    language_reason: str
    cultural_register: str           # "celebratory-portuguese" | "caribbean-english" | etc.
    model_used: str                  # actual model that served, e.g. "nemotron-3-nano:30b" | "nemotron-mini:4b" | "template_fallback" (all local — no cloud)
    ops_brief: Optional[OpsBrief] = None
    marketing_assets: list[MarketingAsset] = []
    phone_mockup: Optional[PhoneMockup] = None
    disruption_summary: Optional[str] = None
    insights: list[str] = []
    prompt_tokens: int = 0
    completion_tokens: int = 0


class OnboardingRequest(BaseModel):
    place_id: str


class OnboardingResult(BaseModel):
    business: BusinessProfile
    event_scan: EventScannerResult
    match_maker: MatchMakerResult
    demand_forecast: DemandForecastResult
    ops_plan: OpsPlannerResult
    marketing: MarketingMateResult
    status: str = "complete"
    generated_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Owner-managed private data (employees, shifts, inventory)
# ---------------------------------------------------------------------------
# This is data the AI can NEVER know or invent — the owner enters it through the
# dashboard and it persists per-business via marquee/data/owner_store.py. cuOpt
# consumes it as real constraints; Nemotron is given it as grounding context, but
# it is never fabricated by a model.

class Employee(BaseModel):
    id: str                                    # uuid4 hex, assigned on create
    name: str
    role: str = ""                             # e.g. "Barista", "Line cook", "Server"
    hourly_rate: float = 0.0
    max_hours_per_shift: float = 8.0
    # day name (monday..sunday) -> ["HH:MM", "HH:MM"] availability window.
    availability: dict[str, list[str]] = {}
    skills: list[str] = []


class Shift(BaseModel):
    id: str                                    # uuid4 hex, assigned on create
    employee_id: Optional[str] = None          # None = unassigned (recommended slot)
    date: str = ""                             # YYYY-MM-DD
    start_time: str = ""                       # HH:MM
    end_time: str = ""                         # HH:MM
    assigned_tasks: list[str] = []
    # True when this row is a cuOpt-recommended empty slot the owner still has to
    # assign a real employee to; False once the owner has assigned/edited it.
    recommended: bool = False
    role: str = ""                             # role hint for a recommended slot
    why: str = ""                              # cuOpt/forecast rationale for the slot


class InventoryRecord(BaseModel):
    name: str
    category: str = ""
    current_stock: float = 0.0
    unit: str = ""                             # e.g. "kg", "L", "units"
    reorder_threshold: float = 0.0
    unit_cost: float = 0.0                     # optional — feeds cuOpt inventory budget
    supplier: Optional[str] = None
