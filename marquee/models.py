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
    total_generic_revenue: float = 0.0
    marquee_vs_generic_delta_pct: float = 0.0
    peak_event: Optional[dict] = None
    insights: list[str] = []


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
    model_used: str                  # "nemotron-nim" | "claude-fallback"
    ops_brief: Optional[OpsBrief] = None
    marketing_assets: list[MarketingAsset] = []
    phone_mockup: Optional[PhoneMockup] = None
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
