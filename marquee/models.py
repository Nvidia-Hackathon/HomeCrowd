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
