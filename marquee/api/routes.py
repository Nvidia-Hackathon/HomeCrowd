from fastapi import APIRouter, HTTPException

from marquee.models import OnboardingRequest, OnboardingResult
from marquee.onboarding.flow import run_onboarding

router = APIRouter(prefix="/api")


@router.post("/onboard", response_model=OnboardingResult)
async def onboard_business(request: OnboardingRequest) -> OnboardingResult:
    """
    Onboard a business via its Google Places place_id.
    Runs all 5 Marquee agents and returns a structured brief.
    Expect 30-60 seconds for a full run.
    """
    try:
        return await run_onboarding(request.place_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "Marquee"}
