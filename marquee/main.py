import os

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from marquee.api.routes import router

app = FastAPI(
    title="Marquee",
    description="Event-driven intelligence for Toronto small businesses",
    version="0.1.0",
)
app.include_router(router)

_static_dir = os.path.join(os.path.dirname(__file__), "..", "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")


@app.get("/")
async def root():
    index = os.path.join(_static_dir, "index.html")
    if os.path.isfile(index):
        return FileResponse(index)
    return {
        "message": "Marquee API running. POST to /api/onboard with {place_id} to get started."
    }
