import asyncio
from marquee.agents.pulse import run_pulse
import time

async def main():
    print("Starting run_pulse...")
    t0 = time.time()
    res = await run_pulse(43.6503, -79.4171, "Cafe Roncesvalles", 2500)
    print(f"Done in {time.time()-t0:.2f} seconds")
    print(f"Events: {len(res.opportunities)}")

asyncio.run(main())
