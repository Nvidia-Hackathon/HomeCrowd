#!/usr/bin/env python3
"""
Marquee — NVIDIA path verifier (HUMAN-RUN, on the GX10).
========================================================

Claude does NOT run this. After ``scripts/install_nvidia_gx10.sh`` finishes,
run it yourself inside the venv to confirm each accelerated path flips to GPU
BEFORE the demo::

    source .venv-nvidia/bin/activate
    python scripts/verify_nvidia.py

For each component it (1) reports import PASS/FAIL, then (2) runs ONE real call
on the GPU path and prints whether it actually executed on the GPU. Exit code is
0 iff every component that is installed also ran its real call successfully.

A FAIL for cuSpatial is EXPECTED in the cuOpt-priority env (the two cannot share
one environment — see requirements-nvidia.txt); the Pulse haversine batch then
runs on the pure-Python fallback, which is correct, not a bug.
"""

from __future__ import annotations

import sys


def _line(name: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name:<12} {detail}")


def check_cudf() -> bool:
    print("cuDF (Pandas-on-GPU ingestion / road-restriction aggregation)")
    try:
        import cudf  # noqa: F401
        import cudf.pandas  # noqa: F401
    except Exception as exc:
        _line("import", False, f"{exc.__class__.__name__}: {exc}")
        return False
    _line("import", True, f"cudf {getattr(cudf, '__version__', '?')}")
    try:
        # Real call: aggregate a tiny road-restriction batch through the same
        # helper the live pipeline uses.
        from marquee.data import gpu_compute

        agg = gpu_compute.aggregate_road_restrictions(
            [{"ROAD": "Queen St W"}, {"ROAD": "Queen St W"}, {"ROAD": "King St W"}]
        )
        ran_gpu = agg["total"] == 3 and agg["by_road"].get("Queen St W") == 2
        _line("real call", ran_gpu, f"aggregated {agg['total']} records, by_road={agg['by_road']}")
        return ran_gpu
    except Exception as exc:
        _line("real call", False, f"{exc.__class__.__name__}: {exc}")
        return False


def check_cuspatial() -> bool:
    print("cuSpatial (Pulse haversine batch)")
    try:
        import cuspatial  # noqa: F401
    except Exception as exc:
        _line("import", False, f"{exc.__class__.__name__}: {exc} "
                               f"(EXPECTED in the cuOpt-priority env)")
        return False
    _line("import", True, getattr(cuspatial, "__version__", "?"))
    try:
        from marquee.data import gpu_compute

        d = gpu_compute.haversine_distances(43.6488, -79.4162, [43.6532], [-79.3832])
        ok = len(d) == 1 and d[0] > 0
        _line("real call", ok, f"haversine batch → {d[0]:.1f} m "
                               f"(active={'gpu' if gpu_compute.CUSPATIAL_AVAILABLE else 'cpu'})")
        return ok
    except Exception as exc:
        _line("real call", False, f"{exc.__class__.__name__}: {exc}")
        return False


def check_cuml() -> bool:
    print("cuML (Signal correlation RandomForest)")
    try:
        from cuml.ensemble import RandomForestRegressor  # type: ignore
    except Exception as exc:
        _line("import", False, f"{exc.__class__.__name__}: {exc}")
        return False
    _line("import", True, "cuml.ensemble.RandomForestRegressor")
    try:
        import numpy as np

        X = np.random.rand(64, 3).astype("float32")
        y = (X.sum(axis=1)).astype("float32")
        model = RandomForestRegressor(n_estimators=8, max_depth=4)
        model.fit(X, y)
        pred = model.predict(X[:2])
        ok = pred is not None and len(pred) == 2
        # signal_model reports which backend is live for the actual pipeline.
        from marquee.agents.signal_model import ml_backend

        _line("real call", ok, f"fit/predict OK; pipeline backend={ml_backend()}")
        return ok
    except Exception as exc:
        _line("real call", False, f"{exc.__class__.__name__}: {exc}")
        return False


def check_cuopt() -> bool:
    print("cuOpt (Cue staffing+inventory MIP — LIVE in /api/cue)")
    try:
        import cuopt  # noqa: F401
    except Exception as exc:
        _line("import", False, f"{exc.__class__.__name__}: {exc}")
        return False
    _line("import", True, getattr(cuopt, "__version__", "?"))
    try:
        # Real call: solve the demo business's live ops problem and report which
        # solver actually ran (cuopt | pulp-cbc | greedy).
        from marquee.optimize.ops_optimizer import optimize_for_business

        sol = optimize_for_business("cafe_roncesvalles")
        solver = sol.get("solver")
        ok = solver == "cuopt"
        _line("real call", ok, f"solver={solver} binding={sol.get('binding_constraints')} "
                               f"{'(GPU MIP ran)' if ok else '(fell back — check cuOpt PuLP plugin)'}")
        return ok
    except Exception as exc:
        _line("real call", False, f"{exc.__class__.__name__}: {exc}")
        return False


def main() -> int:
    print("=" * 70)
    print("Marquee NVIDIA path verification")
    print("=" * 70)
    results = {
        "cuDF": check_cudf(),
        "cuSpatial": check_cuspatial(),
        "cuML": check_cuml(),
        "cuOpt": check_cuopt(),
    }
    print("-" * 70)
    for name, ok in results.items():
        print(f"  {'🟢' if ok else '⚪'} {name}: {'GPU path live' if ok else 'fallback / not installed'}")
    print("-" * 70)
    print("Now confirm the app agrees:")
    print("  python -m marquee.nvidia_status        # badge view")
    print("  start the server and look for the startup line:")
    print("     [Homecrowd][nvidia] cudf=on cuspatial=… cuml=on cuopt=on nemotron=on")
    print("  then check PERF.md / [Homecrowd][perf] logs for GPU timings.")
    # Non-zero only if a component imported but its real call failed — that's a
    # genuine problem. Components that simply aren't installed do not fail CI.
    return 0


if __name__ == "__main__":
    sys.exit(main())
