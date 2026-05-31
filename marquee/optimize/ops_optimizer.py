"""
Cue Ops Optimizer — staffing + inventory allocation (NVIDIA cuOpt).
===================================================================

Economic Systems track centrepiece.  Cue's 48-hour operations brief needs
*computed* staffing and inventory numbers, not guesses.  This module formulates
the per-business, per-event-window decision as a small mixed-integer program
and solves it with NVIDIA **cuOpt** (GPU), falling back to PuLP/CBC, and then to
a pure-Python greedy allocator — all three emitting the SAME solution object so
the Cue agent (owned by a teammate) consumes the result identically.

This module's responsibility STOPS at producing the solution object.  The
solution is computed LIVE per request and returned to the caller (Cue's request
path consumes it directly; see ``marquee/agents/cue.py`` and the
``/api/signal/event`` route).  It is NOT written to disk — a stale solution file
can misrepresent which solver actually ran, which is a demo-credibility risk, so
only the live solver's output is ever surfaced.

Decision variables
    staff[shift]      integer headcount per shift block, in [min_staff, max_staff]
    prep[sku]         integer prep quantity per top-N SKU, in [0, supplier_max]
    hours_extension   integer extra opening hours, in [0, max_hours_extension]

Objective
    maximise expected captured revenue over the event window.  Captured revenue
    per shift is bounded by (a) forecast demand (from Signal's cuML regressor),
    (b) staffing throughput, and (c) prepped stock value.

Constraints
    sum(staff[s] * hours[s])              <= labour_budget_hours
    sum(prep[k] * unit_cost[k])           <= inventory_budget
    min_staff <= staff[s] <= max_staff
    0 <= prep[k] <= supplier_max[k]
    captured units                        <= prepped units      (can't sell unprepped)

Solver path is recorded in the solution's ``solver`` field and logged
``[Marquee]``-prefixed.  See CLAUDE.md "NVIDIA Stack".

CLI:
    python -m marquee.optimize.ops_optimizer --business cafe_roncesvalles \
        [--labour-budget 28] [--inventory-budget 400] [--out solution.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from marquee.data.pos_generator import BUSINESSES

# ---------------------------------------------------------------------------
# Solver-backend detection (cuOpt preferred; PuLP/CBC fallback; greedy always).
# ---------------------------------------------------------------------------

CUOPT_AVAILABLE = False
PULP_AVAILABLE = False

try:  # pragma: no cover - GPU runtime
    # We solve via cuOpt's NATIVE linear-programming API (DataModel/Solve), not a
    # PuLP plugin — there is no real cuOpt PuLP backend, so requiring these exact
    # symbols is what proves a genuine GPU solve is possible on this box.
    from cuopt.linear_programming import (  # noqa: F401
        DataModel,
        Solve,
        SolverSettings,
    )

    CUOPT_AVAILABLE = True
except Exception:
    CUOPT_AVAILABLE = False

try:
    import pulp  # noqa: F401

    PULP_AVAILABLE = True
except Exception:
    PULP_AVAILABLE = False


# Tiny tie-break penalty on resource use (labour-hours + inventory spend). The
# capture-maximising objective is degenerate when a plan is inventory- or
# demand-bound: extra staff/stock beyond what's needed leave the objective flat,
# so different solvers can return different (equally "optimal") plans. Subtracting
# EPS·(resource use) makes the optimum the MINIMAL-resource plan that still hits
# max capture — the sensible ops recommendation — and makes cuOpt and CBC agree
# exactly on the same inputs. EPS is far smaller than any real revenue gain
# (smallest gain per resource unit ≫ EPS·cost), so it never overrides real
# capture. The reported captured revenue/binding constraints are recomputed by
# `_evaluate` from the plan and never include this penalty.
EPS_RESOURCE = 0.001


# ---------------------------------------------------------------------------
# Problem definition
# ---------------------------------------------------------------------------

@dataclass
class SKU:
    key: str
    unit_price: float       # revenue per unit sold
    unit_cost: float        # prep/inventory cost per unit (counts vs inventory budget)
    supplier_max: int       # max units obtainable for the window
    units_per_revenue: float = 0.0  # demand units per $1 of forecast revenue (mix share)


@dataclass
class ShiftBlock:
    key: str                # e.g. "16-20"
    start_hour: int
    end_hour: int           # exclusive
    demand_revenue: float   # forecast revenue (Signal) over this block
    extendable: bool = False

    @property
    def hours(self) -> int:
        return max(0, self.end_hour - self.start_hour)


@dataclass
class OpsProblem:
    business_id: str
    event_window: str       # ISO interval "start/end"
    shifts: list[ShiftBlock]
    skus: list[SKU]
    baseline_revenue: float       # window baseline (no-event) revenue, for the index
    min_staff: int = 1
    max_staff: int = 6
    staff_throughput: float = 120.0   # max revenue one staffer serves per hour
    labour_budget_hours: int = 28
    inventory_budget: float = 400.0
    max_hours_extension: int = 3
    extension_revenue_per_hour: float = 0.0  # marginal demand $/h if extended


# ---------------------------------------------------------------------------
# Demo SKU + staffing catalogue (representative; tune freely).
# ---------------------------------------------------------------------------

_DEMO_SKUS: dict[str, list[SKU]] = {
    "cafe_roncesvalles": [
        SKU("pastel_de_nata", unit_price=3.5, unit_cost=1.2, supplier_max=120, units_per_revenue=0.18),
        SKU("sagres_case",    unit_price=60.0, unit_cost=42.0, supplier_max=8,   units_per_revenue=0.004),
        SKU("espresso_kg",    unit_price=80.0, unit_cost=28.0, supplier_max=6,   units_per_revenue=0.003),
    ],
    "parkdale_restaurant": [
        SKU("jerk_chicken_portion", unit_price=18.0, unit_cost=6.5, supplier_max=160, units_per_revenue=0.05),
        SKU("rum_punch_litre",      unit_price=22.0, unit_cost=7.0, supplier_max=40,  units_per_revenue=0.02),
        SKU("plantain_tray",        unit_price=9.0,  unit_cost=3.0, supplier_max=30,  units_per_revenue=0.01),
    ],
    "entertainment_boutique": [
        SKU("limited_tee",   unit_price=45.0, unit_cost=18.0, supplier_max=60, units_per_revenue=0.012),
        SKU("tote_bag",      unit_price=28.0, unit_cost=9.0,  supplier_max=80, units_per_revenue=0.015),
        SKU("enamel_pin",    unit_price=12.0, unit_cost=3.5,  supplier_max=120, units_per_revenue=0.02),
    ],
}

_DEMO_STAFFING: dict[str, dict] = {
    "cafe_roncesvalles":     {"min_staff": 1, "max_staff": 5, "staff_throughput": 130.0},
    "parkdale_restaurant":   {"min_staff": 2, "max_staff": 7, "staff_throughput": 180.0},
    "entertainment_boutique":{"min_staff": 1, "max_staff": 5, "staff_throughput": 150.0},
}


# ---------------------------------------------------------------------------
# Build a problem from a Signal forecast
# ---------------------------------------------------------------------------

def _group_into_shifts(
    points: list[dict],
    block_hours: int = 4,
) -> tuple[list[ShiftBlock], float]:
    """Group forecast hourly points (one event day) into shift blocks.

    Returns (shifts, baseline_revenue_total).
    Each ``point`` is a Signal hourly_forecast dict with predicted_revenue and
    base_revenue.
    """
    if not points:
        return [], 0.0

    points = sorted(points, key=lambda p: p["hour"])
    start = points[0]["hour"]
    end = points[-1]["hour"] + 1

    shifts: list[ShiftBlock] = []
    baseline_total = 0.0
    h = start
    while h < end:
        b_end = min(h + block_hours, end)
        block_points = [p for p in points if h <= p["hour"] < b_end]
        demand = sum(p.get("predicted_revenue", 0.0) for p in block_points)
        baseline_total += sum(p.get("base_revenue", 0.0) for p in block_points)
        shifts.append(
            ShiftBlock(
                key=f"{h:02d}-{b_end:02d}",
                start_hour=h,
                end_hour=b_end,
                demand_revenue=round(demand, 2),
                extendable=(b_end == end),
            )
        )
        h = b_end
    return shifts, round(baseline_total, 2)


def build_problem(
    business_id: str,
    forecast_points: list[dict],
    event_date: str,
    active_hours: list[int],
    labour_budget_hours: Optional[int] = None,
    inventory_budget: Optional[float] = None,
    min_staff: Optional[int] = None,
    max_staff: Optional[int] = None,
) -> OpsProblem:
    """Assemble an :class:`OpsProblem` from Signal output for one event day."""
    # Restrict to the event day + active-hour span (the window we staff for).
    lo, hi = (min(active_hours), max(active_hours) + 1) if active_hours else (0, 24)
    day_points = [
        p for p in forecast_points
        if p.get("date") == event_date and lo <= p.get("hour", -1) < hi
    ]
    shifts, baseline = _group_into_shifts(day_points)

    cfg = _DEMO_STAFFING.get(business_id, {})
    win_start = f"{event_date}T{lo:02d}:00"
    win_end_h = hi
    win_end = f"{event_date}T{win_end_h:02d}:00" if win_end_h < 24 else (
        f"{(datetime.strptime(event_date, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')}T00:00"
    )

    # Marginal demand if hours are extended: average per-hour demand of the
    # last (extendable) block.
    ext_rev = 0.0
    if shifts:
        last = shifts[-1]
        ext_rev = (last.demand_revenue / last.hours) if last.hours else 0.0

    return OpsProblem(
        business_id=business_id,
        event_window=f"{win_start}/{win_end}",
        shifts=shifts,
        skus=_DEMO_SKUS.get(business_id, _DEMO_SKUS["cafe_roncesvalles"]),
        baseline_revenue=baseline,
        # Real owner staffing constraints (derived from the owner's roster) take
        # precedence over the demo defaults when supplied.
        min_staff=min_staff if min_staff is not None else cfg.get("min_staff", 1),
        max_staff=max_staff if max_staff is not None else cfg.get("max_staff", 6),
        staff_throughput=cfg.get("staff_throughput", 120.0),
        labour_budget_hours=labour_budget_hours if labour_budget_hours is not None else 28,
        inventory_budget=inventory_budget if inventory_budget is not None else 400.0,
        extension_revenue_per_hour=round(ext_rev * 0.6, 2),  # extended hours capture less
    )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _prep_plan(problem: OpsProblem) -> tuple[dict[str, int], float, float]:
    """Allocate prep per SKU to cover expected demand within the inventory budget.

    Returns (prep_by_sku, inventory_spend, prepped_stock_value).
    Greedy by margin per dollar; this is also reused as the warm-start the
    MIP refines.
    """
    total_demand = sum(s.demand_revenue for s in problem.shifts)
    # Target units per SKU from its demand mix-share, capped by supplier_max.
    targets = {
        k.key: min(k.supplier_max, int(round(total_demand * k.units_per_revenue)))
        for k in problem.skus
    }
    # Spend greedily by gross margin per cost dollar until the budget is gone.
    order = sorted(
        problem.skus,
        key=lambda k: (k.unit_price - k.unit_cost) / max(k.unit_cost, 1e-6),
        reverse=True,
    )
    prep: dict[str, int] = {k.key: 0 for k in problem.skus}
    spend = 0.0
    for sku in order:
        for _ in range(targets[sku.key]):
            if spend + sku.unit_cost > problem.inventory_budget:
                break
            prep[sku.key] += 1
            spend += sku.unit_cost
    stock_value = sum(prep[k.key] * k.unit_price for k in problem.skus)
    return prep, round(spend, 2), round(stock_value, 2)


def _solution(
    problem: OpsProblem,
    staff_by_shift: dict[str, int],
    prep_by_sku: dict[str, int],
    hours_extension: int,
    captured: float,
    binding: list[str],
    solver: str,
) -> dict:
    idx = round(100.0 * captured / problem.baseline_revenue, 1) if problem.baseline_revenue > 0 else 0.0
    return {
        "business_id": problem.business_id,
        "event_window": problem.event_window,
        "staff_by_shift": staff_by_shift,
        "prep_by_sku": prep_by_sku,
        "hours_extension": hours_extension,
        "expected_captured_revenue_index": idx,
        "expected_captured_revenue": round(captured, 2),
        "binding_constraints": binding,
        "solver": solver,
        "labour_budget_hours": problem.labour_budget_hours,
        "inventory_budget": problem.inventory_budget,
    }


def _evaluate(
    problem: OpsProblem,
    staff_by_shift: dict[str, int],
    stock_value: float,
    hours_extension: int,
) -> tuple[float, list[str]]:
    """Compute captured revenue + which constraints bind, for a given plan."""
    labour_bound = inventory_bound = False
    captured = 0.0
    for s in problem.shifts:
        cap_capacity = staff_by_shift[s.key] * problem.staff_throughput * s.hours
        cap = min(s.demand_revenue, cap_capacity)
        if cap_capacity < s.demand_revenue - 1e-6:
            labour_bound = True
        captured += cap
    if hours_extension > 0:
        captured += problem.extension_revenue_per_hour * hours_extension

    # Stock can't sell more than prepped (value cap across the window).
    if stock_value < captured - 1e-6:
        captured = stock_value
        inventory_bound = True

    used_hours = sum(staff_by_shift[s.key] * s.hours for s in problem.shifts)
    if used_hours >= problem.labour_budget_hours:
        labour_bound = True

    binding: list[str] = []
    if labour_bound:
        binding.append("labour_budget")
    if inventory_bound:
        binding.append("inventory_budget")
    if not binding:
        binding.append("demand")  # plan fully meets demand — demand-bound
    return round(captured, 2), binding


# ---------------------------------------------------------------------------
# Greedy heuristic (always available; pure Python)
# ---------------------------------------------------------------------------

def greedy_solve(problem: OpsProblem) -> dict:
    prep, _spend, stock_value = _prep_plan(problem)

    # Start every shift at min staffing.
    staff = {s.key: problem.min_staff for s in problem.shifts}

    def used_hours() -> int:
        return sum(staff[s.key] * s.hours for s in problem.shifts)

    def marginal_gain(shift: ShiftBlock) -> float:
        cur_cap = min(shift.demand_revenue, staff[shift.key] * problem.staff_throughput * shift.hours)
        new_cap = min(shift.demand_revenue, (staff[shift.key] + 1) * problem.staff_throughput * shift.hours)
        return new_cap - cur_cap

    # Add staff to the highest marginal-gain shift while budget + caps allow.
    while used_hours() < problem.labour_budget_hours:
        best, best_gain = None, 1e-6
        for s in problem.shifts:
            if staff[s.key] >= problem.max_staff:
                continue
            if used_hours() + s.hours > problem.labour_budget_hours:
                continue
            g = marginal_gain(s)
            if g > best_gain:
                best, best_gain = s, g
        if best is None:
            break
        staff[best.key] += 1

    # Hours extension: only if the last block is still demand-bound and budget
    # allows another staffer-hour of capture.
    hours_extension = 0
    if problem.shifts and problem.extension_revenue_per_hour > 0:
        last = problem.shifts[-1]
        if last.extendable:
            while (
                hours_extension < problem.max_hours_extension
                and used_hours() + 1 <= problem.labour_budget_hours
            ):
                hours_extension += 1
                # extension consumes ~1 staffer-hour on the last block
                staff[last.key] = staff[last.key]  # capacity already counted via budget check
                break  # one pass keeps it conservative & deterministic

    captured, binding = _evaluate(problem, staff, stock_value, hours_extension)
    print("[Marquee] Ops optimizer: greedy heuristic (CPU fallback)", file=sys.stderr)
    return _solution(problem, staff, prep, hours_extension, captured, binding, "greedy")


# ---------------------------------------------------------------------------
# cuOpt native MIP path (GPU) — the genuine primary solver
# ---------------------------------------------------------------------------

def cuopt_solve(problem: OpsProblem) -> dict:
    """Solve the staffing + inventory MIP on the GPU via cuOpt's NATIVE API.

    This builds the SAME model as :func:`pulp_solve` — same decision variables,
    objective, and constraints — but expresses it directly as a cuOpt
    ``DataModel`` (sparse CSR constraint matrix + variable/row metadata) and
    solves it with ``cuopt.linear_programming.Solve``, which runs on the GPU.
    There is no real cuOpt PuLP plugin, so this native formulation is the only
    honest way to actually solve on cuOpt; the previous ``getSolver("CUOPT_CMD")``
    silently fell through to CBC while still labelling the result ``cuopt``.

    Variable layout (column index order, matching the CSR columns):
        staff[s]    j in [0, S)                integer, [min_staff, max_staff]
        prep[k]     S + k                       integer, [0, supplier_max]
        hours_ext   S + K                       integer, [0, max_hours_extension]
        cap[s]      S + K + 1 + j               continuous, [0, demand_revenue]

    Raises on any non-optimal status / solver error so :func:`solve` can fall
    back to CBC (and then greedy) with an HONEST label — a CBC solve is never
    reported as cuOpt.
    """
    if not CUOPT_AVAILABLE:
        raise RuntimeError("cuOpt linear_programming API not available")

    import numpy as np
    from cuopt.linear_programming import DataModel, Solve, SolverSettings

    shifts = problem.shifts
    skus = problem.skus
    S, K = len(shifts), len(skus)
    if S == 0:
        raise RuntimeError("no shifts to optimise")

    n = 2 * S + K + 1
    i_staff = lambda j: j
    i_prep = lambda k: S + k
    i_hours = S + K
    i_cap = lambda j: S + K + 1 + j

    # Constraint rows: (list[(col, coeff)], row_type, rhs).
    rows: list[tuple[list[tuple[int, float]], str, float]] = []
    for j, s in enumerate(shifts):
        # cap[s] <= demand_revenue[s]
        rows.append(([(i_cap(j), 1.0)], "L", float(s.demand_revenue)))
        # cap[s] - throughput*hours*staff[s] <= 0
        rows.append((
            [(i_cap(j), 1.0), (i_staff(j), -problem.staff_throughput * s.hours)],
            "L", 0.0,
        ))
    # sum(cap) - sum(prep[k]*unit_price[k]) <= 0  (can't sell more than prepped)
    rows.append((
        [(i_cap(j), 1.0) for j in range(S)]
        + [(i_prep(k), -skus[k].unit_price) for k in range(K)],
        "L", 0.0,
    ))
    # labour budget: sum(staff[s]*hours[s]) <= labour_budget_hours
    rows.append((
        [(i_staff(j), float(shifts[j].hours)) for j in range(S)],
        "L", float(problem.labour_budget_hours),
    ))
    # inventory budget: sum(prep[k]*unit_cost[k]) <= inventory_budget
    rows.append((
        [(i_prep(k), float(skus[k].unit_cost)) for k in range(K)],
        "L", float(problem.inventory_budget),
    ))

    # Assemble CSR.
    a_values: list[float] = []
    a_indices: list[int] = []
    a_offsets: list[int] = [0]
    for cols, _, _ in rows:
        for col, val in cols:
            a_indices.append(col)
            a_values.append(val)
        a_offsets.append(len(a_indices))
    row_types = [t for _, t, _ in rows]
    rhs = [b for _, _, b in rows]

    # Objective: maximise captured revenue (+ extension capture), minus the tiny
    # resource tie-break penalty (see EPS_RESOURCE) on labour-hours + inventory
    # spend so the minimal-resource optimum is chosen and matches CBC.
    obj = [0.0] * n
    for j in range(S):
        obj[i_cap(j)] = 1.0
        obj[i_staff(j)] = -EPS_RESOURCE * shifts[j].hours
    obj[i_hours] = problem.extension_revenue_per_hour
    for k in range(K):
        obj[i_prep(k)] = -EPS_RESOURCE * skus[k].unit_cost

    # Bounds + integrality.
    lb = [0.0] * n
    ub = [0.0] * n
    vtypes = ["C"] * n
    for j in range(S):
        lb[i_staff(j)] = float(problem.min_staff)
        ub[i_staff(j)] = float(problem.max_staff)
        vtypes[i_staff(j)] = "I"
    for k in range(K):
        ub[i_prep(k)] = float(skus[k].supplier_max)
        vtypes[i_prep(k)] = "I"
    ub[i_hours] = float(problem.max_hours_extension)
    vtypes[i_hours] = "I"
    for j in range(S):
        # cap is bounded above by demand anyway; a finite bound avoids the
        # solver's large-coefficient warning.
        ub[i_cap(j)] = max(float(shifts[j].demand_revenue), 1.0)

    dm = DataModel()
    dm.set_csr_constraint_matrix(
        np.array(a_values, dtype=np.float64),
        np.array(a_indices, dtype=np.int32),
        np.array(a_offsets, dtype=np.int32),
    )
    dm.set_constraint_bounds(np.array(rhs, dtype=np.float64))
    dm.set_row_types(np.array(row_types, dtype="<U1"))
    dm.set_objective_coefficients(np.array(obj, dtype=np.float64))
    dm.set_variable_lower_bounds(np.array(lb, dtype=np.float64))
    dm.set_variable_upper_bounds(np.array(ub, dtype=np.float64))
    dm.set_variable_types(np.array(vtypes, dtype="<U1"))
    dm.set_maximize(True)

    settings = SolverSettings()
    try:  # keep cuOpt's verbose solver chatter out of the demo logs
        settings.set_parameter("log_to_console", False)
    except Exception:
        pass

    solution = Solve(dm, settings)
    reason = solution.get_termination_reason()
    if reason != "Optimal":
        raise RuntimeError(f"cuOpt returned non-optimal status: {reason}")

    x = solution.get_primal_solution()
    staff_by_shift = {shifts[j].key: int(round(float(x[i_staff(j)]))) for j in range(S)}
    prep_by_sku = {skus[k].key: int(round(float(x[i_prep(k)]))) for k in range(K)}
    hours_extension = int(round(float(x[i_hours])))
    stock_value = sum(prep_by_sku[k.key] * k.unit_price for k in skus)
    captured, binding = _evaluate(problem, staff_by_shift, stock_value, hours_extension)
    print(
        f"[Marquee] Ops optimizer: MIP via cuOpt (native GPU API, "
        f"engine_solve={solution.get_solve_time():.4f}s)",
        file=sys.stderr,
    )
    return _solution(problem, staff_by_shift, prep_by_sku, hours_extension,
                     captured, binding, "cuopt")


# ---------------------------------------------------------------------------
# PuLP / CBC MIP path (CPU fallback)
# ---------------------------------------------------------------------------

def pulp_solve(problem: OpsProblem) -> dict:
    """Model in PuLP and solve with CBC on the CPU.

    This is the honest CPU fallback for the cuOpt native path. It builds the
    identical MIP and always solves with CBC — it does NOT attempt cuOpt (there
    is no real cuOpt PuLP backend; cuOpt is solved natively in
    :func:`cuopt_solve`). The result is always labelled ``pulp-cbc``.
    """
    if not PULP_AVAILABLE:
        raise RuntimeError("PuLP not installed")

    import pulp

    prob = pulp.LpProblem("ops_allocation", pulp.LpMaximize)

    # Decision vars.
    staff = {
        s.key: pulp.LpVariable(f"staff_{s.key}", lowBound=problem.min_staff,
                               upBound=problem.max_staff, cat="Integer")
        for s in problem.shifts
    }
    prep = {
        k.key: pulp.LpVariable(f"prep_{k.key}", lowBound=0, upBound=k.supplier_max, cat="Integer")
        for k in problem.skus
    }
    hours_ext = pulp.LpVariable("hours_extension", lowBound=0,
                                upBound=problem.max_hours_extension, cat="Integer")
    # Captured revenue per shift (continuous, bounded by demand + capacity).
    cap = {
        s.key: pulp.LpVariable(f"cap_{s.key}", lowBound=0) for s in problem.shifts
    }

    # Objective: maximise captured revenue (+ extension capture), minus the tiny
    # resource tie-break penalty (see EPS_RESOURCE) so the minimal-resource
    # optimum wins and this CBC plan matches the cuOpt native plan exactly.
    prob += (
        pulp.lpSum(cap.values())
        + problem.extension_revenue_per_hour * hours_ext
        - EPS_RESOURCE * pulp.lpSum(staff[s.key] * s.hours for s in problem.shifts)
        - EPS_RESOURCE * pulp.lpSum(prep[k.key] * k.unit_cost for k in problem.skus)
    )

    # Capture bounds.
    for s in problem.shifts:
        prob += cap[s.key] <= s.demand_revenue
        prob += cap[s.key] <= problem.staff_throughput * s.hours * staff[s.key]

    # Can't sell more than prepped stock value (aggregate).
    prob += pulp.lpSum(cap.values()) <= pulp.lpSum(
        prep[k.key] * k.unit_price for k in problem.skus
    )

    # Budgets.
    prob += pulp.lpSum(staff[s.key] * s.hours for s in problem.shifts) <= problem.labour_budget_hours
    prob += pulp.lpSum(prep[k.key] * k.unit_cost for k in problem.skus) <= problem.inventory_budget

    solver_name = "pulp-cbc"
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    # Guard against infeasible/unbounded models (e.g. min-staffing already
    # exceeds the labour budget): don't emit a degenerate zero-staff plan —
    # raise so solve() falls back to the greedy best-effort allocator.
    status = pulp.LpStatus.get(prob.status, "Unknown")
    if status != "Optimal":
        raise RuntimeError(f"{solver_name} returned non-optimal status: {status}")

    staff_by_shift = {k: int(round(v.value() or 0)) for k, v in staff.items()}
    prep_by_sku = {k: int(round(v.value() or 0)) for k, v in prep.items()}
    hours_extension = int(round(hours_ext.value() or 0))
    stock_value = sum(prep_by_sku[k.key] * k.unit_price for k in problem.skus)
    captured, binding = _evaluate(problem, staff_by_shift, stock_value, hours_extension)
    print(f"[Marquee] Ops optimizer: MIP via {solver_name}", file=sys.stderr)
    return _solution(problem, staff_by_shift, prep_by_sku, hours_extension, captured, binding, solver_name)


# ---------------------------------------------------------------------------
# Top-level solve + persistence
# ---------------------------------------------------------------------------

def solve(problem: OpsProblem) -> dict:
    """Solve with the best available backend; never raise (greedy is the floor).

    Backend chain cuOpt → PuLP/CBC → greedy; the active solver and the measured
    solve time are logged ``[Homecrowd][optimize] solver=… solve_ms=…`` and a
    ``[Homecrowd][perf]`` row is emitted so the optimizer shows up in PERF.md.
    """
    from marquee import perf

    with perf.timed("ops_optimizer", n=len(problem.shifts), path="greedy") as t:
        solution: dict | None = None

        # 1) cuOpt native (GPU) — the genuine primary. Only this path is ever
        #    labelled solver=cuopt, and only when it actually returns optimal.
        if CUOPT_AVAILABLE:
            try:
                solution = cuopt_solve(problem)
            except Exception as exc:
                print(
                    f"[Marquee] Ops optimizer: cuOpt native solve failed "
                    f"({exc.__class__.__name__}: {exc}); falling back to CBC",
                    file=sys.stderr,
                )
                solution = None

        # 2) PuLP/CBC (CPU) — honest fallback, labelled pulp-cbc (never cuopt).
        if solution is None and PULP_AVAILABLE:
            try:
                solution = pulp_solve(problem)
            except Exception as exc:
                print(
                    f"[Marquee] Ops optimizer: CBC MIP failed "
                    f"({exc.__class__.__name__}: {exc}); using greedy heuristic",
                    file=sys.stderr,
                )
                solution = None

        # 3) Greedy heuristic (pure Python) — always available floor.
        if solution is None:
            solution = greedy_solve(problem)

        t["path"] = solution.get("solver", "greedy")

    print(
        f"[Homecrowd][optimize] solver={solution.get('solver')} "
        f"binding={solution.get('binding_constraints')}",
        file=sys.stderr,
    )
    return solution


def _solutions_path(business_id: str) -> str:
    here = os.path.dirname(__file__)
    return os.path.join(here, "solutions", f"{business_id}.json")


def persist_solution(solution: dict) -> str:
    """Write the solution JSON where Cue can read its forecast/ops context."""
    path = _solutions_path(solution["business_id"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(solution, fh, indent=2)
    return path


def optimize_for_business(
    business_id: str,
    event_date: Optional[str] = None,
    active_hours: Optional[list[int]] = None,
    labour_budget_hours: Optional[int] = None,
    inventory_budget: Optional[float] = None,
    min_staff: Optional[int] = None,
    max_staff: Optional[int] = None,
    days: int = 7,
    forecast_points: Optional[list[dict]] = None,
) -> dict:
    """Run Signal, build the ops problem for the target event, solve, persist.

    Defaults to each business's demo event (matches Cue's DEMO_EVENTS window)
    when no event is supplied.

    ``forecast_points`` lets a caller that already holds a Signal forecast (e.g.
    the event-detail route, which reuses the dashboard's cached run) pass it in
    so we skip the internal ``run_signal``. This both avoids a redundant Signal
    pass and keeps the optimizer's numbers consistent with what the dashboard
    showed for the same event day. When omitted we run Signal at
    ``reference_date = event_date - 1`` as before.
    """
    from marquee.agents.signal import DEMO_UPCOMING_EVENTS, _to_json_dict, run_signal

    if business_id not in BUSINESSES:
        raise ValueError(f"unknown business_id: {business_id!r}")

    # Pick the strongest upcoming event affecting this business (demo default).
    if event_date is None or active_hours is None:
        candidates = [
            e for e in DEMO_UPCOMING_EVENTS
            if business_id in e.get("affects_businesses", [])
            and e.get("event_type") in ("major_sporting", "cultural_festival")
        ]
        chosen = candidates[0] if candidates else DEMO_UPCOMING_EVENTS[0]
        event_date = event_date or chosen["date"]
        active_hours = active_hours or chosen.get("active_hours", list(range(16, 24)))

    # Reuse the caller's forecast when it covers the event day; otherwise run
    # Signal ourselves (reference = day before the event).
    if forecast_points and any(p.get("date") == event_date for p in forecast_points):
        print(
            f"[Homecrowd][optimize] reusing caller forecast "
            f"({len(forecast_points)} pts) for {business_id} event_date={event_date}",
            file=sys.stderr,
        )
    else:
        ref = datetime.strptime(event_date, "%Y-%m-%d") - timedelta(days=1)
        result = run_signal(business_id, days=days, reference_date=ref)
        forecast_points = _to_json_dict(result)["hourly_forecast"]

    problem = build_problem(
        business_id, forecast_points, event_date, active_hours,
        labour_budget_hours=labour_budget_hours,
        inventory_budget=inventory_budget,
        min_staff=min_staff,
        max_staff=max_staff,
    )
    # Computed LIVE per request and held only in memory (the caller — Cue / the
    # event-detail route — caches it). We deliberately do NOT write a solution
    # file here: a stale on-disk JSON can misrepresent which solver actually ran
    # (a credibility risk for the demo). Only the live solver's output is ever
    # surfaced. The CLI may still persist on request via --out.
    return solve(problem)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m marquee.optimize.ops_optimizer",
        description="Cue ops optimizer — staffing + inventory allocation (cuOpt/PuLP/greedy)",
    )
    p.add_argument("--business", choices=list(BUSINESSES.keys()), default="cafe_roncesvalles")
    p.add_argument("--labour-budget", type=int, default=None, help="Labour-hours budget")
    p.add_argument("--inventory-budget", type=float, default=None, help="Inventory spend budget ($)")
    p.add_argument("--event-date", default=None, help="YYYY-MM-DD (default: demo event)")
    p.add_argument("--out", default=None, help="Also write solution JSON here")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    solution = optimize_for_business(
        args.business,
        event_date=args.event_date,
        labour_budget_hours=args.labour_budget,
        inventory_budget=args.inventory_budget,
    )
    out = json.dumps(solution, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(out)
    print(out)


if __name__ == "__main__":
    main()
