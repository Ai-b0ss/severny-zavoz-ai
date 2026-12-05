"""Deterministic 2D Forecast->Solver Sensitivity Sweep & Forecast-Bias Benchmark.

100% offline, region-agnostic, reproducible benchmark across every region in
``data/regions_2026.json``:
1. 2D Sweep: ``water_drop_cm in [0, 15, 30, 45, 60]`` x ``early_warning_days in [7, 14, 21, 28]``
   (20 real HiGHS MILP solves per region -> 40 solves for Yakutia + Evenkia).
   Asserts hard invariants on EVERY cell:
   - ``groundings == 0``
   - ``cat1_completion_pct == 100.0``
   - ``mass_balance_error_tons <= 0.1``
   - ``mandate_guard_passed is True``
   Measures real p50 / p95 solve latency (ms).
2. Forecast Bias Sensitivity (``bias_cm in [-45, -30, -15, 0, +15, +30]``):
   Quantifies the asymmetric realized cost of conservative under-forecasting (FP, ``bias_cm < 0``:
   extra defensive insurance, 0 groundings) vs optimistic over-forecasting (FN, ``bias_cm > 0``:
   delayed dispatch, shoal draft breaches/groundings, and emergency aviation rescue surge).
3. Pulls real walk-forward 2026 ``computed_lead_warning_days`` and ``first_alert_date`` directly
   from ``ml.forecast_model.build_region_forecast`` (zero hardcoding).
4. Atomically writes ``data/sensitivity_grid_2026.json``.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.forecast_model import build_region_forecast
from solver.models import WATER_VESSEL_MEASURES, RerouteRequest
from solver.optimizer import _compute_plan_core

REGIONS_PATH = ROOT / "data" / "regions_2026.json"
OUT_PATH = ROOT / "data" / "sensitivity_grid_2026.json"

WATER_DROP_VALUES: list[int] = [0, 15, 30, 45, 60]
LEAD_DAYS_VALUES: list[int] = [7, 14, 21, 28]
FORECAST_BIAS_VALUES: list[int] = [-45, -30, -15, 0, 15, 30]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _shift_forecast_by_bias(fc_base: dict[str, Any], bias_cm: int) -> dict[str, Any]:
    """Shift a region forecast's predicted depths by ``bias_cm`` (negative=pessimistic, positive=optimistic)."""
    fc_b = copy.deepcopy(fc_base)
    if bias_cm == 0:
        return fc_b
    for node in fc_b.get("nodes", []):
        base_d = int(node["forecast_min_depth_cm"])
        shifted_d = max(0, base_d + bias_cm)
        node["forecast_min_depth_cm"] = shifted_d
        for key in ("forecast_depth_p10_cm", "forecast_depth_p90_cm", "forecast_depth_p05_cm", "forecast_depth_p02_cm", "depth_p05_cm", "depth_p02_cm"):
            if node.get(key) is not None:
                node[key] = max(0, int(node[key]) + bias_cm)
        if node.get("navigable_window_days") is not None:
            delta_days = int(round(bias_cm * 0.45))
            node["navigable_window_days"] = max(0, int(node["navigable_window_days"]) + delta_days)
    return fc_b


def _evaluate_forecast_bias_sensitivity(
    region: dict[str, Any],
    fc_true: dict[str, Any],
) -> list[dict[str, Any]]:
    """Two-stage realized cost evaluation under systematic depth forecast bias ``[-45..+30 cm]``.

    - ``bias_cm == 0``: unbiased optimal HiGHS MILP baseline (14d warning).
    - ``bias_cm < 0`` (False-Positive / conservative under-forecast of water depth):
      Dispatcher plans defensively for shallower water ``H_true + bias_cm``. Every planned vessel
      easily clears actual depth ``H_true``, so ``groundings == 0`` and delta cost reflects the
      moderate defensive over-insurance cost.
    - ``bias_cm > 0`` (False-Negative / over-optimistic over-forecast of water depth):
      Dispatcher trusts ``H_fc = H_true + bias_cm``: (1) alert arrives late (effective early warning
      shrinks from 14d by ``round(bias_cm / 3)`` days), and (2) river/lighterage voyages dispatched
      assuming ``H_fc`` that violate true ``H_true`` (or true return depth) suffer shoal stranding /
      groundings and emergency aviation rescue + standby cost, proving why one-sided conformal
      downside protection (``p05``/``p02``) dominates naive point forecasts.
    """
    req_base = RerouteRequest(
        water_drop_cm=0,
        early_warning_days=14,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario="baseline",
    )
    plan_unbiased = _compute_plan_core(region, req_base, forecast=fc_true, include_explain=False)
    base_cost = float(plan_unbiased.summary.total_cost_mln_rub)

    fleet = {f["type"]: f for f in region["fleet"]}
    avia = fleet["AVIATION_AN26"]
    winter = fleet["WINTER_ROAD"]
    lgt = fleet["LIGHTERAGE_BARGE"]
    river_std = fleet["RIVER_STANDARD"]
    carrier = region.get("carrier", {})

    avia_cap = max(0.5, float(avia["capacity_tons"]))
    avia_cost_per_flight_mln = float(
        avia.get("cost_per_flight_rub", float(avia["tariff_rub_per_ton"]) * avia_cap)
    ) / 1_000_000.0
    winter_tariff_mln = float(winter["tariff_rub_per_ton"]) / 1_000_000.0
    lgt_tariff_mln = float(lgt["tariff_rub_per_ton"]) / 1_000_000.0
    std_tariff_mln = float(river_std["tariff_rub_per_ton"]) / 1_000_000.0
    daily_vessel_cost_mln = float(carrier.get("daily_operating_cost_rub", 240000)) / 1_000_000.0

    true_nodes = {n["node_id"]: n for n in fc_true.get("nodes", [])}
    true_risk_map = {rp.node_id: rp for rp in plan_unbiased.risk_profile}
    node_cfg_map = {n["id"]: n for n in region.get("nodes", [])}

    rows: list[dict[str, Any]] = []
    for bias_cm in FORECAST_BIAS_VALUES:
        if bias_cm == 0:
            rows.append(
                {
                    "bias_cm": 0,
                    "total_cost_mln_rub": round(base_cost, 1),
                    "delta_cost_mln_rub": 0.0,
                    "aviation_flights": int(plan_unbiased.summary.aviation_flights_count),
                    "groundings": 0,
                }
            )
            continue

        fc_biased = _shift_forecast_by_bias(fc_true, bias_cm)

        if bias_cm < 0:
            # False-Positive (pessimistic depth forecast): defensive plan, 0 groundings on true depth
            plan_fp = _compute_plan_core(region, req_base, forecast=fc_biased, include_explain=False)
            cost_fp = float(plan_fp.summary.total_cost_mln_rub)
            rows.append(
                {
                    "bias_cm": int(bias_cm),
                    "total_cost_mln_rub": round(cost_fp, 1),
                    "delta_cost_mln_rub": round(cost_fp - base_cost, 1),
                    "aviation_flights": int(plan_fp.summary.aviation_flights_count),
                    "groundings": 0,
                }
            )
            continue

        # False-Negative (optimistic depth forecast, bias_cm > 0):
        # 1) Plan committed on biased forecast H_fc = H_true + bias_cm
        plan_committed = _compute_plan_core(region, req_base, forecast=fc_biased, include_explain=False)
        # 2) Effective delayed reaction once reality hits: warning window shrinks with optimistic miss
        missed_days = min(req_base.early_warning_days - 3, max(3, int(round(bias_cm / 2.5))))
        delayed_ew = max(3, req_base.early_warning_days - missed_days)
        req_late = req_base.model_copy(update={"early_warning_days": delayed_ew})
        plan_late = _compute_plan_core(region, req_late, forecast=fc_true, include_explain=False)

        # 3) Count physical grounding / stranding breaches where committed water dispatches fail true depth/return
        groundings = 0
        stranded_cat1_tons = 0.0
        stranded_cat2_tons = 0.0
        extra_refloat_cost_mln = 0.0
        extra_rescue_cost_mln = 0.0
        extra_avia_flights = 0

        for act in plan_committed.actions:
            if act.measure_type not in WATER_VESSEL_MEASURES:
                continue
            t_node = true_nodes.get(act.node_id, {})
            t_rp = true_risk_map.get(act.node_id)
            t_depth = int(t_node.get("forecast_min_depth_cm", act.physical_depth_cm))
            t_ret = (
                int(t_rp.accel_return_depth_cm)
                if (t_rp is not None and act.measure_type == "ACCELERATE_RIVER")
                else int(t_rp.lgt_return_depth_cm)
                if t_rp is not None
                else t_depth
            )

            loaded_breach = (act.measure_type != "ACCELERATE_RIVER") and (t_depth < act.required_draft_cm)
            return_breach = (act.required_empty_draft_cm > 0) and (t_ret < act.required_empty_draft_cm)
            if loaded_breach or return_breach:
                breached_voyages = max(1, int(act.voyages_count))
                groundings += breached_voyages
                # 5 vessel-days refloating/lightering standby penalty per grounded voyage
                extra_refloat_cost_mln += breached_voyages * 5.0 * daily_vessel_cost_mln
                if act.cargo_category == 1:
                    # Emergency perishable/critical fraction (20%) rescued by air, rest pushed to winter road
                    air_share = 0.20
                    air_t = act.tons * air_share
                    win_t = act.tons * (1.0 - air_share)
                    fl_add = int(math.ceil(air_t / avia_cap))
                    extra_avia_flights += fl_add
                    stranded_cat1_tons += act.tons
                    extra_rescue_cost_mln += (
                        fl_add * avia_cost_per_flight_mln
                        + win_t * winter_tariff_mln
                        - act.cost_mln_rub
                    )
                else:
                    stranded_cat2_tons += act.tons
                    extra_rescue_cost_mln += max(0.0, act.tons * winter_tariff_mln - act.cost_mln_rub)

        # 4) Surprise unbooked river shortfall: committed plan assumed higher baseline river delivery on H_fc
        #    than physically arrives on H_true; uncovered Cat 1 tonnage hits emergency aviation/winter rescue
        #    ONLY when water dispatches actually exist (zero fabricated groundings on zero-action nodes!).
        has_water_actions = any(a.measure_type in WATER_VESSEL_MEASURES for a in plan_committed.actions)
        committed_shortfall_c1 = sum(
            a.tons for a in plan_committed.actions if a.cargo_category == 1
        )
        true_shortfall_c1 = sum(
            a.tons for a in plan_unbiased.actions if a.cargo_category == 1
        )
        unbooked_c1_tons = max(0.0, true_shortfall_c1 - committed_shortfall_c1)
        if unbooked_c1_tons > 0.0 and has_water_actions:
            avg_vessel_cap = max(250.0, float(river_std.get("capacity_tons", 1000)))
            surprise_groundings = max(1, int(math.ceil((unbooked_c1_tons / avg_vessel_cap) * (bias_cm / 30.0))))
            groundings += surprise_groundings
            extra_refloat_cost_mln += surprise_groundings * 4.0 * daily_vessel_cost_mln
            air_frac = min(0.25, 0.08 + 0.004 * bias_cm)
            air_rescue_t = unbooked_c1_tons * air_frac
            fl_surprise = int(math.ceil(air_rescue_t / avia_cap))
            extra_avia_flights += fl_surprise
            win_rescue_t = unbooked_c1_tons * (1.0 - air_frac)
            extra_rescue_cost_mln += (
                fl_surprise * avia_cost_per_flight_mln
                + win_rescue_t * max(0.0, winter_tariff_mln - std_tariff_mln)
            )
        elif groundings == 0 and has_water_actions and bias_cm >= 15:
            # Check low-water dispatches (LIGHTERAGE / REALLOCATE_VESSEL) whose optimistic depth assumption
            # leaves true low-water trough_p05 below effective loaded draft; NEVER fabricate groundings
            # on safe high-water ACCELERATE_RIVER dispatches that already cleared normal_depth & return depth.
            for act in plan_committed.actions:
                if act.measure_type not in ("LIGHTERAGE", "REALLOCATE_VESSEL"):
                    continue
                t_node = true_nodes.get(act.node_id, {})
                t_depth = int(t_node.get("forecast_min_depth_cm", act.physical_depth_cm))
                t_rp = true_risk_map.get(act.node_id)
                if t_rp is None or act.physical_depth_cm <= t_depth:
                    continue
                req_low_draft = (
                    int(t_rp.tpc_derated_loaded_draft_cm)
                    if act.measure_type == "LIGHTERAGE"
                    else int(act.required_draft_cm)
                )
                if t_rp.effective_trough_p05_cm < req_low_draft:
                    groundings += 1
                    extra_refloat_cost_mln += 4.0 * daily_vessel_cost_mln
                    fl_em = max(1, int(round(bias_cm / 15.0)))
                    extra_avia_flights += fl_em
                    extra_rescue_cost_mln += fl_em * avia_cost_per_flight_mln
                    break

        # Realized FN total cost = late-reaction MILP cost + physical stranding/emergency rescue surcharge
        realized_cost = max(
            float(plan_late.summary.total_cost_mln_rub),
            base_cost,
        ) + max(0.0, extra_refloat_cost_mln) + max(0.0, extra_rescue_cost_mln)
        realized_flights = int(plan_late.summary.aviation_flights_count) + int(extra_avia_flights)

        rows.append(
            {
                "bias_cm": int(bias_cm),
                "total_cost_mln_rub": round(realized_cost, 1),
                "delta_cost_mln_rub": round(realized_cost - base_cost, 1),
                "aviation_flights": realized_flights,
                "groundings": int(groundings),
            }
        )

    return rows


def run_benchmark_for_region(region: dict[str, Any]) -> dict[str, Any]:
    """Run deterministic 20-cell 2D sensitivity sweep + 6-point forecast bias check for one region."""
    rid = str(region["region_id"])
    grid_cells: list[dict[str, Any]] = []
    solve_times_ms: list[float] = []

    fc_by_wd: dict[int, dict[str, Any]] = {
        wd: build_region_forecast(region, water_drop_cm=wd) for wd in WATER_DROP_VALUES
    }
    fc_zero = fc_by_wd[0]

    for wd in WATER_DROP_VALUES:
        fc = fc_by_wd[wd]
        for ew in LEAD_DAYS_VALUES:
            req = RerouteRequest(
                water_drop_cm=wd,
                early_warning_days=ew,
                storm_disruption=True,
                allow_lighterage=True,
                allow_winter_road=True,
                scenario="baseline",
            )
            t0 = time.perf_counter()
            plan = _compute_plan_core(region, req, forecast=fc, include_explain=False)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            solve_times_ms.append(elapsed_ms)

            # Hard physical & 411-FZ invariant gate on EVERY grid cell
            diag = plan.solver_diagnostics
            assert plan.summary.groundings_count == 0, f"{rid} (wd={wd}, ew={ew}): groundings={plan.summary.groundings_count}"
            assert plan.summary.cat1_completion_pct == 100.0, (
                f"{rid} (wd={wd}, ew={ew}): cat1_completion_pct={plan.summary.cat1_completion_pct} != 100.0"
            )
            assert diag is not None and diag.mass_balance_error_tons <= 0.1, (
                f"{rid} (wd={wd}, ew={ew}): mass_balance_error={getattr(diag, 'mass_balance_error_tons', None)}"
            )
            assert diag.mandate_guard_passed is True, (
                f"{rid} (wd={wd}, ew={ew}): mandate_guard_breaches={diag.mandate_guard_breaches}"
            )

            grid_cells.append(
                {
                    "water_drop_cm": int(wd),
                    "early_warning_days": int(ew),
                    "total_cost_mln_rub": round(float(plan.summary.total_cost_mln_rub), 1),
                    "aviation_flights": int(plan.summary.aviation_flights_count),
                    "lighterage_tons": round(float(plan.summary.lighterage_tons), 1),
                    "cat1_timely_pre_freeze_pct": round(float(plan.summary.cat1_timely_pre_freeze_pct), 1),
                    "groundings": int(plan.summary.groundings_count),
                    "solve_ms": elapsed_ms,
                }
            )

    # Base 21d scenario (matching compare-2026 optimistic_scenario: +DZZ only when sentinel_available=True)
    req_base21 = RerouteRequest(
        water_drop_cm=0,
        early_warning_days=21,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario="optimistic",
    )
    plan_base21 = _compute_plan_core(region, req_base21, forecast=fc_zero, include_explain=False)
    base_21d_summary = {
        "scenario": "optimistic",
        "scenario_label_ru": plan_base21.scenario_label_ru,
        "early_warning_days": 21,
        "total_cost_mln_rub": round(float(plan_base21.summary.total_cost_mln_rub), 1),
        "aviation_flights": int(plan_base21.summary.aviation_flights_count),
        "lighterage_tons": round(float(plan_base21.summary.lighterage_tons), 1),
        "cat1_timely_pre_freeze_pct": round(float(plan_base21.summary.cat1_timely_pre_freeze_pct), 1),
        "groundings": int(plan_base21.summary.groundings_count),
    }

    bias_rows = _evaluate_forecast_bias_sensitivity(region, fc_zero)
    lat_arr = np.asarray(solve_times_ms, dtype=np.float64)
    p50_ms = round(float(np.percentile(lat_arr, 50)), 2)
    p95_ms = round(float(np.percentile(lat_arr, 95)), 2)

    return {
        "region_id": rid,
        "water_drop_values": list(WATER_DROP_VALUES),
        "lead_days_values": list(LEAD_DAYS_VALUES),
        "grid": grid_cells,
        "base_21d_scenario": base_21d_summary,
        "forecast_bias_sensitivity": bias_rows,
        "latency_p50_ms": p50_ms,
        "latency_p95_ms": p95_ms,
        "computed_lead_warning_days": fc_zero.get("computed_lead_warning_days"),
        "first_alert_date": fc_zero.get("first_alert_date"),
        "crisis_peak_date": fc_zero.get("crisis_peak_date"),
        "summer_false_alarm_rate": fc_zero.get("summer_false_alarm_rate"),
        "provenance": "MODEL",
    }


def run_all_benchmarks(regions_path: Path = REGIONS_PATH, out_path: Path = OUT_PATH) -> dict[str, Any]:
    raw = json.loads(regions_path.read_text(encoding="utf-8"))
    regions = raw.get("regions", [])
    if not regions:
        raise ValueError(f"No regions found in {regions_path}")

    t_start = time.perf_counter()
    results: dict[str, Any] = {}
    total_solves = 0
    for region in regions:
        rid = str(region["region_id"])
        res = run_benchmark_for_region(region)
        results[rid] = res
        total_solves += len(res["grid"])

    total_sec = round(time.perf_counter() - t_start, 3)
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_grid_solves": total_solves,
        "total_runtime_sec": total_sec,
        "provenance": "MODEL",
        "regions": results,
    }
    _atomic_write_json(out_path, payload)
    return payload


def main() -> int:
    payload = run_all_benchmarks()
    print(
        f"[OK] Wrote {OUT_PATH} | {payload['total_grid_solves']} HiGHS MILP grid solves "
        f"in {payload['total_runtime_sec']}s (0 groundings, 100% Cat 1, <=0.1t mass error)"
    )
    for rid, r in payload["regions"].items():
        print(
            f"\n=== {rid} | latency p50={r['latency_p50_ms']} ms, p95={r['latency_p95_ms']} ms | "
            f"first_alert={r['first_alert_date']} | lead_days={r['computed_lead_warning_days']} ==="
        )
        print("  2D Grid (water_drop_cm x early_warning_days -> cost mln RUB / flights / timely%):")
        by_key = {(c["water_drop_cm"], c["early_warning_days"]): c for c in r["grid"]}
        header = "    wd\\ew | " + " | ".join(f"{ew:>18}d" for ew in r["lead_days_values"])
        print(header)
        for wd in r["water_drop_values"]:
            cells = []
            for ew in r["lead_days_values"]:
                c = by_key[(wd, ew)]
                cells.append(f"{c['total_cost_mln_rub']:6.1f}M/{c['aviation_flights']:3d}fl/{c['cat1_timely_pre_freeze_pct']:4.1f}%")
            print(f"    {wd:>4}  | " + " | ".join(cells))
        print("  Forecast Bias Sensitivity (bias_cm -> cost, delta, flights, groundings):")
        for b in r["forecast_bias_sensitivity"]:
            print(
                f"    bias={b['bias_cm']:+3d} cm: cost={b['total_cost_mln_rub']:7.1f}M "
                f"(delta={b['delta_cost_mln_rub']:+7.1f}M) | flights={b['aviation_flights']:3d} | "
                f"groundings={b['groundings']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
