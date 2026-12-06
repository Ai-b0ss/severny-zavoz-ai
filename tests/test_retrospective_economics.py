"""Retrospective 2026: scenario semantics, failed-trip accounting and the same-methodology comparison basis."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from solver import rolling
from solver.lp_engine import (
    DAILY_HORIZON_DAYS,
    ROLLING_RISK_QUANTILE_MAX,
    ROLLING_RISK_QUANTILE_MIN,
    Shipment,
    _passage_with_return,
    _segment_lookup_maps,
)
from solver.models import RerouteAction
from solver.optimizer import compare_2026_retrospective

ROOT = Path(__file__).resolve().parents[1]
REGIONS = {
    r["region_id"]: r for r in json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))["regions"]
}


@pytest.fixture(scope="module")
def compares() -> dict[str, dict[str, Any]]:
    return {rid: compare_2026_retrospective(region) for rid, region in REGIONS.items()}


# ---------------------------------------------------------------------------
# Strict 14-day primary horizon (zero 21-day scenario) & full-season causality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("region_id", sorted(REGIONS))
def test_primary_14_day_scenario_is_causal_and_bans_21_day(region_id: str, compares) -> None:
    region = REGIONS[region_id]
    nav_start = date.fromisoformat(region["historical_2026"]["navigation_start_date"])
    assert rolling.scenario_switch_date(region, 14) == nav_start
    assert rolling.scenario_switch_date(region, 7) == nav_start
    with pytest.raises(ValueError):
        rolling.scenario_switch_date(region, 21)
    with pytest.raises(ValueError):
        rolling.scenario_outcome(region, 21)

    cmp = compares[region_id]
    assert cmp["primary_horizon_days"] == DAILY_HORIZON_DAYS
    assert ROLLING_RISK_QUANTILE_MIN <= cmp["rolling_risk_quantile"] <= ROLLING_RISK_QUANTILE_MAX
    assert set(cmp["scenario_runs"]) == {"baseline"}
    assert "optimistic_scenario" not in cmp
    assert cmp["scenario_runs"]["baseline"]["switch_date"] == nav_start.isoformat()
    assert cmp["baseline_scenario"]["request"]["early_warning_days"] == 14
    serialized = json.dumps(cmp, ensure_ascii=False)
    assert "21 сут" not in serialized
    assert "21 день" not in serialized


@pytest.mark.parametrize("region_id", sorted(REGIONS))
def test_retrospective_14d_economics_positive_k1_k2_total_and_safe(region_id: str, compares) -> None:
    """Symmetric full-season 14d retrospective delivers K1 > 0, K2 > 0, Total > 0, 0 groundings, 100% Cat-1."""
    cmp = compares[region_id]
    sq = cmp["status_quo_2026"]
    run = cmp["scenario_runs"]["baseline"]
    d = cmp["deltas"]
    summary = cmp["baseline_scenario"]["summary"]
    diag = cmp["baseline_scenario"]["solver_diagnostics"]

    assert d["carrier_k1_saving_baseline_mln_rub"] > 0.0, f"{region_id}: expected K1 > 0"
    assert d["budget_k2_saving_baseline_mln_rub"] > 0.0, f"{region_id}: expected K2 > 0"
    assert d["baseline_cost_saving_mln_rub"] > 0.0, f"{region_id}: expected Total > 0"
    assert run["failed_trips_loaded"] <= 0.55 * sq["failed_trips_loaded"], (
        f"{region_id}: expected substantial loaded-leg failure reduction "
        f"(ML={run['failed_trips_loaded']} vs SQ={sq['failed_trips_loaded']})"
    )
    assert run["idle_vessel_days"] < sq["idle_vessel_days"]
    assert summary["groundings_count"] == 0
    assert summary["unmet_tons"] == pytest.approx(0.0, abs=1e-4)
    assert summary["cat1_completion_pct"] == pytest.approx(100.0)
    assert diag["mass_balance_error_tons"] == pytest.approx(0.0, abs=1e-4)
    assert diag["mandate_guard_passed"] is True


def test_status_quo_snapshots_monotone() -> None:
    """Status quo snapshots are monotone: nothing undelivered appears from nowhere."""
    region = REGIONS["yakutia_2026"]
    disruption = date.fromisoformat(region["historical_2026"]["disruption_date"])
    probe = disruption - timedelta(days=14)
    _, run = rolling._status_quo_run(region)
    before = run.snapshots[probe.isoformat()]
    earlier = run.snapshots[(probe - timedelta(days=1)).isoformat()]
    assert sum(before.demand.values()) <= sum(earlier.demand.values()) + sum(t for _, _, t in before.returning) + 1e-6
    assert before.idle_vessel_days >= earlier.idle_vessel_days


# ---------------------------------------------------------------------------
# Failed trips: no cargo lost, freight paid once, idle time instead of a second freight bill
# ---------------------------------------------------------------------------


def _ctx_with_depth(monkeypatch: pytest.MonkeyPatch, depth_by_date: dict[date, float]) -> rolling._SeasonContext:
    region = REGIONS["yakutia_2026"]
    ctx = rolling._season_context(region)

    def _fake_depth(segment, passage_date, bulletin, max_age):
        return depth_by_date.get(passage_date, 400.0), "FACT_2026"

    monkeypatch.setattr(rolling, "_actual_depth", _fake_depth)
    return ctx


def _trip(ctx: rolling._SeasonContext, dep: date) -> rolling._Trip:
    node = REGIONS["yakutia_2026"]["nodes"][0]
    segs = list(ctx.routes[node["id"]].values())
    out = tuple(
        {"segment_id": s["segment_id"], "date": (dep + timedelta(days=int(s["transit_offset_days"]))).isoformat(),
         "depth_p05_cm": 300.0, "required_cm": 290.0}
        for s in segs
    )
    ret = tuple(
        {"segment_id": s["segment_id"], "date": (dep + timedelta(days=20 - int(s["transit_offset_days"]))).isoformat(),
         "depth_p05_cm": 300.0, "required_cm": 140.0, "binding": True}
        for s in reversed(segs)
    )
    sh = Shipment(node["id"], 1, "RIVER_STANDARD", 2100.0, 2100.0 * 18000.0, dep, dep + timedelta(days=9), 1.0, out, ret)
    return rolling._Trip(shipment=sh, voyages=rolling._trip_voyages(ctx, sh))


def test_loaded_leg_failure_returns_cargo_and_charges_idle_time_not_freight(monkeypatch: pytest.MonkeyPatch) -> None:
    dep = date(2026, 8, 3)
    first_check = dep + timedelta(days=1)
    ctx = _ctx_with_depth(monkeypatch, {first_check: 230.0})
    state = rolling._SeasonState(demand={("yana_bar", 1): 0.0})
    trip = _trip(ctx, dep)
    state.pending.append(trip)
    rolling._advance_trips(ctx, state, first_check)

    assert state.failed_outbound == 1 and state.failed_return == 0
    assert state.delivered == []  # no freight for an aborted trip
    assert state.pending == []
    assert len(state.returning) == 1
    avail, key, tons = state.returning[0]
    assert key == ("yana_bar", 1) and tons == pytest.approx(2100.0)  # cargo is not lost
    assert avail == first_check + timedelta(days=1)  # back at the origin after offset days
    loading = float(ctx.fleet["RIVER_STANDARD"]["loading_days"])
    assert state.idle_vessel_days == pytest.approx(trip.voyages * (2 * 1 + loading))

    rolling._release_returning(state, avail)
    assert state.demand[("yana_bar", 1)] == pytest.approx(2100.0)


def test_empty_return_failure_keeps_cargo_delivered(monkeypatch: pytest.MonkeyPatch) -> None:
    dep = date(2026, 7, 14)
    trip_probe = None
    ctx = _ctx_with_depth(monkeypatch, {})
    trip_probe = _trip(ctx, dep)
    first_ret = date.fromisoformat(str(trip_probe.shipment.return_passage_checks[0]["date"]))
    # Water below the empty draft for 4 days, then recovers.
    shallow = {first_ret + timedelta(days=i): 130.0 for i in range(4)}
    ctx = _ctx_with_depth(monkeypatch, shallow)
    state = rolling._SeasonState(demand={("yana_bar", 1): 0.0})
    trip = _trip(ctx, dep)
    state.pending.append(trip)
    for i in range(0, 30):
        rolling._advance_trips(ctx, state, dep + timedelta(days=i))

    assert state.failed_outbound == 0 and state.failed_return == 1
    assert [s.tons for s in state.delivered] == [pytest.approx(2100.0)]  # delivered exactly once
    assert state.returning == [] and state.demand[("yana_bar", 1)] == 0.0
    assert state.idle_vessel_days == pytest.approx(trip.voyages * 4)


@pytest.mark.parametrize("region_id", sorted(REGIONS))
def test_season_mass_balance_and_single_freight(region_id: str, compares) -> None:
    region = REGIONS[region_id]
    for warning in (7, 14):
        outcome = rolling.scenario_outcome(region, warning)
        delivered_freight = sum(s.cost_rub for s in outcome.result.shipments if s.mode != "UNMET_DEMAND")
        assert outcome.freight_rub == pytest.approx(delivered_freight)
        planned = sum(float(n["demand_cat1_tons"]) + float(n["demand_cat2_tons"]) for n in region["nodes"])
        carried = sum(s.tons for s in outcome.result.shipments)
        assert carried == pytest.approx(planned, abs=0.5)
    summary = compares[region_id]["baseline_scenario"]["summary"]
    assert summary["delivered_tons"] + summary["unmet_tons"] == pytest.approx(summary["total_planned_tons"], abs=0.5)


@pytest.mark.parametrize("region_id", sorted(REGIONS))
def test_already_delivered_counts_each_dispatched_trip_once(region_id: str) -> None:
    """F19 at the decision date: a delivered trip still on its empty return is not paid twice."""
    region = REGIONS[region_id]
    disruption = date.fromisoformat(region["historical_2026"]["disruption_date"])
    as_of = disruption - timedelta(days=DAILY_HORIZON_DAYS)
    delivered, cost_rub = rolling.get_already_delivered(region, as_of)
    _, run = rolling._status_quo_run(region)
    snapshot = run.snapshots[as_of.isoformat()]
    counted = list(snapshot.delivered) + [t.shipment for t in snapshot.pending if not t.delivered]
    assert len(counted) > 0
    assert len({id(sh) for sh in counted}) == len(counted)
    assert sum(sh.tons for sh in counted) == pytest.approx(sum(delivered.values()), abs=0.5)
    tariffs = {f["type"]: float(f["tariff_rub_per_ton"]) for f in region["fleet"]}
    freight = sum(sh.tons * tariffs[sh.mode] / sh.load_fraction for sh in counted)
    rate = float(region.get("carrier", {}).get("demurrage_rate_rub_per_day", rolling.DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY))
    assert cost_rub == pytest.approx(freight + snapshot.idle_vessel_days * rate, rel=1e-9)


@pytest.mark.parametrize("region_id", sorted(REGIONS))
def test_retrospective_respects_seasonal_barge_pool(region_id: str, compares) -> None:
    cap = next(f for f in REGIONS[region_id]["fleet"] if f["type"] == "LIGHTERAGE_BARGE")["max_seasonal_capacity_tons"]
    for key in ("baseline",):
        assert compares[region_id]["scenario_runs"][key]["lighterage_tons"] <= cap + 1.0
    assert compares[region_id]["status_quo_2026"]["lighterage_tons"] <= cap + 1.0


# ---------------------------------------------------------------------------
# One methodology for the plan and its comparison basis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("region_id", sorted(REGIONS))
def test_comparison_basis_is_symmetric(region_id: str, compares) -> None:
    cmp = compares[region_id]
    d = cmp["deltas"]
    sq = cmp["status_quo_2026"]
    assert "статус-кво" in d["cost_comparison_basis_ru"]
    assert d["status_quo_total_cost_mln_rub"] == pytest.approx(sq["total_cost_mln_rub"], abs=1e-3)
    for key, run in (("baseline", "baseline_scenario"),):
        total = cmp[run]["summary"]["total_cost_mln_rub"]
        assert d[f"{key}_cost_saving_mln_rub"] == pytest.approx(sq["total_cost_mln_rub"] - total, abs=2e-3)
        # K1 (carrier idle time) + K2 (budget: freight, winter road, aviation, unmet) = total saving
        assert d[f"carrier_k1_saving_{key}_mln_rub"] + d[f"budget_k2_saving_{key}_mln_rub"] == pytest.approx(
            d[f"{key}_cost_saving_mln_rub"], abs=2e-3
        )
        # Both sides carry the same cost components
        r = cmp["scenario_runs"][key]
        for block in (r, sq):
            assert block["total_cost_mln_rub"] == pytest.approx(
                block["freight_cost_mln_rub"]
                + block["demurrage_cost_mln_rub"]
                + block["unmet_penalty_mln_rub"],
                abs=max(1.0, 0.01 * block["total_cost_mln_rub"]),
            )
    # The carrier metric is idle time against the status quo, not «fact vessel-days − plan vessel-days».
    fm = cmp["baseline_scenario"]["fleet_metrics"]
    assert fm["demurrage_saving_mln_rub"] == pytest.approx(d["carrier_k1_saving_baseline_mln_rub"], abs=2e-3)


def test_status_quo_forecast_differs_from_ml_only_in_depth() -> None:
    region = REGIONS["yakutia_2026"]
    ctx = rolling._season_context(region)
    iso = "2026-08-10"
    ml = rolling._rolling_forecast(region, iso)
    sq = rolling._status_quo_forecast(region, iso, ctx.bulletin, ctx.max_age)
    assert sq["freeze_up_forecast"] == ml["freeze_up_forecast"]
    for fn_ml, fn_sq in zip(ml["nodes"], sq["nodes"]):
        assert [s["segment_id"] for s in fn_ml["route"]] == [s["segment_id"] for s in fn_sq["route"]]
        for seg in fn_sq["route"]:
            depths = {row["depth_p05_cm"] for row in seg["days"]}
            assert len(depths) == 1  # «как сегодня» on every day
            assert all(row["p_below_std_draft"] == 0.0 for row in seg["days"])


# ---------------------------------------------------------------------------
# Empty return beyond the 14-day daily horizon is advisory and priced, not a hard block
# ---------------------------------------------------------------------------


def test_empty_return_beyond_daily_horizon_is_advisory() -> None:
    region = REGIONS["yakutia_2026"]
    fc = rolling._rolling_forecast(region, "2026-08-31")
    fn = fc["nodes"][0]
    node = next(n for n in region["nodes"] if n["id"] == fn["node_id"])
    vessel = next(f for f in region["fleet"] if f["type"] == "RIVER_STANDARD")
    issued = date.fromisoformat(fc["as_of_date"])
    out = _passage_with_return(
        _segment_lookup_maps(fn["route"]), vessel, issued, issued, 15, True,
        int(node["river_transit_days"]), int(vessel["loading_days"]),
    )
    fraction, checks, ret_checks, _risk, reason, _min_out, min_ret, ret_risk = out
    if fraction <= 0:
        assert reason == "LOADED_DRAFT_BLOCKED"  # only the loaded leg (inside the horizon) may block
        return
    for check in ret_checks:
        horizon = (date.fromisoformat(check["date"]) - issued).days
        assert check["binding"] is (horizon <= DAILY_HORIZON_DAYS)
    assert 0.0 <= ret_risk <= 1.0
    assert min_ret >= vessel["draft_empty_cm"] + 15
    # The action validator accepts an advisory check below the empty draft but not a binding one.
    base = dict(
        node_id="n", node_name="n", river="r", measure_type="ACCELERATE_RIVER", measure_label_ru="x",
        cargo_category=1, tons=1.0, cost_mln_rub=1.0, lead_time_days=1, physical_depth_cm=300,
        required_draft_cm=290, return_depth_cm=300, required_empty_draft_cm=140, explanation_ru="x",
    )
    low = {"segment_id": "s", "date": "2026-09-30", "depth_p05_cm": 60.0, "required_cm": 140.0}
    RerouteAction(**base, return_passage_checks=[{**low, "binding": False}])
    with pytest.raises(ValueError):
        RerouteAction(**base, return_passage_checks=[{**low, "binding": True}])


def test_rolling_strict_causality_under_future_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutating discharge CSVs and RECH-22 bulletins strictly after ``cutoff`` cannot alter rolling dispatches <= cutoff."""
    import csv
    from ml import config as ml_config
    from ml import forecast_model as fm
    from ml import series as ml_series
    from solver import forecast_stub
    from solver.lp_engine import calibrated_rolling_risk_quantile

    region = REGIONS["yakutia_2026"]
    cutoff = date(2026, 6, 20)
    cutoff_iso = cutoff.isoformat()
    tau = calibrated_rolling_risk_quantile(region)

    def _run_until_cutoff() -> dict[str, Any]:
        ctx = rolling._season_context(region)
        state = rolling._initial_state(region)
        cur = ctx.start
        while cur <= cutoff:
            rolling._release_returning(state, cur)
            rolling._advance_trips(ctx, state, cur)
            if sum(state.demand.values()) > 1e-6:
                rolling._dispatch_day(
                    ctx, state, cur, rolling._rolling_forecast(region, cur.isoformat()), risk_quantile=tau
                )
            cur += timedelta(days=1)
        return {
            "demand": {f"{n}:{c}": round(v, 6) for (n, c), v in sorted(state.demand.items())},
            "delivered": [
                (s.node_id, s.category, s.mode, round(s.tons, 6), s.departure_date.isoformat() if s.departure_date else None)
                for s in state.delivered
            ],
            "pending": [
                (t.shipment.node_id, t.shipment.category, t.shipment.mode, round(t.shipment.tons, 6),
                 t.shipment.departure_date.isoformat() if t.shipment.departure_date else None)
                for t in state.pending
            ],
            "failed_outbound": state.failed_outbound,
            "failed_return": state.failed_return,
            "idle_vessel_days": round(state.idle_vessel_days, 6),
        }

    baseline = _run_until_cutoff()

    mut_points = tmp_path / "points"
    mut_points.mkdir()
    for src in sorted(ml_config.POINTS_DIR.glob("*.csv")):
        dst = mut_points / src.name
        with src.open(encoding="utf-8", newline="") as fin, dst.open("w", encoding="utf-8", newline="") as fout:
            reader = csv.DictReader(fin)
            writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row["date"] > cutoff_iso:
                    for col, val in row.items():
                        if col != "date" and val:
                            row[col] = str(float(val) * 0.25)
                writer.writerow(row)

    mut_bul = tmp_path / "bulletins"
    mut_bul.mkdir()
    src_bul = ml_config.BULLETIN_DIR / "depths_2026.csv"
    dst_bul = mut_bul / "depths_2026.csv"
    with src_bul.open(encoding="utf-8", newline="") as fin, dst_bul.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row["date"] > cutoff_iso and row.get("depth_cm"):
                row["depth_cm"] = f"{float(row['depth_cm']) + 95.0:.1f}"
            writer.writerow(row)

    monkeypatch.setattr(fm, "POINTS_DIR", mut_points)
    monkeypatch.setattr(fm, "BULLETIN_DIR", mut_bul)
    monkeypatch.setattr(ml_series, "POINTS_DIR", mut_points)
    monkeypatch.setattr(rolling, "POINTS_DIR", mut_points)
    monkeypatch.setattr(rolling, "BULLETIN_DIR", mut_bul)
    monkeypatch.setattr(forecast_stub, "POINTS_DIR", mut_points)
    fm.clear_forecast_caches()
    rolling.clear_rolling_cache()
    try:
        mutated = _run_until_cutoff()
    finally:
        fm.clear_forecast_caches()
        rolling.clear_rolling_cache()

    assert baseline == mutated
