"""Retrospective 2026: scenario semantics, failed-trip accounting and the same-methodology comparison basis."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from solver import rolling
from solver.lp_engine import DAILY_HORIZON_DAYS, Shipment, _passage_with_return, _segment_lookup_maps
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
# 14 vs 21 days: the forecast-driven plan starts at disruption − W
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("region_id", sorted(REGIONS))
def test_warning_days_set_switch_date_and_scenarios_differ(region_id: str, compares) -> None:
    region = REGIONS[region_id]
    disruption = date.fromisoformat(region["historical_2026"]["disruption_date"])
    assert rolling.scenario_switch_date(region, 14) == disruption - timedelta(days=14)
    assert rolling.scenario_switch_date(region, 21) == disruption - timedelta(days=21)

    cmp = compares[region_id]
    runs = cmp["scenario_runs"]
    assert runs["baseline"]["switch_date"] == (disruption - timedelta(days=14)).isoformat()
    assert runs["optimistic"]["switch_date"] == (disruption - timedelta(days=21)).isoformat()
    # One more week planned by the forecast changes the dispatched river program.
    base_actions = [(a["node_id"], a["measure_type"], a["departure_date"], round(a["tons"], 3)) for a in cmp["baseline_scenario"]["actions"]]
    opt_actions = [(a["node_id"], a["measure_type"], a["departure_date"], round(a["tons"], 3)) for a in cmp["optimistic_scenario"]["actions"]]
    assert base_actions != opt_actions
    assert cmp["baseline_scenario"]["request"]["early_warning_days"] == 14
    assert cmp["optimistic_scenario"]["request"]["early_warning_days"] == 21


def test_scenario_branches_from_status_quo_before_switch() -> None:
    """Before the switch date the scenario is the status quo: same state, dispatches and idle time."""
    region = REGIONS["yakutia_2026"]
    ctx, run = rolling._status_quo_run(region)
    switch = rolling.scenario_switch_date(region, 21)
    before = run.snapshots[switch.isoformat()]
    earlier = run.snapshots[(switch - timedelta(days=1)).isoformat()]
    # Monotone: nothing undelivered appears from nowhere, cargo only leaves the pool.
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
    for warning in (14, 21):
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
    as_of = rolling.scenario_switch_date(region, 14)
    delivered, cost_rub = rolling.get_already_delivered(region, as_of)
    _, run = rolling._status_quo_run(region)
    snapshot = run.snapshots[as_of.isoformat()]
    counted = list(snapshot.delivered) + [t.shipment for t in snapshot.pending if not t.delivered]
    assert len({id(sh) for sh in counted}) == len(counted)
    assert sum(sh.tons for sh in counted) == pytest.approx(sum(delivered.values()), abs=0.5)
    tariffs = {f["type"]: float(f["tariff_rub_per_ton"]) for f in region["fleet"]}
    freight = sum(sh.tons * tariffs[sh.mode] / sh.load_fraction for sh in counted)
    rate = float(region.get("carrier", {}).get("demurrage_rate_rub_per_day", rolling.DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY))
    assert cost_rub == pytest.approx(freight + snapshot.idle_vessel_days * rate, rel=1e-9)


@pytest.mark.parametrize("region_id", sorted(REGIONS))
def test_retrospective_respects_seasonal_barge_pool(region_id: str, compares) -> None:
    cap = next(f for f in REGIONS[region_id]["fleet"] if f["type"] == "LIGHTERAGE_BARGE")["max_seasonal_capacity_tons"]
    for key in ("baseline", "optimistic"):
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
    for key, run in (("baseline", "baseline_scenario"), ("optimistic", "optimistic_scenario")):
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
