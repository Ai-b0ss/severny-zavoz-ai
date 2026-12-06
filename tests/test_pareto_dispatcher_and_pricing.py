"""Regressions for the «Оптимизация» tab portfolio (/api/regions/{id}/pareto).

1. Measures the dispatcher turned off are honoured by every strategy, not only by
   ``dispatcher_override`` (the UI picks a strategy by goal and would bring them back).
2. ``balanced_resilient`` is present with restrictions too (the default UI goal).
3. Steering multipliers change only the LP objective: every strategy is priced at real tariffs.
4. ``as_of_date`` from the request is the decision date of the portfolio.
"""

from __future__ import annotations

from collections import defaultdict

import pytest
from fastapi.testclient import TestClient

from backend.main import app

CANONICAL = ["min_budget", "max_cat1_pre_freeze", "min_aviation", "balanced_resilient"]


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def _nodes(client: TestClient, rid: str) -> list[str]:
    return [n["node_id"] for n in client.get(f"/api/regions/{rid}/forecast").json()["nodes"]]


def _pareto(client: TestClient, rid: str, body: dict) -> list[dict]:
    resp = client.post(f"/api/regions/{rid}/pareto", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["strategies"]


def test_excluded_measure_absent_from_every_strategy(client: TestClient):
    rid = "yakutia_2026"
    clean = _pareto(client, rid, {})
    assert any(a["measure_type"] == "PARTIAL_LOAD" for a in clean[0]["actions"]), "fixture: min_budget uses PARTIAL_LOAD"

    excluded = [f"{n}:PARTIAL_LOAD" for n in _nodes(client, rid)]
    strategies = _pareto(client, rid, {"excluded_actions": excluded})
    ids = [s["strategy_id"] for s in strategies]
    assert ids == CANONICAL + ["dispatcher_override"]
    for s in strategies:
        kinds = {a["measure_type"] for a in s["actions"]}
        assert "PARTIAL_LOAD" not in kinds, f"{s['strategy_id']} brings back an excluded measure"

    by_id = {s["strategy_id"]: s for s in strategies}
    # dispatcher_override = «Мин. бюджет» under restrictions; its delta is the price of the edits.
    assert by_id["dispatcher_override"]["plan_sha256"] == by_id["min_budget"]["plan_sha256"]
    restricted = by_id["min_budget"]["summary"]["total_cost_mln_rub"]
    unrestricted = clean[0]["summary"]["total_cost_mln_rub"]
    assert by_id["dispatcher_override"]["delta_cost_mln_rub"] == pytest.approx(restricted - unrestricted, abs=0.11)
    assert by_id["min_budget"]["delta_cost_mln_rub"] == 0.0


def test_no_restrictions_keeps_four_strategies(client: TestClient):
    ids = [s["strategy_id"] for s in _pareto(client, "yakutia_2026", {})]
    assert ids == CANONICAL


@pytest.mark.parametrize("body", [{}, {"allow_lighterage": False}])
def test_strategies_priced_at_real_tariffs(client: TestClient, body: dict):
    strategies = _pareto(client, "yakutia_2026", body)
    per_unit: dict[str, set[float]] = defaultdict(set)
    for s in strategies:
        for a in s["actions"]:
            if a["measure_type"] == "AVIATION_LAST_RESORT" and a["voyages_count"]:
                per_unit["aviation_per_flight"].add(round(a["cost_mln_rub"] / a["voyages_count"], 3))
            if a["measure_type"] == "WINTER_ROAD" and a["tons"] > 1.0:
                per_unit["winter_per_ton"].add(round(a["cost_mln_rub"] / a["tons"], 4))
    assert per_unit["winter_per_ton"], "fixture: winter road is used"
    for key, values in per_unit.items():
        assert len(values) == 1, f"{key} differs between strategies: {sorted(values)}"
    # min_budget really is the cheapest at real tariffs
    min_cost = strategies[0]["summary"]["total_cost_mln_rub"]
    for s in strategies[1:]:
        assert s["summary"]["total_cost_mln_rub"] >= min_cost - 0.05
        assert s["delta_cost_pct"] >= -0.01


def test_as_of_date_is_the_decision_date(client: TestClient):
    resp = client.post("/api/regions/evenkia_2026/pareto", json={"as_of_date": "2026-08-14"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["forecast_issue_date"] == "2026-08-14"


def test_max_cat1_strategy_really_maximises_cat1_before_freeze(client: TestClient):
    """«Макс. Cat-1 до ледостава» is a lexicographic LP: max cat-1 before freeze-up, then min cost.

    It must reach the LP optimum of cat-1 timeliness (the public ``max_delivery`` goal is an upper-bound
    reference here, it also chases cat-2), and when nothing can be gained it costs no more than «Мин. бюджет».
    """
    from backend.main import _get
    from solver.models import RerouteRequest
    from solver.optimizer import _compute_plan_core

    for rid in ("yakutia_2026", "evenkia_2026"):
        by_id = {s["strategy_id"]: s for s in _pareto(client, rid, {})}
        best = by_id["max_cat1_pre_freeze"]["summary"]
        base = by_id["min_budget"]["summary"]
        ref = _compute_plan_core(_get(rid), RerouteRequest(objective="max_delivery"), include_explain=False).summary
        assert best["cat1_timely_pre_freeze_pct"] >= ref.cat1_timely_pre_freeze_pct - 0.01
        assert best["cat1_timely_pre_freeze_pct"] >= base["cat1_timely_pre_freeze_pct"] - 0.01
        if best["cat1_timely_pre_freeze_pct"] <= base["cat1_timely_pre_freeze_pct"] + 0.01:
            assert best["total_cost_mln_rub"] <= base["total_cost_mln_rub"] + 0.05
            assert "уже максимальна" in by_id["max_cat1_pre_freeze"]["hypothesis_ru"]
        else:
            assert by_id["max_cat1_pre_freeze"]["is_dominated"] is False

    # Yakutia: a real gain exists (Indigirka cat-1 by An-26 before freeze-up instead of the winter road).
    yak = {s["strategy_id"]: s for s in _pareto(client, "yakutia_2026", {})}
    assert yak["max_cat1_pre_freeze"]["delta_cat1_timely_pre_freeze_pct"] >= 1.0
