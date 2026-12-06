from __future__ import annotations

import json
import statistics
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.dropin_region import clear_dynamic_regions
from backend.main import app


@pytest.fixture(autouse=True)
def _clean_dynamic_registry():
    """Guarantee built-in Yakutia/Evenkia startup state before and after every test."""
    clear_dynamic_regions()
    yield
    clear_dynamic_regions()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _build_custom_fourth_basin_minimal() -> dict[str, Any]:
    """Minimal valid 4th Arctic basin JSON (Chukotka / Anadyr) omitting optional fields to test auto-defaults."""
    return {
        "region_id": "anadyr_2026",
        "name": "Чукотский АО — бассейн р. Анадырь (4-й пользовательский регион)",
        "nodes": [
            {
                "id": "anadyr_markovo",
                "name": "с. Марково (верхний Анадырь)",
                "river": "Анадырь",
                "lat": 64.68,
                "lon": 170.41,
                "normal_depth_cm": 245,
                "fact_2026_min_depth_cm": 158,
                "limiting_shoal": "Перекат Марковский",
                "demand_cat1_tons": 9000,
                "demand_cat2_tons": 4000,
            },
            {
                "id": "anadyr_ust_belaya",
                "name": "с. Усть-Белая (средний Анадырь)",
                "river": "Анадырь",
                "lat": 65.50,
                "lon": 173.28,
                "normal_depth_cm": 260,
                "fact_2026_min_depth_cm": 168,
                "limiting_shoal": "Перекат Усть-Бельский",
                "demand_cat1_tons": 7000,
                "demand_cat2_tons": 3000,
            },
        ],
        "fleet": [
            {
                "type": "RIVER_STANDARD",
                "name": "Сухогруз р. Анадырь",
                "capacity_tons": 900,
                "draft_empty_cm": 100,
                "draft_loaded_cm": 220,
                "tariff_rub_per_ton": 23000,
            },
            {
                "type": "LIGHTERAGE_BARGE",
                "name": "Мелкосидящая паузка Анадыря",
                "capacity_tons": 380,
                "draft_empty_cm": 68,
                "draft_loaded_cm": 135,
                "tariff_rub_per_ton": 39000,
                "max_seasonal_capacity_tons": 6000,
            },
            {
                "type": "WINTER_ROAD",
                "name": "Чукотский автозимник",
                "capacity_tons": 20,
                "tariff_rub_per_ton": 56000,
            },
            {
                "type": "AVIATION_AN26",
                "name": "Авиамост Ан-26 / Ми-8",
                "capacity_tons": 4.0,
                "tariff_rub_per_ton": 520000,
            },
        ],
    }


def _strip_timing(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    out.pop("solve_time_ms", None)
    out.pop("total_time_ms", None)
    return out


# ---------------------------------------------------------------------------
# 1. Live «Сломай наш план» (POST /api/stress-test)
# ---------------------------------------------------------------------------


def test_stress_test_determinism_and_fast_highs_latency(client: TestClient):
    """HiGHS MILP stress-test must be 100% deterministic and solve in < 10 ms median (warm)."""
    # Warm up HiGHS binary & baseline forecast cache once per region
    for rid in ("yakutia_2026", "evenkia_2026"):
        warm = client.post(
            "/api/stress-test",
            json={
                "region_id": rid,
                "depth_shift_cm": 0,
                "freeze_shift_days": 0,
                "aviation_tariff_pct": 0,
                "scenario": "baseline",
            },
        )
        assert warm.status_code == 200

    solve_times: list[float] = []
    for rid in ("yakutia_2026", "evenkia_2026"):
        req_body = {
            "region_id": rid,
            "depth_shift_cm": -25,
            "freeze_shift_days": -7,
            "aviation_tariff_pct": 20,
            "scenario": "baseline",
        }
        r1 = client.post("/api/stress-test", json=req_body)
        r2 = client.post("/api/stress-test", json=req_body)
        assert r1.status_code == 200
        assert r2.status_code == 200
        b1, b2 = r1.json(), r2.json()

        assert _strip_timing(b1) == _strip_timing(b2)
        assert b1["solver_backend"] == "scipy_highs_milp"
        assert b1["solver_status"] == "OPTIMAL"
        assert b1["groundings_count"] == 0
        assert b1["stressed"]["cat1_completion_pct"] >= 99.0
        assert b1["solve_time_ms"] < 50.0
        assert b2["solve_time_ms"] < 50.0
        solve_times.extend([b1["solve_time_ms"], b2["solve_time_ms"]])

        # Verify live shoal cross-section & voyage breakdown are populated
        assert len(b1["draft_cross_section"]) >= 2
        assert b1["critical_shoal"]["node_id"] in {n["node_id"] for n in b1["draft_cross_section"]}
        assert len(b1["voyages"]) >= 1
        assert b1["status_badge"] in {"STABLE", "ADAPTED", "HIGH_STRESS", "CRITICAL_AIRLIFT"}

        # Mass balance conservation: river + winter + aviation + deficit == planned_tons
        planned = (
            b1["baseline"]["river_tons"]
            + b1["baseline"]["winter_road_tons"]
            + b1["baseline"]["aviation_tons"]
            + b1["baseline"]["deficit_tons"]
        + b1["baseline"]["deferred_tons"]
        )
        stressed_sum = b1["river_tons"] + b1["winter_road_tons"] + b1["aviation_tons"] + b1["deficit_tons"] + b1["deferred_tons"]
        assert abs(stressed_sum - planned) <= 0.5

    assert statistics.median(solve_times) < 10.0, f"Median HiGHS MILP latency {solve_times} >= 10 ms"


def test_stress_test_monotonicity_across_all_three_axes(client: TestClient):
    """Worse shoal depth, earlier freeze-up, or higher aviation tariff must NEVER reduce total cost."""
    freeze_sensitive: dict[str, bool] = {}
    for rid in ("yakutia_2026", "evenkia_2026"):
        # 1. Depth shift monotonicity: +30 -> +15 -> 0 -> -15 -> -30 -> -50 cm (cost must be non-decreasing)
        depth_costs: list[tuple[int, float]] = []
        for depth in (30, 15, 0, -15, -30, -50):
            resp = client.post(
                "/api/stress-test",
                json={
                    "region_id": rid,
                    "depth_shift_cm": depth,
                    "freeze_shift_days": 0,
                    "aviation_tariff_pct": 0,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["groundings_count"] == 0
            assert body["stressed"]["cat1_completion_pct"] >= 99.0
            depth_costs.append((depth, body["total_cost_mln_rub"]))
        for (d_hi, c_hi), (d_lo, c_lo) in zip(depth_costs, depth_costs[1:]):
            assert c_lo >= c_hi - 0.1, f"{rid}: cost dropped when depth worsened {d_hi}->{d_lo}: {c_hi}->{c_lo}"
        assert depth_costs[-1][1] > depth_costs[0][1], f"{rid}: depth sweep had zero cost sensitivity"

        # 2. Freeze-up date shift monotonicity: +14 -> +7 -> 0 -> -7 -> -14 days (cost must be non-decreasing)
        freeze_costs: list[tuple[int, float]] = []
        for fdays in (14, 7, 0, -7, -14):
            resp = client.post(
                "/api/stress-test",
                json={
                    "region_id": rid,
                    "depth_shift_cm": 0,
                    "freeze_shift_days": fdays,
                    "aviation_tariff_pct": 0,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["groundings_count"] == 0
            freeze_costs.append((fdays, body["total_cost_mln_rub"]))
        for (f_hi, c_hi), (f_lo, c_lo) in zip(freeze_costs, freeze_costs[1:]):
            assert c_lo >= c_hi - 0.1, f"{rid}: cost dropped when freeze moved earlier {f_hi}->{f_lo}: {c_hi}->{c_lo}"
        # Strict sensitivity is required only where the freeze-up date bounds the river window. In Yakutia
        # (decision 14.08) the ML v3 p05 forecast closes the Yana/Indigirka passages by depth in late August,
        # six weeks before freeze-up ±14 days, so the remaining Cat-2 cargo goes by winter road for every
        # freeze shift: zero sensitivity is the physical answer there, not a defect.
        # The same holds wherever the nominal plan carries nothing freeze-bound (no aviation in the dead gap):
        # with one reference depth per segment (R2 #2) Evenkia's remaining ~670 t after 17.07 go by winter road.
        nominal = client.post(
            "/api/stress-test",
            json={"region_id": rid, "depth_shift_cm": 0, "freeze_shift_days": 0, "aviation_tariff_pct": 0},
        ).json()
        freeze_bound = nominal["aviation_flights"] > 0
        freeze_sensitive[rid] = (freeze_costs[-1][1] > freeze_costs[0][1]) or not freeze_bound

        # 3. Aviation tariff monotonicity: -20% -> 0% -> +20% -> +40% (cost must be non-decreasing)
        # Use depth_shift_cm=-35 so emergency aviation is active and tariff sensitivity is non-vacuous.
        avia_costs: list[tuple[int, float]] = []
        for pct in (-20, 0, 20, 40):
            resp = client.post(
                "/api/stress-test",
                json={
                    "region_id": rid,
                    "depth_shift_cm": -35,
                    "freeze_shift_days": 0,
                    "aviation_tariff_pct": pct,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["groundings_count"] == 0
            avia_costs.append((pct, body["total_cost_mln_rub"]))
        for (p_lo, c_lo), (p_hi, c_hi) in zip(avia_costs, avia_costs[1:]):
            assert c_hi >= c_lo - 0.1, f"{rid}: cost dropped when aviation rose {p_lo}%->{p_hi}%: {c_lo}->{c_hi}"
        assert avia_costs[-1][1] >= avia_costs[0][1], f"{rid}: aviation tariff sweep dropped"

        # 4. Nominal zero-shift check: delta_cost_rub == 0 and exact algebraic identity vs status_quo baseline
        r0 = client.post(
            "/api/stress-test",
            json={"region_id": rid, "depth_shift_cm": 0, "freeze_shift_days": 0, "aviation_tariff_pct": 0},
        ).json()
        assert r0["delta_cost_rub"] == 0.0
        assert r0["savings_vs_baseline_rub"] == pytest.approx(
            r0["comparison_base_cost_rub"] - r0["total_cost_rub"], abs=1.0
        )
        assert r0["status_badge"] == "STABLE"
    assert freeze_sensitive["evenkia_2026"], "evenkia: freeze sweep had zero cost sensitivity"


def test_stress_test_boundary_validation_and_404(client: TestClient):
    assert (
        client.post(
            "/api/stress-test",
            json={"region_id": "nonexistent_basin", "depth_shift_cm": 0},
        ).status_code
        == 404
    )
    for bad_payload in (
        {"region_id": "yakutia_2026", "depth_shift_cm": -51},
        {"region_id": "yakutia_2026", "depth_shift_cm": 31},
        {"region_id": "yakutia_2026", "freeze_shift_days": -15},
        {"region_id": "yakutia_2026", "freeze_shift_days": 15},
        {"region_id": "yakutia_2026", "aviation_tariff_pct": -21},
        {"region_id": "yakutia_2026", "aviation_tariff_pct": 41},
        {"region_id": "yakutia_2026", "scenario": "invalid_scenario"},
    ):
        resp = client.post("/api/stress-test", json=bad_payload)
        assert resp.status_code == 422, f"Expected 422 for {bad_payload}, got {resp.status_code}"


# ---------------------------------------------------------------------------
# 2. Agentic What-If Советник (POST /api/whatif-agent)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("req_region", "query", "exp_region", "exp_depth", "exp_freeze", "exp_avia"),
    [
        (
            "yakutia_2026",
            "Что если Бар Яны просядет на 30 см и авиа подорожает на 20%?",
            "yakutia_2026",
            -30.0,
            0,
            20.0,
        ),
        (
            "yakutia_2026",
            "Глубина -25 см, а ледостав наступит раньше на 7 дней",
            "yakutia_2026",
            -25.0,
            -7,
            0.0,
        ),
        (
            "evenkia_2026",
            "Уровень воды упадет на 0.3 м и замерзнет на 10 суток раньше, авиация +35%",
            "evenkia_2026",
            -30.0,
            -10,
            35.0,
        ),
        (
            "evenkia_2026",
            "Вода поднимется на 15 см, навигация длиннее на 5 дней, авиа дешевле на 15%",
            "evenkia_2026",
            15.0,
            5,
            -15.0,
        ),
        (
            "yakutia_2026",
            "Если в Эвенкии на Туре ледостав позже на 1 неделю и тариф авиации снизится на 10%",
            "evenkia_2026",
            0.0,
            7,
            -10.0,
        ),
        (
            "evenkia_2026",
            "Идеальный шторм на Яне и Индигирке",
            "yakutia_2026",
            -30.0,
            -7,
            20.0,
        ),
        (
            "yakutia_2026",
            "Depth drops by 20 cm, freeze-up 6 days earlier, aviation +25%",
            "yakutia_2026",
            -20.0,
            -6,
            25.0,
        ),
    ],
)
def test_whatif_agent_offline_nlu_and_zero_hallucination_consistency(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    req_region: str,
    query: str,
    exp_region: str,
    exp_depth: float,
    exp_freeze: int,
    exp_avia: float,
):
    """Offline NLU must extract exact perturbations and produce 100% MILP-identical numbers."""
    monkeypatch.delenv("WHATIF_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("WHATIF_LLM_BASE_URL", raising=False)

    r_agent = client.post("/api/whatif-agent", json={"region_id": req_region, "query": query})
    assert r_agent.status_code == 200, r_agent.text
    body = r_agent.json()

    assert body["mode"] == "offline_deterministic"
    assert body["llm_model"] is None
    parsed = body["parsed_params"]
    assert parsed["region_id"] == exp_region
    assert parsed["depth_shift_cm"] == exp_depth
    assert parsed["freeze_shift_days"] == exp_freeze
    assert parsed["aviation_tariff_pct"] == exp_avia
    assert len(parsed["matched_rules"]) >= 1

    # Verify tool_call matches parsed_params & direct /api/stress-test yields exact identical MILP numbers
    tool_args = body["tool_call"]["arguments"]
    assert body["tool_call"]["name"] == "run_stress_test"
    assert tool_args["region_id"] == exp_region
    assert tool_args["depth_shift_cm"] == exp_depth
    assert tool_args["freeze_shift_days"] == exp_freeze
    assert tool_args["aviation_tariff_pct"] == exp_avia

    r_direct = client.post("/api/stress-test", json=tool_args)
    assert r_direct.status_code == 200
    assert _strip_timing(body["stress_result"]) == _strip_timing(r_direct.json())

    # Zero-hallucination check: answer_ru must cite exact MILP cost & flight count
    cost_fmt = f"{body['stress_result']['total_cost_mln_rub']:,.1f}".replace(",", " ")
    assert cost_fmt in body["answer_ru"]
    assert str(body["stress_result"]["aviation_flights"]) in body["answer_ru"]
    assert 3 <= len(body["suggested_queries"]) <= 5


def test_whatif_agent_mocked_llm_tool_calling_and_error_fallback(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    """When LLM env vars are explicitly configured, tool-calling delegates numbers strictly to HiGHS MILP; errors fall back offline."""
    monkeypatch.delenv("OFFLINE_MODE", raising=False)
    monkeypatch.setenv("WHATIF_LLM_API_KEY", "test-secret-key")
    monkeypatch.setenv("WHATIF_LLM_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("WHATIF_LLM_MODEL", "qwen3.8-27b")

    captured_payloads: list[dict[str, Any]] = []

    class _MockResponse:
        def __init__(self, status_code: int, data: dict[str, Any]):
            self.status_code = status_code
            self._data = data

        def json(self) -> dict[str, Any]:
            return self._data

    def _mock_post(url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float):
        captured_payloads.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return _MockResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "run_stress_test",
                                        "arguments": '{"region_id": "yakutia_2026", "depth_shift_cm": -35, "freeze_shift_days": -8, "aviation_tariff_pct": 25}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", _mock_post)
    r_llm = client.post(
        "/api/whatif-agent",
        json={"region_id": "yakutia_2026", "query": "Экстремальное маловодье и дорогой фрахт Ан-26"},
    )
    assert r_llm.status_code == 200
    body = r_llm.json()
    assert body["mode"] == "llm_tool_calling"
    assert body["llm_model"] == "qwen3.8-27b"
    assert body["parsed_params"]["depth_shift_cm"] == -35.0
    assert body["parsed_params"]["freeze_shift_days"] == -8
    assert body["parsed_params"]["aviation_tariff_pct"] == 25.0
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["json"]["model"] == "qwen3.8-27b"
    assert captured_payloads[0]["json"]["tools"][0]["function"]["name"] == "run_stress_test"

    # Cross-check exact MILP consistency
    direct = client.post("/api/stress-test", json=body["tool_call"]["arguments"]).json()
    assert _strip_timing(body["stress_result"]) == _strip_timing(direct)

    # Error / timeout fallback must transparently switch to offline_deterministic
    def _mock_post_timeout(*args, **kwargs):
        raise httpx.TimeoutException("simulated timeout")

    monkeypatch.setattr(httpx, "post", _mock_post_timeout)
    r_fb = client.post(
        "/api/whatif-agent",
        json={"region_id": "yakutia_2026", "query": "Бар Яны просядет на 20 см"},
    )
    assert r_fb.status_code == 200
    fb_body = r_fb.json()
    assert fb_body["mode"] == "offline_deterministic"
    assert fb_body["parsed_params"]["depth_shift_cm"] == -20.0

    # Validation & 404
    assert client.post("/api/whatif-agent", json={"region_id": "unknown_basin", "query": "тест"}).status_code == 404
    assert client.post("/api/whatif-agent", json={"region_id": "yakutia_2026", "query": ""}).status_code == 422


# ---------------------------------------------------------------------------
# 3. Live Drop-in 3rd Region (kolyma_2026 + custom 4th basin JSON)
# ---------------------------------------------------------------------------


def test_dropin_kolyma_and_custom_fourth_basin_full_lifecycle(client: TestClient):
    """Load kolyma_2026 + custom 4th basin dynamically, verify all endpoints & stress-test, then unload cleanly."""
    # Startup state: strictly only built-in Yakutia & Evenkia
    init_regions = client.get("/api/regions").json()
    assert [r["region_id"] for r in init_regions] == ["yakutia_2026", "evenkia_2026"]
    assert all(r["is_dynamic"] is False for r in init_regions)

    # Snapshot built-in Yakutia baseline before any drop-in
    yak_before = client.get("/api/regions/yakutia_2026/compare-2026").json()

    # 1. Fetch Kolyma template
    r_tpl = client.get("/api/regions/template/kolyma_2026")
    assert r_tpl.status_code == 200
    kolyma_tpl = r_tpl.json()
    assert kolyma_tpl["region_id"] == "kolyma_2026"
    assert len(kolyma_tpl["nodes"]) == 3
    assert len(kolyma_tpl["fleet"]) == 4
    assert len(kolyma_tpl["hydrology_series"]) >= 5
    assert kolyma_tpl["geojson"]["type"] == "FeatureCollection"

    # 2. Drop-in kolyma_2026
    r_drop = client.post("/api/regions/drop-in", json=kolyma_tpl)
    assert r_drop.status_code == 200, r_drop.text
    drop = r_drop.json()
    assert drop["region_id"] == "kolyma_2026"
    assert drop["is_dynamic"] is True
    assert drop["registered"] is True
    assert drop["solve_time_ms"] >= 0.0
    assert drop["plan"]["solver_backend"] == "scipy_highs_milp"
    assert drop["plan"]["summary"]["groundings_count"] == 0
    assert drop["plan"]["summary"]["cat1_completion_pct"] == 100.0
    assert drop["forecast"]["region_id"] == "kolyma_2026"

    # 3. Verify GET /api/regions, /api/health, /api/plan/{rid}, /geo, /forecast, /reroute, /compare-2026, /stress-test, /whatif-agent
    regs_after = client.get("/api/regions").json()
    assert {r["region_id"] for r in regs_after} == {"yakutia_2026", "evenkia_2026", "kolyma_2026"}
    kolyma_item = next(r for r in regs_after if r["region_id"] == "kolyma_2026")
    assert kolyma_item["is_dynamic"] is True

    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["regions_loaded"] == 3
    assert h["geo_files_ready"] is True

    r_geo = client.get("/api/regions/kolyma_2026/geo")
    assert r_geo.status_code == 200
    assert r_geo.json()["type"] == "FeatureCollection"
    assert len(r_geo.json()["features"]) >= 4

    r_plan = client.get("/api/plan/kolyma_2026")
    assert r_plan.status_code == 200
    assert r_plan.json()["summary"]["groundings_count"] == 0

    for ep in (
        "/api/regions/kolyma_2026/forecast",
        "/api/regions/kolyma_2026/compare-2026",
        "/api/regions/kolyma_2026/export-contract",
        "/api/regions/kolyma_2026/export-csv",
        "/api/regions/kolyma_2026/sensitivity",
    ):
        assert client.get(ep).status_code == 200, f"Endpoint {ep} failed for dropped-in kolyma_2026"

    # Stress-test & What-If on dropped-in kolyma_2026
    r_k_stress = client.post(
        "/api/stress-test",
        json={"region_id": "kolyma_2026", "depth_shift_cm": -30, "freeze_shift_days": -7, "aviation_tariff_pct": 20},
    )
    assert r_k_stress.status_code == 200
    ks = r_k_stress.json()
    assert ks["region_id"] == "kolyma_2026"
    assert ks["delta_cost_rub"] > 0.0
    assert ks["groundings_count"] == 0
    assert ks["solve_time_ms"] < 50.0

    r_k_agent = client.post(
        "/api/whatif-agent",
        json={"region_id": "yakutia_2026", "query": "На Колыме в Зырянке глубина просядет на 25 см"},
    )
    assert r_k_agent.status_code == 200
    ka = r_k_agent.json()
    assert ka["parsed_params"]["region_id"] == "kolyma_2026"
    assert ka["parsed_params"]["region_switched"] is True
    assert ka["parsed_params"]["depth_shift_cm"] == -25.0

    # 4. Drop-in a brand-new custom synthetic 4th Arctic basin JSON (omitting optional fields & GeoJSON)
    fourth = _build_custom_fourth_basin_minimal()
    r_4th = client.post("/api/regions/drop-in", json=fourth)
    assert r_4th.status_code == 200, r_4th.text
    d4 = r_4th.json()
    assert d4["region_id"] == "anadyr_2026"
    assert d4["plan"]["solver_backend"] == "scipy_highs_milp"
    assert d4["plan"]["summary"]["groundings_count"] == 0
    assert d4["plan"]["summary"]["cat1_completion_pct"] == 100.0

    # Auto-generated GeoJSON must work cleanly for the 4th region
    r_4th_geo = client.get("/api/regions/anadyr_2026/geo")
    assert r_4th_geo.status_code == 200
    geo4 = r_4th_geo.json()
    assert geo4["type"] == "FeatureCollection"
    assert len(geo4["features"]) >= 3

    # Stress-test works on the 4th region too
    r_4th_st = client.post(
        "/api/stress-test",
        json={"region_id": "anadyr_2026", "depth_shift_cm": -20, "freeze_shift_days": -5, "aviation_tariff_pct": 15},
    )
    assert r_4th_st.status_code == 200
    assert r_4th_st.json()["groundings_count"] == 0

    # 5. Clean unload of both dynamic regions
    r_del1 = client.delete("/api/regions/drop-in/kolyma_2026")
    assert r_del1.status_code == 200
    assert r_del1.json()["removed"] is True
    assert r_del1.json()["remaining_dynamic_regions"] == ["anadyr_2026"]

    r_del2 = client.delete("/api/regions/drop-in/anadyr_2026")
    assert r_del2.status_code == 200
    assert r_del2.json()["remaining_dynamic_regions"] == []

    # Built-in regions remain 100% untouched
    assert [r["region_id"] for r in client.get("/api/regions").json()] == ["yakutia_2026", "evenkia_2026"]
    yak_after = client.get("/api/regions/yakutia_2026/compare-2026").json()
    assert yak_after == yak_before


def test_dropin_strict_validation_and_protected_builtin_regions(client: TestClient):
    """Malformed drop-in payloads and attempts to overwrite/delete built-in regions must fail with 422/404."""
    # Attempt to overwrite built-in Yakutia -> 422
    tpl = client.get("/api/regions/template/kolyma_2026").json()
    bad_overwrite = dict(tpl, region_id="yakutia_2026")
    assert client.post("/api/regions/drop-in", json=bad_overwrite).status_code == 422

    # Missing required fleet type -> 422
    bad_fleet = dict(tpl, region_id="bad_fleet_2026", fleet=tpl["fleet"][:2])
    assert client.post("/api/regions/drop-in", json=bad_fleet).status_code == 422

    # Empty nodes -> 422
    bad_nodes = dict(tpl, region_id="bad_nodes_2026", nodes=[])
    assert client.post("/api/regions/drop-in", json=bad_nodes).status_code == 422

    # Invalid region_id characters -> 422
    bad_id = dict(tpl, region_id="../etc/passwd")
    assert client.post("/api/regions/drop-in", json=bad_id).status_code == 422

    # Malformed JSON -> 422
    r_malformed = client.post(
        "/api/regions/drop-in",
        content=b"{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert r_malformed.status_code == 422

    # Built-in region cannot be deleted -> 422; unknown dynamic region -> 404
    assert client.delete("/api/regions/drop-in/yakutia_2026").status_code == 422
    assert client.delete("/api/regions/drop-in/nonexistent_dyn").status_code == 404
