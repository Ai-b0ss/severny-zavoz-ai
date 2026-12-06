"""Sprint 4B: цели оптимизации, бюджет, сравнение «До/После», алерты, jobs, аудит, PostgreSQL-персистентность."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.ops.common import average_load_pct

REGION = "yakutia_2026"
AS_OF = "2026-08-12"


@pytest.fixture
def client(ops_db: str):
    with TestClient(app) as c:
        yield c


def _wait_job(client: TestClient, job_id: str, timeout: float = 120.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("succeeded", "failed"):
            return j
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} не завершился")


def _optimize(client: TestClient, objective: str = "min_cost", key: str | None = None, **params) -> dict:
    body = {"kind": "optimization", "region_id": REGION, "as_of_date": AS_OF, "parameters": {"objective": objective, **params}}
    if key:
        body["idempotency_key"] = key
    r = client.post("/api/jobs", json=body)
    assert r.status_code in (200, 202), r.text
    return _wait_job(client, r.json()["job_id"])


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def test_average_load_pct_formula() -> None:
    assert average_load_pct(1470, 2100, 1) == pytest.approx(70.0)
    assert average_load_pct(1470, 950, 2) == pytest.approx(77.368421, abs=1e-6)
    assert average_load_pct(10, None, 1) is None
    assert average_load_pct(10, 100, 0) is None
    with pytest.raises(ValueError):
        average_load_pct(2200, 2100, 1)


# ---------------------------------------------------------------------------
# Solver objectives (через /reroute; без БД план просто без plan_id)
# ---------------------------------------------------------------------------

def test_legacy_reroute_unchanged_without_new_fields(client: TestClient) -> None:
    r = client.post(f"/api/regions/{REGION}/reroute", json={})
    assert r.status_code == 200
    plan = r.json()
    for key in ("objective_result", "plan_id", "forecast_issue_date", "recommendation_ids"):
        assert key not in plan
    for key in ("objective", "max_budget_increase_pct", "allow_aviation", "allow_partial_load"):
        assert key not in plan["request"]


def test_objectives_produce_distinct_plans(client: TestClient) -> None:
    res = {}
    for obj in ("max_delivery", "min_cost", "min_risk", "balanced"):
        r = client.post(f"/api/regions/{REGION}/reroute", json={"as_of_date": AS_OF, "objective": obj})
        assert r.status_code == 200, r.text
        plan = r.json()
        assert plan["objective_result"]["objective"] == obj
        assert plan["forecast_issue_date"] == AS_OF
        assert plan["plan_id"].startswith("pl-")
        res[obj] = plan
    costs = {o: p["summary"]["transport_cost_mln_rub"] for o, p in res.items()}
    risks = {o: p["objective_result"]["expected_risk_mln_rub"] for o, p in res.items()}
    assert len({round(v, 1) for v in costs.values()}) >= 2
    assert costs["min_cost"] <= min(costs.values()) + 1e-3
    assert risks["min_risk"] <= min(risks.values()) + 1e-3


def test_budget_limit_is_respected(client: TestClient) -> None:
    r = client.post(f"/api/regions/{REGION}/reroute",
                    json={"as_of_date": AS_OF, "objective": "min_risk", "max_budget_increase_pct": 0})
    assert r.status_code == 200, r.text
    b = r.json()["objective_result"]["budget"]
    assert b["status"] == "applied"
    assert b["basis"] == "computed_legacy_baseline"
    assert b["within_limit"] is True
    assert b["actual_transport_cost_mln_rub"] <= b["limit_transport_cost_mln_rub"] + 2e-4


def test_aviation_toggle_and_reallocation_capability(client: TestClient) -> None:
    r = client.post(f"/api/regions/{REGION}/reroute",
                    json={"as_of_date": "2026-09-01", "objective": "min_risk", "allow_aviation": False})
    assert r.status_code == 200, r.text
    plan = r.json()
    assert all(a["measure_type"] != "AVIATION_LAST_RESORT" for a in plan["actions"])
    caps = plan["objective_result"]["capabilities"]
    assert caps["reallocate_vessel"]["available"] is False


def test_pareto_legacy_default_and_objectives_mode(client: TestClient) -> None:
    legacy = client.post(f"/api/regions/{REGION}/pareto", json={})
    assert legacy.status_code == 200
    assert legacy.json()["portfolio_mode"] == "legacy_scenarios"
    assert {s["strategy_id"] for s in legacy.json()["strategies"]} >= {"min_budget", "min_aviation"}
    obj = client.post(f"/api/regions/{REGION}/pareto", json={"portfolio_mode": "objectives", "as_of_date": AS_OF})
    assert obj.status_code == 200, obj.text
    strategies = obj.json()["strategies"]
    assert [s["objective"] for s in strategies] == ["max_delivery", "min_cost", "min_risk", "balanced"]
    assert all(s["plan_id"] for s in strategies)
    assert obj.json()["forecast_issue_date"] == AS_OF


def test_quote_uses_requested_forecast_issue_date(client: TestClient) -> None:
    r = client.post(f"/api/regions/{REGION}/hitl/quote", json={"as_of_date": AS_OF, "objective": "min_cost"})
    assert r.status_code == 200, r.text
    assert r.json()["forecast_issue_date"] == AS_OF


# ---------------------------------------------------------------------------
# Optimization job → plans, comparison, recommendations
# ---------------------------------------------------------------------------

def test_optimization_job_comparison_and_idempotency(client: TestClient) -> None:
    j = _optimize(client, "min_cost", key="opt-k1")
    assert j["status"] == "succeeded", j
    pid = j["result_ref"]["id"]
    again = client.post("/api/jobs", json={"kind": "optimization", "region_id": REGION, "as_of_date": AS_OF,
                                               "parameters": {"objective": "min_cost"}, "idempotency_key": "opt-k1"})
    assert again.status_code == 200 and again.json()["job_id"] == j["job_id"]
    conflict = client.post("/api/jobs", json={"kind": "optimization", "region_id": REGION, "as_of_date": AS_OF,
                                                  "parameters": {"objective": "min_risk"}, "idempotency_key": "opt-k1"})
    assert conflict.status_code == 409 and conflict.json()["error_code"] == "idempotency_conflict"

    plan = client.get(f"/api/ops/plans/{pid}").json()
    assert plan["as_of_date"] == AS_OF and plan["horizon_days"] == 14
    assert all(a["action_id"].startswith(pid + ":a") for a in plan["plan"]["actions"])

    cmp_ = client.get(f"/api/ops/plans/{pid}/comparison").json()
    assert cmp_["status"] == "available" and cmp_["comparison_basis"] == "computed_status_quo"
    assert cmp_["totals"]["mass_balance_ok"] is True
    for g in cmp_["groups"]:
        for item in g["before"] + g["after"]:
            if item["average_load_pct"] is not None:
                assert 0.0 <= item["average_load_pct"] <= 100.0 + 1e-6
                assert item["average_load_pct"] == pytest.approx(
                    100.0 * item["tons"] / (item["capacity_tons"] * item["voyages_count"]), abs=1e-3)
    changed = [g for g in cmp_["groups"] if g["changed"]]
    recs = client.get("/api/recommendations", params={"plan_id": pid}).json()["items"]
    assert {r["recommendation_id"] for r in recs} == {g["recommendation_id"] for g in changed}

    snap = client.get("/api/ops/snapshot", params={"as_of_date": AS_OF, "region_id": REGION}).json()
    assert snap["kpis"]["expected_savings_mln_rub"] == pytest.approx(
        cmp_["totals"]["before"]["total_cost_mln_rub"] - cmp_["totals"]["after"]["total_cost_mln_rub"], abs=1e-3)
    assert {r["recommendation_id"] for r in snap["latest_recommendations"]} <= {r["recommendation_id"] for r in recs}
    assert any(pr["plan_id"] == pid for pr in snap["plan_refs"])
    no_plan = client.get("/api/ops/snapshot", params={"as_of_date": "2026-08-13", "region_id": REGION}).json()
    assert no_plan["kpis"]["expected_savings_mln_rub"] is None

    # Повтор той же оптимизации: тот же plan_id (неизменяемый план, без дублей рекомендаций).
    j2 = _optimize(client, "min_cost")
    assert j2["result_ref"]["id"] == pid and j2["cache_hit"] is True


def test_recommendation_reject_idempotent_and_joint_conflict(client: TestClient) -> None:
    pid = _optimize(client, "min_cost")["result_ref"]["id"]
    recs = client.get("/api/recommendations", params={"plan_id": pid}).json()["items"]
    assert len(recs) >= 2
    a, b = recs[0], recs[1]
    url = f"/api/recommendations/{a['recommendation_id']}/decision"
    no_reason = client.post(url, json={"decision": "reject", "expected_version": 1, "idempotency_key": "d1"})
    assert no_reason.status_code == 422 and no_reason.json()["error_code"] == "reason_required"
    body = {"decision": "reject", "reason": "Нет причала", "expected_version": 1, "idempotency_key": "d1"}
    r1 = client.post(url, json=body)
    assert r1.status_code == 200 and r1.json()["recommendation"]["status"] == "rejected"
    r2 = client.post(url, json=body)
    assert r2.status_code == 200 and r2.json()["idempotent_replay"] is True
    assert r2.json()["decision_id"] == r1.json()["decision_id"]
    other = client.post(f"/api/recommendations/{b['recommendation_id']}/decision",
                        json={"decision": "accept", "reason": "ok", "expected_version": 1, "idempotency_key": "d2"})
    assert other.status_code == 409 and other.json()["error_code"] == "joint_plan_conflict"
    audit = client.get("/api/ops/audit", params={"related_id": a["recommendation_id"]}).json()["items"]
    assert any(e["event_type"] == "recommendation_rejected" for e in audit)


def test_recommendation_accept_goes_through_latch(client: TestClient) -> None:
    pid = _optimize(client, "min_cost")["result_ref"]["id"]
    rec = client.get("/api/recommendations", params={"plan_id": pid}).json()["items"][0]
    url = f"/api/recommendations/{rec['recommendation_id']}/decision"
    r = client.post(url, json={"decision": "accept", "reason": "согласовано штабом", "expected_version": 1,
                               "idempotency_key": "acc-1"})
    assert r.status_code == 200, r.text
    assert r.json()["recommendation"]["status"] == "accepted"
    commit_id = r.json()["commit_id"]
    assert r.json()["recommendation"]["decisions"][0]["commit_id"] == commit_id
    journal = client.get(f"/api/regions/{REGION}/hitl/journal").json()
    assert any(e["commit_id"] == commit_id for e in journal["entries"])
    assert all(e["fgis_write_back"] is False for e in journal["entries"])
    siblings = client.get("/api/recommendations", params={"plan_id": pid}).json()["items"]
    assert all(s["status"] == "accepted" for s in siblings)


# ---------------------------------------------------------------------------
# Alerts lifecycle
# ---------------------------------------------------------------------------

def test_alert_lifecycle_and_conflicts(client: TestClient) -> None:
    items = client.get("/api/alerts", params={"as_of_date": "2026-08-20", "region_id": REGION, "type": "forecast"}).json()["items"]
    assert items, "ожидаются forecast-алерты из скраббера"
    al = items[0]
    aid = al["alert_id"]
    bad = client.patch(f"/api/alerts/{aid}", json={"status": "resolved", "expected_version": al["version"], "reason": "x"})
    assert bad.status_code == 422 and bad.json()["error_code"] == "invalid_transition"
    ok = client.patch(f"/api/alerts/{aid}", json={"status": "reviewed", "expected_version": al["version"],
                                                      "effective_as_of_date": "2026-08-20"})
    assert ok.status_code == 200 and ok.json()["version"] == al["version"] + 1 and ok.json()["status"] == "reviewed"
    replay = client.patch(f"/api/alerts/{aid}", json={"status": "reviewed", "expected_version": al["version"]})
    assert replay.status_code == 200 and replay.json()["version"] == al["version"] + 1
    stale = client.patch(f"/api/alerts/{aid}", json={"status": "decision_made", "expected_version": al["version"],
                                                         "reason": "решение штаба"})
    assert stale.status_code == 409 and stale.json()["error_code"] == "version_conflict"
    no_basis = client.patch(f"/api/alerts/{aid}", json={"status": "decision_made", "expected_version": al["version"] + 1})
    assert no_basis.status_code == 422
    # Статус на дату раньше effective_as_of_date — ещё detected (нет утечки будущего).
    early = client.get(f"/api/alerts/{aid}", params={"as_of_date": al["first_as_of_date"]}).json()
    if al["first_as_of_date"] < "2026-08-20":
        assert early["status"] == "detected"
    events = client.get("/api/ops/audit", params={"related_id": aid}).json()["items"]
    assert [e["event_type"] for e in events].count("alert_status_changed") == 1


def test_alerts_pagination_is_stable(client: TestClient) -> None:
    seen: list[str] = []
    cursor = None
    for _ in range(50):
        params = {"region_id": REGION, "limit": 2}
        if cursor:
            params["cursor"] = cursor
        page = client.get("/api/alerts", params=params).json()
        seen += [a["alert_id"] for a in page["items"]]
        cursor = page["next_cursor"]
        if not cursor:
            break
    full = client.get("/api/alerts", params={"region_id": REGION, "limit": 200}).json()["items"]
    assert seen == [a["alert_id"] for a in full]
    assert len(seen) == len(set(seen))
    assert client.get("/api/alerts", params={"limit": 0}).status_code == 422


# ---------------------------------------------------------------------------
# Snapshot / timeline / logistics / reference / observations
# ---------------------------------------------------------------------------

def test_snapshot_no_future_leakage_and_coverage(client: TestClient) -> None:
    s = client.get("/api/ops/snapshot", params={"as_of_date": "2026-08-20", "region_id": REGION}).json()
    assert s["coverage"] in ("available", "partial", "no_data")
    assert all(p["date"] <= "2026-08-20" for p in s["series"]["plan_fact_forecast"])
    assert all(p["date"] <= "2026-08-20" for p in s["series"]["overall_disruption_probability"])
    assert set(s["metric_metadata"]) == set(s["kpis"])
    assert s["kpis"]["fleet_availability_pct"] is None
    assert s["metric_metadata"]["fleet_availability_pct"]["coverage"] == "no_data"
    winter = client.get("/api/ops/snapshot", params={"as_of_date": "2026-02-01", "region_id": REGION}).json()
    assert winter["kpis"]["cargo_at_risk_tons"] is None
    assert winter["coverage_details"]["forecast"]["coverage"] == "no_data"
    bad = client.get("/api/ops/snapshot", params={"as_of_date": "2025-12-31"})
    assert bad.status_code == 422 and bad.json()["error_code"] == "date_out_of_range"
    scope = client.get("/api/ops/snapshot", params={"as_of_date": "2026-08-20", "region_id": REGION, "river": "Волга"})
    assert scope.status_code == 422 and scope.json()["error_code"] == "invalid_scope"


def test_timeline_covers_365_days(client: TestClient) -> None:
    t = client.get("/api/ops/timeline", params={"region_id": REGION}).json()
    assert len(t["days"]) == 365
    assert t["days"][0]["date"] == "2026-01-01" and t["days"][-1]["date"] == "2026-12-31"
    assert {d["coverage"] for d in t["days"]} <= {"available", "partial", "no_data"}
    assert t["days"][0]["coverage"] == "no_data"
    assert any(d["coverage"] == "available" for d in t["days"])


def test_logistics_trips_not_from_future(client: TestClient) -> None:
    lg = client.get(f"/api/regions/{REGION}/logistics", params={"as_of_date": "2026-07-01"}).json()
    assert lg["warehouses"]["coverage"] == "no_data"
    assert all(t["departure_date"] <= "2026-07-01" for t in lg["simulated_trips"])
    assert all(t["outcome"] is None for t in lg["simulated_trips"] if t["status_on_date"] == "in_transit")


def test_reference_and_observations(client: TestClient) -> None:
    ref = client.get(f"/api/regions/{REGION}/reference").json()
    assert {f["display_profile"] for f in ref["fleet"]} >= {"barge", "truck", "an26"}
    assert ref["capabilities"]["reallocate_vessel"]["available"] is False
    seg = next(s for s in ref["segments"] if s["depth_observations_available"])
    op = client.get(f"/api/regions/{REGION}/observations", params={"variable": "depth_cm", "segment_id": seg["segment_id"],
                                                                       "as_of_date": "2026-08-01"})
    assert op.status_code == 200, op.text
    assert all(p["date"] <= "2026-08-01" for p in op.json()["points"])
    need_date = client.get(f"/api/regions/{REGION}/observations", params={"variable": "depth_cm", "segment_id": seg["segment_id"]})
    assert need_date.status_code == 422


# ---------------------------------------------------------------------------
# Jobs: forecast inference, restart, training (mocked)
# ---------------------------------------------------------------------------

def test_forecast_job_persists_immutable_forecast(client: TestClient) -> None:
    r = client.post("/api/jobs", json={"kind": "forecast_inference", "region_id": "evenkia_2026", "as_of_date": "2026-07-20"})
    assert r.status_code == 202
    assert r.json()["poll_after_ms"] is not None
    j = _wait_job(client, r.json()["job_id"])
    assert j["status"] == "succeeded", j
    fc = client.get(j["result_ref"]["url"]).json()
    assert fc["issue_date"] == "2026-07-20" and fc["forecast"]["as_of_date"] == "2026-07-20"
    j2 = _wait_job(client, client.post("/api/jobs", json={"kind": "forecast_inference", "region_id": "evenkia_2026",
                                                              "as_of_date": "2026-07-20"}).json()["job_id"])
    assert j2["result_ref"]["id"] == j["result_ref"]["id"] and j2["cache_hit"] is True
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.post("/api/jobs", json={"kind": "forecast_inference", "region_id": "nope", "as_of_date": "2026-07-20"}).status_code == 404


def test_restart_marks_unfinished_jobs_failed_and_keeps_journal(client: TestClient) -> None:
    from backend.ops import jobs
    from backend.ops.db import close_pool, jsonb, transaction
    from backend.ops.common import now_utc

    q = client.post(f"/api/regions/{REGION}/hitl/quote", json={}).json()
    c = client.post(f"/api/regions/{REGION}/hitl/commit", json={"quote_id": q["quote_id"],
                                                                "expected_plan_sha256": q["plan_sha256"],
                                                                "idempotency_key": "restart-1"})
    assert c.status_code == 200, c.text
    with transaction() as conn:
        conn.execute(
            "INSERT INTO jobs (job_id, kind, status, region_id, parameters, request_hash, requested_at) "
            "VALUES ('job-stuck', 'optimization', 'running', %s, %s, 'h', %s)",
            (REGION, jsonb({}), now_utc()),
        )
    close_pool()  # «перезапуск» процесса: новое подключение
    assert jobs.recover_interrupted_jobs() == 1
    stuck = client.get("/api/jobs/job-stuck").json()
    assert stuck["status"] == "failed" and stuck["error_code"] == "interrupted_by_restart"
    journal = client.get(f"/api/regions/{REGION}/hitl/journal").json()
    assert any(e["idempotency_key"] == "restart-1" for e in journal["entries"])
    replay = client.post(f"/api/regions/{REGION}/hitl/commit", json={"quote_id": q["quote_id"],
                                                                     "expected_plan_sha256": q["plan_sha256"],
                                                                     "idempotency_key": "restart-1"})
    assert replay.json()["idempotent_replay"] is True


def test_training_disabled_returns_503(client: TestClient) -> None:
    r = client.post("/api/jobs", json={"kind": "model_training"})
    assert r.status_code == 503 and r.json()["error_code"] == "training_unavailable"
    bad = client.post("/api/jobs", json={"kind": "model_training", "parameters": {"script": "rm -rf /"}})
    assert bad.status_code == 422
    models = client.get("/api/ml/models").json()
    assert models["active_version"] and models["items"][0]["status"] == "active"
    assert models["training"]["available"] is False


@pytest.mark.parametrize("degrade", [False, True])
def test_training_job_publish_or_keep_active(client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                             degrade: bool) -> None:
    from backend.ops import jobs
    from ml.config import ARTIFACTS_DIR

    active = tmp_path / "active"
    active.mkdir()
    for name in ("metrics_report.json", "manifest.json", "rating_curves.json"):
        shutil.copy2(Path(ARTIFACTS_DIR) / name, active / name)
    (active / "forecast_bundle_v3.joblib").write_bytes(b"old-bundle")
    monkeypatch.setenv("OPS_TRAINING_ENABLED", "1")
    monkeypatch.setattr(jobs, "RUNTIME_DIR", tmp_path / "runtime")
    monkeypatch.setattr(jobs, "_active_artifacts_dir", lambda: active)

    def fake_train(staging: Path, params: dict, log_path: Path) -> None:
        assert set(params) == {"profile", "jobs", "optuna_trials"}
        rep = json.loads((staging / "metrics_report.json").read_text(encoding="utf-8"))
        factor = 1.2 if degrade else 0.99
        for k in ("cv_2012_2025", "test_2026_glofas"):
            rep["layers"]["daily"][k]["pinball_mean"] *= factor
        (staging / "metrics_report.json").write_text(json.dumps(rep), encoding="utf-8")
        (staging / "forecast_bundle_v3.joblib").write_bytes(b"new-bundle")

    monkeypatch.setattr(jobs, "run_training_subprocess", fake_train)
    monkeypatch.setattr(jobs, "validate_staging_subprocess", lambda staging: {"smoke_inference": {"mock": 1}})
    r = client.post("/api/jobs", json={"kind": "model_training", "parameters": {"profile": "fast", "jobs": 1}})
    assert r.status_code == 202, r.text
    j = _wait_job(client, r.json()["job_id"])
    if degrade:
        assert j["status"] == "failed" and j["error_code"] == "quality_degraded"
        assert (active / "forecast_bundle_v3.joblib").read_bytes() == b"old-bundle"
        tech = client.get("/api/alerts", params={"type": "technical"}).json()["items"]
        assert any(a["alert_id"] == f"al-tech-{j['job_id']}" and a["geo"] is False for a in tech)
    else:
        assert j["status"] == "succeeded", j
        assert (active / "forecast_bundle_v3.joblib").read_bytes() == b"new-bundle"
        assert any((tmp_path / "runtime" / "ml_archive").rglob("forecast_bundle_v3.joblib"))


def test_storage_unavailable_returns_503(monkeypatch: pytest.MonkeyPatch, ops_db: str) -> None:
    from backend.ops import bootstrap
    from backend.ops.db import close_pool

    close_pool()
    monkeypatch.setenv("OPS_DATABASE_URL", "postgresql://ops@127.0.0.1:1/none")
    bootstrap.invalidate_data()
    try:
        with TestClient(app) as c:
            r = c.get("/api/alerts")
            assert r.status_code == 503 and r.json()["error_code"] == "storage_unavailable"
            assert c.get("/api/health").status_code == 200
    finally:
        close_pool()
        monkeypatch.setenv("OPS_DATABASE_URL", ops_db)
        bootstrap.invalidate_data()


def test_accept_via_legacy_hitl_quote_fixes_saved_plan(client: TestClient) -> None:
    pid = _optimize(client, "min_risk")["result_ref"]["id"]
    rec = client.get("/api/recommendations", params={"plan_id": pid}).json()["items"][0]
    saved = client.get(f"/api/ops/plans/{pid}").json()
    q = client.post(f"/api/regions/{REGION}/hitl/quote", json={"recommendation_id": rec["recommendation_id"]})
    assert q.status_code == 200, q.text
    quote = q.json()
    assert quote["plan_id"] == pid and quote["recommendation_id"] == rec["recommendation_id"]
    assert quote["plan_sha256"] == saved["plan_sha256"], "котировка должна фиксировать именно сохранённый план"
    body = {"quote_id": quote["quote_id"], "expected_plan_sha256": quote["plan_sha256"], "idempotency_key": "hitl-rec-1",
            "reason_code": "SHTAB", "confirm_red_override": True}
    c = client.post(f"/api/regions/{REGION}/hitl/commit", json=body)
    assert c.status_code == 200, c.text
    assert c.json()["decision_id"] and c.json()["recommendation_id"] == rec["recommendation_id"]
    assert client.get(f"/api/recommendations/{rec['recommendation_id']}").json()["status"] == "accepted"
    replay = client.post(f"/api/regions/{REGION}/hitl/commit", json=body)
    assert replay.json()["idempotent_replay"] is True and replay.json()["decision_id"] == c.json()["decision_id"]
    other_key = client.post(f"/api/regions/{REGION}/hitl/commit", json={**body, "expected_plan_sha256": "0" * 64})
    assert other_key.status_code == 409
    # Принято ≠ устранено: алерты рекомендации не переходят в resolved.
    for aid in rec["alert_ids"]:
        assert client.get(f"/api/alerts/{aid}").json()["status"] != "resolved"
    events = client.get("/api/ops/audit", params={"related_id": rec["recommendation_id"]}).json()["items"]
    assert [e["event_type"] for e in events].count("recommendation_accepted") == 1


def test_comparison_with_explicit_saved_baseline(client: TestClient) -> None:
    p1 = _optimize(client, "min_cost")["result_ref"]["id"]
    p2 = _optimize(client, "min_risk")["result_ref"]["id"]
    cmp_ = client.get(f"/api/ops/plans/{p2}/comparison", params={"baseline_plan_id": p1}).json()
    assert cmp_["status"] == "available" and cmp_["comparison_basis"] == "saved_plan"
    assert cmp_["baseline_plan_id"] == p1 and cmp_["totals"]["mass_balance_ok"] is True
    assert client.get("/api/ops/plans/pl-unknown/comparison").status_code == 404
    other = client.post("/api/jobs", json={"kind": "optimization", "region_id": REGION, "as_of_date": "2026-09-01",
                                           "parameters": {"objective": "min_cost"}}).json()
    p3 = _wait_job(client, other["job_id"])["result_ref"]["id"]
    diff_date = client.get(f"/api/ops/plans/{p3}/comparison", params={"baseline_plan_id": p1}).json()
    assert diff_date["status"] == "comparison_unavailable" and diff_date["reason_ru"]
