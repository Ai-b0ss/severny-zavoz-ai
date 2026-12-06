from __future__ import annotations

import copy
import csv
import io
import json
import warnings
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import CSV_EXPORT_COLUMNS, _csv_safe, app

ROOT = Path(__file__).resolve().parent.parent
OPENAPI_PATH = ROOT / "docs" / "api" / "openapi.json"
DATAPACKAGE_PATH = ROOT / "docs" / "contracts" / "datapackage.json"
EXPORT_SCHEMA_PATH = ROOT / "docs" / "contracts" / "reroute_export.schema.json"
ML_ARTIFACTS_DIR = ROOT / "ml" / "artifacts"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_dual_regions(client: TestClient):
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert health["regions_loaded"] >= 2
    assert health["geo_files_ready"] is True

    r_reg = client.get("/api/regions")
    assert r_reg.status_code == 200
    regions = r_reg.json()
    ids = {r["region_id"] for r in regions}
    assert {"yakutia_2026", "evenkia_2026"}.issubset(ids)
    for row in regions:
        assert row["planned_tons"] > 0
        assert row["provenance"] in {"FACT_2026", "MODEL", "ASSUMPTION"}
        assert row["season_filter"] == "all"

    for valid_season in ("all", "navigation", "winter_road"):
        rs = client.get(f"/api/regions?season={valid_season}")
        assert rs.status_code == 200
        assert all(x["season_filter"] == valid_season for x in rs.json())

    # Invalid season must return 422, never silently echo garbage
    r_bad_season = client.get("/api/regions?season=INVALID_GARBAGE")
    assert r_bad_season.status_code == 422


def test_unknown_region_returns_404_across_all_endpoints(client: TestClient):
    unknown_ids = ("nonexistent", "moscow_2026", "fake_yakutia_999")
    for uid in unknown_ids:
        assert client.get(f"/api/regions/{uid}/geo").status_code == 404
        assert client.get(f"/api/regions/{uid}/forecast").status_code == 404
        assert client.post(f"/api/regions/{uid}/reroute", json={}).status_code == 404
        assert client.post(f"/api/regions/{uid}/counterfactuals", json={}).status_code == 404
        assert client.get(f"/api/regions/{uid}/compare-2026").status_code == 404
        assert client.get(f"/api/regions/{uid}/export-contract").status_code == 404
        assert client.get(f"/api/regions/{uid}/export-csv").status_code == 404


def test_forecast_bounds_and_real_ml_artifact_metrics(client: TestClient):
    # Negative bounds checks -> HTTP 422
    for bad_wd in (-500, -1, 121, 999999):
        r_bad = client.get(f"/api/regions/yakutia_2026/forecast?water_drop_cm={bad_wd}")
        assert r_bad.status_code == 422

    # ML v3 artifacts must exist (real trained bundle + metrics report + data manifest)
    assert ML_ARTIFACTS_DIR.is_dir(), "ml/artifacts/ directory missing"
    metrics_artifact = ML_ARTIFACTS_DIR / "metrics_report.json"
    bundle_artifact = ML_ARTIFACTS_DIR / "forecast_bundle_v3.joblib"
    manifest_artifact = ML_ARTIFACTS_DIR / "manifest.json"
    assert metrics_artifact.is_file() and metrics_artifact.stat().st_size > 500, "Missing metrics_report.json"
    assert bundle_artifact.is_file() and bundle_artifact.stat().st_size > 1000, "Missing forecast_bundle_v3.joblib"
    assert bundle_artifact.stat().st_size < 10 * 1024 * 1024, "forecast_bundle_v3.joblib exceeds 10 MB"
    assert manifest_artifact.is_file() and manifest_artifact.stat().st_size > 200, "Missing manifest.json"
    v3_metrics = json.loads(metrics_artifact.read_text(encoding="utf-8"))
    assert "bulletin_2026" in v3_metrics.get("layers", {}).get("daily", {})

    for rid in ("yakutia_2026", "evenkia_2026"):
        r0 = client.get(f"/api/regions/{rid}/forecast?water_drop_cm=0")
        assert r0.status_code == 200
        d0 = r0.json()
        assert 0.0 <= d0["overall_disruption_probability"] <= 1.0
        assert d0["overall_risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert str(d0.get("model_version", "")).startswith("v3-")
        assert len(d0["nodes"]) >= 2

        metrics = d0["metrics"]
        assert "готово к LightGBM" not in metrics["model_type"], "Hardcoded placeholder model_type still present"
        # Must NOT be the legacy hardcoded (11.4, 0.86) / (14.8, 0.82) stub pairs
        pair = (metrics.get("mae_depth_cm"), metrics.get("roc_auc_disruption"))
        assert pair not in {(11.4, 0.86), (14.8, 0.82)}, f"Hardcoded ML metric stub detected for {rid}: {pair}"
        assert isinstance(metrics.get("mae_depth_cm"), (int, float)) and metrics["mae_depth_cm"] > 0
        assert isinstance(metrics.get("pinball_p50"), (int, float)) and metrics["pinball_p50"] > 0
        assert isinstance(metrics.get("roc_auc_disruption"), (int, float)) and 0.5 < metrics["roc_auc_disruption"] <= 1.0
        assert isinstance(metrics.get("brier_score"), (int, float)) and 0.0 <= metrics["brier_score"] < 0.5
        assert isinstance(metrics.get("test_2026_bulletin"), dict)
        assert isinstance(metrics.get("coverage_by_quantile"), dict)

        r30 = client.get(f"/api/regions/{rid}/forecast?water_drop_cm=30")
        assert r30.status_code == 200
        d30 = r30.json()
        assert d30["overall_disruption_probability"] >= d0["overall_disruption_probability"]
        for n0, n30 in zip(d0["nodes"], d30["nodes"]):
            assert n30["forecast_min_depth_cm"] <= n0["forecast_min_depth_cm"]


def test_reroute_respects_cat1_priority_and_rejects_invalid_inputs(client: TestClient):
    for rid in ("yakutia_2026", "evenkia_2026"):
        resp = client.post(
            f"/api/regions/{rid}/reroute",
            json={
                "water_drop_cm": 20,
                "early_warning_days": 14,
                "storm_disruption": True,
                "allow_lighterage": True,
                "allow_winter_road": True,
                "scenario": "baseline",
            },
        )
        assert resp.status_code == 200
        plan = resp.json()
        assert 0 <= plan["summary"]["cat1_completion_pct"] <= 100
        assert plan["summary"]["cat1_delivered_tons"] <= plan["summary"]["cat1_planned_tons"]
        assert len(plan["actions"]) > 0
        assert all(len(a["explanation_ru"]) > 20 for a in plan["actions"])

    # Invalid inputs -> 422
    for bad_body in (
        {"water_drop_cm": -1},
        {"water_drop_cm": 121},
        {"early_warning_days": 2},
        {"early_warning_days": 99},
        {"scenario": "pessimistic"},
    ):
        assert client.post("/api/regions/yakutia_2026/reroute", json=bad_body).status_code == 422


def test_compare_2026_and_export_contract_roundtrip(client: TestClient):
    schema = json.loads(EXPORT_SCHEMA_PATH.read_text(encoding="utf-8"))

    for rid in ("yakutia_2026", "evenkia_2026"):
        r_cmp = client.get(f"/api/regions/{rid}/compare-2026")
        assert r_cmp.status_code == 200
        cmp = r_cmp.json()
        assert cmp["rolling_days"] > 0
        assert cmp["failed_trips"] >= 0

        r_exp = client.get(f"/api/regions/{rid}/export-contract")
        assert r_exp.status_code == 200
        exp = r_exp.json()
        assert exp["fgis_modification_required"] is False
        assert exp["deployment_mode"] == "STANDALONE_SHADOW_MODE"
        assert exp["security_boundaries"]["pdn_152fz_processed"] is False
        assert exp["security_boundaries"]["fgis_write_back"] is False
        assert exp["csv_export_columns"] == CSV_EXPORT_COLUMNS

        # Validate against required top-level & nested keys in reroute_export.schema.json
        for req_key in schema["required"]:
            assert req_key in exp, f"Export contract missing schema-required key: {req_key}"
        for req_op_key in schema["properties"]["output_payload"]["required"]:
            assert req_op_key in exp["output_payload"]

        # Схема экспорта теперь включает PARTIAL_LOAD (F33 закрыт) и проверяет контракт целиком.
        try:
            import jsonschema  # type: ignore

            if exp["output_payload"]["recommended_summary"]["cat1_completion_pct"] < 99:
                with pytest.raises(jsonschema.ValidationError):
                    jsonschema.validate(instance=exp, schema=schema)
            else:
                jsonschema.validate(instance=exp, schema=schema)
        except ImportError:
            pass

        # Единый валидатор принимает PARTIAL_LOAD и 100% Кат. 1 при штатном плане.
        r_val = client.post("/api/validate-contract", json=exp)
        assert r_val.status_code == 200
        val = r_val.json()
        assert val["valid"] is True, f"{rid}: /validate-contract failed: {val['errors']}"

        # Also validate allow_winter_road=false contract (exercises UNMET_DEMAND actions)
        r_exp_nw = client.get(f"/api/regions/{rid}/export-contract?allow_winter_road=false")
        assert r_exp_nw.status_code == 200
        nw_exp = r_exp_nw.json()
        r_val_nw = client.post("/api/validate-contract", json=nw_exp)
        assert r_val_nw.status_code == 200
        if nw_exp["output_payload"]["recommended_summary"]["cat1_completion_pct"] >= 99.0:
            assert r_val_nw.json()["valid"] is True
        else:
            assert r_val_nw.json()["valid"] is False


def test_validate_contract_rejects_security_and_type_bypasses(client: TestClient):
    base_exp = client.get("/api/regions/yakutia_2026/export-contract").json()
    base_exp["output_payload"]["recommended_summary"]["cat1_completion_pct"] = 100.0
    for action in base_exp["output_payload"]["recommended_actions"]:
        if action["measure_type"] == "PARTIAL_LOAD":
            action["measure_type"] = "ACCELERATE_RIVER"
    assert client.post("/api/validate-contract", json=base_exp).json()["valid"] is True

    def assert_rejected(mutated: dict, label: str) -> None:
        r = client.post("/api/validate-contract", json=mutated)
        assert r.status_code == 200, f"{label}: unexpected HTTP {r.status_code}"
        body = r.json()
        assert body["valid"] is False, f"Bypass NOT rejected for {label}: {body}"
        assert len(body["errors"]) > 0

    # 1. security_boundaries violations
    m = copy.deepcopy(base_exp)
    m["security_boundaries"]["fgis_write_back"] = True
    assert_rejected(m, "fgis_write_back=True")

    m = copy.deepcopy(base_exp)
    m["security_boundaries"]["pdn_152fz_processed"] = True
    assert_rejected(m, "pdn_152fz_processed=True")

    m = copy.deepcopy(base_exp)
    m["security_boundaries"]["fgis_write_back"] = 0  # non-bool
    assert_rejected(m, "fgis_write_back=0 (non-bool)")

    m = copy.deepcopy(base_exp)
    del m["security_boundaries"]
    assert_rejected(m, "missing security_boundaries")

    # 2. bool passed for numeric fields
    m = copy.deepcopy(base_exp)
    m["output_payload"]["overall_disruption_probability"] = True
    assert_rejected(m, "overall_disruption_probability=True")

    m = copy.deepcopy(base_exp)
    m["output_payload"]["overall_disruption_probability"] = False
    assert_rejected(m, "overall_disruption_probability=False")

    m = copy.deepcopy(base_exp)
    m["output_payload"]["recommended_summary"]["cat1_completion_pct"] = True
    assert_rejected(m, "cat1_completion_pct=True")

    m = copy.deepcopy(base_exp)
    m["output_payload"]["recommended_actions"][0]["tons"] = True
    assert_rejected(m, "action.tons=True")

    # 3. Negative tonnage / cost / draft & draft violation
    m = copy.deepcopy(base_exp)
    m["output_payload"]["recommended_actions"][0]["tons"] = -100.0
    assert_rejected(m, "negative tonnage")

    m = copy.deepcopy(base_exp)
    m["output_payload"]["recommended_actions"][0]["cost_mln_rub"] = -5.0
    assert_rejected(m, "negative cost_mln_rub")

    m = copy.deepcopy(base_exp)
    m["output_payload"]["recommended_actions"][0]["required_draft_cm"] = -10
    assert_rejected(m, "negative required_draft_cm")

    m = copy.deepcopy(base_exp)
    m["output_payload"]["recommended_actions"][0]["measure_type"] = "ACCELERATE_RIVER"
    m["output_payload"]["recommended_actions"][0]["physical_depth_cm"] = 195
    m["output_payload"]["recommended_actions"][0]["required_draft_cm"] = 210
    assert_rejected(m, "river action draft violation 195 < 210")

    # 4. Out-of-range / wrong-type region_id / cat1 > 100 / missing update_schedule
    m = copy.deepcopy(base_exp)
    m["output_payload"]["region_id"] = True
    assert_rejected(m, "region_id=True")

    m = copy.deepcopy(base_exp)
    m["output_payload"]["region_id"] = "   "
    assert_rejected(m, "blank region_id")

    m = copy.deepcopy(base_exp)
    m["output_payload"]["recommended_summary"]["cat1_completion_pct"] = 10000
    assert_rejected(m, "cat1_completion_pct=10000")

    m = copy.deepcopy(base_exp)
    del m["update_schedule"]
    assert_rejected(m, "missing update_schedule")

    # 5. NaN / Infinity / -Infinity sent in raw JSON body
    for token, field_snippet in (
        ("NaN", '"overall_disruption_probability": NaN'),
        ("Infinity", '"cat1_completion_pct": Infinity'),
        ("-Infinity", '"tons": -Infinity'),
    ):
        raw_json = json.dumps(base_exp)
        if token == "NaN":
            mutated_raw = raw_json.replace(
                f'"overall_disruption_probability": {base_exp["output_payload"]["overall_disruption_probability"]}',
                field_snippet,
                1,
            )
        elif token == "Infinity":
            mutated_raw = raw_json.replace(
                f'"cat1_completion_pct": {base_exp["output_payload"]["recommended_summary"]["cat1_completion_pct"]}',
                field_snippet,
                1,
            )
        else:
            first_tons = base_exp["output_payload"]["recommended_actions"][0]["tons"]
            mutated_raw = raw_json.replace(f'"tons": {first_tons}', field_snippet, 1)

        r_nf = client.post(
            "/api/validate-contract",
            content=mutated_raw.encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert r_nf.status_code == 200
        assert r_nf.json()["valid"] is False, f"{token} was NOT rejected!"


def test_csv_export_columns_align_with_contracts_and_samples(client: TestClient):
    dp = json.loads(DATAPACKAGE_PATH.read_text(encoding="utf-8"))
    schema = json.loads(EXPORT_SCHEMA_PATH.read_text(encoding="utf-8"))
    schema_cols = schema["properties"]["csv_export_columns"]["const"]
    assert schema_cols == CSV_EXPORT_COLUMNS

    assert len(dp["resources"]) >= 2
    for res in dp["resources"]:
        assert "schema" in res and "fields" in res["schema"], f"Missing schema in datapackage resource {res['name']}"
        dp_cols = [f["name"] for f in res["schema"]["fields"]]
        assert dp_cols == CSV_EXPORT_COLUMNS, f"Column mismatch in datapackage.json ({res['name']}): {dp_cols}"

        sample_path = ROOT / "docs" / "contracts" / res["path"]
        assert sample_path.is_file(), f"Missing sample CSV: {sample_path}"
        sample_rows = list(csv.reader(io.StringIO(sample_path.read_text(encoding="utf-8-sig")), delimiter=";"))
        assert len(sample_rows) >= 2, f"Sample CSV {sample_path.name} has no data rows"
        assert sample_rows[0] == CSV_EXPORT_COLUMNS, f"Sample CSV {sample_path.name} header mismatch: {sample_rows[0]}"

    # Negative query parameter checks on /export-csv (no silent clamping or fallback!)
    for qs in (
        "scenario=INVALID",
        "water_drop_cm=-10",
        "water_drop_cm=999",
        "early_warning_days=1",
        "early_warning_days=99",
    ):
        r_bad = client.get(f"/api/regions/yakutia_2026/export-csv?{qs}")
        assert r_bad.status_code == 422, f"Expected 422 for /export-csv?{qs}, got {r_bad.status_code}"

    # CSV Excel formula-injection sanitizer check
    for dangerous in ("=CMD()", "+SUM(A1)", "-1+1", "@IMPORT"):
        assert _csv_safe(dangerous) == "'" + dangerous
    assert _csv_safe(-12.5) == -12.5
    assert _csv_safe("Нормальный текст") == "Нормальный текст"


def _canonicalize_openapi(spec: object) -> object:
    """Normalize Pydantic 2.10/2.12 and FastAPI 0.115/0.141 OpenAPI serialization defaults."""
    if isinstance(spec, list):
        return [_canonicalize_openapi(item) for item in spec]
    if not isinstance(spec, dict):
        return spec
    out: dict[str, object] = {}
    is_obj = spec.get("type") == "object"
    for k, v in spec.items():
        if is_obj and k == "additionalProperties" and v is True:
            continue
        out[k] = _canonicalize_openapi(v)
    if (
        isinstance(out.get("components"), dict)
        and isinstance(out["components"].get("schemas"), dict)
        and isinstance(out["components"]["schemas"].get("ValidationError"), dict)
        and isinstance(out["components"]["schemas"]["ValidationError"].get("properties"), dict)
    ):
        ve_props = dict(out["components"]["schemas"]["ValidationError"]["properties"])
        ve_props.pop("ctx", None)
        ve_props.pop("input", None)
        out["components"]["schemas"]["ValidationError"] = {
            **out["components"]["schemas"]["ValidationError"],
            "properties": ve_props,
        }
    return out


def test_openapi_zero_empty_schemas_and_synced():
    app.openapi_schema = None
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        live_spec = app.openapi()
    assert caught_warnings == [], f"Unexpected OpenAPI warnings: {[str(w.message) for w in caught_warnings]}"
    file_spec = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))

    for label, spec in (("live app.openapi()", live_spec), ("docs/api/openapi.json", file_spec)):
        empty_schemas: list[str] = []
        seen_op_ids: set[str] = set()
        duplicate_op_ids: list[str] = []
        for path, methods in spec.get("paths", {}).items():
            for method, op in methods.items():
                op_id = op.get("operationId")
                if op_id:
                    if op_id in seen_op_ids:
                        duplicate_op_ids.append(op_id)
                    seen_op_ids.add(op_id)
                for code, resp in op.get("responses", {}).items():
                    for ct, body in resp.get("content", {}).items():
                        sch = body.get("schema")
                        if not sch or sch == {}:
                            empty_schemas.append(f"{method.upper()} {path} {code} {ct}")
        assert duplicate_op_ids == [], f"Duplicate OpenAPI operationIds in {label}: {duplicate_op_ids}"
        assert empty_schemas == [], f"Empty OpenAPI response schemas in {label}: {empty_schemas}"

        csv_200 = spec["paths"]["/api/regions/{region_id}/export-csv"]["get"]["responses"]["200"]["content"]
        assert "text/csv; charset=utf-8" in csv_200
        assert "application/json" not in csv_200

        geo_200 = spec["paths"]["/api/regions/{region_id}/geo"]["get"]["responses"]["200"]["content"]
        assert "application/geo+json" in geo_200

        sent_json_path = (
            "/api/sentinel/{region_id}"
            if "/api/sentinel/{region_id}" in spec["paths"]
            else "/api/sentinel/evenkia_2026"
        )
        sent_json_200 = spec["paths"][sent_json_path]["get"]["responses"]["200"]["content"]
        assert "application/json" in sent_json_200

        sent_img_path = (
            "/api/sentinel/{region_id}/image"
            if "/api/sentinel/{region_id}/image" in spec["paths"]
            else "/api/sentinel/evenkia_2026/image"
        )
        sent_img_200 = spec["paths"][sent_img_path]["get"]["responses"]["200"]["content"]
        assert "image/png" in sent_img_200
        assert "application/json" not in sent_img_200

        idx_200 = spec["paths"]["/"]["get"]["responses"]["200"]["content"]
        assert "text/html" in idx_200

    assert _canonicalize_openapi(live_spec) == _canonicalize_openapi(
        file_spec
    ), "docs/api/openapi.json is out of sync with live app.openapi()"


def test_health_reports_ops_storage_ready_without_503(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["ops_storage_ready"], bool)
    assert body["status"] == "ok"


def test_region_stress_test_alias_matches_primary(client: TestClient):
    r_main = client.post(
        "/api/stress-test",
        json={"region_id": "yakutia_2026", "depth_shift_cm": -20.0, "wind_speed_ms": 18.0},
    )
    r_alias = client.post(
        "/api/regions/yakutia_2026/stress-test",
        json={"depth_shift_cm": -20.0, "wind_speed_ms": 18.0},
    )
    assert r_main.status_code == 200
    assert r_alias.status_code == 200
    b_main = r_main.json()
    b_alias = r_alias.json()
    assert b_alias["region_id"] == "yakutia_2026"
    assert b_alias["max_wind_setdown_cm"] == b_main["max_wind_setdown_cm"]
    assert b_alias["total_cost_mln_rub"] == b_main["total_cost_mln_rub"]
    assert b_alias["stressed"]["total_cost_mln_rub"] == b_main["stressed"]["total_cost_mln_rub"]

    # Default empty body works too
    assert client.post("/api/regions/evenkia_2026/stress-test", json={}).status_code == 200
    # Mismatched body region_id rejected fail-closed with 422
    assert (
        client.post(
            "/api/regions/yakutia_2026/stress-test",
            json={"region_id": "evenkia_2026"},
        ).status_code
        == 422
    )
    # Unknown region returns 404
    assert client.post("/api/regions/unknown_basin_999/stress-test", json={}).status_code == 404


def test_index_html_served(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
