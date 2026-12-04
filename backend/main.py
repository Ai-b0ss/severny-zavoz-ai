from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from ml.forecast_model import build_region_forecast
from solver.models import RerouteRequest, to_dict
from solver.optimizer import compare_2026_retrospective, solve_reroute

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "regions_2026.json"
GEO_DIR = ROOT_DIR / "data" / "geo"
FRONTEND_DIR = ROOT_DIR / "frontend"

VALID_PROVENANCE = {"FACT_2026", "MODEL", "ASSUMPTION"}

SHADOW_MODE_ROADMAP = [
    {
        "stage": "Этап 1 — Калибровка",
        "period": "Май 2027",
        "mode": "Offline Calibration",
        "fgis_write": False,
        "pdn_152fz": False,
        "deliverable": "Загрузка открытой гидрометео-базы (Open-Meteo Flood, ERA5-Land, MASIE-NH, Sentinel-2/SAR) и сверка с планом завоза 411-ФЗ.",
        "kpi": "MAE глубины ≤ 12–15 см, ROC-AUC ≥ 0.82",
    },
    {
        "stage": "Этап 2 — Shadow Mode (пилот)",
        "period": "Июнь – Сентябрь 2027",
        "mode": "Read-Only Sidecar (ACL)",
        "fgis_write": False,
        "pdn_152fz": False,
        "deliverable": "Ежедневные прогнозы (06:00 UTC) и штабные пакеты JSON/CSV по триггеру P(срыва) ≥ 0.45 параллельно работе штаба без вмешательства во ФГИС.",
        "kpi": "Заблаговременность ≥ 14–21 сут, 100% исполнение 1-й категории",
    },
    {
        "stage": "Этап 3 — Фиксация эффекта и тиражирование",
        "period": "Октябрь – Ноябрь 2027",
        "mode": "Audit & Scale (25 регионов)",
        "fgis_write": False,
        "pdn_152fz": False,
        "deliverable": "Акт сверки экономии бюджета (снижение аварийных авиарейсов Ан-26/Ми-8 и демереджа ЛОРП/ЕРП), подключение новых речных бассейнов через regions.json.",
        "kpi": "Экономия ≥ 15–25% затрат на экстренный дозавоз",
    },
]

app = FastAPI(title="Северный завоз AI — Команда #3 «АйТам»", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_regions() -> dict[str, dict[str, Any]]:
    return {
        r["region_id"]: r
        for r in json.loads(DATA_PATH.read_text(encoding="utf-8"))["regions"]
    }


def _get(rid: str) -> dict[str, Any]:
    regs = _load_regions()
    if rid not in regs:
        raise HTTPException(status_code=404, detail=f"Регион '{rid}' не найден")
    return regs[rid]


def _compute_counterfactuals(region: dict[str, Any], req: RerouteRequest) -> dict[str, Any]:
    fc_base = build_region_forecast(region, water_drop_cm=req.water_drop_cm)
    base_plan = solve_reroute(region, req, forecast=fc_base, with_counterfactuals=False)
    base_s = base_plan.summary

    def _clone(**overrides: Any) -> RerouteRequest:
        data = to_dict(req)
        data.update(overrides)
        return RerouteRequest(**data)

    # 1. No lighterage
    cf_no_lgt = solve_reroute(
        region, _clone(allow_lighterage=False), forecast=fc_base, with_counterfactuals=False
    ).summary
    # 2. No early expedite (minimal warning = 5 days, baseline)
    cf_no_exp = solve_reroute(
        region, _clone(early_warning_days=5, scenario="baseline"), forecast=fc_base, with_counterfactuals=False
    ).summary
    # 3. No winter road deferral
    cf_no_win = solve_reroute(
        region, _clone(allow_winter_road=False), forecast=fc_base, with_counterfactuals=False
    ).summary
    avia_fleet = next(f for f in region["fleet"] if f["type"] == "AVIATION_AN26")
    win_avia_tons_saved = round(max(0.0, cf_no_win.aviation_tons - base_s.aviation_tons), 1)
    win_avia_cost_saved = round((win_avia_tons_saved * avia_fleet["tariff_rub_per_ton"]) / 1_000_000, 1)
    win_undelivered_tons = round(max(0.0, base_s.delivered_tons - cf_no_win.delivered_tons), 1)
    # 4. No storm / no additional water drop (counterfactual calm navigation)
    fc_calm = build_region_forecast(region, water_drop_cm=0)
    cf_no_storm = solve_reroute(
        region, _clone(storm_disruption=False, water_drop_cm=0), forecast=fc_calm, with_counterfactuals=False
    ).summary

    levers = [
        {
            "id": "no_lighterage",
            "title_ru": "Вклад лихтеровки (паузки ≤ 220/130 см)",
            "counterfactual_label_ru": "Если отключить лихтеровку",
            "cost_saving_mln_rub": round(cf_no_lgt.total_cost_mln_rub - base_s.total_cost_mln_rub, 1),
            "avia_flights_saved": max(0, cf_no_lgt.aviation_flights_count - base_s.aviation_flights_count),
            "avia_tons_saved": round(max(0.0, cf_no_lgt.aviation_tons - base_s.aviation_tons), 1),
            "counterfactual_cost_mln_rub": cf_no_lgt.total_cost_mln_rub,
            "explanation_ru": (
                f"Без лихтеровки стоимость плана возрастает с {base_s.total_cost_mln_rub} до "
                f"{cf_no_lgt.total_cost_mln_rub} млн ₽, а число авиарейсов меняется с "
                f"{base_s.aviation_flights_count} до {cf_no_lgt.aviation_flights_count}."
            ),
            "provenance": "MODEL",
        },
        {
            "id": "no_expedite",
            "title_ru": f"Вклад раннего предупреждения ({req.early_warning_days} сут vs 5 сут)",
            "counterfactual_label_ru": "Без раннего прогноза (реакция за 5 сут)",
            "cost_saving_mln_rub": round(cf_no_exp.total_cost_mln_rub - base_s.total_cost_mln_rub, 1),
            "avia_flights_saved": max(0, cf_no_exp.aviation_flights_count - base_s.aviation_flights_count),
            "avia_tons_saved": round(max(0.0, cf_no_exp.aviation_tons - base_s.aviation_tons), 1),
            "counterfactual_cost_mln_rub": cf_no_exp.total_cost_mln_rub,
            "explanation_ru": (
                f"Ускоренная отгрузка 1-й категории за {req.early_warning_days} сут экономит "
                f"{round(cf_no_exp.total_cost_mln_rub - base_s.total_cost_mln_rub, 1)} млн ₽ "
                f"и предотвращает {max(0, cf_no_exp.aviation_flights_count - base_s.aviation_flights_count)} рейсов Ан-26/Ми-8."
            ),
            "provenance": "MODEL",
        },
        {
            "id": "no_winter_deferral",
            "title_ru": "Вклад переноса 2-й кат. и резерва на зимник",
            "counterfactual_label_ru": "Если запретить перенос на автозимник",
            "cost_saving_mln_rub": win_avia_cost_saved,
            "avia_flights_saved": max(0, cf_no_win.aviation_flights_count - base_s.aviation_flights_count),
            "avia_tons_saved": win_avia_tons_saved,
            "counterfactual_cost_mln_rub": cf_no_win.total_cost_mln_rub,
            "explanation_ru": (
                f"Автозимник предотвращает +{max(0, cf_no_win.aviation_flights_count - base_s.aviation_flights_count)} "
                f"авиарейсов на 1-ю кат. (экономия {win_avia_cost_saved} млн ₽ на авиамосте) и "
                f"закрывает {win_undelivered_tons:,.0f} т грузов, которые иначе остаются недовезёнными."
            ).replace(",", " "),
            "provenance": "MODEL",
        },
        {
            "id": "no_storm",
            "title_ru": "Цена шторма и просадки уровня воды",
            "counterfactual_label_ru": "Сравнение с навигацией без шторма и доп. просадки",
            "cost_saving_mln_rub": round(base_s.total_cost_mln_rub - cf_no_storm.total_cost_mln_rub, 1),
            "avia_flights_saved": max(0, base_s.aviation_flights_count - cf_no_storm.aviation_flights_count),
            "avia_tons_saved": round(max(0.0, base_s.aviation_tons - cf_no_storm.aviation_tons), 1),
            "counterfactual_cost_mln_rub": cf_no_storm.total_cost_mln_rub,
            "explanation_ru": (
                f"Штормовой фактор и просадка −{req.water_drop_cm} см добавляют к плану "
                f"+{round(max(0.0, base_s.total_cost_mln_rub - cf_no_storm.total_cost_mln_rub), 1)} млн ₽ "
                f"и +{max(0, base_s.aviation_flights_count - cf_no_storm.aviation_flights_count)} авиарейсов."
            ),
            "provenance": "MODEL",
        },
    ]

    return {
        "region_id": region["region_id"],
        "scenario": req.scenario,
        "base_summary": to_dict(base_s),
        "fleet_metrics": to_dict(base_plan.fleet_metrics),
        "levers": levers,
        "provenance": "MODEL",
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "2.0.0", "regions_loaded": len(_load_regions())}


@app.get("/api/regions")
def list_regions(season: str = "all"):
    items = []
    for r in _load_regions().values():
        row = {
            k: r[k]
            for k in (
                "region_id",
                "name",
                "short_name",
                "year",
                "rivers",
                "center",
                "planned_tons",
                "delivered_fact_tons",
                "fact_completion_pct",
                "provenance",
            )
        }
        row["season_filter"] = season
        items.append(row)
    return items


@app.get("/api/regions/{region_id}/geo")
def get_region_geo(region_id: str):
    fname = "yakutia.geojson" if "yakutia" in region_id else "evenkia.geojson"
    p = GEO_DIR / fname
    if not p.exists():
        raise HTTPException(status_code=404, detail="GeoJSON не найден")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/regions/{region_id}/forecast")
def get_forecast(region_id: str, water_drop_cm: int = 0):
    return build_region_forecast(_get(region_id), water_drop_cm=water_drop_cm)


@app.post("/api/regions/{region_id}/reroute")
def post_reroute(region_id: str, req: RerouteRequest):
    region = _get(region_id)
    fc = build_region_forecast(region, water_drop_cm=req.water_drop_cm)
    return to_dict(solve_reroute(region, req, forecast=fc))


@app.post("/api/regions/{region_id}/counterfactuals")
def post_counterfactuals(region_id: str, req: RerouteRequest):
    return _compute_counterfactuals(_get(region_id), req)


@app.get("/api/regions/{region_id}/compare-2026")
def get_compare_2026(region_id: str):
    return compare_2026_retrospective(_get(region_id))


@app.get("/api/regions/{region_id}/export-contract")
def get_export_contract(region_id: str):
    region = _get(region_id)
    fc = build_region_forecast(region)
    pl = solve_reroute(region, RerouteRequest(scenario="baseline"), forecast=fc)
    return {
        "contract_version": "2.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "deployment_mode": "STANDALONE_SHADOW_MODE",
        "fgis_modification_required": False,
        "standards": ["OpenAPI 3.1", "JSON Schema 2020-12", "GeoJSON (RFC 7946)", "CSV UTF-8 BOM"],
        "security_boundaries": {
            "pdn_152fz_processed": False,
            "fgis_write_back": False,
            "fstec_17_required_for_pilot": False,
            "closed_government_data_required": False,
            "offline_capable": True,
        },
        "update_schedule": {
            "hydrometeo_ingest": "Ежедневно 06:00 UTC (Open-Meteo Flood + AllRivers)",
            "satellite_dzz_ingest": "Каждые 3–5 суток (Sentinel-2/SAR)",
            "reroute_trigger": "Пересчёт при disruption_probability >= 0.45",
        },
        "input_contract": {
            "required_fields": [
                "region_id",
                "nodes[].demand_cat1_tons",
                "nodes[].demand_cat2_tons",
                "fleet[].draft_loaded_cm",
                "fleet[].tariff_rub_per_ton",
            ],
            "closed_government_data_required": False,
        },
        "shadow_mode_roadmap": SHADOW_MODE_ROADMAP,
        "output_payload": {
            "region_id": region_id,
            "overall_risk_level": fc["overall_risk_level"],
            "overall_disruption_probability": fc["overall_disruption_probability"],
            "fleet_metrics": to_dict(pl.fleet_metrics),
            "recommended_summary": to_dict(pl.summary),
            "counterfactuals": [to_dict(c) for c in pl.counterfactuals],
            "recommended_actions_count": len(pl.actions),
            "recommended_actions": [to_dict(a) for a in pl.actions],
        },
    }


@app.get("/api/regions/{region_id}/export-csv")
def get_export_csv(
    region_id: str,
    scenario: str = "baseline",
    water_drop_cm: int = 0,
    early_warning_days: int = 14,
    allow_lighterage: bool = True,
    allow_winter_road: bool = True,
    storm_disruption: bool = True,
):
    region = _get(region_id)
    sc = "optimistic" if scenario == "optimistic" else "baseline"
    req = RerouteRequest(
        water_drop_cm=max(0, min(120, water_drop_cm)),
        early_warning_days=max(3, min(35, early_warning_days)),
        storm_disruption=storm_disruption,
        allow_lighterage=allow_lighterage,
        allow_winter_road=allow_winter_road,
        scenario=sc,
    )
    fc = build_region_forecast(region, water_drop_cm=req.water_drop_cm)
    pl = solve_reroute(region, req, forecast=fc, with_counterfactuals=False)
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(
        [
            "region_id",
            "node_name",
            "river",
            "measure_type",
            "cargo_category_411fz",
            "tons",
            "cost_mln_rub",
            "lead_time_days",
            "physical_depth_cm",
            "required_draft_cm",
            "provenance",
            "explanation_ru",
        ]
    )
    for a in pl.actions:
        writer.writerow(
            [
                region_id,
                a.node_name,
                a.river,
                a.measure_type,
                a.cargo_category,
                a.tons,
                a.cost_mln_rub,
                a.lead_time_days,
                a.physical_depth_cm,
                a.required_draft_cm,
                a.provenance,
                a.explanation_ru,
            ]
        )
    payload = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return Response(
        content=payload,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{region_id}_{sc}_plan.csv"'},
    )


@app.post("/api/validate-contract")
def validate_contract(payload: dict[str, Any]):
    checks: list[dict[str, Any]] = []

    def add_check(rule: str, passed: bool, detail: str) -> None:
        checks.append({"rule": rule, "passed": bool(passed), "detail": detail})

    add_check(
        "contract_version",
        isinstance(payload.get("contract_version"), str) and bool(payload["contract_version"].strip()),
        f"Версия контракта: {payload.get('contract_version')!r}",
    )
    add_check(
        "deployment_mode",
        payload.get("deployment_mode") == "STANDALONE_SHADOW_MODE",
        f"Режим: {payload.get('deployment_mode')!r} (ожидается STANDALONE_SHADOW_MODE)",
    )
    add_check(
        "fgis_isolation",
        payload.get("fgis_modification_required") is False,
        f"fgis_modification_required = {payload.get('fgis_modification_required')!r} (обязательно false)",
    )

    ic = payload.get("input_contract")
    add_check(
        "no_closed_gov_data",
        isinstance(ic, dict) and ic.get("closed_government_data_required") is False,
        "Закрытые ведомственные данные не требуются (closed_government_data_required = false)",
    )

    op = payload.get("output_payload")
    has_op = isinstance(op, dict)
    add_check(
        "output_payload_present",
        has_op and bool(op.get("region_id")),
        f"output_payload.region_id = {op.get('region_id')!r}" if has_op else "Отсутствует блок output_payload",
    )

    prob = op.get("overall_disruption_probability") if has_op else None
    add_check(
        "probability_bounds",
        isinstance(prob, (int, float)) and 0.0 <= float(prob) <= 1.0,
        f"overall_disruption_probability = {prob!r} (должно быть в [0, 1])",
    )

    summary = op.get("recommended_summary") if has_op else None
    cat1_pct = summary.get("cat1_completion_pct") if isinstance(summary, dict) else None
    add_check(
        "411fz_cat1_priority",
        isinstance(cat1_pct, (int, float)) and float(cat1_pct) >= 99.0,
        f"Исполнение 1-й категории 411-ФЗ: {cat1_pct}% (порог ≥ 99%)",
    )

    actions = op.get("recommended_actions") if has_op else None
    valid_actions = isinstance(actions, list) and len(actions) > 0
    bad_prov = []
    if isinstance(actions, list):
        for idx, act in enumerate(actions):
            prov = act.get("provenance") if isinstance(act, dict) else None
            if prov not in VALID_PROVENANCE:
                bad_prov.append(f"actions[{idx}].provenance={prov!r}")
    if isinstance(summary, dict) and summary.get("provenance") not in VALID_PROVENANCE:
        bad_prov.append(f"recommended_summary.provenance={summary.get('provenance')!r}")

    add_check(
        "actions_and_provenance",
        valid_actions and not bad_prov,
        (
            f"Проверено мер: {len(actions) if isinstance(actions, list) else 0}; все provenance в {sorted(VALID_PROVENANCE)}"
            if (valid_actions and not bad_prov)
            else f"Нарушения provenance/actions: {', '.join(bad_prov) or 'пустой список recommended_actions'}"
        ),
    )

    errors = [c["detail"] for c in checks if not c["passed"]]
    return {
        "valid": len(errors) == 0,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "checks": checks,
        "errors": errors,
    }


FRONTEND_STATIC_APP = FRONTEND_DIR / "static_app"

if FRONTEND_STATIC_APP.exists():
    if (FRONTEND_STATIC_APP / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_STATIC_APP / "assets")), name="assets")
    if (FRONTEND_STATIC_APP / "map").exists():
        app.mount("/map", StaticFiles(directory=str(FRONTEND_STATIC_APP / "map")), name="map")

    @app.get("/")
    def serve_index():
        return FileResponse(str(FRONTEND_STATIC_APP / "index.html"))
elif FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))
