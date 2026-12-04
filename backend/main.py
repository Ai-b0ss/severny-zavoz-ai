from __future__ import annotations
import csv, io, json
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

app = FastAPI(title="Северный завоз AI — Команда #3 «АйТам»", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _load_regions() -> dict[str, dict[str, Any]]:
    return {r["region_id"]: r for r in json.loads(DATA_PATH.read_text(encoding="utf-8"))["regions"]}


def _get(rid: str) -> dict[str, Any]:
    regs = _load_regions()
    if rid not in regs:
        raise HTTPException(status_code=404, detail=f"Регион '{rid}' не найден")
    return regs[rid]


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "2.0.0", "regions_loaded": len(_load_regions())}


@app.get("/api/regions")
def list_regions(season: str = "all"):
    items = []
    for r in _load_regions().values():
        row = {k: r[k] for k in ("region_id", "name", "short_name", "year", "rivers", "center", "planned_tons", "delivered_fact_tons", "fact_completion_pct", "provenance")}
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
        "update_schedule": {
            "hydrometeo_ingest": "Ежедневно 06:00 UTC (Open-Meteo Flood + AllRivers)",
            "satellite_dzz_ingest": "Каждые 3–5 суток (Sentinel-2/SAR)",
            "reroute_trigger": "Пересчёт при disruption_probability >= 0.45",
        },
        "input_contract": {
            "required_fields": ["region_id", "nodes[].demand_cat1_tons", "nodes[].demand_cat2_tons", "fleet[].draft_loaded_cm", "fleet[].tariff_rub_per_ton"],
            "closed_government_data_required": False,
        },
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
def get_export_csv(region_id: str):
    region = _get(region_id)
    fc = build_region_forecast(region)
    pl = solve_reroute(region, RerouteRequest(scenario="baseline"), forecast=fc, with_counterfactuals=False)
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(["region_id", "node_name", "river", "measure_type", "cargo_category_411fz", "tons", "cost_mln_rub", "lead_time_days", "physical_depth_cm", "required_draft_cm", "provenance", "explanation_ru"])
    for a in pl.actions:
        writer.writerow([region_id, a.node_name, a.river, a.measure_type, a.cargo_category, a.tons, a.cost_mln_rub, a.lead_time_days, a.physical_depth_cm, a.required_draft_cm, a.provenance, a.explanation_ru])
    payload = ("﻿" + buf.getvalue()).encode("utf-8")
    return Response(content=payload, media_type="text/csv; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="{region_id}_plan.csv"'})


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))
