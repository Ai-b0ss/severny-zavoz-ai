from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.forecast_model import build_region_forecast
from solver.models import RerouteRequest, to_dict
from solver.optimizer import compare_2026_retrospective, compute_counterfactuals

SCRUBBER_START_DATE = date(2026, 6, 1)
SCRUBBER_END_DATE = date(2026, 10, 15)
SCRUBBER_MAX_BYTES = 3 * 1024 * 1024


def _load_regions() -> dict[str, dict]:
    raw = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
    return {r["region_id"]: r for r in raw["regions"]}


def _atomic_write_utf8_lf(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp.write(payload)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def build_precomputed_snapshot() -> dict:
    snap: dict = {}
    for rid, region in _load_regions().items():
        fc = build_region_forecast(region, water_drop_cm=0)
        cmp = compare_2026_retrospective(region)
        default_cf = to_dict(
            compute_counterfactuals(
                region,
                RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline"),
                forecast=fc,
            )
        )
        snap[rid] = {
            "forecast": fc,
            "compare_2026": cmp,
            "default_counterfactuals": default_cf,
        }
    return snap


def build_scrubber_snapshot(
    start_date: date = SCRUBBER_START_DATE,
    end_date: date = SCRUBBER_END_DATE,
) -> dict:
    """Строит компактный скраббер прогнозов на 01.06–15.10.2026 без route (< 3 МБ)."""
    regions_out: dict[str, dict] = {}
    for rid, region in _load_regions().items():
        date_rows: list[dict] = []
        model_version: str | None = None
        cur = start_date
        while cur <= end_date:
            iso = cur.isoformat()
            fc = build_region_forecast(region, water_drop_cm=0, as_of_date=iso)
            if model_version is None:
                model_version = fc.get("model_version")
            nodes_compact: dict[str, dict] = {}
            for nd in fc["nodes"]:
                compact_days = [
                    {
                        "date": d["date"],
                        "h": d["h"],
                        "depth_p50_cm": d["depth_p50_cm"],
                        "depth_p10_cm": d["depth_p10_cm"],
                        "depth_p05_cm": d["depth_p05_cm"],
                        "depth_p02_cm": d["depth_p02_cm"],
                        "depth_p01_cm": d["depth_p01_cm"],
                        "p_below_std_draft": round(float(d["p_below_std_draft"]), 3),
                        "p_below_lgt_draft": round(float(d["p_below_lgt_draft"]), 3),
                    }
                    for d in nd["days"]
                ]
                compact_decades = [
                    {
                        "start": dec["start"],
                        "end": dec["end"],
                        "h_from": dec["h_from"],
                        "h_to": dec["h_to"],
                        "min_depth_p50_cm": dec["min_depth_p50_cm"],
                        "min_depth_p10_cm": dec["min_depth_p10_cm"],
                        "min_depth_p05_cm": dec["min_depth_p05_cm"],
                        "p_below_std_draft": round(float(dec["p_below_std_draft"]), 3),
                        "p_below_lgt_draft": round(float(dec["p_below_lgt_draft"]), 3),
                        "source": dec["source"],
                    }
                    for dec in nd["decades"]
                ]
                nodes_compact[str(nd["node_id"])] = {
                    "disruption_probability": round(float(nd["disruption_probability"]), 3),
                    "navigable_window_days": nd["navigable_window_days"],
                    "forecast_min_depth_cm": nd["forecast_min_depth_cm"],
                    "depth_provenance": nd.get("depth_provenance"),
                    "days": compact_days,
                    "decades": compact_decades,
                }
            date_rows.append(
                {
                    "as_of_date": iso,
                    "overall_disruption_probability": fc["overall_disruption_probability"],
                    "overall_risk_level": fc["overall_risk_level"],
                    "freeze_up_forecast": fc.get("freeze_up_forecast"),
                    "nodes": nodes_compact,
                }
            )
            cur += timedelta(days=1)
        regions_out[rid] = {
            "region_id": rid,
            "date_from": start_date.isoformat(),
            "date_to": end_date.isoformat(),
            "model_version": model_version,
            "dates": date_rows,
            "provenance": "MODEL",
        }
    return {
        "schema_version": "3.0",
        "date_from": start_date.isoformat(),
        "date_to": end_date.isoformat(),
        "regions": regions_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Precompute offline forecast, scrubber & solver snapshots.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that data/precomputed_2026.json & data/forecast_scrubber_2026.json match current output.",
    )
    parser.add_argument(
        "--skip-openapi",
        action="store_true",
        help="Skip writing docs/api/openapi.json.",
    )
    args = parser.parse_args(argv)

    precomp_path = ROOT / "data" / "precomputed_2026.json"
    scrubber_path = ROOT / "data" / "forecast_scrubber_2026.json"

    precomp_text = json.dumps(build_precomputed_snapshot(), ensure_ascii=False, indent=2) + "\n"
    scrubber_text = json.dumps(
        build_scrubber_snapshot(), ensure_ascii=False, separators=(",", ":")
    ) + "\n"
    scrubber_bytes = len(scrubber_text.encode("utf-8"))
    if scrubber_bytes >= SCRUBBER_MAX_BYTES:
        print(
            f"[FAIL] forecast_scrubber_2026.json size {scrubber_bytes} bytes >= {SCRUBBER_MAX_BYTES}",
            file=sys.stderr,
        )
        return 1

    if args.check:
        if not precomp_path.exists():
            print(f"[FAIL] Missing {precomp_path}", file=sys.stderr)
            return 1
        if not scrubber_path.exists():
            print(f"[FAIL] Missing {scrubber_path}", file=sys.stderr)
            return 1
        existing_pre = precomp_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing_pre != precomp_text:
            print("[FAIL] data/precomputed_2026.json is out of date. Run python scripts/precompute.py.", file=sys.stderr)
            return 1
        existing_scr = scrubber_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing_scr != scrubber_text:
            print("[FAIL] data/forecast_scrubber_2026.json is out of date. Run python scripts/precompute.py.", file=sys.stderr)
            return 1
        print(
            f"[OK] data/precomputed_2026.json & data/forecast_scrubber_2026.json "
            f"({scrubber_bytes / (1024 * 1024):.2f} MB) are up to date."
        )
        return 0

    _atomic_write_utf8_lf(precomp_path, precomp_text)
    _atomic_write_utf8_lf(scrubber_path, scrubber_text)

    if not args.skip_openapi:
        from backend.main import app

        api_path = ROOT / "docs" / "api" / "openapi.json"
        api_text = json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n"
        _atomic_write_utf8_lf(api_path, api_text)
        print(
            f"[OK] data/precomputed_2026.json, data/forecast_scrubber_2026.json "
            f"({scrubber_bytes / (1024 * 1024):.2f} MB) & docs/api/openapi.json"
        )
    else:
        print(
            f"[OK] data/precomputed_2026.json & data/forecast_scrubber_2026.json "
            f"({scrubber_bytes / (1024 * 1024):.2f} MB)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
