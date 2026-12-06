from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.forecast_model import build_region_forecast
from solver import rolling as _rolling
from solver.models import RerouteRequest, to_dict
from solver.optimizer import compare_2026_retrospective, compute_counterfactuals
from solver.rolling import cached_region_forecast

SCRUBBER_START_DATE = date(2026, 6, 1)
SCRUBBER_END_DATE = date(2026, 10, 15)
SCRUBBER_MAX_BYTES = 3 * 1024 * 1024


def _load_regions() -> dict[str, dict]:
    raw = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
    return {r["region_id"]: r for r in raw["regions"]}


def _forecast_chunk_worker(args: tuple[dict, list[str]]) -> list[tuple[str, dict]]:
    region, dates_iso = args
    return [(iso, build_region_forecast(region, water_drop_cm=0, as_of_date=iso)) for iso in dates_iso]


def _select_warm_workers(work_item_count: int) -> int:
    """Choose worker pool size safely: cap <= 4 on Windows to avoid spawn MemoryError."""
    if work_item_count <= 1:
        return max(1, work_item_count)
    env_override = os.environ.get("PRECOMPUTE_WORKERS", "").strip()
    if env_override:
        try:
            return max(1, min(work_item_count, int(env_override)))
        except ValueError:
            pass
    platform_cap = 4 if (os.name == "nt" or sys.platform == "win32") else 12
    cpu_bound = min(platform_cap, os.cpu_count() or 2)
    return min(work_item_count, max(1, cpu_bound))


def _warm_all_forecasts_parallel(
    regions: dict[str, dict],
    start_date: date = SCRUBBER_START_DATE,
    end_date: date = SCRUBBER_END_DATE,
) -> None:
    """Pre-warm ``solver.rolling._ROLLING_FORECAST_CACHE`` across independent processes."""
    work_items: list[tuple[dict, list[str]]] = []
    region_meta: dict[str, tuple[str, tuple]] = {}
    for rid, region in regions.items():
        sigs = _rolling._forecast_input_signatures(region)
        hist = region.get("historical_2026") or {}
        nav_start = date.fromisoformat(str(hist.get("navigation_start_date", start_date.isoformat())))
        freeze = date.fromisoformat(str(hist.get("freeze_up_date", end_date.isoformat())))
        d_lo = min(start_date, nav_start)
        d_hi = max(end_date, freeze)
        rkey = _rolling._forecast_region_key(region)
        region_meta[rid] = (rkey, sigs)
        dates = [
            (d_lo + timedelta(days=i)).isoformat()
            for i in range((d_hi - d_lo).days + 1)
            if (rkey, (d_lo + timedelta(days=i)).isoformat(), sigs) not in _rolling._ROLLING_FORECAST_CACHE
        ]
        if not dates:
            continue
        n_chunks = 8 if len(dates) >= 90 else 2
        step = (len(dates) + n_chunks - 1) // n_chunks
        for i in range(0, len(dates), step):
            work_items.append((region, dates[i : i + step]))
    if not work_items:
        return
    workers = _select_warm_workers(len(work_items))
    if workers <= 1:
        for item in work_items:
            region, _ = item
            rkey, sigs = region_meta[region["region_id"]]
            results = _forecast_chunk_worker(item)
            with _rolling._ROLLING_LOCK:
                for iso, fc in results:
                    _rolling._ROLLING_FORECAST_CACHE[(rkey, iso, sigs)] = fc
        return
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for (region, _), results in zip(work_items, pool.map(_forecast_chunk_worker, work_items)):
                rkey, sigs = region_meta[region["region_id"]]
                with _rolling._ROLLING_LOCK:
                    for iso, fc in results:
                        _rolling._ROLLING_FORECAST_CACHE[(rkey, iso, sigs)] = fc
    except (MemoryError, OSError, PermissionError, BrokenProcessPool):
        for region, dates_iso in work_items:
            rkey, sigs = region_meta[region["region_id"]]
            missing = [
                iso
                for iso in dates_iso
                if (rkey, iso, sigs) not in _rolling._ROLLING_FORECAST_CACHE
            ]
            if not missing:
                continue
            results = _forecast_chunk_worker((region, missing))
            with _rolling._ROLLING_LOCK:
                for iso, fc in results:
                    _rolling._ROLLING_FORECAST_CACHE[(rkey, iso, sigs)] = fc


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
        all_dates = [
            (start_date + timedelta(days=offset)).isoformat()
            for offset in range((end_date - start_date).days + 1)
        ]
        for iso in all_dates:
            fc = cached_region_forecast(region, iso)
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
                nodes_compact[str(nd["node_id"])] = {
                    "disruption_probability": round(float(nd["disruption_probability"]), 3),
                    "navigable_window_days": nd["navigable_window_days"],
                    "forecast_min_depth_cm": nd["forecast_min_depth_cm"],
                    "depth_provenance": nd.get("depth_provenance"),
                    "days": compact_days,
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

    _warm_all_forecasts_parallel(_load_regions())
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
        from backend.main import app, canonicalize_openapi_spec

        api_path = ROOT / "docs" / "api" / "openapi.json"
        app.openapi_schema = None
        api_text = json.dumps(canonicalize_openapi_spec(app.openapi()), ensure_ascii=False, indent=2) + "\n"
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
