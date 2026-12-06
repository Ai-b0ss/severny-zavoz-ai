"""Оценка сервинга прогноза глубин `build_region_forecast` на бюллетенях РЕЧ-22 2026 года.

Запуск:
    .venv/bin/python -m ml.evaluate_serving
"""

from __future__ import annotations

import argparse
import math
import random
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ml.config import ARTIFACTS_DIR, DATA_DIR
from ml.forecast_model import _get_bulletin_censored, _get_bulletin_depths, build_region_forecast

REGIONS_PATH = DATA_DIR / "regions_2026.json"

QUANTILES: tuple[tuple[str, float], ...] = (
    ("p01", 0.01),
    ("p02", 0.02),
    ("p05", 0.05),
    ("p10", 0.10),
    ("p25", 0.25),
    ("p50", 0.50),
)

HORIZON_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("1-3", 1, 3),
    ("4-7", 4, 7),
    ("8-14", 8, 14),
)

STD_DRAFT_CM = 290.0
LGT_DRAFT_CM = 190.0


def _horizon_bucket(h: int) -> str:
    for label, lo, hi in HORIZON_BUCKETS:
        if lo <= h <= hi:
            return label
    return f"{h}"


def _pinball(y: float, q: float, tau: float) -> float:
    diff = y - q
    return tau * diff if diff >= 0.0 else (tau - 1.0) * diff


def _block_interval(records: list[dict[str, Any]], name: str, reps: int = 2000) -> tuple[float, float, int]:
    """90%-интервал доли фактов ниже квантиля: бутстрап по неделям даты замера.

    Прогнозы на 1–14 сут с одного дня и промахи соседних дней связаны, поэтому независимыми считаются недели.
    """
    by_week: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r in records:
        iso = date.fromisoformat(r["target_date"]).isocalendar()
        by_week[(iso[0], iso[1])].append(1 if r["fact_cm"] < r[name] else 0)
    weeks = list(by_week.values())
    rnd = random.Random(0)
    stats = []
    for _ in range(reps):
        sample = [weeks[rnd.randrange(len(weeks))] for _ in weeks]
        stats.append(sum(map(sum, sample)) / sum(map(len, sample)))
    stats.sort()
    return stats[int(0.05 * reps)], stats[int(0.95 * reps)], len(weeks)


def _summarize(all_records: list[dict[str, Any]]) -> dict[str, Any]:
    # Замеры «глубже N см» не входят в долю промахов: в такие дни промах при квантиле ниже N невозможен,
    # а при квантиле выше N неизвестен — оценка по ним смещена к нулю. Они показаны отдельно.
    records = [r for r in all_records if not r.get("censored")]
    n = len(records)
    if n == 0:
        return {"n": 0, "n_censored": len(all_records)}

    coverage: dict[str, float] = {}
    coverage_check: dict[str, dict[str, Any]] = {}
    pinball: dict[str, float] = {}
    for name, tau in QUANTILES:
        below = sum(1 for r in records if r["fact_cm"] < r[name])
        coverage[name] = round(below / n, 4)
        lo, hi, n_weeks = _block_interval(records, name)
        coverage_check[name] = {
            "ci90_low": round(lo, 4),
            "ci90_high": round(hi, 4),
            "n_weeks": n_weeks,
            "consistent": lo <= tau <= hi,
            "overstated": lo > tau,
        }
        pinball[name] = round(sum(_pinball(r["fact_cm"], r[name], tau) for r in records) / n, 3)

    mae_p50 = round(sum(abs(r["fact_cm"] - r["p50"]) for r in records) / n, 2)
    bias_p50 = round(sum(r["p50"] - r["fact_cm"] for r in records) / n, 2)
    mean_p05_margin = round(sum(r["fact_cm"] - r["p05"] for r in records) / n, 2)

    miss_std = sum(1 for r in records if r["fact_cm"] < STD_DRAFT_CM and r["p05"] >= STD_DRAFT_CM)
    low_std = sum(1 for r in records if r["fact_cm"] < STD_DRAFT_CM)
    miss_lgt = sum(1 for r in records if r["fact_cm"] < LGT_DRAFT_CM and r["p05"] >= LGT_DRAFT_CM)
    low_lgt = sum(1 for r in records if r["fact_cm"] < LGT_DRAFT_CM)

    return {
        "n": n,
        "n_censored": len(all_records) - n,
        "coverage": coverage,
        "coverage_check": coverage_check,
        "pinball_cm": pinball,
        "mae_p50_cm": mae_p50,
        "bias_p50_cm": bias_p50,
        "mean_fact_minus_p05_cm": mean_p05_margin,
        "dangerous_miss_290_count": miss_std,
        "dangerous_miss_290_rate": round(miss_std / n, 4),
        "dangerous_miss_290_cond_rate": round(miss_std / low_std, 4) if low_std else 0.0,
        "dangerous_miss_190_count": miss_lgt,
        "dangerous_miss_190_rate": round(miss_lgt / n, 4),
        "dangerous_miss_190_cond_rate": round(miss_lgt / low_lgt, 4) if low_lgt else 0.0,
    }


def evaluate_serving(
    region_id: str | None = None,
    start_date: str = "2026-06-01",
    end_date: str = "2026-10-10",
    *,
    apply_online_calibration: bool = True,
) -> dict[str, Any]:
    regions_data = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    regions_list = regions_data["regions"]
    regions = {r["region_id"]: r for r in regions_list}
    if region_id is None:
        region = next(
            (
                r
                for r in regions_list
                if any(seg.get("bulletin_section") for nd in r.get("nodes", []) for seg in nd.get("route", []))
            ),
            regions_list[0],
        )
        region_id = str(region["region_id"])
    else:
        region = regions[region_id]

    bulletins = _get_bulletin_depths()
    censored_lookup: dict[tuple[str, str], dict[date, float]] = {
        key: {d: val for d, val in series} for key, series in _get_bulletin_censored().items()
    }
    # Map (river, section) -> {date: depth_cm}
    bulletin_lookup: dict[tuple[str, str], dict[date, float]] = {
        key: {d: val for d, val in series}
        for key, series in bulletins.items()
    }

    # Map segment_id -> (bulletin_river, bulletin_section, river) from region config
    seg_meta: dict[str, tuple[str, str, str]] = {}
    for nd in region.get("nodes", []):
        for seg_cfg in nd.get("route", []):
            sid = str(seg_cfg.get("segment_id") or "")
            br = seg_cfg.get("bulletin_river")
            bs = seg_cfg.get("bulletin_section")
            if sid and br and bs:
                seg_meta[sid] = (str(br), str(bs), str(seg_cfg.get("river") or nd.get("river") or br))

    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    records: list[dict[str, Any]] = []

    cur = start
    while cur <= end:
        fc = build_region_forecast(
            region, water_drop_cm=0, as_of_date=cur.isoformat(), apply_online_calibration=apply_online_calibration,
        )
        seen_segments: set[str] = set()
        for node in fc.get("nodes", []):
            for seg in node.get("route", []):
                seg_id = str(seg.get("segment_id") or "")
                if not seg_id or seg_id in seen_segments:
                    continue
                seen_segments.add(seg_id)

                meta = seg_meta.get(seg_id)
                if meta is None:
                    continue
                b_river, b_section, river_name = meta
                sec_map = bulletin_lookup.get((b_river, b_section)) or {}
                cen_map = censored_lookup.get((b_river, b_section)) or {}
                if not sec_map and not cen_map:
                    continue

                anchor = seg.get("anchor") or {}
                anchor_method = str(anchor.get("method") or anchor.get("source") or "unknown")
                for day in seg.get("days", []):
                    h = int(day["h"])
                    if h < 1 or h > 14:
                        continue
                    target = cur + timedelta(days=h)
                    fact = sec_map.get(target)
                    censored = False
                    if fact is None:
                        fact = cen_map.get(target)
                        censored = fact is not None
                    if fact is None:
                        continue
                    records.append(
                        {
                            "issue_date": cur.isoformat(),
                            "target_date": target.isoformat(),
                            "month": target.strftime("%Y-%m"),
                            "issue_month": cur.strftime("%Y-%m"),
                            "segment_id": seg_id,
                            "river": river_name,
                            "h": h,
                            "bucket": _horizon_bucket(h),
                            "anchor_method": anchor_method,
                            "fact_cm": float(fact),
                            "censored": censored,
                            "calibration": str(day.get("quantile_calibration", "none")),
                            "p01": float(day["depth_p01_cm"]),
                            "p02": float(day["depth_p02_cm"]),
                            "p05": float(day["depth_p05_cm"]),
                            "p10": float(day["depth_p10_cm"]),
                            "p25": float(day["depth_p25_cm"]),
                            "p50": float(day["depth_p50_cm"]),
                        }
                    )
        cur += timedelta(days=1)

    def _group(recs: list[dict[str, Any]], key: str) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            grouped[str(r[key])].append(r)
        return {k: _summarize(grouped[k]) for k in sorted(grouped)}

    aug_sep = [r for r in records if r["month"] in ("2026-08", "2026-09")]

    return {
        "region_id": region_id,
        "start_date": start_date,
        "end_date": end_date,
        "online_calibration_enabled": apply_online_calibration,
        "overall": _summarize(records),
        "aug_sep": _summarize(aug_sep),
        "by_segment": _group(records, "segment_id"),
        "aug_sep_by_segment": _group(aug_sep, "segment_id"),
        "by_horizon_bucket": _group(records, "bucket"),
        "aug_sep_by_horizon_bucket": _group(aug_sep, "bucket"),
        "by_month": _group(records, "month"),
        "by_anchor_method": _group(records, "anchor_method"),
        "by_calibration": _group(records, "calibration"),
        "calibrated_aug_sep": _summarize([r for r in aug_sep if r["calibration"] != "none"]),
        "calibrated_by_segment": _group([r for r in records if r["calibration"] != "none"], "segment_id"),
    }


def _print_summary(report: dict[str, Any]) -> None:
    for title, block in (("OVERALL (Jun-Oct)", report["overall"]), ("AUG-SEP 2026", report["aug_sep"])):
        if not block.get("n"):
            continue
        cov = block["coverage"]
        print(
            f"[{title}] n={block['n']} | cov p01={cov['p01']:.3f} p02={cov['p02']:.3f} "
            f"p05={cov['p05']:.3f} p10={cov['p10']:.3f} p25={cov['p25']:.3f} p50={cov['p50']:.3f} | "
            f"MAE={block['mae_p50_cm']:.1f}cm bias={block['bias_p50_cm']:+.1f}cm | "
            f"miss290={block['dangerous_miss_290_count']} ({block['dangerous_miss_290_rate']:.3f}) "
            f"miss190={block['dangerous_miss_190_count']} ({block['dangerous_miss_190_rate']:.3f}) | "
            f"pinball_p05={block['pinball_cm']['p05']:.2f}"
        )
    print("\n--- AUG-SEP by segment ---")
    for seg, blk in report["aug_sep_by_segment"].items():
        cov = blk["coverage"]
        chk = blk["coverage_check"]
        flag = "ok" if chk["p05"]["consistent"] and chk["p10"]["consistent"] else "OUT"
        print(
            f"  {seg:34s} n={blk['n']:4d} weeks={chk['p10']['n_weeks']:2d} {flag:3s} p05={cov['p05']:.3f} "
            f"[{chk['p05']['ci90_low']:.3f};{chk['p05']['ci90_high']:.3f}] p10={cov['p10']:.3f} "
            f"[{chk['p10']['ci90_low']:.3f};{chk['p10']['ci90_high']:.3f}] "
            f"MAE={blk['mae_p50_cm']:5.1f} miss290={blk['dangerous_miss_290_count']:3d} "
            f"miss190={blk['dangerous_miss_190_count']:2d} pin05={blk['pinball_cm']['p05']:5.2f}"
        )
    print("\n--- AUG-SEP by horizon bucket ---")
    for bkt, blk in report["aug_sep_by_horizon_bucket"].items():
        cov = blk["coverage"]
        print(
            f"  h={bkt:5s} n={blk['n']:4d} p05={cov['p05']:.3f} p10={cov['p10']:.3f} "
            f"MAE={blk['mae_p50_cm']:5.1f} miss290={blk['dangerous_miss_290_count']:3d} "
            f"pin05={blk['pinball_cm']['p05']:5.2f}"
        )
    print("\n--- OVERALL by anchor method ---")
    for m, blk in report["by_anchor_method"].items():
        cov = blk["coverage"]
        print(
            f"  {m:34s} n={blk['n']:4d} p05={cov['p05']:.3f} p10={cov['p10']:.3f} "
            f"MAE={blk['mae_p50_cm']:5.1f} bias={blk['bias_p50_cm']:+5.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate real serving forecasts against 2026 bulletins.")
    parser.add_argument("--region", default=None)
    parser.add_argument("--start", default="2026-06-01")
    parser.add_argument("--end", default="2026-10-10")
    parser.add_argument("--out", default=str(ARTIFACTS_DIR / "serving_eval_2026.json"))
    parser.add_argument("--without-online-calibration", action="store_true", help="Отключить онлайн-поправку в контрольном прогоне.")
    args = parser.parse_args()

    if args.without_online_calibration and Path(args.out) == ARTIFACTS_DIR / "serving_eval_2026.json":
        parser.error("Для контрольного прогона укажите отдельный путь --out.")
    report = evaluate_serving(
        args.region, args.start, args.end, apply_online_calibration=not args.without_online_calibration,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _print_summary(report)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
