"""Перенос опорной глубины участков из ``data/regions_2026.json`` в бандл ML v3 без переобучения.

Зачем (R2 #2): опорная глубина — свойство участка, а не узла. В бандле ``v3-7fa165a4`` prior кривой
участка брался из последнего узла, где участок встречается (``evenkia_bolshoy_porog``/``evenkia_tura_reach``
получили 195 см из Илимпийского узла вместо обоснованных 240 см маршрута на Туру), тогда как сезонный слой
Нижней Тунгуски уже был построен на 240 см.

Что меняется (всё линейно по ``h_ref``, поэтому пересчёт точный, а не приближённый):
  * ``ratings[seg].prior.h_ref_cm`` и верхний уровень кривой, если выбран prior (участок без бюллетеней);
  * ``depth_climatology[point]`` — синтетика ``h_ref·(Q/q_ref)^b`` масштабируется на new/old;
  * ``probability_model.normal_depth_by_point`` (при ``quantile_cdf`` не используется, но держим согласованным);
  * ``ml/artifacts/rating_curves.json`` и ``bundle_bytes`` в ``manifest.json``.
Модели расхода, конформные поправки и метрики от нормы участка не зависят.

Запуск: ``python -m ml.rebase_segment_normals`` (идемпотентно).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib

from ml.config import ARTIFACTS_DIR, DATA_DIR
from ml.rating import check_segment_normals_consistent

LOGGER = logging.getLogger(__name__)
BUNDLE_PATH = ARTIFACTS_DIR / "forecast_bundle_v3.joblib"


def segment_normals(regions: list[dict[str, Any]]) -> dict[str, float]:
    check_segment_normals_consistent(regions)
    return {
        str(route["segment_id"]): float(route["normal_depth_cm"])
        for region in regions
        for node in region["nodes"]
        for route in node["route"]
    }


def rebase_bundle(bundle: dict[str, Any], normals: dict[str, float]) -> list[str]:
    changed: list[str] = []
    for seg_id, rating in bundle["ratings"].items():
        new_h = normals.get(seg_id)
        prior = rating["prior"]
        old_h = float(prior["h_ref_cm"])
        if new_h is None or abs(new_h - old_h) < 1e-9:
            continue
        factor = new_h / old_h
        uses_prior = rating.get("available_from") is None and abs(float(rating["h_ref_cm"]) - old_h) < 1e-9
        prior["h_ref_cm"] = new_h
        if uses_prior:
            rating["h_ref_cm"] = new_h
        point_id = rating["point_id"]
        curves = (bundle.get("depth_climatology") or {}).get(point_id)
        if curves:
            for entry in curves.values():
                for tau in list(entry):
                    entry[tau] = float(entry[tau]) * factor
        by_point = (bundle.get("probability_model") or {}).get("normal_depth_by_point")
        if isinstance(by_point, dict) and point_id in by_point:
            by_point[point_id] = new_h
        changed.append(f"{seg_id}: {old_h:g} → {new_h:g} см (×{factor:.4f})")
    return changed


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    regions = json.loads((DATA_DIR / "regions_2026.json").read_text(encoding="utf-8"))["regions"]
    normals = segment_normals(regions)
    bundle = joblib.load(BUNDLE_PATH)
    changed = rebase_bundle(bundle, normals)
    if not changed:
        LOGGER.info("Бандл уже согласован с regions_2026.json")
        return
    for line in changed:
        LOGGER.info(line)
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    curves_path = ARTIFACTS_DIR / "rating_curves.json"
    curves = json.loads(curves_path.read_text(encoding="utf-8"))
    for seg_id, rating in bundle["ratings"].items():
        if seg_id in curves:
            curves[seg_id]["h_ref_cm"] = rating["h_ref_cm"]
            curves[seg_id]["prior"]["h_ref_cm"] = rating["prior"]["h_ref_cm"]
    curves_path.write_text(json.dumps(curves, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path = ARTIFACTS_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["bundle_bytes"] = BUNDLE_PATH.stat().st_size
    manifest["segment_normals_rebased"] = changed
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
