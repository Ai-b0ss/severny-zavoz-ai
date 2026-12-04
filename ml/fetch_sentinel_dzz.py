"""Fetch real 2026 Sentinel-2 L2A & Sentinel-1 RTC satellite crops via Planetary Computer STAC.

Outputs presentation-ready PNGs + CSV water-width measurements to docs/assets/dzz/.
Zero synthetic imagery: every pixel comes directly from official ESA Copernicus Sentinel scenes.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import planetary_computer
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "assets" / "dzz"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

# Selected 2026 low-cloud Sentinel-2 L2A & Sentinel-1 RTC scenes (verified via STAC)
TURA_CENTER = (64.2833, 100.2167)  # Нижняя Тунгуска у п. Тура
TURA_HALF_M = 3000.0  # 6 km x 6 km window

YANA_CENTER = (71.4406, 136.1469)  # Бар р. Яна / Нижнеянск
YANA_HALF_M = 5000.0  # 10 km x 10 km window

TURA_S2_SCENES = [
    ("2026-06-03", "S2C_MSIL2A_20260603T045701_R119_T47WNM_20260603T080411", "Июнь — весенний паводок"),
    ("2026-06-11", "S2B_MSIL2A_20260611T050649_R019_T47WNM_20260611T071239", "Июнь — высокая вода"),
    ("2026-07-28", "S2B_MSIL2A_20260728T045659_R119_T47WNM_20260728T104624", "Конец июля — спад"),
    ("2026-08-04", "S2B_MSIL2A_20260804T044659_R076_T47WNM_20260804T083355", "Август — мелководье"),
    ("2026-08-25", "S2C_MSIL2A_20260825T050651_R019_T47WNM_20260825T080915", "Конец августа — спад"),
]

TURA_S1_SCENE = ("2026-08-14", "S1C_IW_GRDH_1SDV_20260814T234403_20260814T234428_008998_011DC1_rtc")

YANA_S2_SCENES = [
    ("2026-07-23", "S2C_MSIL2A_20260723T031541_R118_T53WNV_20260723T064222", "До шторма (июль, ясно)"),
    ("2026-08-01", "S2B_MSIL2A_20260801T025529_R032_T53WNV_20260801T050354", "До шторма 28–29.08"),
    ("2026-09-10", "S2B_MSIL2A_20260910T025519_R032_T53WNV_20260910T050746", "После шторма 28–29.08"),
]

YANA_S1_SCENES = [
    ("2026-08-16", "S1C_IW_GRDH_1SDV_20260816T214640_20260816T214709_009026_011EB1_rtc", "До шторма (SAR)"),
    ("2026-09-09", "S1C_IW_GRDH_1SDV_20260909T214641_20260909T214710_009376_012A67_rtc", "После шторма (SAR)"),
]


def fetch_stac_item(collection: str, item_id: str) -> dict[str, Any]:
    url = f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/{collection}/items/{item_id}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    item = resp.json()
    planetary_computer.sign_inplace(item)
    return item


def read_cropped_band(
    href: str,
    lat: float,
    lon: float,
    half_m: float,
    target_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, float]:
    """Read a square crop of size 2*half_m around (lat, lon) in the raster's native UTM CRS."""
    with rasterio.open(href) as src:
        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        cx, cy = transformer.transform(lon, lat)
        win = from_bounds(cx - half_m, cy - half_m, cx + half_m, cy + half_m, src.transform)
        if target_shape is not None:
            arr = src.read(
                1,
                window=win,
                out_shape=target_shape,
                resampling=Resampling.bilinear,
                boundless=True,
                fill_value=0,
            )
        else:
            arr = src.read(1, window=win, boundless=True, fill_value=0)
        pixel_size_m = abs(float(src.transform.a))
        return arr.astype(np.float32), pixel_size_m


def normalize_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    rgb = np.stack([r, g, b], axis=-1)
    # Sentinel-2 L2A PB 04.00+ reflectance scaled by 10000 (sometimes with +1000 offset)
    valid = rgb[rgb > 0]
    if valid.size == 0:
        return np.zeros_like(rgb)
    p2, p98 = np.percentile(valid, [2, 98.5])
    if p98 <= p2:
        return np.clip(rgb / 3000.0, 0.0, 1.0)
    norm = np.clip((rgb - p2) / (p98 - p2), 0.0, 1.0)
    # Mild gamma boost for crisp river/sandbar contrast
    return np.power(norm, 0.85)


def measure_channel_width_m(water_mask: np.ndarray, pixel_size_m: float) -> tuple[int, float]:
    """Estimate water pixel count and representative main-channel cross-section width in meters."""
    water_pixels = int(np.sum(water_mask))
    if water_pixels == 0:
        return 0, 0.0

    # Measure longest contiguous water run along each row and each column;
    # the narrower orientation (perpendicular to river axis) gives clean cross-section width.
    def _median_run(mask_2d: np.ndarray) -> float:
        runs: list[int] = []
        for row in mask_2d:
            if not np.any(row):
                continue
            padded = np.concatenate(([0], row.astype(np.int8), [0]))
            diffs = np.diff(padded)
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            lengths = ends - starts
            if lengths.size > 0:
                longest = int(np.max(lengths))
                if longest >= 4:  # ignore tiny 1-3 px ponds
                    runs.append(longest)
        return float(np.median(runs)) if runs else 0.0

    med_h = _median_run(water_mask)
    med_v = _median_run(water_mask.T)
    candidates = [x for x in (med_h, med_v) if x > 0]
    width_px = min(candidates) if candidates else 0.0
    return water_pixels, round(width_px * pixel_size_m, 1)


def process_s2_scene(
    station: str,
    date_str: str,
    item_id: str,
    label_ru: str,
    lat: float,
    lon: float,
    half_m: float,
) -> dict[str, Any]:
    print(f"  Fetching S2 {station} {date_str} ({item_id})...")
    item = fetch_stac_item("sentinel-2-l2a", item_id)
    cloud_pct = float(item.get("properties", {}).get("eo:cloud_cover", -1.0))

    b04, px_m = read_cropped_band(item["assets"]["B04"]["href"], lat, lon, half_m)
    shape = b04.shape
    b03, _ = read_cropped_band(item["assets"]["B03"]["href"], lat, lon, half_m, target_shape=shape)
    b02, _ = read_cropped_band(item["assets"]["B02"]["href"], lat, lon, half_m, target_shape=shape)
    b11, _ = read_cropped_band(item["assets"]["B11"]["href"], lat, lon, half_m, target_shape=shape)
    scl, _ = read_cropped_band(item["assets"]["SCL"]["href"], lat, lon, half_m, target_shape=shape)

    # SCL classes 8, 9, 10 = cloud medium/high/cirrus
    cloud_mask = np.isin(np.round(scl).astype(int), [8, 9, 10])
    crop_cloud_pct = round(float(np.mean(cloud_mask) * 100.0), 1)

    # Sentinel-2 L2A PB04+ has +1000 BOA_ADD_OFFSET; compute true surface reflectance
    def _to_refl(b: np.ndarray) -> np.ndarray:
        return np.clip((b - 1000.0) / 10000.0, 0.0, 1.0)

    g_r = _to_refl(b03)
    swir_r = _to_refl(b11)
    # MNDWI (Xu 2006) = (Green - SWIR1) / (Green + SWIR1): robust to turbid/silty Arctic river water
    mndwi = (g_r - swir_r) / (g_r + swir_r + 1e-5)

    water_mask = (mndwi > 0.15) & (~cloud_mask) & (b03 > 0)
    water_pixels, width_m = measure_channel_width_m(water_mask, px_m)
    rgb = normalize_rgb(b04, b03, b02)

    print(
        f"    -> crop_cloud={crop_cloud_pct}% | water_pixels={water_pixels} | "
        f"width_m={width_m} m | px={px_m}m (MNDWI)"
    )
    return {
        "station": station,
        "date": date_str,
        "satellite": "Sentinel-2 L2A",
        "scene_id": item_id,
        "label_ru": label_ru,
        "scene_cloud_pct": round(cloud_pct, 1),
        "crop_cloud_pct": crop_cloud_pct,
        "water_pixels": water_pixels,
        "water_area_km2": round((water_pixels * px_m * px_m) / 1_000_000.0, 3),
        "width_m": width_m,
        "pixel_size_m": px_m,
        "half_m": half_m,
        "lat": lat,
        "lon": lon,
        "rgb": rgb,
        "ndwi": mndwi,
        "water_mask": water_mask,
    }


def process_s1_scene(
    station: str,
    date_str: str,
    item_id: str,
    label_ru: str,
    lat: float,
    lon: float,
    half_m: float,
) -> dict[str, Any]:
    print(f"  Fetching S1 SAR {station} {date_str} ({item_id})...")
    item = fetch_stac_item("sentinel-1-rtc", item_id)
    vv, px_m = read_cropped_band(item["assets"]["vv"]["href"], lat, lon, half_m)
    vv_db = 10.0 * np.log10(np.clip(vv, 1e-5, None))
    # Smooth water has very low backscatter (typically < -15 to -18 dB)
    water_mask = (vv > 1e-5) & (vv_db < -16.5)
    water_pixels, width_m = measure_channel_width_m(water_mask, px_m)
    print(f"    -> SAR water_pixels={water_pixels} | width_m={width_m} m | px={px_m}m")
    return {
        "station": station,
        "date": date_str,
        "satellite": "Sentinel-1 SAR RTC (VV)",
        "scene_id": item_id,
        "label_ru": label_ru,
        "scene_cloud_pct": 0.0,
        "crop_cloud_pct": 0.0,
        "water_pixels": water_pixels,
        "water_area_km2": round((water_pixels * px_m * px_m) / 1_000_000.0, 3),
        "width_m": width_m,
        "pixel_size_m": px_m,
        "half_m": half_m,
        "lat": lat,
        "lon": lon,
        "vv_db": vv_db,
        "water_mask": water_mask,
    }


def _add_scalebar(ax: plt.Axes, width_px: int, px_m: float, bar_km: float = 1.0) -> None:
    bar_px = (bar_km * 1000.0) / px_m
    x0 = width_px * 0.06
    y0 = width_px * 0.92
    ax.plot([x0, x0 + bar_px], [y0, y0], color="white", linewidth=3.5, solid_capstyle="butt")
    ax.plot([x0, x0 + bar_px], [y0, y0], color="#0f172a", linewidth=1.2, solid_capstyle="butt")
    ax.text(
        x0 + bar_px / 2,
        y0 - width_px * 0.03,
        f"{bar_km:g} км",
        color="white",
        fontsize=9,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", alpha=0.72, edgecolor="none"),
    )


def save_s2_panel(res: dict[str, Any], out_path: Path, title_ru: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    h, w, _ = res["rgb"].shape
    axes[0].imshow(res["rgb"])
    axes[0].set_title(f"True Color (RGB, 10 м) · {res['date']}", fontsize=11, fontweight="bold", color="#0f172a")
    axes[0].axis("off")
    _add_scalebar(axes[0], w, res["pixel_size_m"], bar_km=1.0 if res["half_m"] <= 3500 else 2.0)

    im = axes[1].imshow(res["ndwi"], cmap="RdYlBu", vmin=-0.55, vmax=0.75)
    axes[1].set_title(
        f"Индекс воды MNDWI (B03/B11) · ширина ≈ {res['width_m']:.0f} м",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
    )
    axes[1].axis("off")
    _add_scalebar(axes[1], w, res["pixel_size_m"], bar_km=1.0 if res["half_m"] <= 3500 else 2.0)

    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    cbar.set_label("MNDWI (> 0.15 — открытая вода)", fontsize=8.5, color="#334155")

    fig.suptitle(title_ru, fontsize=13, fontweight="bold", color="#0f172a", y=0.98)
    fig.text(
        0.5,
        0.015,
        f"ESA Copernicus {res['satellite']} | Scene ID: {res['scene_id']} | "
        f"WGS84: {res['lat']:.4f}, {res['lon']:.4f} | Облачность: {res['crop_cloud_pct']}% | "
        f"Вода: {res['water_pixels']:,} пикс. ({res['water_area_km2']:.2f} км²)".replace(",", " "),
        ha="center",
        fontsize=8,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=160, facecolor="#ffffff")
    plt.close(fig)


def save_s1_panel(res: dict[str, Any], out_path: Path, title_ru: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 6.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    h, w = res["vv_db"].shape
    im = ax.imshow(res["vv_db"], cmap="gray", vmin=-24, vmax=-5)
    ax.set_title(
        f"{title_ru}\n{res['date']} · Всепогодный радар (сквозь облака) · русло ≈ {res['width_m']:.0f} м",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
    )
    ax.axis("off")
    _add_scalebar(ax, w, res["pixel_size_m"], bar_km=1.0 if res["half_m"] <= 3500 else 2.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Обратное рассеяние VV, дБ (тёмное = вода)", fontsize=8.5, color="#334155")
    fig.text(
        0.5,
        0.015,
        f"ESA Copernicus {res['satellite']} | WGS84: {res['lat']:.4f}, {res['lon']:.4f}\n"
        f"Scene ID: {res['scene_id']} | Облачность: не влияет (радиолокация C-band)",
        ha="center",
        fontsize=6.8,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.055, 1, 0.98])
    fig.savefig(out_path, dpi=160, facecolor="#ffffff")
    plt.close(fig)


def save_comparison_card(
    res_before: dict[str, Any],
    res_after: dict[str, Any],
    out_path: Path,
    title_ru: str,
    subtitle_before: str,
    subtitle_after: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    bar_km = 1.0 if res_before["half_m"] <= 3500 else 2.0

    for col, (res, sub) in enumerate([(res_before, subtitle_before), (res_after, subtitle_after)]):
        h, w, _ = res["rgb"].shape
        axes[0, col].imshow(res["rgb"])
        axes[0, col].set_title(f"{sub}\nTrue Color · {res['date']} (облачность {res['crop_cloud_pct']}%)", fontsize=10.5, fontweight="bold", color="#0f172a")
        axes[0, col].axis("off")
        _add_scalebar(axes[0, col], w, res["pixel_size_m"], bar_km=bar_km)

        axes[1, col].imshow(res["ndwi"], cmap="RdYlBu", vmin=-0.55, vmax=0.75)
        axes[1, col].set_title(
            f"MNDWI · вода: {res['water_area_km2']:.2f} км² ({res['water_pixels']:,} пикс.) · ширина ≈ {res['width_m']:.0f} м".replace(",", " "),
            fontsize=9.8,
            fontweight="bold",
            color="#1e3a8a" if col == 0 else "#b91c1c",
        )
        axes[1, col].axis("off")
        _add_scalebar(axes[1, col], w, res["pixel_size_m"], bar_km=bar_km)

    area_diff_pct = (
        (res_after["water_area_km2"] - res_before["water_area_km2"])
        / max(res_before["water_area_km2"], 1e-6)
        * 100.0
    )
    width_diff_pct = (
        (res_after["width_m"] - res_before["width_m"])
        / max(res_before["width_m"], 1e-6)
        * 100.0
    )
    fig.suptitle(
        f"{title_ru}\nИзменение водного зеркала: {area_diff_pct:+.1f}% | Изменение ширины русла: {width_diff_pct:+.1f}%",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        f"Слева: {res_before['scene_id']}  |  Справа: {res_after['scene_id']}  |  Источник: ESA Copernicus Sentinel-2 L2A",
        ha="center",
        fontsize=7.8,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.935])
    fig.savefig(out_path, dpi=160, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    print("=== Point 1: Nizhnyaya Tunguska (Tura) ===")
    tura_results: list[dict[str, Any]] = []
    for dt, sid, lbl in TURA_S2_SCENES:
        r = process_s2_scene("evenkia_tura", dt, sid, lbl, TURA_CENTER[0], TURA_CENTER[1], TURA_HALF_M)
        tura_results.append(r)
        rows.append(r)

    tura_s1 = process_s1_scene(
        "evenkia_tura", TURA_S1_SCENE[0], TURA_S1_SCENE[1], "Август — всепогодный радар SAR",
        TURA_CENTER[0], TURA_CENTER[1], TURA_HALF_M
    )
    rows.append(tura_s1)

    # Pick cleanest high-water June scene (max water area in June) and clearest low-water Jul/Aug scene (min water area in Jul-Aug)
    june_res = max([r for r in tura_results if r["date"].startswith("2026-06") and r["crop_cloud_pct"] < 15], key=lambda x: x["water_pixels"])
    low_candidates = [r for r in tura_results if (r["date"].startswith("2026-07") or r["date"].startswith("2026-08")) and r["crop_cloud_pct"] < 15]
    low_res = min(low_candidates, key=lambda x: x["water_pixels"])

    save_s2_panel(
        june_res,
        OUT_DIR / f"tura_{june_res['date'].replace('-', '_')}_high_water_s2.png",
        f"р. Нижняя Тунгуска (п. Тура) — Высокая вода ({june_res['date']})",
    )
    save_s2_panel(
        low_res,
        OUT_DIR / f"tura_{low_res['date'].replace('-', '_')}_low_water_s2.png",
        f"р. Нижняя Тунгуска (п. Тура) — Обмеление ({low_res['date']})",
    )
    save_s1_panel(
        tura_s1,
        OUT_DIR / f"tura_{tura_s1['date'].replace('-', '_')}_radar_s1_sar.png",
        "р. Нижняя Тунгуска (п. Тура) — Sentinel-1 SAR",
    )
    save_comparison_card(
        june_res,
        low_res,
        OUT_DIR / "tura_2026_jun_vs_aug_comparison.png",
        "р. Нижняя Тунгуска (Тура, Эвенкия) — ДЗЗ-мониторинг обмеления 2026 без гидропостов",
        f"Июнь 2026 (высокая вода)",
        f"Лето 2026 (спад / обмеление)",
    )

    print("\n=== Point 2: Yana Bar (Nizhneyansk) ===")
    yana_results: list[dict[str, Any]] = []
    for dt, sid, lbl in YANA_S2_SCENES:
        r = process_s2_scene("yana_nizhneyansk", dt, sid, lbl, YANA_CENTER[0], YANA_CENTER[1], YANA_HALF_M)
        yana_results.append(r)
        rows.append(r)

    yana_s1_post = process_s1_scene(
        "yana_nizhneyansk", YANA_S1_SCENES[1][0], YANA_S1_SCENES[1][1], YANA_S1_SCENES[1][2],
        YANA_CENTER[0], YANA_CENTER[1], YANA_HALF_M
    )
    rows.append(yana_s1_post)

    # Pick cleanest pre-storm scene (Aug 1 if low crop cloud else Jul 23) and post-storm Sept 10
    pre_candidates = [r for r in yana_results if r["date"] < "2026-08-28"]
    yana_pre = min(pre_candidates, key=lambda x: (x["crop_cloud_pct"] > 15, x["date"] != "2026-08-01", x["crop_cloud_pct"]))
    yana_post = [r for r in yana_results if r["date"] > "2026-08-29"][0]

    save_s2_panel(
        yana_pre,
        OUT_DIR / f"yana_bar_{yana_pre['date'].replace('-', '_')}_pre_storm_s2.png",
        f"Бар р. Яна / Нижнеянск — До шторма 28–29.08.2026 ({yana_pre['date']})",
    )
    save_s2_panel(
        yana_post,
        OUT_DIR / f"yana_bar_{yana_post['date'].replace('-', '_')}_post_storm_s2.png",
        f"Бар р. Яна / Нижнеянск — После шторма 28–29.08.2026 ({yana_post['date']})",
    )
    save_comparison_card(
        yana_pre,
        yana_post,
        OUT_DIR / "yana_bar_2026_pre_vs_post_storm.png",
        "Бар р. Яна / Нижнеянск (Якутия) — До и после шторма 28–29.08.2026",
        f"До шторма ({yana_pre['date']})",
        f"После шторма ({yana_post['date']})",
    )

    # Write CSV table (date, water_pixels, width_m + metadata)
    csv_path = OUT_DIR / "dzz_measurements_2026.csv"
    fieldnames = ["station", "date", "satellite", "scene_id", "crop_cloud_pct", "water_pixels", "water_area_km2", "width_m", "label_ru"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    summary_json = OUT_DIR / "dzz_summary_2026.json"
    summary_json.write_text(
        json.dumps([{k: r[k] for k in fieldnames} for r in rows], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n[OK] Saved PNGs + {csv_path} + {summary_json}")


if __name__ == "__main__":
    main()
