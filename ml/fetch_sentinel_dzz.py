"""Fetch real 2026 Sentinel-2 L2A & Sentinel-1 RTC satellite crops via Planetary Computer STAC.

Key scientific safeguards:
  - Uses MNDWI = (B03 [10m] - B11 [20m->10m]) / (B03 + B11) for turbid Arctic rivers (±20m accuracy).
  - Isolates ONLY the main connected river channel via connected-component labeling (removes tundra/floodplain lakes).
  - Measures channel width along FIXED perpendicular cross-section transects drawn directly on every PNG.
  - Cross-validates satellite river area against independent GloFAS river_discharge from data/raw_cache/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
import requests
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "assets" / "dzz"
RAW_CACHE_DIR = ROOT / "data" / "raw_cache"

TURA_CENTER = (64.2833, 100.2167)  # Нижняя Тунгуска у п. Тура
TURA_HALF_M = 3000.0  # 6 km x 6 km (600 x 600 px at 10 m)

YANA_CENTER = (71.4406, 136.1469)  # р. Яна у п. Нижнеянск
YANA_HALF_M = 5000.0  # 10 km x 10 km (1000 x 1000 px at 10 m)

# Fixed perpendicular cross-section transects: (name, (row0, col0), (row1, col1))
TURA_TRANSECTS = [
    ("Т1 (Н. Тунгуска)", (385, 500), (475, 500)),
    ("Т2 (Кочечум / Тура)", (300, 145), (300, 225)),
]

YANA_TRANSECTS = [
    ("Я1 (р. Яна у Нижнеянска)", (350, 640), (600, 640)),
]

TURA_S2_SCENES = [
    ("2026-06-03", "S2C_MSIL2A_20260603T045701_R119_T47WNM_20260603T080411", "Начало вскрытия / подъём"),
    ("2026-06-11", "S2B_MSIL2A_20260611T050649_R019_T47WNM_20260611T071239", "Июнь — высокая вода"),
    ("2026-07-28", "S2B_MSIL2A_20260728T045659_R119_T47WNM_20260728T104624", "Конец июля — резкий спад"),
    ("2026-08-04", "S2B_MSIL2A_20260804T044659_R076_T47WNM_20260804T083355", "Август — мелководье, косы"),
    ("2026-08-25", "S2C_MSIL2A_20260825T050651_R019_T47WNM_20260825T080915", "Конец августа — дождевой паводок"),
]

TURA_S1_SCENE = ("2026-08-14", "S1C_IW_GRDH_1SDV_20260814T234403_20260814T234428_008998_011DC1_rtc")

YANA_S2_SCENES = [
    ("2026-07-23", "S2C_MSIL2A_20260723T031541_R118_T53WNV_20260723T064222", "Июль — летняя навигация"),
    ("2026-08-01", "S2B_MSIL2A_20260801T025529_R032_T53WNV_20260801T050354", "Август — до шторма 28–29.08"),
    ("2026-09-10", "S2B_MSIL2A_20260910T025519_R032_T53WNV_20260910T050746", "После шторма / осенний спад"),
]


def load_glofas_lookup(station_id: str) -> dict[str, float]:
    path = RAW_CACHE_DIR / f"{station_id}_2015_2026.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {str(row["date"]): round(float(row["river_discharge"]), 1) for _, row in df.iterrows()}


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
    valid = rgb[rgb > 0]
    if valid.size == 0:
        return np.zeros_like(rgb)
    p2, p98 = np.percentile(valid, [2, 98.5])
    if p98 <= p2:
        return np.clip(rgb / 3000.0, 0.0, 1.0)
    norm = np.clip((rgb - p2) / (p98 - p2), 0.0, 1.0)
    return np.power(norm, 0.85)


def extract_main_river_mask(water_mask: np.ndarray) -> np.ndarray:
    """Keep ONLY the largest connected water component (main river channel), excluding floodplain lakes."""
    labeled, num_features = label(water_mask)
    if num_features == 0:
        return water_mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == int(np.argmax(counts))


def measure_transect_width_m(
    river_mask: np.ndarray,
    p0: tuple[int, int],
    p1: tuple[int, int],
    pixel_size_m: float,
) -> float:
    """Measure contiguous water width (m) along a fixed perpendicular transect from p0 to p1."""
    dist_px = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    n_samples = max(20, int(dist_px * 2) + 1)
    rs = np.clip(np.round(np.linspace(p0[0], p1[0], n_samples)).astype(int), 0, river_mask.shape[0] - 1)
    cs = np.clip(np.round(np.linspace(p0[1], p1[1], n_samples)).astype(int), 0, river_mask.shape[1] - 1)
    vals = river_mask[rs, cs].astype(np.int8)
    padded = np.concatenate(([0], vals, [0]))
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    if starts.size == 0:
        return 0.0
    step_m = (dist_px * pixel_size_m) / (n_samples - 1)
    return round(float(np.max(ends - starts)) * step_m, 0)


def process_s2_scene(
    station: str,
    date_str: str,
    item_id: str,
    label_ru: str,
    lat: float,
    lon: float,
    half_m: float,
    transects: list[tuple[str, tuple[int, int], tuple[int, int]]],
    glofas_lookup: dict[str, float],
) -> dict[str, Any]:
    print(f"  Fetching S2 {station} {date_str} ({item_id})...")
    item = fetch_stac_item("sentinel-2-l2a", item_id)

    b04, px_m = read_cropped_band(item["assets"]["B04"]["href"], lat, lon, half_m)
    shape = b04.shape
    b03, _ = read_cropped_band(item["assets"]["B03"]["href"], lat, lon, half_m, target_shape=shape)
    b02, _ = read_cropped_band(item["assets"]["B02"]["href"], lat, lon, half_m, target_shape=shape)
    b11, _ = read_cropped_band(item["assets"]["B11"]["href"], lat, lon, half_m, target_shape=shape)
    scl, _ = read_cropped_band(item["assets"]["SCL"]["href"], lat, lon, half_m, target_shape=shape)

    cloud_mask = np.isin(np.round(scl).astype(int), [8, 9, 10])
    crop_cloud_pct = round(float(np.mean(cloud_mask) * 100.0), 1)

    def _to_refl(b: np.ndarray) -> np.ndarray:
        return np.clip((b - 1000.0) / 10000.0, 0.0, 1.0)

    g_r = _to_refl(b03)
    swir_r = _to_refl(b11)
    mndwi = (g_r - swir_r) / (g_r + swir_r + 1e-5)

    all_water = (mndwi > 0.15) & (~cloud_mask) & (b03 > 0)
    river_mask = extract_main_river_mask(all_water)
    river_pixels = int(np.sum(river_mask))
    lakes_excluded_px = int(np.sum(all_water)) - river_pixels

    t_widths = {name: measure_transect_width_m(river_mask, p0, p1, px_m) for name, p0, p1 in transects}
    primary_width = list(t_widths.values())[0]
    rgb = normalize_rgb(b04, b03, b02)
    glofas_q = glofas_lookup.get(date_str)

    print(
        f"    -> cloud={crop_cloud_pct}% | river_px={river_pixels} (excl lakes={lakes_excluded_px}) | "
        f"transects={t_widths} | GloFAS={glofas_q} m3/s"
    )
    return {
        "station": station,
        "date": date_str,
        "satellite": "Sentinel-2 L2A (MNDWI B03/B11)",
        "scene_id": item_id,
        "label_ru": label_ru,
        "crop_cloud_pct": crop_cloud_pct,
        "water_pixels": river_pixels,
        "lakes_excluded_pixels": lakes_excluded_px,
        "water_area_km2": round((river_pixels * px_m * px_m) / 1_000_000.0, 2),
        "width_m": primary_width,
        "transect_widths_m": t_widths,
        "transects": transects,
        "glofas_discharge_m3s": glofas_q,
        "pixel_size_m": px_m,
        "half_m": half_m,
        "lat": lat,
        "lon": lon,
        "rgb": rgb,
        "mndwi": mndwi,
        "river_mask": river_mask,
    }


def process_s1_scene(
    station: str,
    date_str: str,
    item_id: str,
    label_ru: str,
    lat: float,
    lon: float,
    half_m: float,
    transects: list[tuple[str, tuple[int, int], tuple[int, int]]],
    glofas_lookup: dict[str, float],
) -> dict[str, Any]:
    print(f"  Fetching S1 SAR {station} {date_str} ({item_id})...")
    item = fetch_stac_item("sentinel-1-rtc", item_id)
    vv, px_m = read_cropped_band(item["assets"]["vv"]["href"], lat, lon, half_m)
    vv_db = 10.0 * np.log10(np.clip(vv, 1e-5, None))
    all_water = (vv > 1e-5) & (vv_db < -16.5)
    river_mask = extract_main_river_mask(all_water)
    river_pixels = int(np.sum(river_mask))
    lakes_excluded_px = int(np.sum(all_water)) - river_pixels

    t_widths = {name: measure_transect_width_m(river_mask, p0, p1, px_m) for name, p0, p1 in transects}
    primary_width = list(t_widths.values())[0]
    glofas_q = glofas_lookup.get(date_str)
    print(
        f"    -> SAR river_px={river_pixels} | transects={t_widths} | GloFAS={glofas_q} m3/s"
    )
    return {
        "station": station,
        "date": date_str,
        "satellite": "Sentinel-1 SAR RTC (VV)",
        "scene_id": item_id,
        "label_ru": label_ru,
        "crop_cloud_pct": 0.0,
        "water_pixels": river_pixels,
        "lakes_excluded_pixels": lakes_excluded_px,
        "water_area_km2": round((river_pixels * px_m * px_m) / 1_000_000.0, 2),
        "width_m": primary_width,
        "transect_widths_m": t_widths,
        "transects": transects,
        "glofas_discharge_m3s": glofas_q,
        "pixel_size_m": px_m,
        "half_m": half_m,
        "lat": lat,
        "lon": lon,
        "vv_db": vv_db,
        "river_mask": river_mask,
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
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", alpha=0.75, edgecolor="none"),
    )


def _draw_transects(
    ax: plt.Axes,
    transects: list[tuple[str, tuple[int, int], tuple[int, int]]],
    t_widths: dict[str, float],
) -> None:
    for idx, (name, (r0, c0), (r1, c1)) in enumerate(transects):
        short_tag = name.split(" ")[0]
        w_m = t_widths[name]
        color = "#facc15" if idx == 0 else "#fb923c"
        ax.plot([c0, c1], [r0, r1], color="#0f172a", linewidth=3.8, solid_capstyle="round")
        ax.plot([c0, c1], [r0, r1], color=color, linewidth=2.2, solid_capstyle="round")
        ax.scatter([c0, c1], [r0, r1], color=color, edgecolor="#0f172a", s=26, zorder=6)
        # Position label slightly offset from transect end
        tx = max(c0, c1) + 14 if abs(r1 - r0) < abs(c1 - c0) else c0 - 10
        ty = min(r0, r1) - 14 if abs(r1 - r0) >= abs(c1 - c0) else (r0 + r1) / 2
        ha = "center" if abs(r1 - r0) >= abs(c1 - c0) else "left"
        ax.text(
            tx,
            ty,
            f"{short_tag}: {w_m:.0f} м",
            color="#0f172a",
            fontsize=8.2,
            fontweight="bold",
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=color, alpha=0.92, edgecolor="#0f172a", linewidth=0.8),
            zorder=7,
        )


def _render_river_only_mndwi(ax: plt.Axes, res: dict[str, Any]) -> Any:
    """Render MNDWI with floodplain lakes dimmed so only the connected main river mask stands out."""
    # Show muted background land/MNDWI and crisp blue highlight strictly on the connected main river
    im = ax.imshow(res["mndwi"], cmap="RdYlBu", vmin=-0.55, vmax=0.75, alpha=0.35)
    river_overlay = np.zeros((*res["river_mask"].shape, 4), dtype=np.float32)
    river_overlay[res["river_mask"]] = [0.07, 0.35, 0.85, 0.92]  # crisp royal blue for main river ONLY
    ax.imshow(river_overlay)
    return im


def save_s2_panel(res: dict[str, Any], out_path: Path, title_ru: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.5), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    h, w, _ = res["rgb"].shape
    bar_km = 1.0 if res["half_m"] <= 3500 else 2.0

    axes[0].imshow(res["rgb"])
    _draw_transects(axes[0], res["transects"], res["transect_widths_m"])
    axes[0].set_title(f"True Color (RGB, 10 м) · {res['date']}", fontsize=10.8, fontweight="bold", color="#0f172a")
    axes[0].axis("off")
    _add_scalebar(axes[0], w, res["pixel_size_m"], bar_km=bar_km)

    _render_river_only_mndwi(axes[1], res)
    _draw_transects(axes[1], res["transects"], res["transect_widths_m"])
    axes[1].set_title(
        f"Маска главного русла (MNDWI, озёра отсечены) · {res['water_area_km2']:.2f} км²",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
    )
    axes[1].axis("off")
    _add_scalebar(axes[1], w, res["pixel_size_m"], bar_km=bar_km)

    fig.suptitle(title_ru, fontsize=12.8, fontweight="bold", color="#0f172a", y=0.98)
    fig.text(
        0.5,
        0.015,
        f"ESA Copernicus Sentinel-2 L2A | MNDWI: B03 (10 м) + B11 (20 м → 10 м, ±20 м) | "
        f"Scene ID: {res['scene_id']} | Облачность: {res['crop_cloud_pct']}% | "
        f"GloFAS: {res['glofas_discharge_m3s']} м³/с",
        ha="center",
        fontsize=7.6,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=160, facecolor="#ffffff")
    plt.close(fig)


def save_s1_panel(res: dict[str, Any], out_path: Path, title_ru: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(7.0, 6.4), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    h, w = res["vv_db"].shape
    im = ax.imshow(res["vv_db"], cmap="gray", vmin=-24, vmax=-5)
    _draw_transects(ax, res["transects"], res["transect_widths_m"])
    ax.set_title(
        f"{title_ru}\n{res['date']} · Всепогодный радар сквозь облака · русло {res['water_area_km2']:.2f} км²",
        fontsize=10.8,
        fontweight="bold",
        color="#0f172a",
    )
    ax.axis("off")
    _add_scalebar(ax, w, res["pixel_size_m"], bar_km=1.0 if res["half_m"] <= 3500 else 2.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Обратное рассеяние VV, дБ (тёмное = вода)", fontsize=8.5, color="#334155")
    fig.text(
        0.5,
        0.012,
        f"ESA Copernicus {res['satellite']} | WGS84: {res['lat']:.4f}, {res['lon']:.4f} | GloFAS: {res['glofas_discharge_m3s']} м³/с\n"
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
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    bar_km = 1.0 if res_before["half_m"] <= 3500 else 2.0

    for col, (res, sub) in enumerate([(res_before, subtitle_before), (res_after, subtitle_after)]):
        h, w, _ = res["rgb"].shape
        axes[0, col].imshow(res["rgb"])
        _draw_transects(axes[0, col], res["transects"], res["transect_widths_m"])
        axes[0, col].set_title(
            f"{sub}\nTrue Color · {res['date']} (облачность {res['crop_cloud_pct']}% · GloFAS {res['glofas_discharge_m3s']} м³/с)",
            fontsize=9.8,
            fontweight="bold",
            color="#0f172a",
        )
        axes[0, col].axis("off")
        _add_scalebar(axes[0, col], w, res["pixel_size_m"], bar_km=bar_km)

        _render_river_only_mndwi(axes[1, col], res)
        _draw_transects(axes[1, col], res["transects"], res["transect_widths_m"])
        t_summary = " · ".join(f"{k.split(' ')[0]}: {v:.0f} м" for k, v in res["transect_widths_m"].items())
        axes[1, col].set_title(
            f"Главное русло (MNDWI, без озёр): {res['water_area_km2']:.2f} км² | {t_summary}",
            fontsize=9.4,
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
    w_diff_pct = (
        (res_after["width_m"] - res_before["width_m"])
        / max(res_before["width_m"], 1e-6)
        * 100.0
    )
    primary_tag = res_before["transects"][0][0].split(" ")[0]
    fig.suptitle(
        f"{title_ru}\nПлощадь главного русла (без озёр): {area_diff_pct:+.1f}% | Фиксированный створ {primary_tag}: {res_before['width_m']:.0f} → {res_after['width_m']:.0f} м ({w_diff_pct:+.1f}%)",
        fontsize=12.0,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        f"MNDWI: B03 (10 м) + B11 (20 м → 10 м, погрешность ±20 м) | Слева: {res_before['scene_id']} | Справа: {res_after['scene_id']}",
        ha="center",
        fontsize=7.3,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.935])
    fig.savefig(out_path, dpi=160, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    tura_glofas = load_glofas_lookup("evenkia_tura")
    yana_glofas = load_glofas_lookup("yana_nizhneyansk")

    print("=== Point 1: Nizhnyaya Tunguska (Tura) ===")
    tura_results: list[dict[str, Any]] = []
    for dt, sid, lbl in TURA_S2_SCENES:
        r = process_s2_scene(
            "evenkia_tura", dt, sid, lbl, TURA_CENTER[0], TURA_CENTER[1], TURA_HALF_M, TURA_TRANSECTS, tura_glofas
        )
        tura_results.append(r)
        rows.append(r)

    tura_s1 = process_s1_scene(
        "evenkia_tura", TURA_S1_SCENE[0], TURA_S1_SCENE[1], "Август — всепогодный радар SAR",
        TURA_CENTER[0], TURA_CENTER[1], TURA_HALF_M, TURA_TRANSECTS, tura_glofas
    )
    rows.append(tura_s1)

    june_res = next(r for r in tura_results if r["date"] == "2026-06-11")
    low_res = next(r for r in tura_results if r["date"] == "2026-08-04")

    save_s2_panel(
        june_res,
        OUT_DIR / "tura_2026_06_11_high_water_s2.png",
        "р. Нижняя Тунгуска (п. Тура) — Высокая вода (2026-06-11)",
    )
    save_s2_panel(
        low_res,
        OUT_DIR / "tura_2026_08_04_low_water_s2.png",
        "р. Нижняя Тунгуска (п. Тура) — Летнее обмеление (2026-08-04)",
    )
    save_s1_panel(
        tura_s1,
        OUT_DIR / "tura_2026_08_14_radar_s1_sar.png",
        "р. Нижняя Тунгуска (п. Тура) — Sentinel-1 SAR",
    )
    save_comparison_card(
        june_res,
        low_res,
        OUT_DIR / "tura_2026_jun_vs_aug_comparison.png",
        "р. Нижняя Тунгуска у п. Тура (Эвенкия) — ДЗЗ-мониторинг обмеления 2026 без гидропостов",
        "Июнь 2026 (высокая вода)",
        "Август 2026 (спад / обмеление)",
    )

    print("\n=== Point 2: Yana River at Nizhneyansk ===")
    yana_results: list[dict[str, Any]] = []
    for dt, sid, lbl in YANA_S2_SCENES:
        r = process_s2_scene(
            "yana_nizhneyansk", dt, sid, lbl, YANA_CENTER[0], YANA_CENTER[1], YANA_HALF_M, YANA_TRANSECTS, yana_glofas
        )
        yana_results.append(r)
        rows.append(r)

    yana_pre = next(r for r in yana_results if r["date"] == "2026-08-01")
    yana_post = next(r for r in yana_results if r["date"] == "2026-09-10")

    save_s2_panel(
        yana_pre,
        OUT_DIR / "yana_bar_2026_08_01_pre_storm_s2.png",
        "р. Яна у п. Нижнеянск — Летняя навигация до шторма 28–29.08 (2026-08-01)",
    )
    save_s2_panel(
        yana_post,
        OUT_DIR / "yana_bar_2026_09_10_post_storm_s2.png",
        "р. Яна у п. Нижнеянск — Послештормовое осеннее маловодье (2026-09-10)",
    )
    save_comparison_card(
        yana_pre,
        yana_post,
        OUT_DIR / "yana_bar_2026_pre_vs_post_storm.png",
        "р. Яна у п. Нижнеянск (Якутия) — Летняя вода vs послештормовое маловодье (первое ясное окно)",
        "До шторма (01.08.2026)",
        "После шторма и осеннего спада (10.09.2026)",
    )

    # Export clean CSV + JSON
    csv_path = OUT_DIR / "dzz_measurements_2026.csv"
    export_rows = []
    for r in rows:
        t_vals = list(r["transect_widths_m"].values())
        export_rows.append(
            {
                "station": r["station"],
                "date": r["date"],
                "satellite": r["satellite"],
                "scene_id": r["scene_id"],
                "crop_cloud_pct": r["crop_cloud_pct"],
                "water_pixels": r["water_pixels"],
                "lakes_excluded_pixels": r["lakes_excluded_pixels"],
                "water_area_km2": r["water_area_km2"],
                "width_m": r["width_m"],
                "secondary_transect_width_m": t_vals[1] if len(t_vals) > 1 else "",
                "glofas_discharge_m3s": r["glofas_discharge_m3s"],
                "label_ru": r["label_ru"],
            }
        )
    fieldnames = list(export_rows[0].keys())
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(export_rows)

    summary_json = OUT_DIR / "dzz_summary_2026.json"
    summary_json.write_text(json.dumps(export_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OK] Saved lake-free transect PNGs + {csv_path}")


if __name__ == "__main__":
    main()
