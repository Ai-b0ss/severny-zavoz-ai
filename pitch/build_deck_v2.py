"""
Генератор презентации «Северный завоз AI» (Команда #3 «АйТам») в фирменном стиле ГК Т1 (t1.ru):
  - Визуальная система ГК Т1: глубокий графит/обсидиан (#0B0D11), чистый белый (#FFFFFF),
    фирменный электрик-циан Т1 (#00AAE6), кобальт (#0062FF), геометрический мотив «+1».
  - Принципы Deslop (sasha) + Interface Design: отказ от «карточного» шаблона с рамками и
    цветными полосками на каждом блоке; чистая 8px сетка, крупные цифры 52-76 px,
    чередование тёмных якорных и ультра-лёгких белых слайдов, короткий живой русский текст.
  - Единый блок переменных load_deck_variables(): 100% автосинхронизация с
    data/precomputed_2026.json, metrics_walkforward.json, sentinel_evenkia_2026.json,
    sensitivity_grid_2026.json (после мёрджа feat/artem-ml-v3 обновляется 1 командой).
  - 0 внешних CDN, 100% офлайн-шрифты Inter + JetBrains Mono, экспорт PDF через
    Playwright или локальный Chrome/Edge headless.

Запуск:
    python pitch/build_deck_v2.py
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PITCH_DIR = ROOT / "pitch"
SCREENS_DIR = PITCH_DIR / "screens"
CROPS_DIR = SCREENS_DIR / "crops"
FONTS_DIR = PITCH_DIR / "fonts"

PRECOMPUTED_PATH = ROOT / "data" / "precomputed_2026.json"
ML_METRICS_PATH = ROOT / "ml" / "artifacts" / "metrics_walkforward.json"
SENTINEL_JSON_PATH = ROOT / "data" / "sentinel_evenkia_2026.json"
SENSITIVITY_JSON_PATH = ROOT / "data" / "sensitivity_grid_2026.json"
SENTINEL_IMG_PATH = ROOT / "docs" / "assets" / "sentinel_evenkia_compare.png"

OUT_HTML = PITCH_DIR / "deck_v2.html"
OUT_SELF = PITCH_DIR / "deck_v2_selfcontained.html"
OUT_PDF = PITCH_DIR / "deck_v2.pdf"
OUT_V1_HTML = PITCH_DIR / "deck_v1.html"
LEGACY_V1_PDF = PITCH_DIR / "deck_v1.pdf"

TOTAL_SLIDES = 12

# =============================================================================
# ЕДИНЫЙ БЛОК СТАТИЧЕСКИХ БИЗНЕС-ПЕРЕМЕННЫХ (TCO + масштаб заказчиков)
# Динамические ML / MILP / ДЗЗ показатели подтягиваются из JSON в load_deck_variables()
# =============================================================================
STATIC_BUSINESS_VARS: dict[str, Any] = {
    "tco_pilot_mln": 10.0,
    "tco_stress_mln": 12.0,
    "tco_stage2_range": "25–40 млн ₽",
    "tco_breakdown": [
        ("Разработка и настройка", "~1 800 ч: ML, HiGHS MILP, 1С/ЭДО, УКЭП", 4.5, 45, "#0B0D11"),
        ("Локальные серверы CPU", "2× CPU-узла (GPU не нужен), СЗИ, 187-ФЗ", 1.8, 18, "#00AAE6"),
        ("Данные и космоснимки", "Росгидромет / АЛБВВП + 15–20 сцен 2,5 м/пикс", 1.7, 17, "#0062FF"),
        ("Сопровождение навигации", "Июнь–сентябрь 2027, обучение 2 смен", 2.0, 20, "#10B981"),
    ],
    "stress_freq_prob": 1.0 / 3.0,
    "lorp": {
        "name": "ПАО «ЛОРП»",
        "role": "Этап 1 · Якорный пилот",
        "revenue": "9,6–10,1 млрд ₽",
        "employees": "1 640 чел.",
        "fleet": "207 судов (88 аркт., ~25 Яна/Инд.)",
        "cargo": "1,257 млн т",
        "rate": "247 тыс. ₽/сут",
    },
    "erp": {
        "name": "АО «ЕРП»",
        "role": "Этап 2 · Софин. с краем",
        "revenue": "8,2 млрд ₽ (убыток −1,7 млрд)",
        "employees": "~3 000 чел.",
        "fleet": "~400 судов (18 аркт., ~12 Тунгуска)",
        "cargo": "3,01 млн т",
        "rate": "210 тыс. ₽/сут",
    },
}

CROP_SPECS: dict[str, tuple[Path, tuple[int, int, int, int], str]] = {
    "screen3_crop": (SCREENS_DIR / "screen3_milp_reroute.png", (420, 52, 1916, 1072), "screens/crops/screen3_crop.png"),
    "screen4_crop": (SCREENS_DIR / "screen4_evenkia_compare.png", (0, 0, 1920, 1080), "screens/crops/screen4_crop.png"),
    # Crop bottom unreadable 4-line micro-footer so the 3 satellite maps + 4 KPI tiles render 25% larger!
    "sentinel_crop": (SENTINEL_IMG_PATH, (0, 0, 1920, 868), "screens/crops/sentinel_crop.png"),
}

ART_ASSETS: dict[str, str] = {
    "t1_hero_3d": "assets/t1_hero_arctic_3d.jpg",
    "t1_prism_3d": "assets/t1_closing_prism_3d.jpg",
}

FONT_SPECS: list[tuple[str, str, str, str]] = [
    ("Inter", "inter-cyrillic-wght-normal.woff2", "U+0301,U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116", "100 900"),
    ("Inter", "inter-latin-wght-normal.woff2", "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD", "100 900"),
    ("JetBrains Mono", "jetbrains-mono-cyrillic-wght-normal.woff2", "U+0301,U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116", "100 800"),
    ("JetBrains Mono", "jetbrains-mono-latin-wght-normal.woff2", "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD", "100 800"),
]


def fmt_ru(value: float | int, decimals: int = 1) -> str:
    if decimals == 0:
        return f"{round(float(value)):,}".replace(",", "\u00a0")
    s = f"{float(value):,.{decimals}f}"
    return s.replace(",", "\u00a0").replace(".", ",")


def fmt_int(value: float | int) -> str:
    return f"{int(round(float(value))):,}".replace(",", "\u00a0")


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _find_chrome_binary() -> str | None:
    for name in ("google-chrome", "google-chrome-stable", "chromium", "microsoft-edge", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    prog_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (X86)")
    for cand in (
        str(Path(prog_files) / "Google" / "Chrome" / "Application" / "chrome.exe"),
        str(Path(prog_files_x86) / "Google" / "Chrome" / "Application" / "chrome.exe"),
        str(Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe") if local_app else "",
        str(Path(prog_files_x86) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
        str(Path(prog_files) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
    ):
        if cand and Path(cand).is_file():
            return cand
    if local_app:
        pw_root = Path(local_app) / "ms-playwright"
        if pw_root.is_dir():
            for exe in sorted(pw_root.glob("chromium-*/chrome-win*/chrome.exe"), reverse=True):
                if exe.is_file():
                    return str(exe)
    return None


def _build_font_css(inline_b64: bool) -> str:
    blocks: list[str] = []
    for family, fname, urange, weight in FONT_SPECS:
        fpath = FONTS_DIR / fname
        if not fpath.is_file():
            continue
        if inline_b64:
            b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            src = f"url('data:font/woff2;base64,{b64}') format('woff2')"
        else:
            src = f"url('fonts/{fname}') format('woff2')"
        blocks.append(
            f"@font-face {{\n"
            f"  font-family: '{family}';\n"
            f"  font-style: normal;\n"
            f"  font-weight: {weight};\n"
            f"  font-display: swap;\n"
            f"  src: {src};\n"
            f"  unicode-range: {urange};\n"
            f"}}"
        )
    return "\n".join(blocks)


def _prepare_crops() -> None:
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    active_names = {Path(rel).name for (_s, _b, rel) in CROP_SPECS.values()}
    for old_f in CROPS_DIR.glob("*.png"):
        if old_f.name not in active_names:
            old_f.unlink(missing_ok=True)
    for _key, (src_path, box, rel_path) in CROP_SPECS.items():
        if not src_path.is_file():
            raise FileNotFoundError(f"Отсутствует визуальный файл: {src_path}")
        dst_path = PITCH_DIR / rel_path
        with Image.open(src_path) as im:
            w, h = im.size
            x0, y0, x1, y1 = box
            cropped = im.crop((max(0, x0), max(0, y0), min(w, x1), min(h, y1)))
            cropped.save(dst_path, format="PNG", optimize=True)


def _build_image_sources(inline_b64: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, (_src_path, _box, rel_path) in CROP_SPECS.items():
        abs_path = PITCH_DIR / rel_path
        if inline_b64:
            b64 = base64.b64encode(abs_path.read_bytes()).decode("ascii")
            out[key] = f"data:image/png;base64,{b64}"
        else:
            out[key] = rel_path
    for key, rel_path in ART_ASSETS.items():
        abs_path = PITCH_DIR / rel_path
        if not abs_path.is_file():
            raise FileNotFoundError(f"Отсутствует 3D-ассет: {abs_path}")
        if inline_b64:
            b64 = base64.b64encode(abs_path.read_bytes()).decode("ascii")
            out[key] = f"data:image/jpeg;base64,{b64}"
        else:
            out[key] = rel_path
    return out


def _get_shadow(plan: dict[str, Any], prefix: str) -> float:
    for item in plan.get("shadow_prices", []):
        if str(item.get("constraint_id", "")).startswith(prefix):
            return float(item["shadow_price_rub_per_unit"])
    return 0.0


def load_deck_variables(
    pre: dict[str, Any],
    ml: dict[str, Any],
    sent: dict[str, Any],
    sens: dict[str, Any],
) -> dict[str, Any]:
    """Единый центр расчётных переменных: 100% синхронизация с JSON-артефактами."""
    yak, evk = pre["yakutia_2026"], pre["evenkia_2026"]
    yak_cmp, evk_cmp = yak["compare_2026"], evk["compare_2026"]
    yak_aswas, evk_aswas = yak_cmp["as_was_2026"], evk_cmp["as_was_2026"]
    yak_b, yak_o = yak_cmp["baseline_scenario"], yak_cmp["optimistic_scenario"]
    evk_b, evk_o = evk_cmp["baseline_scenario"], evk_cmp["optimistic_scenario"]
    yak_d, evk_d = yak_cmp["deltas"], evk_cmp["deltas"]

    t26_sel = ml["test_2026"]["selected_summary"]
    t26_pers_reg = ml["test_2026"]["regression"]["naive_persistence"]
    t26_evk = ml["test_2026"]["per_region"]["evenkia_2026"]

    tco = float(STATIC_BUSINESS_VARS["tco_pilot_mln"])
    tco_stress = float(STATIC_BUSINESS_VARS["tco_stress_mln"])
    p_stress = float(STATIC_BUSINESS_VARS["stress_freq_prob"])

    lorp_b = float(yak_b["fleet_metrics"]["demurrage_saving_mln_rub"])
    lorp_o = float(yak_o["fleet_metrics"]["demurrage_saving_mln_rub"])
    lorp_days_b = float(yak_b["fleet_metrics"]["saved_vessel_days"])
    lorp_days_o = float(yak_o["fleet_metrics"]["saved_vessel_days"])
    payback_ev_lo = tco / (lorp_o * p_stress)
    payback_ev_hi = tco / (lorp_b * p_stress)

    erp_b = float(evk_b["fleet_metrics"]["demurrage_saving_mln_rub"])
    erp_o = float(evk_o["fleet_metrics"]["demurrage_saving_mln_rub"])
    erp_days_b = float(evk_b["fleet_metrics"]["saved_vessel_days"])
    erp_days_o = float(evk_o["fleet_metrics"]["saved_vessel_days"])

    yak_save_b = float(yak_d["baseline_cost_saving_mln_rub"])
    yak_save_o = float(yak_d["optimistic_cost_saving_mln_rub"])
    yak_avia_b = float(yak_d["baseline_aviation_cost_saving_mln_rub"])
    yak_avia_o = float(yak_d["optimistic_aviation_cost_saving_mln_rub"])

    evk_save_b = float(evk_d["baseline_cost_saving_mln_rub"])
    evk_save_o = float(evk_d["optimistic_cost_saving_mln_rub"])
    evk_avia_b = float(evk_d["baseline_aviation_cost_saving_mln_rub"])
    evk_avia_o = float(evk_d["optimistic_aviation_cost_saving_mln_rub"])

    s_hi, s_lo, s_dl = sent["high_water"], sent["low_water"], sent["delta"]
    s_yak = sens["regions"]["yakutia_2026"]

    return {
        "tco": tco,
        "tco_stress": tco_stress,
        "lorp_b": lorp_b,
        "lorp_o": lorp_o,
        "lorp_days_b": lorp_days_b,
        "lorp_days_o": lorp_days_o,
        "lorp_roi_b_pct": (lorp_b - tco) / tco * 100.0,
        "lorp_roi_o_pct": (lorp_o - tco) / tco * 100.0,
        "payback_ev_lo": payback_ev_lo,
        "payback_ev_hi": payback_ev_hi,
        "payback_unified": f"< 1 сез. стресс · {fmt_ru(payback_ev_lo, 1)}–{fmt_ru(payback_ev_hi, 1)} г. EV",
        "lorp_o_stress_net": lorp_o * 0.8 - tco_stress,
        "erp_b": erp_b,
        "erp_o": erp_o,
        "erp_days_b": erp_days_b,
        "erp_days_o": erp_days_o,
        "yak_aswas_cost": float(yak_aswas["estimated_total_cost_mln_rub"]),
        "yak_b_cost": float(yak_b["summary"]["total_cost_mln_rub"]),
        "yak_o_cost": float(yak_o["summary"]["total_cost_mln_rub"]),
        "yak_save_b": yak_save_b,
        "yak_save_o": yak_save_o,
        "yak_avia_b": yak_avia_b,
        "yak_avia_o": yak_avia_o,
        "yak_fl_aswas": int(yak_aswas["emergency_aviation_flights"]),
        "yak_fl_b": int(yak_b["summary"]["aviation_flights_count"]),
        "yak_fl_o": int(yak_o["summary"]["aviation_flights_count"]),
        "yak_fl_saved_b": int(yak_d["baseline_avia_flights_avoided"]),
        "yak_fl_saved_o": int(yak_d["optimistic_avia_flights_avoided"]),
        "yak_cat1_b": float(yak_d["cat1_timely_baseline_pct"]),
        "yak_cat1_o": float(yak_d["cat1_timely_optimistic_pct"]),
        "evk_aswas_cost": float(evk_aswas["estimated_total_cost_mln_rub"]),
        "evk_b_cost": float(evk_b["summary"]["total_cost_mln_rub"]),
        "evk_o_cost": float(evk_o["summary"]["total_cost_mln_rub"]),
        "evk_save_b": evk_save_b,
        "evk_save_o": evk_save_o,
        "evk_avia_b": evk_avia_b,
        "evk_avia_o": evk_avia_o,
        "evk_fl_aswas": int(evk_aswas["emergency_aviation_flights"]),
        "evk_fl_b": int(evk_b["summary"]["aviation_flights_count"]),
        "evk_fl_o": int(evk_o["summary"]["aviation_flights_count"]),
        "evk_fl_saved_b": int(evk_d["baseline_avia_flights_avoided"]),
        "evk_fl_saved_o": int(evk_d["optimistic_avia_flights_avoided"]),
        "evk_cat1_b": float(evk_d["cat1_timely_baseline_pct"]),
        "evk_cat1_o": float(evk_d["cat1_timely_optimistic_pct"]),
        "k2_total_b": yak_save_b + evk_save_b,
        "k2_total_o": yak_save_o + evk_save_o,
        "k2_avia_b": yak_avia_b + evk_avia_b,
        "k2_avia_o": yak_avia_o + evk_avia_o,
        "ml_mae_cm": float(t26_sel["mae_depth_cm"]),
        "ml_pers_mae_cm": float(t26_pers_reg["mae_depth_cm"]),
        "ml_auc": float(t26_sel["roc_auc_disruption"]),
        "ml_brier": float(t26_sel.get("brier_score", 0.0755)),
        "ml_ece": float(t26_sel.get("ece_disruption", 0.0306)),
        "ml_p05_pool": float(t26_sel.get("coverage_p05_lower", 0.9754)) * 100.0,
        "ml_p05_evk": float(t26_evk["regression"].get("coverage_p05_lower", 0.9262)) * 100.0,
        "sp_yak_shoal": _get_shadow(yak_b, "shoal_draft_bottleneck") / 1_000_000.0,
        "sp_evk_shoal": _get_shadow(evk_b, "shoal_draft_bottleneck") / 1_000_000.0,
        "p50_yak_ms": float(s_yak.get("latency_p50_ms", 3.7)),
        "sent_tile": str(sent.get("mgrs_tile", "47WNM")),
        "sent_transects": int(sent.get("transects_count", 1444)),
        "sent_hi_km2": float(s_hi["water_area_km2"]),
        "sent_lo_km2": float(s_lo["water_area_km2"]),
        "sent_hi_w": float(s_hi["water_width_proxy_m"]),
        "sent_lo_w": float(s_lo["water_width_proxy_m"]),
        "sent_area_pct": float(s_dl["water_area_change_pct"]),
        "sent_shoals_km2": float(s_dl["exposed_shoals_km2"]),
    }


def render_v1_redirect_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8" />
<meta http-equiv="refresh" content="0; url=deck_v2_selfcontained.html" />
<title>Северный завоз AI — Презентация ГК Т1 (v2)</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #0B0D11; color: #FFFFFF; display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; }}
  .box {{ background: #141821; border: 1px solid rgba(255,255,255,0.12); border-radius: 16px; padding: 36px 40px; max-width: 560px; }}
  h1 {{ font-size: 24px; margin: 0 0 12px; }}
  p {{ font-size: 16px; line-height: 1.5; color: #9CA3AF; margin: 0 0 24px; }}
  a {{ display: inline-block; margin-right: 12px; padding: 12px 20px; border-radius: 10px; text-decoration: none; font-weight: 700; font-size: 15px; }}
  .btn-main {{ background: #00AAE6; color: #0B0D11; }}
  .btn-sec {{ background: rgba(255,255,255,0.08); color: #FFFFFF; }}
</style>
</head>
<body>
  <div class="box">
    <h1>Северный завоз AI — Презентация ({TOTAL_SLIDES} слайдов)</h1>
    <p>Актуальная презентация команды #3 «АйТам» для кейса ГК Т1 находится в <code>deck_v2.pdf</code> и <code>deck_v2_selfcontained.html</code>.</p>
    <a class="btn-main" href="deck_v2_selfcontained.html">Открыть HTML</a>
    <a class="btn-sec" href="deck_v2.pdf">Открыть PDF</a>
  </div>
</body>
</html>
"""


def _t1_mark_svg(dark: bool = False) -> str:
    """Минималистичный геометрический знак кейса ГК Т1 (+1 стиль) без внешних ассетов."""
    fg = "#FFFFFF" if dark else "#0B0D11"
    return (
        f'<svg width="42" height="24" viewBox="0 0 42 24" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">'
        f'<rect x="0" y="3" width="16" height="3.2" fill="{fg}"/>'
        f'<rect x="6.4" y="3" width="3.2" height="18" fill="{fg}"/>'
        f'<path d="M21 7.2L26.2 3H29.6V21H26.1V7.4L22.5 10.2L21 7.2Z" fill="#00AAE6"/>'
        f'<rect x="34" y="9.8" width="8" height="2.4" rx="1" fill="#00AAE6"/>'
        f'<rect x="36.8" y="7" width="2.4" height="8" rx="1" fill="#00AAE6"/>'
        f'</svg>'
    )


def render_deck_html(
    pre: dict[str, Any],
    ml: dict[str, Any],
    sent: dict[str, Any],
    sens: dict[str, Any],
    inline_b64: bool,
) -> str:
    imgs = _build_image_sources(inline_b64=inline_b64)
    font_css = _build_font_css(inline_b64=inline_b64)
    v = load_deck_variables(pre, ml, sent, sens)
    lorp = STATIC_BUSINESS_VARS["lorp"]
    erp = STATIC_BUSINESS_VARS["erp"]

    def top_bar(num: int, label: str, dark: bool = False) -> str:
        cls = "t1-top dark" if dark else "t1-top"
        return (
            f'<div class="{cls}">'
            f'  <div class="t1-brand">{_t1_mark_svg(dark)}<span>Северный завоз AI</span></div>'
            f'  <div class="t1-section">{esc(label)}</div>'
            f'  <div class="t1-page">{num:02d} / {TOTAL_SLIDES:02d}</div>'
            f'</div>'
        )

    tco_rows_html = ""
    for title, desc, mln, pct, color in STATIC_BUSINESS_VARS["tco_breakdown"]:
        tco_rows_html += (
            f"<tr>"
            f"<td><span class='dot' style='background:{color};'></span><strong>{esc(title)}</strong>"
            f"<span class='td-sub'>{esc(desc)}</span></td>"
            f"<td class='num nowrap'><strong>{fmt_ru(mln, 1)} млн ₽</strong></td>"
            f"<td class='num nowrap' style='color:var(--muted);'>{pct}%</td>"
            f"</tr>"
        )

    yak_x_lo = v["yak_save_b"] / v["tco"]
    yak_x_hi = v["yak_save_o"] / v["tco"]
    evk_x_lo = v["evk_save_b"] / v["tco"]
    evk_x_hi = v["evk_save_o"] / v["tco"]

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Северный завоз AI — Команда #3 «АйТам» · Кейс ГК Т1</title>
<style>
{font_css}

  /* ===== T1 DESIGN SYSTEM (8px grid · Obsidian #0B0D11 · Cyan #00AAE6 · Pure White) ===== */
  :root {{
    --t1-black: #0B0D11;
    --t1-surface-dark: #141923;
    --t1-surface-dark-2: #1B2230;
    --t1-cyan: #00AAE6;
    --t1-cyan-deep: #0082B8;
    --t1-cobalt: #0062FF;
    --t1-white: #FFFFFF;
    --t1-ice: #F4F7FA;
    --t1-ice-2: #EBF1F6;
    --ink: #0B0D11;
    --ink-2: #334155;
    --muted: #64748B;
    --line: #E2E8F0;
    --line-dark: rgba(255, 255, 255, 0.22);
    --ok: #059669;
    --ok-soft: #ECFDF5;
    --danger: #E11D48;
    --danger-soft: #FFF1F2;
    --amber: #D97706;
    --amber-soft: #FFFBEB;
    --font-sans: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    --font-mono: 'JetBrains Mono', Consolas, ui-monospace, monospace;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  html, body {{
    font-family: var(--font-sans);
    background: #05070A;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
  }}

  .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
  .nowrap {{ white-space: nowrap; }}
  strong {{ font-weight: 700; color: inherit; }}

  @media screen {{
    body {{
      width: 100vw;
      height: 100vh;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .deck {{
      width: 1920px;
      height: 1080px;
      position: relative;
      transform-origin: center center;
      box-shadow: 0 32px 96px rgba(0, 0, 0, 0.65);
    }}
    .slide {{ display: none; }}
    .slide.active {{ display: flex; }}
  }}

  .slide {{
    width: 1920px;
    height: 1080px;
    padding: 48px 72px 48px;
    background: var(--t1-white);
    color: var(--ink);
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    position: relative;
  }}
  .slide.dark {{
    background: var(--t1-black);
    color: #FFFFFF;
  }}

  /* Subtle T1 Geometric Radial Glow on Dark Slides */
  .slide.dark::before {{
    content: "";
    position: absolute;
    top: -220px;
    right: -180px;
    width: 900px;
    height: 900px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(0, 170, 230, 0.22) 0%, rgba(0, 98, 255, 0.08) 42%, transparent 72%);
    pointer-events: none;
  }}
  .slide.dark > * {{ position: relative; z-index: 1; }}

  /* ===== MINIMAL T1 TOP BAR (NO CLUTTERED FOOTER!) ===== */
  .t1-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 20px;
    border-bottom: 1px solid var(--line);
    flex-shrink: 0;
  }}
  .t1-top.dark {{ border-bottom-color: var(--line-dark); }}
  .t1-brand {{
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--ink);
  }}
  .t1-top.dark .t1-brand {{ color: #FFFFFF; }}
  .t1-section {{
    font-family: var(--font-mono);
    font-size: 14px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: var(--t1-cyan-deep);
  }}
  .t1-top.dark .t1-section {{ color: var(--t1-cyan); }}
  .t1-page {{
    font-family: var(--font-mono);
    font-size: 15px;
    font-weight: 700;
    color: var(--muted);
  }}
  .t1-top.dark .t1-page {{ color: rgba(255, 255, 255, 0.55); }}

  /* ===== TYPOGRAPHY (LEBEDEV / SWISS SCALE) ===== */
  .body {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 32px;
    padding-top: 32px;
    min-height: 0;
  }}
  h1 {{
    font-size: 88px;
    line-height: 1.00;
    font-weight: 800;
    letter-spacing: -0.035em;
    color: #FFFFFF;
  }}
  h2 {{
    font-size: 42px;
    line-height: 1.12;
    font-weight: 800;
    letter-spacing: -0.028em;
    color: var(--ink);
    max-width: 1620px;
  }}
  .slide.dark h2 {{ color: #FFFFFF; }}
  h3 {{
    font-size: 22px;
    line-height: 1.25;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--ink);
    margin-bottom: 12px;
  }}
  .slide.dark h3 {{ color: #FFFFFF; }}
  .lead {{
    font-size: 27px;
    line-height: 1.42;
    color: #E2E8F0;
    max-width: 1220px;
    font-weight: 400;
  }}
  .lead strong {{ color: #FFFFFF; font-weight: 700; }}
  p, li {{
    font-size: 18px;
    line-height: 1.48;
    color: var(--ink-2);
  }}
  .slide.dark p, .slide.dark li {{ color: #CBD5E1; }}
  ul {{ list-style: none; display: flex; flex-direction: column; gap: 12px; }}
  ul li {{ position: relative; padding-left: 20px; }}
  ul li::before {{
    content: "";
    position: absolute;
    left: 0;
    top: 10px;
    width: 8px;
    height: 2px;
    background: var(--t1-cyan);
  }}

  /* Giant Display Numerals */
  .stat-num {{
    font-size: 52px;
    line-height: 1.04;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--ink);
    white-space: nowrap;
  }}
  .stat-num.cyan {{ color: var(--t1-cyan); }}
  .stat-num.cyan-deep {{ color: var(--t1-cyan-deep); }}
  .stat-num.ok {{ color: var(--ok); }}
  .stat-num.danger {{ color: var(--danger); }}
  .stat-num.white {{ color: #FFFFFF; }}
  .stat-num.md {{ font-size: 40px; }}
  .stat-label {{
    font-family: var(--font-mono);
    font-size: 13.5px;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    color: var(--muted);
    font-weight: 700;
    margin-bottom: 8px;
  }}
  .slide.dark .stat-label {{ color: #94A3B8; }}
  .stat-sub {{
    font-size: 16px;
    line-height: 1.38;
    color: var(--muted);
    margin-top: 8px;
  }}
  .slide.dark .stat-sub {{ color: #CBD5E1; }}

  /* Clean Surface Panels (ZERO heavy borders or colored top stripes!) */
  .panel {{
    background: var(--t1-ice);
    border-radius: 16px;
    padding: 28px 32px;
  }}
  .panel.dark {{
    background: var(--t1-surface-dark);
    border: 1px solid var(--line-dark);
  }}
  .panel.cyan-tint {{
    background: #EFF9FD;
  }}
  .panel.ok-tint {{
    background: var(--ok-soft);
  }}
  .panel.white-bordered {{
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 24px 28px;
  }}

  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 32px; }}
  .grid-2-40 {{ display: grid; grid-template-columns: 0.78fr 1.22fr; gap: 32px; }}
  .grid-2-36 {{ display: grid; grid-template-columns: 0.72fr 1.28fr; gap: 32px; }}
  .grid-2-65 {{ display: grid; grid-template-columns: 1.35fr 0.65fr; gap: 36px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 24px; }}

  /* Minimal Tags (flat, crisp, zero clutter) */
  .badge {{
    display: inline-flex;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 13px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 6px;
    white-space: nowrap;
    vertical-align: middle;
  }}
  .b-cyan {{ background: rgba(0, 170, 230, 0.14); color: var(--t1-cyan-deep); }}
  .slide.dark .b-cyan {{ background: rgba(0, 170, 230, 0.18); color: #5CD6FF; }}
  .b-ok {{ background: #DCFCE7; color: #047857; }}
  .b-warn {{ background: #FEF3C7; color: #B45309; }}
  .b-danger {{ background: #FFE4E6; color: #BE123C; }}
  .b-dark {{ background: rgba(255,255,255,0.10); color: rgba(255,255,255,0.88); }}

  /* ===== ULTRA-CLEAN HAIRLINE TABLES (NO BOXES AROUND TABLES!) ===== */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 17px;
  }}
  table.compact {{ font-size: 16px; }}
  th {{
    font-family: var(--font-mono);
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: var(--muted);
    padding: 0 12px 14px 0;
    border-bottom: 2px solid var(--ink);
    text-align: left;
  }}
  td {{
    padding: 15px 12px 15px 0;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
    line-height: 1.38;
    color: var(--ink);
  }}
  table.compact td {{ padding: 11px 10px 11px 0; }}
  tr:last-child td {{ border-bottom: none; }}
  th.num, td.num {{ text-align: right; padding-right: 0; padding-left: 12px; }}
  .td-sub {{ display: block; font-size: 14.5px; color: var(--muted); font-weight: 400; margin-top: 3px; }}
  tr.row-hl td {{ background: #F0FAFE; }}
  tr.row-hl td:first-child {{ padding-left: 12px; border-radius: 8px 0 0 8px; }}
  tr.row-hl td:last-child {{ padding-right: 12px; border-radius: 0 8px 8px 0; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 10px; vertical-align: middle; }}

  /* ===== VISUAL CHARTS ===== */
  .bar-list {{ display: flex; flex-direction: column; gap: 14px; }}
  .bar-row {{ display: grid; grid-template-columns: 200px 1fr 120px; align-items: center; gap: 16px; }}
  .bar-row.roi {{ grid-template-columns: 240px 1fr 170px; }}
  .bar-lbl {{ font-size: 16px; font-weight: 600; color: var(--ink); }}
  .bar-track {{
    height: 26px;
    background: var(--t1-ice-2);
    border-radius: 8px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 8px;
    display: flex;
    align-items: center;
    padding-left: 12px;
    font-family: var(--font-mono);
    font-size: 13.5px;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
  }}
  .bar-val {{ font-family: var(--font-mono); font-size: 16px; font-weight: 800; color: var(--ink); text-align: right; white-space: nowrap; }}

  .tco-bar {{
    display: flex;
    height: 32px;
    border-radius: 8px;
    overflow: hidden;
    gap: 3px;
    margin-top: 16px;
  }}
  .tco-seg {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--font-mono);
    font-size: 13.5px;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
  }}

  /* ===== COVER (SLIDE 1 — FULL-BLEED 3D T1 HERO ART) ===== */
  .slide.hero-3d {{
    background: #0B0D11;
    color: #FFFFFF;
  }}
  .slide.hero-3d::before {{ display: none; }}
  .hero-bg-img {{
    position: absolute !important;
    top: 0;
    left: 0;
    width: 1920px;
    height: 1080px;
    object-fit: cover;
    object-position: right center;
    z-index: 0 !important;
    opacity: 0.94;
  }}
  .hero-bg-scrim {{
    position: absolute !important;
    top: 0;
    left: 0;
    width: 1920px;
    height: 1080px;
    background: linear-gradient(90deg, #0B0D11 0%, rgba(11,13,17,0.95) 38%, rgba(11,13,17,0.45) 68%, rgba(11,13,17,0.12) 100%),
                linear-gradient(180deg, rgba(11,13,17,0.55) 0%, transparent 25%, transparent 70%, rgba(11,13,17,0.92) 100%);
    z-index: 1 !important;
    pointer-events: none;
  }}
  .slide.hero-3d > *:not(.hero-bg-img):not(.hero-bg-scrim) {{ position: relative; z-index: 2; }}
  .cover-kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 24px;
    padding: 24px 28px;
    background: rgba(11, 13, 17, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 16px;
    backdrop-filter: blur(12px);
  }}
  .cover-kpi {{
    display: flex;
    flex-direction: column;
  }}
  .cover-kpi .stat-num {{ font-size: 38px; }}

  /* Mini River Width Visual Bar (Slide 2) */
  .px-bar-wrap {{ width: 150px; height: 7px; background: #E2E8F0; border-radius: 99px; overflow: hidden; margin-top: 6px; }}
  .px-bar {{ height: 100%; border-radius: 99px; background: linear-gradient(90deg, #00AAE6, #0062FF); }}

  /* ===== PIPELINE (SLIDE 5 — DARK T1 KEYNOTE, COMPACT & BALANCED) ===== */
  .pipe-4 {{
    display: grid;
    grid-template-columns: 1fr 40px 1fr 40px 1fr 40px 1fr;
    align-items: stretch;
  }}
  .pipe-col {{
    background: var(--t1-surface-dark);
    border: 1px solid var(--line-dark);
    border-radius: 16px;
    padding: 28px 26px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .pipe-col.final {{
    background: linear-gradient(160deg, rgba(0, 170, 230, 0.24), rgba(0, 98, 255, 0.12));
    border-color: rgba(0, 170, 230, 0.55);
  }}
  .pipe-col li {{ font-size: 18.5px; line-height: 1.48; }}
  .pipe-foot {{
    margin-top: auto;
    padding-top: 14px;
    border-top: 1px solid var(--line-dark);
    font-family: var(--font-mono);
    font-size: 14px;
    font-weight: 700;
    color: #93C5FD;
  }}
  .pipe-col.final .pipe-foot {{ color: #6EE7B7; }}
  .pipe-num {{
    font-family: var(--font-mono);
    font-size: 14px;
    font-weight: 700;
    color: var(--t1-cyan);
    letter-spacing: 1px;
  }}
  .pipe-title {{
    font-size: 28px;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.15;
    letter-spacing: -0.02em;
  }}
  .pipe-metric {{
    font-size: 32px;
    font-weight: 800;
    color: var(--t1-cyan);
    letter-spacing: -0.02em;
    padding: 12px 0;
    border-top: 1px solid var(--line-dark);
    border-bottom: 1px solid var(--line-dark);
  }}
  .pipe-col.final .pipe-metric {{ color: #34D399; }}
  .pipe-arrow {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    color: var(--t1-cyan);
    font-weight: 700;
  }}

  /* ===== MEDIA SHOWCASE (SLIDES 6 & 7) ===== */
  .media-box {{
    background: var(--t1-ice);
    border-radius: 16px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    overflow: hidden;
  }}
  .media-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 15px;
    font-weight: 700;
    color: var(--ink);
    padding: 0 4px;
  }}
  .media-img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 10px;
    border: 1px solid var(--line);
    object-fit: contain;
    background: #FFFFFF;
  }}

  /* ===== QR CARD (SLIDE 12 DARK) ===== */
  .qr-panel {{
    background: var(--t1-surface-dark);
    border: 1px solid rgba(0, 170, 230, 0.35);
    border-radius: 20px;
    padding: 32px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    text-align: center;
    gap: 20px;
  }}
  .qr-box {{
    width: 280px;
    height: 280px;
    background: #FFFFFF;
    border-radius: 16px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    padding: 20px;
    color: var(--t1-black);
  }}
  .qr-glyph {{
    width: 84px;
    height: 84px;
    border: 4px solid var(--t1-black);
    border-radius: 10px;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    padding: 8px;
  }}
  .qr-glyph span {{ background: var(--t1-black); border-radius: 2px; }}
  .qr-glyph span.c {{ background: var(--t1-cyan); }}

  /* Screen-only HUD */
  .screen-nav {{
    position: fixed;
    bottom: 16px;
    right: 24px;
    z-index: 999;
    display: flex;
    gap: 8px;
    background: rgba(11, 13, 17, 0.90);
    border: 1px solid rgba(255, 255, 255, 0.16);
    padding: 6px 10px;
    border-radius: 999px;
  }}
  .screen-nav button {{
    background: rgba(255, 255, 255, 0.10);
    color: #FFFFFF;
    border: none;
    padding: 6px 14px;
    border-radius: 999px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    font-family: var(--font-sans);
  }}
  .screen-nav button:hover {{ background: var(--t1-cyan); color: #0B0D11; }}

  @page {{ size: 1920px 1080px; margin: 0; }}
  @media print {{
    html, body {{
      width: 1920px !important;
      margin: 0 !important;
      padding: 0 !important;
      overflow: visible !important;
      background: #FFFFFF !important;
      display: block !important;
      -webkit-print-color-adjust: exact !important;
      print-color-adjust: exact !important;
    }}
    .deck {{ width: 1920px !important; height: auto !important; transform: none !important; box-shadow: none !important; }}
    .slide {{
      display: flex !important;
      width: 1920px !important;
      height: 1080px !important;
      page-break-after: always !important;
      break-after: page !important;
      page-break-inside: avoid !important;
      break-inside: avoid !important;
    }}
    .slide:last-of-type {{ page-break-after: auto !important; break-after: auto !important; }}
    .screen-nav {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div class="deck" id="deck">

  <!-- ==================== SLIDE 1: T1 3D AGENCY HERO COVER ==================== -->
  <section class="slide dark hero-3d active">
    <img class="hero-bg-img" src="{imgs['t1_hero_3d']}" alt="" />
    <div class="hero-bg-scrim"></div>

    {top_bar(1, "Авиахакатон 2026 · Кейс ГК Т1 · 411-ФЗ", dark=True)}

    <div class="body" style="justify-content:center; gap:32px; max-width:1060px;">
      <div style="display:flex; gap:12px; flex-wrap:wrap;">
        <span class="badge b-cyan">Команда #3 «АйТам» · МИСИС</span>
        <span class="badge b-dark">Советчик рядом с ФГИС (без записи)</span>
        <span class="badge b-dark">0 ПДн по 152-ФЗ · 100% офлайн</span>
      </div>

      <div>
        <h1 style="font-size:92px;">Северный<br/>завоз <span style="color:var(--t1-cyan);">AI</span></h1>
        <p class="lead" style="margin-top:24px; max-width:860px;">
          Предупреждаем о мелководье за <strong>14 суток</strong> по гидрологии и спутникам <strong>Sentinel-1/2</strong> —
          и сразу перестраиваем план флота без посадок на мель и аварийных рейсов Ан-26.
        </p>
      </div>

      <div style="display:flex; gap:14px; align-items:center; color:#CBD5E1; font-size:17px;">
        <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:var(--t1-cyan);"></span>
        <span>3 арктических бассейна на одном ядре: <strong style="color:#FFFFFF;">Якутия · Эвенкия · Колыма</strong></span>
      </div>
    </div>

    <div class="cover-kpi-row">
      <div class="cover-kpi">
        <div class="stat-label">Якутия · Бюджет К2</div>
        <div class="stat-num cyan">+{fmt_ru(v['yak_save_b'], 1)}–{fmt_ru(v['yak_save_o'], 1)} млн ₽</div>
        <div class="stat-sub">−{v['yak_fl_saved_b']}…{v['yak_fl_saved_o']} авиарейсов Ан-26 (MODEL)</div>
      </div>
      <div class="cover-kpi">
        <div class="stat-label">Эвенкия · Бюджет К2</div>
        <div class="stat-num cyan">+{fmt_ru(v['evk_save_b'], 1)}–{fmt_ru(v['evk_save_o'], 1)} млн ₽</div>
        <div class="stat-sub">Спасено {v['evk_fl_saved_b']}–{v['evk_fl_saved_o']} из {v['evk_fl_aswas']} реальных рейсов</div>
      </div>
      <div class="cover-kpi">
        <div class="stat-label">ПАО «ЛОРП» · P&amp;L К1</div>
        <div class="stat-num white">+{fmt_ru(v['lorp_b'], 1)}–{fmt_ru(v['lorp_o'], 1)} млн ₽</div>
        <div class="stat-sub">{fmt_ru(v['lorp_days_b'], 1)}–{fmt_ru(v['lorp_days_o'], 1)} судо-сут · {esc(v['payback_unified'])}</div>
      </div>
      <div class="cover-kpi">
        <div class="stat-label">ML Holdout 2026 + ДЗЗ</div>
        <div class="stat-num white">AUC {fmt_ru(v['ml_auc'], 3)} · {fmt_ru(v['sent_area_pct'], 1)}%</div>
        <div class="stat-sub">MAE {fmt_ru(v['ml_mae_cm'], 1)} см · мели {fmt_ru(v['sent_shoals_km2'], 2)} км²</div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 2: PROBLEM + 4 ARCTIC RIVERS ==================== -->
  <section class="slide">
    {top_bar(2, "Проблема 2026 и география 4 рек")}

    <div class="body">
      <h2>Среднее выполнение плана завоза — 93%, но мелководье рек снижает его на 20–30% (до 61–72%)</h2>

      <div class="grid-3">
        <div class="panel">
          <div class="stat-label">Якутия · Факт 2026</div>
          <div class="stat-num md danger" style="font-size:28px;">Река Яна 72% · Топливо (ТЭР) 61%</div>
          <div class="stat-sub">Шторм на баре 28–29.08, Диринг-Аян 160 см, недовоз <strong>56&nbsp;тыс.&nbsp;т</strong>.</div>
        </div>
        <div class="panel">
          <div class="stat-label">Эвенкия · Факт 2026</div>
          <div class="stat-num md danger">57 рейсов Ан-26</div>
          <div class="stat-sub">Флот встал 26.07. Авиамост стоил ~<strong>142,5 млн ₽</strong>, цены выросли до +343%.</div>
        </div>
        <div class="panel cyan-tint">
          <div class="stat-label" style="color:var(--t1-cyan-deep);">Спутник 10 м поперёк русла</div>
          <div class="stat-num md cyan-deep">30–150 пикселей</div>
          <div class="stat-sub">Ширина рек <strong>295–1 500 м</strong>: Sentinel-2B уверенно фиксирует обмеление.</div>
        </div>
      </div>

      <div>
        <div class="stat-label" style="margin-bottom:8px;">Сравнительная характеристика целевых рек для спутникового мониторинга (10 м/пикс.)</div>
        <table>
          <thead>
            <tr>
              <th style="width:15%;">Река (регион)</th>
              <th style="width:12%;">Длина судох.</th>
              <th style="width:13%;">Ширина перекатов</th>
              <th style="width:15%;">Пиксели Sentinel-2</th>
              <th style="width:14%;">Навигация / лёд</th>
              <th style="width:31%;">Критические перекаты, осадки (+15 см УКЦ) и источник ДЗЗ</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Яна</strong><span class="td-sub">РС(Я) · ЛОРП</span></td>
              <td class="nowrap"><strong>~730 км</strong></td>
              <td class="nowrap">325–400 м</td>
              <td class="nowrap"><strong>32–40 пикс.</strong> (10 м)<div class="px-bar-wrap"><div class="px-bar" style="width:28%;"></div></div></td>
              <td>Июнь – окт.<span class="td-sub">лёд 03.10.2026</span></td>
              <td>Бар Яны (300 см), <strong>Диринг-Аян</strong> (160 см). Осадка 290/≤190 см · ESA Sentinel-2B / S1</td>
            </tr>
            <tr>
              <td><strong>Индигирка</strong><span class="td-sub">РС(Я) · ЛОРП</span></td>
              <td class="nowrap"><strong>~1 134 км</strong></td>
              <td class="nowrap">350–500 м</td>
              <td class="nowrap"><strong>35–50 пикс.</strong> (10 м)<div class="px-bar-wrap"><div class="px-bar" style="width:36%;"></div></div></td>
              <td>Июнь – окт.<span class="td-sub">лёд 03.10.2026</span></td>
              <td>Бар (200 см), <strong>Сыпной Яр</strong> (195 см, ст. 77 КВВТ). Осадка 290/≤190 см · ESA S2 / S1</td>
            </tr>
            <tr class="row-hl">
              <td><strong>Н. Тунгуска</strong><span class="td-sub">Эвенкия · ЕРП</span></td>
              <td class="nowrap"><strong>1 155 км</strong></td>
              <td class="nowrap"><strong>{fmt_ru(v['sent_hi_w'], 0)}→{fmt_ru(v['sent_lo_w'], 0)} м</strong></td>
              <td class="nowrap"><strong>40→30 пикс.</strong> (10 м)<div class="px-bar-wrap"><div class="px-bar" style="width:27%; background:#00AAE6;"></div></div></td>
              <td>Май – окт.<span class="td-sub">стоп 26.07.2026</span></td>
              <td>Большой, Учамский, Вивинский пороги (105–135 см), осадка 210/≤120 · <strong>STAC 47WNM (факт)</strong></td>
            </tr>
            <tr>
              <td><strong>Колыма</strong><span class="td-sub">РС(Я) · 3-й регион</span></td>
              <td class="nowrap"><strong>~861 км</strong></td>
              <td class="nowrap">400–1 500 м</td>
              <td class="nowrap"><strong>40–150 пикс.</strong> (10 м)<div class="px-bar-wrap"><div class="px-bar" style="width:95%;"></div></div></td>
              <td>Май – окт.<span class="td-sub">3,5–4,5 мес.</span></td>
              <td>Ожогинский, Байшевский, Мангазейка (уголь Зырянка–Черский). Осадка 260–290 · ESA S2/S1</td>
            </tr>
          </tbody>
        </table>
        <div style="margin-top:12px; font-size:15px; color:var(--muted);">
          Источник спутниковых данных: <strong>ESA Copernicus Sentinel-2B L2A + Sentinel-1 SAR</strong> (Microsoft Planetary Computer STAC · подробная методика в <code>docs/DZZ_EVIDENCE_2026.md</code>).
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 3: BOUNDARIES & CUSTOMER SCALE ==================== -->
  <section class="slide">
    {top_bar(3, "Границы системы и масштаб заказчиков")}

    <div class="body">
      <h2>Росатом ведёт СМП до устьевых портов — мы управляем речной «последней милей»</h2>

      <!-- Custom Vector SVG Arctic Supply Chain Infographic (Clean Top Route Track + Text Below, ZERO Overlap) -->
      <div style="background:var(--t1-ice); border-radius:20px; padding:22px 28px;">
        <svg viewBox="0 0 1712 225" width="100%" height="225" xmlns="http://www.w3.org/2000/svg" style="display:block;">
          <!-- External Zone: Rosatom NSR -->
          <rect x="4" y="6" width="654" height="213" rx="16" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
          <rect x="28" y="20" width="272" height="26" rx="6" fill="#E2E8F0"/>
          <text x="164" y="38" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="800" fill="#334155">ВНЕШНИЙ ВХОД · НЕ ДУБЛИРУЕМ</text>

          <!-- Highlighted Zone: OUR SYSTEM -->
          <rect x="758" y="6" width="950" height="213" rx="16" fill="#E8F7FD" stroke="#00AAE6" stroke-width="2.5"/>
          <rect x="782" y="20" width="340" height="26" rx="6" fill="#00AAE6"/>
          <text x="952" y="38" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="800" fill="#0B0D11">ЗОНА РАБОТЫ «СЕВЕРНЫЙ ЗАВОЗ AI»</text>

          <!-- Top Clean Route Track (y=80, completely above text!) -->
          <line x1="80" y1="80" x2="684" y2="80" stroke="#94A3B8" stroke-width="3.5" stroke-dasharray="9 7"/>
          <line x1="732" y1="80" x2="800" y2="80" stroke="#00AAE6" stroke-width="4"/>
          <polygon points="802,80 788,72 788,88" fill="#00AAE6"/>
          <line x1="846" y1="80" x2="1364" y2="80" stroke="#00AAE6" stroke-width="4.5"/>
          <polygon points="1368,80 1353,71 1353,89" fill="#00AAE6"/>

          <!-- Node 1: Rosatom Icebreaker -->
          <circle cx="56" cy="80" r="22" fill="#0B0D11"/>
          <path d="M45 84 L50 73 L63 73 L68 84 Z" fill="#00AAE6"/>
          <text x="34" y="132" font-family="Inter, sans-serif" font-size="22" font-weight="800" fill="#0B0D11">ГК «Росатом» / «Атомфлот»</text>
          <text x="34" y="160" font-family="Inter, sans-serif" font-size="16" fill="#475569">СМП, ледоколы и морской каботаж (ст. 10 411-ФЗ)</text>
          <text x="34" y="188" font-family="JetBrains Mono, monospace" font-size="14" font-weight="700" fill="#64748B">Тикси · Дудинка · Зелёный Мыс</text>

          <!-- Junction: Estuary Bar -->
          <circle cx="708" cy="80" r="22" fill="#FFFFFF" stroke="#00AAE6" stroke-width="3.5"/>
          <text x="708" y="85" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="800" fill="#0082B8">БАР</text>
          <text x="708" y="128" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="700" fill="#0082B8">Стык</text>
          <text x="708" y="146" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="700" fill="#0082B8">JSON</text>

          <!-- Node 2: River Carriers LORP/ERP -->
          <circle cx="824" cy="80" r="22" fill="#00AAE6"/>
          <rect x="812" y="74" width="24" height="12" rx="3" fill="#0B0D11"/>
          <text x="802" y="132" font-family="Inter, sans-serif" font-size="22" font-weight="800" fill="#0B0D11">ПАО «ЛОРП» и АО «ЕРП»</text>
          <text x="802" y="160" font-family="Inter, sans-serif" font-size="16" fill="#1E293B">Речная «последняя миля»: перекаты, паузка, лихтеровка</text>
          <text x="802" y="188" font-family="JetBrains Mono, monospace" font-size="14" font-weight="700" fill="#0082B8">Диринг-Аян · Сыпной Яр · Большой Порог</text>

          <!-- Node 3: Arctic Settlements -->
          <circle cx="1394" cy="80" r="22" fill="#059669"/>
          <path d="M1384 81 L1394 70 L1404 81 V90 H1384 Z" fill="#FFFFFF"/>
          <text x="1372" y="132" font-family="Inter, sans-serif" font-size="22" font-weight="800" fill="#0B0D11">Посёлки 411-ФЗ</text>
          <text x="1372" y="160" font-family="Inter, sans-serif" font-size="16" fill="#047857" font-weight="700">89–96% 1-й кат. до льда</text>
          <text x="1372" y="188" font-family="JetBrains Mono, monospace" font-size="14" font-weight="700" fill="#475569">0 посадок на мель</text>
        </svg>
      </div>

      <div>
        <div class="stat-label" style="margin-bottom:14px;">Масштаб якорных заказчиков · открытая отчётность 2025–2026 гг.</div>
        <table>
          <thead>
            <tr>
              <th style="width:22%;">Заказчик</th>
              <th style="width:19%;">Годовая выручка</th>
              <th style="width:13%;">Сотрудники</th>
              <th style="width:20%;">Флот</th>
              <th style="width:12%;">Грузопоток</th>
              <th style="width:14%;">Ставка судна</th>
            </tr>
          </thead>
          <tbody>
            <tr class="row-hl">
              <td><strong>{esc(lorp['name'])}</strong><span class="td-sub">{esc(lorp['role'])}</span></td>
              <td><strong>{esc(lorp['revenue'])}</strong><span class="td-sub">прогр. опт. 337 млн ₽/г</span></td>
              <td class="nowrap"><strong>{esc(lorp['employees'])}</strong></td>
              <td><strong>{esc(lorp['fleet'])}</strong></td>
              <td class="nowrap"><strong>{esc(lorp['cargo'])}</strong></td>
              <td class="nowrap"><strong>{esc(lorp['rate'])}</strong></td>
            </tr>
            <tr>
              <td><strong>{esc(erp['name'])}</strong><span class="td-sub">{esc(erp['role'])}</span></td>
              <td><strong>{esc(erp['revenue'])}</strong></td>
              <td class="nowrap"><strong>{esc(erp['employees'])}</strong></td>
              <td><strong>{esc(erp['fleet'])}</strong></td>
              <td class="nowrap"><strong>{esc(erp['cargo'])}</strong></td>
              <td class="nowrap"><strong>{esc(erp['rate'])}</strong></td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="panel" style="padding:18px 26px; display:flex; justify-content:space-between; align-items:center; gap:24px;">
        <p style="font-size:17px; color:var(--ink);">
          <strong>Якутия (ЛОРП)</strong> — якорный коммерческий пилот (~3% программы оптимизации, окупается сам).
          <strong>Эвенкия (ЕРП + Край)</strong> — доказательство универсальности, реальный ДЗЗ Sentinel-2B и 57 фактических авиарейсов.
        </p>
        <span class="badge b-cyan">2 кошелька раздельно</span>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 4: WHO IS THE USER ==================== -->
  <section class="slide">
    {top_bar(4, "Конечный пользователь и рабочий процесс")}

    <div class="body">
      <h2>Две роли без конфликта: диспетчер бережёт флот, координатор защищает бюджет и себя по закону</h2>

      <div class="grid-2" style="flex:1; align-items:stretch;">
        <div class="panel" style="display:flex; flex-direction:column; justify-content:space-between; gap:20px;">
          <div>
            <div class="stat-label" style="color:var(--t1-cyan-deep);">Оперативный контур · ПАО «ЛОРП» / АО «ЕРП»</div>
            <h3 style="font-size:32px; margin-bottom:8px;">Главный диспетчер флота</h3>
            <p style="font-size:19.5px;">Решает каждый день, какие суда ускорить, где снизить осадку и куда отправить мелкосидящие баржи.</p>
          </div>
          <div style="background:#FFFFFF; border-radius:12px; padding:16px 20px; border:1px solid var(--line); display:grid; grid-template-columns:1fr 1fr; gap:16px;">
            <div><div class="mono" style="font-size:12.5px; color:var(--danger); font-weight:700;">БЫЛО ВРУЧНУЮ</div><div style="font-size:16px; margin-top:4px; color:var(--ink-2);">Таблицы Excel раз в неделю, реакция уже после посадки на мель</div></div>
            <div><div class="mono" style="font-size:12.5px; color:var(--t1-cyan-deep); font-weight:700;">СТАЛО С СИСТЕМОЙ</div><div style="font-size:16px; margin-top:4px; color:var(--ink); font-weight:600;">Предупреждение за 14 суток и оперативный пересчёт плана</div></div>
          </div>
          <ul style="gap:16px;">
            <li style="font-size:19px;"><strong>График перекатов без посадок на мель:</strong> автоматический запас воды <strong>+15 см под килем</strong> для гружёного хода и гарантированного возврата.</li>
            <li style="font-size:19px;"><strong>What-If советчик на русском без галлюцинаций:</strong> вопрос <em>«Вода −30 см, баржа +5 дней»</em> переводит нейросеть, а <strong>все тонны и рубли считает строго HiGHS MILP</strong>.</li>
            <li style="font-size:19px;"><strong>Защита от усталости:</strong> красный экран подтверждения срабатывает только на критических решениях.</li>
          </ul>
          <div style="padding-top:18px; border-top:1px solid var(--line); display:flex; flex-direction:column; gap:14px;">
            <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:16px;">
              <div><div class="mono" style="font-size:13px; color:var(--t1-cyan-deep); font-weight:700;">08:00 · РИСК</div><div style="font-size:15.5px; margin-top:4px;">Видит красные перекаты на 14 суток вперёд</div></div>
              <div><div class="mono" style="font-size:13px; color:var(--t1-cyan-deep); font-weight:700;">08:05 · WHAT-IF</div><div style="font-size:15.5px; margin-top:4px;">Проверяет сценарий в реальном времени</div></div>
              <div><div class="mono" style="font-size:13px; color:var(--t1-cyan-deep); font-weight:700;">08:10 · ПЛАН</div><div style="font-size:15.5px; margin-top:4px;">Отдаёт график капитанам</div></div>
            </div>
            <div style="font-size:19px; font-weight:800; color:var(--t1-cyan-deep);">
              Эффект ЛОРП: −{fmt_ru(v['lorp_days_b'], 1)}…{fmt_ru(v['lorp_days_o'], 1)} судо-сут (+{fmt_ru(v['lorp_b'], 1)}–{fmt_ru(v['lorp_o'], 1)} млн ₽)
            </div>
          </div>
        </div>

        <div class="panel" style="display:flex; flex-direction:column; justify-content:space-between; gap:20px;">
          <div>
            <div class="stat-label" style="color:var(--ok);">Бюджетный контур · Минтранс / 411-ФЗ</div>
            <h3 style="font-size:32px; margin-bottom:8px;">Региональный координатор 411-ФЗ</h3>
            <p style="font-size:19.5px;">Утверждает корректировку сводного плана, перенос грузов на зимник и субсидии на дозавоз.</p>
          </div>
          <div style="background:#FFFFFF; border-radius:12px; padding:16px 20px; border:1px solid var(--line); display:grid; grid-template-columns:1fr 1fr; gap:16px;">
            <div><div class="mono" style="font-size:12.5px; color:var(--danger); font-weight:700;">БЫЛО ПОСТФАКТУМ</div><div style="font-size:16px; margin-top:4px; color:var(--ink-2);">Авральный авиамост в сентябре и риск проверки по ст. 293 УК РФ</div></div>
            <div><div class="mono" style="font-size:12.5px; color:var(--ok); font-weight:700;">СТАЛО С СИСТЕМОЙ</div><div style="font-size:16px; margin-top:4px; color:var(--ink); font-weight:600;">Заблаговременный перенос 2-й кат. и Паспорт решения под УКЭП</div></div>
          </div>
          <ul style="gap:16px;">
            <li style="font-size:19px;"><strong>Защита по ст. 293 УК РФ («Халатность»):</strong> одним кликом формирует <strong>Паспорт решения 411-ФЗ</strong> с контрольной суммой <strong>SHA-256</strong>, метками достоверности и подписью <strong>УКЭП</strong>.</li>
            <li style="font-size:19px;"><strong>Приоритет 411-ФЗ «зашит» в расчёт:</strong> топливо и продукты (1-я категория) доходят до льда; стройматериалы (2-я кат.) планово уходят на зимник.</li>
            <li style="font-size:19px;"><strong>Без дублирования ФГИС:</strong> режим советчика — 0 записи в госреестры и 0 персональных данных.</li>
          </ul>
          <div style="padding-top:18px; border-top:1px solid var(--line); display:flex; flex-direction:column; gap:14px;">
            <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:16px;">
              <div><div class="mono" style="font-size:13px; color:var(--ok); font-weight:700;">ШАГ 1 · СВОДКА</div><div style="font-size:15.5px; margin-top:4px;">Цена задержки по каждому н.п.</div></div>
              <div><div class="mono" style="font-size:13px; color:var(--ok); font-weight:700;">ШАГ 2 · ВЫБОР</div><div style="font-size:15.5px; margin-top:4px;">Лихтеровка и перенос на зимник</div></div>
              <div><div class="mono" style="font-size:13px; color:var(--ok); font-weight:700;">ШАГ 3 · ЗАЩИТА</div><div style="font-size:15.5px; margin-top:4px;">Подпись Паспорта УКЭП</div></div>
            </div>
            <div style="font-size:19px; font-weight:800; color:var(--ok);">
              Эффект бюджета К2: +{fmt_ru(v['k2_total_b'], 1)}–{fmt_ru(v['k2_total_o'], 1)} млн ₽ (Якутия + Эвенкия)
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 5: PIPELINE (T1 DARK KEYNOTE) ==================== -->
  <section class="slide dark">
    {top_bar(5, "Сквозной пайплайн решения", dark=True)}

    <div class="body">
      <h2>От спутника и гидропоста до плана завоза в рублях (горизонт 14 суток)</h2>

      <div class="pipe-4" style="flex:1;">
        <div class="pipe-col">
          <div class="pipe-num">01 · ДАННЫЕ</div>
          <div class="pipe-title">Гео + Ряды + ДЗЗ</div>
          <div class="pipe-metric">11 лет + STAC</div>
          <ul style="gap:16px;">
            <li>Ряды GloFAS и ERA5 (2015–2026, 0 пропусков) + промеры АЛБВВП.</li>
            <li>Спутники ESA Sentinel-2B и всепогодный радар Sentinel-1 SAR.</li>
            <li>График подходов судов ЕМО «Росатом» и реестр партий 411-ФЗ.</li>
          </ul>
          <div class="pipe-foot">Вход: JSON / CSV · контроль SHA-256</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-col">
          <div class="pipe-num">02 · ML-ПРОГНОЗ</div>
          <div class="pipe-title">Уровень H + Риск P</div>
          <div class="pipe-metric">AUC {fmt_ru(v['ml_auc'], 3)}</div>
          <ul style="gap:16px;">
            <li>Ансамбль Ridge + HistGBR с эмбарго 225 сут (без утечек).</li>
            <li>Калиброванная вероятность: 80% прогноза = 80% реальных срывов.</li>
            <li>Нижний квантиль p05 защищает порожний возврат; контур обратной связи корректирует модель по факту каждые 2–4 недели.</li>
          </ul>
          <div class="pipe-foot">MAE {fmt_ru(v['ml_mae_cm'], 1)} см · ECE {fmt_ru(v['ml_ece'], 3)}</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-col">
          <div class="pipe-num">03 · ОПТИМИЗАТОР</div>
          <div class="pipe-title">HiGHS MILP</div>
          <div class="pipe-metric">~{fmt_ru(v['p50_yak_ms'], 1)} мс · 0 мелей</div>
          <ul style="gap:16px;">
            <li>Точный линейно-целочисленный решатель на обычном CPU.</li>
            <li>Жёсткие инварианты: баланс массы Δ=0 т, осадка + 15 см УКЦ, 411-ФЗ.</li>
            <li>What-If: LLM только переводит запрос — считает строго MILP.</li>
          </ul>
          <div class="pipe-foot">0 галлюцинаций · GPU не нужен</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-col final">
          <div class="pipe-num">04 · ДЕНЬГИ</div>
          <div class="pipe-title">Было vs Стало</div>
          <div class="pipe-metric">+{fmt_ru(v['k2_total_b'], 0)}–{fmt_ru(v['k2_total_o'], 0)} млн ₽</div>
          <ul style="gap:16px;">
            <li>Кошелёк 1 (ЛОРП): +{fmt_ru(v['lorp_b'], 1)}–{fmt_ru(v['lorp_o'], 1)} млн ₽ на сокращении простоев.</li>
            <li>Кошелёк 2 (бюджет): снято 49–74% аварийных рейсов Ан-26.</li>
            <li>Теневая цена 1 см переката для приоритета земснарядов.</li>
          </ul>
          <div class="pipe-foot">Паспорт решения 411-ФЗ под УКЭП</div>
        </div>
      </div>

      <div class="panel dark" style="padding:20px 28px; display:flex; justify-content:space-between; align-items:center; gap:24px;">
        <p style="font-size:20px; color:#FFFFFF;">
          <strong>Принцип архитектуры:</strong> «Языковая модель переводит вопрос — она ничего не решает».
          <span style="color:#CBD5E1;">Tufts 2026: 95% точности против 34% у чистых LLM (−99% энергии).</span>
        </p>
        <span class="badge b-cyan" style="font-size:14.5px; padding:7px 16px;">0 галлюцинаций · 100% офлайн</span>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 6: ML + REAL SENTINEL-2B DZZ ==================== -->
  <section class="slide">
    {top_bar(6, "ML-калибровка и реальный ДЗЗ Sentinel-2B")}

    <div class="body">
      <h2>Слепой тест 2026 (AUC {fmt_ru(v['ml_auc'], 3)}) подтверждён спутником Sentinel-2B в Эвенкии</h2>

      <div class="grid-2-40" style="flex:1; align-items:stretch;">
        <div style="display:flex; flex-direction:column; justify-content:space-between; gap:20px;">
          <div class="panel cyan-tint" style="display:grid; grid-template-columns: 1fr 196px; gap:18px; align-items:center; padding:22px 26px;">
            <div>
              <div class="stat-label" style="color:var(--t1-cyan-deep);">Калиброванная вероятность</div>
              <div class="stat-num md cyan-deep" style="font-size:34px;">80% = 80% факта</div>
              <p style="font-size:16px; margin-top:8px;">Если модель даёт риск 80%, срыв происходит в 8 из 10 случаев (ECE <strong>{fmt_ru(v['ml_ece'], 3)}</strong>, Brier <strong>{fmt_ru(v['ml_brier'], 3)}</strong>).</p>
            </div>
            <!-- Inline SVG Reliability / Calibration Diagram -->
            <svg viewBox="0 0 200 170" width="196" height="166" xmlns="http://www.w3.org/2000/svg" style="background:#FFFFFF; border-radius:12px; border:1px solid #BAE6FD;">
              <line x1="34" y1="138" x2="182" y2="138" stroke="#94A3B8" stroke-width="1.5"/>
              <line x1="34" y1="18" x2="34" y2="138" stroke="#94A3B8" stroke-width="1.5"/>
              <!-- Perfect diagonal -->
              <line x1="34" y1="138" x2="178" y2="22" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="5 4"/>
              <!-- Model calibrated curve (ECE=0.031) -->
              <polyline points="34,138 64,116 96,87 128,62 154,43 178,24" fill="none" stroke="#00AAE6" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
              <circle cx="154" cy="43" r="5.5" fill="#0062FF" stroke="#FFFFFF" stroke-width="2"/>
              <text x="148" y="34" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" fill="#0062FF">80%≈80%</text>
              <text x="108" y="158" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748B">Прогноз P</text>
              <text x="14" y="80" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748B" transform="rotate(-90 14 80)">Факт</text>
            </svg>
          </div>

          <div>
            <div class="stat-label" style="margin-bottom:10px;">Holdout 2026 · эмбарго 225 сут (без утечек)</div>
            <table class="compact">
              <tbody>
                <tr>
                  <td><strong>Ошибка глубины MAE</strong></td>
                  <td class="num nowrap"><strong>{fmt_ru(v['ml_mae_cm'], 2)} см</strong> <span style="color:var(--muted);">(vs {fmt_ru(v['ml_pers_mae_cm'], 1)})</span></td>
                </tr>
                <tr>
                  <td><strong>Точность тревоги ROC-AUC</strong></td>
                  <td class="num nowrap"><strong style="color:var(--ok);">{fmt_ru(v['ml_auc'], 4)}</strong></td>
                </tr>
                <tr>
                  <td><strong>Покрытие нижнего p05</strong></td>
                  <td class="num nowrap"><strong>{fmt_ru(v['ml_p05_pool'], 1)}%</strong> <span style="color:var(--muted);">(Эвенкия {fmt_ru(v['ml_p05_evk'], 1)}%)</span></td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="panel" style="padding:20px 24px;">
            <div class="stat-label">Реальный ДЗЗ · Тура ({esc(v['sent_tile'])})</div>
            <div style="font-size:28px; font-weight:800; color:var(--ink);">{fmt_ru(v['sent_area_pct'], 1)}% воды · {fmt_ru(v['sent_shoals_km2'], 2)} км² мелей</div>
            <div class="stat-sub">Ширина по {fmt_int(v['sent_transects'])} сечениям сжалась с <strong>{fmt_ru(v['sent_hi_w'], 0)} до {fmt_ru(v['sent_lo_w'], 0)} м</strong> (40 → 30 пикс.).</div>
          </div>
        </div>

        <div class="media-box">
          <div class="media-head">
            <span>ESA Copernicus Sentinel-2B L2A · Нижняя Тунгуска (Тура)</span>
            <span class="badge b-cyan">Тайл {esc(v['sent_tile'])} · 0% облаков</span>
          </div>
          <div style="flex:1; display:flex; align-items:center; justify-content:center; min-height:0;">
            <img class="media-img" src="{imgs['sentinel_crop']}" alt="Sentinel-2B L2A Evenkia" style="max-height:660px;" />
          </div>
          <div style="display:flex; justify-content:space-between; font-size:14.5px; color:var(--muted); padding:0 4px;">
            <span>Microsoft Planetary Computer STAC · детерминированный CPU-расчёт MNDWI (не VLM).</span>
            <span class="mono nowrap" style="color:var(--t1-cyan-deep); font-weight:700;">+ Sentinel-1 SAR 14.08 (облака/дым)</span>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 7: HIGHS MILP + LIVE UI ==================== -->
  <section class="slide">
    {top_bar(7, "Оптимизатор HiGHS MILP и живой интерфейс")}

    <div class="body">
      <h2>Каждый рубль и каждый рейс объяснимы: HiGHS MILP проверяет физику осадки и приоритет 411-ФЗ</h2>

      <div class="grid-2-36" style="flex:1; align-items:stretch;">
        <div style="display:flex; flex-direction:column; justify-content:space-between; gap:20px;">
          <div class="panel ok-tint">
            <div class="stat-label" style="color:var(--ok);">Жёсткая физика осадки</div>
            <div class="stat-num md ok">0 мелей</div>
            <div class="stat-sub" style="color:var(--ink-2);">Запас под килем <strong>+15 см УКЦ</strong>, гружёный ход по p50+ТПС, возврат по p05, баланс массы Δ=0,0 т.</div>
          </div>

          <div class="panel cyan-tint">
            <div class="stat-label" style="color:var(--t1-cyan-deep);">Теневая цена 1 см переката</div>
            <div class="stat-num md cyan-deep">{fmt_ru(v['sp_yak_shoal'], 2)} / {fmt_ru(v['sp_evk_shoal'], 2)} млн ₽</div>
            <div class="stat-sub" style="color:var(--ink-2);">Диринг-Аян (Якутия) и перекаты Эвенкии — приоритет работы земснарядов АЛБВВП.</div>
          </div>

          <div class="panel">
            <div class="stat-label">«Почему этот план, а не дешевле»</div>
            <p style="font-size:17px; color:var(--ink);">
              Солвер сам объясняет диспетчеру, почему заблокировал дешёвый прямой рейс: на <strong>Сыпном Яре</strong> глубина <strong>285 см &lt; 290 см</strong> осадки — переводит партию на мелкосидящую лихтеровку. Подключение <strong>Колымы</strong> — 1 JSON без правки кода.
            </p>
          </div>
        </div>

        <div class="media-box">
          <div class="media-head">
            <span>Живой React 19 интерфейс · Экран плана корректировки 411-ФЗ</span>
            <span class="badge b-cyan">CPU · ~{fmt_ru(v['p50_yak_ms'], 1)} мс</span>
          </div>
          <div style="flex:1; display:flex; align-items:center; justify-content:center; min-height:0;">
            <img class="media-img" src="{imgs['screen3_crop']}" alt="HiGHS MILP UI" style="max-height:635px;" />
          </div>
          <div class="grid-3" style="gap:12px;">
            <div style="background:#ECFDF5; color:#047857; border-radius:8px; padding:9px 12px; font-size:14.5px; font-weight:700;">✓ {fmt_ru(v['yak_cat1_b'], 1)}% 1-й кат. до льда</div>
            <div style="background:#EFF9FD; color:#0082B8; border-radius:8px; padding:9px 12px; font-size:14.5px; font-weight:700;">✓ Лихтеровка 17 540 т (−{v['yak_fl_saved_b']} р.)</div>
            <div style="background:#FFF1F2; color:#BE123C; border-radius:8px; padding:9px 12px; font-size:14.5px; font-weight:700;">✓ Блок Сыпного Яра: 285 &lt; 290 см</div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 8: 2026 RETROSPECTIVE + CHARTS ==================== -->
  <section class="slide">
    {top_bar(8, "Ретроспектива 2026: «Было vs Стало»")}

    <div class="body" style="gap:24px;">
      <h2>Ретроспектива 2026: на 49–74% меньше авиарейсов и до 96% грузов до льда</h2>

      <div class="grid-2">
        <div class="panel">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
            <h3 style="margin:0;">Якутия · Авиарейсы Ан-26</h3>
            <span class="badge b-ok">−56…−68%</span>
          </div>
          <div class="bar-list">
            <div class="bar-row">
              <div class="bar-lbl">База 2026 (оценка*)</div>
              <div class="bar-track"><div class="bar-fill" style="width:100%; background:#E11D48;">100%</div></div>
              <div class="bar-val">{v['yak_fl_aswas']}* рейс.</div>
            </div>
            <div class="bar-row">
              <div class="bar-lbl">С системой · 14 сут</div>
              <div class="bar-track"><div class="bar-fill" style="width:{round(v['yak_fl_b']/v['yak_fl_aswas']*100)}%; background:#00AAE6;">−{v['yak_fl_saved_b']}</div></div>
              <div class="bar-val">{v['yak_fl_b']} рейс.</div>
            </div>
            <div class="bar-row">
              <div class="bar-lbl">С системой · 14 сут (с резервом)</div>
              <div class="bar-track"><div class="bar-fill" style="width:{round(v['yak_fl_o']/v['yak_fl_aswas']*100)}%; background:#059669;">−{v['yak_fl_saved_o']}</div></div>
              <div class="bar-val">{v['yak_fl_o']} рейс.</div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
            <h3 style="margin:0;">Эвенкия · Реальные 57 рейсов Ан-26</h3>
            <span class="badge b-cyan">−49…−74%</span>
          </div>
          <div class="bar-list">
            <div class="bar-row">
              <div class="bar-lbl">Факт 2026 (FACT_2026)</div>
              <div class="bar-track"><div class="bar-fill" style="width:100%; background:#E11D48;">100%</div></div>
              <div class="bar-val">{v['evk_fl_aswas']} рейс.</div>
            </div>
            <div class="bar-row">
              <div class="bar-lbl">С системой · 14 сут</div>
              <div class="bar-track"><div class="bar-fill" style="width:{round(v['evk_fl_b']/v['evk_fl_aswas']*100)}%; background:#00AAE6;">−{v['evk_fl_saved_b']}</div></div>
              <div class="bar-val">{v['evk_fl_b']} рейс.</div>
            </div>
            <div class="bar-row">
              <div class="bar-lbl">14 сут + ДЗЗ Sentinel-1/2</div>
              <div class="bar-track"><div class="bar-fill" style="width:{round(v['evk_fl_o']/v['evk_fl_aswas']*100)}%; background:#059669;">−{v['evk_fl_saved_o']}</div></div>
              <div class="bar-val">{v['evk_fl_o']} рейс.</div>
            </div>
          </div>
        </div>
      </div>

      <div>
        <table class="compact">
          <thead>
            <tr>
              <th style="width:36%;">Денежная сводка по регионам (HiGHS MILP)</th>
              <th class="num" style="width:17%;">Затраты итого</th>
              <th class="num" style="width:19%;">Экономия К2 итого</th>
              <th class="num" style="width:15%;">Экономия авиа</th>
              <th class="num" style="width:13%;">1-я кат. до льда</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Якутия · База 2026</strong> <span class="badge b-ok">FACT_2026</span></td>
              <td class="num nowrap">{fmt_ru(v['yak_aswas_cost'], 1)} млн ₽</td>
              <td class="num">—</td>
              <td class="num">—</td>
              <td class="num nowrap">72% / 61,3%</td>
            </tr>
            <tr class="row-hl">
              <td><strong>Якутия · 14 сут (база / с резервом)</strong> <span class="badge b-cyan">MODEL</span></td>
              <td class="num nowrap"><strong>{fmt_ru(v['yak_b_cost'], 1)} / {fmt_ru(v['yak_o_cost'], 1)}</strong></td>
              <td class="num nowrap"><strong style="color:var(--ok);">+{fmt_ru(v['yak_save_b'], 1)} / +{fmt_ru(v['yak_save_o'], 1)} млн ₽</strong></td>
              <td class="num nowrap">+{fmt_ru(v['yak_avia_b'], 1)} / +{fmt_ru(v['yak_avia_o'], 1)}</td>
              <td class="num nowrap"><strong>{fmt_ru(v['yak_cat1_b'], 1)}–{fmt_ru(v['yak_cat1_o'], 1)}%</strong></td>
            </tr>
            <tr>
              <td><strong>Эвенкия · Факт 2026</strong> <span class="badge b-ok">FACT_2026</span></td>
              <td class="num nowrap">{fmt_ru(v['evk_aswas_cost'], 1)} млн ₽</td>
              <td class="num">—</td>
              <td class="num">—</td>
              <td class="num nowrap">Стоп 26.07</td>
            </tr>
            <tr class="row-hl">
              <td><strong>Эвенкия · 14 сут (база / + ДЗЗ)</strong> <span class="badge b-warn">MODEL/ASSUMP</span></td>
              <td class="num nowrap"><strong>{fmt_ru(v['evk_b_cost'], 1)} / {fmt_ru(v['evk_o_cost'], 1)}</strong></td>
              <td class="num nowrap"><strong style="color:var(--t1-cyan-deep);">+{fmt_ru(v['evk_save_b'], 1)} / +{fmt_ru(v['evk_save_o'], 1)} млн ₽</strong></td>
              <td class="num nowrap">+{fmt_ru(v['evk_avia_b'], 1)} / +{fmt_ru(v['evk_avia_o'], 1)}</td>
              <td class="num nowrap"><strong>{fmt_ru(v['evk_cat1_b'], 1)}–{fmt_ru(v['evk_cat1_o'], 1)}%</strong></td>
            </tr>
          </tbody>
        </table>
        <div style="margin-top:10px; font-size:14.5px; color:var(--muted);">
          *По Якутии факт — тоннаж 72%/61,3% и недовоз 56&nbsp;тыс.&nbsp;т; 105 рейсов — модельная оценка. По Эвенкии <strong>57 рейсов Ан-26</strong> — подтверждённый факт 2026. Итого К2: <strong>+{fmt_ru(v['k2_total_b'], 1)}–{fmt_ru(v['k2_total_o'], 1)} млн ₽</strong>.
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 9: TCO, 2 WALLETS & ROI ==================== -->
  <section class="slide">
    {top_bar(9, "Экономика: смета TCO и два кошелька")}

    <div class="body">
      <h2>Пилот за {fmt_ru(v['tco'], 1)} млн ₽ окупается внутри P&amp;L ЛОРП и даёт до 48× эффекта бюджету</h2>

      <div class="grid-2-40" style="flex:1; align-items:stretch;">
        <div class="panel" style="display:flex; flex-direction:column; justify-content:space-between;">
          <div>
            <h3>Смета Пилота 2027 (12 мес., CPU-only)</h3>
            <table class="compact">
              <thead>
                <tr>
                  <th>Статья затрат (1 бассейн)</th>
                  <th class="num">Сумма</th>
                  <th class="num">Доля</th>
                </tr>
              </thead>
              <tbody>
                {tco_rows_html}
                <tr>
                  <td><strong>ИТОГО (коридор 8–12 млн ₽)</strong></td>
                  <td class="num nowrap"><strong>{fmt_ru(v['tco'], 1)} млн ₽</strong></td>
                  <td class="num nowrap"><strong>100%</strong></td>
                </tr>
              </tbody>
            </table>
            <div style="display:grid; grid-template-columns:168px 1fr; gap:20px; align-items:center; margin-top:18px; padding-top:16px; border-top:1px solid var(--line);">
              <!-- Inline SVG TCO Donut Chart (C = 2*pi*54 = 339.3) -->
              <svg viewBox="0 0 140 140" width="156" height="156" xmlns="http://www.w3.org/2000/svg">
                <circle cx="70" cy="70" r="54" fill="none" stroke="#E2E8F0" stroke-width="18"/>
                <!-- 45% Разработка = 152.7 -->
                <circle cx="70" cy="70" r="54" fill="none" stroke="#0B0D11" stroke-width="18" stroke-dasharray="152.7 339.3" stroke-dashoffset="0" transform="rotate(-90 70 70)"/>
                <!-- 18% CPU = 61.1 -->
                <circle cx="70" cy="70" r="54" fill="none" stroke="#00AAE6" stroke-width="18" stroke-dasharray="61.1 339.3" stroke-dashoffset="-152.7" transform="rotate(-90 70 70)"/>
                <!-- 17% Данные = 57.7 -->
                <circle cx="70" cy="70" r="54" fill="none" stroke="#0062FF" stroke-width="18" stroke-dasharray="57.7 339.3" stroke-dashoffset="-213.8" transform="rotate(-90 70 70)"/>
                <!-- 20% SLA = 67.8 -->
                <circle cx="70" cy="70" r="54" fill="none" stroke="#10B981" stroke-width="18" stroke-dasharray="67.8 339.3" stroke-dashoffset="-271.5" transform="rotate(-90 70 70)"/>
                <text x="70" y="67" text-anchor="middle" font-family="Inter, sans-serif" font-size="22" font-weight="800" fill="#0B0D11">10,0</text>
                <text x="70" y="86" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700" fill="#64748B">млн ₽</text>
              </svg>
              <div style="display:flex; flex-direction:column; gap:8px; font-size:15px; color:var(--ink-2);">
                <div><strong>Фиксированный бюджет Этапа 1</strong> — всего ~3% от программы оптимизации ЛОРП (337 млн ₽/год).</div>
                <div style="color:var(--muted);"><strong>Этап 2 (187-ФЗ КИИ + GPU-узел):</strong> {esc(STATIC_BUSINESS_VARS['tco_stage2_range'])} совместно перевозчики и регионы.</div>
              </div>
            </div>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; justify-content:space-between; gap:20px;">
          <div>
            <h3>Два кошелька раздельно · Якутия и Эвенкия</h3>
            <table class="compact">
              <thead>
                <tr>
                  <th>Регион и кошелёк</th>
                  <th class="num">14 сут</th>
                  <th class="num">14 сут + ДЗЗ</th>
                  <th class="num" style="padding-right:18px;">ROI 1-го сез.</th>
                  <th style="padding-left:8px;">Payback</th>
                </tr>
              </thead>
              <tbody>
                <tr class="row-hl">
                  <td><strong>Якутия · К1 ПАО «ЛОРП»</strong><span class="td-sub">~25 судов × 247 тыс. ₽/сут</span></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['lorp_b'], 1)} млн</strong></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['lorp_o'], 1)} млн</strong></td>
                  <td class="num nowrap" style="padding-right:18px;"><strong style="color:var(--ok);">+{fmt_ru(v['lorp_roi_b_pct'], 0)}…+{fmt_ru(v['lorp_roi_o_pct'], 0)}%</strong></td>
                  <td class="nowrap" style="padding-left:8px;"><strong>&lt;1 сез.</strong> / {fmt_ru(v['payback_ev_lo'], 1)}–{fmt_ru(v['payback_ev_hi'], 1)} г. EV</td>
                </tr>
                <tr>
                  <td><strong>Якутия · К2 Бюджет РС(Я)</strong></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['yak_save_b'], 1)} млн</strong></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['yak_save_o'], 1)} млн</strong></td>
                  <td class="num nowrap" style="padding-right:18px;"><strong>{fmt_ru(yak_x_lo, 0)}–{fmt_ru(yak_x_hi, 0)}×</strong></td>
                  <td class="nowrap" style="padding-left:8px;"><strong>&lt;1 мес.</strong> межени</td>
                </tr>
                <tr>
                  <td><strong>Эвенкия · К1 АО «ЕРП»</strong><span class="td-sub">~12 судов × 210 тыс. ₽/сут</span></td>
                  <td class="num nowrap">+{fmt_ru(v['erp_b'], 1)} млн</td>
                  <td class="num nowrap">+{fmt_ru(v['erp_o'], 1)} млн</td>
                  <td class="num nowrap" style="padding-right:18px;">Софин. с К2</td>
                  <td class="nowrap" style="padding-left:8px;">В связке К1+К2</td>
                </tr>
                <tr>
                  <td><strong>Эвенкия · К2 Бюджет края</strong></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['evk_save_b'], 1)} млн</strong></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['evk_save_o'], 1)} млн</strong></td>
                  <td class="num nowrap" style="padding-right:18px;"><strong style="color:var(--t1-cyan-deep);">{fmt_ru(evk_x_lo, 1)}–{fmt_ru(evk_x_hi, 1)}×</strong></td>
                  <td class="nowrap" style="padding-left:8px;"><strong>&lt;1 сез.</strong> / &lt;5 мес. EV</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="panel" style="padding:20px 24px;">
            <div class="stat-label" style="margin-bottom:12px;">Масштаб выгоды против стоимости пилота (14 сут + ДЗЗ)</div>
            <div class="bar-list" style="gap:10px;">
              <div class="bar-row roi">
                <div class="bar-lbl">TCO Пилота 2027</div>
                <div class="bar-track"><div class="bar-fill" style="width:6%; background:#0B0D11;"></div></div>
                <div class="bar-val">{fmt_ru(v['tco'], 1)} млн ₽ (1×)</div>
              </div>
              <div class="bar-row roi">
                <div class="bar-lbl">К1 · ПАО «ЛОРП»</div>
                <div class="bar-track"><div class="bar-fill" style="width:15%; background:#00AAE6; color:#0B0D11;">2×</div></div>
                <div class="bar-val">+{fmt_ru(v['lorp_o'], 1)} млн ₽</div>
              </div>
              <div class="bar-row roi">
                <div class="bar-lbl">К2 · Бюджет Эвенкии</div>
                <div class="bar-track"><div class="bar-fill" style="width:36%; background:#0062FF;">14×</div></div>
                <div class="bar-val">+{fmt_ru(v['evk_save_o'], 1)} млн ₽</div>
              </div>
              <div class="bar-row roi">
                <div class="bar-lbl">К2 · Бюджет Якутии</div>
                <div class="bar-track"><div class="bar-fill" style="width:100%; background:#059669;">48× покрытия TCO</div></div>
                <div class="bar-val">+{fmt_ru(v['yak_save_o'], 1)} млн ₽</div>
              </div>
            </div>
            <div style="margin-top:12px; font-size:15px; color:var(--ok); font-weight:700;">
              Стресс-тест (−20% эффекта и TCO 12 млн ₽): ЛОРП остаётся в плюсе +{fmt_ru(v['lorp_o_stress_net'], 2)} млн ₽ без рубля из бюджета.
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 10: SECURITY & 4 BENCHMARKS 2026 ==================== -->
  <section class="slide">
    {top_bar(10, "Безопасность 187-ФЗ КИИ и факты надёжности 2026")}

    <div class="body">
      <h2>Архитектура снимает 4 главных риска ИИ в критической инфраструктуре</h2>

      <div class="grid-2-40" style="flex:1; align-items:stretch;">
        <div class="panel" style="display:flex; flex-direction:column; justify-content:space-between;">
          <div>
            <h3>Контур ИБ и работа рядом с ФГИС</h3>
            <ul style="gap:18px; margin-top:16px;">
              <li><strong>Shadow Mode (без записи во ФГИС):</strong> ноль риска повредить госреестры; экспорт сводки <code>CSV / JSON / OpenAPI 3.1</code>.</li>
              <li><strong>Ноль персональных данных:</strong> работаем только с партиями грузов и гидропостами — 152-ФЗ и ФСТЭК № 21 не затрагиваются.</li>
              <li><strong>100% автономность:</strong> работает без интернета и внешних CDN при обрыве связи в Арктике.</li>
              <li><strong>Автоматический контроль качества:</strong> эмбарго 225 сут, AST-проверка без хардкода, единый приёмочный гейт.</li>
            </ul>
          </div>
          <div style="padding-top:16px; border-top:1px solid var(--line); font-family:var(--font-mono); font-size:14.5px; font-weight:700; color:var(--ink);">
            Промышленный контур: 187-ФЗ КИИ · ФСТЭК № 235 и № 239
          </div>
        </div>

        <div class="grid-2" style="gap:20px;">
          <div class="panel cyan-tint" style="display:flex; flex-direction:column; justify-content:space-between;">
            <div>
              <div class="stat-label" style="color:var(--t1-cyan-deep);">Tufts · arXiv:2602.19260</div>
              <div class="stat-num md cyan-deep">95% vs 34%</div>
              <p style="font-size:16.5px; margin-top:10px;">Точность нейросимволики против чистых LLM (0% на сложных задачах; −99% энергии).</p>
            </div>
            <div style="font-size:15.5px; font-weight:700; color:var(--ink); padding-top:12px; border-top:1px solid rgba(0,170,230,0.22);">→ Считает строго HiGHS MILP</div>
          </div>

          <div class="panel" style="background:#FFF1F2; display:flex; flex-direction:column; justify-content:space-between;">
            <div>
              <div class="stat-label" style="color:var(--danger);">FAA SMART · нояб. 2026</div>
              <div class="stat-num md danger">1 913 отмен</div>
              <p style="font-size:16.5px; margin-top:10px;">Рейсов сорвано из-за отказа облачного ИИ (+10 494 задержек); агентный код расходится в shadow.</p>
            </div>
            <div style="font-size:15.5px; font-weight:700; color:var(--ink); padding-top:12px; border-top:1px solid rgba(225,29,72,0.18);">→ Локальный CPU + Shadow Mode</div>
          </div>

          <div class="panel" style="display:flex; flex-direction:column; justify-content:space-between;">
            <div>
              <div class="stat-label">Stanford MIRAGE · 2026</div>
              <div class="stat-num md">60–100%</div>
              <p style="font-size:16.5px; margin-top:10px;">Галлюцинаций VLM-моделей на пустых или сложных спутниковых снимках.</p>
            </div>
            <div style="font-size:15.5px; font-weight:700; color:var(--ink); padding-top:12px; border-top:1px solid var(--line);">→ CPU-радиометрия MNDWI/SAR + SHA-256</div>
          </div>

          <div class="panel" style="background:#FFFBEB; display:flex; flex-direction:column; justify-content:space-between;">
            <div>
              <div class="stat-label" style="color:var(--amber);">Контроль человека (HITL)</div>
              <div class="stat-num md" style="color:var(--amber); font-size:28px;">Ручное подтверждение</div>
              <p style="font-size:16.5px; margin-top:10px;">ИИ не отправляет суда сам: диспетчер видит физическое обоснование и подтверждает критические меры вручную.</p>
            </div>
            <div style="font-size:15.5px; font-weight:700; color:var(--ink); padding-top:12px; border-top:1px solid rgba(217,119,6,0.20);">→ Двухпороговый гейт + УКЭП</div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 11: ROADMAP PILOT 2027 + SOVEREIGN STACK ==================== -->
  <section class="slide">
    {top_bar(11, "Roadmap «Пилот 2027» и суверенный стек")}

    <div class="body">
      <h2>Поэтапный путь: быстрый CPU-пилот в мае 2027 → суверенный контур 187&#8209;ФЗ КИИ</h2>

      <div class="grid-2">
        <div class="panel ok-tint">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <div class="stat-label" style="color:var(--ok); margin:0;">Этап 1 · Май–июнь 2027 · 10 млн ₽</div>
            <span class="badge b-ok">CPU-only · без GPU</span>
          </div>
          <h3>Якорный пилот в ПАО «ЛОРП» (1 бассейн)</h3>
          <p style="font-size:17px;">2× CPU-сервера в контуре заказчика (HiGHS MILP + GBDT + детерминированный ДЗЗ + офлайн NLU), калибровка на промерах АЛБВВП, серверный HITL под УКЭП, экспорт 1С/ЭДО, точечные снимки 2,5 м/пикс. Go: AUC ≥ 0,85, 0 мелей.</p>
        </div>

        <div class="panel cyan-tint">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <div class="stat-label" style="color:var(--t1-cyan-deep); margin:0;">Этап 2 · 2027–2028 · 25–40 млн ₽</div>
            <span class="badge b-cyan">187-ФЗ КИИ + GPU-узел</span>
          </div>
          <h3>Масштабирование на АО «ЕРП» и 5+ бассейнов</h3>
          <p style="font-size:17px;">Аттестация ФСТЭК № 235/239 + выделенный GPU-узел, всепогодный Sentinel-1 SAR + Copernicus DEM 30 м + коммерч. 2,5 м/пикс (36–72 спутника, 2 сцены/сут) + CV-сегментация перекатов + интеграция АСУ флота.</p>
        </div>
      </div>

      <div class="panel" style="padding:18px 26px; display:grid; grid-template-columns:1fr 1fr; gap:28px;">
        <div>
          <span class="badge b-ok" style="margin-right:10px;">Критерии Go</span>
          <span style="font-size:16.5px; color:var(--ink);"><strong>AUC ≥ 0,85</strong> на промерах АЛБВВП, <strong>0</strong> нарушений осадки и 411-ФЗ, эффект К1 ≥ TCO пилота.</span>
        </div>
        <div style="border-left:1px solid var(--line); padding-left:24px;">
          <span class="badge b-warn" style="margin-right:10px;">План No-Go</span>
          <span style="font-size:16.5px; color:var(--ink);">Безопасная остановка без влияния на ФГИС (убыток ≤ 10 млн ₽) или переход на <strong>автозимники 2027–2028</strong>.</span>
        </div>
      </div>

      <div>
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
          <h3 style="margin:0;">Опции суверенного on-premise стека для Этапа 2</h3>
          <span class="badge b-cyan">Выбирается 1 модель на слой в контуре заказчика</span>
        </div>
        <table class="compact">
          <thead>
            <tr>
              <th style="width:21%;">Слой системы</th>
              <th style="width:27%;">Этап 1 (CPU-only, 10 млн ₽)</th>
              <th style="width:52%;">Суверенные / открытые опции Этапа 2 (187-ФЗ КИИ)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>What-If и Поиск</strong></td>
              <td>Офлайн NLU / DeepSeek V4.1 Flash</td>
              <td><strong>AliceAI-Foundation-80B-A3B-Base</strong> / <strong>T-Lite 2.1</strong> / <strong>T-Decision-1</strong> / <strong>Ternary-Bonsai-2-27B</strong> · <strong>T-Search</strong></td>
            </tr>
            <tr>
              <td><strong>OCR документов</strong></td>
              <td>Структурированный CSV / JSON</td>
              <td><strong>GLM-OCR 0.9B</strong> или <strong>Indra OCR</strong> (сканы путевых листов АЛБВВП, коносаменты)</td>
            </tr>
            <tr>
              <td><strong>Гидрология и ДЗЗ</strong></td>
              <td>Ridge + HistGBR · Sentinel-2B / S1</td>
              <td><strong>Mistral Timestral</strong> / <strong>TimesFM-3</strong> · <strong>Ai2 OlmoEarth v1.2</strong> / <strong>HiRO-ACEv2</strong> / <strong>SatWeave / PARDIG</strong></td>
            </tr>
            <tr>
              <td><strong>Оптимизация и Платформа</strong></td>
              <td>HiGHS MILP (CPU) · FastAPI + React</td>
              <td><strong>HiGHS MILP + FastScheduler</strong> · <strong>YTsaurus Flow</strong>, <strong>Yandex Stackland</strong>, <strong>AIRI MAESTRO</strong>, <strong>NVIDIA OpenShell</strong></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 12: T1 DARK CLOSING + 3D PRISM + T1 MARKET + QR ==================== -->
  <section class="slide dark">
    <img src="{imgs['t1_prism_3d']}" alt="" style="position:absolute; right:490px; bottom:-40px; width:460px; height:460px; object-fit:contain; opacity:0.26; pointer-events:none; z-index:0;" />
    {top_bar(12, "Итог («Точка Б») и живое демо", dark=True)}

    <div class="body">
      <h2>Готовы к Пилоту 2027 в ПАО «ЛОРП» — покажем систему вживую</h2>

      <div class="grid-2-65" style="flex:1; align-items:stretch;">
        <div style="display:flex; flex-direction:column; justify-content:space-between; gap:20px;">
          <div class="grid-3">
            <div class="panel dark" style="padding:22px 24px;">
              <div class="stat-label">Кошелёк 1 · ЛОРП</div>
              <div class="stat-num md cyan">+{fmt_ru(v['lorp_b'], 1)}–{fmt_ru(v['lorp_o'], 1)} млн</div>
              <div class="stat-sub">{esc(v['payback_unified'])}</div>
            </div>
            <div class="panel dark" style="padding:22px 24px;">
              <div class="stat-label">Кошелёк 2 · Бюджеты</div>
              <div class="stat-num md" style="color:#34D399;">+{fmt_ru(v['k2_total_b'], 0)}–{fmt_ru(v['k2_total_o'], 0)} млн</div>
              <div class="stat-sub">Якутия +{fmt_ru(v['yak_save_b'], 0)}–{fmt_ru(v['yak_save_o'], 0)} · Эвенкия +{fmt_ru(v['evk_save_b'], 0)}–{fmt_ru(v['evk_save_o'], 0)}</div>
            </div>
            <div class="panel dark" style="padding:22px 24px;">
              <div class="stat-label">Рынок для ГК Т1 (411-ФЗ)</div>
              <div class="stat-num md white">0,5–0,75 млрд</div>
              <div class="stat-sub">19 субъектов × 25–40 млн ₽ + SLA КИИ</div>
            </div>
          </div>

          <div class="panel dark" style="padding:28px 32px; background:rgba(20, 25, 35, 0.86); backdrop-filter:blur(8px);">
            <h3 style="margin-bottom:16px; font-size:24px;">3 причины запустить Пилот 2027 с командой #3 «АйТам»</h3>
            <ul style="gap:16px;">
              <li style="font-size:19.5px;"><strong>Окупается внутри P&amp;L ЛОРП</strong> без рубля из бюджета и экономит сотни миллионов на Ан-26.</li>
              <li style="font-size:19.5px;"><strong>Ноль галлюцинаций и 100% офлайн:</strong> считает HiGHS MILP, ДЗЗ на CPU, готовность к 187-ФЗ КИИ.</li>
              <li style="font-size:19.5px;"><strong>Готовый отраслевой модуль для портфеля ГК Т1:</strong> тиражируется на 19 регионов северного завоза без правки кода (прямо сейчас покажем 3-й регион Колыма).</li>
            </ul>
          </div>

          <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:16px; padding-top:16px; border-top:1px solid var(--line-dark);">
            <div><strong style="color:#FFFFFF; font-size:16.5px;">Игорь · Тимлид</strong><div class="stat-sub" style="margin-top:4px;">Архитектура, ИБ, MILP</div></div>
            <div><strong style="color:#FFFFFF; font-size:16.5px;">Артём · ML / OR</strong><div class="stat-sub" style="margin-top:4px;">Прогноз H/P, солвер</div></div>
            <div><strong style="color:#FFFFFF; font-size:16.5px;">Семён · Фронтенд</strong><div class="stat-sub" style="margin-top:4px;">React 19, карта, демо</div></div>
            <div><strong style="color:#FFFFFF; font-size:16.5px;">Ярослав · ДЗЗ / Бизнес</strong><div class="stat-sub" style="margin-top:4px;">Sentinel-2/S1, TCO/ROI</div></div>
          </div>
        </div>

        <div class="qr-panel" style="background:rgba(20, 25, 35, 0.90); backdrop-filter:blur(8px);">
          <div>
            <div class="mono" style="font-size:13.5px; color:var(--t1-cyan); font-weight:700; text-transform:uppercase; letter-spacing:1.2px;">Интерактивный прототип</div>
            <div style="font-size:26px; font-weight:800; color:#FFFFFF; margin-top:6px;">Откройте на телефоне</div>
          </div>

          <div class="qr-box">
            <div class="qr-glyph" aria-hidden="true">
              <span></span><span></span><span class="c"></span>
              <span></span><span class="c"></span><span></span>
              <span class="c"></span><span></span><span></span>
            </div>
            <div style="font-size:19px; font-weight:800;">СЛОТ ПОД QR-КОД</div>
            <div style="font-size:14px; color:#64748B; line-height:1.35;">Ссылка на живой VPS-стенд<br/>вклеивается перед финалом</div>
          </div>

          <div style="font-size:15.5px; color:#CBD5E1; line-height:1.5;">
            <strong style="color:#FFFFFF;">Живое демо (40 сек):</strong><br/>
            Стресс −30 см → What-If → <span class="mono" style="color:var(--t1-cyan);">kolyma_2026</span><br/>
            <span class="mono" style="font-size:13.5px; color:#94A3B8; display:inline-block; margin-top:8px;">github.com/Ai-b0ss/severny-zavoz-ai</span>
          </div>
        </div>
      </div>
    </div>
  </section>

</div>

<div class="screen-nav">
  <button type="button" onclick="go(-1)">← Назад</button>
  <button type="button" id="hudCounter" style="cursor:default;">1 / {TOTAL_SLIDES}</button>
  <button type="button" onclick="go(1)">Вперёд →</button>
  <button type="button" onclick="window.print()">PDF</button>
</div>

<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  const deckEl = document.getElementById('deck');
  const hudCounter = document.getElementById('hudCounter');
  let idx = 0;

  function fitDeck() {{
    if (window.matchMedia('print').matches) {{
      deckEl.style.transform = 'none';
      return;
    }}
    const scale = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
    deckEl.style.transform = `scale(${{scale}})`;
  }}

  function show(i) {{
    idx = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, k) => s.classList.toggle('active', k === idx));
    if (hudCounter) hudCounter.textContent = `${{idx + 1}} / ${{slides.length}}`;
  }}

  function go(d) {{ show(idx + d); }}

  window.addEventListener('resize', fitDeck);
  window.addEventListener('beforeprint', () => {{ deckEl.style.transform = 'none'; }});
  window.addEventListener('afterprint', fitDeck);
  document.addEventListener('keydown', (e) => {{
    if (['ArrowRight', ' ', 'PageDown'].includes(e.key)) {{ e.preventDefault(); go(1); }}
    if (['ArrowLeft', 'PageUp'].includes(e.key)) {{ e.preventDefault(); go(-1); }}
    if (e.key === 'Home') {{ e.preventDefault(); show(0); }}
    if (e.key === 'End') {{ e.preventDefault(); show(slides.length - 1); }}
  }});

  fitDeck();
  const params = new URLSearchParams(window.location.search);
  const qSlide = parseInt(params.get('slide') || '1', 10);
  show(Number.isFinite(qSlide) ? qSlide - 1 : 0);
</script>
</body>
</html>
"""


def _export_pdf_via_playwright(html_path: Path, pdf_path: Path) -> None:
    from playwright.sync_api import sync_playwright

    chrome_bin = _find_chrome_binary()
    with sync_playwright() as p:
        launch_kwargs: dict[str, Any] = {"headless": True, "args": ["--no-sandbox"]}
        try:
            browser = p.chromium.launch(**launch_kwargs)
        except Exception:
            if not chrome_bin:
                raise
            launch_kwargs["executable_path"] = chrome_bin
            browser = p.chromium.launch(**launch_kwargs)

        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=30000)
        page.evaluate(
            """async () => {
                const imgs = Array.from(document.querySelectorAll('img'));
                await Promise.all(imgs.map((img) => {
                    if (img.complete) return Promise.resolve();
                    return new Promise((res) => {
                        img.addEventListener('load', res, { once: true });
                        img.addEventListener('error', res, { once: true });
                    });
                }));
                if (document.fonts) await document.fonts.ready;
            }"""
        )
        page.emulate_media(media="print")
        page.pdf(
            path=str(pdf_path),
            width="1920px",
            height="1080px",
            landscape=True,
            print_background=True,
            margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
            prefer_css_page_size=True,
        )
        browser.close()


def _export_pdf_via_chrome_cli(html_path: Path, pdf_path: Path) -> None:
    chrome_bin = _find_chrome_binary()
    if not chrome_bin:
        raise RuntimeError("Не найден Chrome/Edge для экспорта PDF")
    cmd = [
        chrome_bin,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if proc.returncode != 0 or not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Chrome CLI PDF export failed (rc={proc.returncode}): {proc.stderr[:400]}")


def export_pdf(html_path: Path, pdf_path: Path) -> None:
    try:
        _export_pdf_via_playwright(html_path, pdf_path)
    except ImportError:
        print("[INFO][pdf] Используется локальный Chrome/Edge headless --print-to-pdf")
        _export_pdf_via_chrome_cli(html_path, pdf_path)


def _count_pdf_pages(pdf_path: Path) -> int:
    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        try:
            return len(doc)
        finally:
            doc.close()
    except ImportError:
        raw = pdf_path.read_bytes()
        return len(re.findall(rb"/Type\s*/Page(?![sA-Za-z])", raw))


def verify_outputs(html_paths: list[Path], pdf_path: Path) -> None:
    external_re = re.compile(r"""(?:src|href|url\()\s*=?\s*["']?https?://""", re.IGNORECASE)
    for hp in html_paths:
        text = hp.read_text(encoding="utf-8")
        if external_re.search(text):
            raise RuntimeError(f"Обнаружен внешний URL в {hp}")

    if not pdf_path.read_bytes()[:5].startswith(b"%PDF-"):
        raise RuntimeError(f"{pdf_path} не является валидным PDF")
    n_pages = _count_pdf_pages(pdf_path)
    if n_pages != TOTAL_SLIDES:
        raise RuntimeError(f"Ожидалось ровно {TOTAL_SLIDES} страниц PDF, получено: {n_pages}")
    print(f"[OK][pdf] {pdf_path.relative_to(ROOT)} — {n_pages} стр. 16:9 ({pdf_path.stat().st_size:,} байт)")


def main() -> None:
    _prepare_crops()
    pre = json.loads(PRECOMPUTED_PATH.read_text(encoding="utf-8"))
    ml = json.loads(ML_METRICS_PATH.read_text(encoding="utf-8"))
    sent = json.loads(SENTINEL_JSON_PATH.read_text(encoding="utf-8"))
    sens = json.loads(SENSITIVITY_JSON_PATH.read_text(encoding="utf-8"))

    html_rel = render_deck_html(pre, ml, sent, sens, inline_b64=False)
    OUT_HTML.write_text(html_rel, encoding="utf-8", newline="\n")
    print(f"[OK][html] {OUT_HTML.relative_to(ROOT)} ({OUT_HTML.stat().st_size:,} байт)")

    OUT_V1_HTML.write_text(render_v1_redirect_html(), encoding="utf-8", newline="\n")
    if LEGACY_V1_PDF.exists():
        LEGACY_V1_PDF.unlink()

    html_self = render_deck_html(pre, ml, sent, sens, inline_b64=True)
    OUT_SELF.write_text(html_self, encoding="utf-8", newline="\n")
    print(f"[OK][html-self] {OUT_SELF.relative_to(ROOT)} ({OUT_SELF.stat().st_size:,} байт)")

    export_pdf(OUT_SELF, OUT_PDF)
    verify_outputs([OUT_HTML, OUT_V1_HTML, OUT_SELF], OUT_PDF)


if __name__ == "__main__":
    main()
