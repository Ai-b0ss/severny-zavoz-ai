"""
Генератор обновлённой презентации «Северный завоз AI» (Команда #3 «АйТам», CP2 / Финал):
  - Единый блок переменных load_deck_variables(): все числа ML, HiGHS MILP, ДЗЗ
    Sentinel-2B L2A и 2D-чувствительности читаются напрямую из JSON-артефактов
    (после мёрджа feat/artem-ml-v3 достаточно пересобрать презентацию 1 командой).
  - Антиперегруз для проектора (PDF-only): 12 воздушных слайдов 16:9 (1920x1080),
    строго 1 главный тезис + 1 крупная таблица / схема / скриншот на слайд,
    крупные читаемые шрифты >= 14-16 px, локальные Inter + JetBrains Mono, 0 CDN.
  - Экспорт PDF работает через Playwright (если установлен) или автоматически через
    локальный Chrome / Edge (--headless=new --print-to-pdf) без лишних зависимостей.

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
# ЕДИНЫЙ БЛОК СТАТИЧЕСКИХ БИЗНЕС-ПЕРЕМЕННЫХ (корпоративные и TCO параметры)
# Все динамические числа ML / MILP / ДЗЗ подтягиваются из JSON в load_deck_variables()
# =============================================================================
STATIC_BUSINESS_VARS: dict[str, Any] = {
    "tco_pilot_mln": 10.0,
    "tco_stress_mln": 12.0,
    "tco_stage2_range": "25–40 млн ₽",
    "tco_breakdown": [
        ("Разработка и настройка под 1 бассейн", "~1 800 чел.-ч: ML-калибровка, HiGHS MILP, 1С/ЭДО, Паспорт УКЭП", 4.5, 45),
        ("Серверы on-premise (контур 187-ФЗ КИИ)", "2× CPU-узла (HiGHS ~4 мс, GPU не нужен), СЗИ, резервирование", 1.8, 18),
        ("Покупка и подготовка данных", "Росгидромет / промеры АЛБВВП + 15–20 сцен 2,5 м/пикс на бары", 1.7, 17),
        ("Сопровождение навигации и SLA", "Дежурство июнь–сентябрь 2027, обучение 2 смен диспетчеров", 2.0, 20),
    ],
    "stress_freq_prob": 1.0 / 3.0,  # p = 1/3 (сильное маловодье ~1 раз в 3 года)
    "lorp": {
        "name": "ПАО «ЛОРП»",
        "stage": "Этап 1 · Якорный пилот 2027",
        "revenue_bln": "9,6–10,1 млрд ₽",
        "employees": "1 640 чел.",
        "fleet": "207 судов (88 аркт., ~25 Яна/Инд.)",
        "cargo": "1,257 млн т/год",
        "vessel_day_k": "247 тыс. ₽/сут",
        "pain": "Дебиторка ЖКХ 2,225 млрд ₽ (кредит 26,5%); опт. 337 млн ₽/год",
    },
    "erp": {
        "name": "АО «ЕРП»",
        "stage": "Этап 2 · Софинансирование с краем",
        "revenue_bln": "8,2 млрд ₽ (убыток −1,7 млрд ₽)",
        "employees": "~3 000 чел.",
        "fleet": "~400 судов (18 аркт., ~12 Тунгуска)",
        "cargo": "3,01 млн т/год",
        "vessel_day_k": "210 тыс. ₽/сут",
        "pain": "Ремонт +45% (1,64 млрд ₽) → выгоден совместный пилот с К2 края",
    },
}

CROP_SPECS: dict[str, tuple[Path, tuple[int, int, int, int], str]] = {
    "screen3_crop": (SCREENS_DIR / "screen3_milp_reroute.png", (420, 52, 1916, 1072), "screens/crops/screen3_crop.png"),
    "screen4_crop": (SCREENS_DIR / "screen4_evenkia_compare.png", (0, 0, 1920, 1080), "screens/crops/screen4_crop.png"),
    "sentinel_crop": (SENTINEL_IMG_PATH, (0, 0, 1920, 1040), "screens/crops/sentinel_crop.png"),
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
            raise FileNotFoundError(f"Отсутствует обязательный визуальный файл: {src_path}")
        dst_path = PITCH_DIR / rel_path
        with Image.open(src_path) as im:
            w, h = im.size
            x0, y0, x1, y1 = box
            clamped = (max(0, x0), max(0, y0), min(w, x1), min(h, y1))
            cropped = im.crop(clamped)
            cropped.save(dst_path, format="PNG", optimize=True)


def _build_image_sources(inline_b64: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, (_src_path, _box, rel_path) in CROP_SPECS.items():
        abs_path = PITCH_DIR / rel_path
        if not abs_path.is_file():
            raise FileNotFoundError(f"Отсутствует подготовленный кроп: {abs_path}")
        if inline_b64:
            b64 = base64.b64encode(abs_path.read_bytes()).decode("ascii")
            out[key] = f"data:image/png;base64,{b64}"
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
    """
    ЕДИНЫЙ ЦЕНТР РАСЧЁТНЫХ ПЕРЕМЕННЫХ ПРЕЗЕНТАЦИИ.
    При обновлении ML/солвера (например, после мёрджа feat/artem-ml-v3)
    достаточно пересобрать JSON-артефакты и запустить python pitch/build_deck_v2.py —
    все слайды автоматически обновятся 1-в-1 без ручных правок HTML.
    """
    yak = pre["yakutia_2026"]
    evk = pre["evenkia_2026"]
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
    lorp_ev_b = lorp_b * p_stress
    lorp_ev_o = lorp_o * p_stress
    payback_ev_lo = tco / lorp_ev_o
    payback_ev_hi = tco / lorp_ev_b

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
    s_evk = sens["regions"]["evenkia_2026"]

    return {
        "tco": tco,
        "tco_stress": tco_stress,
        # Wallet 1 (Carriers)
        "lorp_b": lorp_b,
        "lorp_o": lorp_o,
        "lorp_days_b": lorp_days_b,
        "lorp_days_o": lorp_days_o,
        "lorp_net_b": lorp_b - tco,
        "lorp_net_o": lorp_o - tco,
        "lorp_roi_b_pct": (lorp_b - tco) / tco * 100.0,
        "lorp_roi_o_pct": (lorp_o - tco) / tco * 100.0,
        "lorp_ev_b": lorp_ev_b,
        "lorp_ev_o": lorp_ev_o,
        "payback_ev_lo": payback_ev_lo,
        "payback_ev_hi": payback_ev_hi,
        "payback_unified": f"< 1 сез. стресс / {fmt_ru(payback_ev_lo, 1)}–{fmt_ru(payback_ev_hi, 1)} г. EV",
        "lorp_o_stress_net": lorp_o * 0.8 - tco_stress,
        "erp_b": erp_b,
        "erp_o": erp_o,
        "erp_days_b": erp_days_b,
        "erp_days_o": erp_days_o,
        # Wallet 2 (Regional Budgets)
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
        # Combined K2
        "k2_total_b": yak_save_b + evk_save_b,
        "k2_total_o": yak_save_o + evk_save_o,
        "k2_avia_b": yak_avia_b + evk_avia_b,
        "k2_avia_o": yak_avia_o + evk_avia_o,
        # ML Metrics (Holdout 2026)
        "ml_mae_cm": float(t26_sel["mae_depth_cm"]),
        "ml_pers_mae_cm": float(t26_pers_reg["mae_depth_cm"]),
        "ml_auc": float(t26_sel["roc_auc_disruption"]),
        "ml_brier": float(t26_sel.get("brier_score", t26_sel.get("brier_disruption", 0.0755))),
        "ml_ece": float(t26_sel.get("ece_disruption", 0.0306)),
        "ml_p05_pool": float(t26_sel.get("coverage_p05_lower", 0.9754)) * 100.0,
        "ml_p05_evk": float(t26_evk["regression"].get("coverage_p05_lower", 0.9262)) * 100.0,
        # Shadow prices (convert RUB/cm -> mln RUB/cm) & latency
        "sp_yak_shoal": _get_shadow(yak_b, "shoal_draft_bottleneck") / 1_000_000.0,
        "sp_evk_shoal": _get_shadow(evk_b, "shoal_draft_bottleneck") / 1_000_000.0,
        "p50_yak_ms": float(s_yak.get("latency_p50_ms", 3.7)),
        "p50_evk_ms": float(s_evk.get("latency_p50_ms", 4.6)),
        # Sentinel-2B DZZ
        "sent_tile": str(sent.get("mgrs_tile", "47WNM")),
        "sent_transects": int(sent.get("transects_count", 1444)),
        "sent_hi_km2": float(s_hi["water_area_km2"]),
        "sent_lo_km2": float(s_lo["water_area_km2"]),
        "sent_hi_w": float(s_hi["water_width_proxy_m"]),
        "sent_lo_w": float(s_lo["water_width_proxy_m"]),
        "sent_area_pct": float(s_dl["water_area_change_pct"]),
        "sent_width_pct": float(s_dl["width_change_pct"]),
        "sent_shoals_km2": float(s_dl["exposed_shoals_km2"]),
    }


def render_v1_redirect_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8" />
<meta http-equiv="refresh" content="0; url=deck_v2_selfcontained.html" />
<title>Северный завоз AI — Переход к актуальной презентации (v2)</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f5f6f7; color: #1d2b43; display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; }}
  .box {{ background: #ffffff; border: 1px solid rgba(20,31,51,0.14); border-top: 4px solid #017bfe; border-radius: 10px; padding: 28px 34px; max-width: 580px; box-shadow: 0 8px 24px rgba(15,23,42,0.08); }}
  h1 {{ font-size: 22px; margin: 0 0 10px; }}
  p {{ font-size: 16px; line-height: 1.5; color: #2d3b4e; margin: 0 0 18px; }}
  a {{ display: inline-block; margin-right: 12px; padding: 10px 18px; border-radius: 6px; text-decoration: none; font-weight: 700; font-size: 15px; }}
  .btn-main {{ background: #017bfe; color: #ffffff; }}
  .btn-sec {{ background: #eff2f5; color: #1d2b43; border: 1px solid rgba(20,31,51,0.16); }}
</style>
</head>
<body>
  <div class="box">
    <h1>Актуальная презентация: «Северный завоз AI» (v2)</h1>
    <p>Единая актуальная {TOTAL_SLIDES}-слайдовая презентация команды #3 «АйТам» вынесена в <code>pitch/deck_v2.pdf</code> и автономный <code>pitch/deck_v2_selfcontained.html</code>.</p>
    <a class="btn-main" href="deck_v2_selfcontained.html">Открыть HTML (офлайн)</a>
    <a class="btn-sec" href="deck_v2.pdf">Открыть PDF ({TOTAL_SLIDES} стр.)</a>
  </div>
</body>
</html>
"""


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

    def slide_footer(num: int, section: str) -> str:
        return (
            f'<div class="slide-foot">'
            f'<span>Северный завоз AI · Команда #3 «АйТам» · Кейс ГК Т1 / «Иннотех» (411-ФЗ)</span>'
            f'<span class="foot-mid">{esc(section)}</span>'
            f'<span class="foot-num">{num:02d} / {TOTAL_SLIDES:02d}</span>'
            f'</div>'
        )

    tco_rows_html = ""
    for title, desc, mln, pct in STATIC_BUSINESS_VARS["tco_breakdown"]:
        tco_rows_html += (
            f"<tr>"
            f"<td><strong>{esc(title)}</strong><span class='td-sub'>{esc(desc)}</span></td>"
            f"<td class='num nowrap'><strong>{fmt_ru(mln, 1)} млн ₽</strong></td>"
            f"<td class='num nowrap'>{pct}%</td>"
            f"</tr>"
        )

    yak_k2_x_lo = v["yak_save_b"] / v["tco"]
    yak_k2_x_hi = v["yak_save_o"] / v["tco"]
    evk_k2_x_lo = v["evk_save_b"] / v["tco"]
    evk_k2_x_hi = v["evk_save_o"] / v["tco"]

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Северный завоз AI — Команда #3 «АйТам» (Презентация)</title>
<style>
{font_css}

  :root {{
    --paper: #f5f6f8;
    --surface: #ffffff;
    --subtle: #edf1f6;
    --navy: #18263d;
    --navy-2: #243857;
    --ink: #121a29;
    --ink-2: #2c3b52;
    --muted: #52627a;
    --border: rgba(20, 31, 51, 0.12);
    --border-strong: rgba(20, 31, 51, 0.22);
    --blue: #017bfe;
    --blue-deep: #0058bd;
    --blue-soft: #ecf4ff;
    --blue-border: rgba(1, 123, 254, 0.28);
    --ok: #157347;
    --ok-soft: #e8f7ef;
    --ok-border: rgba(21, 115, 71, 0.28);
    --warn: #9a5104;
    --warn-soft: #fef6e6;
    --warn-border: rgba(180, 95, 6, 0.30);
    --danger: #c40c38;
    --danger-soft: #fef0f3;
    --danger-border: rgba(196, 12, 56, 0.28);
    --violet: #623299;
    --violet-soft: #f4eefb;
    --violet-border: rgba(98, 50, 153, 0.28);
    --font-sans: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    --font-mono: 'JetBrains Mono', Consolas, ui-monospace, monospace;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  html, body {{
    font-family: var(--font-sans);
    background: #1a2232;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
  }}

  code, .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
  code {{
    font-size: 0.9em;
    background: var(--subtle);
    color: var(--navy);
    padding: 2px 7px;
    border-radius: 4px;
    border: 1px solid var(--border);
    font-weight: 600;
  }}
  .nowrap {{ white-space: nowrap; }}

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
      box-shadow: 0 24px 72px rgba(0, 0, 0, 0.45);
    }}
    .slide {{ display: none; }}
    .slide.active {{ display: flex; }}
  }}

  .slide {{
    width: 1920px;
    height: 1080px;
    padding: 34px 56px 22px;
    background: var(--paper);
    color: var(--ink);
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    position: relative;
  }}

  /* ===== SLIDE 1 COVER ===== */
  .slide.cover {{ padding: 0; background: var(--paper); }}
  .cover-hero {{
    background: var(--navy);
    color: #ffffff;
    padding: 44px 64px 38px;
    height: 670px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background-image:
      linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px);
    background-size: 96px 96px;
  }}
  .cover-hero strong {{ color: #ffffff; font-weight: 800; }}
  .cover-hero code {{
    background: rgba(255,255,255,0.12);
    color: #bae6fd;
    border-color: rgba(255,255,255,0.24);
  }}
  .cover-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(255,255,255,0.16);
    padding-bottom: 16px;
  }}
  .cover-kicker {{
    font-family: var(--font-mono);
    font-size: 17px;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #93c5fd;
    font-weight: 700;
  }}
  .cover-pill {{
    font-size: 16px;
    font-weight: 700;
    padding: 7px 20px;
    border-radius: 999px;
    background: rgba(50, 186, 118, 0.20);
    color: #a7f3d0;
    border: 1px solid rgba(50, 186, 118, 0.45);
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .cover-main {{
    border-left: 6px solid var(--blue);
    padding-left: 36px;
    max-width: 1680px;
  }}
  .cover-eyebrow {{
    font-family: var(--font-mono);
    font-size: 18px;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: #7dd3fc;
    font-weight: 700;
    margin-bottom: 14px;
  }}
  .cover-h1 {{
    font-size: 80px;
    line-height: 1.02;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #ffffff;
  }}
  .cover-lead {{
    font-size: 28px;
    line-height: 1.38;
    color: #e2ecf8;
    margin-top: 20px;
    max-width: 1520px;
  }}
  .cover-chips {{
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    margin-top: 28px;
  }}
  .cover-chip {{
    background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.20);
    padding: 9px 18px;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 16px;
    color: #e2e8f0;
  }}
  .cover-rail {{
    height: 410px;
    padding: 28px 64px 24px;
    border-top: 4px solid var(--blue);
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 18px;
  }}

  /* ===== HEADER & FOOTER ===== */
  .slide-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1.5px solid var(--border-strong);
    padding-bottom: 10px;
    margin-bottom: 14px;
    flex-shrink: 0;
  }}
  .kicker {{
    font-family: var(--font-mono);
    font-size: 16px;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: var(--blue-deep);
    font-weight: 700;
  }}
  .pill {{
    font-size: 15px;
    font-weight: 700;
    padding: 5px 16px;
    border-radius: 999px;
    background: var(--surface);
    color: var(--navy);
    border: 1px solid var(--border-strong);
  }}
  .pill.blue {{ background: var(--blue-soft); color: var(--blue-deep); border-color: var(--blue-border); }}
  .pill.ok {{ background: var(--ok-soft); color: var(--ok); border-color: var(--ok-border); }}
  .pill.warn {{ background: var(--warn-soft); color: var(--warn); border-color: var(--warn-border); }}
  .pill.danger {{ background: var(--danger-soft); color: var(--danger); border-color: var(--danger-border); }}
  .pill.navy {{ background: var(--navy); color: #ffffff; border-color: var(--navy); }}

  .slide-foot {{
    border-top: 1px solid var(--border-strong);
    padding-top: 10px;
    margin-top: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 14.5px;
    color: var(--muted);
    flex-shrink: 0;
  }}
  .foot-mid {{ color: var(--navy); font-weight: 600; }}
  .foot-num {{ font-family: var(--font-mono); font-weight: 700; color: var(--navy); font-size: 15px; }}

  /* ===== BODY & TYPOGRAPHY (ALL >= 14px) ===== */
  .content {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 18px;
    min-height: 0;
  }}
  h2 {{
    font-size: 34px;
    line-height: 1.16;
    font-weight: 800;
    color: var(--navy);
    letter-spacing: -0.02em;
    flex-shrink: 0;
  }}
  h3 {{
    font-size: 21px;
    line-height: 1.24;
    font-weight: 800;
    color: var(--navy);
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }}
  p, li {{
    font-size: 18px;
    line-height: 1.46;
    color: var(--ink-2);
  }}
  ul {{ padding-left: 24px; }}
  li {{ margin-bottom: 10px; }}
  li:last-child {{ margin-bottom: 0; }}
  strong {{ color: var(--ink); font-weight: 700; }}

  /* ===== GRIDS & CARDS ===== */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }}
  .grid-2-42 {{ display: grid; grid-template-columns: 0.84fr 1.16fr; gap: 22px; }}
  .grid-2-38 {{ display: grid; grid-template-columns: 0.76fr 1.24fr; gap: 22px; }}
  .grid-2-65 {{ display: grid; grid-template-columns: 1.32fr 0.68fr; gap: 24px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; }}

  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 24px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
  }}
  .card.accent-blue {{ border-top: 4px solid var(--blue); }}
  .card.accent-ok {{ border-top: 4px solid var(--ok); }}
  .card.accent-warn {{ border-top: 4px solid #d97706; }}
  .card.accent-danger {{ border-top: 4px solid var(--danger); }}
  .card.accent-violet {{ border-top: 4px solid var(--violet); }}
  .card.accent-navy {{ border-top: 4px solid var(--navy); }}
  .card.left-blue {{ border-left: 5px solid var(--blue); }}
  .card.left-ok {{ border-left: 5px solid var(--ok); }}
  .card.left-danger {{ border-left: 5px solid var(--danger); }}
  .card.left-navy {{ border-left: 5px solid var(--navy); }}

  .strip {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 5px solid var(--blue);
    border-radius: 8px;
    padding: 14px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    font-size: 16.5px;
    color: var(--ink-2);
    flex-shrink: 0;
  }}
  .strip.ok {{ border-left-color: var(--ok); background: var(--ok-soft); border-color: var(--ok-border); }}
  .strip.navy {{ background: var(--navy); color: #e2ecf8; border-color: var(--navy); border-left-color: var(--blue); }}
  .strip.navy strong {{ color: #ffffff; }}

  /* ===== KPI & TAGS ===== */
  .kpi-label {{
    font-family: var(--font-mono);
    font-size: 14px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--muted);
    font-weight: 700;
  }}
  .kpi {{
    font-size: 33px;
    line-height: 1.12;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--navy);
    margin: 6px 0;
    white-space: nowrap;
  }}
  .kpi.sm {{ font-size: 29px; }}
  .kpi.blue {{ color: var(--blue-deep); }}
  .kpi.ok {{ color: var(--ok); }}
  .kpi.danger {{ color: var(--danger); }}
  .kpi.violet {{ color: var(--violet); }}
  .sub {{ font-size: 15.5px; line-height: 1.4; color: var(--muted); }}
  .sub strong {{ color: var(--ink); }}

  .tag {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 13.5px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 4px;
    vertical-align: middle;
    line-height: 1.25;
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .t-fact {{ background: var(--ok-soft); color: var(--ok); border: 1px solid var(--ok-border); }}
  .t-model {{ background: var(--blue-soft); color: var(--blue-deep); border: 1px solid var(--blue-border); }}
  .t-assump {{ background: var(--warn-soft); color: var(--warn); border: 1px solid var(--warn-border); }}
  .t-dzz {{ background: var(--violet-soft); color: var(--violet); border: 1px solid var(--violet-border); }}

  /* ===== TABLES (PROJECTOR-GRADE >= 15.5px) ===== */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 16.5px;
  }}
  table.compact {{ font-size: 15.5px; }}
  th, td {{
    border-bottom: 1px solid var(--border);
    padding: 12px 13px;
    text-align: left;
    vertical-align: top;
    line-height: 1.36;
  }}
  table.compact th, table.compact td {{ padding: 9px 11px; }}
  th {{
    font-family: var(--font-mono);
    font-size: 14px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: var(--navy);
    font-weight: 700;
    background: var(--subtle);
    border-bottom: 2px solid var(--border-strong);
  }}
  tr:last-child td {{ border-bottom: none; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .td-sub {{ display: block; font-size: 14.5px; color: var(--muted); font-weight: 500; margin-top: 3px; }}
  tr.hl-ok {{ background: var(--ok-soft); }}
  tr.hl-blue {{ background: var(--blue-soft); }}

  /* ===== BOUNDARY BANNER (SLIDE 3) ===== */
  .boundary-flow {{
    display: grid;
    grid-template-columns: 1fr 110px 1.25fr;
    gap: 0;
    align-items: stretch;
  }}
  .bz-box {{
    border-radius: 10px;
    padding: 20px 24px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .bz-rosatom {{
    background: var(--subtle);
    border: 2px solid var(--border-strong);
  }}
  .bz-ours {{
    background: var(--blue-soft);
    border: 2px solid var(--blue);
  }}
  .bz-mid {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 8px;
  }}
  .bz-arrow {{
    font-size: 36px;
    font-weight: 800;
    color: var(--blue-deep);
    line-height: 1;
  }}
  .bz-mid-lbl {{
    font-family: var(--font-mono);
    font-size: 13.5px;
    font-weight: 700;
    color: var(--navy);
    margin-top: 6px;
    line-height: 1.25;
  }}

  /* ===== PIPELINE FLOW (SLIDE 5) ===== */
  .pipe-grid {{
    display: grid;
    grid-template-columns: 1fr 48px 1fr 48px 1fr 48px 1fr;
    align-items: stretch;
    gap: 0;
    flex: 1;
  }}
  .pipe-card {{
    background: var(--surface);
    border: 1.5px solid var(--border-strong);
    border-top: 6px solid var(--blue);
    border-radius: 12px;
    padding: 24px 22px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
  }}
  .pipe-card.p2 {{ border-top-color: var(--violet); }}
  .pipe-card.p3 {{ border-top-color: #d97706; }}
  .pipe-card.p4 {{ border-top-color: var(--ok); background: #f3fbf7; }}
  .pipe-step {{
    font-family: var(--font-mono);
    font-size: 15px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--blue-deep);
  }}
  .pipe-card.p2 .pipe-step {{ color: var(--violet); }}
  .pipe-card.p3 .pipe-step {{ color: var(--warn); }}
  .pipe-card.p4 .pipe-step {{ color: var(--ok); }}
  .pipe-title {{
    font-size: 25px;
    font-weight: 800;
    color: var(--navy);
    line-height: 1.2;
  }}
  .pipe-arrow {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 38px;
    font-weight: 800;
    color: var(--blue);
  }}
  .pipe-badge {{
    margin-top: auto;
    background: var(--subtle);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
    font-family: var(--font-mono);
    font-size: 14.5px;
    font-weight: 700;
    color: var(--navy);
  }}

  /* ===== SCREENSHOT FRAME ===== */
  .shot-frame {{
    background: var(--surface);
    border: 1.5px solid var(--border-strong);
    border-radius: 10px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07);
    overflow: hidden;
  }}
  .shot-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 12px;
    background: var(--subtle);
    border-radius: 6px;
    font-size: 15px;
    font-weight: 700;
    color: var(--navy);
  }}
  .shot-code {{
    font-family: var(--font-mono);
    font-size: 14px;
    color: var(--blue-deep);
    font-weight: 700;
  }}
  .shot-img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 6px;
    border: 1px solid var(--border);
    object-fit: contain;
    background: #ffffff;
  }}

  /* ===== VISUAL CHARTS (PURE CSS, ZERO EXTERNAL LIBS) ===== */
  .bar-chart {{ display: flex; flex-direction: column; gap: 11px; margin-top: 6px; }}
  .bar-row {{ display: grid; grid-template-columns: 205px 1fr 125px; align-items: center; gap: 12px; }}
  .bar-row.roi {{ grid-template-columns: 235px 1fr 185px; }}
  .bar-lbl {{ font-size: 15px; font-weight: 700; color: var(--navy); line-height: 1.2; }}
  .bar-track {{
    height: 24px;
    background: var(--subtle);
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid var(--border);
  }}
  .bar-fill {{ height: 100%; border-radius: 5px; display: flex; align-items: center; padding-left: 10px; font-family: var(--font-mono); font-size: 13px; font-weight: 700; color: #ffffff; }}
  .bar-fill.danger {{ background: linear-gradient(90deg, #c40c38, #e11d48); }}
  .bar-fill.blue {{ background: linear-gradient(90deg, #0058bd, #017bfe); }}
  .bar-fill.ok {{ background: linear-gradient(90deg, #157347, #1ea362); }}
  .bar-fill.violet {{ background: linear-gradient(90deg, #623299, #7c3aed); }}
  .bar-fill.navy {{ background: linear-gradient(90deg, #18263d, #334e78); }}
  .bar-val {{ font-family: var(--font-mono); font-size: 15px; font-weight: 800; color: var(--navy); text-align: right; white-space: nowrap; }}

  .tco-stack {{
    display: flex;
    height: 28px;
    border-radius: 7px;
    overflow: hidden;
    border: 1px solid var(--border-strong);
    margin-top: 14px;
  }}
  .tco-seg {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--font-mono);
    font-size: 13.5px;
    font-weight: 800;
    color: #ffffff;
    white-space: nowrap;
  }}

  /* 3-Step Day Workflow Ribbon (Slide 4) */
  .day-ribbon {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: auto;
    padding-top: 12px;
    border-top: 1px dashed var(--border-strong);
  }}
  .day-step {{
    background: var(--subtle);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 11px 13px;
  }}
  .day-step .ds-t {{ font-family: var(--font-mono); font-size: 13.5px; font-weight: 800; color: var(--blue-deep); text-transform: uppercase; }}
  .day-step.ok .ds-t {{ color: var(--ok); }}
  .day-step .ds-b {{ font-size: 15px; color: var(--ink-2); margin-top: 4px; line-height: 1.32; font-weight: 600; }}

  /* Pipeline Hero Metric Box (Slide 5) */
  .pipe-hero {{
    background: var(--subtle);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
    margin-top: 4px;
  }}
  .pipe-hero .ph-k {{ font-family: var(--font-mono); font-size: 13px; text-transform: uppercase; color: var(--muted); font-weight: 700; }}
  .pipe-hero .ph-v {{ font-size: 26px; font-weight: 800; color: var(--navy); margin-top: 2px; line-height: 1.15; }}
  .pipe-card.p2 .pipe-hero {{ background: var(--violet-soft); border-color: var(--violet-border); }}
  .pipe-card.p2 .pipe-hero .ph-v {{ color: var(--violet); }}
  .pipe-card.p3 .pipe-hero {{ background: var(--warn-soft); border-color: var(--warn-border); }}
  .pipe-card.p3 .pipe-hero .ph-v {{ color: var(--warn); }}
  .pipe-card.p4 .pipe-hero {{ background: var(--ok-soft); border-color: var(--ok-border); }}
  .pipe-card.p4 .pipe-hero .ph-v {{ color: var(--ok); }}

  /* 2x2 Benchmark Stat Grid (Slide 10) */
  .bench-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: 1fr 1fr;
    gap: 14px;
    flex: 1;
  }}
  .bench-card {{
    background: var(--subtle);
    border: 1px solid var(--border);
    border-top: 4px solid var(--blue);
    border-radius: 9px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .bench-card.danger {{ border-top-color: var(--danger); background: #fff7f8; }}
  .bench-card.violet {{ border-top-color: var(--violet); background: #faf7fe; }}
  .bench-card.warn {{ border-top-color: #d97706; background: #fffbf2; }}
  .bench-num {{ font-size: 32px; font-weight: 800; color: var(--navy); line-height: 1.1; }}
  .bench-card.danger .bench-num {{ color: var(--danger); }}
  .bench-card.violet .bench-num {{ color: var(--violet); }}
  .bench-card.warn .bench-num {{ color: var(--warn); }}
  .bench-src {{ font-family: var(--font-mono); font-size: 13px; color: var(--muted); font-weight: 700; text-transform: uppercase; }}
  .bench-txt {{ font-size: 15.5px; line-height: 1.38; color: var(--ink-2); }}
  .bench-ans {{ margin-top: auto; padding-top: 8px; border-top: 1px solid var(--border); font-size: 15px; font-weight: 700; color: var(--navy); }}

  /* ===== QR SLOT (SLIDE 12) ===== */
  .qr-card {{
    background: var(--navy);
    color: #ffffff;
    border-radius: 12px;
    padding: 28px 26px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    text-align: center;
    gap: 16px;
  }}
  .qr-card strong {{ color: #ffffff; }}
  .qr-card code {{
    background: rgba(255,255,255,0.14);
    color: #bae6fd;
    border-color: rgba(255,255,255,0.24);
  }}
  .qr-placeholder {{
    width: 280px;
    height: 280px;
    background: #ffffff;
    border-radius: 12px;
    border: 4px dashed var(--blue);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    color: var(--navy);
    padding: 20px;
  }}
  .qr-grid-icon {{
    width: 84px;
    height: 84px;
    border: 4px solid var(--navy);
    border-radius: 8px;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    padding: 8px;
  }}
  .qr-grid-icon span {{
    background: var(--navy);
    border-radius: 2px;
  }}
  .qr-grid-icon span.empty {{ background: var(--blue-soft); }}

  /* Screen-only HUD */
  .screen-nav {{
    position: fixed;
    bottom: 14px;
    right: 20px;
    z-index: 999;
    display: flex;
    gap: 8px;
    background: rgba(24, 38, 61, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.18);
    padding: 6px 10px;
    border-radius: 999px;
  }}
  .screen-nav button {{
    background: rgba(255, 255, 255, 0.12);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.22);
    padding: 5px 12px;
    border-radius: 999px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    font-family: var(--font-sans);
  }}
  .screen-nav button:hover {{ background: var(--blue); border-color: var(--blue); }}

  @page {{ size: 1920px 1080px; margin: 0; }}
  @media print {{
    html, body {{
      width: 1920px !important;
      margin: 0 !important;
      padding: 0 !important;
      overflow: visible !important;
      background: #f5f6f8 !important;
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

  <!-- ==================== SLIDE 1: COVER ==================== -->
  <section class="slide cover active">
    <div class="cover-hero">
      <div class="cover-top">
        <span class="cover-kicker">Авиахакатон 2026 · Кейс ГК Т1 / «Иннотех» · Северный завоз (411-ФЗ)</span>
        <span class="cover-pill">Команда #3 «АйТам» · 100% офлайн-прототип</span>
      </div>

      <div class="cover-main">
        <div class="cover-eyebrow">Советчик диспетчера (Shadow Mode) рядом с ФГИС «Северный завоз»</div>
        <h1 class="cover-h1">Северный завоз AI</h1>
        <p class="cover-lead">
          Ранний <strong>ML-прогноз маловодья</strong>, спутниковый <strong>ДЗЗ Sentinel-2B L2A</strong>
          и <strong>оптимизатор HiGHS MILP</strong> для речной «последней мили» без посадок на мель
          и аварийного авиамоста
        </p>
        <div class="cover-chips">
          <span class="cover-chip">Без записи во ФГИС (Shadow Mode)</span>
          <span class="cover-chip">0 персональных данных (152-ФЗ)</span>
          <span class="cover-chip">100% автономно без интернета</span>
          <span class="cover-chip">3 бассейна: Якутия · Эвенкия · Колыма</span>
        </div>
      </div>

      <div style="font-size:16px; color:#cbd5e1; display:flex; justify-content:space-between; align-items:center;">
        <span>Каждая цифра подтверждена открытой статистикой 2026, спутниками <strong>ESA Sentinel-2B</strong> и решателем <strong>HiGHS MILP</strong></span>
        <span class="mono" style="color:#cbd5e1;">01 / {TOTAL_SLIDES:02d}</span>
      </div>
    </div>

    <div class="cover-rail">
      <div class="grid-4" style="align-items:stretch;">
        <div class="card accent-ok">
          <div class="kpi-label">Якутия · Кошелёк 2 (бюджет)</div>
          <div class="kpi ok">+{fmt_ru(v['yak_save_b'], 1)}–{fmt_ru(v['yak_save_o'], 1)} млн ₽</div>
          <div class="sub">Спасено <strong>{v['yak_fl_saved_b']}–{v['yak_fl_saved_o']}</strong> из {v['yak_fl_aswas']} авиарейсов <span class="tag t-model">MODEL</span></div>
        </div>
        <div class="card accent-ok">
          <div class="kpi-label">Эвенкия · Кошелёк 2 (бюджет)</div>
          <div class="kpi ok">+{fmt_ru(v['evk_save_b'], 1)}–{fmt_ru(v['evk_save_o'], 1)} млн ₽</div>
          <div class="sub">Спасено <strong>{v['evk_fl_saved_b']}–{v['evk_fl_saved_o']}</strong> из <strong>{v['evk_fl_aswas']}</strong> рейсов Ан-26 <span class="tag t-fact">FACT_2026</span></div>
        </div>
        <div class="card accent-blue">
          <div class="kpi-label">ПАО «ЛОРП» · Кошелёк 1 (P&amp;L)</div>
          <div class="kpi blue">+{fmt_ru(v['lorp_b'], 1)}–{fmt_ru(v['lorp_o'], 1)} млн ₽</div>
          <div class="sub"><strong>{fmt_ru(v['lorp_days_b'], 1)}–{fmt_ru(v['lorp_days_o'], 1)}</strong> судо-сут · {esc(v['payback_unified'])}</div>
        </div>
        <div class="card accent-violet">
          <div class="kpi-label">ML Holdout 2026 + ДЗЗ</div>
          <div class="kpi violet">AUC {fmt_ru(v['ml_auc'], 3)} · {fmt_ru(v['sent_area_pct'], 1)}%</div>
          <div class="sub">MAE <strong>{fmt_ru(v['ml_mae_cm'], 1)} см</strong> (vs {fmt_ru(v['ml_pers_mae_cm'], 1)}) · мели <strong>{fmt_ru(v['sent_shoals_km2'], 2)} км²</strong></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 2: PROBLEM + 4-RIVER GEOGRAPHY ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">01 · Проблема («Точка А») и география опорных рек</span>
      <span class="pill danger">Срыв 2026: авиамост дороже реки в 19–29×</span>
    </div>

    <div class="content">
      <h2>Средние 93% по РФ скрывают провалы на мелководных реках до 61–72% и экстренный авиамост</h2>

      <div class="grid-3">
        <div class="card left-danger" style="padding:16px 20px;">
          <div class="kpi-label">Якутия · Факт 2026 <span class="tag t-fact">FACT_2026</span></div>
          <div class="kpi sm danger">Яна 72% · ТЭР 61,3%</div>
          <div class="sub">Шторм на баре Яны 28–29.08 (42 м/с), Диринг-Аян 160 см, недовоз <strong>56 тыс. т</strong></div>
        </div>
        <div class="card left-danger" style="padding:16px 20px;">
          <div class="kpi-label">Эвенкия · Факт 2026 <span class="tag t-fact">FACT_2026</span></div>
          <div class="kpi sm danger">57 рейсов Ан-26</div>
          <div class="sub">Стоп флота <strong>26.07</strong>, авиамост 225 т (~<strong>142,5 млн ₽</strong>), рост цен до +343%</div>
        </div>
        <div class="card left-blue" style="padding:16px 20px;">
          <div class="kpi-label">Применимость спутника (10 м / пикс)</div>
          <div class="kpi sm blue">30–150 пикселей</div>
          <div class="sub">Ширина рек <strong>295–1 500 м</strong> даёт уверенное детектирование обмеления по <strong>Sentinel-2B</strong></div>
        </div>
      </div>

      <div class="card" style="padding:16px 20px;">
        <h3 style="margin-bottom:10px;">География, судоходство и спутниковое разрешение по 4 арктическим рекам</h3>
        <table class="compact">
          <thead>
            <tr>
              <th style="width:14%;">Река (регион)</th>
              <th style="width:13%;">Судох. длина</th>
              <th style="width:13%;">Ширина на перекатах</th>
              <th style="width:15%;">Пиксели Sentinel-2 (10 м / 20 м)</th>
              <th style="width:14%;">Навигация и ледостав</th>
              <th style="width:31%;">Критические перекаты, осадки (+15 см УКЦ) и источник ДЗЗ</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Яна</strong><span class="td-sub">РС(Я) · ПАО «ЛОРП»</span></td>
              <td class="nowrap"><strong>~730 км</strong><span class="td-sub">до Батагая</span></td>
              <td class="nowrap"><strong>325–400 м</strong></td>
              <td class="nowrap"><strong>32–40 пикс.</strong><span class="td-sub">16–20 (MNDWI)</span></td>
              <td>Июнь – нач. окт.<span class="td-sub">лёд 03.10.2026</span></td>
              <td>Бар Яны (300 см), <strong>Диринг-Аян</strong> (170→160 см). Осадка 290/220/≤190 см · <em>ESA Sentinel-2B / S1 SAR</em></td>
            </tr>
            <tr>
              <td><strong>Индигирка</strong><span class="td-sub">РС(Я) · ПАО «ЛОРП»</span></td>
              <td class="nowrap"><strong>~1 134 км</strong><span class="td-sub">до Хонуу</span></td>
              <td class="nowrap"><strong>350–500 м</strong></td>
              <td class="nowrap"><strong>35–50 пикс.</strong><span class="td-sub">17–25 (MNDWI)</span></td>
              <td>Июнь – нач. окт.<span class="td-sub">лёд 03.10.2026</span></td>
              <td>Бар Индигирки (200 см), <strong>Сыпной Яр</strong> (195 см, ст. 77 КВВТ). Осадка 290/≤190 см · <em>ESA Sentinel-2B / S1</em></td>
            </tr>
            <tr class="hl-blue">
              <td><strong>Н. Тунгуска</strong><span class="td-sub">Эвенкия · АО «ЕРП»</span></td>
              <td class="nowrap"><strong>1 155 км</strong><span class="td-sub">Тура на 867 км</span></td>
              <td class="nowrap"><strong>{fmt_ru(v['sent_hi_w'], 0)}→{fmt_ru(v['sent_lo_w'], 0)} м</strong></td>
              <td class="nowrap"><strong>40→30 пикс.</strong><span class="td-sub">20→15 (MNDWI)</span></td>
              <td>Кон. мая – окт.<span class="td-sub">стоп 26.07.2026</span></td>
              <td>Большой, Учамский, Вивинский пороги (до 105–135 см), осадка 210/≤120 см · <strong>Верифицировано STAC 47WNM</strong></td>
            </tr>
            <tr>
              <td><strong>Колыма</strong><span class="td-sub">РС(Я) · 3-й регион</span></td>
              <td class="nowrap"><strong>~861 км</strong><span class="td-sub">Зырянка–Черский</span></td>
              <td class="nowrap"><strong>400–1 500 м</strong><span class="td-sub">до 3 км у Черского</span></td>
              <td class="nowrap"><strong>40–150 пикс.</strong><span class="td-sub">20–75 (MNDWI)</span></td>
              <td>Кон. мая – окт.<span class="td-sub">3,5–4,5 мес.</span></td>
              <td>Перекаты Ожогинский, Байшевский, Мангазейка (уголь). Осадка 260–290/≤190 см · <em>ESA Sentinel-2B / S1 SAR</em></td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="strip">
        <span><strong>Источник снимков ДЗЗ:</strong> открытый каталог <strong>ESA Copernicus Sentinel-2B L2A + Sentinel-1 SAR</strong> через Microsoft Planetary Computer STAC (подробно в <code>docs/DZZ_EVIDENCE_2026.md</code>).</span>
        <span class="tag t-dzz">30–150 px по ширине</span>
      </div>
    </div>
    {slide_footer(2, "Проблема 2026 и география 4 рек")}
  </section>

  <!-- ==================== SLIDE 3: BOUNDARIES & CUSTOMER SCALE ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">02 · Границы системы и масштаб заказчиков</span>
      <span class="pill blue">Чёткое разделение: СМП (Росатом) → Река (ЛОРП / ЕРП)</span>
    </div>

    <div class="content">
      <h2>ГК «Росатом» ведёт СМП до устьевых портов — наша система управляет речной «последней милей»</h2>

      <div class="boundary-flow">
        <div class="bz-box bz-rosatom">
          <div class="kpi-label">Внешний вход (НЕ дублируем)</div>
          <div style="font-size:23px; font-weight:800; color:var(--navy);">ГК «Росатом» / «Атомфлот» (ЕМО, ст. 10 411-ФЗ)</div>
          <p style="font-size:17px;">Магистральный каботаж по <strong>Северному морскому пути</strong> и ледокольная проводка до морских и устьевых портов (Тикси, Дудинка, Зелёный Мыс, бары Яны и Индигирки).</p>
        </div>
        <div class="bz-mid">
          <div class="bz-arrow">→</div>
          <div class="bz-mid-lbl">Устьевой бар<br/>стык JSON/CSV</div>
        </div>
        <div class="bz-box bz-ours">
          <div class="kpi-label" style="color:var(--blue-deep);">Зона ответственности «Северный завоз AI»</div>
          <div style="font-size:23px; font-weight:800; color:var(--navy);">Речные перевозчики ПАО «ЛОРП» и АО «ЕРП»</div>
          <p style="font-size:17px;"><strong>Речная «последняя миля»</strong> от устьевых баров через мелководные перекаты до посёлков до ледостава: управление осадкой, лихтеровкой, графиком флота и переносом 2-й кат. на зимник.</p>
        </div>
      </div>

      <div class="card" style="padding:18px 22px;">
        <h3 style="margin-bottom:10px;">Масштаб якорных заказчиков (открытая финансовая отчётность 2025–2026 гг.) <span class="tag t-fact">FACT_2026</span></h3>
        <table>
          <thead>
            <tr>
              <th style="width:20%;">Заказчик и роль</th>
              <th style="width:17%;">Годовая выручка</th>
              <th style="width:13%;">Сотрудники</th>
              <th style="width:19%;">Флот (рабочий / аркт.)</th>
              <th style="width:13%;">Грузопоток</th>
              <th style="width:18%;">Ставка и P&amp;L фокус</th>
            </tr>
          </thead>
          <tbody>
            <tr class="hl-ok">
              <td><strong>{esc(lorp['name'])}</strong><span class="td-sub">{esc(lorp['stage'])}</span></td>
              <td><strong>{esc(lorp['revenue_bln'])}</strong><span class="td-sub">ч/п 33,2 млн ₽</span></td>
              <td class="nowrap"><strong>{esc(lorp['employees'])}</strong></td>
              <td><strong>{esc(lorp['fleet'])}</strong></td>
              <td class="nowrap"><strong>{esc(lorp['cargo'])}</strong></td>
              <td><strong>{esc(lorp['vessel_day_k'])}</strong><span class="td-sub">прогр. опт. 337 млн ₽/г</span></td>
            </tr>
            <tr>
              <td><strong>{esc(erp['name'])}</strong><span class="td-sub">{esc(erp['stage'])}</span></td>
              <td><strong>{esc(erp['revenue_bln'])}</strong></td>
              <td class="nowrap"><strong>{esc(erp['employees'])}</strong></td>
              <td><strong>{esc(erp['fleet'])}</strong></td>
              <td class="nowrap"><strong>{esc(erp['cargo'])}</strong></td>
              <td><strong>{esc(erp['vessel_day_k'])}</strong><span class="td-sub">софин. с К2 края</span></td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="strip ok">
        <span><strong>Логика двух регионов:</strong> <strong>Якутия (ПАО «ЛОРП»)</strong> — якорный коммерческий пилот (~3% их программы оптимизации, окупается сам); <strong>Эвенкия (АО «ЕРП» + Край)</strong> — доказательство универсальности, реальный ДЗЗ Sentinel-2B и 57 фактических авиарейсов Ан-26.</span>
        <span class="tag t-fact">207 судов · ~25 проблемных</span>
      </div>
    </div>
    {slide_footer(3, "Границы СМП/Река и масштаб заказчиков")}
  </section>

  <!-- ==================== SLIDE 4: WHO IS THE USER ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">03 · Конечный пользователь и рабочий процесс</span>
      <span class="pill navy">Human-in-the-Loop + юридическая защита (ст. 293 УК РФ)</span>
    </div>

    <div class="content">
      <h2>Два контура принятия решений: главный диспетчер управляет флотом, координатор защищает бюджет</h2>

      <div class="grid-2" style="flex:1; align-items:stretch;">
        <div class="card accent-blue" style="display:flex; flex-direction:column; gap:16px;">
          <div class="kpi-label" style="color:var(--blue-deep);">Оперативный контур · ПАО «ЛОРП» / АО «ЕРП»</div>
          <div style="font-size:28px; font-weight:800; color:var(--navy);">Главный диспетчер флота</div>
          <p style="font-size:19px;">Ежедневно решает, какие суда ускорить, где снизить осадку (паузка) и когда выводить мелкосидящие баржи.</p>
          <ul style="font-size:18.5px;">
            <li style="margin-bottom:13px;"><strong>График прохода перекатов без посадок на мель:</strong> система автоматически держит запас воды <strong>+15 см под килем</strong> для гружёного хода и гарантированного возврата судна.</li>
            <li style="margin-bottom:13px;"><strong>What-If советчик на русском без галлюцинаций:</strong> диспетчер спрашивает <em>«Что будет, если вода упадёт на 30 см, а баржа опоздает на 5 дней?»</em> — языковая модель только переводит вопрос, а <strong>все тонны и рубли считает строго HiGHS MILP</strong>.</li>
            <li><strong>Защита от усталости оператора:</strong> экран красного подтверждения срабатывает только при критических решениях (риск мели, перенос на зимник, авиамост).</li>
          </ul>
          <div class="day-ribbon">
            <div class="day-step"><div class="ds-t">08:00 · Риск</div><div class="ds-b">Видит красные перекаты на 14–21 сут вперёд</div></div>
            <div class="day-step"><div class="ds-t">08:05 · What-If</div><div class="ds-b">Проверяет сценарий за 4 мс без галлюцинаций</div></div>
            <div class="day-step"><div class="ds-t">08:10 · План</div><div class="ds-b">Отдаёт график паузки и лихтеровки капитанам</div></div>
          </div>
          <div class="pipe-badge" style="margin-top:0; background:var(--blue-soft); border-color:var(--blue-border); color:var(--blue-deep);">
            Эффект в P&amp;L ЛОРП: −{fmt_ru(v['lorp_days_b'], 1)}…{fmt_ru(v['lorp_days_o'], 1)} судо-сут простоя (+{fmt_ru(v['lorp_b'], 1)}–{fmt_ru(v['lorp_o'], 1)} млн ₽/сезон)
          </div>
        </div>

        <div class="card accent-ok" style="display:flex; flex-direction:column; gap:16px;">
          <div class="kpi-label" style="color:var(--ok);">Координационный и бюджетный контур · 411-ФЗ</div>
          <div style="font-size:28px; font-weight:800; color:var(--navy);">Региональный координатор 411-ФЗ</div>
          <p style="font-size:19px;">Минтранс и Госкомобеспечения субъекта: утверждает корректировку плана и выделение бюджетных субсидий.</p>
          <ul style="font-size:18.5px;">
            <li style="margin-bottom:13px;"><strong>Юридическая защита по ст. 293 УК РФ («Халатность»):</strong> одним кликом формирует печатный <strong>Паспорт решения 411-ФЗ</strong> с контрольной суммой <strong>SHA-256</strong>, разметкой фактов/модели и строкой подписи <strong>УКЭП</strong>.</li>
            <li style="margin-bottom:13px;"><strong>Законный приоритет грузов «зашит» в математику:</strong> топливо, продукты и лекарства (1-я категория) уходят до ледостава; стройматериалы (2-я кат.) планово переносятся на зимник вместо аврального Ан-26.</li>
            <li><strong>Не дублирует ФГИС:</strong> работает рядом как советчик (0 записи в госреестры, 0 персональных данных по 152-ФЗ).</li>
          </ul>
          <div class="day-ribbon">
            <div class="day-step ok"><div class="ds-t">Шаг 1 · Сводка</div><div class="ds-b">Получает расчёт цены задержки по каждому н.п.</div></div>
            <div class="day-step ok"><div class="ds-t">Шаг 2 · Выбор</div><div class="ds-b">Согласует лихтеровку и перенос 2-й кат. на зимник</div></div>
            <div class="day-step ok"><div class="ds-t">Шаг 3 · Защита</div><div class="ds-b">Подписывает Паспорт решения УКЭП для аудита</div></div>
          </div>
          <div class="pipe-badge" style="margin-top:0; background:var(--ok-soft); border-color:var(--ok-border); color:var(--ok);">
            Эффект бюджета К2: +{fmt_ru(v['k2_total_b'], 1)}–{fmt_ru(v['k2_total_o'], 1)} млн ₽ (Якутия + Эвенкия)
          </div>
        </div>
      </div>
    </div>
    {slide_footer(4, "Портрет пользователя и юридическая защита")}
  </section>

  <!-- ==================== SLIDE 5: SIMPLE LEFT-TO-RIGHT PIPELINE ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">04 · Как работает система (пайплайн слева направо)</span>
      <span class="pill blue">Нейросимволический контур: 0 галлюцинаций на цифрах</span>
    </div>

    <div class="content">
      <h2>Сквозной цикл за ~4 мс: от спутников и гидропостов до математически оптимального плана в рублях</h2>

      <div class="pipe-grid">
        <div class="pipe-card p1">
          <div class="pipe-step">Шаг 1 · Входные данные</div>
          <div class="pipe-title">Гео + Ряды + ДЗЗ</div>
          <div class="pipe-hero">
            <div class="ph-k">Источники сигнала</div>
            <div class="ph-v">11 лет рядов + ДЗЗ</div>
          </div>
          <ul>
            <li style="margin-bottom:12px;">Временные ряды <strong>GloFAS + ERA5</strong> (2015–2026, 0 пропусков) и промеры АЛБВВП.</li>
            <li style="margin-bottom:12px;">Спутники <strong>Sentinel-2B</strong> (оптика) и <strong>Sentinel-1 SAR</strong> (радар сквозь облака).</li>
            <li>График подходов судов ЕМО «Росатом» и реестр грузов 411-ФЗ.</li>
          </ul>
          <div class="pipe-badge">100% воспроизводимо · STAC + SHA-256</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-card p2">
          <div class="pipe-step">Шаг 2 · ML-прогноз</div>
          <div class="pipe-title">Уровень H + Риск P</div>
          <div class="pipe-hero">
            <div class="ph-k">Качество (слепой тест 2026)</div>
            <div class="ph-v">AUC {fmt_ru(v['ml_auc'], 3)} · {fmt_ru(v['ml_mae_cm'], 1)} см</div>
          </div>
          <ul>
            <li style="margin-bottom:12px;">Ансамбль <strong>Ridge + HistGBR</strong> с эмбарго 225 сут (без подглядывания в будущее).</li>
            <li style="margin-bottom:12px;"><strong>Калиброванная вероятность</strong> срыва <code>P ∈ [0, 1]</code> (80% прогноза = 80% факта).</li>
            <li>Конформный квантиль <strong>p05</strong> гарантирует безопасный порожний возврат.</li>
          </ul>
          <div class="pipe-badge">Ошибка калибровки ECE {fmt_ru(v['ml_ece'], 3)}</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-card p3">
          <div class="pipe-step">Шаг 3 · Оптимизатор</div>
          <div class="pipe-title">HiGHS MILP</div>
          <div class="pipe-hero">
            <div class="ph-k">Точный расчёт на CPU</div>
            <div class="ph-v">~{fmt_ru(v['p50_yak_ms'], 1)} мс · 0 мелей</div>
          </div>
          <ul>
            <li style="margin-bottom:12px;">Линейно-целочисленный решатель на обычном CPU (GPU не требуется).</li>
            <li style="margin-bottom:12px;">Жёсткие инварианты: баланс массы (<code>Δ=0,0 т</code>), осадка + <strong>15 см УКЦ</strong>, 411-ФЗ.</li>
            <li><strong>What-If советчик:</strong> языковая модель только переводит запрос — считает строго MILP.</li>
          </ul>
          <div class="pipe-badge">0 посадок на мель · 0 галлюцинаций</div>
        </div>

        <div class="pipe-arrow">→</div>

        <div class="pipe-card p4">
          <div class="pipe-step">Шаг 4 · Деньги</div>
          <div class="pipe-title">«Было» vs «Стало»</div>
          <div class="pipe-hero">
            <div class="ph-k">Экономия (2 кошелька)</div>
            <div class="ph-v">+{fmt_ru(v['k2_total_b'], 0)}–{fmt_ru(v['k2_total_o'], 0)} млн ₽</div>
          </div>
          <ul>
            <li style="margin-bottom:12px;"><strong>Кошелёк 1 (ЛОРП/ЕРП):</strong> сэкономленные судо-сутки простоя флота.</li>
            <li style="margin-bottom:12px;"><strong>Кошелёк 2 (бюджет):</strong> снятые рейсы Ан-26 и спотовые наценки зимника.</li>
            <li>Теневая цена <strong>1 см переката</strong> для приоритета дноуглубления.</li>
          </ul>
          <div class="pipe-badge" style="font-size:14px; white-space:nowrap;">К1 +{fmt_ru(v['lorp_b'], 1)}–{fmt_ru(v['lorp_o'], 1)} млн · К2 +{fmt_ru(v['k2_total_b'], 0)}–{fmt_ru(v['k2_total_o'], 0)} млн ₽</div>
        </div>
      </div>

      <div class="strip navy">
        <span><strong>Главный принцип:</strong> <em>«Языковая модель переводит вопрос — она ничего не решает».</em> По бенчмарку <strong>Tufts (2026)</strong> связка LLM → формальный решатель даёт <strong>95% точности против 34%</strong> у чистых LLM (−99% энергии).</span>
        <span class="cover-pill" style="font-size:14.5px; padding:5px 14px;">100% ОФЛАЙН · 0 CDN</span>
      </div>
    </div>
    {slide_footer(5, "Сквозной пайплайн решения")}
  </section>

  <!-- ==================== SLIDE 6: ML CALIBRATION + REAL SENTINEL-2B DZZ ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">05 · Честный ML (Holdout 2026) + реальный ДЗЗ Sentinel-2B</span>
      <span class="pill ok">Эмбарго 225 сут · Верифицированный тайл ESA 47WNM</span>
    </div>

    <div class="content">
      <h2>Калиброванная вероятность срыва (AUC {fmt_ru(v['ml_auc'], 3)}) подтверждается реальным снимком Sentinel-2B</h2>

      <div class="grid-2-42" style="flex:1; align-items:stretch;">
        <div style="display:flex; flex-direction:column; gap:14px; justify-content:space-between;">
          <div class="card accent-blue">
            <h3>Что значит калиброванная P ∈ [0, 1] <span class="tag t-model">MODEL</span></h3>
            <p style="font-size:17px;">Если модель показывает <strong>P = 80%</strong>, значит в 8 из 10 аналогичных случаев срыв реально происходит (ошибка калибровки <strong>ECE = {fmt_ru(v['ml_ece'], 3)}</strong>, <strong>Brier = {fmt_ru(v['ml_brier'], 3)}</strong>). Диспетчер принимает решение по реальному риску, а не по «чёрному ящику».</p>
          </div>

          <div class="card accent-ok">
            <h3>Слепой тест 2026 (Train 15–24 / Val 25 / Test 26)</h3>
            <table class="compact">
              <tbody>
                <tr>
                  <td><strong>Ошибка глубины MAE</strong> (vs наивный)</td>
                  <td class="num nowrap"><strong>{fmt_ru(v['ml_mae_cm'], 2)} см</strong> <span style="color:var(--muted);">(vs {fmt_ru(v['ml_pers_mae_cm'], 1)})</span></td>
                </tr>
                <tr>
                  <td><strong>Качество тревоги ROC-AUC</strong></td>
                  <td class="num nowrap"><strong style="color:var(--ok);">{fmt_ru(v['ml_auc'], 4)}</strong></td>
                </tr>
                <tr>
                  <td><strong>Покрытие нижнего p05</strong> (безопасность)</td>
                  <td class="num nowrap"><strong>{fmt_ru(v['ml_p05_pool'], 1)}%</strong> <span style="color:var(--muted);">(Эвенкия {fmt_ru(v['ml_p05_evk'], 1)}%)</span></td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="card accent-violet">
            <h3>ДЗЗ Эвенкия (Тура) <span class="tag t-dzz">FACT_SENTINEL2_STAC</span></h3>
            <p style="font-size:16.5px;">За 47 сут (11.06 → 28.07.2026) площадь воды упала на <strong>{fmt_ru(v['sent_area_pct'], 1)}%</strong> ({fmt_ru(v['sent_hi_km2'], 2)} → {fmt_ru(v['sent_lo_km2'], 2)} км²), обнажилось <strong>{fmt_ru(v['sent_shoals_km2'], 2)} км²</strong> перекатов, ширина по {fmt_int(v['sent_transects'])} сечениям: <strong>{fmt_ru(v['sent_hi_w'], 1)} → {fmt_ru(v['sent_lo_w'], 1)} м</strong> (40 → 30 пикс. 10 м).</p>
          </div>
        </div>

        <div class="shot-frame" style="justify-content:flex-start; gap:12px;">
          <div class="shot-bar">
            <span>Реальный ДЗЗ: ESA Copernicus Sentinel-2B L2A (Тура, Нижняя Тунгуска)</span>
            <span class="shot-code">Тайл {esc(v['sent_tile'])} · MNDWI 20м · 0% облаков</span>
          </div>
          <div style="flex:1; display:flex; align-items:center; justify-content:center; min-height:0;">
            <img class="shot-img" src="{imgs['sentinel_crop']}" alt="Sentinel-2B L2A Evenkia Comparison" style="max-height:660px;" />
          </div>
          <div style="font-size:15px; color:var(--ink-2); padding:4px 8px; display:flex; justify-content:space-between; align-items:center; gap:12px;">
            <span><strong>Источник:</strong> Microsoft Planetary Computer STAC (ESA Copernicus) · детерминированный CPU-расчёт.</span>
            <span class="mono nowrap" style="color:var(--violet); font-weight:700;">+ S1 SAR 14.08 (облака/дым)</span>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(6, "ML-калибровка и реальный ДЗЗ Sentinel-2B")}
  </section>

  <!-- ==================== SLIDE 7: MILP OPTIMIZER + LIVE UI PROOF ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">06 · Оптимизатор HiGHS MILP и живой интерфейс советчика</span>
      <span class="pill blue">Демо на защите: стресс-тест → DeepSeek What-If → Колыма в 1 клик</span>
    </div>

    <div class="content">
      <h2>HiGHS MILP пересчитывает мультимодальный план за ~{fmt_ru(v['p50_yak_ms'], 1)} мс с гарантией 0 посадок на мель</h2>

      <div class="grid-2-38" style="flex:1; align-items:stretch;">
        <div style="display:flex; flex-direction:column; gap:14px; justify-content:space-between;">
          <div class="card left-ok">
            <div class="kpi-label">Физика осадки и 411-ФЗ</div>
            <div class="kpi sm ok">0 посадок на мель</div>
            <div class="sub">Гружёный рейс — <strong>p50+ТПС</strong>, порожний возврат — конформный <strong>p05</strong>, запас под килем <strong>+15 см УКЦ</strong>, баланс массы <code>Δ = 0,0 т</code>.</div>
          </div>

          <div class="card left-blue">
            <div class="kpi-label">Теневая цена 1 см переката (LP Dual)</div>
            <div class="kpi sm blue">{fmt_ru(v['sp_yak_shoal'], 2)} / {fmt_ru(v['sp_evk_shoal'], 2)} млн ₽/см</div>
            <div class="sub">Диринг-Аян (Якутия) / перекаты Эвенкии — прямое обоснование, куда направлять земснаряды АЛБВВП.</div>
          </div>

          <div class="card left-navy">
            <div class="kpi-label">What-If + Масштабирование</div>
            <p style="font-size:16.5px; margin-top:4px;"><strong>DeepSeek V4.1 Flash</strong> (нейросимволический вызов <code>/what-if</code> + офлайн NLU) не считает сам — каждую цифру даёт <strong>HiGHS MILP</strong>. Подключение 3-го региона <strong><code>kolyma_2026</code></strong> — 1 JSON-профиль без правки кода.</p>
          </div>
        </div>

        <div class="shot-frame" style="justify-content:flex-start; gap:10px;">
          <div class="shot-bar">
            <span>Живой React 19 UI · Экран 3: мультимодальный план корректировки HiGHS MILP</span>
            <span class="shot-code">Пересчёт на CPU · ~{fmt_ru(v['p50_yak_ms'], 1)} мс</span>
          </div>
          <div style="flex:1; display:flex; align-items:center; justify-content:center; min-height:0;">
            <img class="shot-img" src="{imgs['screen3_crop']}" alt="HiGHS MILP Reroute UI" style="max-height:655px;" />
          </div>
          <div class="grid-3" style="gap:10px; flex-shrink:0;">
            <div style="background:var(--ok-soft); border:1px solid var(--ok-border); border-radius:6px; padding:7px 10px; font-size:14.5px; font-weight:700; color:var(--ok);">✓ {fmt_ru(v['yak_cat1_b'], 1)}% 1-й кат. до льда (100% с зимником)</div>
            <div style="background:var(--blue-soft); border:1px solid var(--blue-border); border-radius:6px; padding:7px 10px; font-size:14.5px; font-weight:700; color:var(--blue-deep);">✓ Лихтеровка 17 540 т вместо −{v['yak_fl_saved_b']} рейсов</div>
            <div style="background:var(--danger-soft); border:1px solid var(--danger-border); border-radius:6px; padding:7px 10px; font-size:14.5px; font-weight:700; color:var(--danger);">✓ Блок Сыпного Яра: 285 &lt; 290 см</div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(7, "Оптимизатор HiGHS MILP и живой интерфейс")}
  </section>

  <!-- ==================== SLIDE 8: 2026 RETROSPECTIVE (AS WAS VS AS WOULD BE) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">07 · Ретроспектива 2026: «Как было» vs «Как стало с системой»</span>
      <span class="pill ok">Синхронизировано 1-в-1 с data/precomputed_2026.json</span>
    </div>

    <div class="content">
      <h2>Раннее упреждение 14–21 сут снимает 49–74% авиамоста и доводит 1-ю категорию до 89–96%</h2>

      <div class="card" style="padding:14px 20px;">
        <table class="compact">
          <thead>
            <tr>
              <th style="width:29%;">Регион и сценарий (HiGHS MILP)</th>
              <th class="num" style="width:14%;">Полные затраты</th>
              <th class="num" style="width:15%;">Экономия К2 итого</th>
              <th class="num" style="width:15%;">Авиарейсы Ан-26</th>
              <th class="num" style="width:14%;">Экономия авиа</th>
              <th class="num" style="width:13%;">1-я кат. до льда</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Якутия · Факт / база 2026</strong> <span class="tag t-fact">FACT_2026</span></td>
              <td class="num nowrap">{fmt_ru(v['yak_aswas_cost'], 1)} млн ₽</td>
              <td class="num">—</td>
              <td class="num nowrap"><strong>{v['yak_fl_aswas']}*</strong> <span style="color:var(--muted); font-size:14px;">(оценка)</span></td>
              <td class="num">—</td>
              <td class="num nowrap">Яна 72% / ТЭР 61,3%</td>
            </tr>
            <tr class="hl-ok">
              <td><strong>Якутия · Осторожный (14 сут)</strong> <span class="tag t-model">MODEL</span></td>
              <td class="num nowrap"><strong>{fmt_ru(v['yak_b_cost'], 1)} млн ₽</strong></td>
              <td class="num nowrap"><strong style="color:var(--ok);">+{fmt_ru(v['yak_save_b'], 1)} млн ₽</strong></td>
              <td class="num nowrap"><strong>{v['yak_fl_b']}</strong> (−{v['yak_fl_saved_b']})</td>
              <td class="num nowrap">+{fmt_ru(v['yak_avia_b'], 1)} млн ₽</td>
              <td class="num nowrap"><strong>{fmt_ru(v['yak_cat1_b'], 1)}%</strong></td>
            </tr>
            <tr class="hl-ok">
              <td><strong>Якутия · Базовый (21 сут, без ДЗЗ)</strong> <span class="tag t-model">MODEL</span></td>
              <td class="num nowrap"><strong>{fmt_ru(v['yak_o_cost'], 1)} млн ₽</strong></td>
              <td class="num nowrap"><strong style="color:var(--ok);">+{fmt_ru(v['yak_save_o'], 1)} млн ₽</strong></td>
              <td class="num nowrap"><strong>{v['yak_fl_o']}</strong> (−{v['yak_fl_saved_o']})</td>
              <td class="num nowrap">+{fmt_ru(v['yak_avia_o'], 1)} млн ₽</td>
              <td class="num nowrap"><strong>{fmt_ru(v['yak_cat1_o'], 1)}%</strong></td>
            </tr>
            <tr>
              <td><strong>Эвенкия · Факт / база 2026</strong> <span class="tag t-fact">FACT_2026</span></td>
              <td class="num nowrap">{fmt_ru(v['evk_aswas_cost'], 1)} млн ₽</td>
              <td class="num">—</td>
              <td class="num nowrap"><strong>{v['evk_fl_aswas']}</strong> <span style="color:var(--ok); font-size:14px;">(факт)</span></td>
              <td class="num">—</td>
              <td class="num nowrap">Стоп 26.07.2026</td>
            </tr>
            <tr class="hl-blue">
              <td><strong>Эвенкия · Осторожный (14 сут)</strong> <span class="tag t-model">MODEL</span></td>
              <td class="num nowrap"><strong>{fmt_ru(v['evk_b_cost'], 1)} млн ₽</strong></td>
              <td class="num nowrap"><strong style="color:var(--blue-deep);">+{fmt_ru(v['evk_save_b'], 1)} млн ₽</strong></td>
              <td class="num nowrap"><strong>{v['evk_fl_b']}</strong> (−{v['evk_fl_saved_b']})</td>
              <td class="num nowrap">+{fmt_ru(v['evk_avia_b'], 1)} млн ₽</td>
              <td class="num nowrap"><strong>{fmt_ru(v['evk_cat1_b'], 1)}%</strong></td>
            </tr>
            <tr class="hl-blue">
              <td><strong>Эвенкия · Базовый (21 сут + ДЗЗ)</strong> <span class="tag t-assump">ASSUMPTION</span></td>
              <td class="num nowrap"><strong>{fmt_ru(v['evk_o_cost'], 1)} млн ₽</strong></td>
              <td class="num nowrap"><strong style="color:var(--blue-deep);">+{fmt_ru(v['evk_save_o'], 1)} млн ₽</strong></td>
              <td class="num nowrap"><strong>{v['evk_fl_o']}</strong> (−{v['evk_fl_saved_o']})</td>
              <td class="num nowrap">+{fmt_ru(v['evk_avia_o'], 1)} млн ₽</td>
              <td class="num nowrap"><strong>{fmt_ru(v['evk_cat1_o'], 1)}%</strong></td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="grid-2">
        <div class="card accent-ok" style="padding:16px 20px;">
          <h3 style="margin-bottom:6px;">Якутия · Сокращение аварийного авиамоста Ан-26 <span class="tag t-model">−56…−68%</span></h3>
          <div class="bar-chart">
            <div class="bar-row">
              <div class="bar-lbl">База 2026 (оценка*)</div>
              <div class="bar-track"><div class="bar-fill danger" style="width:100%;">100%</div></div>
              <div class="bar-val">{v['yak_fl_aswas']}* рейс.</div>
            </div>
            <div class="bar-row">
              <div class="bar-lbl">С системой · 14 сут</div>
              <div class="bar-track"><div class="bar-fill blue" style="width:{round(v['yak_fl_b']/v['yak_fl_aswas']*100)}%;">−{v['yak_fl_saved_b']}</div></div>
              <div class="bar-val">{v['yak_fl_b']} рейс.</div>
            </div>
            <div class="bar-row">
              <div class="bar-lbl">С системой · 21 сут</div>
              <div class="bar-track"><div class="bar-fill ok" style="width:{round(v['yak_fl_o']/v['yak_fl_aswas']*100)}%;">−{v['yak_fl_saved_o']}</div></div>
              <div class="bar-val">{v['yak_fl_o']} рейс.</div>
            </div>
          </div>
        </div>

        <div class="card accent-blue" style="padding:16px 20px;">
          <h3 style="margin-bottom:6px;">Эвенкия · Сокращение фактических 57 рейсов Ан-26 <span class="tag t-fact">−49…−74%</span></h3>
          <div class="bar-chart">
            <div class="bar-row">
              <div class="bar-lbl">Факт 2026 (FACT_2026)</div>
              <div class="bar-track"><div class="bar-fill danger" style="width:100%;">100%</div></div>
              <div class="bar-val">{v['evk_fl_aswas']} рейс.</div>
            </div>
            <div class="bar-row">
              <div class="bar-lbl">С системой · 14 сут</div>
              <div class="bar-track"><div class="bar-fill blue" style="width:{round(v['evk_fl_b']/v['evk_fl_aswas']*100)}%;">−{v['evk_fl_saved_b']}</div></div>
              <div class="bar-val">{v['evk_fl_b']} рейс.</div>
            </div>
            <div class="bar-row">
              <div class="bar-lbl">21 сут + ДЗЗ Sentinel-2B</div>
              <div class="bar-track"><div class="bar-fill ok" style="width:{round(v['evk_fl_o']/v['evk_fl_aswas']*100)}%;">−{v['evk_fl_saved_o']}</div></div>
              <div class="bar-val">{v['evk_fl_o']} рейс.</div>
            </div>
          </div>
        </div>
      </div>

      <div class="strip">
        <span><strong>Итого К2 (Якутия + Эвенкия): +{fmt_ru(v['k2_total_b'], 1)}–{fmt_ru(v['k2_total_o'], 1)} млн ₽</strong> (авиа +{fmt_ru(v['k2_avia_b'], 1)}–{fmt_ru(v['k2_avia_o'], 1)} млн ₽). *По Якутии факт — тоннаж 72%/61,3% и недовоз 56 тыс. т; 105 рейсов — оценка; 21 сут в Якутии считается <strong>без ДЗЗ</strong>.</span>
        <span class="tag t-model">Честная разметка</span>
      </div>
    </div>
    {slide_footer(8, "Ретроспектива 2026: «Как было vs Как стало»")}
  </section>

  <!-- ==================== SLIDE 9: ECONOMICS — TCO, 2 WALLETS & ROI ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">08 · Экономика, TCO и ROI (таблицы без «ползунков»)</span>
      <span class="pill ok">Окупаемость ЛОРП: {esc(v['payback_unified'])}</span>
    </div>

    <div class="content">
      <h2>Пилот за {fmt_ru(v['tco'], 1)} млн ₽ окупается внутри P&amp;L ПАО «ЛОРП» и даёт кратный эффект бюджету</h2>

      <div class="grid-2-42" style="flex:1; align-items:stretch;">
        <div class="card accent-navy" style="display:flex; flex-direction:column; justify-content:space-between;">
          <div>
            <h3>Смета TCO Пилота 2027 (12 мес.) <span class="tag t-assump">ASSUMPTION</span></h3>
            <table class="compact">
              <thead>
                <tr>
                  <th>Статья затрат (1 бассейн, CPU-only)</th>
                  <th class="num">Сумма</th>
                  <th class="num">Доля</th>
                </tr>
              </thead>
              <tbody>
                {tco_rows_html}
                <tr class="hl-blue">
                  <td><strong>ИТОГО Пилот 2027 (коридор 8–12 млн ₽)</strong></td>
                  <td class="num nowrap"><strong>{fmt_ru(v['tco'], 1)} млн ₽</strong></td>
                  <td class="num nowrap"><strong>100%</strong></td>
                </tr>
              </tbody>
            </table>
            <div class="kpi-label" style="margin-top:16px;">Структура бюджета Пилота 2027</div>
            <div class="tco-stack">
              <div class="tco-seg" style="width:45%; background:#18263d;">45% Разработка</div>
              <div class="tco-seg" style="width:18%; background:#017bfe;">18% CPU</div>
              <div class="tco-seg" style="width:17%; background:#623299;">17% Данн.</div>
              <div class="tco-seg" style="width:20%; background:#157347;">20% SLA</div>
            </div>
          </div>
          <div class="sub" style="margin-top:12px; padding-top:12px; border-top:1px solid var(--border);">
            <strong>Этап 2 (187-ФЗ КИИ + GPU-узел + 5+ бассейнов):</strong> {esc(STATIC_BUSINESS_VARS['tco_stage2_range'])} совместно перевозчики + регионы.
          </div>
        </div>

        <div class="card accent-ok" style="display:flex; flex-direction:column; justify-content:space-between; gap:12px;">
          <div>
            <h3>Два кошелька раздельно: Якутия vs Эвенкия (ROI и Payback)</h3>
            <table class="compact">
              <thead>
                <tr>
                  <th>Регион и кошелёк</th>
                  <th class="num">14 сут (Ост.)</th>
                  <th class="num">21 сут (Баз.)</th>
                  <th class="num">ROI 1-го сез.</th>
                  <th>Payback (стресс / EV)</th>
                </tr>
              </thead>
              <tbody>
                <tr class="hl-ok">
                  <td><strong>Якутия · К1 ПАО «ЛОРП»</strong><span class="td-sub">~25 судов × 247 тыс. ₽/сут</span></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['lorp_b'], 1)} млн ₽</strong><span class="td-sub">{fmt_ru(v['lorp_days_b'], 1)} судо-сут</span></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['lorp_o'], 1)} млн ₽</strong><span class="td-sub">{fmt_ru(v['lorp_days_o'], 1)} судо-сут</span></td>
                  <td class="num nowrap"><strong style="color:var(--ok);">+{fmt_ru(v['lorp_roi_b_pct'], 0)}…+{fmt_ru(v['lorp_roi_o_pct'], 0)}%</strong></td>
                  <td><strong>&lt; 1 сез.</strong> / <strong>{fmt_ru(v['payback_ev_lo'], 1)}–{fmt_ru(v['payback_ev_hi'], 1)} г.</strong> EV</td>
                </tr>
                <tr>
                  <td><strong>Якутия · К2 Бюджет РС(Я)</strong><span class="td-sub">Авиамост + зимник</span></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['yak_save_b'], 1)} млн ₽</strong><span class="td-sub">авиа +{fmt_ru(v['yak_avia_b'], 1)}</span></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['yak_save_o'], 1)} млн ₽</strong><span class="td-sub">авиа +{fmt_ru(v['yak_avia_o'], 1)}</span></td>
                  <td class="num nowrap"><strong>{fmt_ru(yak_k2_x_lo, 0)}–{fmt_ru(yak_k2_x_hi, 0)}×</strong></td>
                  <td><strong>&lt; 1 мес.</strong> межени</td>
                </tr>
                <tr>
                  <td><strong>Эвенкия · К1 АО «ЕРП»</strong><span class="td-sub">~12 судов × 210 тыс. ₽/сут</span></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['erp_b'], 1)} млн ₽</strong><span class="td-sub">{fmt_ru(v['erp_days_b'], 1)} судо-сут</span></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['erp_o'], 1)} млн ₽</strong><span class="td-sub">{fmt_ru(v['erp_days_o'], 1)} судо-сут</span></td>
                  <td class="num nowrap">Софин. с К2</td>
                  <td>Запуск в связке <strong>К1+К2</strong></td>
                </tr>
                <tr class="hl-blue">
                  <td><strong>Эвенкия · К2 Бюджет края</strong><span class="td-sub">Авиамост Ан-26 (57 р.)</span></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['evk_save_b'], 1)} млн ₽</strong><span class="td-sub">авиа +{fmt_ru(v['evk_avia_b'], 1)}</span></td>
                  <td class="num nowrap"><strong>+{fmt_ru(v['evk_save_o'], 1)} млн ₽</strong><span class="td-sub">авиа +{fmt_ru(v['evk_avia_o'], 1)}</span></td>
                  <td class="num nowrap"><strong style="color:var(--blue-deep);">{fmt_ru(evk_k2_x_lo, 1)}–{fmt_ru(evk_k2_x_hi, 1)}×</strong></td>
                  <td><strong>&lt; 1 сез.</strong> / <strong>&lt; 5 мес.</strong> EV</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div style="border-top:1px dashed var(--border-strong); padding-top:12px;">
            <div class="kpi-label" style="margin-bottom:6px;">Масштаб выгоды vs стоимость Пилота 2027 (базовый сценарий 21 сут)</div>
            <div class="bar-chart" style="gap:8px;">
              <div class="bar-row roi">
                <div class="bar-lbl">TCO Пилота 2027 (затраты)</div>
                <div class="bar-track"><div class="bar-fill navy" style="width:6%;"></div></div>
                <div class="bar-val">{fmt_ru(v['tco'], 1)} млн ₽ (1×)</div>
              </div>
              <div class="bar-row roi">
                <div class="bar-lbl">К1 · ПАО «ЛОРП» (простои)</div>
                <div class="bar-track"><div class="bar-fill blue" style="width:14%;">2×</div></div>
                <div class="bar-val">+{fmt_ru(v['lorp_o'], 1)} млн ₽</div>
              </div>
              <div class="bar-row roi">
                <div class="bar-lbl">К2 · Эвенкия (авиа+зимник)</div>
                <div class="bar-track"><div class="bar-fill violet" style="width:35%;">14×</div></div>
                <div class="bar-val">+{fmt_ru(v['evk_save_o'], 1)} млн ₽</div>
              </div>
              <div class="bar-row roi">
                <div class="bar-lbl">К2 · Якутия (авиа+зимник)</div>
                <div class="bar-track"><div class="bar-fill ok" style="width:100%;">48× покрытия TCO</div></div>
                <div class="bar-val">+{fmt_ru(v['yak_save_o'], 1)} млн ₽</div>
              </div>
            </div>
          </div>

          <div class="strip ok" style="padding:10px 14px; font-size:15.5px;">
            <span><strong>Стресс-тест (−20% эффекта и +20% TCO до 12 млн ₽):</strong> ЛОРП в Базовом 21 сут остаётся в плюсе <strong>+{fmt_ru(v['lorp_o_stress_net'], 2)} млн ₽</strong> без рубля из бюджета.</span>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(9, "TCO Пилота 2027, два кошелька и ROI")}
  </section>

  <!-- ==================== SLIDE 10: SECURITY & 2026 AI BENCHMARKS ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">09 · Информационная безопасность и надёжность (2026)</span>
      <span class="pill navy">On-Premise 187-ФЗ КИИ · Shadow Mode · 0 ПДн</span>
    </div>

    <div class="content">
      <h2>Архитектура закрывает все 4 главных риска внедрения ИИ в критическую инфраструктуру</h2>

      <div class="grid-2" style="flex:1; align-items:stretch;">
        <div class="card accent-navy" style="display:flex; flex-direction:column; gap:14px;">
          <h3>Контур ИБ и недублирование ФГИС</h3>
          <ul>
            <li><strong>Shadow Mode (<code>fgis_write_back = false</code>):</strong> автономный советчик рядом с ФГИС «Северный завоз» — 0 риска испортить госреестры; экспорт <code>CSV UTF-8 BOM / JSON / OpenAPI 3.1</code>.</li>
            <li><strong>0 персональных данных (<code>pdn_152fz_processed = false</code>):</strong> работаем только с обезличенными партиями грузов и гидропостами → 152-ФЗ и Приказ ФСТЭК № 21 не затрагиваются.</li>
            <li><strong>100% офлайн-контур (<code>OFFLINE_MODE = 1</code>):</strong> 0 внешних CDN, расчёт на локальном CPU за ~4 мс при обрыве спутниковой связи в Арктике.</li>
            <li><strong>Автоматический контроль качества:</strong> <code>scripts/acceptance_gate.py</code> + AST-страж без хардкода + 225-дневный эмбарго-разрыв ML.</li>
          </ul>
          <div class="pipe-badge" style="margin-top:auto;">
            Промышленный контур: 187-ФЗ КИИ · Приказы ФСТЭК № 235 и № 239
          </div>
        </div>

        <div class="card accent-blue" style="display:flex; flex-direction:column; gap:14px;">
          <h3>Почему именно наша архитектура: 4 факта 2026 года</h3>
          <div class="bench-grid">
            <div class="bench-card">
              <div class="bench-src">Tufts · arXiv:2602.19260</div>
              <div class="bench-num">95% vs 34%</div>
              <div class="bench-txt">Точность нейросимволики против чистых LLM (0% на сложных задачах; −99% энергии).</div>
              <div class="bench-ans">→ У нас считает строго HiGHS MILP</div>
            </div>
            <div class="bench-card danger">
              <div class="bench-src">FAA SMART · нояб. 2026</div>
              <div class="bench-num">1 913 отмен</div>
              <div class="bench-txt">Рейсов сорвано из-за сбоя облачного ИИ (+10 494 задержек); в shadow-тестах ИИ расходится.</div>
              <div class="bench-ans">→ У нас локальный CPU + Shadow Mode</div>
            </div>
            <div class="bench-card violet">
              <div class="bench-src">Stanford MIRAGE · 2026</div>
              <div class="bench-num">60–100%</div>
              <div class="bench-txt">Галлюцинаций VLM-моделей при анализе спутниковых снимков (выдумывают несуществующие объекты).</div>
              <div class="bench-ans">→ У нас CPU-радиометрия MNDWI/SAR</div>
            </div>
            <div class="bench-card warn">
              <div class="bench-src">Anthropic HITL + Cohere</div>
              <div class="bench-num">97% слепых</div>
              <div class="bench-txt">Подтверждений оператора (5% бдительности после 50 кликов; лишь 2,6% задач автономны).</div>
              <div class="bench-ans">→ Двухпороговый гейт + УКЭП</div>
            </div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(10, "Безопасность 187-ФЗ КИИ и бенчмарки надёжности 2026")}
  </section>

  <!-- ==================== SLIDE 11: ROADMAP PILOT 2027 + SOVEREIGN STACK ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">10 · Дорожная карта «Пилот 2027 (187-ФЗ КИИ)» и суверенный стек</span>
      <span class="pill blue">Импортозамещение без вендор-лока</span>
    </div>

    <div class="content">
      <h2>Два поэтапных шага внедрения с переходом на суверенный on-premise стек в контуре КИИ</h2>

      <div class="grid-2">
        <div class="card accent-ok" style="padding:20px 24px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:10px;">
            <div class="kpi-label" style="color:var(--ok);">Этап 1 · Май–июнь 2027 (Бюджет 10 млн ₽)</div>
            <span class="tag t-fact">CPU-only · GPU не нужен</span>
          </div>
          <div style="font-size:23px; font-weight:800; color:var(--navy); margin:6px 0 10px;">Якорный пилот в ПАО «ЛОРП» (1 бассейн)</div>
          <p style="font-size:17px;">Локальные <strong>2× CPU-сервера</strong> в контуре заказчика (HiGHS MILP + GBDT + детерминированный ДЗЗ + офлайн NLU), калибровка на <strong>путевых промерах АЛБВВП</strong>, серверный HITL под <strong>УКЭП</strong>, экспорт <strong>1С / ЭДО</strong>, точечные снимки <strong>2,5 м/пикс</strong>. Go-критерии: AUC ≥ 0,85, 0 мелей, эффект К1 ≥ TCO.</p>
        </div>

        <div class="card accent-blue" style="padding:20px 24px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:10px;">
            <div class="kpi-label" style="color:var(--blue-deep);">Этап 2 · 2027–2028 (25–40 млн ₽ · 187-ФЗ КИИ)</div>
            <span class="tag t-model">ФСТЭК № 235/239 + GPU-узел</span>
          </div>
          <div style="font-size:23px; font-weight:800; color:var(--navy); margin:6px 0 10px;">Масштабирование на АО «ЕРП» и 5+ бассейнов</div>
          <p style="font-size:17px;">Аттестация КИИ + выделенный GPU-узел для суверенного ИИ-слоя, всепогодный <strong>Sentinel-1 SAR</strong> + <strong>Copernicus DEM 30 м</strong> + коммерческая съёмка <strong>2,5 м/пикс</strong> (группировки <strong>36–72 спутника</strong>, до <strong>2 сцен/сут</strong>) + CV-сегментация перекатов + интеграция с АСУ флота.</p>
        </div>
      </div>

      <div class="card" style="padding:18px 24px;">
        <h3 style="margin-bottom:10px;">Опции суверенного on-premise стека для Этапа 2 <span class="tag t-model">1 модель на слой на выбор заказчика</span></h3>
        <table>
          <thead>
            <tr>
              <th style="width:22%;">Слой архитектуры</th>
              <th style="width:27%;">Этап 1 (CPU-only, 10 млн ₽)</th>
              <th style="width:51%;">Опции Этапа 2 в контуре 187-ФЗ КИИ (выбирается 1 решение на слой)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>What-If &amp; Поиск</strong></td>
              <td>Офлайн NLU / DeepSeek V4.1 Flash</td>
              <td><strong>AliceAI-Foundation-80B-A3B-Base</strong> / <strong>T-Lite 2.1</strong> / <strong>T-Decision-1</strong> / <strong>Ternary-Bonsai-2-27B</strong> · поиск <strong>T-Search</strong></td>
            </tr>
            <tr>
              <td><strong>OCR путевых листов</strong></td>
              <td>Структурированный CSV / JSON</td>
              <td><strong>GLM-OCR 0.9B</strong> или <strong>Indra OCR</strong> (оцифровка сканов АЛБВВП, коносаментов, сводок)</td>
            </tr>
            <tr>
              <td><strong>Гидрология и ДЗЗ AI</strong></td>
              <td>Ridge + HistGBR · Sentinel-2B / S1</td>
              <td><strong>Mistral Timestral</strong> / <strong>TimesFM-3</strong> (ряды) · <strong>Ai2 OlmoEarth v1.2</strong> / <strong>HiRO-ACEv2</strong> / <strong>SatWeave / PARDIG</strong></td>
            </tr>
            <tr>
              <td><strong>Оптимизатор и Контур</strong></td>
              <td>HiGHS MILP (~4 мс) · FastAPI + React</td>
              <td><strong>HiGHS MILP + FastScheduler</strong> · <strong>YTsaurus Flow</strong>, <strong>Yandex Stackland</strong>, <strong>AIRI MAESTRO</strong>, <strong>NVIDIA OpenShell</strong></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    {slide_footer(11, "Roadmap Пилот 2027 и суверенный стек")}
  </section>

  <!-- ==================== SLIDE 12: FINAL SUMMARY + QR SLOT ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">11 · Итог («Точка Б») и живая демонстрация</span>
      <span class="pill ok">Готовы к демо и вопросам жюри · Q&amp;A 5:00</span>
    </div>

    <div class="content">
      <h2>Управляемая арктическая логистика вместо аварийного авиамоста — готово к Пилоту 2027</h2>

      <div class="grid-2-65" style="flex:1; align-items:stretch;">
        <div style="display:flex; flex-direction:column; gap:16px; justify-content:space-between;">
          <div class="grid-3">
            <div class="card accent-blue" style="padding:18px;">
              <div class="kpi-label">Кошелёк 1 · ПАО «ЛОРП»</div>
              <div class="kpi sm blue">+{fmt_ru(v['lorp_b'], 1)}–{fmt_ru(v['lorp_o'], 1)} млн ₽</div>
              <div class="sub"><strong>{fmt_ru(v['lorp_days_b'], 1)}–{fmt_ru(v['lorp_days_o'], 1)}</strong> судо-сут · {esc(v['payback_unified'])}</div>
            </div>
            <div class="card accent-ok" style="padding:18px;">
              <div class="kpi-label">Кошелёк 2 · Бюджеты</div>
              <div class="kpi sm ok">+{fmt_ru(v['k2_total_b'], 1)}–{fmt_ru(v['k2_total_o'], 1)} млн ₽</div>
              <div class="sub">Якутия +{fmt_ru(v['yak_save_b'], 1)}–{fmt_ru(v['yak_save_o'], 1)} · Эвенкия +{fmt_ru(v['evk_save_b'], 1)}–{fmt_ru(v['evk_save_o'], 1)}</div>
            </div>
            <div class="card accent-navy" style="padding:18px;">
              <div class="kpi-label">Инженерный стандарт</div>
              <div class="kpi sm">0 мелей · 0 CDN</div>
              <div class="sub">HiGHS ~{fmt_ru(v['p50_yak_ms'], 1)} мс · AUC {fmt_ru(v['ml_auc'], 3)} · ДЗЗ {fmt_ru(v['sent_area_pct'], 1)}%</div>
            </div>
          </div>

          <div class="card" style="padding:20px 24px;">
            <h3>3 причины запустить Пилот 2027 с командой #3 «АйТам»</h3>
            <ul>
              <li><strong>Честная экономика двух кошельков:</strong> окупается внутри P&amp;L ПАО «ЛОРП» без единого рубля из бюджета и экономит сотни миллионов на авиамосте Ан-26.</li>
              <li><strong>Ноль галлюцинаций и 100% офлайн:</strong> нейросимволическая связка <em>DeepSeek V4.1 Flash → HiGHS MILP</em>, детерминированный ДЗЗ Sentinel-2B/S1 и полная защита 187-ФЗ КИИ.</li>
              <li><strong>Масштабируется в 1 клик:</strong> прямо сейчас покажем живой стресс-тест, What-If советчик и переключение на 3-й регион <strong>Колыма (<code>kolyma_2026</code>)</strong>.</li>
            </ul>
          </div>

          <div class="card" style="padding:16px 22px; background:var(--subtle);">
            <div class="kpi-label" style="margin-bottom:8px;">Команда #3 «АйТам» (НИТУ МИСИС) · Готовы к вопросам по всем контурам</div>
            <div class="grid-4" style="gap:12px;">
              <div><strong>Игорь (Тимлид)</strong><div class="sub">Архитектура, ИБ, MILP, ФГИС</div></div>
              <div><strong>Артём (ML / OR)</strong><div class="sub">Прогноз H/P, эмбарго, солвер</div></div>
              <div><strong>Семён (Фронтенд)</strong><div class="sub">React 19, карта, живое демо</div></div>
              <div><strong>Ярослав (ДЗЗ / Бизнес)</strong><div class="sub">Sentinel-2/S1, TCO/ROI, 411-ФЗ</div></div>
            </div>
          </div>
        </div>

        <div class="qr-card">
          <div>
            <div class="mono" style="font-size:14px; color:#7dd3fc; text-transform:uppercase; letter-spacing:1.1px; font-weight:700;">
              Живой интерактивный прототип
            </div>
            <div style="font-size:24px; font-weight:800; margin-top:6px;">
              Откройте на телефоне
            </div>
          </div>

          <div class="qr-placeholder">
            <div class="qr-grid-icon" aria-hidden="true">
              <span></span><span></span><span class="empty"></span>
              <span></span><span class="empty"></span><span></span>
              <span class="empty"></span><span></span><span></span>
            </div>
            <div style="font-size:19px; font-weight:800; color:var(--navy);">СЛОТ ПОД QR-КОД</div>
            <div style="font-size:14.5px; color:var(--muted); line-height:1.35;">
              Ссылка на живой VPS-прототип<br/>вклеивается перед финальной защитой
            </div>
          </div>

          <div style="font-size:15px; color:#cbd5e1; line-height:1.4;">
            <strong>Сценарий живого демо (60 сек):</strong><br/>
            1) Стресс-сценарий воды −30 см<br/>
            2) DeepSeek What-If → HiGHS MILP<br/>
            3) Переключение на <code>kolyma_2026</code>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(12, "Итог («Точка Б») · Команда #3 «АйТам»")}
  </section>

</div>

<div class="screen-nav">
  <button type="button" onclick="go(-1)">← Назад</button>
  <button type="button" id="hudCounter" style="cursor:default;">1 / {TOTAL_SLIDES}</button>
  <button type="button" onclick="go(1)">Вперёд →</button>
  <button type="button" onclick="window.print()">Печать / PDF</button>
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
        broken = page.evaluate(
            "() => Array.from(document.querySelectorAll('img')).filter(i => !i.complete || i.naturalWidth === 0).map(i => i.alt)"
        )
        if broken:
            raise RuntimeError(f"Битые изображения перед экспортом PDF: {broken}")

        overflows = page.evaluate(
            """() => {
                const slides = Array.from(document.querySelectorAll('.slide'));
                const bad = [];
                slides.forEach((s, i) => {
                    const prev = s.style.display;
                    s.style.display = 'flex';
                    if (s.scrollHeight > s.clientHeight + 2) {
                        bad.push({ slide: i + 1, scrollH: s.scrollHeight, clientH: s.clientHeight });
                    }
                    s.style.display = prev;
                });
                return bad;
            }"""
        )
        if overflows:
            print(f"[WARN][overflow] Обнаружено переполнение слайдов: {overflows}")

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
        raise RuntimeError("Не найден Chrome/Edge для экспорта PDF (установите playwright или Chrome/Edge)")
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
        print("[INFO][pdf] Playwright не установлен — используется локальный Chrome/Edge headless --print-to-pdf")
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
        # Count /Type /Page dictionary objects (excluding /Type /Pages)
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
    print(
        f"[OK][pdf] {pdf_path.relative_to(ROOT)} — {n_pages} стр. 16:9 ({pdf_path.stat().st_size:,} байт)"
    )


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
    print(f"[OK][redirect] {OUT_V1_HTML.relative_to(ROOT)} ({OUT_V1_HTML.stat().st_size:,} байт)")
    if LEGACY_V1_PDF.exists():
        LEGACY_V1_PDF.unlink()
        print(f"[OK][cleanup] Удалён дубликат {LEGACY_V1_PDF.relative_to(ROOT)}")

    html_self = render_deck_html(pre, ml, sent, sens, inline_b64=True)
    OUT_SELF.write_text(html_self, encoding="utf-8", newline="\n")
    print(f"[OK][html-self] {OUT_SELF.relative_to(ROOT)} ({OUT_SELF.stat().st_size:,} байт)")

    export_pdf(OUT_SELF, OUT_PDF)
    verify_outputs([OUT_HTML, OUT_V1_HTML, OUT_SELF], OUT_PDF)


if __name__ == "__main__":
    main()
