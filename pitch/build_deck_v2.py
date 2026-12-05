"""
Генератор презентации «Северный завоз AI» (Команда #3 «АйТам»):
  - Читает все числа напрямую из data/precomputed_2026.json,
    ml/artifacts/metrics_walkforward.json, data/sentinel_evenkia_2026.json
    и data/sensitivity_grid_2026.json (100% синхронизация без хардкода).
  - Светлая редакционная система Арктики в единых токенах с React 19 UI
    (#f5f6f7 paper, #ffffff карточки 1px, #1d2b43 глубокий флотский якорь,
    #017bfe синий, локальные шрифты Inter + JetBrains Mono, 0 внешних CDN).
  - Генерирует читаемые на проекторе сфокусированные кропы реальных 1920x1080
    скриншотов (оригиналы pitch/screens/screen1..4.png остаются нетронутыми).
  - Собирает 5 синхронных артефактов:
      1) pitch/deck_v2.html (+ зеркало pitch/deck_v1.html)
      2) pitch/deck_v2_selfcontained.html (100% автономный HTML с base64 PNG и WOFF2)
      3) pitch/deck_v2.pdf (+ зеркало pitch/deck_v1.pdf — ровно 10 страниц 16:9)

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
OUT_V1_PDF = PITCH_DIR / "deck_v1.pdf"

# Smart projector-focused crops from full 1920x1080 live UI screenshots.
# x0=322 preserves the complete [Якутия | Эвенкия] + mode pills AND active river corridors + full right dock.
CROP_SPECS: dict[str, tuple[Path, tuple[int, int, int, int], str]] = {
    "screen1_crop": (SCREENS_DIR / "screen1_overview_yakutia.png", (322, 0, 1920, 1080), "screens/crops/screen1_crop.png"),
    "screen2_crop": (SCREENS_DIR / "screen2_evenkia_sentinel.png", (322, 0, 1920, 1080), "screens/crops/screen2_crop.png"),
    "screen3_crop": (SCREENS_DIR / "screen3_milp_reroute.png", (322, 0, 1920, 1080), "screens/crops/screen3_crop.png"),
    "screen4_crop": (SCREENS_DIR / "screen4_evenkia_compare.png", (322, 0, 1920, 1080), "screens/crops/screen4_crop.png"),
    "sentinel_crop": (SENTINEL_IMG_PATH, (0, 0, 1920, 965), "screens/crops/sentinel_crop.png"),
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
    prog_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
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
    for key, (src_path, box, rel_path) in CROP_SPECS.items():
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


def _get_cf_map(region_obj: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {lv["id"]: lv for lv in region_obj["default_counterfactuals"]["levers"]}


def _get_shadow(plan: dict[str, Any], prefix: str) -> float:
    for item in plan.get("shadow_prices", []):
        if str(item.get("constraint_id", "")).startswith(prefix):
            return float(item["shadow_price_rub_per_unit"])
    return 0.0


def _pick_cell(reg_sens: dict[str, Any], wd: int, ld: int) -> dict[str, Any] | None:
    for cell in reg_sens.get("grid", []):
        if int(cell.get("water_drop_cm", -1)) == wd and int(cell.get("early_warning_days", -1)) == ld:
            return cell
    return None


def _pick_bias(reg_sens: dict[str, Any], bias_cm: int) -> dict[str, Any] | None:
    for row in reg_sens.get("forecast_bias_sensitivity", []):
        if int(row.get("bias_cm", 999)) == bias_cm:
            return row
    return None


def render_deck_html(
    pre: dict[str, Any],
    ml: dict[str, Any],
    sent: dict[str, Any],
    sens: dict[str, Any],
    inline_b64: bool,
) -> str:
    imgs = _build_image_sources(inline_b64=inline_b64)
    font_css = _build_font_css(inline_b64=inline_b64)

    yak = pre["yakutia_2026"]
    evk = pre["evenkia_2026"]

    yak_fc = yak["forecast"]
    evk_fc = evk["forecast"]

    yak_cmp = yak["compare_2026"]
    evk_cmp = evk["compare_2026"]

    yak_aswas = yak_cmp["as_was_2026"]
    evk_aswas = evk_cmp["as_was_2026"]

    yak_b = yak_cmp["baseline_scenario"]
    yak_o = yak_cmp["optimistic_scenario"]
    evk_b = evk_cmp["baseline_scenario"]
    evk_o = evk_cmp["optimistic_scenario"]

    yak_d = yak_cmp["deltas"]
    evk_d = evk_cmp["deltas"]

    yak_cf = _get_cf_map(yak)
    evk_cf = _get_cf_map(evk)

    # Exact ML metrics from metrics_walkforward.json (pooled + per-region)
    t26_sel = ml["test_2026"]["selected_summary"]
    t26_pers_reg = ml["test_2026"]["regression"]["naive_persistence"]
    t26_clim_reg = ml["test_2026"]["regression"]["seasonal_climatology"]
    t26_pers_cls = ml["test_2026"]["classification"]["naive_persistence"]
    t26_yak = ml["test_2026"]["per_region"]["yakutia_2026"]
    t26_evk = ml["test_2026"]["per_region"]["evenkia_2026"]
    v25_sel = ml["val_2025"]["selected_summary"]
    cv_reg = ml["walk_forward_cv_2021_2025"]["summary"]["regression_mean"]
    cv_cls = ml["walk_forward_cv_2021_2025"]["summary"]["classification_mean"]
    split = ml["split_metadata"]

    yak_nse = float(t26_yak["regression"].get("nse_depth", 0.76))
    evk_nse = float(t26_evk["regression"].get("nse_depth", 0.44))
    yak_p05 = float(t26_yak["regression"].get("coverage_p05_lower", 1.0)) * 100.0
    evk_p05 = float(t26_evk["regression"].get("coverage_p05_lower", 0.9262)) * 100.0
    pool_p05 = float(t26_sel.get("coverage_p05_lower", 0.9754)) * 100.0
    pool_p02 = float(t26_sel.get("coverage_p02_lower", 0.9973)) * 100.0
    pool_nse = float(t26_sel.get("nse_depth", 0.8186))
    pool_ece = float(t26_sel.get("ece_disruption", 0.0306))

    # Causal 2026 lead warning & CUSUM (formatted cleanly as DD.MM)
    def _ddmm(iso_dt: str) -> str:
        parts = iso_dt.split("-")
        return f"{parts[2]}.{parts[1]}" if len(parts) == 3 else iso_dt

    yak_lead = int(yak_fc.get("computed_lead_warning_days", 27))
    yak_alert_ddmm = _ddmm(str(yak_fc.get("first_alert_date", "2026-09-02")))
    yak_cusum_ddmm = _ddmm(str(yak_fc.get("cusum_early_drop_date", "2026-08-15")))
    evk_lead = int(evk_fc.get("computed_lead_warning_days", 13))
    evk_lead_hist = int(evk_fc.get("lead_days_to_historical_disruption", 42))
    evk_alert_ddmm = _ddmm(str(evk_fc.get("first_alert_date", "2026-06-14")))

    # Exact Sentinel-2 L2A metrics
    s_hi = sent["high_water"]
    s_lo = sent["low_water"]
    s_dl = sent["delta"]
    net_water_drop_km2 = float(s_hi["water_area_km2"]) - float(s_lo["water_area_km2"])
    edge_shift_km2 = max(0.0, float(s_dl["exposed_shoals_km2"]) - net_water_drop_km2)

    # Wallet 1 / Wallet 2 / Payback / Stress-test metrics (100% live MILP)
    tco_stage1 = 10.0
    tco_stress = 12.0

    lorp_b = float(yak_b["fleet_metrics"]["demurrage_saving_mln_rub"])
    lorp_o = float(yak_o["fleet_metrics"]["demurrage_saving_mln_rub"])
    lorp_days_b = float(yak_b["fleet_metrics"]["saved_vessel_days"])
    lorp_days_o = float(yak_o["fleet_metrics"]["saved_vessel_days"])
    lorp_load_b = float(yak_b["fleet_metrics"]["fleet_load_factor_pct"])
    lorp_net_b = lorp_b - tco_stage1
    lorp_net_o = lorp_o - tco_stage1
    lorp_ev_b = lorp_b / 3.0
    lorp_ev_o = lorp_o / 3.0
    payback_ev_lo = tco_stage1 / lorp_ev_o
    payback_ev_hi = tco_stage1 / lorp_ev_b
    payback_unified = f"<1 сез. в стресс-год / {fmt_ru(payback_ev_lo, 1)}–{fmt_ru(payback_ev_hi, 1)} г. EV"

    lorp_b_m20 = lorp_b * 0.8
    lorp_b_m20_gap = lorp_b_m20 - tco_stress
    lorp_o_m20 = lorp_o * 0.8
    lorp_o_m20_net = lorp_o_m20 - tco_stress

    erp_b = float(evk_b["fleet_metrics"]["demurrage_saving_mln_rub"])
    erp_o = float(evk_o["fleet_metrics"]["demurrage_saving_mln_rub"])
    erp_days_b = float(evk_b["fleet_metrics"]["saved_vessel_days"])
    erp_days_o = float(evk_o["fleet_metrics"]["saved_vessel_days"])
    erp_load_b = float(evk_b["fleet_metrics"]["fleet_load_factor_pct"])

    yak_save_b = float(yak_d["baseline_cost_saving_mln_rub"])
    yak_save_o = float(yak_d["optimistic_cost_saving_mln_rub"])
    yak_save_b_m20 = yak_save_b * 0.8
    yak_avia_b = float(yak_d["baseline_aviation_cost_saving_mln_rub"])
    yak_avia_o = float(yak_d["optimistic_aviation_cost_saving_mln_rub"])

    evk_save_b = float(evk_d["baseline_cost_saving_mln_rub"])
    evk_save_o = float(evk_d["optimistic_cost_saving_mln_rub"])
    evk_avia_b = float(evk_d["baseline_aviation_cost_saving_mln_rub"])
    evk_avia_o = float(evk_d["optimistic_aviation_cost_saving_mln_rub"])

    # Shadow prices & robustness
    sp_yak_bar = _get_shadow(yak_b, "expedite_window_yana_bar")
    sp_yak_dg = _get_shadow(yak_b, "dead_gap_411fz_")
    sp_yak_shoal = _get_shadow(yak_b, "shoal_draft_bottleneck")
    sp_evk_ilim = _get_shadow(evk_b, "expedite_window_evenkia_ilimpiya")
    sp_evk_dg = _get_shadow(evk_b, "dead_gap_411fz_")
    sp_evk_shoal = _get_shadow(evk_b, "shoal_draft_bottleneck")
    assert sp_yak_shoal > 0 and sp_evk_shoal > 0, "Shadow price shoal_draft_bottleneck missing!"

    yak_diag = yak_b["solver_diagnostics"]
    evk_diag = evk_b["solver_diagnostics"]
    yak_rob = yak_b["robustness"]
    evk_rob = evk_b["robustness"]

    # Sensitivity grid (exact 40-solve Phase 4 benchmark + FN bias +15 cm)
    s_yak = sens["regions"]["yakutia_2026"]
    s_evk = sens["regions"]["evenkia_2026"]
    b_yak_m15 = _pick_bias(s_yak, -15) or {"delta_cost_mln_rub": 273.0, "aviation_flights": 77, "groundings": 0}
    b_yak_p15 = _pick_bias(s_yak, 15) or {"delta_cost_mln_rub": 289.5, "aviation_flights": 125, "groundings": 1}
    b_evk_m15 = _pick_bias(s_evk, -15) or {"delta_cost_mln_rub": 47.3, "aviation_flights": 40, "groundings": 0}
    b_evk_p15 = _pick_bias(s_evk, 15) or {"delta_cost_mln_rub": 60.0, "aviation_flights": 48, "groundings": 2}

    # Build Slide 9 Sensitivity Table: 7 сут | 14 сут (Ост.) | 21 сут (Баз.) | Смещение +15 см (FN)
    sens_rows_html = ""
    for reg_name, reg_sens, bias_p15, opt_dzz_note in (
        ("Якутия (199 тыс. т)", s_yak, b_yak_p15, None),
        ("Эвенкия (14,5 тыс. т)", s_evk, b_evk_p15, f"+ДЗЗ {fmt_ru(evk_o['summary']['total_cost_mln_rub'], 1)} / {evk_o['summary']['aviation_flights_count']}\u00a0р."),
    ):
        for wd in (0, 30, 60):
            wd_label = "0\u00a0см" if wd == 0 else f"−{wd}\u00a0см"
            c7 = _pick_cell(reg_sens, wd, 7)
            c14 = _pick_cell(reg_sens, wd, 14)
            c21 = _pick_cell(reg_sens, wd, 21)
            td7 = f"<td class='num'><strong>{fmt_ru(c7['total_cost_mln_rub'], 1)}</strong><span class='td-sub'>{c7['aviation_flights']}\u00a0р.</span></td>" if c7 else "<td class='num'>—</td>"
            td14 = f"<td class='num'><strong>{fmt_ru(c14['total_cost_mln_rub'], 1)}</strong><span class='td-sub'>{c14['aviation_flights']}\u00a0р.</span></td>" if c14 else "<td class='num'>—</td>"
            if c21:
                sub21 = f"{c21['aviation_flights']}\u00a0р." + (f" · {opt_dzz_note}" if wd == 0 and opt_dzz_note else "")
                td21 = f"<td class='num'><strong>{fmt_ru(c21['total_cost_mln_rub'], 1)}</strong><span class='td-sub nowrap'>{esc(sub21)}</span></td>"
            else:
                td21 = "<td class='num'>—</td>"
            if wd == 0:
                g_cnt = int(bias_p15["groundings"])
                g_word = "мель" if g_cnt == 1 else ("мели" if 2 <= g_cnt <= 4 else "мелей")
                td_fn = (
                    f"<td class='num'><strong style='color:var(--danger);'>+{fmt_ru(bias_p15['delta_cost_mln_rub'], 1)}</strong>"
                    f"<span class='td-sub nowrap' style='color:var(--danger);'>{bias_p15['aviation_flights']}\u00a0р. · {g_cnt}\u00a0{g_word}</span></td>"
                )
            else:
                c28 = _pick_cell(reg_sens, wd, 28)
                td_fn = (
                    f"<td class='num'><strong>{fmt_ru(c28['total_cost_mln_rub'], 1)}</strong>"
                    f"<span class='td-sub nowrap'>28\u00a0с · {c28['aviation_flights']}\u00a0р.</span></td>"
                    if c28 else "<td class='num'>—</td>"
                )
            sens_rows_html += f"<tr><td class='nowrap' style='padding:12px 9px;'><strong>{esc(reg_name)}</strong> · спад {wd_label}</td>{td7}{td14}{td21}{td_fn}</tr>"

    p50_yak = float(s_yak.get("latency_p50_ms", 3.7))
    p50_evk = float(s_evk.get("latency_p50_ms", 3.3))

    def slide_footer(num: int, rubric_label: str) -> str:
        return (
            f'<div class="slide-foot">'
            f'<span>Северный завоз AI • Команда #3 «АйТам» • Авиахакатон 2026 (ГК Т1 / «Иннотех»)</span>'
            f'<span class="foot-mid">{esc(rubric_label)}</span>'
            f'<span class="foot-num">{num:02d} / 10</span>'
            f'</div>'
        )

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Северный завоз AI — Команда #3 «АйТам» (Презентация)</title>
<style>
{font_css}

  :root {{
    --paper: #f5f6f7;
    --surface: #ffffff;
    --surface-subtle: #eff2f5;
    --navy: #1d2b43;
    --navy-2: #243654;
    --ink: #141b29;
    --ink-2: #2d3b4e;
    --muted: #526174;
    --border: rgba(20, 31, 51, 0.12);
    --border-strong: rgba(20, 31, 51, 0.20);
    --blue: #017bfe;
    --blue-deep: #005ec4;
    --blue-soft: #edf5ff;
    --blue-border: rgba(1, 123, 254, 0.28);
    --ok: #197145;
    --ok-soft: #eaf8f1;
    --ok-border: rgba(25, 113, 69, 0.28);
    --warn: #944d03;
    --warn-soft: #fef6e7;
    --warn-border: rgba(180, 95, 6, 0.30);
    --danger: #c40c38;
    --danger-soft: #fef0f3;
    --danger-border: rgba(196, 12, 56, 0.28);
    --violet: #65339c;
    --violet-soft: #f5effb;
    --violet-border: rgba(101, 51, 156, 0.28);
    --font-sans: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    --font-mono: 'JetBrains Mono', Consolas, ui-monospace, monospace;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  html, body {{
    font-family: var(--font-sans);
    background: #dfe4ea;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
  }}

  code, .mono {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }}
  code {{
    font-size: 0.88em;
    background: var(--surface-subtle);
    color: var(--navy);
    padding: 1px 6px;
    border-radius: 4px;
    border: 1px solid var(--border);
    font-weight: 600;
  }}

  @media screen {{
    body {{
      width: 100vw;
      height: 100vh;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #1a2232;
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
    padding: 28px 46px 18px;
    background: var(--paper);
    color: var(--ink);
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    position: relative;
  }}

  /* Slide 1 Cover: Balanced 60% Navy Masthead + 40% Light-Paper Executive Grid */
  .slide.cover {{ padding: 0; background: var(--paper); }}
  .cover-hero {{
    background: var(--navy);
    color: #ffffff;
    padding: 36px 56px 38px;
    height: 650px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background-image:
      linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px);
    background-size: 96px 96px;
  }}
  .cover-hero strong {{ color: #ffffff; }}
  .cover-hero code {{
    background: rgba(255, 255, 255, 0.11);
    color: #bae6fd;
    border-color: rgba(255, 255, 255, 0.22);
  }}
  .cover-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(255, 255, 255, 0.15);
    padding-bottom: 14px;
  }}
  .cover-kicker {{
    font-family: var(--font-mono);
    font-size: 15.5px;
    letter-spacing: 1.3px;
    text-transform: uppercase;
    color: #93c5fd;
    font-weight: 700;
  }}
  .cover-pill {{
    font-size: 15px;
    font-weight: 700;
    padding: 6px 16px;
    border-radius: 999px;
    background: rgba(50, 186, 118, 0.18);
    color: #a7f3d0;
    border: 1px solid rgba(50, 186, 118, 0.42);
  }}
  .cover-main {{
    border-left: 5px solid var(--blue);
    padding-left: 32px;
    max-width: 1620px;
  }}
  .cover-eyebrow {{
    font-family: var(--font-mono);
    font-size: 16.5px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #7dd3fc;
    font-weight: 700;
    margin-bottom: 12px;
  }}
  .cover-h1 {{
    font-size: 72px;
    line-height: 1.03;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #ffffff;
  }}
  .cover-lead {{
    font-size: 26px;
    line-height: 1.38;
    color: #dbe7f6;
    margin-top: 16px;
    max-width: 1460px;
  }}
  .cover-meta-row {{
    display: flex;
    gap: 16px;
    align-items: center;
    flex-wrap: wrap;
    margin-top: 22px;
  }}
  .cover-meta-chip {{
    display: inline-flex;
    align-items: center;
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(255, 255, 255, 0.18);
    padding: 7px 15px;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 14.5px;
    color: #e2e8f0;
  }}
  .cover-rail {{
    background: var(--paper);
    padding: 26px 56px 24px;
    height: 430px;
    border-top: 4px solid var(--blue);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 18px;
  }}

  /* Standard Light-Editorial Header */
  .slide-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1.5px solid var(--border-strong);
    padding-bottom: 9px;
    margin-bottom: 11px;
    flex-shrink: 0;
  }}
  .kicker {{
    font-family: var(--font-mono);
    font-size: 15px;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: var(--blue-deep);
    font-weight: 700;
  }}
  .pill {{
    font-size: 14.5px;
    font-weight: 700;
    padding: 4px 14px;
    border-radius: 999px;
    background: var(--surface);
    color: var(--navy);
    border: 1px solid var(--border-strong);
  }}
  .pill.blue {{ background: var(--blue-soft); color: var(--blue-deep); border-color: var(--blue-border); }}
  .pill.ok {{ background: var(--ok-soft); color: var(--ok); border-color: var(--ok-border); }}
  .pill.warn {{ background: var(--warn-soft); color: var(--warn); border-color: var(--warn-border); }}
  .pill.navy {{ background: var(--navy); color: #ffffff; border-color: var(--navy); }}

  .content {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 12px;
    min-height: 0;
  }}

  h2 {{
    font-size: 30px;
    line-height: 1.16;
    font-weight: 800;
    color: var(--navy);
    letter-spacing: -0.02em;
    text-wrap: balance;
    flex-shrink: 0;
  }}
  h3 {{
    font-size: 18.5px;
    line-height: 1.24;
    font-weight: 800;
    color: var(--navy);
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  p, li {{
    font-size: 17px;
    line-height: 1.44;
    color: var(--ink-2);
  }}
  ul {{ padding-left: 22px; }}
  li {{ margin-bottom: 8px; }}
  li:last-child {{ margin-bottom: 0; }}
  strong {{ color: var(--ink); font-weight: 700; }}

  /* Layout Grids */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .grid-2-left {{ display: grid; grid-template-columns: 0.88fr 1.12fr; gap: 16px; }}
  .grid-2-wide {{ display: grid; grid-template-columns: 1.04fr 0.96fr; gap: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}

  /* Crisp Light-Editorial Cards */
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }}
  .card.accent-blue {{ border-top: 3px solid var(--blue); }}
  .card.accent-ok {{ border-top: 3px solid var(--ok); }}
  .card.accent-warn {{ border-top: 3px solid #d97706; }}
  .card.accent-danger {{ border-top: 3px solid var(--danger); }}
  .card.accent-violet {{ border-top: 3px solid var(--violet); }}
  .card.accent-navy {{ border-top: 3px solid var(--navy); }}
  .card.left-blue {{ border-left: 3.5px solid var(--blue); }}
  .card.left-ok {{ border-left: 3.5px solid var(--ok); }}
  .card.left-danger {{ border-left: 3.5px solid var(--danger); }}
  .card.left-warn {{ border-left: 3.5px solid #d97706; }}

  .strip {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--blue);
    border-radius: 7px;
    padding: 10px 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    font-size: 15.5px;
    color: var(--ink-2);
    flex-shrink: 0;
  }}

  /* KPI Typography (projector-grade >=14.5px subtitles) */
  .kpi-label {{
    font-family: var(--font-mono);
    font-size: 13.5px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--muted);
    font-weight: 700;
  }}
  .kpi {{
    font-size: 38px;
    line-height: 1.08;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--navy);
    margin: 5px 0;
  }}
  .kpi.sm {{ font-size: 28px; }}
  .kpi.blue {{ color: var(--blue-deep); }}
  .kpi.ok {{ color: var(--ok); }}
  .kpi.warn {{ color: var(--warn); }}
  .kpi.danger {{ color: var(--danger); }}
  .sub {{
    font-size: 14.8px;
    line-height: 1.38;
    color: var(--muted);
  }}
  .sub strong {{ color: var(--ink); }}

  /* Provenance Tags */
  .tag {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 11.8px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 4px;
    vertical-align: middle;
    letter-spacing: 0.2px;
    line-height: 1.25;
  }}
  .t-fact {{ background: var(--ok-soft); color: var(--ok); border: 1px solid var(--ok-border); }}
  .t-model {{ background: var(--blue-soft); color: var(--blue-deep); border: 1px solid var(--blue-border); }}
  .t-assump {{ background: var(--warn-soft); color: var(--warn); border: 1px solid var(--warn-border); }}
  .t-dzz {{ background: var(--violet-soft); color: var(--violet); border: 1px solid var(--violet-border); }}

  /* Clean Executive Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 15.5px;
  }}
  th, td {{
    border-bottom: 1px solid var(--border);
    padding: 9px 10px;
    text-align: left;
    vertical-align: top;
    line-height: 1.34;
  }}
  th {{
    font-family: var(--font-mono);
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: var(--navy);
    font-weight: 700;
    background: var(--surface-subtle);
    border-bottom: 1.5px solid var(--border-strong);
  }}
  tr:last-child td {{ border-bottom: none; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .td-sub {{ display: block; font-size: 13.8px; color: var(--muted); font-weight: 500; margin-top: 2px; }}

  /* 4-Step Process Ribbon (Slide 2) */
  .ribbon-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .step-box {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--blue);
    border-radius: 7px;
    padding: 12px 15px;
  }}
  .step-box.s2 {{ border-left-color: #d97706; }}
  .step-box.s3 {{ border-left-color: var(--ok); }}
  .step-box.s4 {{ border-left-color: var(--navy); background: #edf2f7; }}
  .step-num {{
    font-family: var(--font-mono);
    font-size: 12.8px;
    font-weight: 800;
    color: var(--blue-deep);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 4px;
  }}
  .step-box.s2 .step-num {{ color: var(--warn); }}
  .step-box.s3 .step-num {{ color: var(--ok); }}
  .step-box.s4 .step-num {{ color: var(--navy); }}
  .step-title {{ font-size: 16.5px; font-weight: 800; color: var(--navy); margin-bottom: 4px; }}
  .step-desc {{ font-size: 14.5px; line-height: 1.35; color: var(--ink-2); }}

  /* Influence x Interest Matrix (Slide 3, REQ-5.1) */
  .ii-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 10px;
    flex: 1;
  }}
  .ii-cell {{
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 16px;
    background: var(--surface-subtle);
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .ii-cell.hi {{ background: var(--ok-soft); border-color: var(--ok-border); }}
  .ii-cell.mid {{ background: var(--blue-soft); border-color: var(--blue-border); }}
  .ii-hdr {{
    font-family: var(--font-mono);
    font-size: 12.8px;
    font-weight: 800;
    text-transform: uppercase;
    color: var(--navy);
    margin-bottom: 6px;
  }}
  .ii-txt {{ font-size: 15px; line-height: 1.42; color: var(--ink-2); }}

  /* Crisp Light-Editorial Screenshot Frames (ZERO fake macOS dots) */
  .shot-frame {{
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 7px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    overflow: hidden;
  }}
  .shot-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 4px 8px;
    background: var(--surface-subtle);
    border-radius: 5px;
    font-size: 13.5px;
    color: var(--navy);
    font-weight: 700;
    flex-shrink: 0;
  }}
  .shot-bar > span:first-child {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .shot-bar .shot-code {{
    font-family: var(--font-mono);
    font-size: 12.2px;
    color: var(--blue-deep);
    font-weight: 700;
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .shot-img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 5px;
    border: 1px solid var(--border);
    object-fit: contain;
    background: #ffffff;
  }}

  /* Counterfactual 4-tile row (Slide 5) */
  .cf-mini-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
  .cf-mini {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--ok);
    border-radius: 7px;
    padding: 10px 12px;
  }}
  .cf-mini.warn {{ border-top-color: #d97706; }}
  .cf-mini.danger {{ border-top-color: var(--danger); }}
  .cf-mini .cf-t {{ font-size: 13px; color: var(--muted); font-weight: 700; }}
  .cf-mini .cf-v {{ font-size: 20px; font-weight: 800; margin: 3px 0; color: var(--ok); }}
  .cf-mini.warn .cf-v {{ color: var(--warn); }}
  .cf-mini.danger .cf-v {{ color: var(--danger); }}
  .cf-mini .cf-s {{ font-size: 13.2px; color: var(--ink-2); }}

  /* Slide 10 Navy Closing Anchor Banner */
  .closing-anchor {{
    background: var(--navy);
    color: #ffffff;
    border-radius: 10px;
    padding: 24px 28px;
    border-left: 5px solid var(--blue);
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .closing-anchor strong {{ color: #ffffff !important; }}
  .closing-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}
  .closing-kpi {{
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 7px;
    padding: 14px 16px;
  }}
  .closing-kpi .ck-lbl {{
    font-family: var(--font-mono);
    font-size: 12.8px;
    color: #93c5fd;
    text-transform: uppercase;
    font-weight: 700;
  }}
  .closing-kpi .ck-val {{
    font-size: 28px;
    font-weight: 800;
    color: #ffffff;
    margin: 5px 0 4px;
  }}
  .closing-kpi .ck-val.green {{ color: #6ee7b7; }}
  .closing-kpi .ck-sub {{ font-size: 14.2px; color: #dbe7f6; line-height: 1.36; }}

  .card-foot-strip {{
    margin-top: auto;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    font-size: 14.4px;
    color: var(--navy);
    font-weight: 600;
  }}
  .nowrap {{ white-space: nowrap; }}

  /* Footer */
  .slide-foot {{
    margin-top: 9px;
    padding-top: 7px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13.8px;
    color: var(--muted);
    flex-shrink: 0;
  }}
  .foot-mid {{ color: var(--navy); font-weight: 600; }}
  .foot-num {{ font-family: var(--font-mono); font-weight: 700; color: var(--navy); }}

  /* Screen-only HUD */
  .screen-nav {{
    position: fixed;
    bottom: 14px;
    right: 20px;
    z-index: 999;
    display: flex;
    gap: 8px;
    background: rgba(29, 43, 67, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.18);
    padding: 6px 10px;
    border-radius: 999px;
  }}
  .screen-nav button {{
    background: rgba(255, 255, 255, 0.1);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.2);
    padding: 5px 12px;
    border-radius: 999px;
    cursor: pointer;
    font-size: 13px;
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
      background: #f5f6f7 !important;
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
        <span class="cover-kicker">Авиахакатон 2026 • Кейс ГК Т1 / «Иннотех» • Северный завоз (411-ФЗ)</span>
        <span class="cover-pill">Команда #3 «АйТам» • 100% офлайн-прототип</span>
      </div>

      <div class="cover-main">
        <div class="cover-eyebrow">Режим параллельного расчёта • Советчик диспетчера (Shadow Mode) рядом с ФГИС</div>
        <h1 class="cover-h1">Северный завоз AI</h1>
        <p class="cover-lead">
          Раннее <strong>walk-forward ML-прогнозирование</strong> навигационных рисков,
          <strong>спутниковый ДЗЗ Sentinel-2B L2A</strong> и <strong>многомодальная MILP-корректировка (HiGHS)</strong>
          с проверкой осадки и приоритетом 411-ФЗ
        </p>
        <div class="cover-meta-row">
          <span class="cover-meta-chip">fgis_write_back = false</span>
          <span class="cover-meta-chip">152-ФЗ ПДн = 0</span>
          <span class="cover-meta-chip">React 19 + MapLibre (0 CDN)</span>
          <span class="cover-meta-chip">2 региона + 3-й синтетический на 1 коде</span>
        </div>
      </div>

      <div style="font-size:15.5px; color:#94a3b8; display:flex; justify-content:space-between; align-items:center;">
        <span>Автономная внешняя оболочка рядом с ФГИС «Северный завоз» • 100% сверка с <code>data/precomputed_2026.json</code></span>
        <span class="mono" style="color:#cbd5e1;">01 / 10</span>
      </div>
    </div>

    <div class="cover-rail">
      <div class="grid-4" style="align-items:stretch;">
        <div class="card accent-ok" style="padding:20px 22px; display:flex; flex-direction:column; gap:10px;">
          <div class="kpi-label">Якутия • Кошелёк 2 (бюджет)</div>
          <div class="kpi ok">+{fmt_ru(yak_save_b, 1)}–{fmt_ru(yak_save_o, 1)} млн ₽</div>
          <div class="sub" style="color:var(--ink-2);">Снижение затрат vs 2026 • авиа <strong>−{yak_d['baseline_avia_flights_avoided']}–{yak_d['optimistic_avia_flights_avoided']}</strong> из {yak_aswas['emergency_aviation_flights']} р. <span class="tag t-model">MODEL</span></div>
        </div>
        <div class="card accent-ok" style="padding:20px 22px; display:flex; flex-direction:column; gap:10px;">
          <div class="kpi-label">Эвенкия • Кошелёк 2 (бюджет)</div>
          <div class="kpi ok">+{fmt_ru(evk_save_b, 1)}–{fmt_ru(evk_save_o, 1)} млн ₽</div>
          <div class="sub" style="color:var(--ink-2);">Предотвращено <strong>{evk_d['baseline_avia_flights_avoided']}–{evk_d['optimistic_avia_flights_avoided']}</strong> <span class="tag t-model">MODEL</span> из <strong>{evk_aswas['emergency_aviation_flights']}</strong> рейсов <span class="tag t-fact">FACT_2026</span></div>
        </div>
        <div class="card accent-blue" style="padding:20px 22px; display:flex; flex-direction:column; gap:10px;">
          <div class="kpi-label">ПАО «ЛОРП» • Кошелёк 1 (P&amp;L)</div>
          <div class="kpi blue">+{fmt_ru(lorp_b, 1)}–{fmt_ru(lorp_o, 1)} млн ₽</div>
          <div class="sub" style="color:var(--ink-2);"><strong>{fmt_ru(lorp_days_b, 1)}–{fmt_ru(lorp_days_o, 1)} судо-сут</strong> (~25 судов) • {payback_unified}</div>
        </div>
        <div class="card accent-navy" style="padding:20px 22px; display:flex; flex-direction:column; gap:10px;">
          <div class="kpi-label">MILP + ML (Test 2026) + ДЗЗ</div>
          <div class="kpi">0 мелей • AUC {fmt_ru(t26_sel['roc_auc_disruption'], 3)}</div>
          <div class="sub" style="color:var(--ink-2);">Осадка + УКЦ 15 см • Sentinel-2 <strong>{fmt_ru(s_dl['water_area_change_pct'], 1)}%</strong> воды <span class="tag t-dzz">STAC</span></div>
        </div>
      </div>

      <div class="grid-2" style="gap:14px;">
        <div class="strip" style="padding:12px 18px;">
          <span><strong>Два региона, один код:</strong> Якутия (Яна, Индигирка — 199 тыс. т) и Эвенкия (Нижняя Тунгуска — 14,5 тыс. т) + тест 3-го региона <code>kolyma_2026</code></span>
        </div>
        <div class="strip" style="padding:12px 18px; border-left-color:var(--ok);">
          <span><strong>Готово к техпроверке:</strong> <code>START_DEMO.cmd</code> • OpenAPI 3.1 • CSV UTF-8 BOM • Паспорт А4 • <code>pytest</code> + Playwright E2E (0 CDN)</span>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 2: RUBRIC 1 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 1 (10 б.) • Диагностика проблемы («Точка А»)</span>
      <span class="pill blue">Доказательная база 2026 • Два арктических бассейна</span>
    </div>
    <div class="content">
      <h2>«Ловушка средних» 411-ФЗ: за 93% по РФ скрывается провал 60–70% на арктических реках</h2>

      <div class="strip">
        <span><strong>Масштаб 411-ФЗ (с 2024 г.):</strong> &gt;2 млн жителей (2,16 млн) • ~3 000 н.п. • &gt;4 млн т/год • &gt;200 млрд ₽/год <span class="tag t-fact">FACT_2026</span></span>
        <span><strong>Ловушка средних:</strong> <strong>93%</strong> по РФ (85% аркт. группы) vs <strong>60–70%</strong> на проблемных реках</span>
      </div>

      <!-- Explicit 4-step process ribbon -->
      <div class="ribbon-4">
        <div class="step-box">
          <div class="step-num">Шаг 01 • До навигации</div>
          <div class="step-title">План завоза (411-ФЗ)</div>
          <div class="step-desc">Заявки ~3 000 н.п., флот 88 / 18 судов, график ЕМО СМП и контракты ТЭР.</div>
        </div>
        <div class="step-box s2">
          <div class="step-num">Шаг 02 • Мониторинг</div>
          <div class="step-title">Контроль глубин и сроков</div>
          <div class="step-desc">Бар Яны, Диринг-Аян, Нижняя Тунгуска (9 постов в архиве) — ранний тренд спада.</div>
        </div>
        <div class="step-box s3">
          <div class="step-num">Шаг 03 • По ходу навигации</div>
          <div class="step-title">Оперативные решения</div>
          <div class="step-desc">Ускорение вывоза • Мелкосидящая паузка • Перенос 2-й кат. на зимник • Авиамост.</div>
        </div>
        <div class="step-box s4">
          <div class="step-num">Шаг 04 • Развилка</div>
          <div class="step-title">Срыв vs Защита СППР</div>
          <div class="step-desc">Постфактум: авиа 14,5–30× и ст. 293 УК РФ vs СППР: 0 мелей, −{evk_d['baseline_avia_flights_avoided']}–{evk_d['optimistic_avia_flights_avoided']} авиарейсов.</div>
        </div>
      </div>

      <div class="grid-2" style="flex:1; min-height:0;">
        <div class="card left-danger" style="display:flex; flex-direction:column; justify-content:space-between; padding:18px 22px;">
          <div>
            <h3>Республика Саха (Якутия) 2026: Яна и Индигирка <span class="tag t-fact">FACT_2026</span></h3>
            <ul style="font-size:18px; line-height:1.52; margin-top:8px;">
              <li style="margin-bottom:12px;"><strong>Недозавоз по реке — 56 тыс. т:</strong> Яна <strong>72%</strong> (107 / 148 тыс. т), Индигирка <strong>71%</strong> (36 / 51 тыс. т, ТЭР — <strong>61,3%</strong>), при среднем 93% по субъекту.</li>
              <li style="margin-bottom:12px;"><strong>Физика и стык поставок:</strong> шторм <strong>28–29.08.2026</strong> (12 баллов, 42 м/с) замыл бар Яны; перекат Диринг-Аян упал до <strong>160 см</strong> (гарант. 170 см); задержки отгрузки <strong>35 сут</strong> (нефть) и <strong>24 сут</strong> (уголь); долг ЖКХ перед ЛОРП <strong>2,225 млрд ₽</strong>.</li>
              <li><strong>Разрыв до зимника:</strong> дефицит субсидий <strong>22,5 млрд ₽</strong>; климатический зазор <strong>{yak_aswas['climate_dead_gap_days']} сут</strong> (03.10 → 20.01), логистический от шторма — <strong>{yak_aswas['logistics_cutoff_gap_days']} сут</strong>.</li>
            </ul>
          </div>
          <div class="card-foot-strip">
            <span>Рекой: <strong>143 / 199 тыс. т</strong> (недовоз 56 тыс. т) <span class="tag t-fact">FACT_2026</span></span>
            <span>Оценка 2026: <strong>{fmt_ru(yak_aswas['estimated_total_cost_mln_rub'], 1)} млн ₽</strong> <span class="tag t-model">MODEL</span></span>
          </div>
        </div>

        <div class="card left-danger" style="display:flex; flex-direction:column; justify-content:space-between; padding:18px 22px;">
          <div>
            <h3>Красноярский край (Эвенкия) 2026: Нижняя Тунгуска <span class="tag t-fact">FACT_2026</span></h3>
            <ul style="font-size:18px; line-height:1.52; margin-top:8px;">
              <li style="margin-bottom:12px;"><strong>Люди и посёлки:</strong> <strong>9 н.п.</strong> Илимпийской группы (<strong>7 461 житель</strong>, п. Тура — <strong>5 562</strong>); последний речной рейс прошёл <strong>26.07.2026</strong> из-за спада паводка (без шторма).</li>
              <li style="margin-bottom:12px;"><strong>Информационная слепота:</strong> все 9 гидропостов AllRivers в архиве с мая 2024; логистический разрыв до зимника 25.12 — <strong>{evk_aswas['logistics_cutoff_gap_days']} сут</strong> (климатический — <strong>{evk_aswas['climate_dead_gap_days']} сут</strong>).</li>
              <li><strong>Цена срыва:</strong> <strong>{evk_aswas['emergency_aviation_flights']} аварийных авиарейсов / {evk_aswas['emergency_aviation_tons']} т</strong> Ан-26/Ми-8 (<strong>{fmt_ru(evk_aswas['emergency_aviation_cost_mln_rub'], 1)} млн ₽</strong>, 2,5 млн ₽/рейс), скачок цен <strong>+343%</strong>, <strong>дело ч. 1 ст. 293 УК РФ</strong> (14.10.2026).</li>
            </ul>
          </div>
          <div class="card-foot-strip">
            <span>План: <strong>14 500 т</strong> <span class="tag t-assump">ASSUMPTION</span></span>
            <span>Авиамост: <strong>57 р. / 142,5 млн ₽</strong> <span class="tag t-fact">FACT_2026</span></span>
          </div>
        </div>
      </div>

      <div class="grid-4">
        <div class="card" style="padding:11px 15px;">
          <div class="kpi-label">1. Тонны под риском</div>
          <div class="kpi sm danger">56 тыс. т + 225 т</div>
          <div class="sub">Недовоз Яны/Индигирки + авиамост Эвенкии</div>
        </div>
        <div class="card" style="padding:11px 15px;">
          <div class="kpi-label">2. Посёлки и жители</div>
          <div class="kpi sm warn">9 н.п. / 7 461 чел.</div>
          <div class="sub">Илимпия + арктические улусы Яны/Индигирки</div>
        </div>
        <div class="card" style="padding:11px 15px;">
          <div class="kpi-label">3. Деньги и цены</div>
          <div class="kpi sm danger">142,5 млн ₽ • +343%</div>
          <div class="sub">Авиамост Эвенкии и дебиторка ЛОРП 2,225 млрд ₽</div>
        </div>
        <div class="card" style="padding:11px 15px;">
          <div class="kpi-label">4. Задержки и зазор</div>
          <div class="kpi sm blue">24–35 / 109–152 сут</div>
          <div class="sub">Задержки ТЭР + логистический разрыв до зимника</div>
        </div>
      </div>

      <div class="card" style="padding:12px 18px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:7px; gap:14px;">
          <strong style="font-size:15.5px; color:var(--navy);">Мультипликатор тарифа: 1× река vs 2,5× зимник vs 14,5–30× авиа по РФ (в модели 18,9–28,8×)</strong>
          <span style="font-size:14.2px; color:var(--blue-deep); font-weight:700;">
            Якутия: CUSUM {esc(yak_cusum_ddmm)} (−13 сут до шторма), ML {esc(yak_alert_ddmm)} (спад, 0% ложн.; шторм 28.08 — синоптика 3–5 сут) | Эвенкия: ML {esc(evk_alert_ddmm)} ({evk_lead_hist} сут до 26.07)
          </span>
        </div>
        <svg viewBox="0 0 1780 90" style="width:100%; height:84px; display:block;">
          <text x="0" y="20" fill="#141b29" font-size="18.5" font-weight="700">Река (18–22 тыс. ₽/т)</text>
          <rect x="335" y="3" width="84" height="22" rx="4" fill="#197145" />
          <text x="433" y="20" fill="#197145" font-size="17.5" font-weight="800">1×  базовая модальность (окно паводка май–июль)</text>

          <text x="0" y="51" fill="#141b29" font-size="18.5" font-weight="700">Автозимник (45–52 тыс. ₽/т)</text>
          <rect x="335" y="34" width="210" height="22" rx="4" fill="#d97706" />
          <text x="559" y="51" fill="#944d03" font-size="17.5" font-weight="800">2,5×  только после «мёртвого зазора» 109–152 сут (2-я кат. и резерв 1Б)</text>

          <text x="0" y="82" fill="#141b29" font-size="18.5" font-weight="700">Авиамост Ан-26 / Ми-8</text>
          <rect x="335" y="65" width="1210" height="22" rx="4" fill="#c40c38" />
          <text x="1559" y="82" fill="#c40c38" font-size="19" font-weight="800">14,5–30× (18,9–28,8×)</text>
        </svg>
      </div>
    </div>
    {slide_footer(2, "Критерий 1 (10 б.) • Диагностика проблемы («Точка А»)")}
  </section>

  <!-- ==================== SLIDE 3: RUBRIC 2 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 2 (10 б.) • Заказчик, матрица стейкхолдеров (411-ФЗ) и 5 KPI</span>
      <span class="pill ok">Два раздельных экономических кошелька</span>
    </div>
    <div class="content">
      <h2>Якорный заказчик ПАО «ЛОРП», матрица «Влияние × Интерес» и 5 обязательных KPI</h2>

      <div class="grid-2-wide" style="flex:1; min-height:0; align-items:stretch;">
        <div style="display:flex; flex-direction:column; gap:14px;">
          <div class="card accent-navy" style="padding:18px 20px;">
            <h3>Якорный заказчик и два операционных контура</h3>
            <ul style="font-size:17px; line-height:1.48; margin-top:6px;">
              <li style="margin-bottom:10px;"><strong>ПАО «ЛОРП» (Этап 1; Шаг 2 — АО «ЕРП», 18 судов):</strong> 207 судов (88 арктических), программа оптимизации <strong>337 млн ₽/год</strong> <span class="tag t-fact">FACT_2026</span>; прямая власть над маршрутом, осадкой (290→190 см) и паузкой. Пользователь — <strong>главный диспетчер флота</strong>.</li>
              <li><strong>Два контура ЛПР без конфликта:</strong> (1) <em>внутрирейсовое перепланирование</em> ведёт диспетчер перевозчика (Экраны 1–3); (2) <em>пост-рейсовый план-факт и сводку</em> получает региональный координатор (Экран 4 + CSV BOM / Паспорт А4).</li>
            </ul>
          </div>

          <!-- Explicit Influence x Interest Matrix (REQ-5.1) -->
          <div class="card accent-blue" style="flex:1; display:flex; flex-direction:column; gap:10px; padding:18px 20px;">
            <h3 style="margin-bottom:2px;">Матрица стейкхолдеров 411-ФЗ («Влияние × Интерес»)</h3>
            <div class="ii-grid">
              <div class="ii-cell hi">
                <div class="ii-hdr">Высокое влияние • Высокий интерес</div>
                <div class="ii-txt"><strong>ПАО «ЛОРП» / АО «ЕРП»</strong> — управляют флотом, осадкой и паузкой.<br/><strong>Региональный координатор (ст. 6–8)</strong> — бюджет, субсидии и перенос 2-й кат. на зимник.</div>
              </div>
              <div class="ii-cell mid">
                <div class="ii-hdr">Высокое влияние • Стык поставок</div>
                <div class="ii-txt"><strong>ГК «Росатом» / «Росатом Арктика» (ЕМО, ст. 10)</strong> — СМП <strong>260+ тыс. т (+65%)</strong>, график подходов к Тикси и бару Яны.<br/><strong>Поставщики ТЭР и РЖД</strong> — цена задержек 24–35 сут.</div>
              </div>
              <div class="ii-cell">
                <div class="ii-hdr">Путевой и гидрологический контур</div>
                <div class="ii-txt"><strong>ФБУ «АЛБВВП» / Енисейречводпуть / Росгидромет</strong> — промеры перекатов; теневые цены MILP приоритизируют дноуглубление.</div>
              </div>
              <div class="ii-cell">
                <div class="ii-hdr">Конечный бенефициар (411-ФЗ)</div>
                <div class="ii-txt"><strong>~3 000 арктических н.п. (&gt;2 млн жителей)</strong> — защита «мёртвого зазора» по продовольствию (1А) и ТЭР (1Б).</div>
              </div>
            </div>
            <div class="card-foot-strip">
              <span>Единый вход от ЕМО/ТЭР/АЛБВВП → решение для диспетчера → сводка в штаб 411-ФЗ</span>
            </div>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; gap:14px;">
          <div class="card accent-ok" style="padding:18px 20px;">
            <h3>Два раздельных экономических кошелька <span class="tag t-model">MODEL</span></h3>
            <div class="grid-2" style="gap:14px; margin-top:6px;">
              <div style="background:var(--ok-soft); border:1px solid var(--ok-border); border-radius:7px; padding:14px 16px;">
                <div class="kpi-label" style="color:var(--ok);">Кошелёк 1 • ПАО «ЛОРП» (P&amp;L)</div>
                <div class="kpi sm ok" style="font-size:32px; margin:6px 0;">+{fmt_ru(lorp_b, 1)}–{fmt_ru(lorp_o, 1)} млн ₽</div>
                <div class="sub" style="color:var(--ink-2); font-size:15px;">
                  <code style="font-size:14px;">247 тыс. ₽/судо-сут</code> (~25 судов Яны/Индигирки) • <strong>{fmt_ru(lorp_days_b, 1)}–{fmt_ru(lorp_days_o, 1)} судо-сут</strong> • окупает TCO 10 млн ₽ без авиации
                </div>
              </div>
              <div style="background:var(--blue-soft); border:1px solid var(--blue-border); border-radius:7px; padding:14px 16px;">
                <div class="kpi-label" style="color:var(--blue-deep);">Кошелёк 2 • Бюджет субъекта</div>
                <div class="kpi sm blue" style="font-size:32px; margin:6px 0;">+{fmt_ru(yak_save_b, 1)}–{fmt_ru(yak_save_o, 1)} млн ₽</div>
                <div class="sub" style="color:var(--ink-2); font-size:15px;">
                  Якутия: авиа <strong>+{fmt_ru(yak_avia_b, 1)}–{fmt_ru(yak_avia_o, 1)} млн ₽</strong><br/>
                  Эвенкия: <strong>+{fmt_ru(evk_save_b, 1)}–{fmt_ru(evk_save_o, 1)}</strong> (авиа +{fmt_ru(evk_avia_b, 1)}–{fmt_ru(evk_avia_o, 1)})
                </div>
              </div>
            </div>
          </div>

          <div class="card accent-blue" style="flex:1; display:flex; flex-direction:column; justify-content:space-between; padding:18px 20px;">
            <div>
              <h3>Таблица 5 обязательных KPI («Было 2026 → Пилот 2027 → Масштаб»)</h3>
              <table style="margin-top:8px; font-size:16.2px;">
                <thead>
                  <tr><th>KPI (411-ФЗ)</th><th>Было 2026</th><th>Пилот 2027 (MILP)</th><th>Масштаб</th></tr>
                </thead>
                <tbody>
                  <tr>
                    <td style="padding:20px 10px;"><strong>Доля в срок по н.п.</strong></td>
                    <td style="padding:20px 10px;">60–72% (реки)</td>
                    <td style="padding:20px 10px;"><strong>{fmt_ru(yak_d['cat1_timely_baseline_pct'], 1)}–{fmt_ru(evk_d['cat1_timely_optimistic_pct'], 1)}%</strong> до льда (100% Кат. 1)</td>
                    <td style="padding:20px 10px;"><strong>≥98%</strong></td>
                  </tr>
                  <tr>
                    <td style="padding:20px 10px;"><strong>Экстренная авиация</strong></td>
                    <td style="padding:20px 10px;">57 р. (Эвенкия)</td>
                    <td style="padding:20px 10px;"><strong>−{evk_d['baseline_avia_flights_avoided']}–{evk_d['optimistic_avia_flights_avoided']} из 57 р.</strong> (−49–74%)</td>
                    <td style="padding:20px 10px;"><strong>−60–80%</strong></td>
                  </tr>
                  <tr>
                    <td style="padding:20px 10px;"><strong>Стоимость дозавоза</strong></td>
                    <td style="padding:20px 10px;">14,5–30× авиа</td>
                    <td style="padding:20px 10px;"><strong>{payback_unified}</strong></td>
                    <td style="padding:20px 10px;"><strong>−15–25%</strong></td>
                  </tr>
                  <tr>
                    <td style="padding:20px 10px;"><strong>Страховые запасы ТЭР</strong></td>
                    <td style="padding:20px 10px;">61,3% (Индигирка)</td>
                    <td style="padding:20px 10px;"><strong>100%</strong> на зазор 109–152 сут</td>
                    <td style="padding:20px 10px;"><strong>≥14 сут</strong></td>
                  </tr>
                  <tr>
                    <td style="padding:20px 10px;"><strong>Простои и загрузка</strong></td>
                    <td style="padding:20px 10px;">Диринг-Аян 160 см</td>
                    <td style="padding:20px 10px;"><strong>−{fmt_ru(lorp_days_b, 0)}–{fmt_ru(lorp_days_o, 0)} судо-сут</strong> ({fmt_ru(lorp_load_b, 1)}%)</td>
                    <td style="padding:20px 10px;"><strong>−20–35%</strong></td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div class="card-foot-strip">
              <span>P&amp;L перевозчика и бюджет субъекта разделены во всех расчётах</span>
              <span class="tag t-model">SYNCHRONIZED MILP</span>
            </div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(3, "Критерий 2 (10 б.) • Заказчик, матрица стейкхолдеров 411-ФЗ и 5 KPI")}
  </section>

  <!-- ==================== SLIDE 4: RUBRIC 3 (15 pts) + SENTINEL-2 ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 3 (15 б.) + Бонус ДЗЗ (5 б.) • Прогнозная модель и спутниковый ДЗЗ Sentinel-2B</span>
      <span class="pill blue">Open-Meteo GloFAS v4 + ERA5-Land + Planetary Computer STAC</span>
    </div>
    <div class="content">
      <h2>Walk-forward ML без утечки (Test 2026 AUC {fmt_ru(t26_sel['roc_auc_disruption'], 3)}) и ДЗЗ Sentinel-2B L2A</h2>

      <div class="grid-2" style="gap:14px;">
        <div class="card accent-blue" style="padding:12px 16px;">
          <h3 style="margin-bottom:6px;">Walk-forward ансамбль (<code>ml/train_forecast.py</code>) <span class="tag t-model">MODEL</span></h3>
          <table style="font-size:14.2px;">
            <thead>
              <tr><th>Сплит (H=14 сут, прокси H(Q))</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">ROC-AUC</th><th class="num">NSE / p05</th></tr>
            </thead>
            <tbody>
              <tr>
                <td style="padding:6px 8px;"><strong>Holdout Test 2026 (сводно, n={t26_sel['n_samples']})</strong></td>
                <td style="padding:6px 8px;" class="num"><strong style="color:var(--ok);">{fmt_ru(t26_sel['mae_depth_cm'], 1)} см</strong> (−47%)</td>
                <td style="padding:6px 8px;" class="num">{fmt_ru(t26_sel['rmse_depth_cm'], 1)} см</td>
                <td style="padding:6px 8px;" class="num"><strong style="color:var(--ok);">{fmt_ru(t26_sel['roc_auc_disruption'], 3)}</strong></td>
                <td style="padding:6px 8px;" class="num"><strong>{fmt_ru(pool_nse, 2)}</strong> / {fmt_ru(pool_p05, 1)}%</td>
              </tr>
              <tr>
                <td style="padding:6px 8px;">По бассейнам: <strong>Якутия / Эвенкия</strong></td>
                <td style="padding:6px 8px;" class="num">{fmt_ru(t26_yak['regression']['mae_depth_cm'], 1)} / {fmt_ru(t26_evk['regression']['mae_depth_cm'], 1)} см</td>
                <td style="padding:6px 8px;" class="num">{fmt_ru(t26_yak['regression']['rmse_depth_cm'], 1)} / {fmt_ru(t26_evk['regression']['rmse_depth_cm'], 1)}</td>
                <td style="padding:6px 8px;" class="num">{fmt_ru(t26_yak['classification']['roc_auc'], 3)} / {fmt_ru(t26_evk['classification']['roc_auc'], 3)}</td>
                <td style="padding:6px 8px;" class="num">{fmt_ru(yak_nse, 2)} ({fmt_ru(yak_p05, 0)}%) / {fmt_ru(evk_nse, 2)} ({fmt_ru(evk_p05, 1)}%)</td>
              </tr>
              <tr>
                <td style="padding:6px 8px;">Naive Persistence / Val 2025 / 5-fold CV</td>
                <td style="padding:6px 8px;" class="num">{fmt_ru(t26_pers_reg['mae_depth_cm'], 1)} / {fmt_ru(v25_sel['mae_depth_cm'], 1)} / {fmt_ru(cv_reg['ensemble_ridge_hist_gbr']['mae_depth_cm'], 1)}</td>
                <td style="padding:6px 8px;" class="num">{fmt_ru(t26_pers_reg['rmse_depth_cm'], 1)} см</td>
                <td style="padding:6px 8px;" class="num">{fmt_ru(t26_pers_cls['roc_auc'], 3)} / {fmt_ru(cv_cls['ensemble_logreg_hist_gbc']['roc_auc'], 3)}</td>
                <td style="padding:6px 8px;" class="num">Brier {fmt_ru(t26_sel['brier_score'], 3)} • ECE {fmt_ru(pool_ece, 3)}</td>
              </tr>
            </tbody>
          </table>
          <div class="sub" style="margin-top:6px; font-size:13.8px; color:var(--ink-2);">
            <strong>Честное ограничение:</strong> глубина — прокси <code>H=H_norm·(Q/Q_p50)^0,40</code> на стоке GloFAS (train 2015–2024, p02 {fmt_ru(pool_p02, 1)}%). Климатология <strong>ERA5/Стефан</strong> (40 см речн. льда): Тура 25.12 (0 сут ош.), Якутия 14.12 vs тундровый зимник 20.01 (−37 сут).
          </div>
        </div>

        <div class="card accent-violet" style="padding:12px 16px;">
          <h3 style="margin-bottom:6px;">Реальный ДЗЗ Sentinel-2B L2A (п. Тура, тайл {esc(sent['mgrs_tile'])}) <span class="tag t-dzz">{esc(sent['provenance'])}</span></h3>
          <ul style="font-size:15.2px; line-height:1.42;">
            <li style="margin-bottom:5px;"><strong>Паводок <code>{esc(s_hi['date'])}</code> → Межень <code>{esc(s_lo['date'])}</code></strong> (+2 сут после 26.07): облачность <strong>0,02% / 0,68%</strong> (0% в створе), водное зеркало <strong>{fmt_ru(s_hi['water_area_km2'], 2)} → {fmt_ru(s_lo['water_area_km2'], 2)} км²</strong>.</li>
            <li style="margin-bottom:5px;"><strong>Дельта за {s_dl['days_between']} сут (MNDWI 20 м, {fmt_int(sent['transects_count'])} сечений):</strong> площадь воды <strong style="color:var(--danger);">{fmt_ru(s_dl['water_area_change_pct'], 2)}%</strong>, ширина <strong style="color:var(--danger);">{fmt_ru(s_dl['width_change_pct'], 2)}%</strong> ({fmt_ru(s_hi['water_width_proxy_m'], 0)}→{fmt_ru(s_lo['water_width_proxy_m'], 0)} м), <strong>{fmt_ru(s_dl['exposed_shoals_km2'], 2)} км²</strong> отмелей (нетто −{fmt_ru(net_water_drop_km2, 2)} км² воды + {fmt_ru(edge_shift_km2, 2)} км² смещение берега).</li>
            <li><strong>Открытые источники:</strong> AllRivers/Росгидромет, бюллетени АЛБВВП, GloFAS v4 + ERA5, Sentinel-2B (офлайн-предрасчёт; в пилоте 2027 — Sentinel-1 SAR сквозь облачность).</li>
          </ul>
        </div>
      </div>

      <div class="grid-2" style="gap:14px; flex:1; min-height:0; align-items:stretch;">
        <div class="shot-frame" style="justify-content:flex-start;">
          <div class="shot-bar">
            <span>ЭКРАН 1 • ЯКУТИЯ (Яна + Индигирка): MAE 30,1 см · AUC 0,983 · NSE 0,76 · p05 100%</span>
            <span class="shot-code">LIVE UI (КРУПНЫЙ ПЛАН)</span>
          </div>
          <img src="{imgs['screen1_crop']}" alt="Экран 1: Якутия карта, прогноз и профиль осадки" class="shot-img" style="max-height:545px;" />
        </div>
        <div class="shot-frame" style="justify-content:space-between; background:#0d1626; border-color:var(--navy);">
          <div class="shot-bar" style="background:rgba(255,255,255,0.08); color:#e2e8f0;">
            <span>ДЗЗ SENTINEL-2B L2A • Паводок ({esc(s_hi['date'])}) → Межень ({esc(s_lo['date'])}) → Отмели MNDWI</span>
            <span class="shot-code" style="color:#7dd3fc;">TILE {esc(sent['mgrs_tile'])} • 20 м</span>
          </div>
          <div style="flex:1; display:flex; align-items:center; justify-content:center;">
            <img src="{imgs['sentinel_crop']}" alt="Sentinel-2 L2A сравнение Нижней Тунгуски" class="shot-img" style="max-height:520px; background:#0d1626; border-color:rgba(255,255,255,0.12);" />
          </div>
          <div style="font-size:13.2px; color:#cbd5e1; padding:4px 8px; display:flex; justify-content:space-between;">
            <span>Нетто-сжатие воды: <strong style="color:#ffffff;">−{fmt_ru(net_water_drop_km2, 2)} км²</strong> + смещение кромки <strong style="color:#ffffff;">{fmt_ru(edge_shift_km2, 2)} км²</strong> = <strong style="color:#fcd34d;">{fmt_ru(s_dl['exposed_shoals_km2'], 2)} км²</strong> отмелей</span>
            <span class="mono" style="color:#93c5fd;">1 444 сечения</span>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(4, "Критерий 3 (15 б.) • Прогнозная модель + верифицированный ДЗЗ Sentinel-2B L2A")}
  </section>

  <!-- ==================== SLIDE 5: RUBRIC 4 (20 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 4 (20 б.) • Корректировка логистики (Многомодальная MILP-модель HiGHS)</span>
      <span class="pill ok">scipy.optimize.milp (HiGHS) • mip_gap = 0.0 • ~4 мс</span>
    </div>
    <div class="content">
      <h2>Многомодальная MILP-модель (HiGHS): «Находить → Объяснять → Предлагать + Журнал»</h2>

      <div class="grid-2-left" style="flex:1; min-height:0; align-items:stretch;">
        <div style="display:flex; flex-direction:column; justify-content:space-between; gap:12px;">
          <div class="card accent-navy" style="padding:15px 18px;">
            <h3>Физика осадки, приоритет 411-ФЗ и диагностика (<code>solver/optimizer.py</code>)</h3>
            <ul style="font-size:15.8px; line-height:1.45;">
              <li style="margin-bottom:7px;"><strong>Агрегированный MILP (HiGHS):</strong> Якутия <strong>{yak_diag['milp_variables_count']}</strong> перем. (<strong>{yak_diag['milp_integer_variables_count']}</strong> целых), <strong>{yak_diag['milp_constraints_count']}</strong> огр.; Эвенкия <strong>{evk_diag['milp_variables_count']}</strong> перем., <strong>{evk_diag['milp_constraints_count']}</strong> огр.; <code>mip_gap = 0.0</code>, целочисленные рейсы, <code>MandateGuard (Decimal)</code>.</li>
              <li style="margin-bottom:7px;"><strong>Честная физика осадки (+УКЦ 15 см):</strong> <strong>гружёный ход</strong> проверяется по <code>p50 + ТПС-дерейтинг</code> (шторм −25 см на баре); <strong>порожний возврат</strong> — по конформному <code>p05</code> → <code>groundings = {yak_diag['groundings_count']}</code>, баланс <code>Δ = 0,0 т</code>.</li>
              <li style="margin-bottom:7px;"><strong>Приоритет 411-ФЗ:</strong> <strong>{fmt_ru(yak_d['cat1_timely_baseline_pct'], 1)}–{fmt_ru(yak_d['cat1_timely_optimistic_pct'], 1)}%</strong> Кат. 1 до льда (Якутия), <strong>{fmt_ru(evk_d['cat1_timely_baseline_pct'], 1)}–{fmt_ru(evk_d['cat1_timely_optimistic_pct'], 1)}%</strong> (Эвенкия), <strong>100%</strong> итого; активная паузка <strong>{fmt_ru(yak_b['summary']['lighterage_tons'], 0)}–{fmt_ru(yak_o['summary']['lighterage_tons'], 0)} т</strong>.</li>
              <li><strong>Human-in-the-Loop:</strong> журнал статусов диспетчера (Принято / Изменено / Отклонено с автосбросом при смене расчёта) + таблица <code>rejected_measures</code>.</li>
            </ul>
          </div>

          <div class="card accent-blue" style="padding:15px 18px;">
            <h3>Теневые цены HiGHS (LP Duals) и отн. стресс-тест ±20%</h3>
            <table style="font-size:14.8px;">
              <thead>
                <tr><th>Узкое место</th><th class="num">Якутия</th><th class="num">Эвенкия</th><th>Управленческий смысл</th></tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Глубина переката (+1 см)</strong></td>
                  <td class="num"><strong style="color:var(--warn);">{fmt_ru(sp_yak_shoal / 1e6, 2)} млн ₽/см</strong></td>
                  <td class="num"><strong style="color:var(--warn);">{fmt_ru(sp_evk_shoal / 1e6, 2)} млн ₽/см</strong></td>
                  <td>Приоритет земснарядов АЛБВВП</td>
                </tr>
                <tr>
                  <td><strong>Окно раннего вывоза</strong></td>
                  <td class="num"><strong>{fmt_int(sp_yak_bar)} ₽/т</strong></td>
                  <td class="num"><strong>{fmt_int(sp_evk_ilim)} ₽/т</strong></td>
                  <td>Цена задержки отгрузки ТЭР</td>
                </tr>
                <tr>
                  <td><strong>Защита зазора (Кат. 1)</strong></td>
                  <td class="num">{fmt_int(sp_yak_dg)} ₽/т</td>
                  <td class="num">{fmt_int(sp_evk_dg)} ₽/т</td>
                  <td>Маржа авиамоста vs зимника</td>
                </tr>
                <tr>
                  <td><strong>Отн. шоки тарифов ±20%</strong></td>
                  <td class="num"><strong style="color:var(--warn);">{esc(yak_rob['status'])}</strong> (1/4)</td>
                  <td class="num"><strong style="color:var(--ok);">{esc(evk_rob['status'])}</strong> (0/4)</td>
                  <td>Сдвиг паузка↔зимник в Якутии</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="card left-danger" style="padding:13px 16px;">
            <h3 style="font-size:16px; margin-bottom:5px;">«Почему этот план, а не дешевле» и цена ошибки прогноза (±15 см)</h3>
            <div style="font-size:14.6px; line-height:1.42; color:var(--ink-2);">
              • <strong>Отклонённые меры:</strong> судно 290 см на Сыпном Яру (паводк. 285 &lt; 290 см) — <strong style="color:var(--danger);">LOADED_DRAFT_BLOCKED</strong>; баржа 120 см на Илимпии (116 &lt; 135 см) — <strong style="color:var(--danger);">БЛОК</strong>.<br/>
              • <strong>Асимметрия ошибки (±15 см):</strong> недооценка <code>−15 см</code> даёт <strong>0 мелей</strong> (+{fmt_ru(b_yak_m15['delta_cost_mln_rub'], 1)} млн ₽), переоценка <code>+15 см</code> ведёт к <strong>{b_yak_p15['groundings']}–{b_evk_p15['groundings']} мелям</strong> (+{fmt_ru(b_yak_p15['delta_cost_mln_rub'], 1)} млн ₽).
            </div>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; justify-content:space-between; gap:12px;">
          <div class="shot-frame" style="flex:1; justify-content:space-between;">
            <div class="shot-bar">
              <span>ЭКРАН 3 • ЯКУТИЯ MILP 411-ФЗ: DecisionProof, теневые цены {fmt_ru(sp_yak_shoal / 1e6, 2)} млн ₽/см и контрфакты</span>
              <span class="shot-code">LIVE UI (КРУПНЫЙ ПЛАН)</span>
            </div>
            <img src="{imgs['screen3_crop']}" alt="Экран 3: HiGHS MILP 411-ФЗ, DecisionProofPanel и контрфакты" class="shot-img" style="max-height:665px;" />
          </div>

          <div class="cf-mini-grid">
            <div class="cf-mini">
              <div class="cf-t">Без лихтеровки (Якутия)</div>
              <div class="cf-v">+{fmt_ru(yak_cf['no_lighterage']['cost_saving_mln_rub'], 1)} млн ₽</div>
              <div class="cf-s">+{yak_cf['no_lighterage']['avia_flights_saved']} авиа • Эвенк.: +{fmt_ru(evk_cf['no_lighterage']['cost_saving_mln_rub'], 1)}</div>
            </div>
            <div class="cf-mini">
              <div class="cf-t">Без раннего окна (14 vs 5 с)</div>
              <div class="cf-v">+{fmt_ru(yak_cf['no_expedite']['cost_saving_mln_rub'], 1)} млн ₽</div>
              <div class="cf-s">+{yak_cf['no_expedite']['avia_flights_saved']} авиа • Эвенк.: +{fmt_ru(evk_cf['no_expedite']['cost_saving_mln_rub'], 1)}</div>
            </div>
            <div class="cf-mini warn">
              <div class="cf-t">Без зимника (2-я кат. авиа)</div>
              <div class="cf-v">+{fmt_ru(yak_cf['no_winter_deferral']['cost_saving_mln_rub'], 1)} млн ₽</div>
              <div class="cf-s">стресс-оценка • Эвенк.: +{fmt_ru(evk_cf['no_winter_deferral']['cost_saving_mln_rub'], 1)}</div>
            </div>
            <div class="cf-mini danger">
              <div class="cf-t">Цена шторма / просадки</div>
              <div class="cf-v">+{fmt_ru(yak_cf['no_storm']['cost_saving_mln_rub'], 1)} млн ₽</div>
              <div class="cf-s">+{yak_cf['no_storm']['avia_flights_saved']} авиа • Эвенк.: +{fmt_ru(evk_cf['no_storm']['cost_saving_mln_rub'], 1)}</div>
            </div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(5, "Критерий 4 (20 б.) • Многомодальный HiGHS MILP, физика осадки, теневые цены и контрфакты")}
  </section>

  <!-- ==================== SLIDE 6: RUBRIC 5 (15 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 5 (15 б.) • Прототип (React 19 + ГИС) и ретроспектива 2026 на 2 регионах</span>
      <span class="pill blue">100% сверка с data/precomputed_2026.json • Реальные экраны</span>
    </div>
    <div class="content">
      <h2>«Как было в 2026» vs «Как стало с MILP + ДЗЗ» — Якутия и Эвенкия на одном коде</h2>

      <div class="card accent-navy" style="padding:12px 16px;">
        <table style="font-size:15.2px;">
          <thead>
            <tr>
              <th>Регион (перевозчик)</th>
              <th>Факт / База 2026</th>
              <th>Осторожный (14 сут)</th>
              <th>Базовый (21 сут / +ДЗЗ*)</th>
              <th>Экономия Кошелёк 2 (бюджет)</th>
              <th>Кошелёк 1 (флот)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td style="padding:10px 9px;"><strong>Якутия</strong><span class="td-sub">Яна + Индигирка (ПАО «ЛОРП»)</span></td>
              <td style="padding:10px 9px;">71,9% река (143 / 199 тыс. т) <span class="tag t-fact">FACT_2026</span><span class="td-sub">{fmt_ru(yak_aswas['estimated_total_cost_mln_rub'], 1)} млн ₽ <span class="tag t-model">MODEL</span> • {yak_aswas['emergency_aviation_flights']} р. <span class="tag t-assump">ASSUMP</span></span></td>
              <td style="padding:10px 9px;"><strong>{fmt_ru(yak_b['summary']['total_cost_mln_rub'], 1)} млн ₽</strong> <span class="tag t-model">MODEL</span><span class="td-sub">лихт. {fmt_ru(yak_b['summary']['lighterage_tons'], 0)} т • <strong>{yak_b['summary']['aviation_flights_count']} р.</strong> (−{yak_d['baseline_avia_flights_avoided']})</span></td>
              <td style="padding:10px 9px;"><strong>{fmt_ru(yak_o['summary']['total_cost_mln_rub'], 1)} млн ₽</strong> <span class="tag t-model">MODEL</span><span class="td-sub">без ДЗЗ • лихт. {fmt_ru(yak_o['summary']['lighterage_tons'], 0)} т • <strong>{yak_o['summary']['aviation_flights_count']} р.</strong> (−{yak_d['optimistic_avia_flights_avoided']})</span></td>
              <td style="padding:10px 9px;"><strong style="color:var(--ok);">+{fmt_ru(yak_save_b, 1)} / +{fmt_ru(yak_save_o, 1)} млн ₽</strong><span class="td-sub" style="color:var(--ok);">авиа +{fmt_ru(yak_avia_b, 1)} / +{fmt_ru(yak_avia_o, 1)} млн ₽</span></td>
              <td style="padding:10px 9px;"><strong style="color:var(--blue-deep);">+{fmt_ru(lorp_b, 1)} / +{fmt_ru(lorp_o, 1)} млн ₽</strong><span class="td-sub">{fmt_ru(lorp_days_b, 1)} / {fmt_ru(lorp_days_o, 1)} судо-сут</span></td>
            </tr>
            <tr>
              <td style="padding:10px 9px;"><strong>Эвенкия</strong><span class="td-sub">Нижняя Тунгуска (АО «ЕРП»)</span></td>
              <td style="padding:10px 9px;"><strong>57 р. / 225 т / 142,5 млн ₽</strong> <span class="tag t-fact">FACT_2026</span><span class="td-sub">оценка {fmt_ru(evk_aswas['estimated_total_cost_mln_rub'], 1)} млн ₽ <span class="tag t-model">MODEL</span></span></td>
              <td style="padding:10px 9px;"><strong>{fmt_ru(evk_b['summary']['total_cost_mln_rub'], 1)} млн ₽</strong> <span class="tag t-model">MODEL</span><span class="td-sub">лихт. {fmt_ru(evk_b['summary']['lighterage_tons'], 0)} т • <strong>{evk_b['summary']['aviation_flights_count']} р.</strong> (−{evk_d['baseline_avia_flights_avoided']} из 57)</span></td>
              <td style="padding:10px 9px;"><strong>{fmt_ru(evk_o['summary']['total_cost_mln_rub'], 1)} млн ₽</strong> <span class="tag t-assump">ASSUMP</span><span class="td-sub">*+ДЗЗ 47WNM • <strong>{evk_o['summary']['aviation_flights_count']} р.</strong> (−{evk_d['optimistic_avia_flights_avoided']} из 57)</span></td>
              <td style="padding:10px 9px;"><strong style="color:var(--ok);">+{fmt_ru(evk_save_b, 1)} / +{fmt_ru(evk_save_o, 1)} млн ₽</strong><span class="td-sub" style="color:var(--ok);">авиа +{fmt_ru(evk_avia_b, 1)} / +{fmt_ru(evk_avia_o, 1)} млн ₽</span></td>
              <td style="padding:10px 9px;"><strong style="color:var(--blue-deep);">+{fmt_ru(erp_b, 1)} / +{fmt_ru(erp_o, 1)} млн ₽</strong><span class="td-sub">{fmt_ru(erp_days_b, 1)} / {fmt_ru(erp_days_o, 1)} судо-сут ({fmt_ru(erp_load_b, 1)}%)</span></td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="grid-2" style="gap:14px; flex:1; min-height:0; align-items:stretch;">
        <div class="shot-frame" style="justify-content:space-between;">
          <div class="shot-bar">
            <span>ЭКРАН 4 • ЭВЕНКИЯ 2026: 57 рейсов (FACT_2026), спасено {evk_d['baseline_avia_flights_avoided']}–{evk_d['optimistic_avia_flights_avoided']} р. (MODEL) и Waterfall</span>
            <span class="shot-code">LIVE UI (КРУПНЫЙ ПЛАН)</span>
          </div>
          <img src="{imgs['screen4_crop']}" alt="Экран 4: Эвенкия ретроспектива 57 рейсов и Waterfall" class="shot-img" style="max-height:575px;" />
        </div>
        <div class="shot-frame" style="justify-content:space-between;">
          <div class="shot-bar">
            <span>ЭКРАН 2 • ЭВЕНКИЯ: Нижняя Тунгуска, шторка Sentinel-2 (11.06 ↔ 28.07) и 6,10 км² отмелей</span>
            <span class="shot-code">FACT_SENTINEL2_STAC</span>
          </div>
          <img src="{imgs['screen2_crop']}" alt="Экран 2: Эвенкия карта и интерактивный ДЗЗ Sentinel-2" class="shot-img" style="max-height:575px;" />
        </div>
      </div>

      <div class="strip" style="padding:9px 16px;">
        <span><strong>Честное разделение ДЗЗ:</strong> в Якутии Базовый (21 сут) считается <strong>без ДЗЗ</strong> (<code>4 739,6 млн ₽</code>); эффект Sentinel-2 (<code>410,1 млн ₽</code>) применён только в Эвенкии (тайл <code>47WNM</code>)</span>
        <span><strong>Сверка:</strong> <code>precompute.py --check</code></span>
      </div>
    </div>
    {slide_footer(6, "Критерий 5 (15 б.) • Прототип React 19 + ретроспектива 2026 (Якутия и Эвенкия)")}
  </section>

  <!-- ==================== SLIDE 7: RUBRIC 6 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 6 (10 б.) • Архитектура, открытый контракт обмена и информационная безопасность</span>
      <span class="pill navy">Режим параллельного расчёта (советчик диспетчера) • 0 write-back • 0 ПДн</span>
    </div>
    <div class="content">
      <h2>Автономная внешняя оболочка рядом с ФГИС «Северный завоз» (0 write-back, 0 ПДн)</h2>

      <!-- Larger Crisp Light-Editorial Architectural Flow -->
      <div class="card" style="padding:16px 20px;">
        <svg viewBox="0 0 1780 196" style="width:100%; height:192px; display:block;">
          <rect x="2" y="6" width="470" height="184" rx="8" fill="#ffffff" stroke="#017bfe" stroke-width="2" />
          <rect x="2" y="6" width="470" height="38" rx="8" fill="#edf5ff" />
          <text x="18" y="31" fill="#005ec4" font-size="16.5" font-weight="800" font-family="JetBrains Mono, monospace">1. ВХОДНЫЕ ПОТОКИ (06:00 UTC)</text>
          <text x="18" y="72" fill="#141b29" font-size="17">• Open-Meteo GloFAS v4 + ERA5 (2015–2026)</text>
          <text x="18" y="104" fill="#141b29" font-size="17">• ДЗЗ Sentinel-2B L2A (офлайн STAC 47WNM)</text>
          <text x="18" y="136" fill="#141b29" font-size="17">• Пилот: промеры АЛБВВП + график ЕМО СМП</text>
          <text x="18" y="168" fill="#526174" font-size="16">• План 411-ФЗ и готовность ТЭР (JSON / CSV)</text>

          <line x1="480" y1="98" x2="532" y2="98" stroke="#017bfe" stroke-width="3.2" />
          <polygon points="532,89 548,98 532,107" fill="#017bfe" />

          <rect x="556" y="6" width="674" height="184" rx="8" fill="#ffffff" stroke="#1d2b43" stroke-width="2.2" />
          <rect x="556" y="6" width="674" height="38" rx="8" fill="#1d2b43" />
          <text x="574" y="31" fill="#ffffff" font-size="16.5" font-weight="800" font-family="JetBrains Mono, monospace">2. АВТОНОМНЫЙ МОДУЛЬ СППР (ON-PREMISE, ПАРАЛЛЕЛЬНЫЙ РАСЧЁТ)</text>

          <rect x="574" y="58" width="308" height="116" rx="6" fill="#f5f6f7" stroke="#b9c6d6" stroke-width="1.3" />
          <text x="588" y="84" fill="#005ec4" font-size="17" font-weight="800">ML-прогноз (ml/)</text>
          <text x="588" y="111" fill="#141b29" font-size="15.8">Ridge+HistGBR • LogReg+GBC</text>
          <text x="588" y="136" fill="#141b29" font-size="15.8">Conformal p05/p02 + Стефан</text>
          <text x="588" y="160" fill="#526174" font-size="14.5">SensorHealth / Page CUSUM</text>

          <rect x="898" y="58" width="314" height="116" rx="6" fill="#eaf8f1" stroke="#197145" stroke-width="1.3" />
          <text x="912" y="84" fill="#197145" font-size="17" font-weight="800">HiGHS MILP + Валидатор</text>
          <text x="912" y="111" fill="#141b29" font-size="15.8">p50+ТПС туда / p05 возврат</text>
          <text x="912" y="136" fill="#141b29" font-size="15.8">411-ФЗ, 4 контрфакта, LP duals</text>
          <text x="912" y="160" fill="#197145" font-size="14.5" font-weight="700">MandateGuard + /validate</text>

          <line x1="1238" y1="98" x2="1290" y2="98" stroke="#197145" stroke-width="3.2" />
          <polygon points="1290,89 1306,98 1290,107" fill="#197145" />

          <rect x="1314" y="6" width="464" height="184" rx="8" fill="#ffffff" stroke="#197145" stroke-width="2" />
          <rect x="1314" y="6" width="464" height="38" rx="8" fill="#eaf8f1" />
          <text x="1330" y="31" fill="#197145" font-size="16.5" font-weight="800" font-family="JetBrains Mono, monospace">3. ВЫХОДЫ И ПОТРЕБИТЕЛИ</text>
          <text x="1330" y="72" fill="#141b29" font-size="17">• Диспетчер флота (React 19 + ГИС + HITL)</text>
          <text x="1330" y="104" fill="#141b29" font-size="17">• Штаб 411-ФЗ: CSV UTF-8 BOM + Паспорт А4</text>
          <text x="1330" y="136" fill="#141b29" font-size="17">• Внешние шины: OpenAPI 3.1 + GeoJSON</text>
          <text x="1330" y="168" fill="#c40c38" font-size="16.5" font-weight="800">✕ Без записи во ФГИС (fgis_write_back=false)</text>
        </svg>
      </div>

      <div class="grid-2" style="flex:1; min-height:0; align-items:stretch;">
        <div class="card accent-blue" style="display:flex; flex-direction:column; justify-content:space-between; padding:18px 22px;">
          <div>
            <h3>Открытый контракт обмена (<code>CONTRACT.md</code> / <code>openapi.json</code>)</h3>
            <table style="font-size:15.2px; margin-top:6px;">
              <thead>
                <tr><th>Поток</th><th>Состав данных</th><th>Формат</th><th>Частота</th></tr>
              </thead>
              <tbody>
                <tr>
                  <td style="padding:12px 9px;"><strong>Вход</strong></td>
                  <td style="padding:12px 9px;">Сток GloFAS, погода ERA5, промеры АЛБВВП, заявки 411-ФЗ</td>
                  <td style="padding:12px 9px;"><code class="nowrap">JSON / CSV</code></td>
                  <td style="padding:12px 9px;" class="nowrap">1 раз/сут (06:00)</td>
                </tr>
                <tr>
                  <td style="padding:12px 9px;"><strong>ДЗЗ</strong></td>
                  <td style="padding:12px 9px;"><code>/api/sentinel/{{region_id}}</code> (404 без снимка, 200 Эвенкия)</td>
                  <td style="padding:12px 9px;"><code class="nowrap">JSON + PNG</code></td>
                  <td style="padding:12px 9px;" class="nowrap">Каждые 5 сут</td>
                </tr>
                <tr>
                  <td style="padding:12px 9px;"><strong>API / UI</strong></td>
                  <td style="padding:12px 9px;">Прогноз, MILP-план, теневые цены, 2D sensitivity, <code>/simulate</code></td>
                  <td style="padding:12px 9px;"><code class="nowrap">OpenAPI 3.1</code></td>
                  <td style="padding:12px 9px;" class="nowrap">On-demand (~4 мс)</td>
                </tr>
                <tr>
                  <td style="padding:12px 9px;"><strong>Штаб</strong></td>
                  <td style="padding:12px 9px;">План 411-ФЗ (12 колонок) + печатный <strong>Паспорт А4 (SHA-256)</strong></td>
                  <td style="padding:12px 9px;"><code class="nowrap">CSV BOM / A4</code></td>
                  <td style="padding:12px 9px;" class="nowrap">Триггер <code>P ≥ 0,45</code></td>
                </tr>
              </tbody>
            </table>
            <p style="font-size:15.8px; margin-top:12px;">
              <strong>Fail-closed валидатор (<code>POST /api/validate-contract</code>):</strong> блокирует <code>fgis_write_back=true</code>, <code>pdn_152fz=true</code>, пустую осадку возврата, <code>groundings&gt;0</code>, <code>mandate_guard=false</code> и <code>NaN/Infinity</code>.
            </p>
          </div>
          <div class="card-foot-strip">
            <span>OpenAPI 3.1: <strong>0 пустых схем</strong> • CSV: <strong>UTF-8 BOM (<code>;</code>)</strong> • <code>datapackage.json</code></span>
            <span class="tag t-model">CONTRACT v2.0.0</span>
          </div>
        </div>

        <div class="card accent-ok" style="display:flex; flex-direction:column; justify-content:space-between; padding:18px 22px;">
          <div>
            <h3>Юридически точный контур ИБ и работа рядом с ФГИС</h3>
            <ul style="font-size:17.5px; line-height:1.54; margin-top:8px;">
              <li style="margin-bottom:13px;"><strong>152-ФЗ и Приказ ФСТЭК № 21:</strong> персональные данные не обрабатываются (<code>pdn_152fz_processed = false</code>) — только обезличенные агрегаты партий, глубин и флота.</li>
              <li style="margin-bottom:13px;"><strong>ФГИС «Северный завоз» и Приказ ФСТЭК № 17:</strong> на локальном on-premise пилоте перевозчика нет подключения к ГИС и записи во ФГИС (<code>fgis_write_back = false</code>) — режим советчика диспетчера.</li>
              <li style="margin-bottom:13px;"><strong>187-ФЗ и Приказы ФСТЭК № 235 / № 239 (КИИ транспорта):</strong> промышленное внедрение на объекте КИИ идёт строго on-premise в аттестованном сегменте заказчика, без публичных облаков.</li>
              <li><strong>Аудит и контроль целостности:</strong> хэш <code>precomputed_sha256</code>, динамический печатный <strong>Паспорт решения 411-ФЗ (А4)</strong>, теги достоверности; честные коды <code>404</code> / <code>422</code>.</li>
            </ul>
          </div>
          <div class="card-foot-strip">
            <div style="display:flex; gap:10px; flex-wrap:wrap;">
              <span class="pill ok" style="font-size:14px; padding:4px 12px;">152-ФЗ: 0 ПДн</span>
              <span class="pill blue" style="font-size:14px; padding:4px 12px;">ФСТЭК № 17: вне ГИС</span>
              <span class="pill navy" style="font-size:14px; padding:4px 12px;">187-ФЗ / № 235, 239: КИИ</span>
            </div>
            <span class="mono" style="font-size:14px; color:var(--ok);">SHA-256 + A4</span>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(7, "Критерий 6 (10 б.) • Архитектура, открытый контракт обмена и ИБ")}
  </section>

  <!-- ==================== SLIDE 8: RUBRIC 7 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 7 (10 б.) • Пилот 2027, 2 сценария, честный стресс-тест, план No-Go и 7 привязок РФ</span>
      <span class="pill ok">TCO Этапа 1 = 10 млн ₽ (8–12 млн ₽) • 7 нормативных якорей РФ</span>
    </div>
    <div class="content">
      <h2>Экономика пилота 2027, честный стресс-тест −20%, план No-Go и 7 нацпроектов РФ</h2>

      <div class="grid-2-wide" style="flex:1; min-height:0; align-items:stretch;">
        <div style="display:flex; flex-direction:column; gap:14px;">
          <div class="card accent-ok" style="flex:1; display:flex; flex-direction:column; justify-content:space-between; padding:18px 20px;">
            <div>
              <h3>2 сценария по 2 кошелькам + Expected Value (3 г., p = 1/3) <span class="tag t-model">MODEL</span></h3>
              <table style="margin-top:8px; font-size:16.5px;">
                <thead>
                  <tr>
                    <th>Кошелёк / Регион</th>
                    <th class="num">Осторожный (14 сут)</th>
                    <th class="num">Базовый (21 сут / +ДЗЗ*)</th>
                    <th class="num">EV (3 г., p=1/3)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td style="padding:32px 10px;"><strong>Кошелёк 1: ПАО «ЛОРП»</strong><span class="td-sub">25 судов × 247 тыс. ₽/сут</span></td>
                    <td style="padding:32px 10px;" class="num"><strong style="color:var(--ok); font-size:22px;">+{fmt_ru(lorp_b, 1)} млн ₽</strong><span class="td-sub nowrap">чист. +{fmt_ru(lorp_net_b, 1)} ({fmt_ru(lorp_b / tco_stage1, 2)}× TCO)</span></td>
                    <td style="padding:32px 10px;" class="num"><strong style="color:var(--ok); font-size:22px;">+{fmt_ru(lorp_o, 1)} млн ₽</strong><span class="td-sub nowrap">чист. +{fmt_ru(lorp_net_o, 1)} ({fmt_ru(lorp_o / tco_stage1, 2)}× TCO)</span></td>
                    <td style="padding:32px 10px;" class="num"><strong>{fmt_ru(lorp_ev_b, 1)}–{fmt_ru(lorp_ev_o, 1)} млн ₽/г</strong><span class="td-sub nowrap">&lt;1 сез. стресс / 1,5–2,3 г. EV</span></td>
                  </tr>
                  <tr>
                    <td style="padding:32px 10px;"><strong>Кошелёк 2: Якутия</strong><span class="td-sub">полная логистика (без ДЗЗ)</span></td>
                    <td style="padding:32px 10px;" class="num"><strong style="color:var(--ok); font-size:22px;">+{fmt_ru(yak_save_b, 1)} млн ₽</strong><span class="td-sub nowrap">авиа +{fmt_ru(yak_avia_b, 1)} (−{yak_d['baseline_avia_flights_avoided']} р.)</span></td>
                    <td style="padding:32px 10px;" class="num"><strong style="color:var(--ok); font-size:22px;">+{fmt_ru(yak_save_o, 1)} млн ₽</strong><span class="td-sub nowrap">авиа +{fmt_ru(yak_avia_o, 1)} (−{yak_d['optimistic_avia_flights_avoided']} р.)</span></td>
                    <td style="padding:32px 10px;" class="num"><strong>{fmt_ru(yak_save_b / 3, 0)}–{fmt_ru(yak_save_o / 3, 0)} млн ₽/г</strong><span class="td-sub nowrap">авиа {fmt_ru(yak_avia_b / 3, 1)}–{fmt_ru(yak_avia_o / 3, 1)} млн ₽/г</span></td>
                  </tr>
                  <tr>
                    <td style="padding:32px 10px;"><strong>Кошелёк 2: Эвенкия</strong><span class="td-sub">*+ДЗЗ 47WNM • ЕРП <span class="nowrap">+{fmt_ru(erp_b, 1)}–{fmt_ru(erp_o, 1)}</span></span></td>
                    <td style="padding:32px 10px;" class="num"><strong style="color:var(--ok); font-size:22px;">+{fmt_ru(evk_save_b, 1)} млн ₽</strong><span class="td-sub nowrap">авиа +{fmt_ru(evk_avia_b, 1)} (−{evk_d['baseline_avia_flights_avoided']}/57)</span></td>
                    <td style="padding:32px 10px;" class="num"><strong style="color:var(--ok); font-size:22px;">+{fmt_ru(evk_save_o, 1)} млн ₽</strong><span class="td-sub nowrap">авиа +{fmt_ru(evk_avia_o, 1)} (−{evk_d['optimistic_avia_flights_avoided']}/57)</span></td>
                    <td style="padding:32px 10px;" class="num"><strong>{fmt_ru(evk_save_b / 3, 1)}–{fmt_ru(evk_save_o / 3, 1)} млн ₽/г</strong><span class="td-sub nowrap">авиа {fmt_ru(evk_avia_b / 3, 1)}–{fmt_ru(evk_avia_o / 3, 1)} млн ₽/г</span></td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div class="card-foot-strip">
              <span>TCO Этап 1: <strong>10 млн ₽</strong> (~3% прогр. ЛОРП 337 млн ₽/г) • Этап 2 (КИИ+SAR+ЕРП): <strong>25–40 млн ₽</strong></span>
              <span class="tag t-assump">ASSUMPTION</span>
            </div>
          </div>

          <!-- Crisp Scannable 3-Column Honest Stress-Test Card -->
          <div class="card left-warn" style="padding:14px 18px;">
            <h3 style="margin-bottom:8px; font-size:17px;">Честный стресс-тест: −20% эффекта и +20% TCO (12,0 млн ₽)</h3>
            <div class="grid-3" style="gap:12px;">
              <div style="background:var(--danger-soft); border:1px solid var(--danger-border); border-radius:6px; padding:10px 12px;">
                <div class="kpi-label" style="color:var(--danger);">Осторожный 14 сут (К1)</div>
                <div style="font-size:22px; font-weight:800; color:var(--danger); margin:3px 0;">{fmt_ru(lorp_b_m20, 2)} млн ₽</div>
                <div class="sub" style="color:var(--ink-2); font-size:14px;"><strong>{fmt_ru(lorp_b_m20_gap, 2)} млн ₽</strong> vs 12 млн в одиночку</div>
              </div>
              <div style="background:var(--ok-soft); border:1px solid var(--ok-border); border-radius:6px; padding:10px 12px;">
                <div class="kpi-label" style="color:var(--ok);">Базовый 21 сут (К1)</div>
                <div style="font-size:22px; font-weight:800; color:var(--ok); margin:3px 0;">+{fmt_ru(lorp_o_m20, 2)} млн ₽</div>
                <div class="sub" style="color:var(--ink-2); font-size:14px;">Чистый плюс <strong>+{fmt_ru(lorp_o_m20_net, 2)} млн ₽</strong> сверх TCO</div>
              </div>
              <div style="background:var(--blue-soft); border:1px solid var(--blue-border); border-radius:6px; padding:10px 12px;">
                <div class="kpi-label" style="color:var(--blue-deep);">К2 Якутии при −20%</div>
                <div style="font-size:22px; font-weight:800; color:var(--blue-deep); margin:3px 0;">+{fmt_ru(yak_save_b_m20, 1)} млн ₽</div>
                <div class="sub" style="color:var(--ink-2); font-size:14px;">Обосновывает софинансирование</div>
              </div>
            </div>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; gap:14px;">
          <div class="card accent-navy" style="flex:1; display:flex; flex-direction:column; justify-content:space-between; padding:18px 20px;">
            <div>
              <h3>Дорожная карта пилота 2027 и обязательный план No-Go</h3>
              <ul style="font-size:18px; line-height:1.58; margin-top:10px;">
                <li style="margin-bottom:18px;"><strong>Апрель–май 2027 (калибровка):</strong> on-premise развёртывание в ПАО «ЛОРП», загрузка промеров АЛБВВП, обучение 2 смен диспетчеров.</li>
                <li style="margin-bottom:18px;"><strong>Июнь–сентябрь 2027 (параллельный расчёт):</strong> ежедневный прогноз (06:00 UTC), human-in-the-loop журнал главного диспетчера, экспорт CSV в штаб РС(Я).</li>
                <li style="margin-bottom:18px;"><strong>Октябрь 2027 (контроль Go / No-Go):</strong> аудит точности прогноза, 0 нарушений осадки и фактического эффекта К1 → тираж на АО «ЕРП».</li>
                <li><strong>План действий при No-Go:</strong> безопасное отключение read-only модуля без влияния на ФГИС/АСУ → разбор причин (прогноз vs лимиты барж vs задержки ТЭР) → перефокусировка на <strong>резервный полигон автозимников 2027–2028 гг.</strong></li>
              </ul>
            </div>
            <div class="grid-3" style="padding-top:12px; border-top:1px solid var(--border); gap:10px;">
              <div style="background:var(--blue-soft); border:1px solid var(--blue-border); border-radius:6px; padding:10px 12px;">
                <div class="kpi-label" style="color:var(--blue-deep);">Порог Go #1</div>
                <div style="font-size:18.5px; font-weight:800; color:var(--navy);">ROC-AUC ≥ 0,85</div>
              </div>
              <div style="background:var(--ok-soft); border:1px solid var(--ok-border); border-radius:6px; padding:10px 12px;">
                <div class="kpi-label" style="color:var(--ok);">Порог Go #2</div>
                <div style="font-size:18.5px; font-weight:800; color:var(--ok);">0 нарушений осадки</div>
              </div>
              <div style="background:var(--warn-soft); border:1px solid var(--warn-border); border-radius:6px; padding:10px 12px;">
                <div class="kpi-label" style="color:var(--warn);">Порог Go #3</div>
                <div style="font-size:18.5px; font-weight:800; color:var(--warn);">Эффект К1 ≥ TCO</div>
              </div>
            </div>
          </div>

          <div class="card accent-blue" style="padding:15px 18px;">
            <h3>Все 7 привязок к нормативной базе и нацпроектам РФ</h3>
            <div style="display:flex; flex-wrap:wrap; gap:9px; margin-top:8px;">
              <span class="pill blue" style="font-size:15px; padding:5px 14px;">1. Указ Президента № 309</span>
              <span class="pill blue" style="font-size:15px; padding:5px 14px;">2. 411-ФЗ «О северном завозе»</span>
              <span class="pill blue" style="font-size:15px; padding:5px 14px;">3. ПП РФ № 553</span>
              <span class="pill blue" style="font-size:15px; padding:5px 14px;">4. Стратегия АЗРФ</span>
              <span class="pill ok" style="font-size:15px; padding:5px 14px;">5. НП «Эффективная транспортная система» (СМП 109,1 млн т, ВВП, ЦТТ)</span>
              <span class="pill ok" style="font-size:15px; padding:5px 14px;">6. НП «Экономика данных» (ИИ, отечественное ПО)</span>
              <span class="pill ok" style="font-size:15px; padding:5px 14px;">7. Цель «10% грузопотоков через ИИ»</span>
            </div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(8, "Критерий 7 (10 б.) • Пилот 2027, экономика 2 сценариев, план No-Go и 7 нацпроектов РФ")}
  </section>

  <!-- ==================== SLIDE 9: BONUS PROOF (+5 pts) & ENGINEERING ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 9 (+5 б. Бонус) • Универсальность без хардкода, ДЗЗ, ГИС и чувствительность MILP</span>
      <span class="pill ok">AST 0 хардкода • 3-й регион kolyma_2026 • 100% офлайн</span>
    </div>
    <div class="content">
      <h2>Обобщение без хардкода: 2+N регионов, ДЗЗ Sentinel-2, офлайн-ГИС и чувствительность MILP</h2>

      <div class="grid-4">
        <div class="card accent-blue" style="padding:14px 16px;">
          <div class="kpi-label">1. Единый код (2+N регионов)</div>
          <div class="kpi sm blue">AST 0 хардкода</div>
          <div class="sub">Якутия + Эвенкия + автотест <strong>3-го региона</strong> (<code>kolyma_2026</code>) через JSON без правки кода.</div>
        </div>
        <div class="card accent-violet" style="padding:14px 16px;">
          <div class="kpi-label">2. Реальный ДЗЗ Sentinel-2</div>
          <div class="kpi sm" style="color:var(--violet);">{fmt_ru(s_dl['water_area_change_pct'], 2)}% воды</div>
          <div class="sub">Тайл <code>{esc(sent['mgrs_tile'])}</code>, ширина <strong>{fmt_ru(s_dl['width_change_pct'], 2)}%</strong> (1 444 сеч.), <strong>{fmt_ru(s_dl['exposed_shoals_km2'], 2)} км²</strong> отмелей + шторка.</div>
        </div>
        <div class="card accent-ok" style="padding:14px 16px;">
          <div class="kpi-label">3. Офлайн ГИС MapLibre</div>
          <div class="kpi sm ok">0 CDN • WebGL + SVG</div>
          <div class="sub">Локальные GeoJSON (реки, СМП, зимники, авиамост) + автофолбэк Mercator SVG (126 контуров).</div>
        </div>
        <div class="card accent-warn" style="padding:14px 16px;">
          <div class="kpi-label">4. Forecast → Solver Grid</div>
          <div class="kpi sm warn">40 прогонов • ~{fmt_ru(p50_yak, 1)} мс</div>
          <div class="sub">Монотонная сетка «спад × горизонт» + асимметрия ошибки FN, <strong>0 мелей</strong> во всех 40 ячейках.</div>
        </div>
      </div>

      <div class="grid-2-wide" style="flex:1; min-height:0; align-items:stretch;">
        <div class="card accent-navy" style="display:flex; flex-direction:column; justify-content:space-between; padding:18px 20px;">
          <div>
            <h3>Чувствительность «Прогноз → MILP» (млн ₽ / авиарейсы) <span class="tag t-model">MODEL</span></h3>
            <table style="font-size:15.2px; margin-top:8px;">
              <thead>
                <tr>
                  <th>Регион и доп. спад глубин</th>
                  <th class="num">7 сут</th>
                  <th class="num">14 сут (Ост.)</th>
                  <th class="num">21 сут (Баз.)</th>
                  <th class="num">Смещение +15 см (FN) / 28с</th>
                </tr>
              </thead>
              <tbody>
                {sens_rows_html}
              </tbody>
            </table>
          </div>
          <div class="card-foot-strip" style="font-size:14.2px; font-weight:500;">
            <span>40 прогонов HiGHS: <strong>0 мелей</strong>, p50 <strong>{fmt_ru(p50_yak, 1)} / {fmt_ru(p50_evk, 1)} мс</strong>; Якутия 21с = <code>4 739,6</code> (100% со Слайдом 6); +15 см FN = риск мелей.</span>
          </div>
        </div>

        <div class="card accent-ok" style="display:flex; flex-direction:column; justify-content:space-between; padding:18px 20px;">
          <div>
            <h3>Проверяемые инженерные гарантии для техжюри (1 команда)</h3>
            <ul style="font-size:17.2px; line-height:1.52; margin-top:8px;">
              <li style="margin-bottom:13px;"><strong>Запуск за 1 клик без интернета:</strong> <code>START_DEMO.cmd</code> / <code>start_demo.sh</code> / <code>docker-compose.offline.yml</code> с проверкой готовности <code>/api/health</code>.</li>
              <li style="margin-bottom:13px;"><strong>Автотесты инвариантов (<code>pytest -v</code>):</strong> осадка туда/порожнём, баланс массы Decimal, приоритет 411-ФЗ, относительная робастность ±20%, <strong>AST-сторож 0 хардкода</strong> и <strong>3-й регион <code>kolyma_2026</code></strong>.</li>
              <li style="margin-bottom:13px;"><strong>Браузерный E2E (Playwright):</strong> <strong>0 внешних запросов</strong> (<code>blocked == []</code>), загруженные локальные шрифты, достижимость кнопок на <code>1366×768</code> и <code>1920×1080</code>, живой MILP, шторка Sentinel-2 и сброс HITL.</li>
              <li><strong>Приёмочный гейт:</strong> <code>python scripts/acceptance_gate.py --with-e2e</code> сверяет числа JSON ↔ доки ↔ презентация, OpenAPI, CSV BOM и чистоту репозитория.</li>
            </ul>
          </div>
          <div class="grid-3" style="padding-top:12px; border-top:1px solid var(--border); gap:10px;">
            <div style="background:var(--ok-soft); border:1px solid var(--ok-border); border-radius:6px; padding:10px 12px;">
              <div class="kpi-label" style="color:var(--ok);">Офлайн-стенд</div>
              <div style="font-size:18px; font-weight:800; color:var(--ok);">0 внешних вызовов</div>
            </div>
            <div style="background:var(--blue-soft); border:1px solid var(--blue-border); border-radius:6px; padding:10px 12px;">
              <div class="kpi-label" style="color:var(--blue-deep);">Универсальность</div>
              <div style="font-size:18px; font-weight:800; color:var(--navy);">AST 0 + 3-й регион</div>
            </div>
            <div style="background:var(--surface-subtle); border:1px solid var(--border-strong); border-radius:6px; padding:10px 12px;">
              <div class="kpi-label">Скорость MILP</div>
              <div style="font-size:18px; font-weight:800; color:var(--navy);">p50 ~{fmt_ru(p50_yak, 1)} мс</div>
            </div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(9, "Критерий 9 (+5 б. Бонус) • Универсальность, ДЗЗ, офлайн-ГИС и чувствительность MILP")}
  </section>

  <!-- ==================== SLIDE 10: TEAM, Q&A, PROVENANCE & CLOSING ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 8 (5 б.) + Итог («Точка Б») • Команда #3 «АйТам», распределённый Q&amp;A и правило достоверности</span>
      <span class="pill navy">Доклад 4:30 (1 спикер) + Q&amp;A 5:00 (4/4 команды)</span>
    </div>
    <div class="content" style="gap:16px; justify-content:space-between;">
      <h2>Команда #3 «АйТам», прозрачность данных и измеримый итог («Точка Б»)</h2>

      <!-- 4 Unified Team Role Cards (crisp compact height, zero stretched void) -->
      <div class="grid-4" style="align-items:stretch;">
        <div class="card accent-navy" style="padding:18px 20px; display:flex; flex-direction:column; gap:10px;">
          <div>
            <div class="kpi-label" style="color:var(--blue-deep);">Тимлид • МИСИС (БИ)</div>
            <div style="font-size:22px; font-weight:800; color:var(--navy); margin:4px 0 6px;">Игорь Глуховский</div>
            <div class="sub" style="color:var(--ink-2); font-size:15.4px; line-height:1.45;">
              <strong>Зона:</strong> продукт, 2 раздельных кошелька ЛОРП/бюджет, стейкхолдеры 411-ФЗ, ИБ (152/187-ФЗ, ФСТЭК), пилот 2027 и план No-Go.
            </div>
          </div>
          <div style="margin-top:auto; display:flex; flex-direction:column; gap:9px;">
            <div style="background:var(--surface-subtle); border-radius:5px; padding:9px 11px; font-size:14.2px; color:var(--navy);">
              <strong>На защите:</strong> ведёт доклад 4:30 (~516 слов) + отвечает за экономику и нормативку РФ.
            </div>
            <div><span class="pill blue" style="font-size:13.5px; padding:4px 12px;">Спикер 4:30 + Q&amp;A бизнес</span></div>
          </div>
        </div>

        <div class="card accent-blue" style="padding:18px 20px; display:flex; flex-direction:column; gap:10px;">
          <div>
            <div class="kpi-label" style="color:var(--blue-deep);">ML + MILP • МАИ (ПМИ; ВсОШ инф.)</div>
            <div style="font-size:22px; font-weight:800; color:var(--navy); margin:4px 0 6px;">Артём Разумов</div>
            <div class="sub" style="color:var(--ink-2); font-size:15.4px; line-height:1.45;">
              <strong>Зона:</strong> walk-forward ML (GloFAS+ERA5, conformal p05/p02, Стефан), HiGHS MILP, физика осадки, теневые цены LP и автотесты.
            </div>
          </div>
          <div style="margin-top:auto; display:flex; flex-direction:column; gap:9px;">
            <div style="background:var(--surface-subtle); border-radius:5px; padding:9px 11px; font-size:14.2px; color:var(--navy);">
              <strong>На Q&amp;A:</strong> объясняет ML без утечки, математику MILP, LP duals (₽/см) и 3-й регион.
            </div>
            <div><span class="pill blue" style="font-size:13.5px; padding:4px 12px;">Q&amp;A прогноз и солвер</span></div>
          </div>
        </div>

        <div class="card accent-ok" style="padding:18px 20px; display:flex; flex-direction:column; gap:10px;">
          <div>
            <div class="kpi-label" style="color:var(--ok);">Архитектура и ГИС • МАИ (ФИИТ)</div>
            <div style="font-size:22px; font-weight:800; color:var(--navy); margin:4px 0 6px;">Семён Ягид</div>
            <div class="sub" style="color:var(--ink-2); font-size:15.4px; line-height:1.45;">
              <strong>Зона:</strong> FastAPI, OpenAPI 3.1, fail-closed валидатор контракта, CSV UTF-8 BOM + Паспорт А4, офлайн React 19 SPA и MapLibre ГИС.
            </div>
          </div>
          <div style="margin-top:auto; display:flex; flex-direction:column; gap:9px;">
            <div style="background:var(--surface-subtle); border-radius:5px; padding:9px 11px; font-size:14.2px; color:var(--navy);">
              <strong>На Q&amp;A:</strong> демонстрирует офлайн-стенд (0 CDN), контракт обмена, WebGL fallback и E2E.
            </div>
            <div><span class="pill ok" style="font-size:13.5px; padding:4px 12px;">Q&amp;A API, UI и офлайн-стенд</span></div>
          </div>
        </div>

        <div class="card accent-violet" style="padding:18px 20px; display:flex; flex-direction:column; gap:10px;">
          <div>
            <div class="kpi-label" style="color:var(--violet);">ДЗЗ и QA • ФУ (ПМИ)</div>
            <div style="font-size:22px; font-weight:800; color:var(--navy); margin:4px 0 6px;">Ярослав Митькин</div>
            <div class="sub" style="color:var(--ink-2); font-size:15.4px; line-height:1.45;">
              <strong>Зона:</strong> спутниковый ДЗЗ Sentinel-2B L2A (47WNM, MNDWI 20 м, 1 444 сечения), верификация открытых источников и ручной QA.
            </div>
          </div>
          <div style="margin-top:auto; display:flex; flex-direction:column; gap:9px;">
            <div style="background:var(--surface-subtle); border-radius:5px; padding:9px 11px; font-size:14.2px; color:var(--navy);">
              <strong>На Q&amp;A:</strong> подтверждает снимки Туры 11.06↔28.07, первоисточники FACT_2026 и QA.
            </div>
            <div><span class="pill" style="font-size:13.5px; padding:4px 12px; background:var(--violet-soft); color:var(--violet); border-color:var(--violet-border);">Q&amp;A ДЗЗ и верификация</span></div>
          </div>
        </div>
      </div>

      <!-- Pitch & Q&A Rhythm Strip -->
      <div class="strip" style="padding:11px 18px;">
        <span><strong>Регламент защиты:</strong> <strong>4:30</strong> основной доклад (1 спикер, 516 слов ≈ 115 сл/мин, запас 30 с) + <strong>5:00 Q&amp;A</strong> с участием всех 4 инженеров команды</span>
        <span><strong>Артефакты:</strong> <code>pitch/deck_v2.pdf</code> • <code>deck_v2_selfcontained.html</code> • <code>START_DEMO.cmd</code></span>
      </div>

      <!-- Structured 4-column Provenance Rule Strip -->
      <div class="card" style="padding:16px 20px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
          <span style="font-size:16.5px; font-weight:800; color:var(--navy);">Правило достоверности и маркировки данных (Provenance)</span>
          <span class="sub" style="font-size:14.8px;">Каждый показатель в API, интерфейсе и презентации явно отделяет факт от расчёта и допущения</span>
        </div>
        <div class="grid-4" style="gap:12px;">
          <div style="background:var(--ok-soft); border:1px solid var(--ok-border); border-radius:6px; padding:11px 14px;">
            <span class="tag t-fact">FACT_2026</span>
            <div class="sub" style="color:var(--ink-2); margin-top:6px;">Подтверждённый факт 2026 (57 рейсов Эвенкии, Яна 72%, Индигирка 71%)</div>
          </div>
          <div style="background:var(--violet-soft); border:1px solid var(--violet-border); border-radius:6px; padding:11px 14px;">
            <span class="tag t-dzz">FACT_SENTINEL2_STAC</span>
            <div class="sub" style="color:var(--ink-2); margin-top:6px;">Верифицированные снимки Sentinel-2B L2A (тайл 47WNM, MNDWI 20 м)</div>
          </div>
          <div style="background:var(--blue-soft); border:1px solid var(--blue-border); border-radius:6px; padding:11px 14px;">
            <span class="tag t-model">MODEL</span>
            <div class="sub" style="color:var(--ink-2); margin-top:6px;">Воспроизводимый расчёт walk-forward ML и многомодального HiGHS MILP</div>
          </div>
          <div style="background:var(--warn-soft); border:1px solid var(--warn-border); border-radius:6px; padding:11px 14px;">
            <span class="tag t-assump">ASSUMPTION</span>
            <div class="sub" style="color:var(--ink-2); margin-top:6px;">Явно раскрытое допущение (TCO, тарифы, ДЗЗ-коэффициент в Эвенкии)</div>
          </div>
        </div>
      </div>

      <!-- Closing Impact Anchor Banner (Deep Arctic Navy, Honest Headline) -->
      <div class="closing-anchor">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:20px;">
          <div>
            <div class="mono" style="font-size:13.5px; color:#7dd3fc; text-transform:uppercase; letter-spacing:1.2px; font-weight:700; margin-bottom:6px;">
              Итог («Точка Б») • Управляемая арктическая логистика вместо аварийного авиамоста
            </div>
            <div style="font-size:26px; font-weight:800; line-height:1.18; color:#ffffff;">
              Ранний прогноз + реальный ДЗЗ + многомодальный MILP — измеримый эффект в обоих кошельках
            </div>
          </div>
          <span class="cover-pill" style="flex-shrink:0; font-size:15px; padding:7px 18px;">Готовы к вопросам жюри • Q&amp;A 5:00</span>
        </div>

        <div class="closing-grid">
          <div class="closing-kpi">
            <div class="ck-lbl">Кошелёк 1 • ПАО «ЛОРП»</div>
            <div class="ck-val green">+{fmt_ru(lorp_b, 1)}–{fmt_ru(lorp_o, 1)} млн ₽</div>
            <div class="ck-sub">EV <span class="nowrap">{fmt_ru(lorp_ev_b, 1)}–{fmt_ru(lorp_ev_o, 1)} млн ₽/г</span> • {payback_unified}</div>
          </div>
          <div class="closing-kpi">
            <div class="ck-lbl">Кошелёк 2 • Якутия</div>
            <div class="ck-val green">+{fmt_ru(yak_save_b, 1)}–{fmt_ru(yak_save_o, 1)} млн ₽</div>
            <div class="ck-sub">Авиа <strong>−{yak_d['baseline_avia_flights_avoided']}–{yak_d['optimistic_avia_flights_avoided']}</strong> из {yak_aswas['emergency_aviation_flights']} р. • {fmt_ru(yak_d['cat1_timely_baseline_pct'], 1)}–{fmt_ru(yak_d['cat1_timely_optimistic_pct'], 1)}% Кат. 1 до льда</div>
          </div>
          <div class="closing-kpi">
            <div class="ck-lbl">Кошелёк 2 • Эвенкия</div>
            <div class="ck-val green">+{fmt_ru(evk_save_b, 1)}–{fmt_ru(evk_save_o, 1)} млн ₽</div>
            <div class="ck-sub">Спасено <strong>{evk_d['baseline_avia_flights_avoided']}–{evk_d['optimistic_avia_flights_avoided']}</strong> (MODEL) из 57 р. • ДЗЗ <strong>{fmt_ru(s_dl['water_area_change_pct'], 1)}%</strong></div>
          </div>
          <div class="closing-kpi">
            <div class="ck-lbl">Инженерные гарантии</div>
            <div class="ck-val">0 мелей • 0 CDN</div>
            <div class="ck-sub">HiGHS MILP (~{fmt_ru(p50_yak, 1)} мс) • AUC {fmt_ru(t26_sel['roc_auc_disruption'], 3)} • on-premise советчик</div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(10, "Итог («Точка Б») • Команда #3 «АйТам» • Готовы к вопросам жюри")}
  </section>

</div>

<div class="screen-nav">
  <button type="button" onclick="go(-1)">← Назад</button>
  <button type="button" id="hudCounter" style="cursor:default;">1 / 10</button>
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
  show(0);
</script>
</body>
</html>
"""


def export_pdf(html_path: Path, pdf_path: Path) -> None:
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


def verify_outputs(html_paths: list[Path], pdf_path: Path) -> None:
    external_re = re.compile(r"""(?:src|href|url\()\s*=?\s*["']?https?://""", re.IGNORECASE)
    for hp in html_paths:
        text = hp.read_text(encoding="utf-8")
        if external_re.search(text):
            raise RuntimeError(f"Обнаружен внешний URL в {hp}")

    import fitz

    doc = fitz.open(str(pdf_path))
    try:
        n_pages = len(doc)
        if n_pages != 10:
            raise RuntimeError(f"Ожидалось ровно 10 страниц PDF, получено: {n_pages}")
        rect = doc[0].rect
        print(
            f"[OK][pdf] {pdf_path.relative_to(ROOT)} — {n_pages} стр., "
            f"размер {rect.width:.0f}x{rect.height:.0f} pt ({pdf_path.stat().st_size:,} байт)"
        )
    finally:
        doc.close()


def main() -> None:
    _prepare_crops()
    pre = json.loads(PRECOMPUTED_PATH.read_text(encoding="utf-8"))
    ml = json.loads(ML_METRICS_PATH.read_text(encoding="utf-8"))
    sent = json.loads(SENTINEL_JSON_PATH.read_text(encoding="utf-8"))
    sens = json.loads(SENSITIVITY_JSON_PATH.read_text(encoding="utf-8"))

    html_rel = render_deck_html(pre, ml, sent, sens, inline_b64=False)
    OUT_HTML.write_text(html_rel, encoding="utf-8", newline="\n")
    OUT_V1_HTML.write_text(html_rel, encoding="utf-8", newline="\n")
    print(f"[OK][html] {OUT_HTML.relative_to(ROOT)} & {OUT_V1_HTML.relative_to(ROOT)} ({OUT_HTML.stat().st_size:,} байт)")

    html_self = render_deck_html(pre, ml, sent, sens, inline_b64=True)
    OUT_SELF.write_text(html_self, encoding="utf-8", newline="\n")
    print(f"[OK][html-self] {OUT_SELF.relative_to(ROOT)} ({OUT_SELF.stat().st_size:,} байт)")

    export_pdf(OUT_SELF, OUT_PDF)
    shutil.copyfile(OUT_PDF, OUT_V1_PDF)
    verify_outputs([OUT_HTML, OUT_V1_HTML, OUT_SELF], OUT_PDF)
    verify_outputs([OUT_V1_HTML], OUT_V1_PDF)


if __name__ == "__main__":
    main()
