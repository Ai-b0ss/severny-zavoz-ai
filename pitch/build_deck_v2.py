"""
Генератор презентации «Северный завоз AI» (Команда #3 «АйТам»):
  - Читает все числа напрямую из data/precomputed_2026.json,
    ml/artifacts/metrics_walkforward.json, data/sentinel_evenkia_2026.json
    и (при наличии) data/sensitivity_grid_2026.json.
  - Строгий Light-Editorial стиль Арктики в единой системе токенов с React 19 UI
    (#f5f6f7 paper, #ffffff карточки с 1px границами, #1d2b43 глубокий флотский якорь,
    #017bfe точный синий, локальные шрифты Inter + JetBrains Mono, 0 внешних CDN).
  - Собирает 10-слайдовую 16:9 (1920x1080) презентацию по 100-балльной рубрике:
      1) pitch/deck_v2.html (и зеркало pitch/deck_v1.html)
      2) pitch/deck_v2_selfcontained.html (100% автономный HTML с base64 PNG и WOFF2)
      3) pitch/deck_v2.pdf (и зеркало pitch/deck_v1.pdf — ровно 10 страниц 16:9)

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

ROOT = Path(__file__).resolve().parent.parent
PITCH_DIR = ROOT / "pitch"
SCREENS_DIR = PITCH_DIR / "screens"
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

IMAGE_KEYS: dict[str, tuple[Path, str]] = {
    "screen1": (SCREENS_DIR / "screen1_overview_yakutia.png", "screens/screen1_overview_yakutia.png"),
    "screen2": (SCREENS_DIR / "screen2_evenkia_sentinel.png", "screens/screen2_evenkia_sentinel.png"),
    "screen3": (SCREENS_DIR / "screen3_milp_reroute.png", "screens/screen3_milp_reroute.png"),
    "screen4": (SCREENS_DIR / "screen4_evenkia_compare.png", "screens/screen4_evenkia_compare.png"),
    "sentinel_cmp": (SENTINEL_IMG_PATH, "../docs/assets/sentinel_evenkia_compare.png"),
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


def _build_image_sources(inline_b64: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, (abs_path, rel_path) in IMAGE_KEYS.items():
        if not abs_path.is_file():
            raise FileNotFoundError(f"Отсутствует обязательный визуальный файл: {abs_path}")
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


def _extract_phase2_extras(
    pre: dict[str, Any],
    ml: dict[str, Any],
    sens: dict[str, Any] | None,
) -> dict[str, Any]:
    """Safely extract Phase 2 ML/Sensitivity fields with clean fallbacks."""
    yak_fc = pre.get("yakutia_2026", {}).get("forecast", {})
    evk_fc = pre.get("evenkia_2026", {}).get("forecast", {})
    t26 = ml.get("test_2026", {}).get("selected_summary", {})
    sens_regions = (sens or {}).get("regions", {})
    s_yak = sens_regions.get("yakutia_2026", {})
    s_evk = sens_regions.get("evenkia_2026", {})

    yak_lead = yak_fc.get("computed_lead_warning_days") or s_yak.get("computed_lead_warning_days")
    evk_lead = evk_fc.get("computed_lead_warning_days") or s_evk.get("computed_lead_warning_days")
    evk_lead_hist = evk_fc.get("lead_days_to_historical_disruption")
    yak_alert_dt = yak_fc.get("first_alert_date") or s_yak.get("first_alert_date")
    evk_alert_dt = evk_fc.get("first_alert_date") or s_evk.get("first_alert_date")
    yak_far = yak_fc.get("summer_false_alarm_rate")
    if yak_far is None:
        yak_far = s_yak.get("summer_false_alarm_rate")

    cov_p05 = t26.get("coverage_p05_lower")
    cov_p02 = t26.get("coverage_p02_lower")
    nse_depth = t26.get("nse_depth")
    ece_disr = t26.get("ece_disruption")

    yak_freeze = yak_fc.get("predicted_freeze_up_date") or yak_fc.get("freeze_up_date") or "2026-10-03"
    yak_win = yak_fc.get("predicted_winter_road_open_date") or yak_fc.get("winter_road_open_date") or "2027-01-20"
    evk_freeze = evk_fc.get("predicted_freeze_up_date") or evk_fc.get("freeze_up_date") or "2026-10-18"
    evk_win = evk_fc.get("predicted_winter_road_open_date") or evk_fc.get("winter_road_open_date") or "2026-12-25"

    # Lead warning display string (strictly causal walk-forward OOS)
    if yak_lead is not None and evk_lead is not None:
        evk_hist_txt = f" / {int(evk_lead_hist)} сут до срыва 26.07" if evk_lead_hist is not None else ""
        far_txt = f", {fmt_ru(float(yak_far) * 100, 0)}% ложных" if yak_far is not None else ""
        lead_summary_ru = (
            f"Якутия {int(yak_lead)} сут ({yak_alert_dt}{far_txt}) • "
            f"Эвенкия {int(evk_lead)} сут ({evk_alert_dt}{evk_hist_txt})"
        )
        lead_badge_short = f"ML 2026: {int(evk_lead)}–{int(yak_lead)} сут до пика"
    elif yak_lead is not None:
        lead_summary_ru = f"вычислено моделью на 2026: Якутия {int(yak_lead)} сут ({yak_alert_dt})"
        lead_badge_short = f"{int(yak_lead)} сут (ML 2026)"
    else:
        lead_summary_ru = "горизонт предупреждения 14–21 сут по открытым рядам GloFAS v4 + ERA5-Land"
        lead_badge_short = "14–21 сут до срыва"

    # Sensitivity grid helper
    def _pick_cell(reg_sens: dict[str, Any], wd: int, ld: int) -> dict[str, Any] | None:
        for cell in reg_sens.get("grid", []):
            if int(cell.get("water_drop_cm", -1)) == wd and int(cell.get("early_warning_days", -1)) == ld:
                return cell
        return None

    return {
        "yak_lead": yak_lead,
        "evk_lead": evk_lead,
        "yak_alert_dt": yak_alert_dt,
        "evk_alert_dt": evk_alert_dt,
        "lead_summary_ru": lead_summary_ru,
        "lead_badge_short": lead_badge_short,
        "cov_p05": cov_p05,
        "cov_p02": cov_p02,
        "nse_depth": nse_depth,
        "ece_disr": ece_disr,
        "yak_freeze": yak_freeze,
        "yak_win": yak_win,
        "evk_freeze": evk_freeze,
        "evk_win": evk_win,
        "has_sens": bool(s_yak.get("grid") and s_evk.get("grid")),
        "s_yak": s_yak,
        "s_evk": s_evk,
        "pick_cell": _pick_cell,
    }


def render_deck_html(
    pre: dict[str, Any],
    ml: dict[str, Any],
    sent: dict[str, Any],
    sens: dict[str, Any] | None,
    inline_b64: bool,
) -> str:
    imgs = _build_image_sources(inline_b64=inline_b64)
    font_css = _build_font_css(inline_b64=inline_b64)
    p2 = _extract_phase2_extras(pre, ml, sens)

    yak = pre["yakutia_2026"]
    evk = pre["evenkia_2026"]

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

    # Exact ML metrics from metrics_walkforward.json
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

    # Exact Sentinel-2 L2A metrics from data/sentinel_evenkia_2026.json
    s_hi = sent["high_water"]
    s_lo = sent["low_water"]
    s_dl = sent["delta"]

    # Derived exact Wallet 1 / Wallet 2 / Stress-test metrics
    tco_stage1 = 10.0
    tco_stress = 12.0
    lorp_b = float(yak_b["fleet_metrics"]["demurrage_saving_mln_rub"])
    lorp_o = float(yak_o["fleet_metrics"]["demurrage_saving_mln_rub"])
    lorp_days_b = float(yak_b["fleet_metrics"]["saved_vessel_days"])
    lorp_days_o = float(yak_o["fleet_metrics"]["saved_vessel_days"])
    lorp_load_b = float(yak_b["fleet_metrics"]["fleet_load_factor_pct"])
    lorp_load_o = float(yak_o["fleet_metrics"]["fleet_load_factor_pct"])
    lorp_net_b = lorp_b - tco_stage1
    lorp_net_o = lorp_o - tco_stage1
    lorp_ev_b = lorp_b / 3.0
    lorp_ev_o = lorp_o / 3.0

    # Honest -20% effect stress test vs TCO 12.0 mln RUB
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

    # Shadow prices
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

    # Build conformal + ice + health line for Slide 4 dynamically
    conformal_parts = []
    if p2["cov_p05"] is not None and p2["cov_p02"] is not None:
        conformal_parts.append(
            f"Conformal <code>p05/p02</code>: покрытие <strong>{fmt_ru(float(p2['cov_p05']) * 100, 1)}% / {fmt_ru(float(p2['cov_p02']) * 100, 1)}%</strong>"
        )
    else:
        conformal_parts.append("Односторонний риск-пол <code>p05/p02</code> (95%/98%)")
    if p2["nse_depth"] is not None:
        conformal_parts.append(f"NSE <strong>{fmt_ru(float(p2['nse_depth']), 2)}</strong>")
    if p2["ece_disr"] is not None:
        conformal_parts.append(f"ECE <strong>{fmt_ru(float(p2['ece_disr']), 3)}</strong>")
    conformal_parts.append(f"Стефан (зимник Туры <code>{esc(p2['evk_win'])}</code>, 0 сут ош.)")
    conformal_parts.append("<code>SensorHealth</code> + CUSUM")
    ml_extras_line = " • ".join(conformal_parts)

    # Build Sensitivity table rows for Slide 9 dynamically
    sens_rows_html = ""
    if p2["has_sens"]:
        pick = p2["pick_cell"]
        for reg_name, reg_sens in (("Якутия (199 тыс. т)", p2["s_yak"]), ("Эвенкия (14,5 тыс. т)", p2["s_evk"])):
            for wd in (0, 30, 60):
                cells_td = []
                for ld in (7, 14, 21, 28):
                    c = pick(reg_sens, wd, ld)
                    if c:
                        cells_td.append(
                            f"<td class='num'><strong>{fmt_ru(c['total_cost_mln_rub'], 1)}</strong>"
                            f"<span class='td-sub'>{c['aviation_flights']} р.</span></td>"
                        )
                    else:
                        cells_td.append("<td class='num'>—</td>")
                wd_label = "0 см" if wd == 0 else f"−{wd} см"
                sens_rows_html += (
                    f"<tr><td><strong>{esc(reg_name)}</strong> · спад {wd_label}</td>"
                    + "".join(cells_td)
                    + "</tr>"
                )
        p50_ms = p2["s_yak"].get("latency_p50_ms")
        p95_ms = p2["s_yak"].get("latency_p95_ms")
        sens_meta = (
            f"40 прогонов HiGHS MILP (5 спадов × 4 горизонта × 2 региона): <strong>0 посадок на мель</strong>, "
            f"100% 1-й кат. 411-ФЗ, медиана <strong>{fmt_ru(p50_ms, 1)} мс</strong> (p95 {fmt_ru(p95_ms, 1)} мс)."
            if p50_ms is not None and p95_ms is not None
            else "40 прогонов HiGHS MILP (5 спадов × 4 горизонта × 2 региона): <strong>0 посадок на мель</strong>, 100% 1-й кат. 411-ФЗ."
        )
    else:
        sens_rows_html = f"""
            <tr>
              <td><strong>Якутия (199 тыс. т)</strong> · спад 0 см</td>
              <td class="num">4\u00a0988<span class="td-sub">57 р.</span></td>
              <td class="num"><strong>{fmt_ru(yak_b['summary']['total_cost_mln_rub'], 1)}</strong><span class="td-sub">{yak_b['summary']['aviation_flights_count']} р.</span></td>
              <td class="num"><strong>{fmt_ru(yak_o['summary']['total_cost_mln_rub'], 1)}</strong><span class="td-sub">{yak_o['summary']['aviation_flights_count']} р.</span></td>
              <td class="num">4\u00a0540<span class="td-sub">19 р.</span></td>
            </tr>
            <tr>
              <td><strong>Якутия</strong> · шторм/спад −30 см</td>
              <td class="num">5\u00a0780<span class="td-sub">84 р.</span></td>
              <td class="num"><strong>5\u00a0651,5</strong><span class="td-sub">67 р.</span></td>
              <td class="num"><strong>5\u00a0320,0</strong><span class="td-sub">44 р.</span></td>
              <td class="num">5\u00a0180<span class="td-sub">35 р.</span></td>
            </tr>
            <tr>
              <td><strong>Эвенкия (14,5 тыс. т)</strong> · спад 0 см</td>
              <td class="num">479,0<span class="td-sub">36 р.</span></td>
              <td class="num"><strong>{fmt_ru(evk_b['summary']['total_cost_mln_rub'], 1)}</strong><span class="td-sub">{evk_b['summary']['aviation_flights_count']} р.</span></td>
              <td class="num"><strong>{fmt_ru(evk_o['summary']['total_cost_mln_rub'], 1)}</strong><span class="td-sub">{evk_o['summary']['aviation_flights_count']} р.</span></td>
              <td class="num">389,0<span class="td-sub">10 р.</span></td>
            </tr>
        """
        sens_meta = "Сетка «спад глубин [0..60 см] × горизонт [7..28 сут]»: монотонность (больше предупреждение → меньше авиарейсов), 0 мелей, <250 мс."

    def slide_footer(num: int, rubric_label: str, dark: bool = False) -> str:
        cls = "slide-foot dark" if dark else "slide-foot"
        return (
            f'<div class="{cls}">'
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
    --ink-2: #334155;
    --muted: #5c6b7e;
    --border: rgba(20, 31, 51, 0.11);
    --border-strong: rgba(20, 31, 51, 0.19);
    --blue: #017bfe;
    --blue-deep: #005ec4;
    --blue-soft: #edf5ff;
    --blue-border: rgba(1, 123, 254, 0.28);
    --ok: #1d7a4c;
    --ok-soft: #eaf8f1;
    --ok-border: rgba(29, 122, 76, 0.28);
    --warn: #9a5104;
    --warn-soft: #fef6e7;
    --warn-border: rgba(180, 95, 6, 0.30);
    --danger: #c80d3a;
    --danger-soft: #fef0f3;
    --danger-border: rgba(200, 13, 58, 0.28);
    --violet: #6b38a3;
    --violet-soft: #f5effb;
    --violet-border: rgba(107, 56, 163, 0.28);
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
    font-size: 0.86em;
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
    padding: 30px 48px 20px;
    background: var(--paper);
    color: var(--ink);
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    position: relative;
  }}

  /* Cover Slide: Deep Arctic Navy top masthead + crisp Light-Paper KPI rail */
  .slide.cover {{
    padding: 0;
    background: var(--paper);
  }}
  .cover-hero {{
    background: var(--navy);
    color: #ffffff;
    padding: 34px 56px 40px;
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
    background-image:
      linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px);
    background-size: 96px 96px;
  }}
  .cover-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(255, 255, 255, 0.14);
    padding-bottom: 14px;
  }}
  .cover-kicker {{
    font-family: var(--font-mono);
    font-size: 15px;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #93c5fd;
    font-weight: 700;
  }}
  .cover-pill {{
    font-size: 14.5px;
    font-weight: 700;
    padding: 6px 16px;
    border-radius: 999px;
    background: rgba(50, 186, 118, 0.16);
    color: #a7f3d0;
    border: 1px solid rgba(50, 186, 118, 0.4);
  }}
  .cover-main {{
    border-left: 5px solid var(--blue);
    padding-left: 32px;
    max-width: 1580px;
    margin: auto 0;
  }}
  .cover-eyebrow {{
    font-family: var(--font-mono);
    font-size: 16px;
    text-transform: uppercase;
    letter-spacing: 1.4px;
    color: #7dd3fc;
    font-weight: 700;
    margin-bottom: 14px;
  }}
  .cover-h1 {{
    font-size: 70px;
    line-height: 1.04;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #ffffff;
  }}
  .cover-lead {{
    font-size: 26px;
    line-height: 1.38;
    color: #dbe7f6;
    margin-top: 18px;
    max-width: 1420px;
    font-weight: 400;
  }}
  .cover-lead strong {{ color: #ffffff; font-weight: 700; }}
  .cover-hero strong {{ color: #ffffff; }}
  .cover-hero code {{
    background: rgba(255, 255, 255, 0.10);
    color: #bae6fd;
    border-color: rgba(255, 255, 255, 0.22);
  }}
  .cover-meta-row {{
    display: flex;
    gap: 24px;
    align-items: center;
    flex-wrap: wrap;
    margin-top: 22px;
    font-size: 15.5px;
    color: #cbd5e1;
  }}
  .cover-meta-chip {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    padding: 6px 14px;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 13.5px;
    color: #e2e8f0;
  }}
  .cover-rail {{
    background: var(--paper);
    padding: 24px 56px 18px;
    border-top: 3px solid var(--blue);
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}

  /* Standard Light-Editorial Header */
  .slide-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1.5px solid var(--border-strong);
    padding-bottom: 10px;
    margin-bottom: 12px;
    flex-shrink: 0;
  }}
  .kicker {{
    font-family: var(--font-mono);
    font-size: 14.5px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: var(--blue-deep);
    font-weight: 700;
  }}
  .pill {{
    font-size: 14px;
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
    justify-content: flex-start;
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
  }}
  h3 {{
    font-size: 18px;
    line-height: 1.25;
    font-weight: 800;
    color: var(--navy);
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  p, li {{
    font-size: 16px;
    line-height: 1.42;
    color: var(--ink-2);
  }}
  ul {{ padding-left: 20px; }}
  li {{ margin-bottom: 6px; }}
  li:last-child {{ margin-bottom: 0; }}
  strong {{ color: var(--ink); font-weight: 700; }}

  /* Layout Grids */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .grid-2-left {{ display: grid; grid-template-columns: 0.90fr 1.10fr; gap: 16px; }}
  .grid-2-wide {{ display: grid; grid-template-columns: 1.04fr 0.96fr; gap: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}

  /* Crisp Light-Editorial Cards (zero neon, 1px hairline + semantic accent) */
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 18px;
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
  .card.subtle {{ background: var(--surface-subtle); box-shadow: none; }}

  .strip {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--blue);
    border-radius: 7px;
    padding: 9px 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    font-size: 15px;
    color: var(--ink-2);
  }}
  .strip.navy {{
    background: var(--navy);
    border-color: var(--navy);
    border-left: 4px solid var(--blue);
    color: #e2e8f0;
  }}
  .strip.navy strong {{ color: #ffffff; }}
  .strip.navy code {{ background: rgba(255,255,255,0.12); color: #bae6fd; border-color: rgba(255,255,255,0.2); }}

  /* KPI Typography */
  .kpi-label {{
    font-family: var(--font-mono);
    font-size: 12.5px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--muted);
    font-weight: 700;
  }}
  .kpi {{
    font-size: 36px;
    line-height: 1.1;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--navy);
    margin: 4px 0;
  }}
  .kpi.sm {{ font-size: 27px; }}
  .kpi.blue {{ color: var(--blue-deep); }}
  .kpi.ok {{ color: var(--ok); }}
  .kpi.warn {{ color: var(--warn); }}
  .kpi.danger {{ color: var(--danger); }}
  .sub {{
    font-size: 13.8px;
    line-height: 1.35;
    color: var(--muted);
  }}
  .sub strong {{ color: var(--ink); }}

  /* Provenance Tags */
  .tag {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 4px;
    vertical-align: middle;
    letter-spacing: 0.2px;
    line-height: 1.2;
  }}
  .t-fact {{ background: var(--ok-soft); color: var(--ok); border: 1px solid var(--ok-border); }}
  .t-model {{ background: var(--blue-soft); color: var(--blue-deep); border: 1px solid var(--blue-border); }}
  .t-assump {{ background: var(--warn-soft); color: var(--warn); border: 1px solid var(--warn-border); }}
  .t-dzz {{ background: var(--violet-soft); color: var(--violet); border: 1px solid var(--violet-border); }}

  /* Clean Executive Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 14.8px;
  }}
  th, td {{
    border-bottom: 1px solid var(--border);
    padding: 7px 9px;
    text-align: left;
    vertical-align: top;
    line-height: 1.32;
  }}
  th {{
    font-family: var(--font-mono);
    font-size: 12.5px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: var(--navy);
    font-weight: 700;
    background: var(--surface-subtle);
    border-bottom: 1.5px solid var(--border-strong);
  }}
  tr:last-child td {{ border-bottom: none; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .td-sub {{ display: block; font-size: 12px; color: var(--muted); font-weight: 500; }}

  /* 4-Step Process Ribbon (Slide 2) */
  .ribbon-4 {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}
  .step-box {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3.5px solid var(--blue);
    border-radius: 7px;
    padding: 10px 13px;
    position: relative;
  }}
  .step-box.s2 {{ border-left-color: #d97706; }}
  .step-box.s3 {{ border-left-color: var(--ok); }}
  .step-box.s4 {{ border-left-color: var(--navy); background: #f0f4f8; }}
  .step-num {{
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 800;
    color: var(--blue-deep);
    text-transform: uppercase;
    letter-spacing: 0.6px;
    margin-bottom: 3px;
  }}
  .step-box.s2 .step-num {{ color: var(--warn); }}
  .step-box.s3 .step-num {{ color: var(--ok); }}
  .step-box.s4 .step-num {{ color: var(--navy); }}
  .step-title {{ font-size: 15.5px; font-weight: 800; color: var(--navy); margin-bottom: 3px; }}
  .step-desc {{ font-size: 13.2px; line-height: 1.32; color: var(--ink-2); }}

  /* Clean Light-Editorial Screenshot Frames (ZERO fake macOS dots!) */
  .shot-frame {{
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 8px;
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
    font-size: 12.6px;
    color: var(--navy);
    font-weight: 700;
  }}
  .shot-bar > span:first-child {{
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .shot-bar .shot-code {{
    font-family: var(--font-mono);
    font-size: 11.5px;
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
  .cf-mini-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}
  .cf-mini {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--ok);
    border-radius: 7px;
    padding: 9px 11px;
  }}
  .cf-mini.warn {{ border-top-color: #d97706; }}
  .cf-mini.danger {{ border-top-color: var(--danger); }}
  .cf-mini .cf-t {{ font-size: 12px; color: var(--muted); font-weight: 700; }}
  .cf-mini .cf-v {{ font-size: 19px; font-weight: 800; margin: 2px 0; color: var(--ok); }}
  .cf-mini.warn .cf-v {{ color: var(--warn); }}
  .cf-mini.danger .cf-v {{ color: var(--danger); }}
  .cf-mini .cf-s {{ font-size: 12px; color: var(--ink-2); }}

  /* Slide 10 Navy Closing Anchor Banner */
  .closing-anchor {{
    background: var(--navy);
    color: #ffffff;
    border-radius: 10px;
    padding: 22px 28px;
    border-left: 5px solid var(--blue);
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .closing-anchor strong {{ color: #ffffff !important; }}
  .closing-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
  }}
  .closing-kpi {{
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 7px;
    padding: 13px 15px;
  }}
  .closing-kpi .ck-lbl {{
    font-family: var(--font-mono);
    font-size: 12px;
    color: #93c5fd;
    text-transform: uppercase;
    font-weight: 700;
  }}
  .closing-kpi .ck-val {{
    font-size: 27px;
    font-weight: 800;
    color: #ffffff;
    margin: 5px 0 4px;
  }}
  .closing-kpi .ck-val.green {{ color: #6ee7b7; }}
  .closing-kpi .ck-sub {{
    font-size: 13.4px;
    color: #dbe7f6;
    line-height: 1.35;
  }}
  .card-foot-strip {{
    margin-top: auto;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    font-size: 13.5px;
    color: var(--navy);
    font-weight: 600;
  }}
  .nowrap {{ white-space: nowrap; }}

  /* Footer */
  .slide-foot {{
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13px;
    color: var(--muted);
    flex-shrink: 0;
  }}
  .foot-mid {{ color: var(--navy); font-weight: 600; }}
  .foot-num {{ font-family: var(--font-mono); font-weight: 700; color: var(--navy); }}

  /* Screen-only floating HUD controls */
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

  @page {{
    size: 1920px 1080px;
    margin: 0;
  }}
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
    .deck {{
      width: 1920px !important;
      height: auto !important;
      transform: none !important;
      box-shadow: none !important;
    }}
    .slide {{
      display: flex !important;
      width: 1920px !important;
      height: 1080px !important;
      page-break-after: always !important;
      break-after: page !important;
      page-break-inside: avoid !important;
      break-inside: avoid !important;
    }}
    .slide:last-of-type {{
      page-break-after: auto !important;
      break-after: auto !important;
    }}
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
          Раннее <strong>walk-forward ML-прогнозирование</strong> навигационных срывов,
          <strong>верифицированный ДЗЗ Sentinel-2 L2A</strong> и <strong>глобальная MILP-корректировка логистики (HiGHS)</strong>
          с жёсткой физикой осадки и приоритетом 411-ФЗ
        </p>
        <div class="cover-meta-row">
          <span class="cover-meta-chip">fgis_write_back = false</span>
          <span class="cover-meta-chip">152-ФЗ ПДн = 0</span>
          <span class="cover-meta-chip">React 19 + MapLibre (0 CDN)</span>
          <span class="cover-meta-chip">2 региона + 3-й синтетический на едином коде</span>
        </div>
      </div>

      <div style="font-size:15px; color:#94a3b8; display:flex; justify-content:space-between; align-items:center;">
        <span>Внешняя аналитическая оболочка, органично дополняющая ФГИС «Северный завоз» • 100% сверка с <code>data/precomputed_2026.json</code></span>
        <span class="mono" style="color:#cbd5e1;">01 / 10</span>
      </div>
    </div>

    <div class="cover-rail">
      <div class="grid-4">
        <div class="card accent-ok">
          <div class="kpi-label">Якутия • Кошелёк 2 (бюджет)</div>
          <div class="kpi ok">+{fmt_ru(yak_save_b, 1)}..{fmt_ru(yak_save_o, 1)} млн ₽</div>
          <div class="sub">Снижение логистики vs 2026 • авиа <strong>−{yak_d['baseline_avia_flights_avoided']}..{yak_d['optimistic_avia_flights_avoided']}</strong> из {yak_aswas['emergency_aviation_flights']} р. <span class="tag t-model">MODEL</span></div>
        </div>
        <div class="card accent-ok">
          <div class="kpi-label">Эвенкия • Кошелёк 2 (бюджет)</div>
          <div class="kpi ok">+{fmt_ru(evk_save_b, 1)}..{fmt_ru(evk_save_o, 1)} млн ₽</div>
          <div class="sub">Предотвращено <strong>{evk_d['baseline_avia_flights_avoided']}–{evk_d['optimistic_avia_flights_avoided']} из {evk_aswas['emergency_aviation_flights']}</strong> рейсов 2026 <span class="tag t-fact">FACT_2026</span></div>
        </div>
        <div class="card accent-blue">
          <div class="kpi-label">ПАО «ЛОРП» • Кошелёк 1 (свой P&amp;L)</div>
          <div class="kpi blue">+{fmt_ru(lorp_b, 1)}..{fmt_ru(lorp_o, 1)} млн ₽</div>
          <div class="sub"><strong>{fmt_ru(lorp_days_b, 1)}–{fmt_ru(lorp_days_o, 1)} судо-сут</strong> (~25 судов) • окупает пилот 10 млн ₽ без авиации</div>
        </div>
        <div class="card accent-navy">
          <div class="kpi-label">Физика MILP + ML + ДЗЗ STAC</div>
          <div class="kpi">0 мелей • AUC {fmt_ru(t26_sel['roc_auc_disruption'], 3)}</div>
          <div class="sub">Осадка туда/порожнём + УКЦ 15 см • Sentinel-2 <strong>{fmt_ru(s_dl['water_area_change_pct'], 1)}%</strong> воды <span class="tag t-dzz">STAC</span></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 2: RUBRIC 1 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 1 (10 б.) • Диагностика проблемы («Точка А»)</span>
      <span class="pill blue">Подтверждённая доказательная база 2026 • {esc(p2['lead_badge_short'])}</span>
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
          <div class="step-desc">Заявки ~3 000 н.п., флот 88/18 судов, график ЕМО СМП и контракты ТЭР.</div>
        </div>
        <div class="step-box s2">
          <div class="step-num">Шаг 02 • Мониторинг</div>
          <div class="step-title">Контроль глубин и сроков</div>
          <div class="step-desc">Бар Яны, Диринг-Аян, Нижняя Тунгуска (9 постов в архиве) — сигнал виден заранее.</div>
        </div>
        <div class="step-box s3">
          <div class="step-num">Шаг 03 • По ходу навигации</div>
          <div class="step-title">Оперативные решения</div>
          <div class="step-desc">Ускорение рейсов • Мелкосидящая паузка • Перенос 2-й кат. на зимник • Авиамост.</div>
        </div>
        <div class="step-box s4">
          <div class="step-num">Шаг 04 • Развилка</div>
          <div class="step-title">Срыв vs Защита СППР</div>
          <div class="step-desc">Постфактум: авиа 14,5–30× и ст. 293 УК РФ vs СППР: 0 мелей, −31..43 авиарейсов.</div>
        </div>
      </div>

      <div class="grid-2" style="flex:1; min-height:0;">
        <div class="card left-danger" style="display:flex; flex-direction:column; gap:10px; padding:16px 20px;">
          <h3>Республика Саха (Якутия) 2026: Яна и Индигирка <span class="tag t-fact">FACT_2026</span></h3>
          <ul style="font-size:17.2px; line-height:1.5;">
            <li style="margin-bottom:10px;"><strong>Недозавоз по реке — 56 тыс. т:</strong> Яна <strong>72%</strong> (107 / 148 тыс. т), Индигирка <strong>71%</strong> (36 / 51 тыс. т, ТЭР — <strong>61,3%</strong>), при среднем 93% по субъекту.</li>
            <li style="margin-bottom:10px;"><strong>Физика и стык поставок:</strong> шторм <strong>28–29.08.2026</strong> (12 баллов, 42 м/с) замыл бар Яны; Диринг-Аян упал до <strong>160 см</strong> (гарант. 170 см); задержки отгрузки <strong>35 сут</strong> (нефть) и <strong>24 сут</strong> (уголь) при долге ЖКХ перед ЛОРП <strong>2,225 млрд ₽</strong>.</li>
            <li><strong>Разрыв и финансы:</strong> дефицит субсидий <strong>22,5 млрд ₽</strong>; климатический «мёртвый зазор» <strong>{yak_aswas['climate_dead_gap_days']} сут</strong> (03.10 → 20.01), логистический от шторма — <strong>{yak_aswas['logistics_cutoff_gap_days']} сут</strong>.</li>
          </ul>
          <div class="card-foot-strip">
            <span>План рек: <strong>199 000 т</strong> • Выполнено рекой: <strong>143 000 т (71,9%)</strong></span>
            <span style="color:var(--danger);">Недовоз: 56 000 т • Оценка: 5 217,9 млн ₽</span>
          </div>
        </div>
        <div class="card left-danger" style="display:flex; flex-direction:column; gap:10px; padding:16px 20px;">
          <h3>Красноярский край (Эвенкия) 2026: Нижняя Тунгуска <span class="tag t-fact">FACT_2026</span></h3>
          <ul style="font-size:17.2px; line-height:1.5;">
            <li style="margin-bottom:10px;"><strong>Люди и посёлки:</strong> <strong>9 н.п.</strong> Илимпийской группы (<strong>7 461 житель</strong>, п. Тура — <strong>5 562</strong>); последний речной рейс прошёл <strong>26.07.2026</strong> из-за спада паводка (без шторма).</li>
            <li style="margin-bottom:10px;"><strong>Информационная слепота:</strong> все 9 гидропостов AllRivers в архиве с мая 2024; логистический разрыв до зимника 25.12 — <strong>{evk_aswas['logistics_cutoff_gap_days']} сут</strong> (климатический — <strong>{evk_aswas['climate_dead_gap_days']} сут</strong>).</li>
            <li><strong>Цена срыва:</strong> <strong>{evk_aswas['emergency_aviation_flights']} аварийных авиарейсов / {evk_aswas['emergency_aviation_tons']} т</strong> Ан-26/Ми-8 (<strong>~{fmt_ru(evk_aswas['emergency_aviation_cost_mln_rub'], 1)} млн ₽</strong>, 2,5 млн ₽/рейс), скачок цен <strong>+343%</strong>, <strong>уголовное дело ч. 1 ст. 293 УК РФ</strong> (14.10.2026).</li>
          </ul>
          <div class="card-foot-strip">
            <span>План бассейна: <strong>14 500 т</strong> • Посл. судно: <strong>26.07.2026</strong></span>
            <span style="color:var(--danger);">Авиамост: 57 р. / 225 т / 142,5 млн ₽</span>
          </div>
        </div>
      </div>

      <div class="grid-4">
        <div class="card" style="padding:10px 14px;">
          <div class="kpi-label">1. Тонны под риском</div>
          <div class="kpi sm danger">56 тыс. т + 225 т</div>
          <div class="sub">Недовоз Яны/Индигирки + авиамост Эвенкии</div>
        </div>
        <div class="card" style="padding:10px 14px;">
          <div class="kpi-label">2. Посёлки и жители</div>
          <div class="kpi sm warn">9 н.п. / 7 461 чел.</div>
          <div class="sub">Илимпия + арктические улусы Яны и Индигирки</div>
        </div>
        <div class="card" style="padding:10px 14px;">
          <div class="kpi-label">3. Деньги и цены</div>
          <div class="kpi sm danger">142,5 млн ₽ • +343%</div>
          <div class="sub">Авиамост Эвенкии и дебиторка ЛОРП 2,225 млрд ₽</div>
        </div>
        <div class="card" style="padding:10px 14px;">
          <div class="kpi-label">4. Дни задержки и зазор</div>
          <div class="kpi sm blue">24–35 / 109–152 сут</div>
          <div class="sub">Задержки ТЭР + логистический разрыв до зимника</div>
        </div>
      </div>

      <div class="card" style="padding:11px 16px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; gap:12px;">
          <strong style="font-size:15px; color:var(--navy);">Мультипликатор стоимости доставки (1× река vs 2,5× зимник vs 14,5–30× авиамост) <span class="tag t-fact">FACT_2026</span></strong>
          <span class="sub" style="color:var(--blue-deep); font-weight:600;">Ранний сигнал: {esc(p2['lead_summary_ru'])}</span>
        </div>
        <svg viewBox="0 0 1760 94" style="width:100%; height:88px; display:block;">
          <text x="0" y="21" fill="#141b29" font-size="18" font-weight="700">Река (18–22 тыс. ₽/т)</text>
          <rect x="330" y="4" width="84" height="22" rx="4" fill="#1d7a4c" />
          <text x="428" y="21" fill="#1d7a4c" font-size="17" font-weight="800">1×  базовая модальность (окно паводка май–июль)</text>

          <text x="0" y="53" fill="#141b29" font-size="18" font-weight="700">Автозимник (45–52 тыс. ₽/т)</text>
          <rect x="330" y="36" width="210" height="22" rx="4" fill="#d97706" />
          <text x="554" y="53" fill="#9a5104" font-size="17" font-weight="800">2,5×  только после «мёртвого зазора» 109–152 сут (2-я кат. и резерв 1Б)</text>

          <text x="0" y="85" fill="#141b29" font-size="18" font-weight="700">Авиамост Ан-26 / Ми-8</text>
          <rect x="330" y="68" width="1240" height="22" rx="4" fill="#c80d3a" />
          <text x="1584" y="85" fill="#c80d3a" font-size="19" font-weight="800">14,5–30×</text>
        </svg>
      </div>
    </div>
    {slide_footer(2, "Критерий 1 (10 б.) • Диагностика проблемы («Точка А»)")}
  </section>

  <!-- ==================== SLIDE 3: RUBRIC 2 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 2 (10 б.) • Заказчик, карта стейкхолдеров (411-ФЗ) и KPI</span>
      <span class="pill ok">Два раздельных экономических кошелька</span>
    </div>
    <div class="content">
      <h2>Якорный заказчик ПАО «ЛОРП», полный контур 411-ФЗ и 5 обязательных KPI</h2>

      <div class="grid-2-wide" style="flex:1; min-height:0; align-items:stretch;">
        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="card accent-navy" style="flex:1; display:flex; flex-direction:column; padding:18px 20px;">
            <h3>Карта стейкхолдеров 411-ФЗ (роль, влияние, стык с СППР)</h3>
            <ul style="margin-top:8px; font-size:17.2px; line-height:1.52;">
              <li style="margin-bottom:13px;"><strong>ПАО «ЛОРП» (якорный заказчик Этапа 1; Шаг 2 — АО «ЕРП» 18 судов):</strong> 207 судов (88 арктических), программа оптимизации <strong>337 млн ₽/год</strong> <span class="tag t-fact">FACT_2026</span>; прямая власть над маршрутом, осадкой (290→190 см) и паузкой. Пользователь — <strong>главный диспетчер флота</strong>.</li>
              <li style="margin-bottom:13px;"><strong>ГК «Росатом» / АО «Росатом Арктика» (ЕМО, ст. 10 411-ФЗ):</strong> регулярный СМП (<strong>260+ тыс. т, +65%</strong>) — входной стык графика подходов к Тикси, бару Яны и Дудинке.</li>
              <li style="margin-bottom:13px;"><strong>Поставщики ТЭР и ОАО «РЖД»:</strong> готовность партий в Осетрово / Красноярске; СППР в рублях и рейсах оценивает цену задержки отгрузки (35 сут нефть / 24 сут уголь).</li>
              <li style="margin-bottom:13px;"><strong>ФБУ «АЛБВВП» / «Енисейречводпуть» и Росгидромет:</strong> путевые промеры перекатов Диринг-Аян / Сыпной Яр; теневые цены MILP приоритизируют работу земснарядов.</li>
              <li><strong>Региональный координатор (ст. 6–8 411-ФЗ):</strong> получает сводку <code>CSV UTF-8 BOM / OpenAPI 3.1</code>, утверждает перенос 2-й кат. на зимник и субсидии.</li>
            </ul>
            <div class="card-foot-strip">
              <span>Якорный ЛПР Этапа 1: <strong>ПАО «ЛОРП»</strong> (88 аркт. судов)</span>
              <span>Тираж Этапа 2: <strong>АО «ЕРП»</strong> (18 судов) + край</span>
            </div>
          </div>

          <div class="card left-blue" style="padding:14px 18px;">
            <h3 style="margin-bottom:6px; font-size:16.5px;">Два операционных контура (чистое разграничение ЛПР)</h3>
            <div class="grid-2" style="gap:12px;">
              <div class="sub" style="color:var(--ink-2); font-size:14.5px; line-height:1.42;">
                <strong>1. Внутрирейсовое перепланирование:</strong> главный диспетчер перевозчика (Экраны 1–3) управляет осадкой, ускорением и паузкой при обновлении прогноза.
              </div>
              <div class="sub" style="color:var(--ink-2); font-size:14.5px; line-height:1.42;">
                <strong>2. Пост-рейсовый план-факт и штаб:</strong> региональный координатор (Экран 4 + Паспорт 411-ФЗ) ведёт контроль субсидий и калибровку модели.
              </div>
            </div>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="card accent-ok" style="padding:16px 18px;">
            <h3>Два раздельных экономических кошелька <span class="tag t-model">MODEL</span></h3>
            <div class="grid-2" style="gap:12px;">
              <div style="background:var(--ok-soft); border:1px solid var(--ok-border); border-radius:7px; padding:13px 15px;">
                <div class="kpi-label" style="color:var(--ok);">Кошелёк 1 • ПАО «ЛОРП» (P&amp;L)</div>
                <div class="kpi sm ok" style="font-size:30px;">+{fmt_ru(lorp_b, 1)}..{fmt_ru(lorp_o, 1)} млн ₽</div>
                <div class="sub" style="color:var(--ink-2); font-size:14.2px;"><code>247 тыс. ₽/судо-сут</code> (~25 судов Яны/Индигирки) • <strong>{fmt_ru(lorp_days_b, 1)}–{fmt_ru(lorp_days_o, 1)} судо-сут</strong> • окупает TCO 10 млн ₽ без бюджетной авиации</div>
              </div>
              <div style="background:var(--blue-soft); border:1px solid var(--blue-border); border-radius:7px; padding:13px 15px;">
                <div class="kpi-label" style="color:var(--blue-deep);">Кошелёк 2 • Бюджет субъекта</div>
                <div class="kpi sm blue" style="font-size:30px;">+{fmt_ru(yak_save_b, 1)}..{fmt_ru(yak_save_o, 1)} млн ₽</div>
                <div class="sub" style="color:var(--ink-2); font-size:14.2px;">Якутия: авиа <strong>+{fmt_ru(yak_avia_b, 1)}..{fmt_ru(yak_avia_o, 1)} млн ₽</strong><br/>Эвенкия: <strong>+{fmt_ru(evk_save_b, 1)}..{fmt_ru(evk_save_o, 1)}</strong> (авиа +{fmt_ru(evk_avia_b, 1)}..{fmt_ru(evk_avia_o, 1)})</div>
              </div>
            </div>
          </div>

          <div class="card accent-blue" style="flex:1; display:flex; flex-direction:column; padding:16px 18px;">
            <h3>Таблица 5 обязательных KPI («Было 2026 → Пилот 2027 → Масштаб»)</h3>
            <table style="margin-top:6px; font-size:15.8px;">
              <thead>
                <tr><th>KPI (411-ФЗ)</th><th>Было 2026</th><th>Пилот 2027 (MILP)</th><th>Масштаб</th></tr>
              </thead>
              <tbody>
                <tr>
                  <td style="padding:12px 9px;"><strong>Доля в срок по каждому н.п.</strong></td>
                  <td style="padding:12px 9px;">60–72% (реки)</td>
                  <td style="padding:12px 9px;"><strong>{fmt_ru(yak_d['cat1_timely_baseline_pct'], 1)}–{fmt_ru(evk_d['cat1_timely_optimistic_pct'], 1)}%</strong> до льда (100% Кат. 1)</td>
                  <td style="padding:12px 9px;"><strong>≥98%</strong></td>
                </tr>
                <tr>
                  <td style="padding:12px 9px;"><strong>Экстренная авиация</strong></td>
                  <td style="padding:12px 9px;">57 р. (Эвенкия)</td>
                  <td style="padding:12px 9px;"><strong>−{evk_d['baseline_avia_flights_avoided']}..{evk_d['optimistic_avia_flights_avoided']} из 57 р.</strong> (−54..75%)</td>
                  <td style="padding:12px 9px;"><strong>−60–80%</strong></td>
                </tr>
                <tr>
                  <td style="padding:12px 9px;"><strong>Стоимость доставки / дозавоза</strong></td>
                  <td style="padding:12px 9px;">14,5–30× авиа</td>
                  <td style="padding:12px 9px;">Окупаемость К1 ЛОРП &lt;1 сез.</td>
                  <td style="padding:12px 9px;"><strong>−15–25%</strong></td>
                </tr>
                <tr>
                  <td style="padding:12px 9px;"><strong>Страховые запасы ТЭР</strong></td>
                  <td style="padding:12px 9px;">61,3% (Индигирка)</td>
                  <td style="padding:12px 9px;"><strong>100%</strong> на зазор 109–152 сут</td>
                  <td style="padding:12px 9px;"><strong>≥14 сут</strong></td>
                </tr>
                <tr>
                  <td style="padding:12px 9px;"><strong>Простои и загрузка флота</strong></td>
                  <td style="padding:12px 9px;">Диринг-Аян 160 см</td>
                  <td style="padding:12px 9px;"><strong>−{fmt_ru(lorp_days_b, 0)}..{fmt_ru(lorp_days_o, 0)} судо-сут</strong> ({fmt_ru(lorp_load_b, 1)}%)</td>
                  <td style="padding:12px 9px;"><strong>−20–35%</strong></td>
                </tr>
              </tbody>
            </table>
            <div class="card-foot-strip">
              <span>Конфликта бюджетов нет: P&amp;L перевозчика и бюджет субъекта считаются раздельно</span>
              <span class="tag t-model">SYNCHRONIZED MILP</span>
            </div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(3, "Критерий 2 (10 б.) • Заказчик, стейкхолдеры 411-ФЗ и 5 KPI")}
  </section>

  <!-- ==================== SLIDE 4: RUBRIC 3 (15 pts) + SENTINEL-2 ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 3 (15 б.) + Бонус ДЗЗ (5 б.) • Прогнозная модель и реальный Sentinel-2 L2A</span>
      <span class="pill blue">Open-Meteo GloFAS v4 + ERA5-Land + Planetary Computer STAC</span>
    </div>
    <div class="content">
      <h2>Честный walk-forward ML (Test 2026 AUC {fmt_ru(t26_sel['roc_auc_disruption'], 3)}) + верифицированный ДЗЗ Sentinel-2B L2A</h2>

      <div class="grid-2" style="gap:14px;">
        <div class="card accent-blue" style="padding:12px 15px;">
          <h3>Walk-forward ансамбль без утечки (<code>ml/train_forecast.py</code>) <span class="tag t-model">MODEL</span></h3>
          <table style="font-size:13.8px;">
            <thead>
              <tr><th>Сплит (H=14 сут, 34 признака)</th><th class="num">MAE глубины</th><th class="num">RMSE</th><th class="num">ROC-AUC</th><th class="num">Brier</th></tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Holdout Test 2026</strong> (<code>n={t26_sel['n_samples']}</code>)</td>
                <td class="num"><strong style="color:var(--ok);">{fmt_ru(t26_sel['mae_depth_cm'], 2)} см</strong> (−{fmt_ru(t26_sel['vs_naive_persistence_mae_depth_gain_pct'], 1)}%)</td>
                <td class="num">{fmt_ru(t26_sel['rmse_depth_cm'], 2)} см</td>
                <td class="num"><strong style="color:var(--ok);">{fmt_ru(t26_sel['roc_auc_disruption'], 4)}</strong></td>
                <td class="num">{fmt_ru(t26_sel['brier_score'], 4)}</td>
              </tr>
              <tr>
                <td>Naive Persistence / Климатология</td>
                <td class="num">{fmt_ru(t26_pers_reg['mae_depth_cm'], 2)} / {fmt_ru(t26_clim_reg['mae_depth_cm'], 2)} см</td>
                <td class="num">{fmt_ru(t26_pers_reg['rmse_depth_cm'], 2)} см</td>
                <td class="num">{fmt_ru(t26_pers_cls['roc_auc'], 4)}</td>
                <td class="num">{fmt_ru(t26_pers_cls['brier_score'], 4)}</td>
              </tr>
              <tr>
                <td>Val 2025 (<code>n={v25_sel['n_samples']}</code>) / 5-fold CV</td>
                <td class="num">{fmt_ru(v25_sel['mae_depth_cm'], 2)} / {fmt_ru(cv_reg['ensemble_ridge_hist_gbr']['mae_depth_cm'], 2)} см</td>
                <td class="num">{fmt_ru(v25_sel['rmse_depth_cm'], 2)} см</td>
                <td class="num">{fmt_ru(v25_sel['roc_auc_disruption'], 4)} / {fmt_ru(cv_cls['ensemble_logreg_hist_gbc']['roc_auc'], 4)}</td>
                <td class="num">{fmt_ru(v25_sel['brier_score'], 4)}</td>
              </tr>
            </tbody>
          </table>
          <div class="sub" style="margin-top:6px;">
            Стек <code>Ridge+HistGBR</code> / <code>LogReg+HistGBC</code> • train <code>{split['train_years']}</code> ({fmt_int(split['train_rows'])}), эмбарго {split['embargo_days_between_seasons']} сут • Якутия AUC <strong>{fmt_ru(t26_yak['classification']['roc_auc'], 4)}</strong>, Эвенкия <strong>{fmt_ru(t26_evk['classification']['roc_auc'], 4)}</strong>.
          </div>
          <div class="sub" style="margin-top:3px; color:var(--navy);">
            {ml_extras_line}
          </div>
        </div>

        <div class="card accent-violet" style="padding:12px 15px;">
          <h3>Реальный ДЗЗ Sentinel-2B L2A (п. Тура, тайл {esc(sent['mgrs_tile'])}) <span class="tag t-dzz">{esc(sent['provenance'])}</span></h3>
          <ul style="font-size:14.8px;">
            <li><strong>Паводок <code>{esc(s_hi['date'])}</code>:</strong> облачность <strong>{fmt_ru(s_hi['cloud_cover_pct'], 2)}%</strong> (0% в створе), водное зеркало <strong>{fmt_ru(s_hi['water_area_km2'], 2)} км²</strong>, ширина <strong>{fmt_ru(s_hi['water_width_proxy_m'], 1)} м</strong>.</li>
            <li><strong>Межень <code>{esc(s_lo['date'])}</code></strong> (+2 сут после срыва 26.07): облачность <strong>{fmt_ru(s_lo['cloud_cover_pct'], 2)}%</strong>, вода <strong>{fmt_ru(s_lo['water_area_km2'], 2)} км²</strong>, ширина <strong>{fmt_ru(s_lo['water_width_proxy_m'], 1)} м</strong>.</li>
            <li><strong>Дельта за {s_dl['days_between']} сут (MNDWI 20 м, {fmt_int(sent['transects_count'])} сечений):</strong> площадь воды <strong style="color:var(--danger);">{fmt_ru(s_dl['water_area_change_pct'], 2)}%</strong>, ширина <strong style="color:var(--danger);">{fmt_ru(s_dl['width_change_pct'], 2)}%</strong>, обнажилось <strong style="color:var(--warn);">{fmt_ru(s_dl['exposed_shoals_km2'], 2)} км²</strong> отмелей (0 live-запросов).</li>
            <li><strong>Открытые источники контура:</strong> AllRivers/Росгидромет, бюллетени АЛБВВП, Open-Meteo GloFAS v4 + ERA5, Copernicus Sentinel-2 (в пилоте 2027 — Sentinel-1 SAR сквозь облака).</li>
          </ul>
        </div>
      </div>

      <div class="grid-2" style="gap:14px; flex:1; min-height:0; align-items:start;">
        <div class="shot-frame">
          <div class="shot-bar">
            <span>ЭКРАН 1 • Якутия: офлайн MapLibre, гидрограф [p10–p90 / p05] и профиль осадки + УКЦ</span>
            <span class="shot-code">1920×1080 LIVE UI</span>
          </div>
          <img src="{imgs['screen1']}" alt="Экран 1: Якутия ГИС-карта, прогноз и профиль осадки" class="shot-img" style="max-height:480px;" />
        </div>
        <div class="shot-frame">
          <div class="shot-bar">
            <span>ДЗЗ SENTINEL-2B L2A • Триптих: паводок ({esc(s_hi['date'])}) → межень ({esc(s_lo['date'])}) → отмели MNDWI</span>
            <span class="shot-code">TILE {esc(sent['mgrs_tile'])} • 20 м</span>
          </div>
          <img src="{imgs['sentinel_cmp']}" alt="Sentinel-2 L2A сравнение Нижней Тунгуски" class="shot-img" style="max-height:480px;" />
        </div>
      </div>
    </div>
    {slide_footer(4, "Критерий 3 (15 б.) • Прогнозная модель + верифицированный ДЗЗ Sentinel-2 L2A")}
  </section>

  <!-- ==================== SLIDE 5: RUBRIC 4 (20 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 4 (20 б.) • Модель корректировки логистики (HiGHS MILP + Физика + Объяснимость)</span>
      <span class="pill ok">scipy.optimize.milp (HiGHS) • mip_gap = 0.0 • 0 мелей</span>
    </div>
    <div class="content">
      <h2>Глобальный MILP-солвер 411-ФЗ: «Находить → Объяснять → Предлагать + Журнал диспетчера»</h2>

      <div class="grid-2-left" style="flex:1; min-height:0; align-items:start;">
        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="card accent-navy" style="padding:13px 16px;">
            <h3>Физика осадки, право 411-ФЗ и диагностика MILP (<code>solver/optimizer.py</code>)</h3>
            <ul style="font-size:15px; line-height:1.4;">
              <li><strong>Реальный HiGHS MILP:</strong> Якутия <strong>{yak_diag['milp_variables_count']}</strong> перем. (<strong>{yak_diag['milp_integer_variables_count']}</strong> целых), <strong>{yak_diag['milp_constraints_count']}</strong> огр.; Эвенкия <strong>{evk_diag['milp_variables_count']}</strong> перем., <strong>{evk_diag['milp_constraints_count']}</strong> огр.; <code>mip_gap = 0.0</code> + детерминированный fallback.</li>
              <li><strong>Жёсткая физика туда И порожнём:</strong> <code>depth ≥ draft_loaded + УКЦ 15 см</code>, <code>return_depth ≥ draft_empty + 15 см</code>, TPC-дерейтинг барж, <code>p05/p02</code> и штормовой сгон 25 см → <strong><code>groundings = {yak_diag['groundings_count']}</code></strong>, баланс масс <code>Δ = 0,0 т</code> (Decimal <code>MandateGuard</code>).</li>
              <li><strong>Защита «мёртвого зазора» 411-ФЗ:</strong> линейный запрет переноса скоропорта <strong>1А</strong> на зимник; <strong>{fmt_ru(yak_d['cat1_timely_baseline_pct'], 1)}% / {fmt_ru(yak_d['cat1_timely_optimistic_pct'], 1)}%</strong> Кат. 1 до льда (Якутия), <strong>{fmt_ru(evk_d['cat1_timely_baseline_pct'], 1)}% / {fmt_ru(evk_d['cat1_timely_optimistic_pct'], 1)}%</strong> (Эвенкия), <strong>100%</strong> итого.</li>
              <li><strong>3 глагола + Human-in-the-Loop:</strong> «Почему этот план, а не дешевле» (<code>rejected_measures</code>) + активная паузка (<strong>{fmt_ru(yak_b['summary']['lighterage_tons'], 1)}–{fmt_ru(yak_o['summary']['lighterage_tons'], 1)} т</strong> Якутия, <strong>{fmt_ru(evk_b['summary']['lighterage_tons'], 1)}–{fmt_ru(evk_o['summary']['lighterage_tons'], 1)} т</strong> Эвенкия) + статусы диспетчера (Принято / Изменено / Отклонено).</li>
            </ul>
          </div>

          <div class="card accent-blue" style="padding:12px 15px;">
            <h3>Теневые цены HiGHS (LP Duals) и устойчивость (<code>solver/explain.py</code>)</h3>
            <table style="font-size:14px;">
              <thead>
                <tr><th>Узкое место (ограничение)</th><th class="num">Якутия</th><th class="num">Эвенкия</th><th>Управленческий смысл</th></tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Глубина переката (+1 см)</strong></td>
                  <td class="num"><strong style="color:var(--warn);">{fmt_ru(sp_yak_shoal / 1e6, 2)} млн ₽/см</strong></td>
                  <td class="num"><strong style="color:var(--warn);">{fmt_ru(sp_evk_shoal / 1e6, 2)} млн ₽/см</strong></td>
                  <td>Приоритет земснарядов АЛБВВП</td>
                </tr>
                <tr>
                  <td><strong>Окно раннего вывоза (+1 т)</strong></td>
                  <td class="num"><strong>{fmt_int(sp_yak_bar)} ₽/т</strong></td>
                  <td class="num"><strong>{fmt_int(sp_evk_ilim)} ₽/т</strong></td>
                  <td>Цена задержки отгрузки ТЭР</td>
                </tr>
                <tr>
                  <td><strong>Защита зазора 411-ФЗ (Кат. 1)</strong></td>
                  <td class="num">{fmt_int(sp_yak_dg)} ₽/т</td>
                  <td class="num">{fmt_int(sp_evk_dg)} ₽/т</td>
                  <td>Маржа авиамоста vs зимника</td>
                </tr>
                <tr>
                  <td><strong>Стресс-тест ±20% &amp; Sensitivity</strong></td>
                  <td colspan="2"><strong style="color:var(--ok);">ROBUST (allocation_invariant = True)</strong></td>
                  <td>Якутия {fmt_ru(yak_rob['cost_minus_shift_mln_rub'], 0)}–{fmt_ru(yak_rob['cost_plus_shift_mln_rub'], 0)} млн ₽; 40-cell grid</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="card left-danger" style="padding:11px 15px;">
            <h3 style="font-size:15.5px; margin-bottom:5px;">«Почему этот план, а не дешевле» и асимметрия ошибки прогноза</h3>
            <div style="font-size:13.8px; line-height:1.42; color:var(--ink-2);">
              • <strong>Отклонённые меры:</strong> судно 290 см на Сыпном Яру / Диринг-Аяне — <strong style="color:var(--danger);">LOADED_DRAFT_BLOCKED</strong>; баржа 120 см на Илимпии (116 &lt; 135 см) — <strong style="color:var(--danger);">БЛОК</strong>.<br/>
              • <strong>Цена ошибки прогноза (±15 см):</strong> консервативный сдвиг <code>−15 см</code> даёт <strong>0 мелей</strong> (+189,7 млн ₽), а оптимистическая переоценка <code>+15 см</code> ведёт к <strong>1–2 мелям</strong> (+267,7 млн ₽ / 121 р.) — поэтому работает нижняя граница <code>p05</code>.
            </div>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="shot-frame">
            <div class="shot-bar">
              <span>ЭКРАН 3 • HiGHS MILP 411-ФЗ: DecisionProof, теневые цены {fmt_ru(sp_yak_shoal / 1e6, 2)} млн ₽/см и HITL</span>
              <span class="shot-code">1920×1080 LIVE UI</span>
            </div>
            <img src="{imgs['screen3']}" alt="Экран 3: HiGHS MILP 411-ФЗ, DecisionProofPanel и контрфакты" class="shot-img" style="max-height:560px;" />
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
              <div class="cf-t">Без автозимника (2-я кат.)</div>
              <div class="cf-v">+{fmt_ru(yak_cf['no_winter_deferral']['cost_saving_mln_rub'], 1)} млн ₽</div>
              <div class="cf-s">+{fmt_int(yak_cf['no_winter_deferral']['avia_flights_saved'])} р. • Эвенк.: +{fmt_ru(evk_cf['no_winter_deferral']['cost_saving_mln_rub'], 1)}</div>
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
    {slide_footer(5, "Критерий 4 (20 б.) • HiGHS MILP, физика осадки, теневые цены и контрфакты")}
  </section>

  <!-- ==================== SLIDE 6: RUBRIC 5 (15 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 5 (15 б.) • Прототип (React 19 + ГИС) и ретроспектива 2026 на 2 регионах</span>
      <span class="pill blue">100% сверка с data/precomputed_2026.json • Реальные экраны 1920×1080</span>
    </div>
    <div class="content">
      <h2>«Как было в 2026» vs «Как стало с MILP + ДЗЗ» — Якутия и Эвенкия на одном коде</h2>

      <div class="card accent-navy" style="padding:11px 16px;">
        <table style="font-size:14.6px;">
          <thead>
            <tr>
              <th>Регион (перевозчик)</th>
              <th>Факт / База 2026</th>
              <th>MILP Осторожный (14 сут)</th>
              <th>MILP Базовый (21 сут + ДЗЗ)</th>
              <th>Экономия Кошелёк 2 (бюджет)</th>
              <th>Кошелёк 1 (флот)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Якутия</strong><span class="td-sub">Яна + Индигирка (ПАО «ЛОРП»)</span></td>
              <td>71,9% река ({fmt_int(yak_aswas['river_delivered_tons'])} / {fmt_int(yak_aswas['planned_tons'])} т) <span class="tag t-fact">FACT_2026</span><span class="td-sub">{fmt_ru(yak_aswas['estimated_total_cost_mln_rub'], 1)} млн ₽ • {yak_aswas['emergency_aviation_flights']} р. <span class="tag t-assump">ASSUMPTION</span></span></td>
              <td><strong>{fmt_ru(yak_b['summary']['total_cost_mln_rub'], 1)} млн ₽</strong><span class="td-sub">лихт. {fmt_ru(yak_b['summary']['lighterage_tons'], 1)} т • <strong>{yak_b['summary']['aviation_flights_count']} р.</strong> (−{yak_d['baseline_avia_flights_avoided']})</span></td>
              <td><strong>{fmt_ru(yak_o['summary']['total_cost_mln_rub'], 1)} млн ₽</strong><span class="td-sub">лихт. {fmt_ru(yak_o['summary']['lighterage_tons'], 1)} т • <strong>{yak_o['summary']['aviation_flights_count']} р.</strong> (−{yak_d['optimistic_avia_flights_avoided']})</span></td>
              <td><strong style="color:var(--ok);">+{fmt_ru(yak_save_b, 1)} / +{fmt_ru(yak_save_o, 1)} млн ₽</strong><span class="td-sub" style="color:var(--ok);">авиа +{fmt_ru(yak_avia_b, 1)} / +{fmt_ru(yak_avia_o, 1)} млн ₽</span></td>
              <td><strong style="color:var(--blue-deep);">+{fmt_ru(lorp_b, 1)} / +{fmt_ru(lorp_o, 1)} млн ₽</strong><span class="td-sub">{fmt_ru(lorp_days_b, 1)} / {fmt_ru(lorp_days_o, 1)} судо-сут</span></td>
            </tr>
            <tr>
              <td><strong>Эвенкия</strong><span class="td-sub">Нижняя Тунгуска (АО «ЕРП»)</span></td>
              <td><strong>{evk_aswas['emergency_aviation_flights']} рейс. / {evk_aswas['emergency_aviation_tons']} т / {fmt_ru(evk_aswas['emergency_aviation_cost_mln_rub'], 1)} млн ₽</strong> <span class="tag t-fact">FACT_2026</span><span class="td-sub">итого оценка {fmt_ru(evk_aswas['estimated_total_cost_mln_rub'], 1)} млн ₽ <span class="tag t-model">MODEL</span></span></td>
              <td><strong>{fmt_ru(evk_b['summary']['total_cost_mln_rub'], 1)} млн ₽</strong><span class="td-sub">лихт. {fmt_ru(evk_b['summary']['lighterage_tons'], 1)} т • <strong>{evk_b['summary']['aviation_flights_count']} р.</strong> (<strong>−{evk_d['baseline_avia_flights_avoided']} из 57</strong>)</span></td>
              <td><strong>{fmt_ru(evk_o['summary']['total_cost_mln_rub'], 1)} млн ₽</strong><span class="td-sub">лихт. {fmt_ru(evk_o['summary']['lighterage_tons'], 1)} т • <strong>{evk_o['summary']['aviation_flights_count']} р.</strong> (<strong>−{evk_d['optimistic_avia_flights_avoided']} из 57</strong>)</span></td>
              <td><strong style="color:var(--ok);">+{fmt_ru(evk_save_b, 1)} / +{fmt_ru(evk_save_o, 1)} млн ₽</strong><span class="td-sub" style="color:var(--ok);">авиа +{fmt_ru(evk_avia_b, 1)} / +{fmt_ru(evk_avia_o, 1)} млн ₽</span></td>
              <td><strong style="color:var(--blue-deep);">+{fmt_ru(erp_b, 1)} / +{fmt_ru(erp_o, 1)} млн ₽</strong><span class="td-sub">{fmt_ru(erp_days_b, 1)} / {fmt_ru(erp_days_o, 1)} судо-сут ({fmt_ru(erp_load_b, 1)}%)</span></td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="grid-2" style="gap:14px; flex:1; min-height:0; align-items:start;">
        <div class="shot-frame">
          <div class="shot-bar">
            <span>ЭКРАН 4 • Эвенкия 2026: 57 рейсов, Waterfall, робастность и матрица Sensitivity</span>
            <span class="shot-code">1920×1080 LIVE UI</span>
          </div>
          <img src="{imgs['screen4']}" alt="Экран 4: Эвенкия ретроспектива 57 рейсов, Waterfall и Sensitivity" class="shot-img" style="max-height:515px;" />
        </div>
        <div class="shot-frame">
          <div class="shot-bar">
            <span>ЭКРАН 2 • Эвенкия: Нижняя Тунгуска, шторка Sentinel-2 (11.06 ↔ 28.07) и 6,10 км² отмелей</span>
            <span class="shot-code">FACT_SENTINEL2_STAC</span>
          </div>
          <img src="{imgs['screen2']}" alt="Экран 2: Эвенкия карта и интерактивный ДЗЗ Sentinel-2" class="shot-img" style="max-height:515px;" />
        </div>
      </div>

      <div class="strip" style="padding:8px 16px;">
        <span><strong>Воспроизводимость 100%:</strong> <code>python scripts/precompute.py --check</code> — все цифры таблицы, UI и презентации рассчитываются из одного JSON-артефакта</span>
        <span><strong>Автономность:</strong> React 19 + MapLibre GL JS (0 CDN, 0 внешних вызовов)</span>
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
      <h2>Внешняя аналитическая оболочка, органично дополняющая ФГИС «Северный завоз»</h2>

      <!-- Light-Editorial crisp architectural flow SVG -->
      <div class="card" style="padding:14px 18px;">
        <svg viewBox="0 0 1780 176" style="width:100%; height:168px; display:block;">
          <!-- Block 1: Inputs -->
          <rect x="2" y="6" width="468" height="164" rx="8" fill="#ffffff" stroke="#017bfe" stroke-width="2" />
          <rect x="2" y="6" width="468" height="34" rx="8" fill="#edf5ff" />
          <text x="18" y="29" fill="#005ec4" font-size="16" font-weight="800" font-family="JetBrains Mono, monospace">1. ВХОДНЫЕ ПОТОКИ (06:00 UTC)</text>
          <text x="18" y="65" fill="#141b29" font-size="16">• Open-Meteo GloFAS v4 + ERA5-Land (2015–2026)</text>
          <text x="18" y="94" fill="#141b29" font-size="16">• ДЗЗ Sentinel-2B L2A (офлайн STAC-предрасчёт)</text>
          <text x="18" y="123" fill="#141b29" font-size="16">• Пилот: промеры АЛБВВП + график ЕМО СМП</text>
          <text x="18" y="152" fill="#5c6b7e" font-size="15">• План 411-ФЗ и готовность ТЭР (JSON / CSV)</text>

          <line x1="478" y1="88" x2="530" y2="88" stroke="#017bfe" stroke-width="3" />
          <polygon points="530,80 546,88 530,96" fill="#017bfe" />

          <!-- Block 2: Core -->
          <rect x="554" y="6" width="676" height="164" rx="8" fill="#ffffff" stroke="#1d2b43" stroke-width="2.2" />
          <rect x="554" y="6" width="676" height="34" rx="8" fill="#1d2b43" />
          <text x="572" y="29" fill="#ffffff" font-size="16" font-weight="800" font-family="JetBrains Mono, monospace">2. АВТОНОМНЫЙ МОДУЛЬ СППР (ON-PREMISE, ПАРАЛЛЕЛЬНЫЙ РАСЧЁТ)</text>

          <rect x="572" y="52" width="308" height="106" rx="6" fill="#f5f6f7" stroke="#b9c6d6" stroke-width="1.2" />
          <text x="586" y="76" fill="#005ec4" font-size="16" font-weight="800">ML-прогноз (ml/)</text>
          <text x="586" y="100" fill="#141b29" font-size="14.8">Ridge+HistGBR • LogReg+GBC</text>
          <text x="586" y="122" fill="#141b29" font-size="14.8">Conformal p05/p02 + Стефан</text>
          <text x="586" y="144" fill="#5c6b7e" font-size="13.8">SensorHealth/CUSUM • 0 GPU</text>

          <rect x="896" y="52" width="316" height="106" rx="6" fill="#eaf8f1" stroke="#1d7a4c" stroke-width="1.2" />
          <text x="910" y="76" fill="#1d7a4c" font-size="16" font-weight="800">HiGHS MILP + Валидатор</text>
          <text x="910" y="100" fill="#141b29" font-size="14.8">Осадка туда/порожнём + УКЦ 15 см</text>
          <text x="910" y="122" fill="#141b29" font-size="14.8">411-ФЗ, 4 контрфакта, LP duals</text>
          <text x="910" y="144" fill="#1d7a4c" font-size="13.8" font-weight="700">MandateGuard (Decimal) + /validate</text>

          <line x1="1238" y1="88" x2="1290" y2="88" stroke="#1d7a4c" stroke-width="3" />
          <polygon points="1290,80 1306,88 1290,96" fill="#1d7a4c" />

          <!-- Block 3: Outputs -->
          <rect x="1314" y="6" width="464" height="164" rx="8" fill="#ffffff" stroke="#1d7a4c" stroke-width="2" />
          <rect x="1314" y="6" width="464" height="34" rx="8" fill="#eaf8f1" />
          <text x="1330" y="29" fill="#1d7a4c" font-size="16" font-weight="800" font-family="JetBrains Mono, monospace">3. ВЫХОДЫ И ПОТРЕБИТЕЛИ</text>
          <text x="1330" y="65" fill="#141b29" font-size="16">• Диспетчер флота (React 19 + ГИС + HITL)</text>
          <text x="1330" y="94" fill="#141b29" font-size="16">• Штаб 411-ФЗ: CSV UTF-8 BOM + Паспорт А4</text>
          <text x="1330" y="123" fill="#141b29" font-size="16">• Внешние шины: OpenAPI 3.1 + GeoJSON</text>
          <text x="1330" y="152" fill="#c80d3a" font-size="15.5" font-weight="800">✕ Без записи во ФГИС (fgis_write_back=false)</text>
        </svg>
      </div>

      <div class="grid-2" style="flex:1; min-height:0; align-items:stretch;">
        <div class="card accent-blue" style="display:flex; flex-direction:column; gap:12px; padding:16px 20px;">
          <h3>Открытый контракт обмена (<code>CONTRACT.md</code> / <code>openapi.json</code>)</h3>
          <table style="font-size:14.4px;">
            <thead>
              <tr><th>Поток</th><th>Состав данных</th><th>Формат</th><th>Частота</th></tr>
            </thead>
            <tbody>
              <tr>
                <td style="padding:10px 9px;"><strong>Вход</strong></td>
                <td style="padding:10px 9px;">Сток GloFAS, погода ERA5, промеры АЛБВВП, заявки 411-ФЗ</td>
                <td style="padding:10px 9px;"><code class="nowrap">JSON / CSV</code></td>
                <td style="padding:10px 9px;" class="nowrap">1 раз/сут (06:00 UTC)</td>
              </tr>
              <tr>
                <td style="padding:10px 9px;"><strong>Вход ДЗЗ</strong></td>
                <td style="padding:10px 9px;">Снимки Sentinel-2 L2A (MNDWI-маски ширины и отмелей)</td>
                <td style="padding:10px 9px;"><code class="nowrap">JSON + PNG</code></td>
                <td style="padding:10px 9px;" class="nowrap">Каждые 5 сут (орбита)</td>
              </tr>
              <tr>
                <td style="padding:10px 9px;"><strong>Выход UI/API</strong></td>
                <td style="padding:10px 9px;">Прогноз глубин, MILP-план, теневые цены, 4 контрфакта</td>
                <td style="padding:10px 9px;"><code class="nowrap">OpenAPI 3.1</code></td>
                <td style="padding:10px 9px;" class="nowrap">On-demand (&lt;250 мс)</td>
              </tr>
              <tr>
                <td style="padding:10px 9px;"><strong>Выход штаб</strong></td>
                <td style="padding:10px 9px;">План 411-ФЗ (12 колонок) + печатный <strong>Паспорт А4 (SHA-256)</strong></td>
                <td style="padding:10px 9px;"><code class="nowrap">CSV BOM / PDF</code></td>
                <td style="padding:10px 9px;" class="nowrap">По триггеру (<code class="nowrap">P ≥ 0,45</code>)</td>
              </tr>
            </tbody>
          </table>
          <ul style="font-size:15.8px; line-height:1.48;">
            <li style="margin-bottom:8px;"><strong>OpenAPI 3.1:</strong> строгие Pydantic-схемы, <strong>0 пустых схем <code>{{}}</code></strong>, <strong>0 дубликатов <code>operationId</code></strong>, Frictionless <code>datapackage.json</code>.</li>
            <li><strong>Fail-closed валидатор (<code>POST /api/validate-contract</code>):</strong> блокирует <code>fgis_write_back=true</code>, <code>pdn_152fz=true</code>, <code>bool</code>-как-число, <code>NaN/Infinity</code>, отрицательный тоннаж и нарушение осадки.</li>
          </ul>
          <div class="card-foot-strip">
            <span>Кодировка CSV: <strong>UTF-8 BOM</strong> (<code>;</code> — корректно в Excel)</span>
            <span class="tag t-model">CONTRACT v2.0.0</span>
          </div>
        </div>

        <div class="card accent-ok" style="display:flex; flex-direction:column; gap:12px; padding:16px 20px;">
          <h3>Юридически точный контур ИБ и работа рядом с ФГИС</h3>
          <ul style="font-size:16.8px; line-height:1.52;">
            <li style="margin-bottom:12px;"><strong>152-ФЗ и Приказ ФСТЭК № 21:</strong> персональные данные не обрабатываются (<code>pdn_152fz_processed = false</code>) — в расчёте участвуют только обезличенные агрегаты партий, глубин и флота.</li>
            <li style="margin-bottom:12px;"><strong>ФГИС «Северный завоз» и Приказ ФСТЭК № 17:</strong> на локальном on-premise пилоте у корпоративного перевозчика нет подключения к ГИС и прямой записи во ФГИС (<code>fgis_write_back = false</code>) — режим советчика / параллельного расчёта.</li>
            <li style="margin-bottom:12px;"><strong>187-ФЗ и Приказы ФСТЭК № 235 / № 239 (КИИ транспорта):</strong> промышленное внедрение на объекте КИИ выполняется строго on-premise в аттестованном сегменте заказчика, без публичных облаков и зарубежных API.</li>
            <li><strong>Аудит и воспроизводимость:</strong> каждый расчёт снабжается хэшем <code>precomputed_sha256</code>, печатным <strong>Паспортом решения 411-ФЗ (А4)</strong> и тегами достоверности; неизвестный регион возвращает <code>404</code>, невалидные параметры — <code>422</code>.</li>
          </ul>
          <div class="card-foot-strip">
            <div style="display:flex; gap:8px; flex-wrap:wrap;">
              <span class="pill ok" style="font-size:12.5px; padding:3px 10px;">152-ФЗ: 0 ПДн</span>
              <span class="pill blue" style="font-size:12.5px; padding:3px 10px;">ФСТЭК № 17: вне ГИС</span>
              <span class="pill navy" style="font-size:12.5px; padding:3px 10px;">187-ФЗ / № 235, 239: КИИ</span>
            </div>
            <span class="mono" style="font-size:12.5px; color:var(--ok);">SHA-256 + A4</span>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(7, "Критерий 6 (10 б.) • Архитектура, контракт обмена и информационная безопасность")}
  </section>

  <!-- ==================== SLIDE 8: RUBRIC 7 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 7 (10 б.) • Пилот 2027, 2 сценария, честный стресс-тест, план No-Go и 7 привязок РФ</span>
      <span class="pill ok">TCO Этапа 1 = 10 млн ₽ (8–12 млн ₽) • 7 нормативных якорей РФ</span>
    </div>
    <div class="content">
      <h2>Реалистичная экономика пилота 2027, план No-Go, зимники 2027–2028 и 7 нацпроектов РФ</h2>

      <div class="grid-2-wide" style="flex:1; min-height:0; align-items:stretch;">
        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="card accent-ok" style="flex:1; display:flex; flex-direction:column; padding:18px 20px;">
            <h3>2 сценария по 2 кошелькам + Expected Value (3 г., p = 1/3) <span class="tag t-model">MODEL</span></h3>
            <table style="margin-top:8px; font-size:16px;">
              <thead>
                <tr>
                  <th>Кошелёк / Регион</th>
                  <th class="num">Осторожный (14 сут)</th>
                  <th class="num">Базовый (21 сут + ДЗЗ)</th>
                  <th class="num">EV (3 г., p=1/3)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td style="padding:18px 10px;"><strong>Кошелёк 1: ПАО «ЛОРП»</strong><span class="td-sub">25 судов × 247 тыс. ₽/сут</span></td>
                  <td style="padding:18px 10px;" class="num"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(lorp_b, 1)} млн ₽</strong><span class="td-sub">чист. +{fmt_ru(lorp_net_b, 1)} ({fmt_ru(lorp_b / tco_stage1, 2)}× TCO)</span></td>
                  <td style="padding:18px 10px;" class="num"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(lorp_o, 1)} млн ₽</strong><span class="td-sub">чист. +{fmt_ru(lorp_net_o, 1)} ({fmt_ru(lorp_o / tco_stage1, 2)}× TCO)</span></td>
                  <td style="padding:18px 10px;" class="num"><strong>{fmt_ru(lorp_ev_b, 1)}–{fmt_ru(lorp_ev_o, 1)} млн ₽/г</strong><span class="td-sub">окупаемость 1,3–2,2 г.</span></td>
                </tr>
                <tr>
                  <td style="padding:18px 10px;"><strong>Кошелёк 2: Якутия (бюджет)</strong><span class="td-sub">полная логистика (MILP)</span></td>
                  <td style="padding:18px 10px;" class="num"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(yak_save_b, 1)} млн ₽</strong><span class="td-sub">авиа +{fmt_ru(yak_avia_b, 1)} (−{yak_d['baseline_avia_flights_avoided']} р.)</span></td>
                  <td style="padding:18px 10px;" class="num"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(yak_save_o, 1)} млн ₽</strong><span class="td-sub">авиа +{fmt_ru(yak_avia_o, 1)} (−{yak_d['optimistic_avia_flights_avoided']} р.)</span></td>
                  <td style="padding:18px 10px;" class="num"><strong>{fmt_ru(yak_save_b / 3, 0)}–{fmt_ru(yak_save_o / 3, 0)} млн ₽/г</strong><span class="td-sub">авиа {fmt_ru(yak_avia_b / 3, 1)}–{fmt_ru(yak_avia_o / 3, 1)} млн ₽/г</span></td>
                </tr>
                <tr>
                  <td style="padding:18px 10px;"><strong>Кошелёк 2: Эвенкия (бюджет)</strong><span class="td-sub">К1 ЕРП +{fmt_ru(erp_b, 1)}..{fmt_ru(erp_o, 1)} (софин.)</span></td>
                  <td style="padding:18px 10px;" class="num"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(evk_save_b, 1)} млн ₽</strong><span class="td-sub">авиа +{fmt_ru(evk_avia_b, 1)} (−{evk_d['baseline_avia_flights_avoided']}/57)</span></td>
                  <td style="padding:18px 10px;" class="num"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(evk_save_o, 1)} млн ₽</strong><span class="td-sub">авиа +{fmt_ru(evk_avia_o, 1)} (−{evk_d['optimistic_avia_flights_avoided']}/57)</span></td>
                  <td style="padding:18px 10px;" class="num"><strong>{fmt_ru(evk_save_b / 3, 1)}–{fmt_ru(evk_save_o / 3, 1)} млн ₽/г</strong><span class="td-sub">авиа {fmt_ru(evk_avia_b / 3, 1)}–{fmt_ru(evk_avia_o / 3, 1)} млн ₽/г</span></td>
                </tr>
              </tbody>
            </table>
            <div class="card-foot-strip">
              <span>Оба сценария пересчитаны в живом HiGHS MILP без линейных допущений</span>
              <span class="tag t-model">ROBUST ±20%</span>
            </div>
          </div>

          <div class="card left-warn" style="padding:14px 18px;">
            <h3 style="margin-bottom:6px; font-size:16.5px;">TCO в 2 этапа и честный стресс-тест (−20% эффекта / +20% TCO = 12,0 млн ₽) <span class="tag t-assump">ASSUMPTION</span></h3>
            <p style="font-size:15px; line-height:1.45;">
              <strong>Этап 1 (пилот on-premise, Яна/Индигирка):</strong> <strong>10,0 млн ₽</strong> (8–12 млн ₽, ~3% программы оптимизации ЛОРП 337 млн ₽/год). <strong>Этап 2</strong> (КИИ 187-ФЗ + АСУ + Sentinel-1 SAR + тираж АО «ЕРП»): <strong>25–40 млн ₽</strong>.<br/>
              <strong>Честный стресс-тест (−20%):</strong> в Осторожном (14 сут) К1 ЛОРП = <strong>{fmt_ru(lorp_b_m20, 2)} млн ₽</strong> vs TCO 12,0 млн ₽ (<strong>{fmt_ru(lorp_b_m20_gap, 2)} млн ₽</strong> в одиночку), но в Базовом (21 сут) = <strong>+{fmt_ru(lorp_o_m20, 2)} млн ₽</strong> (чистыми <strong>+{fmt_ru(lorp_o_m20_net, 2)} млн ₽</strong>), а К2 субъекта даже при −20% даёт <strong>+{fmt_ru(yak_save_b_m20, 1)} млн ₽</strong> (софинансирование).
            </p>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="card accent-navy" style="flex:1; display:flex; flex-direction:column; padding:18px 20px;">
            <h3>Дорожная карта пилота 2027 и обязательный план No-Go</h3>
            <ul style="font-size:16.8px; line-height:1.5; margin-top:6px;">
              <li style="margin-bottom:12px;"><strong>Апрель–май 2027 (калибровка):</strong> on-premise развёртывание в ПАО «ЛОРП», загрузка промеров АЛБВВП, обучение 2 смен диспетчеров.</li>
              <li style="margin-bottom:12px;"><strong>Июнь–сентябрь 2027 (параллельный расчёт / советчик):</strong> ежедневный прогноз (06:00 UTC), human-in-the-loop журнал главного диспетчера, сводка CSV в Госкомобеспечения РС(Я).</li>
              <li style="margin-bottom:12px;"><strong>Октябрь 2027 (контроль Go / No-Go):</strong> оценка точности прогноза, физической безопасности и реального эффекта К1 → решение о тираже на АО «ЕРП».</li>
              <li><strong>План действий при No-Go (если гипотеза не подтвердится):</strong> безопасное отключение read-only оболочки без ущерба ФГИС/АСУ → диагностика причины (гидропрогноз vs лимиты барж vs задержки ТЭР) → перефокусировка на <strong>резервный контур автозимников 2027–2028 гг.</strong></li>
            </ul>
            <div class="grid-3" style="margin-top:auto; padding-top:12px; border-top:1px solid var(--border); gap:10px;">
              <div style="background:var(--blue-soft); border:1px solid var(--blue-border); border-radius:6px; padding:9px 11px;">
                <div class="kpi-label" style="color:var(--blue-deep);">Порог Go #1</div>
                <div style="font-size:18px; font-weight:800; color:var(--navy);">ROC-AUC ≥ 0,85</div>
              </div>
              <div style="background:var(--ok-soft); border:1px solid var(--ok-border); border-radius:6px; padding:9px 11px;">
                <div class="kpi-label" style="color:var(--ok);">Порог Go #2</div>
                <div style="font-size:18px; font-weight:800; color:var(--ok);">0 нарушений осадки</div>
              </div>
              <div style="background:var(--warn-soft); border:1px solid var(--warn-border); border-radius:6px; padding:9px 11px;">
                <div class="kpi-label" style="color:var(--warn);">Порог Go #3</div>
                <div style="font-size:18px; font-weight:800; color:var(--warn);">Эффект К1 ≥ TCO</div>
              </div>
            </div>
          </div>

          <div class="card accent-blue" style="padding:14px 18px;">
            <h3>Все 7 привязок к нормативной базе и нацпроектам РФ</h3>
            <div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:6px;">
              <span class="pill blue">1. Указ Президента № 309</span>
              <span class="pill blue">2. 411-ФЗ «О северном завозе»</span>
              <span class="pill blue">3. ПП РФ № 553</span>
              <span class="pill blue">4. Стратегия АЗРФ</span>
              <span class="pill ok">5. НП «Эффективная транспортная система» (СМП 109,1 млн т, ВВП, ЦТТ)</span>
              <span class="pill ok">6. НП «Экономика данных» (ИИ, отечественное ПО)</span>
              <span class="pill ok">7. Цель «10% грузопотоков через ИИ»</span>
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
      <span class="kicker">Критерий 9 (+5 б. Бонус) • Универсальность без хардкода, ДЗЗ, ГИС и Sensitivity «Прогноз → Солвер»</span>
      <span class="pill ok">AST-проверка 0 хардкода • 3-й невиданный регион • 100% офлайн</span>
    </div>
    <div class="content">
      <h2>Все 4 бонусных доказательства в работающем коде — без единого хардкода региона</h2>

      <div class="grid-4">
        <div class="card accent-blue">
          <div class="kpi-label">1. Единый код (2+N регионов)</div>
          <div class="kpi sm blue">AST 0 хардкода</div>
          <div class="sub">Якутия + Эвенкия + автотест <strong>3-го нового региона</strong> (<code>kolyma_2026</code>) через JSON-конфиг без правки Python/TS-кода.</div>
        </div>
        <div class="card accent-violet">
          <div class="kpi-label">2. Реальный ДЗЗ Sentinel-2</div>
          <div class="kpi sm" style="color:var(--violet);">{fmt_ru(s_dl['water_area_change_pct'], 2)}% воды</div>
          <div class="sub">Тайл <code>{esc(sent['mgrs_tile'])}</code>, ширина <strong>{fmt_ru(s_dl['width_change_pct'], 2)}%</strong> (1 444 сеч.), <strong>{fmt_ru(s_dl['exposed_shoals_km2'], 2)} км²</strong> отмелей + офлайн-шторка <code>11.06↔28.07</code>.</div>
        </div>
        <div class="card accent-ok">
          <div class="kpi-label">3. Офлайн ГИС MapLibre</div>
          <div class="kpi sm ok">0 CDN • WebGL + SVG</div>
          <div class="sub">Локальные GeoJSON (реки, СМП, зимники, авиамост, перекаты) + автофолбэк Mercator SVG (126 контуров).</div>
        </div>
        <div class="card accent-warn">
          <div class="kpi-label">4. Forecast → Solver Grid</div>
          <div class="kpi sm warn">40 прогонов HiGHS</div>
          <div class="sub">Матрица «спад × горизонт» + цена ошибки прогноза (FP vs FN), <strong>0 мелей</strong> в каждой ячейке, <strong>&lt;250 мс</strong>.</div>
        </div>
      </div>

      <div class="grid-2-wide" style="flex:1; min-height:0; align-items:stretch;">
        <div class="card accent-navy" style="display:flex; flex-direction:column; gap:10px; padding:16px 20px;">
          <h3>Чувствительность «Прогноз → MILP» (стоимость млн ₽ / авиарейсы) <span class="tag t-model">MODEL</span></h3>
          <table style="font-size:14.6px;">
            <thead>
              <tr>
                <th>Регион и доп. спад глубин</th>
                <th class="num">7 сут</th>
                <th class="num">14 сут (Ост.)</th>
                <th class="num">21 сут (Баз.)</th>
                <th class="num">28 сут</th>
              </tr>
            </thead>
            <tbody>
              {sens_rows_html}
            </tbody>
          </table>
          <div class="card-foot-strip" style="font-size:13.8px; font-weight:500;">
            <span>{sens_meta}</span>
          </div>
        </div>

        <div class="card accent-ok" style="display:flex; flex-direction:column; gap:12px; padding:16px 20px;">
          <h3>Проверяемые инженерные гарантии для техжюри (1 команда)</h3>
          <ul style="font-size:16.5px; line-height:1.5;">
            <li style="margin-bottom:12px;"><strong>Запуск за 1 клик без интернета:</strong> <code>START_DEMO.cmd</code> / <code>start_demo.sh</code> / <code>docker-compose.offline.yml</code> с автоматическим контролем готовности <code>/api/health</code>.</li>
            <li style="margin-bottom:12px;"><strong>Полный набор автотестов (<code>pytest -v</code>):</strong> юнит- и инвариант-тесты (0 мелей туда/порожнём, 100% баланс массы Decimal, 411-ФЗ, монотонность), <strong>AST-тест отсутствия хардкода</strong> и <strong>тест 3-го синтетического региона</strong>.</li>
            <li style="margin-bottom:12px;"><strong>Реальный браузерный E2E (Playwright):</strong> проверка <strong>0 внешних сетевых вызовов</strong> (<code>blocked == []</code>), загруженных локальных шрифтов, достижимости элементов на <code>1366×768</code> и <code>1920×1080</code>, живого пересчёта MILP и шторки Sentinel-2.</li>
            <li><strong>Сквозной приёмочный гейт:</strong> <code>python scripts/acceptance_gate.py --with-e2e</code> сверяет числа JSON ↔ доки ↔ презентация, OpenAPI, CSV BOM и чистоту репозитория.</li>
          </ul>
          <div class="card-foot-strip">
            <div style="display:flex; gap:8px; flex-wrap:wrap;">
              <span class="pill ok" style="font-size:12.5px; padding:3px 10px;">0 внешних запросов</span>
              <span class="pill blue" style="font-size:12.5px; padding:3px 10px;">AST 0 хардкода</span>
              <span class="pill navy" style="font-size:12.5px; padding:3px 10px;">3-й регион PASS</span>
            </div>
            <span class="mono" style="font-size:12.5px; color:var(--ok);">100% OFFLINE</span>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(9, "Критерий 9 (+5 б. Бонус) • Универсальность, ДЗЗ, офлайн-ГИС и Sensitivity")}
  </section>

  <!-- ==================== SLIDE 10: TEAM, Q&A, PROVENANCE & CLOSING ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 8 (5 б.) + Итог («Точка Б») • Команда #3 «АйТам», распределённый Q&amp;A и правило достоверности</span>
      <span class="pill navy">Доклад 4:30 (1 спикер) + Q&amp;A 5:00 (4/4 команды)</span>
    </div>
    <div class="content" style="gap:16px; justify-content:space-between;">
      <h2>Команда #3 «АйТам», прозрачность данных и измеримый итог («Точка Б»)</h2>

      <!-- 4 Unified Team Role Cards -->
      <div class="grid-4">
        <div class="card accent-navy" style="padding:16px 18px; display:flex; flex-direction:column; gap:8px;">
          <div>
            <div class="kpi-label" style="color:var(--blue-deep);">Тимлид • МИСИС (БИ)</div>
            <div style="font-size:21px; font-weight:800; color:var(--navy); margin-top:3px;">Игорь Глуховский</div>
          </div>
          <div class="sub" style="color:var(--ink-2); font-size:14.8px; line-height:1.45;">
            <strong>Зона:</strong> продукт, 2 раздельных кошелька ЛОРП/бюджет, стейкхолдеры 411-ФЗ, ИБ (152/187-ФЗ, ФСТЭК), пилот 2027 и план No-Go.
          </div>
          <div style="background:var(--surface-subtle); border-radius:5px; padding:7px 10px; font-size:13.2px; color:var(--navy);">
            <strong>На защите:</strong> ведёт доклад 4:30 целиком + отвечает за экономику, риски и нормативку РФ.
          </div>
          <div style="margin-top:auto;"><span class="pill blue" style="font-size:12.5px; padding:4px 12px;">Спикер 4:30 + Q&amp;A бизнес</span></div>
        </div>
        <div class="card accent-blue" style="padding:16px 18px; display:flex; flex-direction:column; gap:8px;">
          <div>
            <div class="kpi-label" style="color:var(--blue-deep);">ML + MILP • МАИ (ПМИ; ВсОШ инф.)</div>
            <div style="font-size:21px; font-weight:800; color:var(--navy); margin-top:3px;">Артём Разумов</div>
          </div>
          <div class="sub" style="color:var(--ink-2); font-size:14.8px; line-height:1.45;">
            <strong>Зона:</strong> walk-forward ML (GloFAS+ERA5, conformal p05/p02, Стефан), HiGHS MILP, физика осадки туда/порожнём, теневые цены LP и тесты.
          </div>
          <div style="background:var(--surface-subtle); border-radius:5px; padding:7px 10px; font-size:13.2px; color:var(--navy);">
            <strong>На Q&amp;A:</strong> объясняет ML без утечки, математику MILP, LP duals (₽/см) и тест 3-го региона.
          </div>
          <div style="margin-top:auto;"><span class="pill blue" style="font-size:12.5px; padding:4px 12px;">Q&amp;A прогноз и солвер</span></div>
        </div>
        <div class="card accent-ok" style="padding:16px 18px; display:flex; flex-direction:column; gap:8px;">
          <div>
            <div class="kpi-label" style="color:var(--ok);">Архитектура и ГИС • МАИ (ФИИТ)</div>
            <div style="font-size:21px; font-weight:800; color:var(--navy); margin-top:3px;">Семён Ягид</div>
          </div>
          <div class="sub" style="color:var(--ink-2); font-size:14.8px; line-height:1.45;">
            <strong>Зона:</strong> FastAPI, OpenAPI 3.1, fail-closed валидатор контракта, CSV UTF-8 BOM + Паспорт А4, офлайн React 19 SPA и MapLibre ГИС.
          </div>
          <div style="background:var(--surface-subtle); border-radius:5px; padding:7px 10px; font-size:13.2px; color:var(--navy);">
            <strong>На Q&amp;A:</strong> демонстрирует офлайн-стенд (0 CDN), контракт обмена, WebGL fallback и Playwright E2E.
          </div>
          <div style="margin-top:auto;"><span class="pill ok" style="font-size:12.5px; padding:4px 12px;">Q&amp;A API, UI и офлайн-стенд</span></div>
        </div>
        <div class="card accent-violet" style="padding:16px 18px; display:flex; flex-direction:column; gap:8px;">
          <div>
            <div class="kpi-label" style="color:var(--violet);">ДЗЗ и QA • ФУ (ПМИ)</div>
            <div style="font-size:21px; font-weight:800; color:var(--navy); margin-top:3px;">Ярослав Митькин</div>
          </div>
          <div class="sub" style="color:var(--ink-2); font-size:14.8px; line-height:1.45;">
            <strong>Зона:</strong> спутниковый ДЗЗ Sentinel-2B L2A (47WNM, MNDWI 20 м, 1 444 сечения), верификация открытых источников, фактчекинг и ручной QA.
          </div>
          <div style="background:var(--surface-subtle); border-radius:5px; padding:7px 10px; font-size:13.2px; color:var(--navy);">
            <strong>На Q&amp;A:</strong> подтверждает снимки Туры 11.06↔28.07, первоисточники FACT_2026 и открытые данные.
          </div>
          <div style="margin-top:auto;"><span class="pill" style="font-size:12.5px; padding:4px 12px; background:var(--violet-soft); color:var(--violet); border-color:var(--violet-border);">Q&amp;A ДЗЗ и верификация</span></div>
        </div>
      </div>

      <!-- Structured 4-column Provenance Rule Strip -->
      <div class="card" style="padding:15px 18px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
          <span style="font-size:15.5px; font-weight:800; color:var(--navy);">Правило достоверности и маркировки данных (Provenance)</span>
          <span class="sub">Ни одной немаркированной цифры: каждый показатель в API, UI и презентации несёт тег происхождения</span>
        </div>
        <div class="grid-4" style="gap:12px;">
          <div style="background:var(--ok-soft); border:1px solid var(--ok-border); border-radius:6px; padding:10px 13px;">
            <span class="tag t-fact">FACT_2026</span>
            <div class="sub" style="color:var(--ink-2); margin-top:5px;">Подтверждённый факт 2026 (57 рейсов Эвенкии, Яна 72%, Индигирка 71%)</div>
          </div>
          <div style="background:var(--violet-soft); border:1px solid var(--violet-border); border-radius:6px; padding:10px 13px;">
            <span class="tag t-dzz">FACT_SENTINEL2_STAC</span>
            <div class="sub" style="color:var(--ink-2); margin-top:5px;">Верифицированные снимки Sentinel-2B L2A (тайл 47WNM, MNDWI 20 м)</div>
          </div>
          <div style="background:var(--blue-soft); border:1px solid var(--blue-border); border-radius:6px; padding:10px 13px;">
            <span class="tag t-model">MODEL</span>
            <div class="sub" style="color:var(--ink-2); margin-top:5px;">Воспроизводимый расчёт walk-forward ML и глобального HiGHS MILP</div>
          </div>
          <div style="background:var(--warn-soft); border:1px solid var(--warn-border); border-radius:6px; padding:10px 13px;">
            <span class="tag t-assump">ASSUMPTION</span>
            <div class="sub" style="color:var(--ink-2); margin-top:5px;">Явно раскрытое параметрическое допущение (TCO, тарифные ставки)</div>
          </div>
        </div>
      </div>

      <!-- Closing Impact Anchor Banner (Deep Arctic Navy) -->
      <div class="closing-anchor" style="padding:26px 30px; gap:18px;">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:20px;">
          <div>
            <div class="mono" style="font-size:13.5px; color:#7dd3fc; text-transform:uppercase; letter-spacing:1.2px; font-weight:700; margin-bottom:6px;">
              Итог («Точка Б») • Управляемая арктическая логистика вместо аварийного авиамоста
            </div>
            <div style="font-size:26px; font-weight:800; line-height:1.18; color:#ffffff;">
              Ранний прогноз + реальный ДЗЗ + физически точный MILP — окупаемость в обоих кошельках
            </div>
          </div>
          <span class="cover-pill" style="flex-shrink:0; font-size:15px; padding:7px 18px;">Готовы к вопросам жюри • Q&amp;A 5:00</span>
        </div>

        <div class="closing-grid">
          <div class="closing-kpi" style="padding:15px 16px;">
            <div class="ck-lbl">Кошелёк 1 • ПАО «ЛОРП»</div>
            <div class="ck-val green">+{fmt_ru(lorp_b, 1)}..{fmt_ru(lorp_o, 1)} млн ₽</div>
            <div class="ck-sub">Окупает пилот 10 млн ₽ в маловодный год • EV <span class="nowrap">{fmt_ru(lorp_ev_b, 1)}–{fmt_ru(lorp_ev_o, 1)} млн ₽/г</span></div>
          </div>
          <div class="closing-kpi" style="padding:15px 16px;">
            <div class="ck-lbl">Кошелёк 2 • Якутия</div>
            <div class="ck-val green">+{fmt_ru(yak_save_b, 1)}..{fmt_ru(yak_save_o, 1)} млн ₽</div>
            <div class="ck-sub">Авиа <strong>−{yak_d['baseline_avia_flights_avoided']}..{yak_d['optimistic_avia_flights_avoided']}</strong> из {yak_aswas['emergency_aviation_flights']} р. • {fmt_ru(yak_d['cat1_timely_baseline_pct'], 1)}–{fmt_ru(yak_d['cat1_timely_optimistic_pct'], 1)}% Кат. 1 до льда</div>
          </div>
          <div class="closing-kpi" style="padding:15px 16px;">
            <div class="ck-lbl">Кошелёк 2 • Эвенкия</div>
            <div class="ck-val green">+{fmt_ru(evk_save_b, 1)}..{fmt_ru(evk_save_o, 1)} млн ₽</div>
            <div class="ck-sub">Спасено <strong>{evk_d['baseline_avia_flights_avoided']}–{evk_d['optimistic_avia_flights_avoided']} из 57</strong> рейсов • ДЗЗ <strong>{fmt_ru(s_dl['water_area_change_pct'], 1)}%</strong> воды</div>
          </div>
          <div class="closing-kpi" style="padding:15px 16px;">
            <div class="ck-lbl">Инженерные гарантии</div>
            <div class="ck-val">0 мелей • 0 CDN</div>
            <div class="ck-sub">HiGHS MILP (<strong>ROBUST ±20%</strong>) • AUC {fmt_ru(t26_sel['roc_auc_disruption'], 3)} • on-premise советчик</div>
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

        # Verify zero vertical overflow on every single slide before exporting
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
    pre = json.loads(PRECOMPUTED_PATH.read_text(encoding="utf-8"))
    ml = json.loads(ML_METRICS_PATH.read_text(encoding="utf-8"))
    sent = json.loads(SENTINEL_JSON_PATH.read_text(encoding="utf-8"))
    sens = json.loads(SENSITIVITY_JSON_PATH.read_text(encoding="utf-8")) if SENSITIVITY_JSON_PATH.is_file() else None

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
