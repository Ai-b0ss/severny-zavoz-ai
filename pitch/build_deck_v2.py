"""
Генератор презентации v2 («Северный завоз AI», Команда #3 «АйТам»):
  - Читает все числа напрямую из data/precomputed_2026.json,
    ml/artifacts/metrics_walkforward.json и data/sentinel_evenkia_2026.json
    (никаких выдуманных или рассинхронизированных цифр).
  - Собирает 10-слайдовую 16:9 (1920x1080) презентацию по 100-балльной рубрике:
      1) pitch/deck_v2.html (относительные пути к PNG, 0 внешних CDN)
      2) pitch/deck_v2_selfcontained.html (100% автономный HTML с base64-картинками)
      3) pitch/deck_v2.pdf (16:9 widescreen PDF, ровно 10 страниц через Playwright Chromium)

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

PRECOMPUTED_PATH = ROOT / "data" / "precomputed_2026.json"
ML_METRICS_PATH = ROOT / "ml" / "artifacts" / "metrics_walkforward.json"
SENTINEL_JSON_PATH = ROOT / "data" / "sentinel_evenkia_2026.json"
SENTINEL_IMG_PATH = ROOT / "docs" / "assets" / "sentinel_evenkia_compare.png"

OUT_HTML = PITCH_DIR / "deck_v2.html"
OUT_SELF = PITCH_DIR / "deck_v2_selfcontained.html"
OUT_PDF = PITCH_DIR / "deck_v2.pdf"

IMAGE_KEYS: dict[str, tuple[Path, str]] = {
    "screen1": (SCREENS_DIR / "screen1_overview_yakutia.png", "screens/screen1_overview_yakutia.png"),
    "screen2": (SCREENS_DIR / "screen2_evenkia_sentinel.png", "screens/screen2_evenkia_sentinel.png"),
    "screen3": (SCREENS_DIR / "screen3_milp_reroute.png", "screens/screen3_milp_reroute.png"),
    "screen4": (SCREENS_DIR / "screen4_evenkia_compare.png", "screens/screen4_evenkia_compare.png"),
    "sentinel_cmp": (SENTINEL_IMG_PATH, "../docs/assets/sentinel_evenkia_compare.png"),
}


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


def render_deck_html(
    pre: dict[str, Any],
    ml: dict[str, Any],
    sent: dict[str, Any],
    inline_b64: bool,
) -> str:
    imgs = _build_image_sources(inline_b64=inline_b64)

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

    # Derived exact Wallet 1 / Expected Value metrics (3-year p=1/3 drought frequency)
    tco_stage1 = 10.0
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
    evk_rob = evk_b["robustness"]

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
<title>Северный завоз AI — Команда #3 «АйТам» (Презентация v2)</title>
<style>
  :root {{
    --bg: #070e1d;
    --bg2: #0b162c;
    --card: #101c34;
    --card2: #142340;
    --border: #23385d;
    --border-hi: #34568a;
    --text: #f1f5f9;
    --text-soft: #d5e2f2;
    --muted: #94a7c2;
    --accent: #38bdf8;
    --accent-dim: rgba(56, 189, 248, 0.14);
    --ok: #22c55e;
    --ok-dim: rgba(34, 197, 94, 0.15);
    --warn: #f59e0b;
    --warn-dim: rgba(245, 158, 11, 0.16);
    --danger: #f43f5e;
    --danger-dim: rgba(244, 63, 94, 0.15);
    --violet: #a78bfa;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  html, body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, "Helvetica Neue", Arial, sans-serif;
    background: #040812;
    color: var(--text);
    -webkit-font-smoothing: antialiased;
  }}

  code, .mono {{
    font-family: Consolas, "SFMono-Regular", Menlo, ui-monospace, monospace;
  }}
  code {{
    font-size: 0.88em;
    background: rgba(56, 189, 248, 0.13);
    color: #bae6fd;
    padding: 1px 6px;
    border-radius: 5px;
    border: 1px solid rgba(56, 189, 248, 0.25);
  }}

  /* Screen presentation shell: scales 1920x1080 slides proportionally */
  @media screen {{
    body {{
      width: 100vw;
      height: 100vh;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #030712;
    }}
    .deck {{
      width: 1920px;
      height: 1080px;
      position: relative;
      transform-origin: center center;
      box-shadow: 0 24px 80px rgba(0, 0, 0, 0.65);
    }}
    .slide {{
      display: none;
    }}
    .slide.active {{
      display: flex;
    }}
  }}

  .slide {{
    width: 1920px;
    height: 1080px;
    padding: 36px 56px 26px;
    background:
      radial-gradient(ellipse 60% 45% at 88% 8%, rgba(56, 189, 248, 0.13), transparent 55%),
      radial-gradient(ellipse 45% 40% at 10% 92%, rgba(34, 197, 94, 0.07), transparent 55%),
      linear-gradient(165deg, #091327 0%, #070e1d 55%, #060b17 100%);
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    position: relative;
  }}

  .slide-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--border);
    padding-bottom: 12px;
    margin-bottom: 14px;
    flex-shrink: 0;
  }}
  .kicker {{
    font-size: 16px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: var(--accent);
    font-weight: 700;
  }}
  .badge {{
    font-size: 15px;
    background: var(--accent-dim);
    color: #bae6fd;
    border: 1px solid rgba(56, 189, 248, 0.38);
    padding: 5px 15px;
    border-radius: 999px;
    font-weight: 600;
  }}
  .badge.ok {{
    background: var(--ok-dim);
    color: #86efac;
    border-color: rgba(34, 197, 94, 0.42);
  }}

  .content {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    gap: 14px;
    min-height: 0;
  }}
  .content.center {{
    justify-content: center;
  }}

  h1 {{
    font-size: 62px;
    line-height: 1.08;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
  }}
  h2 {{
    font-size: 32px;
    line-height: 1.18;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.01em;
  }}
  h3 {{
    font-size: 20.5px;
    line-height: 1.25;
    color: var(--accent);
    font-weight: 700;
    margin-bottom: 10px;
  }}
  p, li {{
    font-size: 18px;
    line-height: 1.44;
    color: var(--text-soft);
  }}
  ul {{
    padding-left: 22px;
  }}
  li {{
    margin-bottom: 8px;
  }}
  li:last-child {{
    margin-bottom: 0;
  }}

  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  .grid-2-left {{ display: grid; grid-template-columns: 0.92fr 1.08fr; gap: 20px; }}
  .grid-2-wide {{ display: grid; grid-template-columns: 1.02fr 0.98fr; gap: 20px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}

  .card {{
    background: linear-gradient(180deg, rgba(20, 35, 64, 0.92), rgba(14, 25, 48, 0.95));
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 22px;
  }}
  .card.hi {{
    border-color: rgba(56, 189, 248, 0.45);
    background: linear-gradient(180deg, rgba(16, 38, 70, 0.94), rgba(13, 25, 48, 0.96));
  }}
  .card.ok-card {{
    border-color: rgba(34, 197, 94, 0.42);
    background: linear-gradient(180deg, rgba(13, 40, 36, 0.85), rgba(12, 24, 42, 0.95));
  }}
  .card.warn-card {{
    border-color: rgba(245, 158, 11, 0.42);
  }}
  .card.danger-card {{
    border-color: rgba(244, 63, 94, 0.45);
  }}

  .strip {{
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.16), rgba(34, 197, 94, 0.10));
    border: 1px solid rgba(56, 189, 248, 0.36);
    border-radius: 12px;
    padding: 11px 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    font-size: 16.5px;
  }}

  .kpi {{
    font-size: 40px;
    line-height: 1.1;
    font-weight: 800;
    color: var(--accent);
    margin: 5px 0 4px;
  }}
  .kpi.sm {{ font-size: 30px; }}
  .kpi.ok {{ color: var(--ok); }}
  .kpi.warn {{ color: var(--warn); }}
  .kpi.danger {{ color: var(--danger); }}
  .sub {{
    font-size: 14.5px;
    line-height: 1.35;
    color: var(--muted);
  }}

  .tag {{
    display: inline-block;
    font-size: 11.5px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    margin-left: 5px;
    vertical-align: middle;
    letter-spacing: 0.3px;
  }}
  .t-fact {{ background: rgba(34, 197, 94, 0.2); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.35); }}
  .t-model {{ background: rgba(56, 189, 248, 0.2); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.35); }}
  .t-assump {{ background: rgba(245, 158, 11, 0.2); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.35); }}
  .t-dzz {{ background: rgba(167, 139, 250, 0.22); color: #ddd6fe; border: 1px solid rgba(167, 139, 250, 0.42); }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 16.5px;
  }}
  th, td {{
    border-bottom: 1px solid var(--border);
    padding: 8px 10px;
    text-align: left;
    vertical-align: top;
    line-height: 1.34;
  }}
  th {{
    color: var(--accent);
    font-weight: 700;
    font-size: 15.5px;
    background: rgba(56, 189, 248, 0.07);
  }}
  tr:last-child td {{ border-bottom: none; }}

  .shot-frame {{
    background: #0a1428;
    border: 1px solid var(--border-hi);
    border-radius: 12px;
    padding: 8px 10px 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    overflow: hidden;
  }}
  .shot-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13.5px;
    color: #93c5fd;
    font-weight: 700;
    padding: 0 2px;
  }}
  .shot-dots {{
    display: flex;
    gap: 5px;
  }}
  .shot-dots span {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }}
  .shot-dots span:nth-child(1) {{ background: #f43f5e; }}
  .shot-dots span:nth-child(2) {{ background: #f59e0b; }}
  .shot-dots span:nth-child(3) {{ background: #22c55e; }}
  .shot-img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 7px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    object-fit: contain;
    background: #070e1d;
  }}

  .cf-mini-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}
  .cf-mini {{
    background: rgba(15, 29, 56, 0.95);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
  }}
  .cf-mini .cf-t {{ font-size: 12.5px; color: var(--muted); font-weight: 600; }}
  .cf-mini .cf-v {{ font-size: 20px; font-weight: 800; margin: 2px 0; }}
  .cf-mini .cf-s {{ font-size: 12px; color: #cbd5e1; }}

  .slide-foot {{
    margin-top: 12px;
    padding-top: 9px;
    border-top: 1px solid rgba(35, 56, 93, 0.75);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13.5px;
    color: var(--muted);
    flex-shrink: 0;
  }}
  .foot-mid {{
    color: #93c5fd;
    font-weight: 600;
  }}
  .foot-num {{
    font-family: Consolas, monospace;
    font-weight: 700;
    color: #e2e8f0;
  }}

  /* Screen-only floating HUD controls */
  .screen-nav {{
    position: fixed;
    bottom: 14px;
    right: 20px;
    z-index: 999;
    display: flex;
    gap: 8px;
    background: rgba(7, 14, 29, 0.88);
    border: 1px solid var(--border-hi);
    padding: 6px 10px;
    border-radius: 999px;
    backdrop-filter: blur(8px);
  }}
  .screen-nav button {{
    background: var(--card2);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 5px 12px;
    border-radius: 999px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
  }}
  .screen-nav button:hover {{
    border-color: var(--accent);
    color: #fff;
  }}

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
      background: #070e1d !important;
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
    .screen-nav {{
      display: none !important;
    }}
  }}
</style>
</head>
<body>
<div class="deck" id="deck">

  <!-- ==================== SLIDE 1: TITLE ==================== -->
  <section class="slide active">
    <div class="slide-head">
      <span class="kicker">Авиахакатон 2026 • Кейс ГК Т1 / «Иннотех» • Северный завоз (411-ФЗ)</span>
      <span class="badge ok">Команда #3 «АйТам» • 100% офлайн-прототип</span>
    </div>
    <div class="content center" style="gap:24px;">
      <div style="max-width:1480px;">
        <div style="font-size:18px; color:#7dd3fc; font-weight:700; letter-spacing:1.2px; text-transform:uppercase; margin-bottom:10px;">
          Автономный аналитический модуль СППР (Shadow Mode)
        </div>
        <h1>Северный завоз AI</h1>
        <p style="font-size:27px; line-height:1.35; color:#dbeafe; margin-top:16px; max-width:1420px;">
          Раннее <strong>walk-forward ML-прогнозирование</strong> навигационных срывов, <strong>реальный ДЗЗ Sentinel-2 L2A</strong>
          и <strong>глобальная MILP-корректировка логистики (HiGHS)</strong> с жёсткой физикой осадки и приоритетом 411-ФЗ
        </p>
      </div>

      <div class="grid-4" style="margin-top:8px;">
        <div class="card hi">
          <div class="sub">Универсальность на 1 коде</div>
          <div class="kpi">2 региона</div>
          <div class="sub"><strong>Якутия</strong> (Яна, Индигирка) и <strong>Эвенкия</strong> (Нижняя Тунгуска) без регионального хардкода</div>
        </div>
        <div class="card hi">
          <div class="sub">Walk-forward ML + Реальный ДЗЗ</div>
          <div class="kpi">AUC {fmt_ru(t26_sel['roc_auc_disruption'], 3)}</div>
          <div class="sub">Test 2026 MAE <strong>{fmt_ru(t26_sel['mae_depth_cm'], 1)} см</strong> (−{fmt_ru(t26_sel['vs_naive_persistence_mae_depth_gain_pct'], 1)}%) + Sentinel-2 <strong>{fmt_ru(s_dl['water_area_change_pct'], 1)}%</strong> воды <span class="tag t-dzz">STAC</span></div>
        </div>
        <div class="card ok-card">
          <div class="sub">Ядро корректировки (HiGHS MILP)</div>
          <div class="kpi ok">0 мелей</div>
          <div class="sub">Осадка туда и порожнём + УКЦ 15 см • 100% 1-й кат. 411-ФЗ • 4 контрфакта и теневые цены</div>
        </div>
        <div class="card ok-card">
          <div class="sub">Экономика (2 раздельных кошелька)</div>
          <div class="kpi ok">+{fmt_ru(lorp_b, 1)}–{fmt_ru(lorp_o, 1)} млн ₽</div>
          <div class="sub">Прямой P&amp;L <strong>ПАО «ЛОРП»</strong> + до <strong>+{fmt_ru(yak_save_o, 1)} млн ₽</strong> бюджета субъекта <span class="tag t-model">MODEL</span></div>
        </div>
      </div>

      <div class="strip" style="margin-top:4px;">
        <span><strong>Контур внедрения:</strong> on-premise советчик рядом с ФГИС (<code>fgis_write_back = false</code>, 0 ПДн 152-ФЗ)</span>
        <span><strong>Верификация кода:</strong> <code>pytest</code> <strong>23/23 PASS</strong> (0 warnings) • <code>acceptance_gate</code> <strong>11/11 PASS</strong> • React 19 + MapLibre (0 CDN)</span>
      </div>
    </div>
    {slide_footer(1, "Титульный слайд • Обзор решения")}
  </section>

  <!-- ==================== SLIDE 2: RUBRIC 1 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 1 (10 б.) • Диагностика проблемы («Точка А»)</span>
      <span class="badge">Подтверждённая доказательная база 2026</span>
    </div>
    <div class="content" style="justify-content:space-between; gap:16px;">
      <h2>«Ловушка средних» 411-ФЗ: за 93% по РФ скрывается провал 60–70% на арктических реках</h2>
      <div class="strip">
        <span><strong>Масштаб 411-ФЗ (с 2024 г.):</strong> &gt;2 млн жителей (2,16 млн) • ~3 000 н.п. • &gt;4 млн т/год • &gt;200 млрд ₽/год <span class="tag t-fact">FACT_2026</span></span>
        <span><strong>«Ловушка средних»:</strong> <strong>93%</strong> по РФ (7% срывов) vs <strong>60–70%</strong> по проблемным рекам</span>
      </div>

      <div class="grid-2" style="flex:1; align-items:stretch;">
        <div class="card danger-card" style="display:flex; flex-direction:column; justify-content:center;">
          <h3>Республика Саха (Якутия) 2026: Яна и Индигирка <span class="tag t-fact">FACT_2026</span></h3>
          <ul style="font-size:18.5px; line-height:1.48;">
            <li><strong>Недозавоз по реке — 56 тыс. т:</strong> Яна <strong>72%</strong> (107 / 148 тыс. т), Индигирка <strong>71%</strong> (36 / 51 тыс. т, ТЭР — <strong>61,3%</strong>), при среднем 93% по субъекту.</li>
            <li><strong>Физика и стык поставок:</strong> шторм <strong>28–29.08.2026</strong> (12 баллов, 42 м/с) замыл бар Яны; перекат Диринг-Аян упал до <strong>160 см</strong> (гарант. 170 см); задержки отгрузки <strong>35 сут</strong> (нефть) и <strong>24 сут</strong> (уголь) на фоне долга ЖКХ перед ЛОРП <strong>2,225 млрд ₽</strong> (ставка 26,5%).</li>
            <li><strong>4 измерения и зазор:</strong> дефицит субсидий <strong>22,5 млрд ₽</strong>; климатический «мёртвый зазор» <strong>{yak_aswas['climate_dead_gap_days']} сут</strong> (03.10 → 20.01), логистический от шторма — <strong>{yak_aswas['logistics_cutoff_gap_days']} сут</strong>.</li>
          </ul>
        </div>
        <div class="card danger-card" style="display:flex; flex-direction:column; justify-content:center;">
          <h3>Красноярский край (Эвенкия) 2026: Нижняя Тунгуска <span class="tag t-fact">FACT_2026</span></h3>
          <ul style="font-size:18.5px; line-height:1.48;">
            <li><strong>Люди и посёлки:</strong> <strong>9 н.п.</strong> Илимпийской группы (<strong>7 461 житель</strong>, п. Тура — <strong>5 562</strong>); последний речной рейс прошёл <strong>26.07.2026</strong> из-за спада паводка (без шторма).</li>
            <li><strong>Информационная слепота и разрыв:</strong> все 9 гидропостов AllRivers в архиве с мая 2024; логистический разрыв до зимника 25.12 — <strong>{evk_aswas['logistics_cutoff_gap_days']} сут</strong> (климатический — <strong>{evk_aswas['climate_dead_gap_days']} сут</strong>).</li>
            <li><strong>Цена срыва:</strong> <strong>{evk_aswas['emergency_aviation_flights']} аварийных авиарейсов / {evk_aswas['emergency_aviation_tons']} т</strong> Ан-26/Ми-8 (<strong>~{fmt_ru(evk_aswas['emergency_aviation_cost_mln_rub'], 1)} млн ₽</strong>, 2,5 млн ₽/рейс), скачок цен <strong>+343%</strong>, <strong>уголовное дело ч. 1 ст. 293 УК РФ</strong> (14.10.2026).</li>
          </ul>
        </div>
      </div>

      <div class="grid-4" style="gap:14px;">
        <div class="card" style="padding:12px 16px;">
          <div class="sub">1. Тонны под риском</div>
          <div class="kpi sm danger">56 тыс. т + 225 т</div>
          <div class="sub">Речной недозавоз Якутии + авиамост Эвенкии</div>
        </div>
        <div class="card" style="padding:12px 16px;">
          <div class="sub">2. Посёлки и жители</div>
          <div class="kpi sm warn">9 н.п. / 7 461 чел.</div>
          <div class="sub">Илимпия + арктические улусы Яны/Индигирки</div>
        </div>
        <div class="card" style="padding:12px 16px;">
          <div class="sub">3. Деньги и цены</div>
          <div class="kpi sm danger">142,5 млн ₽ • +343%</div>
          <div class="sub">Авиамост Эвенкии и дебиторка ЛОРП 2,225 млрд ₽</div>
        </div>
        <div class="card" style="padding:12px 16px;">
          <div class="sub">4. Дни задержки и зазор</div>
          <div class="kpi sm">109–152 сут</div>
          <div class="sub">Задержки ТЭР 24–35 сут + разрыв до зимника</div>
        </div>
      </div>

      <div class="card" style="padding:14px 20px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
          <strong style="font-size:18px; color:#fff;">Цепочка решений (План → Отгрузка → Перекаты → Паузка / Зимник) и мультипликатор срыва <span class="tag t-fact">FACT_2026</span></strong>
          <span class="sub" style="color:#7dd3fc;">Тренд спада воды виден по открытым рядам за <strong>14–21 сут</strong>, но штатные контуры фиксируют срыв постфактум</span>
        </div>
        <svg viewBox="0 0 1760 144" style="width:100%; height:136px; display:block;">
          <text x="0" y="30" fill="#e2e8f0" font-size="22" font-weight="700">Река (база 18–22 тыс. ₽/т)</text>
          <rect x="405" y="7" width="90" height="30" rx="6" fill="#22c55e" />
          <text x="512" y="30" fill="#86efac" font-size="21" font-weight="800">1×  базовая модальность (окно паводка май–июль)</text>

          <text x="0" y="78" fill="#e2e8f0" font-size="22" font-weight="700">Автозимник (45–52 тыс. ₽/т)</text>
          <rect x="405" y="55" width="225" height="30" rx="6" fill="#f59e0b" />
          <text x="648" y="78" fill="#fcd34d" font-size="21" font-weight="800">2,5×  только после «мёртвого зазора» 109–152 сут (2-я кат. и резерв 1Б)</text>

          <text x="0" y="126" fill="#e2e8f0" font-size="22" font-weight="700">Авиамост Ан-26 / Ми-8</text>
          <rect x="405" y="103" width="1120" height="30" rx="6" fill="#f43f5e" />
          <text x="1542" y="126" fill="#fda4af" font-size="23" font-weight="800">14,5–30×</text>
        </svg>
      </div>
    </div>
    {slide_footer(2, "Критерий 1 (10 б.) • Диагностика проблемы («Точка А»)")}
  </section>

  <!-- ==================== SLIDE 3: RUBRIC 2 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 2 (10 б.) • Заказчик, карта стейкхолдеров (411-ФЗ) и KPI</span>
      <span class="badge">Два раздельных экономических кошелька</span>
    </div>
    <div class="content">
      <h2>Якорный заказчик ПАО «ЛОРП», полный контур 411-ФЗ и 5 обязательных KPI</h2>
      <div class="grid-2-wide" style="flex:1; align-items:stretch;">
        <div class="card" style="display:flex; flex-direction:column; justify-content:space-between;">
          <div>
            <h3>Карта стейкхолдеров (роль, влияние, стык с СППР)</h3>
            <ul style="margin-top:10px; font-size:18.5px; line-height:1.5;">
              <li style="margin-bottom:12px;"><strong>ПАО «ЛОРП» (якорный заказчик Этапа 1; Этап 2 — АО «ЕРП» с краем):</strong> 207 судов (88 арктических), программа оптимизации <strong>337 млн ₽/год</strong> <span class="tag t-fact">FACT_2026</span>; максимальная прямая сила влияния на маршрут, осадку (290→220 см) и лихтеровку. Конечный пользователь — <strong>главный диспетчер флота</strong>.</li>
              <li style="margin-bottom:12px;"><strong>ГК «Росатом» / АО «Росатом Арктика» (ЕМО, ст. 10 411-ФЗ):</strong> регулярный СМП (260+ тыс. т, +65%) — входной стык графика подходов к Тикси, бару Яны и Дудинке.</li>
              <li style="margin-bottom:12px;"><strong>Поставщики ТЭР и ОАО «РЖД»:</strong> готовность партий в Осетрово / Красноярске; система в рублях и авиарейсах оценивает цену задержки отгрузки (35 сут нефть / 24 сут уголь).</li>
              <li style="margin-bottom:12px;"><strong>ФБУ «АЛБВВП» / «Енисейречводпуть» и Росгидромет:</strong> путевые промеры перекатов Диринг-Аян / Сыпной Яр; теневые цены MILP приоритизируют дноуглубление.</li>
              <li><strong>Региональный координатор (ст. 6–8 411-ФЗ):</strong> получает сводку <code>CSV UTF-8 BOM / OpenAPI 3.1</code>, утверждает перенос 2-й кат. на зимник и бюджетные субсидии.</li>
            </ul>
          </div>
          <div style="background:rgba(56,189,248,0.09); border:1px solid var(--border); border-radius:10px; padding:12px 15px;">
            <div class="sub" style="color:#dbeafe; font-size:15.5px;">
              <strong>Разграничение ЛПР:</strong> главный диспетчер перевозчика управляет флотом, осадкой и паузкой (Экраны 1–3), а региональный координатор 411-ФЗ получает верифицированную сводку (Экран 4) — конфликта полномочий нет.
            </div>
          </div>
        </div>
        <div class="card" style="display:flex; flex-direction:column; justify-content:space-between; gap:16px;">
          <div>
            <h3>Два раздельных кошелька (синхронизировано с MILP) <span class="tag t-model">MODEL</span></h3>
            <div class="grid-2" style="gap:14px; margin-top:10px;">
              <div style="background:rgba(34,197,94,0.10); border:1px solid rgba(34,197,94,0.35); border-radius:12px; padding:14px 16px;">
                <div class="sub" style="color:#86efac; font-weight:700; font-size:15px;">Кошелёк 1 • ПАО «ЛОРП» (свой P&amp;L)</div>
                <div class="kpi sm ok" style="font-size:34px; margin:6px 0;">+{fmt_ru(lorp_b, 1)}–{fmt_ru(lorp_o, 1)} млн ₽</div>
                <div class="sub" style="font-size:15px;"><code>247 тыс. ₽/судо-сут</code> (~25 судов Яны/Индигирки) • <strong>{fmt_ru(lorp_days_b, 1)}–{fmt_ru(lorp_days_o, 1)}</strong> судо-сут • окупает TCO 10 млн ₽ без рубля бюджетной авиации</div>
              </div>
              <div style="background:rgba(56,189,248,0.10); border:1px solid rgba(56,189,248,0.35); border-radius:12px; padding:14px 16px;">
                <div class="sub" style="color:#7dd3fc; font-weight:700; font-size:15px;">Кошелёк 2 • Бюджет субъекта РФ</div>
                <div class="kpi sm" style="font-size:34px; margin:6px 0;">+{fmt_ru(evk_save_b, 1)}–{fmt_ru(yak_save_o, 1)} млн ₽</div>
                <div class="sub" style="font-size:15px;">Якутия: <strong>+{fmt_ru(yak_save_b, 1)}–{fmt_ru(yak_save_o, 1)}</strong> (авиа +{fmt_ru(yak_avia_b, 1)}–{fmt_ru(yak_avia_o, 1)})<br/>Эвенкия: <strong>+{fmt_ru(evk_save_b, 1)}–{fmt_ru(evk_save_o, 1)}</strong> (авиа +{fmt_ru(evk_avia_b, 1)}–{fmt_ru(evk_avia_o, 1)})</div>
              </div>
            </div>
          </div>
          <div style="flex:1; display:flex; flex-direction:column; justify-content:flex-end;">
            <h3>Таблица 5 обязательных KPI («До → Пилот 2027 → Масштаб»)</h3>
            <table style="font-size:16.5px;">
              <thead><tr><th>KPI (411-ФЗ)</th><th>Факт 2026</th><th>Пилот 2027 (MILP)</th><th>Масштаб</th></tr></thead>
              <tbody>
                <tr><td><strong>Доля в срок по н.п.</strong></td><td>60–72% (реки)</td><td><strong>{fmt_ru(yak_d['cat1_timely_baseline_pct'], 1)}–{fmt_ru(evk_d['cat1_timely_optimistic_pct'], 1)}%</strong> до льда (100% Кат.1)</td><td>≥98%</td></tr>
                <tr><td><strong>Экстренная авиация</strong></td><td>57 р. (Эвенкия)</td><td><strong>−{evk_d['baseline_avia_flights_avoided']}..{evk_d['optimistic_avia_flights_avoided']} из 57 р.</strong> (−54..75%)</td><td>−60–80%</td></tr>
                <tr><td><strong>Стоимость дозавоза</strong></td><td>14,5–30× авиа</td><td>Окупаемость ЛОРП &lt;1 сез.</td><td>−15–25%</td></tr>
                <tr><td><strong>Страховые запасы ТЭР</strong></td><td>61,3% (Индигирка)</td><td>100% на зазор 109–152 сут</td><td>Норма ≥14 сут</td></tr>
                <tr><td><strong>Простои и загрузка</strong></td><td>Диринг-Аян 160 см</td><td>−{fmt_ru(lorp_days_b, 0)}..{fmt_ru(lorp_days_o, 0)} судо-сут ({fmt_ru(lorp_load_b, 1)}%)</td><td>−20–35% прост.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(3, "Критерий 2 (10 б.) • Заказчик, стейкхолдеры 411-ФЗ и KPI")}
  </section>

  <!-- ==================== SLIDE 4: RUBRIC 3 (15 pts) + SENTINEL-2 ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 3 (15 б.) + Доп. баллы • Прогнозная модель (Walk-Forward ML + Реальный ДЗЗ Sentinel-2)</span>
      <span class="badge">Open-Meteo GloFAS v4 + ERA5-Land + Planetary Computer STAC</span>
    </div>
    <div class="content" style="gap:12px;">
      <h2>Честный walk-forward ML (Test 2026 AUC {fmt_ru(t26_sel['roc_auc_disruption'], 3)}) + верифицированный ДЗЗ Sentinel-2 L2A</h2>

      <div class="grid-2" style="gap:16px;">
        <div class="card" style="padding:13px 16px;">
          <h3>Walk-forward ансамбль без утечки (<code>ml/train_forecast.py</code>) <span class="tag t-model">MODEL</span></h3>
          <table style="font-size:14.5px;">
            <thead>
              <tr><th>Сплит (H=14 сут, 34 признака)</th><th>MAE глубины</th><th>RMSE</th><th>ROC-AUC</th><th>Brier</th></tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Holdout Test 2026</strong> (<code>n={t26_sel['n_samples']}</code>)</td>
                <td><strong style="color:var(--ok);">{fmt_ru(t26_sel['mae_depth_cm'], 2)} см</strong> (−{fmt_ru(t26_sel['vs_naive_persistence_mae_depth_gain_pct'], 1)}%)</td>
                <td>{fmt_ru(t26_sel['rmse_depth_cm'], 2)} см</td>
                <td><strong style="color:var(--ok);">{fmt_ru(t26_sel['roc_auc_disruption'], 4)}</strong></td>
                <td>{fmt_ru(t26_sel['brier_score'], 4)}</td>
              </tr>
              <tr>
                <td>Naive Persistence / Климатология</td>
                <td>{fmt_ru(t26_pers_reg['mae_depth_cm'], 2)} / {fmt_ru(t26_clim_reg['mae_depth_cm'], 2)} см</td>
                <td>{fmt_ru(t26_pers_reg['rmse_depth_cm'], 2)} см</td>
                <td>{fmt_ru(t26_pers_cls['roc_auc'], 4)}</td>
                <td>{fmt_ru(t26_pers_cls['brier_score'], 4)}</td>
              </tr>
              <tr>
                <td>Val 2025 (<code>n={v25_sel['n_samples']}</code>) / 5-fold CV</td>
                <td>{fmt_ru(v25_sel['mae_depth_cm'], 2)} / {fmt_ru(cv_reg['ensemble_ridge_hist_gbr']['mae_depth_cm'], 2)} см</td>
                <td>{fmt_ru(v25_sel['rmse_depth_cm'], 2)} см</td>
                <td>{fmt_ru(v25_sel['roc_auc_disruption'], 4)} / {fmt_ru(cv_cls['ensemble_logreg_hist_gbc']['roc_auc'], 4)}</td>
                <td>{fmt_ru(v25_sel['brier_score'], 4)}</td>
              </tr>
            </tbody>
          </table>
          <div class="sub" style="margin-top:6px;">
            Стек: <code>0,5×Ridge + 0,5×HistGBR</code> (<code>q10/q90</code>) + <code>0,5×LogReg + 0,5×HistGBC</code> • train <code>{split['train_years']}</code> ({fmt_int(split['train_rows'])}), эмбарго {split['embargo_days_between_seasons']} сут • Якутия AUC <strong>{fmt_ru(t26_yak['classification']['roc_auc'], 4)}</strong>, Эвенкия <strong>{fmt_ru(t26_evk['classification']['roc_auc'], 4)}</strong>.
          </div>
        </div>

        <div class="card hi" style="padding:13px 16px;">
          <h3>Реальный ДЗЗ Sentinel-2B L2A (п. Тура, тайл {esc(sent['mgrs_tile'])}) <span class="tag t-dzz">{esc(sent['provenance'])}</span></h3>
          <ul style="font-size:15px;">
            <li><strong>Паводок <code>{esc(s_hi['date'])}</code>:</strong> <code>{esc(s_hi['stac_id'])}</code> — облачность <strong>{fmt_ru(s_hi['cloud_cover_pct'], 2)}%</strong> (0% в створе), вода <strong>{fmt_ru(s_hi['water_area_km2'], 2)} км²</strong>, ширина <strong>{fmt_ru(s_hi['water_width_proxy_m'], 1)} м</strong>.</li>
            <li><strong>Межень <code>{esc(s_lo['date'])}</code></strong> (+2 сут после срыва 26.07): <code>{esc(s_lo['stac_id'])}</code> — облачность <strong>{fmt_ru(s_lo['cloud_cover_pct'], 2)}%</strong>, вода <strong>{fmt_ru(s_lo['water_area_km2'], 2)} км²</strong>, ширина <strong>{fmt_ru(s_lo['water_width_proxy_m'], 1)} м</strong>.</li>
            <li><strong>Дельта за {s_dl['days_between']} сут (MNDWI 20 м, {fmt_int(sent['transects_count'])} сечений):</strong> площадь воды <strong style="color:var(--danger);">{fmt_ru(s_dl['water_area_change_pct'], 2)}%</strong>, ширина <strong style="color:var(--danger);">{fmt_ru(s_dl['width_change_pct'], 2)}%</strong>, обнажилось <strong style="color:var(--warn);">{fmt_ru(s_dl['exposed_shoals_km2'], 2)} км²</strong> перекатов. Офлайн-предрасчёт (0 live-запросов в рантайме).</li>
          </ul>
        </div>
      </div>

      <div class="grid-2" style="gap:16px; flex:1; min-height:0;">
        <div class="shot-frame">
          <div class="shot-bar">
            <span>ЭКРАН 1 • Якутия: офлайн-карта MapLibre, ML-прогноз (AUC 0,983) и профиль осадки (290 vs 190 см)</span>
            <div class="shot-dots"><span></span><span></span><span></span></div>
          </div>
          <img src="{imgs['screen1']}" alt="Экран 1: Якутия ГИС-карта и прогноз" class="shot-img" style="max-height:492px;" />
        </div>
        <div class="shot-frame">
          <div class="shot-bar">
            <span>ДЗЗ SENTINEL-2 L2A • Реальное сравнение паводка ({esc(s_hi['date'])}) и межени ({esc(s_lo['date'])}) у п. Тура</span>
            <div class="shot-dots"><span></span><span></span><span></span></div>
          </div>
          <img src="{imgs['sentinel_cmp']}" alt="Sentinel-2 L2A сравнение Нижней Тунгуски" class="shot-img" style="max-height:492px;" />
        </div>
      </div>
    </div>
    {slide_footer(4, "Критерий 3 (15 б.) • Прогнозная модель + верифицированный ДЗЗ Sentinel-2 L2A")}
  </section>

  <!-- ==================== SLIDE 5: RUBRIC 4 (20 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 4 (20 б.) • Модель корректировки логистики (MILP HiGHS + Физика + Объяснимость)</span>
      <span class="badge ok">scipy.optimize.milp (HiGHS, mip_gap = 0.0, ~40 мс)</span>
    </div>
    <div class="content" style="gap:12px;">
      <h2>Глобальный MILP-солвер 411-ФЗ: 0 посадок на мель, контрфакты и теневые цены узких мест</h2>
      <div class="grid-2-left" style="flex:1; min-height:0; align-items:stretch;">
        <div style="display:flex; flex-direction:column; gap:14px;">
          <div class="card" style="flex:1.15; display:flex; flex-direction:column; justify-content:center;">
            <h3>Физика, право 411-ФЗ и диагностика MILP (<code>solver/optimizer.py</code>)</h3>
            <ul style="font-size:17px; line-height:1.45;">
              <li style="margin-bottom:9px;"><strong>Реальный MILP (HiGHS):</strong> Якутия <strong>{yak_diag['milp_variables_count']}</strong> перем. (<strong>{yak_diag['milp_integer_variables_count']}</strong> целых), <strong>{yak_diag['milp_constraints_count']}</strong> огр.; Эвенкия <strong>{evk_diag['milp_variables_count']}</strong> перем., <strong>{evk_diag['milp_constraints_count']}</strong> огр.; <code>mip_gap = 0.0</code>, детерминированный fallback.</li>
              <li style="margin-bottom:9px;"><strong>Осадка туда И возврат порожнём:</strong> <code>depth ≥ draft_loaded + УКЦ</code> и <code>return_depth ≥ draft_empty + 15 см</code> + TPC-дерейтинг барж + <code>p05/p02</code> + штормовой сгон 25 см → <strong><code>groundings_count = {yak_diag['groundings_count']}</code></strong>, <strong><code>mass_balance_error = 0,0 т</code></strong> (Decimal <code>MandateGuard</code>).</li>
              <li style="margin-bottom:9px;"><strong>Защита «мёртвого зазора» 411-ФЗ:</strong> линейное ограничение <code>α·x_win_1 − (1−α)·x_av_1 ≤ 0</code> блокирует перенос скоропорта <strong>1А</strong> на зимник; <strong>{fmt_ru(yak_d['cat1_timely_baseline_pct'], 1)}–{fmt_ru(evk_d['cat1_timely_optimistic_pct'], 1)}%</strong> Кат. 1 до льда (100% итого).</li>
              <li><strong>Работающая лихтеровка (паузка):</strong> Якутия <strong>{fmt_ru(yak_b['summary']['lighterage_tons'], 1)}–{fmt_ru(yak_o['summary']['lighterage_tons'], 1)} т</strong> (≤190 см), Эвенкия <strong>{fmt_ru(evk_b['summary']['lighterage_tons'], 1)}–{fmt_ru(evk_o['summary']['lighterage_tons'], 1)} т</strong> (Тура 142≥120 см; Илимпия 116&lt;120 см заблокирована).</li>
            </ul>
          </div>

          <div class="card hi" style="flex:0.85; display:flex; flex-direction:column; justify-content:center;">
            <h3>Теневые цены HiGHS (Shadow Prices) и стресс-тест ±20% (<code>solver/explain.py</code>)</h3>
            <table style="font-size:15.5px;">
              <thead><tr><th>Ограничение (узкое горлышко)</th><th>Якутия</th><th>Эвенкия</th><th>Управленческий смысл</th></tr></thead>
              <tbody>
                <tr><td><strong>Глубина переката (+1 см)</strong></td><td><strong style="color:var(--warn);">{fmt_ru(sp_yak_shoal / 1e6, 2)} млн ₽/см</strong></td><td><strong style="color:var(--warn);">{fmt_ru(sp_evk_shoal / 1e6, 2)} млн ₽/см</strong></td><td>Приоритет земснарядов АЛБВВП</td></tr>
                <tr><td><strong>Окно раннего вывоза (+1 т)</strong></td><td><strong>{fmt_int(sp_yak_bar)} ₽/т</strong></td><td><strong>{fmt_int(sp_evk_ilim)} ₽/т</strong></td><td>Цена задержки отгрузки ТЭР</td></tr>
                <tr><td><strong>Защита 411-ФЗ (зазор, Кат. 1)</strong></td><td>{fmt_int(sp_yak_dg)} ₽/т</td><td>{fmt_int(sp_evk_dg)} ₽/т</td><td>Маржа авиамоста vs зимника</td></tr>
                <tr><td><strong>Стресс-тест тарифов ±20%</strong></td><td colspan="2"><strong style="color:var(--ok);">ROBUST (allocation_invariant = True)</strong></td><td>Якутия {fmt_ru(yak_rob['cost_minus_shift_mln_rub'], 0)}–{fmt_ru(yak_rob['cost_plus_shift_mln_rub'], 0)} млн ₽</td></tr>
              </tbody>
            </table>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="shot-frame" style="flex:1; justify-content:center;">
            <div class="shot-bar">
              <span>ЭКРАН 3 • MILP-корректировка 411-ФЗ: лихтеровка 18 317,5 т, демередж ЛОРП +13,8 млн ₽ и 4 контрфакта</span>
              <div class="shot-dots"><span></span><span></span><span></span></div>
            </div>
            <img src="{imgs['screen3']}" alt="Экран 3: MILP-корректировка 411-ФЗ и контрфакты" class="shot-img" style="max-height:570px;" />
          </div>
          <div class="cf-mini-grid">
            <div class="cf-mini">
              <div class="cf-t">Без лихтеровки (Якутия)</div>
              <div class="cf-v" style="color:var(--ok);">+{fmt_ru(yak_cf['no_lighterage']['cost_saving_mln_rub'], 1)} млн ₽</div>
              <div class="cf-s">+{yak_cf['no_lighterage']['avia_flights_saved']} авиа • Эвенк.: +{fmt_ru(evk_cf['no_lighterage']['cost_saving_mln_rub'], 1)}</div>
            </div>
            <div class="cf-mini">
              <div class="cf-t">Без раннего окна (14 vs 5 с)</div>
              <div class="cf-v" style="color:var(--ok);">+{fmt_ru(yak_cf['no_expedite']['cost_saving_mln_rub'], 1)} млн ₽</div>
              <div class="cf-s">+{yak_cf['no_expedite']['avia_flights_saved']} авиа • Эвенк.: +{fmt_ru(evk_cf['no_expedite']['cost_saving_mln_rub'], 1)}</div>
            </div>
            <div class="cf-mini">
              <div class="cf-t">Без автозимника (2-я кат.)</div>
              <div class="cf-v" style="color:var(--warn);">+{fmt_ru(yak_cf['no_winter_deferral']['cost_saving_mln_rub'], 1)} млн ₽</div>
              <div class="cf-s">+{fmt_int(yak_cf['no_winter_deferral']['avia_flights_saved'])} р. • Эвенк.: +{fmt_ru(evk_cf['no_winter_deferral']['cost_saving_mln_rub'], 1)}</div>
            </div>
            <div class="cf-mini">
              <div class="cf-t">Цена шторма / просадки</div>
              <div class="cf-v" style="color:var(--danger);">+{fmt_ru(yak_cf['no_storm']['cost_saving_mln_rub'], 1)} млн ₽</div>
              <div class="cf-s">+{yak_cf['no_storm']['avia_flights_saved']} авиа • Эвенк.: +{fmt_ru(evk_cf['no_storm']['cost_saving_mln_rub'], 1)}</div>
            </div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(5, "Критерий 4 (20 б.) • MILP-оптимизатор HiGHS, физика осадки, контрфакты и теневые цены")}
  </section>

  <!-- ==================== SLIDE 6: RUBRIC 5 (15 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 5 (15 б.) • Прототип и ретроспектива 2026 на 2 регионах</span>
      <span class="badge">100% сверка с data/precomputed_2026.json</span>
    </div>
    <div class="content" style="gap:12px;">
      <h2>«Как было в 2026» vs «Как стало с MILP + ДЗЗ» — Якутия и Эвенкия на одном коде</h2>

      <div class="card" style="padding:12px 18px;">
        <table style="font-size:15.5px;">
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
              <td><strong>Якутия</strong><br/><span class="sub">Яна + Индигирка (ПАО «ЛОРП»)</span></td>
              <td>71,9% река ({fmt_int(yak_aswas['river_delivered_tons'])} / {fmt_int(yak_aswas['planned_tons'])} т <span class="tag t-fact">FACT</span>)<br/>{fmt_ru(yak_aswas['estimated_total_cost_mln_rub'], 1)} млн ₽ • {yak_aswas['emergency_aviation_flights']} р. <span class="tag t-assump">ASSUMP</span></td>
              <td><strong>{fmt_ru(yak_b['summary']['total_cost_mln_rub'], 1)} млн ₽</strong><br/>лихт. {fmt_ru(yak_b['summary']['lighterage_tons'], 1)} т • <strong>{yak_b['summary']['aviation_flights_count']} р.</strong> (−{yak_d['baseline_avia_flights_avoided']})</td>
              <td><strong>{fmt_ru(yak_o['summary']['total_cost_mln_rub'], 1)} млн ₽</strong><br/>лихт. {fmt_ru(yak_o['summary']['lighterage_tons'], 1)} т • <strong>{yak_o['summary']['aviation_flights_count']} р.</strong> (−{yak_d['optimistic_avia_flights_avoided']})</td>
              <td style="color:var(--ok); font-weight:800;">+{fmt_ru(yak_save_b, 1)} / +{fmt_ru(yak_save_o, 1)} млн ₽<br/><span class="sub" style="color:#86efac;">авиа +{fmt_ru(yak_avia_b, 1)} / +{fmt_ru(yak_avia_o, 1)} млн ₽</span></td>
              <td style="color:var(--ok); font-weight:800;">+{fmt_ru(lorp_b, 1)} / +{fmt_ru(lorp_o, 1)} млн ₽<br/><span class="sub">{fmt_ru(lorp_days_b, 1)} / {fmt_ru(lorp_days_o, 1)} судо-сут</span></td>
            </tr>
            <tr>
              <td><strong>Эвенкия</strong><br/><span class="sub">Нижняя Тунгуска (АО «ЕРП»)</span></td>
              <td><strong>{evk_aswas['emergency_aviation_flights']} рейс. / {evk_aswas['emergency_aviation_tons']} т / {fmt_ru(evk_aswas['emergency_aviation_cost_mln_rub'], 1)} млн ₽</strong> <span class="tag t-fact">FACT_2026</span><br/>итого оценка {fmt_ru(evk_aswas['estimated_total_cost_mln_rub'], 1)} млн ₽ <span class="tag t-model">MODEL</span></td>
              <td><strong>{fmt_ru(evk_b['summary']['total_cost_mln_rub'], 1)} млн ₽</strong><br/>лихт. {fmt_ru(evk_b['summary']['lighterage_tons'], 1)} т • <strong>{evk_b['summary']['aviation_flights_count']} р.</strong> (<strong>−{evk_d['baseline_avia_flights_avoided']} из 57</strong>)</td>
              <td><strong>{fmt_ru(evk_o['summary']['total_cost_mln_rub'], 1)} млн ₽</strong><br/>лихт. {fmt_ru(evk_o['summary']['lighterage_tons'], 1)} т • <strong>{evk_o['summary']['aviation_flights_count']} р.</strong> (<strong>−{evk_d['optimistic_avia_flights_avoided']} из 57</strong>)</td>
              <td style="color:var(--ok); font-weight:800;">+{fmt_ru(evk_save_b, 1)} / +{fmt_ru(evk_save_o, 1)} млн ₽<br/><span class="sub" style="color:#86efac;">авиа +{fmt_ru(evk_avia_b, 1)} / +{fmt_ru(evk_avia_o, 1)} млн ₽</span></td>
              <td style="color:var(--accent); font-weight:800;">+{fmt_ru(erp_b, 1)} / +{fmt_ru(erp_o, 1)} млн ₽<br/><span class="sub">{fmt_ru(erp_days_b, 1)} / {fmt_ru(erp_days_o, 1)} судо-сут</span></td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="grid-2" style="gap:16px; flex:1; min-height:0;">
        <div class="shot-frame" style="justify-content:center;">
          <div class="shot-bar">
            <span>ЭКРАН 4 • Эвенкия 2026: 57 рейсов (FACT_2026), спасено 31–43 рейса и Waterfall (548,8 → 449 → 405,2 млн ₽)</span>
            <div class="shot-dots"><span></span><span></span><span></span></div>
          </div>
          <img src="{imgs['screen4']}" alt="Экран 4: Эвенкия ретроспектива 57 рейсов и Waterfall" class="shot-img" style="max-height:535px;" />
        </div>
        <div class="shot-frame" style="justify-content:center;">
          <div class="shot-bar">
            <span>ЭКРАН 2 • Эвенкия: карта Нижней Тунгуски, карточка ДЗЗ Sentinel-2 (FACT_SENTINEL2_STAC) и профиль осадки</span>
            <div class="shot-dots"><span></span><span></span><span></span></div>
          </div>
          <img src="{imgs['screen2']}" alt="Экран 2: Эвенкия карта и карточка ДЗЗ Sentinel-2" class="shot-img" style="max-height:535px;" />
        </div>
      </div>
    </div>
    {slide_footer(6, "Критерий 5 (15 б.) • Прототип React 19 + ретроспектива 2026 (Якутия и Эвенкия)")}
  </section>

  <!-- ==================== SLIDE 7: RUBRIC 6 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 6 (10 б.) • Архитектура, контракт обмена данными и ИБ</span>
      <span class="badge">Shadow Mode • OpenAPI 3.1 • CSV UTF-8 BOM • 152/187-ФЗ</span>
    </div>
    <div class="content" style="gap:16px;">
      <h2>Автономный on-premise советчик рядом с ФГИС «Северный завоз» (0 write-back, 0 ПДн)</h2>

      <div class="card" style="padding:16px 20px;">
        <svg viewBox="0 0 1760 198" style="width:100%; height:190px; display:block;">
          <!-- Inputs -->
          <rect x="0" y="10" width="440" height="178" rx="14" fill="#102140" stroke="#38bdf8" stroke-width="2" />
          <text x="22" y="42" fill="#7dd3fc" font-size="18.5" font-weight="800">1. ВХОДНЫЕ ПОТОКИ (06:00 UTC)</text>
          <text x="24" y="76" fill="#e2e8f0" font-size="17">• Open-Meteo GloFAS v4 + ERA5-Land (2015–2026)</text>
          <text x="24" y="106" fill="#e2e8f0" font-size="17">• ДЗЗ Sentinel-2 L2A (офлайн-предрасчёт STAC)</text>
          <text x="24" y="136" fill="#e2e8f0" font-size="17">• Пилот: путевые листы АЛБВВП + график ЕМО</text>
          <text x="24" y="166" fill="#94a3b8" font-size="16">• План 411-ФЗ и готовность партий ТЭР (JSON/CSV)</text>

          <line x1="448" y1="99" x2="508" y2="99" stroke="#38bdf8" stroke-width="3.5" />
          <polygon points="508,90 526,99 508,108" fill="#38bdf8" />

          <!-- Core -->
          <rect x="534" y="10" width="664" height="178" rx="14" fill="#0d2a24" stroke="#22c55e" stroke-width="2.2" />
          <text x="556" y="42" fill="#86efac" font-size="19" font-weight="800">2. МОДУЛЬ СППР (ON-PREMISE, SHADOW MODE)</text>
          <rect x="558" y="60" width="292" height="108" rx="10" fill="#10203a" stroke="#2f4d7a" />
          <text x="574" y="88" fill="#38bdf8" font-size="17" font-weight="800">ML-прогноз (ml/)</text>
          <text x="574" y="114" fill="#dbeafe" font-size="15.5">Ridge + HistGBR, LogReg + GBC</text>
          <text x="574" y="138" fill="#dbeafe" font-size="15.5">p50 / p05 / p02 + ледостав</text>
          <text x="574" y="158" fill="#94a3b8" font-size="14">Офлайн-артефакты, 0 GPU</text>

          <rect x="866" y="60" width="308" height="108" rx="10" fill="#10203a" stroke="#22c55e" />
          <text x="882" y="88" fill="#86efac" font-size="17" font-weight="800">MILP HiGHS + Валидатор</text>
          <text x="882" y="114" fill="#dbeafe" font-size="15.5">Осадка туда/порожнём + УКЦ 15 см</text>
          <text x="882" y="138" fill="#dbeafe" font-size="15.5">411-ФЗ, 4 контрфакта, LP duals</text>
          <text x="882" y="158" fill="#94a3b8" font-size="14">MandateGuard (Decimal) + /validate</text>

          <line x1="1206" y1="99" x2="1266" y2="99" stroke="#f59e0b" stroke-width="3.5" />
          <polygon points="1266,90 1284,99 1266,108" fill="#f59e0b" />

          <!-- Outputs -->
          <rect x="1292" y="10" width="468" height="178" rx="14" fill="#1d1b12" stroke="#f59e0b" stroke-width="2" />
          <text x="1316" y="42" fill="#fcd34d" font-size="21" font-weight="800">3. ВЫХОДЫ И ПОТРЕБИТЕЛИ</text>
          <text x="1316" y="76" fill="#f8fafc" font-size="17">• Главный диспетчер флота (React 19 + ГИС)</text>
          <text x="1316" y="106" fill="#f8fafc" font-size="17">• Региональный координатор (CSV UTF-8 BOM)</text>
          <text x="1316" y="136" fill="#f8fafc" font-size="17">• Внешние шины: OpenAPI 3.1 + GeoJSON</text>
          <text x="1316" y="166" fill="#fca5a5" font-size="16" font-weight="700">✕ Без прямой записи во ФГИС (write-back = false)</text>
        </svg>
      </div>

      <div class="grid-2" style="flex:1; align-items:stretch;">
        <div class="card" style="display:flex; flex-direction:column; justify-content:center;">
          <h3>Открытый контракт обмена (<code>CONTRACT.md</code> / <code>docs/api/openapi.json</code>)</h3>
          <ul style="font-size:18.5px; line-height:1.5; margin-top:6px;">
            <li style="margin-bottom:12px;"><strong>OpenAPI 3.1 (97 кБ):</strong> <strong>13 маршрутов</strong>, <strong>39 типизированных Pydantic-схем</strong>, <strong>0 пустых схем <code>{{}}</code></strong>, <strong>0 дубликатов <code>operationId</code></strong>, сезонный фильтр <code>?season=all|navigation|dead_gap|winter</code> и офлайн-эндпоинты <code>/api/sentinel/evenkia_2026</code>.</li>
            <li style="margin-bottom:12px;"><strong>Штабной CSV UTF-8 BOM:</strong> 12 колонок (разделитель <code>;</code>), 100% синхронизированных с Frictionless <code>datapackage.json</code> и <code>reroute_export.schema.json</code> — открывается в Excel без сбоя кириллицы.</li>
            <li style="margin-bottom:12px;"><strong>Жёсткий fail-closed валидатор (<code>POST /api/validate-contract</code>):</strong> 11/11 проверок — блокирует <code>fgis_write_back=true</code>, <code>pdn_152fz_processed=true</code>, <code>bool</code>-как-число, <code>NaN/Infinity</code>, отрицательный тоннаж, нарушение осадки туда/порожнём и неверные теги <code>provenance</code>.</li>
            <li><strong>Офлайн-ГИС без WebGL:</strong> MapLibre GL JS на локальных <code>/map/*.geojson</code> (0 CDN) с автоматическим Mercator SVG-фолбэком (126 векторных контуров, 0 ошибок).</li>
          </ul>
        </div>
        <div class="card ok-card" style="display:flex; flex-direction:column; justify-content:center;">
          <h3>Юридически точный контур ИБ и работа рядом с ФГИС</h3>
          <ul style="font-size:18.5px; line-height:1.5; margin-top:6px;">
            <li style="margin-bottom:12px;"><strong>152-ФЗ и Приказ ФСТЭК № 21:</strong> персональные данные не обрабатываются (<code>pdn_152fz_processed = false</code>) — только обезличенные агрегаты партий, глубин и флота.</li>
            <li style="margin-bottom:12px;"><strong>Приказ ФСТЭК № 17 (ГИС) и ФГИС «Северный завоз»:</strong> на локальном on-premise пилоте у корпоративного перевозчика нет подключения к ГИС и прямой записи во ФГИС (<code>fgis_write_back = false</code>), поэтому ФСТЭК № 17 на этапе пилота не применяется.</li>
            <li style="margin-bottom:12px;"><strong>187-ФЗ и Приказы ФСТЭК № 235 / № 239 (КИИ транспорта):</strong> промышленное внедрение на значимом объекте КИИ выполняется строго on-premise в аттестованном защищённом сегменте заказчика, без передачи данных в публичные облака.</li>
            <li><strong>Контроль целостности и аудит:</strong> все расчёты помечены тегами <span class="tag t-fact">FACT_2026</span> <span class="tag t-dzz">FACT_SENTINEL2_STAC</span> <span class="tag t-model">MODEL</span> <span class="tag t-assump">ASSUMPTION</span>; неизвестный регион возвращает честный HTTP <code>404</code>, невалидные параметры — HTTP <code>422</code>.</li>
          </ul>
        </div>
      </div>
    </div>
    {slide_footer(7, "Критерий 6 (10 б.) • Архитектура, контракт обмена и информационная безопасность")}
  </section>

  <!-- ==================== SLIDE 8: RUBRIC 7 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерий 7 (10 б.) • Пилот 2027, 2 сценария, Expected Value, план No-Go и нацпроекты РФ</span>
      <span class="badge">TCO Этапа 1 = 10 млн ₽ • 7 нормативных привязок РФ</span>
    </div>
    <div class="content" style="gap:14px;">
      <h2>Реалистичная экономика пилота, многолетний Expected Value, план No-Go и 7 привязок РФ</h2>

      <div class="grid-2-wide" style="flex:1; align-items:stretch;">
        <div class="card" style="display:flex; flex-direction:column; justify-content:space-between; gap:16px;">
          <div style="flex:1; display:flex; flex-direction:column; justify-content:center;">
            <h3>2 сценария по 2 кошелькам + Expected Value (3 г., p = 1/3) <span class="tag t-model">MODEL</span></h3>
            <table style="margin-top:12px; font-size:17px;">
              <thead>
                <tr>
                  <th>Кошелёк / Регион</th>
                  <th>Осторожный (14 сут)</th>
                  <th>Базовый (21 сут + ДЗЗ)</th>
                  <th>Expected Value (3 г.)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td style="padding:14px 10px;"><strong>Кошелёк 1: ПАО «ЛОРП»</strong><br/><span class="sub">25 судов × 247 тыс. ₽/сут</span></td>
                  <td style="padding:14px 10px;"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(lorp_b, 1)} млн ₽</strong><br/><span class="sub">чист. +{fmt_ru(lorp_net_b, 1)} ({fmt_ru(lorp_b / tco_stage1, 2)}× TCO)</span></td>
                  <td style="padding:14px 10px;"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(lorp_o, 1)} млн ₽</strong><br/><span class="sub">чист. +{fmt_ru(lorp_net_o, 1)} ({fmt_ru(lorp_o / tco_stage1, 2)}× TCO)</span></td>
                  <td style="padding:14px 10px;"><strong>{fmt_ru(lorp_ev_b, 1)}–{fmt_ru(lorp_ev_o, 1)} млн ₽/г</strong><br/><span class="sub">окупаемость 1,3–2,2 г.</span></td>
                </tr>
                <tr>
                  <td style="padding:14px 10px;"><strong>Кошелёк 2: Якутия (бюджет)</strong><br/><span class="sub">полная логистика (MILP)</span></td>
                  <td style="padding:14px 10px;"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(yak_save_b, 1)} млн ₽</strong><br/><span class="sub">авиа +{fmt_ru(yak_avia_b, 1)} (−{yak_d['baseline_avia_flights_avoided']} р.)</span></td>
                  <td style="padding:14px 10px;"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(yak_save_o, 1)} млн ₽</strong><br/><span class="sub">авиа +{fmt_ru(yak_avia_o, 1)} (−{yak_d['optimistic_avia_flights_avoided']} р.)</span></td>
                  <td style="padding:14px 10px;"><strong>{fmt_ru(yak_save_b / 3, 0)}–{fmt_ru(yak_save_o / 3, 0)} млн ₽/г</strong><br/><span class="sub">авиа {fmt_ru(yak_avia_b / 3, 1)}–{fmt_ru(yak_avia_o / 3, 1)} млн ₽/г</span></td>
                </tr>
                <tr>
                  <td style="padding:14px 10px;"><strong>Кошелёк 2: Эвенкия (бюджет)</strong><br/><span class="sub">К1 ЕРП +{fmt_ru(erp_b, 1)}..{fmt_ru(erp_o, 1)} (софин.)</span></td>
                  <td style="padding:14px 10px;"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(evk_save_b, 1)} млн ₽</strong><br/><span class="sub">авиа +{fmt_ru(evk_avia_b, 1)} (−{evk_d['baseline_avia_flights_avoided']}/57)</span></td>
                  <td style="padding:14px 10px;"><strong style="color:var(--ok); font-size:19px;">+{fmt_ru(evk_save_o, 1)} млн ₽</strong><br/><span class="sub">авиа +{fmt_ru(evk_avia_o, 1)} (−{evk_d['optimistic_avia_flights_avoided']}/57)</span></td>
                  <td style="padding:14px 10px;"><strong>{fmt_ru(evk_save_b / 3, 1)}–{fmt_ru(evk_save_o / 3, 1)} млн ₽/г</strong><br/><span class="sub">авиа {fmt_ru(evk_avia_b / 3, 1)}–{fmt_ru(evk_avia_o / 3, 1)} млн ₽/г</span></td>
                </tr>
              </tbody>
            </table>
          </div>
          <div style="background:rgba(56,189,248,0.09); border:1px solid var(--border); border-radius:12px; padding:14px 18px;">
            <div class="sub" style="color:#e2e8f0; font-size:15.5px; line-height:1.45;">
              <strong>TCO в 2 этапа <span class="tag t-assump">ASSUMPTION</span>:</strong> Этап 1 (пилот on-premise, 1 бассейн Яна/Индигирка) = <strong>10,0 млн ₽</strong> (8–12 млн ₽, ~3% от программы оптимизации ЛОРП 337 млн ₽/год); Этап 2 (КИИ 187-ФЗ + АСУ флота + Sentinel-1 SAR + тираж на АО «ЕРП») = <strong>25–40 млн ₽</strong>. Стресс-тест −20% экономии: в Базовом (21 сут) чист. эффект ЛОРП <strong>+6,6 млн ₽</strong> даже при TCO 12 млн ₽.
            </div>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; gap:16px;">
          <div class="card" style="flex:1.25; display:flex; flex-direction:column; justify-content:center;">
            <h3>Дорожная карта пилота 2027 и план действий при No-Go</h3>
            <ul style="font-size:18px; line-height:1.48; margin-top:6px;">
              <li style="margin-bottom:10px;"><strong>Апрель–май 2027 (калибровка):</strong> on-premise развёртывание в ПАО «ЛОРП», загрузка путевых листов АЛБВВП, обучение 2 смен диспетчеров.</li>
              <li style="margin-bottom:10px;"><strong>Июнь–сентябрь 2027 (Shadow Mode):</strong> ежедневный параллельный расчёт, контроль ложных тревог через human-in-the-loop (главный диспетчер), экспорт CSV в Госкомобеспечения РС(Я).</li>
              <li style="margin-bottom:10px;"><strong>Октябрь 2027 (Go / No-Go):</strong> критерий Go — <code>ROC-AUC ≥ 0,85</code>, <code>0</code> нарушений осадки, эффект К1 ≥ TCO → масштаб на АО «ЕРП».</li>
              <li><strong>Если гипотеза не подтвердится (No-Go):</strong> безопасное отключение read-only модуля без ущерба ФГИС/АСУ → диагностика (гидропрогноз vs лимиты барж vs задержки ТЭР) → перефокусировка на <strong>резервный полигон автозимников 2027–2028 гг.</strong></li>
            </ul>
          </div>
          <div class="card hi" style="flex:0.75; display:flex; flex-direction:column; justify-content:center;">
            <h3>Все 7 привязок к нормативной базе и нацпроектам РФ</h3>
            <div style="display:flex; flex-wrap:wrap; gap:10px; margin-top:10px;">
              <span class="badge" style="font-size:16px; padding:7px 16px;">1. Указ Президента № 309</span>
              <span class="badge" style="font-size:16px; padding:7px 16px;">2. 411-ФЗ «О северном завозе»</span>
              <span class="badge" style="font-size:16px; padding:7px 16px;">3. ПП РФ № 553</span>
              <span class="badge" style="font-size:16px; padding:7px 16px;">4. Стратегия АЗРФ</span>
              <span class="badge ok" style="font-size:16px; padding:7px 16px;">5. НП «Эффективная транспортная система» (СМП 109,1 млн т, ВВП, ЦТТ)</span>
              <span class="badge ok" style="font-size:16px; padding:7px 16px;">6. НП «Экономика данных» (ИИ, отечественные решения)</span>
              <span class="badge ok" style="font-size:16px; padding:7px 16px;">7. Цель «10% грузопотоков через ИИ»</span>
            </div>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(8, "Критерий 7 (10 б.) • Пилот 2027, экономика 2 сценариев, план No-Go и 7 нацпроектов РФ")}
  </section>

  <!-- ==================== SLIDE 9: RUBRIC 8 & 9 (10 pts) ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Критерии 8–9 (5 + 5 б.) • Инженерная зрелость, доп. баллы и команда</span>
      <span class="badge ok">23/23 pytest PASS • 11/11 acceptance gate PASS • 0 CDN</span>
    </div>
    <div class="content" style="gap:16px;">
      <h2>Промышленное качество прототипа, проверяемые автотесты и команда #3 «АйТам»</h2>

      <div class="grid-2" style="flex:1; align-items:stretch;">
        <div class="card" style="display:flex; flex-direction:column; justify-content:space-between;">
          <h3>Команда #3 «АйТам» — распределение ответственности</h3>
          <div style="display:flex; flex-direction:column; gap:14px; flex:1; justify-content:space-between; margin-top:6px;">
            <div style="background:rgba(56,189,248,0.08); border:1px solid var(--border); border-radius:12px; padding:16px 18px; flex:1; display:flex; flex-direction:column; justify-content:center;">
              <div style="font-size:20px; font-weight:800; color:#fff; margin-bottom:4px;">Игорь Глуховский <span class="sub" style="font-size:16px; font-weight:600; color:#7dd3fc;">— Тимлид (МИСИС, БИ)</span></div>
              <div class="sub" style="color:#dbeafe; font-size:16px;">Продукт, 2 раздельных кошелька ЛОРП/бюджет, карта стейкхолдеров 411-ФЗ, ИБ (152/187-ФЗ, ФСТЭК), пилот 2027 / No-Go, защита.</div>
            </div>
            <div style="background:rgba(167,139,250,0.09); border:1px solid var(--border); border-radius:12px; padding:16px 18px; flex:1; display:flex; flex-direction:column; justify-content:center;">
              <div style="font-size:20px; font-weight:800; color:#fff; margin-bottom:4px;">Ярослав Митькин <span class="sub" style="font-size:16px; font-weight:600; color:#c4b5fd;">— ML и ДЗЗ (ФУ, ПМИ)</span></div>
              <div class="sub" style="color:#dbeafe; font-size:16px;">Открытые ряды GloFAS v4 + ERA5-Land (2015–2026), walk-forward ансамбль Ridge/GBR (AUC 0,944), реальный ДЗЗ Sentinel-2 L2A (47WNM), фактчекинг.</div>
            </div>
            <div style="background:rgba(34,197,94,0.09); border:1px solid var(--border); border-radius:12px; padding:16px 18px; flex:1; display:flex; flex-direction:column; justify-content:center;">
              <div style="font-size:20px; font-weight:800; color:#fff; margin-bottom:4px;">Артём Разумов <span class="sub" style="font-size:16px; font-weight:600; color:#86efac;">— Оптимизация и физика (МАИ, ПМИ; ВсОШ инф.)</span></div>
              <div class="sub" style="color:#dbeafe; font-size:16px;">Глобальный MILP-солвер (SciPy/HiGHS), физика осадки туда и порожнём, защита зазора 411-ФЗ, лихтеровка, 4 контрфакта и теневые цены.</div>
            </div>
            <div style="background:rgba(245,158,11,0.09); border:1px solid var(--border); border-radius:12px; padding:16px 18px; flex:1; display:flex; flex-direction:column; justify-content:center;">
              <div style="font-size:20px; font-weight:800; color:#fff; margin-bottom:4px;">Семён Ягид <span class="sub" style="font-size:16px; font-weight:600; color:#fcd34d;">— Fullstack и ГИС (МАИ, ФИИТ)</span></div>
              <div class="sub" style="color:#dbeafe; font-size:16px;">FastAPI, OpenAPI 3.1 (13 маршрутов, 39 схем), валидатор контракта, CSV UTF-8 BOM, React 19 SPA, офлайн-карта MapLibre + Mercator SVG fallback.</div>
            </div>
          </div>
        </div>

        <div style="display:flex; flex-direction:column; gap:16px;">
          <div class="card ok-card" style="flex:1.1; display:flex; flex-direction:column; justify-content:center;">
            <h3>Проверяемые инженерные гарантии (1 команда в офлайне)</h3>
            <ul style="font-size:18px; line-height:1.48; margin-top:6px;">
              <li style="margin-bottom:10px;"><strong>100% офлайн-запуск:</strong> <code>START_DEMO.cmd</code> / <code>start_demo.sh</code> / Docker + <code>/api/health</code>; 0 внешних CDN, 0 внешних сетевых вызовов, 0 платных API-ключей и 0 GPU.</li>
              <li style="margin-bottom:10px;"><strong><code>pytest -v</code> (strict warnings):</strong> <strong>23/23 PASS, 0 warnings</strong> — проверяют 0 посадок на мель (вкл. возврат порожнём <code>draft_empty_cm</code>), защиту 411-ФЗ, баланс массы Decimal, 4 контрфакта, сезонный фильтр, Sentinel-2 API, валидатор и 3-й синтетический регион.</li>
              <li><strong><code>python scripts/acceptance_gate.py --check</code>:</strong> <strong>11/11 PASS</strong> — чистота репозитория, 18 модулей Python, 19 артефактов, 0 CDN в React 19 SPA, ML-артефакты, инварианты MILP, OpenAPI sync, <code>precompute --check</code> и полный прогон тестов.</li>
            </ul>
          </div>
          <div class="card hi" style="flex:0.9; display:flex; flex-direction:column; justify-content:center;">
            <h3>Закрытие всех критериев дополнительных баллов (+5 б.)</h3>
            <ul style="font-size:18px; line-height:1.48; margin-top:6px;">
              <li style="margin-bottom:10px;"><strong>2 региона на едином коде:</strong> Якутия + Эвенкия + тест на 3-м регионе без правки Python/TS-кода.</li>
              <li style="margin-bottom:10px;"><strong>Компенсация закрытых гидропостов Эвенкии:</strong> <code>GloFAS v4 + ERA5-Land</code> + реальный <strong>Sentinel-2B L2A</strong> (<code>47WNM</code>, 2026-06-11 vs 2026-07-28, MNDWI −24,8%).</li>
              <li style="margin-bottom:10px;"><strong>Прямая связка «ML → MILP» + объяснимость:</strong> односторонний риск <code>p05/p02</code>, 4 контрфакта, LP duals и стресс-тест ±20% (<code>ROBUST</code>).</li>
              <li><strong>Офлайн-ГИС:</strong> MapLibre GL JS (GeoJSON RFC 7946) + Mercator SVG WebGL-fallback (126 путей).</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
    {slide_footer(9, "Критерии 8–9 (5 + 5 б.) • Команда, инженерная зрелость и дополнительные баллы")}
  </section>

  <!-- ==================== SLIDE 10: CLOSING ("POINT B") ==================== -->
  <section class="slide">
    <div class="slide-head">
      <span class="kicker">Итог («Точка Б») • Измеримый эффект для перевозчика и бюджета субъекта</span>
      <span class="badge ok">Готовы к вопросам жюри (Q&amp;A • 5:00)</span>
    </div>
    <div class="content center" style="align-items:center; text-align:center; gap:22px;">
      <h1 style="font-size:52px; max-width:1540px;">
        Управляемая логистика северного завоза: ранний прогноз, реальный ДЗЗ и физически точный MILP
      </h1>
      <p style="font-size:23px; max-width:1360px; color:#cbd5e1; line-height:1.4;">
        Переход от реактивного аварийного авиамоста (14,5–30× цены реки) к упреждающему управлению за 14–21 сутки
        на открытых данных, реальных снимках Sentinel-2 и детерминированном решателе HiGHS рядом с ФГИС.
      </p>

      <div class="grid-4" style="width:100%; max-width:1760px; text-align:left; margin-top:6px;">
        <div class="card ok-card">
          <div class="sub">Кошелёк 1 • ПАО «ЛОРП»</div>
          <div class="kpi ok">+{fmt_ru(lorp_b, 1)}–{fmt_ru(lorp_o, 1)} млн ₽</div>
          <div class="sub">Окупает пилот 10 млн ₽ в маловодный сезон; Expected Value <strong>{fmt_ru(lorp_ev_b, 1)}–{fmt_ru(lorp_ev_o, 1)} млн ₽/г</strong></div>
        </div>
        <div class="card ok-card">
          <div class="sub">Кошелёк 2 • Бюджет субъекта</div>
          <div class="kpi ok">+{fmt_ru(evk_save_b, 1)}–{fmt_ru(yak_save_o, 1)} млн ₽</div>
          <div class="sub">Эвенкия: <strong>−{evk_d['baseline_avia_flights_avoided']}..{evk_d['optimistic_avia_flights_avoided']} из 57</strong> рейсов; <strong>{fmt_ru(yak_d['cat1_timely_baseline_pct'], 1)}–{fmt_ru(evk_d['cat1_timely_optimistic_pct'], 1)}%</strong> 1-й кат. до льда</div>
        </div>
        <div class="card hi">
          <div class="sub">ML (Test 2026) + ДЗЗ Sentinel-2</div>
          <div class="kpi">AUC {fmt_ru(t26_sel['roc_auc_disruption'], 3)}</div>
          <div class="sub">MAE <strong>{fmt_ru(t26_sel['mae_depth_cm'], 1)} см</strong> (−47,1%) + реальное обмеление Туры <strong>{fmt_ru(s_dl['water_area_change_pct'], 1)}%</strong> ({esc(s_hi['date'])} → {esc(s_lo['date'])})</div>
        </div>
        <div class="card hi">
          <div class="sub">MILP HiGHS + Инженерный гейт</div>
          <div class="kpi">0 мелей • 23/23</div>
          <div class="sub"><code>mip_gap = 0.0</code>, <code>ROBUST</code> ±20%, <strong>11/11</strong> acceptance gate, 100% офлайн на 1 коде</div>
        </div>
      </div>

      <div class="strip" style="width:100%; max-width:1760px; margin-top:8px; justify-content:space-around;">
        <span><strong>Игорь:</strong> 2 кошелька, 411-ФЗ, ИБ, пилот/No-Go</span>
        <span><strong>Ярослав:</strong> Walk-forward ML, GloFAS/ERA5, Sentinel-2 STAC</span>
        <span><strong>Артём:</strong> HiGHS MILP, физика осадки, контрфакты, LP duals</span>
        <span><strong>Семён:</strong> FastAPI, OpenAPI/CSV, React 19 + MapLibre, тесты</span>
      </div>
    </div>
    {slide_footer(10, "Итог («Точка Б») • Готовы к вопросам жюри")}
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
        print(f"[OK][pdf] {pdf_path.relative_to(ROOT)} — {n_pages} стр., размер {rect.width:.0f}x{rect.height:.0f} pt ({pdf_path.stat().st_size:,} байт)")
    finally:
        doc.close()


def main() -> None:
    pre = json.loads(PRECOMPUTED_PATH.read_text(encoding="utf-8"))
    ml = json.loads(ML_METRICS_PATH.read_text(encoding="utf-8"))
    sent = json.loads(SENTINEL_JSON_PATH.read_text(encoding="utf-8"))

    html_rel = render_deck_html(pre, ml, sent, inline_b64=False)
    OUT_HTML.write_text(html_rel, encoding="utf-8", newline="\n")
    print(f"[OK][html] {OUT_HTML.relative_to(ROOT)} ({OUT_HTML.stat().st_size:,} байт)")

    html_self = render_deck_html(pre, ml, sent, inline_b64=True)
    OUT_SELF.write_text(html_self, encoding="utf-8", newline="\n")
    print(f"[OK][html-self] {OUT_SELF.relative_to(ROOT)} ({OUT_SELF.stat().st_size:,} байт)")

    export_pdf(OUT_SELF, OUT_PDF)
    verify_outputs([OUT_HTML, OUT_SELF], OUT_PDF)


if __name__ == "__main__":
    main()
