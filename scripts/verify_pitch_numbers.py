"""Programmatic Pitch & Documentation Numeric Parity Checker (DELEGATE-52 drift guard).

Dynamically extracts ground-truth figures from live data artifacts (zero hardcoded
expected answers) and verifies every cited metric across:
  - README.md
  - docs/README.md
  - docs/ECONOMICS_2_SCENARIOS.md
  - docs/DZZ_EVIDENCE_2026.md

Authoritative sources:
  - data/precomputed_2026.json
  - docs/assets/dzz/dzz_measurements_2026.csv (fallback: data/dzz_measurements_2026.csv)
  - docs/assets/dzz/dzz_summary_2026.json
  - data/sentinel_evenkia_2026.json
  - ml/artifacts/metrics_walkforward.json
  - data/sensitivity_grid_2026.json (optional enrichment for latency & bias sensitivity)
  - data/regions_2026.json (optional enrichment for tariff ratio / draft caps)

Usage:
    python scripts/verify_pitch_numbers.py
    python scripts/verify_pitch_numbers.py --strict
    python scripts/verify_pitch_numbers.py --json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT_DEFAULT = Path(__file__).resolve().parent.parent

# Regex patterns to mask non-metric tokens before numeric extraction
_SCENE_ID_RE = re.compile(r"\bS[12][A-Z]_[A-Z0-9_]+\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_RU_DATE_RE = re.compile(r"\b\d{2}\.\d{2}(?:\.\d{4})?\b")
_CODE_URL_RE = re.compile(r"https?://\S+")

# Full grouped Russian/English number matcher: supports spaces/NBSP/NNBSP thousands and '.' or ',' decimal.
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9_.,])"
    r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
    r"(?:[.,]\d+)?"
    r"(?![A-Za-zА-Яа-яЁё0-9_])"
)


@dataclass
class ParityCheck:
    doc: str
    check_id: str
    source: str
    expected: float | int | str
    tolerance: float
    matched_value: float | str | None
    line_no: int | None
    passed: bool
    detail: str


def _mask_non_metrics(text: str) -> str:
    """Replace dates, STAC scene IDs, and URLs with spaces of equal length so they never false-match."""
    cleaned = text
    for pat in (_SCENE_ID_RE, _CODE_URL_RE, _ISO_DATE_RE, _RU_DATE_RE):
        cleaned = pat.sub(lambda m: " " * len(m.group(0)), cleaned)
    return cleaned


def extract_numbers(text: str) -> list[tuple[float, str, bool]]:
    """Extract signed numeric tokens as (value, raw_token, is_integer_literal).

    Correctly distinguishes unary minus ('-24,78', '−32,4', '− 1,44') from numeric
    range dashes ('333,3–478,3', '28–42', '3,7–4,6').
    """
    masked = _mask_non_metrics(text)
    results: list[tuple[float, str, bool]] = []

    for m in _NUM_TOKEN_RE.finditer(masked):
        start, end = m.start(), m.end()
        raw = m.group(0)

        # Skip trailing fragment immediately adjacent to a decimal point
        if start > 0 and masked[start - 1] in ".,":
            continue
        if end + 1 < len(masked) and masked[end] in ".," and masked[end + 1].isdigit():
            continue

        norm = re.sub(r"[ \u00a0\u202f]", "", raw).replace(",", ".")
        try:
            mag = float(norm)
        except ValueError:
            continue

        # Inspect preceding sign while respecting numeric range hyphens/en-dashes
        j = start - 1
        while j >= 0 and masked[j] in " \u00a0\u202f`*~":
            j -= 1

        is_negative = False
        sign_prefix = ""
        if j >= 0 and masked[j] in "-\u2212\u2013":
            k = j - 1
            while k >= 0 and masked[k] in " \u00a0\u202f`*%":
                k -= 1
            preceded_by_digit = k >= 0 and masked[k].isdigit()
            if masked[j] in "-\u2212":
                # Hyphen-minus or Unicode minus not separating two numbers is unary minus
                is_negative = not preceded_by_digit
            elif masked[j] == "\u2013":
                # En-dash directly before number without preceding digit is unary negative
                is_negative = (j == start - 1) and not preceded_by_digit
            if is_negative:
                sign_prefix = masked[j]

        val = -mag if is_negative else mag
        is_int_lit = "." not in norm
        results.append((val, sign_prefix + raw, is_int_lit))

    return results


def _find_best_match(
    text: str,
    expected: float,
    tol: float,
    *,
    expect_int: bool = False,
    allow_abs: bool = False,
) -> tuple[bool, float | None, str | None]:
    """Find whether `expected` appears in `text` within `tol`, returning (ok, closest_val, raw_tok)."""
    tokens = extract_numbers(text)
    best_val: float | None = None
    best_raw: str | None = None
    best_err = math.inf

    for val, raw, is_int_lit in tokens:
        if expect_int and not is_int_lit:
            continue
        err = abs(val - expected)
        if allow_abs:
            err = min(err, abs(abs(val) - abs(expected)))
        if err < best_err:
            best_err = err
            best_val = val
            best_raw = raw
        if err <= tol + 1e-12:
            return True, val, raw

    return False, best_val, best_raw


def _find_line(lines: list[str], *needles: str) -> tuple[int | None, str]:
    """Find the first 1-based line containing all case-insensitive needles."""
    low_needles = [n.lower() for n in needles]
    for idx, line in enumerate(lines, start=1):
        ll = line.lower()
        if all(n in ll for n in low_needles):
            return idx, line
    return None, ""


def _shoal_shadow_price_mln(scenario_obj: dict[str, Any]) -> float:
    for item in scenario_obj.get("shadow_prices", []):
        if item.get("constraint_id") == "shoal_draft_bottleneck":
            return float(item["shadow_price_rub_per_unit"]) / 1_000_000.0
    raise KeyError("shoal_draft_bottleneck missing from shadow_prices")


def _cf_by_id(scenario_obj: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(c["id"]): c for c in scenario_obj.get("counterfactuals", [])}


def _resolve_dzz_csv_path(root: Path) -> Path | None:
    primary = root / "docs" / "assets" / "dzz" / "dzz_measurements_2026.csv"
    fallback = root / "data" / "dzz_measurements_2026.csv"
    if primary.is_file():
        return primary
    if fallback.is_file():
        return fallback
    return None


def _load_dzz_csv(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _check_num(
    checks: list[ParityCheck],
    *,
    doc: str,
    check_id: str,
    source: str,
    context_text: str,
    line_no: int | None,
    expected: float | int,
    tol: float,
    strict: bool,
    expect_int: bool = False,
    allow_abs: bool = False,
) -> None:
    eff_tol = tol if (expect_int or not strict) else min(tol, max(tol * 0.5, 0.00051))
    if not context_text:
        checks.append(
            ParityCheck(
                doc=doc,
                check_id=check_id,
                source=source,
                expected=expected,
                tolerance=eff_tol,
                matched_value=None,
                line_no=line_no,
                passed=False,
                detail=f"Target context/row not found in {doc} (expected {expected} from {source})",
            )
        )
        return

    ok, closest, raw = _find_best_match(
        context_text,
        float(expected),
        eff_tol,
        expect_int=expect_int,
        allow_abs=allow_abs,
    )
    if ok:
        checks.append(
            ParityCheck(
                doc=doc,
                check_id=check_id,
                source=source,
                expected=expected,
                tolerance=eff_tol,
                matched_value=closest,
                line_no=line_no,
                passed=True,
                detail=f"MATCH {raw!r} (~ {expected}, tol={eff_tol})",
            )
        )
    else:
        checks.append(
            ParityCheck(
                doc=doc,
                check_id=check_id,
                source=source,
                expected=expected,
                tolerance=eff_tol,
                matched_value=closest,
                line_no=line_no,
                passed=False,
                detail=(
                    f"DRIFT in {doc}:L{line_no or '?'} — expected {expected} (tol={eff_tol}) "
                    f"from {source}; closest token={raw!r} ({closest})"
                ),
            )
        )


def verify_all(root: Path, *, strict: bool = False) -> dict[str, Any]:
    """Run full DELEGATE-52 numeric parity verification across artifacts and 4 markdown docs."""
    checks: list[ParityCheck] = []
    warnings: list[str] = []
    sources_used: dict[str, str] = {}

    pre_path = root / "data" / "precomputed_2026.json"
    dzz_csv_path = _resolve_dzz_csv_path(root)
    dzz_json_path = root / "docs" / "assets" / "dzz" / "dzz_summary_2026.json"
    sentinel_evk_path = root / "data" / "sentinel_evenkia_2026.json"
    wf_path = root / "ml" / "artifacts" / "metrics_walkforward.json"
    sens_path = root / "data" / "sensitivity_grid_2026.json"
    regions_path = root / "data" / "regions_2026.json"

    required_sources = [
        ("precomputed_2026", pre_path),
        ("dzz_measurements_csv", dzz_csv_path),
        ("dzz_summary_json", dzz_json_path),
        ("sentinel_evenkia_json", sentinel_evk_path),
        ("metrics_walkforward", wf_path),
    ]
    missing_src = [name for name, p in required_sources if p is None or not p.is_file()]
    if missing_src:
        for name in missing_src:
            checks.append(
                ParityCheck(
                    doc="_artifacts_",
                    check_id=f"source_present_{name}",
                    source=name,
                    expected="file exists",
                    tolerance=0.0,
                    matched_value=None,
                    line_no=None,
                    passed=False,
                    detail=f"Missing required ground-truth artifact: {name}",
                )
            )
        return _build_report(checks, warnings, sources_used, strict=strict)

    assert dzz_csv_path is not None
    sources_used["precomputed_2026"] = pre_path.relative_to(root).as_posix()
    sources_used["dzz_measurements_csv"] = dzz_csv_path.relative_to(root).as_posix()
    sources_used["dzz_summary_json"] = dzz_json_path.relative_to(root).as_posix()
    sources_used["sentinel_evenkia_json"] = sentinel_evk_path.relative_to(root).as_posix()
    sources_used["metrics_walkforward"] = wf_path.relative_to(root).as_posix()

    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    dzz_csv_rows = _load_dzz_csv(dzz_csv_path)
    dzz_json_rows = json.loads(dzz_json_path.read_text(encoding="utf-8"))
    sentinel_evk = json.loads(sentinel_evk_path.read_text(encoding="utf-8"))
    wf = json.loads(wf_path.read_text(encoding="utf-8"))

    sens: dict[str, Any] | None = None
    if sens_path.is_file():
        sens = json.loads(sens_path.read_text(encoding="utf-8"))
        sources_used["sensitivity_grid_2026"] = sens_path.relative_to(root).as_posix()
    else:
        warnings.append("Optional artifact data/sensitivity_grid_2026.json not found")

    regions_by_id: dict[str, dict[str, Any]] = {}
    if regions_path.is_file():
        reg_raw = json.loads(regions_path.read_text(encoding="utf-8"))
        regions_by_id = {r["region_id"]: r for r in reg_raw.get("regions", [])}
        sources_used["regions_2026"] = regions_path.relative_to(root).as_posix()

    # Also cross-check optional fallback data/dzz_measurements_2026.csv if BOTH exist
    alt_dzz_csv = root / "data" / "dzz_measurements_2026.csv"
    if alt_dzz_csv.is_file() and alt_dzz_csv.resolve() != dzz_csv_path.resolve():
        alt_rows = _load_dzz_csv(alt_dzz_csv)
        same_alt = len(alt_rows) == len(dzz_csv_rows) and [r["scene_id"] for r in alt_rows] == [
            r["scene_id"] for r in dzz_csv_rows
        ]
        checks.append(
            ParityCheck(
                doc="_artifacts_",
                check_id="dzz_csv_fallback_sync",
                source="data/dzz_measurements_2026.csv",
                expected=len(dzz_csv_rows),
                tolerance=0.0,
                matched_value=len(alt_rows),
                line_no=None,
                passed=same_alt,
                detail="Fallback data/dzz_measurements_2026.csv matches primary CSV"
                if same_alt
                else "Fallback data/dzz_measurements_2026.csv diverges from docs/assets/dzz/dzz_measurements_2026.csv",
            )
        )

    # ------------------------------------------------------------------
    # 0. Cross-Artifact Consistency Checks (CSV <-> JSON, precomputed <-> walkforward)
    # ------------------------------------------------------------------
    csv_by_scene = {r["scene_id"]: r for r in dzz_csv_rows}
    json_by_scene = {r["scene_id"]: r for r in dzz_json_rows}
    scenes_equal = set(csv_by_scene.keys()) == set(json_by_scene.keys()) and len(dzz_csv_rows) == len(dzz_json_rows)
    checks.append(
        ParityCheck(
            doc="_artifacts_",
            check_id="dzz_csv_vs_json_scene_parity",
            source="dzz_measurements_2026.csv <-> dzz_summary_2026.json",
            expected=len(dzz_csv_rows),
            tolerance=0.0,
            matched_value=len(dzz_json_rows),
            line_no=None,
            passed=scenes_equal,
            detail=f"CSV and JSON share {len(dzz_csv_rows)} identical scene_ids"
            if scenes_equal
            else "Scene mismatch between dzz_measurements_2026.csv and dzz_summary_2026.json",
        )
    )
    for scene_id, csv_row in csv_by_scene.items():
        jrow = json_by_scene.get(scene_id)
        if not jrow:
            continue
        for field in ("water_area_km2", "width_m", "glofas_discharge_m3s", "crop_cloud_pct"):
            cval = float(csv_row[field])
            jval = float(jrow[field])
            ok = abs(cval - jval) <= 1e-6
            if not ok:
                checks.append(
                    ParityCheck(
                        doc="_artifacts_",
                        check_id=f"dzz_csv_json_{scene_id}_{field}",
                        source=f"dzz_measurements_2026.csv[{scene_id}].{field}",
                        expected=cval,
                        tolerance=1e-6,
                        matched_value=jval,
                        line_no=None,
                        passed=False,
                        detail=f"CSV ({cval}) != JSON ({jval}) for {scene_id}.{field}",
                    )
                )

    # Cross-check precomputed forecast metrics vs metrics_walkforward.json
    wf_test = wf["test_2026"]["selected_summary"]
    pre_test = pre["yakutia_2026"]["forecast"]["metrics"]["overall_test_2026"]
    for key in ("mae_depth_cm", "nse_depth", "roc_auc_disruption", "brier_score", "ece_disruption", "coverage_p05_lower", "coverage_p02_lower"):
        wval = float(wf_test[key])
        pval = float(pre_test[key])
        checks.append(
            ParityCheck(
                doc="_artifacts_",
                check_id=f"precomputed_vs_wf_{key}",
                source=f"metrics_walkforward.json:test_2026.selected_summary.{key}",
                expected=wval,
                tolerance=1e-6,
                matched_value=pval,
                line_no=None,
                passed=abs(wval - pval) <= 1e-6,
                detail=f"MATCH precomputed={pval} == walkforward={wval}"
                if abs(wval - pval) <= 1e-6
                else f"DRIFT precomputed={pval} != walkforward={wval}",
            )
        )

    # Shorthand live ground-truth handles (100% dynamic from JSON/CSV)
    yak_cmp = pre["yakutia_2026"]["compare_2026"]
    evk_cmp = pre["evenkia_2026"]["compare_2026"]
    yak_as = yak_cmp["as_was_2026"]
    evk_as = evk_cmp["as_was_2026"]
    yak_b = yak_cmp["baseline_scenario"]
    yak_o = yak_cmp["optimistic_scenario"]
    evk_b = evk_cmp["baseline_scenario"]
    evk_o = evk_cmp["optimistic_scenario"]
    yak_d = yak_cmp["deltas"]
    evk_d = evk_cmp["deltas"]

    wf_naive = wf["test_2026"]["regression"]["naive_persistence"]
    wf_yak = wf["test_2026"]["per_region"]["yakutia_2026"]
    wf_evk = wf["test_2026"]["per_region"]["evenkia_2026"]

    # ------------------------------------------------------------------
    # 1. Verify README.md
    # ------------------------------------------------------------------
    readme_rel = "README.md"
    readme_path = root / readme_rel
    if not readme_path.is_file():
        checks.append(
            ParityCheck(readme_rel, "doc_exists", readme_rel, "exists", 0.0, None, None, False, "README.md missing")
        )
    else:
        r_lines = readme_path.read_text(encoding="utf-8").splitlines()

        # Yakutia bullet
        yak_ln, yak_txt = _find_line(r_lines, "якутия 2026", "лорп")
        for cid, src, val, tol in (
            ("yakutia_k2_baseline_saving", "precomputed:yakutia.deltas.baseline_cost_saving_mln_rub", yak_d["baseline_cost_saving_mln_rub"], 0.055),
            ("yakutia_k2_optimistic_saving", "precomputed:yakutia.deltas.optimistic_cost_saving_mln_rub", yak_d["optimistic_cost_saving_mln_rub"], 0.055),
            ("yakutia_k1_baseline_saving", "precomputed:yakutia.deltas.demurrage_saving_baseline_mln_rub", yak_d["demurrage_saving_baseline_mln_rub"], 0.055),
            ("yakutia_k1_optimistic_saving", "precomputed:yakutia.deltas.demurrage_saving_optimistic_mln_rub", yak_d["demurrage_saving_optimistic_mln_rub"], 0.055),
            ("yakutia_shoal_shadow_price", "precomputed:yakutia.baseline.shadow_prices[shoal_draft_bottleneck]", _shoal_shadow_price_mln(yak_b), 0.01),
            ("yakutia_ev_payback_low", "derived:10.0/(yakutia.k1_opt/3)", round(10.0 / (float(yak_d["demurrage_saving_optimistic_mln_rub"]) / 3.0), 1), 0.055),
            ("yakutia_ev_payback_high", "derived:10.0/(yakutia.k1_base/3)", round(10.0 / (float(yak_d["demurrage_saving_baseline_mln_rub"]) / 3.0), 1), 0.055),
        ):
            _check_num(checks, doc=readme_rel, check_id=cid, source=src, context_text=yak_txt, line_no=yak_ln, expected=val, tol=tol, strict=strict)

        # Evenkia bullet
        evk_ln, evk_txt = _find_line(r_lines, "эвенкия 2026", "ерп")
        for cid, src, val, tol, is_int in (
            ("evenkia_k2_baseline_saving", "precomputed:evenkia.deltas.baseline_cost_saving_mln_rub", evk_d["baseline_cost_saving_mln_rub"], 0.055, False),
            ("evenkia_k2_optimistic_saving", "precomputed:evenkia.deltas.optimistic_cost_saving_mln_rub", evk_d["optimistic_cost_saving_mln_rub"], 0.055, False),
            ("evenkia_flights_avoided_base", "precomputed:evenkia.deltas.baseline_avia_flights_avoided", int(evk_d["baseline_avia_flights_avoided"]), 0.0, True),
            ("evenkia_flights_avoided_opt", "precomputed:evenkia.deltas.optimistic_avia_flights_avoided", int(evk_d["optimistic_avia_flights_avoided"]), 0.0, True),
            ("evenkia_flights_actual", "precomputed:evenkia.as_was_2026.emergency_aviation_flights", int(evk_as["emergency_aviation_flights"]), 0.0, True),
            ("evenkia_k1_baseline_saving", "precomputed:evenkia.deltas.demurrage_saving_baseline_mln_rub", evk_d["demurrage_saving_baseline_mln_rub"], 0.055, False),
            ("evenkia_k1_optimistic_saving", "precomputed:evenkia.deltas.demurrage_saving_optimistic_mln_rub", evk_d["demurrage_saving_optimistic_mln_rub"], 0.055, False),
            ("evenkia_shoal_shadow_price", "precomputed:evenkia.baseline.shadow_prices[shoal_draft_bottleneck]", _shoal_shadow_price_mln(evk_b), 0.01, False),
        ):
            _check_num(checks, doc=readme_rel, check_id=cid, source=src, context_text=evk_txt, line_no=evk_ln, expected=val, tol=tol, strict=strict, expect_int=is_int)

        # Alert threshold bullet
        api_ln, api_txt = _find_line(r_lines, "p(disruption)")
        _check_num(
            checks,
            doc=readme_rel,
            check_id="alert_threshold",
            source="metrics_walkforward.json:alert_threshold",
            context_text=api_txt,
            line_no=api_ln,
            expected=float(wf["alert_threshold"]),
            tol=0.005,
            strict=strict,
        )

        # ML walk-forward metrics bullet
        ml_ln, ml_txt = _find_line(r_lines, "walk-forward", "mae_h")
        for cid, src, val, tol in (
            ("ml_test2026_mae_depth", "metrics_walkforward:test_2026.selected_summary.mae_depth_cm", wf_test["mae_depth_cm"], 0.01),
            ("ml_test2026_naive_mae_depth", "metrics_walkforward:test_2026.regression.naive_persistence.mae_depth_cm", wf_naive["mae_depth_cm"], 0.01),
            ("ml_test2026_nse_overall", "metrics_walkforward:test_2026.selected_summary.nse_depth", wf_test["nse_depth"], 0.00055),
            ("ml_test2026_nse_yakutia", "metrics_walkforward:test_2026.per_region.yakutia.nse_depth", wf_yak["regression"]["nse_depth"], 0.00055),
            ("ml_test2026_nse_evenkia", "metrics_walkforward:test_2026.per_region.evenkia.nse_depth", wf_evk["regression"]["nse_depth"], 0.00055),
            ("ml_test2026_roc_auc", "metrics_walkforward:test_2026.selected_summary.roc_auc_disruption", wf_test["roc_auc_disruption"], 0.00055),
            ("ml_test2026_ece", "metrics_walkforward:test_2026.selected_summary.ece_disruption", wf_test["ece_disruption"], 0.00055),
            ("ml_test2026_p05_overall_pct", "metrics_walkforward:test_2026.selected_summary.coverage_p05_lower*100", round(wf_test["coverage_p05_lower"] * 100.0, 2), 0.055),
            ("ml_test2026_p05_yakutia_pct", "metrics_walkforward:test_2026.per_region.yakutia.coverage_p05_lower*100", round(wf_yak["regression"]["coverage_p05_lower"] * 100.0, 2), 0.055),
            ("ml_test2026_p05_evenkia_pct", "metrics_walkforward:test_2026.per_region.evenkia.coverage_p05_lower*100", round(wf_evk["regression"]["coverage_p05_lower"] * 100.0, 2), 0.055),
            ("ml_test2026_p02_overall_pct", "metrics_walkforward:test_2026.selected_summary.coverage_p02_lower*100", round(wf_test["coverage_p02_lower"] * 100.0, 2), 0.055),
        ):
            _check_num(checks, doc=readme_rel, check_id=cid, source=src, context_text=ml_txt, line_no=ml_ln, expected=val, tol=tol, strict=strict)

        # Sentinel-2B Evenkia bullet
        s2_ln, s2_txt = _find_line(r_lines, "sentinel-2b", "47wnm")
        s2_hi = sentinel_evk["high_water"]
        s2_lo = sentinel_evk["low_water"]
        s2_dl = sentinel_evk["delta"]
        s2_net_km2 = round(float(s2_hi["water_area_km2"]) - float(s2_lo["water_area_km2"]), 2)
        for cid, src, val, tol, is_int in (
            ("sentinel_evk_area_change_pct", "sentinel_evenkia_2026:delta.water_area_change_pct", s2_dl["water_area_change_pct"], 0.055, False),
            ("sentinel_evk_high_area_km2", "sentinel_evenkia_2026:high_water.water_area_km2", s2_hi["water_area_km2"], 0.01, False),
            ("sentinel_evk_low_area_km2", "sentinel_evenkia_2026:low_water.water_area_km2", s2_lo["water_area_km2"], 0.01, False),
            ("sentinel_evk_net_area_loss_km2", "derived:sentinel_evenkia_2026(high-low)", s2_net_km2, 0.01, False),
            ("sentinel_evk_transects_count", "sentinel_evenkia_2026:transects_count", int(sentinel_evk["transects_count"]), 0.0, True),
            ("sentinel_evk_width_change_pct", "sentinel_evenkia_2026:delta.width_change_pct", s2_dl["width_change_pct"], 0.055, False),
            ("sentinel_evk_high_width_m", "sentinel_evenkia_2026:high_water.water_width_proxy_m", s2_hi["water_width_proxy_m"], 0.055, False),
            ("sentinel_evk_low_width_m", "sentinel_evenkia_2026:low_water.water_width_proxy_m", s2_lo["water_width_proxy_m"], 0.055, False),
            ("sentinel_evk_exposed_shoals_km2", "sentinel_evenkia_2026:delta.exposed_shoals_km2", s2_dl["exposed_shoals_km2"], 0.055, False),
        ):
            _check_num(checks, doc=readme_rel, check_id=cid, source=src, context_text=s2_txt, line_no=s2_ln, expected=val, tol=tol, strict=strict, expect_int=is_int)

        # Solver bullet: cat1_timely range & latency p50
        sol_ln, sol_txt = _find_line(r_lines, "highs milp", "cat1_timely_pre_freeze_pct")
        timely_vals = [
            float(yak_b["summary"]["cat1_timely_pre_freeze_pct"]),
            float(yak_o["summary"]["cat1_timely_pre_freeze_pct"]),
            float(evk_b["summary"]["cat1_timely_pre_freeze_pct"]),
            float(evk_o["summary"]["cat1_timely_pre_freeze_pct"]),
        ]
        _check_num(checks, doc=readme_rel, check_id="solver_cat1_timely_min_pct", source="precomputed:min(cat1_timely_pre_freeze_pct)", context_text=sol_txt, line_no=sol_ln, expected=min(timely_vals), tol=0.055, strict=strict)
        _check_num(checks, doc=readme_rel, check_id="solver_cat1_timely_max_pct", source="precomputed:max(cat1_timely_pre_freeze_pct)", context_text=sol_txt, line_no=sol_ln, expected=max(timely_vals), tol=0.055, strict=strict)
        _check_num(checks, doc=readme_rel, check_id="solver_cat1_completion_pct", source="precomputed:cat1_completion_pct", context_text=sol_txt, line_no=sol_ln, expected=float(yak_b["summary"]["cat1_completion_pct"]), tol=0.055, strict=strict)
        if sens is not None:
            p50_yak = float(sens["regions"]["yakutia_2026"]["latency_p50_ms"])
            p50_evk = float(sens["regions"]["evenkia_2026"]["latency_p50_ms"])
            _check_num(checks, doc=readme_rel, check_id="solver_latency_p50_min_ms", source="sensitivity_grid:min(latency_p50_ms)", context_text=sol_txt, line_no=sol_ln, expected=min(p50_yak, p50_evk), tol=0.11, strict=strict)
            _check_num(checks, doc=readme_rel, check_id="solver_latency_p50_max_ms", source="sensitivity_grid:max(latency_p50_ms)", context_text=sol_txt, line_no=sol_ln, expected=max(p50_yak, p50_evk), tol=0.11, strict=strict)

    # ------------------------------------------------------------------
    # 2. Verify docs/README.md
    # ------------------------------------------------------------------
    docs_readme_rel = "docs/README.md"
    docs_readme_path = root / docs_readme_rel
    if not docs_readme_path.is_file():
        checks.append(
            ParityCheck(docs_readme_rel, "doc_exists", docs_readme_rel, "exists", 0.0, None, None, False, "docs/README.md missing")
        )
    else:
        dr_lines = docs_readme_path.read_text(encoding="utf-8").splitlines()
        econ_idx_ln, econ_idx_txt = _find_line(dr_lines, "economics_2_scenarios.md")
        base_ew = int(yak_b["request"]["early_warning_days"])
        opt_ew = int(yak_o["request"]["early_warning_days"])
        _check_num(checks, doc=docs_readme_rel, check_id="docs_index_baseline_lead_days", source="precomputed:baseline.request.early_warning_days", context_text=econ_idx_txt, line_no=econ_idx_ln, expected=base_ew, tol=0.0, strict=strict, expect_int=True)
        _check_num(checks, doc=docs_readme_rel, check_id="docs_index_optimistic_lead_days", source="precomputed:optimistic.request.early_warning_days", context_text=econ_idx_txt, line_no=econ_idx_ln, expected=opt_ew, tol=0.0, strict=strict, expect_int=True)

        ic_ln, ic_txt = _find_line(dr_lines, "integration-contract.md")
        _check_num(checks, doc=docs_readme_rel, check_id="docs_index_zero_pdn", source="legal_invariant:pdn_152fz_processed=false", context_text=ic_txt, line_no=ic_ln, expected=0, tol=0.0, strict=strict, expect_int=True)
        has_fgis_false = "fgis_write_back = false" in ic_txt.lower()
        checks.append(
            ParityCheck(
                doc=docs_readme_rel,
                check_id="docs_index_fgis_write_back_false",
                source="legal_invariant:fgis_write_back=false",
                expected="fgis_write_back = false",
                tolerance=0.0,
                matched_value="fgis_write_back = false" if has_fgis_false else None,
                line_no=ic_ln,
                passed=has_fgis_false,
                detail="MATCH fgis_write_back = false" if has_fgis_false else "Missing fgis_write_back = false in docs/README.md",
            )
        )
        # Verify linked markdown/artifact files referenced in docs/README.md exist
        link_re = re.compile(r"\]\(([^)]+)\)")
        dr_full = "\n".join(dr_lines)
        linked = link_re.findall(dr_full)
        missing_links = [lk for lk in linked if not lk.startswith(("http://", "https://")) and not (root / "docs" / lk).exists()]
        checks.append(
            ParityCheck(
                doc=docs_readme_rel,
                check_id="docs_index_links_valid",
                source="docs/README.md local links",
                expected=len(linked),
                tolerance=0.0,
                matched_value=len(linked) - len(missing_links),
                line_no=1,
                passed=len(missing_links) == 0,
                detail=f"All {len(linked)} local doc links exist" if not missing_links else f"Broken links: {missing_links}",
            )
        )

    # ------------------------------------------------------------------
    # 3. Verify docs/ECONOMICS_2_SCENARIOS.md
    # ------------------------------------------------------------------
    econ_rel = "docs/ECONOMICS_2_SCENARIOS.md"
    econ_path = root / econ_rel
    if not econ_path.is_file():
        checks.append(
            ParityCheck(econ_rel, "doc_exists", econ_rel, "exists", 0.0, None, None, False, "docs/ECONOMICS_2_SCENARIOS.md missing")
        )
    else:
        e_lines = econ_path.read_text(encoding="utf-8").splitlines()

        # Carrier demurrage rates
        k1_ln, k1_txt = _find_line(e_lines, "кошелёк 1", "лорп", "ерп")
        _check_num(checks, doc=econ_rel, check_id="lorp_demurrage_rate", source="precomputed:yakutia.baseline.fleet_metrics.demurrage_rate_rub_per_day", context_text=k1_txt, line_no=k1_ln, expected=int(yak_b["fleet_metrics"]["demurrage_rate_rub_per_day"]), tol=0.0, strict=strict, expect_int=True)
        _check_num(checks, doc=econ_rel, check_id="erp_demurrage_rate", source="precomputed:evenkia.baseline.fleet_metrics.demurrage_rate_rub_per_day", context_text=k1_txt, line_no=k1_ln, expected=int(evk_b["fleet_metrics"]["demurrage_rate_rub_per_day"]), tol=0.0, strict=strict, expect_int=True)

        # Aviation vs river tariff ratio in Wallet 2 row (if regions_2026.json present)
        if {"yakutia_2026", "evenkia_2026"}.issubset(regions_by_id):
            k2_ln, k2_txt = _find_line(e_lines, "кошелёк 2", "дороже реки")
            ratios = []
            for rid in ("yakutia_2026", "evenkia_2026"):
                fl_map = {f["type"]: f for f in regions_by_id[rid]["fleet"]}
                ratios.append(round(float(fl_map["AVIATION_AN26"]["tariff_rub_per_ton"]) / float(fl_map["RIVER_STANDARD"]["tariff_rub_per_ton"]), 1))
            _check_num(checks, doc=econ_rel, check_id="avia_to_river_ratio_min", source="regions_2026:min(avia/river tariff)", context_text=k2_txt, line_no=k2_ln, expected=min(ratios), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id="avia_to_river_ratio_max", source="regions_2026:max(avia/river tariff)", context_text=k2_txt, line_no=k2_ln, expected=max(ratios), tol=0.055, strict=strict)

        # Table 3.1: Carrier K1 rows
        k1_rows = [
            ("lorp_base", ("пао «лорп»", "осторожный", "baseline"), yak_b["fleet_metrics"], True),
            ("lorp_opt", ("пао «лорп»", "базовый", "optimistic"), yak_o["fleet_metrics"], True),
            ("erp_base", ("ао «ерп»", "осторожный", "baseline"), evk_b["fleet_metrics"], False),
            ("erp_opt", ("ао «ерп»", "базовый", "optimistic"), evk_o["fleet_metrics"], False),
        ]
        for tag, needles, fm, has_tco in k1_rows:
            ln, txt = _find_line(e_lines, *needles)
            sav = float(fm["demurrage_saving_mln_rub"])
            ev_yr = round(sav / 3.0, 2 if sav < 5.0 else 1)
            _check_num(checks, doc=econ_rel, check_id=f"k1_{tag}_saved_vessel_days", source=f"precomputed:{tag}.fleet_metrics.saved_vessel_days", context_text=txt, line_no=ln, expected=float(fm["saved_vessel_days"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k1_{tag}_fleet_load_factor", source=f"precomputed:{tag}.fleet_metrics.fleet_load_factor_pct", context_text=txt, line_no=ln, expected=float(fm["fleet_load_factor_pct"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k1_{tag}_demurrage_saving", source=f"precomputed:{tag}.fleet_metrics.demurrage_saving_mln_rub", context_text=txt, line_no=ln, expected=sav, tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k1_{tag}_ev_annual", source=f"derived:{tag}.demurrage_saving/3", context_text=txt, line_no=ln, expected=ev_yr, tol=0.055 if sav >= 5.0 else 0.01, strict=strict)
            if has_tco:
                net = round(sav - 10.0, 1)
                roi = round(net / 10.0, 2)
                payback_ev = round(10.0 / (sav / 3.0), 1)
                _check_num(checks, doc=econ_rel, check_id=f"k1_{tag}_net_saving", source=f"derived:{tag}.demurrage_saving-10.0", context_text=txt, line_no=ln, expected=net, tol=0.055, strict=strict)
                _check_num(checks, doc=econ_rel, check_id=f"k1_{tag}_roi", source=f"derived:({tag}.demurrage_saving-10.0)/10.0", context_text=txt, line_no=ln, expected=roi, tol=0.01, strict=strict)
                _check_num(checks, doc=econ_rel, check_id=f"k1_{tag}_payback_ev", source=f"derived:10.0/({tag}.demurrage_saving/3)", context_text=txt, line_no=ln, expected=payback_ev, tol=0.055, strict=strict)

        # K1 stress test (-20% effect, +20% TCO = 12.0 mln RUB)
        st_b_ln, st_b_txt = _find_line(e_lines, "осторожном сценарии (14 сут)", "12,0")
        lorp_b_st = round(float(yak_d["demurrage_saving_baseline_mln_rub"]) * 0.8, 2)
        lorp_b_gap = round(lorp_b_st - 12.0, 2)
        _check_num(checks, doc=econ_rel, check_id="k1_stress_base_gross", source="derived:yakutia.k1_base*0.8", context_text=st_b_txt, line_no=st_b_ln, expected=lorp_b_st, tol=0.01, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="k1_stress_base_gap", source="derived:yakutia.k1_base*0.8-12.0", context_text=st_b_txt, line_no=st_b_ln, expected=lorp_b_gap, tol=0.01, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="k1_stress_base_k2_saving", source="derived:yakutia.k2_base*0.8", context_text=st_b_txt, line_no=st_b_ln, expected=round(float(yak_d["baseline_cost_saving_mln_rub"]) * 0.8, 1), tol=0.055, strict=strict)

        st_o_ln, st_o_txt = _find_line(e_lines, "базовом сценарии (21 сут)", "12,0")
        lorp_o_st = round(float(yak_d["demurrage_saving_optimistic_mln_rub"]) * 0.8, 2)
        lorp_o_net = round(lorp_o_st - 12.0, 2)
        _check_num(checks, doc=econ_rel, check_id="k1_stress_opt_gross", source="derived:yakutia.k1_opt*0.8", context_text=st_o_txt, line_no=st_o_ln, expected=lorp_o_st, tol=0.01, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="k1_stress_opt_net", source="derived:yakutia.k1_opt*0.8-12.0", context_text=st_o_txt, line_no=st_o_ln, expected=lorp_o_net, tol=0.01, strict=strict)

        # Table 3.2: Wallet 2 as-was rows
        for tag, needles, aw in (
            ("yakutia_as_was", ("| **якутия — факт", "базовая траектория"), yak_as),
            ("evenkia_as_was", ("| **эвенкия — факт", "базовая траектория"), evk_as),
        ):
            ln, txt = _find_line(e_lines, *needles)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_total_cost", source=f"precomputed:{tag}.estimated_total_cost_mln_rub", context_text=txt, line_no=ln, expected=float(aw["estimated_total_cost_mln_rub"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_avia_flights", source=f"precomputed:{tag}.emergency_aviation_flights", context_text=txt, line_no=ln, expected=int(aw["emergency_aviation_flights"]), tol=0.0, strict=strict, expect_int=True)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_avia_tons", source=f"precomputed:{tag}.emergency_aviation_tons", context_text=txt, line_no=ln, expected=float(aw["emergency_aviation_tons"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_avia_cost", source=f"precomputed:{tag}.emergency_aviation_cost_mln_rub", context_text=txt, line_no=ln, expected=float(aw["emergency_aviation_cost_mln_rub"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_river_tons", source=f"precomputed:{tag}.river_delivered_tons", context_text=txt, line_no=ln, expected=int(aw["river_delivered_tons"]), tol=0.0, strict=strict, expect_int=True)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_river_pct", source=f"precomputed:{tag}.river_completion_pct", context_text=txt, line_no=ln, expected=float(aw["river_completion_pct"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_shortfall", source=f"precomputed:{tag}.shortfall_tons", context_text=txt, line_no=ln, expected=int(aw["shortfall_tons"]), tol=0.0, strict=strict, expect_int=True)

        # Table 3.2: Wallet 2 MILP scenario rows
        scen_rows = [
            ("yakutia_base", ("| **якутия — осторожный", "baseline"), yak_b["summary"], yak_d["baseline_cost_saving_mln_rub"], yak_d["baseline_avia_flights_avoided"], yak_d["baseline_aviation_cost_saving_mln_rub"]),
            ("yakutia_opt", ("| **якутия — базовый", "optimistic"), yak_o["summary"], yak_d["optimistic_cost_saving_mln_rub"], yak_d["optimistic_avia_flights_avoided"], yak_d["optimistic_aviation_cost_saving_mln_rub"]),
            ("evenkia_base", ("| **эвенкия — осторожный", "baseline"), evk_b["summary"], evk_d["baseline_cost_saving_mln_rub"], evk_d["baseline_avia_flights_avoided"], evk_d["baseline_aviation_cost_saving_mln_rub"]),
            ("evenkia_opt", ("| **эвенкия — базовый", "optimistic"), evk_o["summary"], evk_d["optimistic_cost_saving_mln_rub"], evk_d["optimistic_avia_flights_avoided"], evk_d["optimistic_aviation_cost_saving_mln_rub"]),
        ]
        for tag, needles, sm, k2_sav, fl_avoid, av_sav in scen_rows:
            ln, txt = _find_line(e_lines, *needles)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_total_cost", source=f"precomputed:{tag}.summary.total_cost_mln_rub", context_text=txt, line_no=ln, expected=float(sm["total_cost_mln_rub"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_k2_saving", source=f"precomputed:{tag}.deltas.cost_saving_mln_rub", context_text=txt, line_no=ln, expected=float(k2_sav), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_avia_flights", source=f"precomputed:{tag}.summary.aviation_flights_count", context_text=txt, line_no=ln, expected=int(sm["aviation_flights_count"]), tol=0.0, strict=strict, expect_int=True)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_avia_avoided", source=f"precomputed:{tag}.deltas.avia_flights_avoided", context_text=txt, line_no=ln, expected=-int(fl_avoid), tol=0.0, strict=strict, expect_int=True)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_avia_tons", source=f"precomputed:{tag}.summary.aviation_tons", context_text=txt, line_no=ln, expected=float(sm["aviation_tons"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_avia_saving", source=f"precomputed:{tag}.deltas.aviation_cost_saving_mln_rub", context_text=txt, line_no=ln, expected=float(av_sav), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_accel_tons", source=f"precomputed:{tag}.summary.accelerated_river_tons", context_text=txt, line_no=ln, expected=float(sm["accelerated_river_tons"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_lighterage_tons", source=f"precomputed:{tag}.summary.lighterage_tons", context_text=txt, line_no=ln, expected=float(sm["lighterage_tons"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_winter_tons", source=f"precomputed:{tag}.summary.winter_road_tons", context_text=txt, line_no=ln, expected=float(sm["winter_road_tons"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_cat1_timely_pct", source=f"precomputed:{tag}.summary.cat1_timely_pre_freeze_pct", context_text=txt, line_no=ln, expected=float(sm["cat1_timely_pre_freeze_pct"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_cat1_timely_tons", source=f"precomputed:{tag}.summary.cat1_timely_pre_freeze_tons", context_text=txt, line_no=ln, expected=float(sm["cat1_timely_pre_freeze_tons"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"k2_{tag}_cat1_completion_pct", source=f"precomputed:{tag}.summary.cat1_completion_pct", context_text=txt, line_no=ln, expected=float(sm["cat1_completion_pct"]), tol=0.055, strict=strict)

        # Combined two-basin totals
        tot_b_ln, tot_b_txt = _find_line(e_lines, "*осторожный (14 сут):*", "к2")
        tot_fl_as = int(yak_as["emergency_aviation_flights"]) + int(evk_as["emergency_aviation_flights"])
        tot_fl_b = int(yak_b["summary"]["aviation_flights_count"]) + int(evk_b["summary"]["aviation_flights_count"])
        tot_fl_o = int(yak_o["summary"]["aviation_flights_count"]) + int(evk_o["summary"]["aviation_flights_count"])
        _check_num(checks, doc=econ_rel, check_id="combined_base_k2_saving", source="derived:yakutia.k2_base+evenkia.k2_base", context_text=tot_b_txt, line_no=tot_b_ln, expected=round(float(yak_d["baseline_cost_saving_mln_rub"]) + float(evk_d["baseline_cost_saving_mln_rub"]), 1), tol=0.055, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="combined_base_avia_saving", source="derived:yakutia.av_base+evenkia.av_base", context_text=tot_b_txt, line_no=tot_b_ln, expected=round(float(yak_d["baseline_aviation_cost_saving_mln_rub"]) + float(evk_d["baseline_aviation_cost_saving_mln_rub"]), 1), tol=0.055, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="combined_base_flights_avoided", source="derived:sum(baseline_avia_flights_avoided)", context_text=tot_b_txt, line_no=tot_b_ln, expected=-(int(yak_d["baseline_avia_flights_avoided"]) + int(evk_d["baseline_avia_flights_avoided"])), tol=0.0, strict=strict, expect_int=True)
        _check_num(checks, doc=econ_rel, check_id="combined_as_was_flights", source="derived:sum(as_was_flights)", context_text=tot_b_txt, line_no=tot_b_ln, expected=tot_fl_as, tol=0.0, strict=strict, expect_int=True)
        _check_num(checks, doc=econ_rel, check_id="combined_base_flights_after", source="derived:sum(baseline_flights)", context_text=tot_b_txt, line_no=tot_b_ln, expected=tot_fl_b, tol=0.0, strict=strict, expect_int=True)
        _check_num(checks, doc=econ_rel, check_id="combined_base_k1_saving", source="derived:yakutia.k1_base+evenkia.k1_base", context_text=tot_b_txt, line_no=tot_b_ln, expected=round(float(yak_d["demurrage_saving_baseline_mln_rub"]) + float(evk_d["demurrage_saving_baseline_mln_rub"]), 1), tol=0.055, strict=strict)

        tot_o_ln, tot_o_txt = _find_line(e_lines, "*базовый (21 сут", "к2")
        _check_num(checks, doc=econ_rel, check_id="combined_opt_k2_saving", source="derived:yakutia.k2_opt+evenkia.k2_opt", context_text=tot_o_txt, line_no=tot_o_ln, expected=round(float(yak_d["optimistic_cost_saving_mln_rub"]) + float(evk_d["optimistic_cost_saving_mln_rub"]), 1), tol=0.055, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="combined_opt_avia_saving", source="derived:yakutia.av_opt+evenkia.av_opt", context_text=tot_o_txt, line_no=tot_o_ln, expected=round(float(yak_d["optimistic_aviation_cost_saving_mln_rub"]) + float(evk_d["optimistic_aviation_cost_saving_mln_rub"]), 1), tol=0.055, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="combined_opt_flights_avoided", source="derived:sum(optimistic_avia_flights_avoided)", context_text=tot_o_txt, line_no=tot_o_ln, expected=-(int(yak_d["optimistic_avia_flights_avoided"]) + int(evk_d["optimistic_avia_flights_avoided"])), tol=0.0, strict=strict, expect_int=True)
        _check_num(checks, doc=econ_rel, check_id="combined_opt_flights_after", source="derived:sum(optimistic_flights)", context_text=tot_o_txt, line_no=tot_o_ln, expected=tot_fl_o, tol=0.0, strict=strict, expect_int=True)
        _check_num(checks, doc=econ_rel, check_id="combined_opt_k1_saving", source="derived:yakutia.k1_opt+evenkia.k1_opt", context_text=tot_o_txt, line_no=tot_o_ln, expected=round(float(yak_d["demurrage_saving_optimistic_mln_rub"]) + float(evk_d["demurrage_saving_optimistic_mln_rub"]), 1), tol=0.055, strict=strict)

        # Shadow prices
        sp_yak_ln, sp_yak_txt = _find_line(e_lines, "якутия (перекат диринг-аян)")
        _check_num(checks, doc=econ_rel, check_id="sp_yakutia_base", source="precomputed:yakutia.baseline.shoal_draft_bottleneck", context_text=sp_yak_txt, line_no=sp_yak_ln, expected=_shoal_shadow_price_mln(yak_b), tol=0.01, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="sp_yakutia_opt", source="precomputed:yakutia.optimistic.shoal_draft_bottleneck", context_text=sp_yak_txt, line_no=sp_yak_ln, expected=_shoal_shadow_price_mln(yak_o), tol=0.01, strict=strict)

        sp_evk_ln, sp_evk_txt = _find_line(e_lines, "эвенкия (верхние мелководные перекаты)")
        _check_num(checks, doc=econ_rel, check_id="sp_evenkia_base", source="precomputed:evenkia.baseline.shoal_draft_bottleneck", context_text=sp_evk_txt, line_no=sp_evk_ln, expected=_shoal_shadow_price_mln(evk_b), tol=0.01, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="sp_evenkia_opt", source="precomputed:evenkia.optimistic.shoal_draft_bottleneck", context_text=sp_evk_txt, line_no=sp_evk_ln, expected=_shoal_shadow_price_mln(evk_o), tol=0.01, strict=strict)

        # Counterfactuals (baseline 14d)
        for tag, needle, sc_obj in (
            ("yakutia", "якутия: без лихтеровки", yak_b),
            ("evenkia", "эвенкия: без лихтеровки", evk_b),
        ):
            ln, txt = _find_line(e_lines, needle)
            cfs = _cf_by_id(sc_obj)
            for cf_id in ("no_lighterage", "no_expedite", "no_winter_deferral", "no_storm"):
                cf = cfs[cf_id]
                _check_num(checks, doc=econ_rel, check_id=f"cf_{tag}_{cf_id}_cost", source=f"precomputed:{tag}.baseline.cfs[{cf_id}].cost_saving_mln_rub", context_text=txt, line_no=ln, expected=float(cf["cost_saving_mln_rub"]), tol=0.055, strict=strict)
                _check_num(checks, doc=econ_rel, check_id=f"cf_{tag}_{cf_id}_flights", source=f"precomputed:{tag}.baseline.cfs[{cf_id}].avia_flights_saved", context_text=txt, line_no=ln, expected=int(cf["avia_flights_saved"]), tol=0.0, strict=strict, expect_int=True)
            _check_num(checks, doc=econ_rel, check_id=f"cf_{tag}_no_winter_unmet", source=f"precomputed:{tag}.baseline.cfs[no_winter_deferral].unmet_tons_delta", context_text=txt, line_no=ln, expected=float(cfs["no_winter_deferral"]["unmet_tons_delta"]), tol=0.055, strict=strict)

        # Relative +/-20% robustness envelopes
        rob_yak_ln, rob_yak_txt = _find_line(e_lines, "**якутия:**", "sensitive")
        for sc_tag, sc_obj in (("base", yak_b), ("opt", yak_o)):
            rb = sc_obj["robustness"]
            _check_num(checks, doc=econ_rel, check_id=f"rob_yakutia_{sc_tag}_min", source=f"precomputed:yakutia.{sc_tag}.robustness.cost_minus_shift_mln_rub", context_text=rob_yak_txt, line_no=rob_yak_ln, expected=float(rb["cost_minus_shift_mln_rub"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"rob_yakutia_{sc_tag}_max", source=f"precomputed:yakutia.{sc_tag}.robustness.cost_plus_shift_mln_rub", context_text=rob_yak_txt, line_no=rob_yak_ln, expected=float(rb["cost_plus_shift_mln_rub"]), tol=0.055, strict=strict)

        rob_evk_ln, rob_evk_txt = _find_line(e_lines, "**эвенкия:**", "robust")
        for sc_tag, sc_obj in (("base", evk_b), ("opt", evk_o)):
            rb = sc_obj["robustness"]
            _check_num(checks, doc=econ_rel, check_id=f"rob_evenkia_{sc_tag}_min", source=f"precomputed:evenkia.{sc_tag}.robustness.cost_minus_shift_mln_rub", context_text=rob_evk_txt, line_no=rob_evk_ln, expected=float(rb["cost_minus_shift_mln_rub"]), tol=0.055, strict=strict)
            _check_num(checks, doc=econ_rel, check_id=f"rob_evenkia_{sc_tag}_max", source=f"precomputed:evenkia.{sc_tag}.robustness.cost_plus_shift_mln_rub", context_text=rob_evk_txt, line_no=rob_evk_ln, expected=float(rb["cost_plus_shift_mln_rub"]), tol=0.055, strict=strict)

        # K2 -20% stress-test paragraph
        k2_st_ln, k2_st_txt = _find_line(e_lines, "стресс-тест кошелька 2")
        for cid, src, val in (
            ("k2_stress_yak_avia_base", "derived:yakutia.av_base*0.8", round(float(yak_d["baseline_aviation_cost_saving_mln_rub"]) * 0.8, 1)),
            ("k2_stress_yak_avia_opt", "derived:yakutia.av_opt*0.8", round(float(yak_d["optimistic_aviation_cost_saving_mln_rub"]) * 0.8, 1)),
            ("k2_stress_yak_tot_base", "derived:yakutia.k2_base*0.8", round(float(yak_d["baseline_cost_saving_mln_rub"]) * 0.8, 1)),
            ("k2_stress_yak_tot_opt", "derived:yakutia.k2_opt*0.8", round(float(yak_d["optimistic_cost_saving_mln_rub"]) * 0.8, 1)),
            ("k2_stress_evk_avia_base", "derived:evenkia.av_base*0.8", round(float(evk_d["baseline_aviation_cost_saving_mln_rub"]) * 0.8, 1)),
            ("k2_stress_evk_avia_opt", "derived:evenkia.av_opt*0.8", round(float(evk_d["optimistic_aviation_cost_saving_mln_rub"]) * 0.8, 1)),
            ("k2_stress_evk_tot_base", "derived:evenkia.k2_base*0.8", round(float(evk_d["baseline_cost_saving_mln_rub"]) * 0.8, 1)),
            ("k2_stress_evk_tot_opt", "derived:evenkia.k2_opt*0.8", round(float(evk_d["optimistic_cost_saving_mln_rub"]) * 0.8, 1)),
        ):
            _check_num(checks, doc=econ_rel, check_id=cid, source=src, context_text=k2_st_txt, line_no=k2_st_ln, expected=val, tol=0.055, strict=strict)

        # Expected Value (p = 1/3) section
        ev_yak_ln, ev_yak_txt = _find_line(e_lines, "якутия:", "только авиамост")
        for cid, src, val in (
            ("ev_yak_avia_base", "derived:yakutia.av_base/3", round(float(yak_d["baseline_aviation_cost_saving_mln_rub"]) / 3.0, 1)),
            ("ev_yak_avia_opt", "derived:yakutia.av_opt/3", round(float(yak_d["optimistic_aviation_cost_saving_mln_rub"]) / 3.0, 1)),
            ("ev_yak_tot_base", "derived:yakutia.k2_base/3", round(float(yak_d["baseline_cost_saving_mln_rub"]) / 3.0, 1)),
            ("ev_yak_tot_opt", "derived:yakutia.k2_opt/3", round(float(yak_d["optimistic_cost_saving_mln_rub"]) / 3.0, 1)),
        ):
            _check_num(checks, doc=econ_rel, check_id=cid, source=src, context_text=ev_yak_txt, line_no=ev_yak_ln, expected=val, tol=0.055, strict=strict)

        ev_evk_ln, ev_evk_txt = _find_line(e_lines, "эвенкия:", "только авиамост")
        for cid, src, val in (
            ("ev_evk_avia_base", "derived:evenkia.av_base/3", round(float(evk_d["baseline_aviation_cost_saving_mln_rub"]) / 3.0, 1)),
            ("ev_evk_avia_opt", "derived:evenkia.av_opt/3", round(float(evk_d["optimistic_aviation_cost_saving_mln_rub"]) / 3.0, 1)),
            ("ev_evk_tot_base", "derived:evenkia.k2_base/3", round(float(evk_d["baseline_cost_saving_mln_rub"]) / 3.0, 1)),
            ("ev_evk_tot_opt", "derived:evenkia.k2_opt/3", round(float(evk_d["optimistic_cost_saving_mln_rub"]) / 3.0, 1)),
        ):
            _check_num(checks, doc=econ_rel, check_id=cid, source=src, context_text=ev_evk_txt, line_no=ev_evk_ln, expected=val, tol=0.055, strict=strict)

        # False Positive / False Negative bias sensitivity + ML Test 2026 metrics
        fp_ln, fp_txt = _find_line(e_lines, "контроль цены ложной тревоги", "roc-auc")
        _check_num(checks, doc=econ_rel, check_id="econ_ml_roc_auc", source="metrics_walkforward:test_2026.selected_summary.roc_auc_disruption", context_text=fp_txt, line_no=fp_ln, expected=float(wf_test["roc_auc_disruption"]), tol=0.00055, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="econ_ml_brier", source="metrics_walkforward:test_2026.selected_summary.brier_score", context_text=fp_txt, line_no=fp_ln, expected=float(wf_test["brier_score"]), tol=0.00055, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="econ_ml_ece", source="metrics_walkforward:test_2026.selected_summary.ece_disruption", context_text=fp_txt, line_no=fp_ln, expected=float(wf_test["ece_disruption"]), tol=0.00055, strict=strict)
        _check_num(checks, doc=econ_rel, check_id="econ_ml_alert_threshold", source="metrics_walkforward:alert_threshold", context_text=fp_txt, line_no=fp_ln, expected=float(wf["alert_threshold"]), tol=0.005, strict=strict)

        if sens is not None:
            for tag, rid in (("yakutia", "yakutia_2026"), ("evenkia", "evenkia_2026")):
                b15 = next(
                    (row for row in sens["regions"][rid].get("forecast_bias_sensitivity", []) if int(row["bias_cm"]) == 15),
                    None,
                )
                if b15 is not None:
                    _check_num(checks, doc=econ_rel, check_id=f"bias15_{tag}_delta_cost", source=f"sensitivity_grid:{rid}.bias+15.delta_cost_mln_rub", context_text=fp_txt, line_no=fp_ln, expected=float(b15["delta_cost_mln_rub"]), tol=0.055, strict=strict)
                    _check_num(checks, doc=econ_rel, check_id=f"bias15_{tag}_flights", source=f"sensitivity_grid:{rid}.bias+15.aviation_flights", context_text=fp_txt, line_no=fp_ln, expected=int(b15["aviation_flights"]), tol=0.0, strict=strict, expect_int=True)
                    _check_num(checks, doc=econ_rel, check_id=f"bias15_{tag}_groundings", source=f"sensitivity_grid:{rid}.bias+15.groundings", context_text=fp_txt, line_no=fp_ln, expected=int(b15["groundings"]), tol=0.0, strict=strict, expect_int=True)

    # ------------------------------------------------------------------
    # 4. Verify docs/DZZ_EVIDENCE_2026.md
    # ------------------------------------------------------------------
    dzz_rel = "docs/DZZ_EVIDENCE_2026.md"
    dzz_path = root / dzz_rel
    if not dzz_path.is_file():
        checks.append(
            ParityCheck(dzz_rel, "doc_exists", dzz_rel, "exists", 0.0, None, None, False, "docs/DZZ_EVIDENCE_2026.md missing")
        )
    else:
        d_lines = dzz_path.read_text(encoding="utf-8").splitlines()

        # Verify every single scene row in dzz_measurements_2026.csv against its markdown table row
        for row in dzz_csv_rows:
            station = row["station"]
            dt = row["date"]
            scene_id = row["scene_id"]
            sat = row["satellite"]
            ln, txt = _find_line(d_lines, scene_id)
            tag = f"{station}_{dt}"

            _check_num(checks, doc=dzz_rel, check_id=f"dzz_{tag}_water_area", source=f"dzz_csv[{scene_id}].water_area_km2", context_text=txt, line_no=ln, expected=float(row["water_area_km2"]), tol=0.01, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id=f"dzz_{tag}_width_m", source=f"dzz_csv[{scene_id}].width_m", context_text=txt, line_no=ln, expected=int(round(float(row["width_m"]))), tol=0.0, strict=strict, expect_int=True)
            _check_num(checks, doc=dzz_rel, check_id=f"dzz_{tag}_glofas", source=f"dzz_csv[{scene_id}].glofas_discharge_m3s", context_text=txt, line_no=ln, expected=float(row["glofas_discharge_m3s"]), tol=0.055, strict=strict)

            # Optical rows report cloud cover %; radar SAR rows intentionally say "*Радар*"
            if "sar" not in sat.lower():
                _check_num(checks, doc=dzz_rel, check_id=f"dzz_{tag}_cloud_pct", source=f"dzz_csv[{scene_id}].crop_cloud_pct", context_text=txt, line_no=ln, expected=float(row["crop_cloud_pct"]), tol=0.055, strict=strict)

            sec_w = row.get("secondary_transect_width_m", "").strip()
            if sec_w and float(sec_w) > 0.0:
                _check_num(checks, doc=dzz_rel, check_id=f"dzz_{tag}_t2_width_m", source=f"dzz_csv[{scene_id}].secondary_transect_width_m", context_text=txt, line_no=ln, expected=int(round(float(sec_w))), tol=0.0, strict=strict, expect_int=True)

            # Yana table explicitly prints excluded tundra lake pixels
            if station == "yana_nizhneyansk":
                _check_num(checks, doc=dzz_rel, check_id=f"dzz_{tag}_lakes_excluded", source=f"dzz_csv[{scene_id}].lakes_excluded_pixels", context_text=txt, line_no=ln, expected=int(row["lakes_excluded_pixels"]), tol=0.0, strict=strict, expect_int=True)

        # Derived Tura June 11 -> Aug 4 percentage drops (unrounded live ratios checked within 0.1 / 0.055%)
        tura_by_date = {r["date"]: r for r in dzz_csv_rows if r["station"] == "evenkia_tura"}
        if "2026-06-11" in tura_by_date and "2026-08-04" in tura_by_date:
            hi, lo = tura_by_date["2026-06-11"], tura_by_date["2026-08-04"]
            area_drop_pct = ((float(lo["water_area_km2"]) - float(hi["water_area_km2"])) / float(hi["water_area_km2"])) * 100.0
            t1_drop_pct = ((float(lo["width_m"]) - float(hi["width_m"])) / float(hi["width_m"])) * 100.0
            t2_drop_pct = ((float(lo["secondary_transect_width_m"]) - float(hi["secondary_transect_width_m"])) / float(hi["secondary_transect_width_m"])) * 100.0

            ln, txt = _find_line(d_lines, "зафиксировано критическое обмеление", "площадь главного русла")
            _check_num(checks, doc=dzz_rel, check_id="dzz_tura_area_drop_pct", source="derived:dzz_csv(tura 06-11->08-04 area %)", context_text=txt, line_no=ln, expected=round(area_drop_pct, 3), tol=0.11, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_tura_t1_drop_pct", source="derived:dzz_csv(tura 06-11->08-04 T1 %)", context_text=txt, line_no=ln, expected=round(t1_drop_pct, 3), tol=0.11, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_tura_t2_drop_pct", source="derived:dzz_csv(tura 06-11->08-04 T2 %)", context_text=txt, line_no=ln, expected=round(t2_drop_pct, 3), tol=0.11, strict=strict)

        # Tura SAR cross-sensor check (2026-08-14)
        if "2026-08-14" in tura_by_date:
            sar_row = tura_by_date["2026-08-14"]
            ln, txt = _find_line(d_lines, "кросс-сенсорная проверка", "sentinel-1 sar")
            _check_num(checks, doc=dzz_rel, check_id="dzz_tura_sar_t2_width", source="dzz_csv[tura 2026-08-14].secondary_transect_width_m", context_text=txt, line_no=ln, expected=int(round(float(sar_row["secondary_transect_width_m"]))), tol=0.0, strict=strict, expect_int=True)
            _check_num(checks, doc=dzz_rel, check_id="dzz_tura_sar_area", source="dzz_csv[tura 2026-08-14].water_area_km2", context_text=txt, line_no=ln, expected=float(sar_row["water_area_km2"]), tol=0.01, strict=strict)

        # Tura Aug 25 vs June 11 GloFAS <-> Sentinel-2 cross-validation
        if "2026-06-11" in tura_by_date and "2026-08-25" in tura_by_date:
            r_jun, r_aug = tura_by_date["2026-06-11"], tura_by_date["2026-08-25"]
            ln, txt = _find_line(d_lines, "кросс-валидация спутник", "glofas")
            _check_num(checks, doc=dzz_rel, check_id="dzz_tura_crossval_glofas_aug25", source="dzz_csv[tura 2026-08-25].glofas_discharge_m3s", context_text=txt, line_no=ln, expected=float(r_aug["glofas_discharge_m3s"]), tol=1.0, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_tura_crossval_glofas_jun11", source="dzz_csv[tura 2026-06-11].glofas_discharge_m3s", context_text=txt, line_no=ln, expected=float(r_jun["glofas_discharge_m3s"]), tol=1.0, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_tura_crossval_area_aug25", source="dzz_csv[tura 2026-08-25].water_area_km2", context_text=txt, line_no=ln, expected=float(r_aug["water_area_km2"]), tol=0.01, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_tura_crossval_area_jun11", source="dzz_csv[tura 2026-06-11].water_area_km2", context_text=txt, line_no=ln, expected=float(r_jun["water_area_km2"]), tol=0.01, strict=strict)

        # Derived Yana Aug 1 -> Sep 10 percentage drops & GloFAS prose
        yana_by_date = {r["date"]: r for r in dzz_csv_rows if r["station"] == "yana_nizhneyansk"}
        if "2026-08-01" in yana_by_date and "2026-09-10" in yana_by_date:
            y_hi, y_lo = yana_by_date["2026-08-01"], yana_by_date["2026-09-10"]
            y_area_drop = ((float(y_lo["water_area_km2"]) - float(y_hi["water_area_km2"])) / float(y_hi["water_area_km2"])) * 100.0
            y_w_drop = ((float(y_lo["width_m"]) - float(y_hi["width_m"])) / float(y_hi["width_m"])) * 100.0

            ln_prose, txt_prose = _find_line(d_lines, "честное уточнение географии", "glofas")
            _check_num(checks, doc=dzz_rel, check_id="dzz_yana_prose_glofas_hi", source="dzz_csv[yana 2026-08-01].glofas_discharge_m3s", context_text=txt_prose, line_no=ln_prose, expected=float(y_hi["glofas_discharge_m3s"]), tol=1.0, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_yana_prose_glofas_lo", source="dzz_csv[yana 2026-09-10].glofas_discharge_m3s", context_text=txt_prose, line_no=ln_prose, expected=float(y_lo["glofas_discharge_m3s"]), tol=1.0, strict=strict)

            ln_conc, txt_conc = _find_line(d_lines, "площадь главного русла (без пойменных озёр) сократилась")
            _check_num(checks, doc=dzz_rel, check_id="dzz_yana_area_drop_pct", source="derived:dzz_csv(yana 08-01->09-10 area %)", context_text=txt_conc, line_no=ln_conc, expected=round(y_area_drop, 3), tol=0.11, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_yana_y1_drop_pct", source="derived:dzz_csv(yana 08-01->09-10 Y1 %)", context_text=txt_conc, line_no=ln_conc, expected=round(y_w_drop, 3), tol=0.11, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_yana_area_hi", source="dzz_csv[yana 2026-08-01].water_area_km2", context_text=txt_conc, line_no=ln_conc, expected=float(y_hi["water_area_km2"]), tol=0.01, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_yana_area_lo", source="dzz_csv[yana 2026-09-10].water_area_km2", context_text=txt_conc, line_no=ln_conc, expected=float(y_lo["water_area_km2"]), tol=0.01, strict=strict)
            _check_num(checks, doc=dzz_rel, check_id="dzz_yana_w_hi", source="dzz_csv[yana 2026-08-01].width_m", context_text=txt_conc, line_no=ln_conc, expected=int(round(float(y_hi["width_m"]))), tol=0.0, strict=strict, expect_int=True)
            _check_num(checks, doc=dzz_rel, check_id="dzz_yana_w_lo", source="dzz_csv[yana 2026-09-10].width_m", context_text=txt_conc, line_no=ln_conc, expected=int(round(float(y_lo["width_m"]))), tol=0.0, strict=strict, expect_int=True)

    return _build_report(checks, warnings, sources_used, strict=strict)


def _build_report(
    checks: list[ParityCheck],
    warnings: list[str],
    sources_used: dict[str, str],
    *,
    strict: bool,
) -> dict[str, Any]:
    by_doc: dict[str, dict[str, Any]] = {}
    for chk in checks:
        entry = by_doc.setdefault(chk.doc, {"passed": 0, "failed": 0, "total": 0, "failures": []})
        entry["total"] += 1
        if chk.passed:
            entry["passed"] += 1
        else:
            entry["failed"] += 1
            entry["failures"].append(asdict(chk))

    total = len(checks)
    passed = sum(1 for c in checks if c.passed)
    failed = total - passed
    strict_warn_fail = strict and len(warnings) > 0
    ok = (failed == 0) and (total > 0) and (not strict_warn_fail)

    return {
        "status": "PASS" if ok else "FAIL",
        "exit_code": 0 if ok else 1,
        "strict": strict,
        "sources": sources_used,
        "warnings": warnings,
        "summary": {
            "total_checks": total,
            "passed": passed,
            "failed": failed,
            "parity_pct": round((passed / total) * 100.0, 2) if total else 0.0,
        },
        "documents": by_doc,
        "checks": [asdict(c) for c in checks],
    }


def _print_human_report(report: dict[str, Any]) -> None:
    s = report["summary"]
    mode = "STRICT" if report["strict"] else "STANDARD"
    print(f"=== Pitch & Docs Numeric Parity Guard ({mode}) ===")
    print(f"Sources loaded: {', '.join(f'{k}={v}' for k, v in report['sources'].items())}")
    print("-" * 72)
    for doc, info in report["documents"].items():
        badge = "PASS" if info["failed"] == 0 else "FAIL"
        print(f"  [{badge}] {doc:<34} {info['passed']:>3}/{info['total']:<3} checks consistent")
        for fail in info["failures"]:
            print(f"         -> {fail['check_id']}: {fail['detail']}")
    print("-" * 72)
    if report["warnings"]:
        for w in report["warnings"]:
            print(f"  [WARN] {w}")
    print(
        f"RESULT: {report['status']} — {s['passed']}/{s['total_checks']} checks passed "
        f"({s['parity_pct']:.2f}% parity, {s['failed']} drift)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify numeric parity between pitch/docs markdown and live data artifacts (DELEGATE-52 guard)."
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report to stdout")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Tighten rounding tolerances and treat warnings as failures",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT_DEFAULT,
        help="Repository root directory (default: auto-detected from script location)",
    )
    args = parser.parse_args(argv)

    report = verify_all(args.root.resolve(), strict=args.strict)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human_report(report)
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
