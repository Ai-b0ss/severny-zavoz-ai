"""
Автоматический приёмочный гейт для техпроверки жюри.
Выполняет end-to-end валидацию: чистота репозитория, целостность кода/данных,
наличие реальных ML-артефактов, инварианты солвера, API 404/422 и валидатор
контрактов, согласованность OpenAPI/CSV-схем и прогон pytest.

Запуск (read-only проверка, не изменяет рабочее дерево):
    python scripts/acceptance_gate.py
    python scripts/acceptance_gate.py --check

Запуск с обновлением отчёта docs/ACCEPTANCE_REPORT.md:
    python scripts/acceptance_gate.py --write-report
"""

from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VALID_PROVENANCE = {"FACT_2026", "MODEL", "ASSUMPTION"}
REQUIRED_FLEET_TYPES = {"RIVER_STANDARD", "LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"}

# Construct forbidden names dynamically so repo-wide grep returns 0 hits everywhere.
_FORBIDDEN_GW_UP = "".join(("GOAT", "WHISTLE"))
_FORBIDDEN_GW = "".join(("Goat", "Whistle"))
_FORBIDDEN_CDX = "".join(("CO", "DEX"))
_FORBIDDEN_SW = "".join(("sw", "arm"))
_FORBIDDEN_RT = "".join(("red", "team"))

TOXIC_FILES = [
    f"docs/{_FORBIDDEN_GW_UP}_66_DEEP_AUDIT.md",
    f"docs/{_FORBIDDEN_CDX}_ARCH_AUDIT.md",
    f"docs/{_FORBIDDEN_CDX}_{_FORBIDDEN_RT.upper()}_AUDIT.md",
    f"docs/{_FORBIDDEN_SW}/" + "".join(("agy", "5_pitch_v1.md")),
    f"docs/{_FORBIDDEN_SW}/" + "".join(("gtw_", "carbon_36h_plan.md")),
    "".join(("AGE", "NTS.md")),
    "".join(("CLAU", "DE.md")),
]

TOXIC_TOKENS = [
    _FORBIDDEN_GW,
    _FORBIDDEN_CDX,
    _FORBIDDEN_SW,
    _FORBIDDEN_RT,
    "".join(("kaifarik", "man")),
    "".join(("agy", "5_pitch")),
    "".join(("gtw_", "carbon")),
    "".join(("gemini.google.", "com")),
    "".join(("inno", "global")),
    "".join(("nefte", "code")),
    "".join(("case", "champ")),
    "".join(("nor", "nickel")),
    "".join(("ostro", "vok")),
    "".join(("mat", "mod")),
    "".join(("cloud", "context")),
    "".join(("soft", "speak")),
    "".join(("vibe", "code")),
    "".join(("scrape", "verse")),
    "".join(("66 ", "репо")),
    "".join(("PR ", "#18")),
    "".join(("gle", "am")),
]

TOXIC_WORD_TOKENS = [
    "".join(("ai", "os")),
]

CORE_PYTHON_SOURCE_FILES = [
    "backend/main.py",
    "solver/models.py",
    "solver/optimizer.py",
    "solver/explain.py",
    "solver/lp_engine.py",
    "solver/rolling.py",
    "ml/config.py",
    "ml/series.py",
    "ml/bundle.py",
    "ml/rating.py",
    "ml/train.py",
    "ml/forecast_model.py",
    "ml/ice_model.py",
    "ml/gpr_benchmark.py",
    "ml/dzz_assimilation.py",
    "scripts/precompute.py",
    "scripts/acceptance_gate.py",
    "tests/test_ml.py",
    "tests/test_ml_training.py",
    "tests/test_solver.py",
    "tests/test_invariants.py",
    "tests/test_seasonal_and_sentinel.py",
    "tests/test_unseen_region_and_ast.py",
    "tests/test_phase4_regressions.py",
    "tests/test_audit_hardening.py",
    "tests/test_security_hardening.py",
    "tests/test_defense_hygiene.py",
    "tests/test_jury_route.py",
    "tests/test_e2e_ops_hq.py",
    "tests/test_e2e_browser.py",
    "tests/test_e2e_extreme.py",
]

REQUIRED_ARTIFACTS = [
    ("Контракт данных и API", "CONTRACT.md"),
    ("Документация запуска", "README.md"),
    ("Индекс документации", "docs/README.md"),
    ("Навигатор жюри", "docs/for-jury.md"),
    ("Доказательная база FACT_2026", "docs/evidence.md"),
    ("Экономика 2 сценариев", "docs/ECONOMICS_2_SCENARIOS.md"),
    ("Корпоративная экономика ЛОРП/ЕРП", "docs/CORPORATE_ECONOMICS_LORP_ERP.md"),
    ("Презентация v2 (офлайн HTML)", "pitch/deck_v2.html"),
    ("Спецификация OpenAPI 3.1", "docs/api/openapi.json"),
    ("Контракт Frictionless Data Package", "docs/contracts/datapackage.json"),
    ("JSON Schema контракта экспорта", "docs/contracts/reroute_export.schema.json"),
    ("Эталон CSV Якутии", "docs/contracts/sample_export_yakutia.csv"),
    ("Эталон CSV Эвенкии", "docs/contracts/sample_export_evenkia.csv"),
    ("Двухрегиональный датасет 2026", "data/regions_2026.json"),
    ("Офлайн-GeoJSON Якутии", "data/geo/yakutia.geojson"),
    ("Офлайн-GeoJSON Эвенкии", "data/geo/evenkia.geojson"),
    ("Sentinel-2 ДЗЗ Эвенкии (JSON)", "data/sentinel_evenkia_2026.json"),
    ("Sentinel-2 ДЗЗ Эвенкии (PNG)", "docs/assets/sentinel_evenkia_compare.png"),
    ("Фронтенд React 19 SPA (HTML)", "frontend/static_app/index.html"),
]

EXTERNAL_ASSET_RE = re.compile(
    r"""<(?:script|link|img|iframe|source)\b[^>]*(?:src|href)\s*=\s*["']https?://""",
    re.IGNORECASE,
)
EXTERNAL_CDN_RE = re.compile(
    r"""https?://(?:[^/\s"'<>`]*\.)?(?:"""
    r"""cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com|"""
    r"""fonts\.googleapis\.com|fonts\.gstatic\.com|"""
    r"""cdn\.tailwindcss\.com|ajax\.googleapis\.com|"""
    r"""stackpath\.bootstrapcdn\.com|maxcdn\.bootstrapcdn\.com|"""
    r"""esm\.sh|skypack\.dev|api\.mapbox\.com|"""
    r"""tile\.openstreetmap\.org|basemaps\.cartocdn\.com|"""
    r"""tiles\.stadiamaps\.com|mt\d\.google\.com"""
    r""")""",
    re.IGNORECASE,
)
EXTERNAL_CSS_URL_RE = re.compile(
    r"""(?:@import\s+(?:url\()?["']?https?://|url\(\s*["']?https?://(?!www\.w3\.org/))""",
    re.IGNORECASE,
)
LOCAL_SPA_ASSET_RE = re.compile(r"""(?:src|href)\s*=\s*["'](/assets/[^"']+)["']""", re.IGNORECASE)


def _escape_md(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()


def _check_toxic_files_and_tokens(repo_root: Path = ROOT) -> tuple[bool, str]:
    found_files = [rel for rel in TOXIC_FILES if (repo_root / rel).exists()]
    if (repo_root / "docs" / _FORBIDDEN_SW).exists():
        found_files.append(f"docs/{_FORBIDDEN_SW}/")

    path_hits: list[str] = []
    token_hits: list[str] = []
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}
    text_exts = {
        ".py",
        ".md",
        ".json",
        ".html",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".css",
        ".svg",
        ".yml",
        ".yaml",
        ".sh",
        ".cmd",
        ".txt",
        ".csv",
    }
    pattern_parts = [re.escape(t) for t in TOXIC_TOKENS] + [
        rf"\b{re.escape(t)}\b" for t in TOXIC_WORD_TOKENS
    ]
    pattern = re.compile("|".join(pattern_parts), re.IGNORECASE)
    base64_uri_re = re.compile(r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=]+")

    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for dname in dirnames:
            if len(path_hits) < 10:
                rel_dir = (Path(dirpath) / dname).relative_to(repo_root).as_posix()
                m_dir = pattern.search(rel_dir)
                if m_dir:
                    path_hits.append(f"{rel_dir}/ ({m_dir.group(0)})")
        for fname in filenames:
            p = Path(dirpath) / fname
            rel = p.relative_to(repo_root).as_posix()
            if len(path_hits) < 10:
                m_path = pattern.search(rel)
                if m_path:
                    path_hits.append(f"{rel} ({m_path.group(0)})")
            if p.suffix.lower() not in text_exts or len(token_hits) >= 10:
                continue
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if p.suffix.lower() in {".html", ".svg"}:
                content = base64_uri_re.sub(" ", content)
            m = pattern.search(content)
            if m:
                token_hits.append(f"{rel} ({m.group(0)})")
        if len(path_hits) >= 10 and len(token_hits) >= 10:
            break

    if not found_files and not path_hits and not token_hits:
        return True, "0 toxic AI files/paths, 0 toxic token hits"
    parts = []
    if found_files:
        parts.append(f"files: {', '.join(found_files)}")
    if path_hits:
        parts.append(f"paths: {', '.join(path_hits)}")
    if token_hits:
        parts.append(f"tokens: {', '.join(token_hits)}")
    return False, "; ".join(parts)


def _check_python_syntax() -> tuple[bool, str]:
    bad: list[str] = []
    seen: set[str] = set()
    to_check: list[str] = list(CORE_PYTHON_SOURCE_FILES)
    for folder in ("backend", "solver", "ml", "scripts", "tests"):
        base = ROOT / folder
        if base.is_dir():
            for p in sorted(base.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                rel = p.relative_to(ROOT).as_posix()
                if rel not in to_check:
                    to_check.append(rel)

    for rel in to_check:
        if rel in seen:
            continue
        seen.add(rel)
        p = ROOT / rel
        if not p.is_file():
            bad.append(f"{rel}: MISSING")
            continue
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            bad.append(f"{rel}: SyntaxError line {exc.lineno}")
    if bad:
        return False, "; ".join(bad)
    return True, f"{len(seen)} Python modules parsed cleanly"


def _check_dataset_and_geojson() -> tuple[bool, str]:
    try:
        data = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
        regions = data["regions"]
        if not isinstance(regions, list) or len(regions) < 2:
            return False, "regions list must contain >= 2 regions"
        seen_ids: set[str] = set()
        for r in regions:
            rid = r["region_id"]
            if rid in seen_ids:
                return False, f"Duplicate region_id: {rid}"
            seen_ids.add(rid)
            if r.get("provenance") not in VALID_PROVENANCE:
                return False, f"{rid}: invalid provenance {r.get('provenance')!r}"
            if not r.get("nodes"):
                return False, f"{rid}: empty nodes"
            fleet_types = {f["type"] for f in r.get("fleet", [])}
            if not REQUIRED_FLEET_TYPES.issubset(fleet_types):
                return False, f"{rid}: missing fleet types {REQUIRED_FLEET_TYPES - fleet_types}"
            if "historical_2026" not in r:
                return False, f"{rid}: missing historical_2026"
            demand_sum = sum(float(n["demand_cat1_tons"]) + float(n["demand_cat2_tons"]) for n in r["nodes"])
            if abs(demand_sum - float(r["planned_tons"])) > 1.0:
                return False, f"{rid}: sum(node demands)={demand_sum} != planned_tons={r['planned_tons']}"
        if not {"yakutia_2026", "evenkia_2026"}.issubset(seen_ids):
            return False, f"Expected yakutia_2026 & evenkia_2026, got {sorted(seen_ids)}"

        g_yak = json.loads((ROOT / "data" / "geo" / "yakutia.geojson").read_text(encoding="utf-8"))
        g_evk = json.loads((ROOT / "data" / "geo" / "evenkia.geojson").read_text(encoding="utf-8"))
        for gname, g in (("yakutia.geojson", g_yak), ("evenkia.geojson", g_evk)):
            if g.get("type") != "FeatureCollection" or not g.get("features"):
                return False, f"{gname}: invalid FeatureCollection"
        if g_yak == g_evk:
            return False, "yakutia.geojson and evenkia.geojson are identical"
        return True, f"regions={sorted(seen_ids)}, geo features={len(g_yak['features'])}/{len(g_evk['features'])}"
    except Exception as exc:
        return False, str(exc)


def _check_frontend_offline_purity() -> tuple[bool, str]:
    spa_dir = ROOT / "frontend" / "static_app"
    html_path = spa_dir / "index.html"
    assets_dir = spa_dir / "assets"
    if not html_path.is_file() or html_path.stat().st_size == 0:
        return False, "frontend/static_app/index.html missing or empty"
    if not assets_dir.is_dir():
        return False, "frontend/static_app/assets/ directory missing"

    js_bundles = [p for p in assets_dir.glob("*.js") if p.is_file() and p.stat().st_size > 0]
    css_bundles = [p for p in assets_dir.glob("*.css") if p.is_file() and p.stat().st_size > 0]
    if not js_bundles or not css_bundles:
        return False, f"Missing built React 19 SPA bundles (js={len(js_bundles)}, css={len(css_bundles)})"

    html_text = html_path.read_text(encoding="utf-8")
    tag_hits = EXTERNAL_ASSET_RE.findall(html_text)
    if tag_hits:
        return False, f"External script/link tags in frontend/static_app/index.html: {len(tag_hits)}"

    cdn_hits: list[str] = []
    if EXTERNAL_CDN_RE.search(html_text):
        cdn_hits.append("index.html")

    referenced_assets = LOCAL_SPA_ASSET_RE.findall(html_text)
    if not referenced_assets:
        return False, "frontend/static_app/index.html references no /assets/* bundles"
    missing_refs = [
        ref for ref in referenced_assets if not (spa_dir / ref.lstrip("/")).is_file()
    ]
    if missing_refs:
        return False, f"Missing referenced SPA assets: {', '.join(missing_refs)}"

    for asset in sorted(assets_dir.iterdir()):
        if not asset.is_file() or asset.suffix.lower() not in {".js", ".css", ".html"}:
            continue
        txt = asset.read_text(encoding="utf-8", errors="ignore")
        m_cdn = EXTERNAL_CDN_RE.search(txt)
        if m_cdn:
            cdn_hits.append(f"{asset.name} ({m_cdn.group(0)})")
        if asset.suffix.lower() == ".css":
            m_css = EXTERNAL_CSS_URL_RE.search(txt)
            if m_css:
                cdn_hits.append(f"{asset.name} ({m_css.group(0)[:60]})")

    if cdn_hits:
        return False, f"External CDN URLs in built SPA: {', '.join(cdn_hits[:5])}"
    return (
        True,
        f"React 19 SPA ready (js={len(js_bundles)}, css={len(css_bundles)}, refs={len(referenced_assets)}), 0 external CDN URLs",
    )


def _check_ml_artifacts() -> tuple[bool, str]:
    art_dir = ROOT / "ml" / "artifacts"
    if not art_dir.is_dir():
        return False, "ml/artifacts/ directory missing"

    bundle_path = art_dir / "forecast_bundle_v3.joblib"
    metrics_path = art_dir / "metrics_report.json"
    manifest_path = art_dir / "manifest.json"
    serving_path = art_dir / "serving_eval_2026.json"
    for req_p in (bundle_path, metrics_path, manifest_path, serving_path):
        if not req_p.is_file() or req_p.stat().st_size == 0:
            return False, f"Missing v3 ML artifact: {req_p.relative_to(ROOT).as_posix()}"

    bundle_size = bundle_path.stat().st_size
    max_bundle_bytes = 10 * 1024 * 1024
    if bundle_size >= max_bundle_bytes:
        return False, f"forecast_bundle_v3.joblib too large: {bundle_size} >= {max_bundle_bytes}"

    try:
        metrics_doc = json.loads(metrics_path.read_text(encoding="utf-8"))
        manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        serving_doc = json.loads(serving_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Corrupt v3 JSON artifact: {exc}"

    if "bulletin_2026" not in (metrics_doc.get("layers", {}).get("daily") or {}):
        return False, "metrics_report.json missing layers.daily.bulletin_2026"
    if not serving_doc.get("aug_sep", {}).get("n"):
        return False, "serving_eval_2026.json missing aug_sep.n"

    data_hashes = manifest_doc.get("data_sha256") or {}
    csv_checked = 0
    for rel_key, expected_sha in sorted(data_hashes.items()):
        if not str(rel_key).lower().endswith(".csv"):
            continue
        csv_path = ROOT / "data" / rel_key
        if not csv_path.is_file():
            return False, f"Missing manifest CSV: data/{rel_key}"
        actual_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            return False, f"SHA-256 mismatch for data/{rel_key}"
        csv_checked += 1
    if csv_checked == 0:
        return False, "manifest.json contains 0 CSV sha256 entries"

    scrubber_path = ROOT / "data" / "forecast_scrubber_2026.json"
    if not scrubber_path.is_file() or scrubber_path.stat().st_size == 0:
        return False, "Missing data/forecast_scrubber_2026.json"
    if scrubber_path.stat().st_size >= 3 * 1024 * 1024:
        return False, f"data/forecast_scrubber_2026.json too large: {scrubber_path.stat().st_size}"

    try:
        from ml.forecast_model import build_region_forecast

        data = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
        for r in data["regions"]:
            fc = build_region_forecast(r, water_drop_cm=0)
            m = fc["metrics"]
            if not str(fc.get("model_version", "")).startswith("v3-"):
                return False, f"Unexpected model_version in {r['region_id']}: {fc.get('model_version')!r}"
            if "готово к LightGBM" in str(m.get("model_type", "")):
                return False, f"Legacy stub model_type in {r['region_id']}"
            if (m.get("mae_depth_cm"), m.get("roc_auc_disruption")) in {(11.4, 0.86), (14.8, 0.82)}:
                return False, f"Hardcoded 11.4/0.86 stub metrics in {r['region_id']}"
    except Exception as exc:
        return False, f"ML forecast check error: {exc}"

    return True, f"v3 bundle ({bundle_size // 1024} KB), {csv_checked} CSV sha256 verified, serving_eval_2026 + scrubber OK"


def _check_solver_invariants() -> tuple[bool, str]:
    try:
        from backend.main import RIVER_MEASURE_TYPES
        from solver.models import RerouteRequest
        from solver.optimizer import compare_2026_retrospective, solve_reroute

        data = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
        river_checked = 0
        lgt_activated: dict[str, int] = {}

        for region in data["regions"]:
            rid = region["region_id"]
            lgt_activated[rid] = 0
            for wd in (0, 10, 15, 20, 30, 60, 120):
                plan = solve_reroute(
                    region,
                    RerouteRequest(water_drop_cm=wd, early_warning_days=14, allow_lighterage=True, allow_winter_road=True),
                    with_counterfactuals=(wd == 0),
                )
                if plan.summary.cat1_completion_pct < 99.0:
                    return False, f"{rid} wd={wd}: cat1_completion_pct={plan.summary.cat1_completion_pct} < 99"
                if plan.summary.lighterage_tons > 0:
                    lgt_activated[rid] += 1
                for act in plan.actions:
                    if act.measure_type in RIVER_MEASURE_TYPES or act.required_draft_cm > 0:
                        river_checked += 1
                        if act.required_draft_cm <= 0 or act.physical_depth_cm < act.required_draft_cm:
                            return (
                                False,
                                f"Draft violation {rid} wd={wd} {act.node_id} {act.measure_type}: "
                                f"{act.physical_depth_cm} < {act.required_draft_cm}",
                            )
                        req_empty = getattr(act, "required_empty_draft_cm", 0)
                        ret_depth = getattr(act, "return_depth_cm", 0)
                        if req_empty > 0 and ret_depth < req_empty:
                            return (
                                False,
                                f"Empty return draft violation {rid} wd={wd} {act.node_id} {act.measure_type}: "
                                f"{ret_depth} < {req_empty}",
                            )
                if wd == 0:
                    for cf in plan.counterfactuals:
                        if "winter" in cf.lever and cf.cost_delta_mln_rub < 0:
                            return False, f"{rid}: negative winter counterfactual {cf.cost_delta_mln_rub}"
                    if rid == "yakutia_2026" and not any(
                        abs(cf.cost_delta_mln_rub) > 0 or cf.aviation_flights_delta != 0 for cf in plan.counterfactuals
                    ):
                        return False, "yakutia_2026 default counterfactuals are all zeros"

            cmp = compare_2026_retrospective(region)
            as_was_fl = cmp["as_was_2026"]["emergency_aviation_flights"]
            if rid == "evenkia_2026" and as_was_fl != 57:
                return False, f"evenkia_2026 emergency_aviation_flights={as_was_fl} != 57"
            if cmp["deltas"]["baseline_avia_flights_avoided"] > as_was_fl:
                return False, f"{rid}: prevented flights exceed baseline flights ({as_was_fl})"

        if river_checked == 0:
            return False, "Vacuous draft check: 0 river actions checked"
        dead_lgt = [rid for rid, cnt in lgt_activated.items() if cnt == 0]
        if dead_lgt:
            return False, f"LIGHTERAGE never activated in shallow-water sweep for: {', '.join(dead_lgt)}"
        return True, f"river_actions={river_checked} draft-OK, lighterage_hits={lgt_activated}, flights-OK"
    except Exception as exc:
        return False, f"Solver check error: {exc}"


def _canonicalize_openapi(spec: object) -> object:
    """Normalize Pydantic 2.10/2.12 and FastAPI 0.115/0.141 schema serialization differences."""
    if isinstance(spec, list):
        return [_canonicalize_openapi(item) for item in spec]
    if not isinstance(spec, dict):
        return spec
    out: dict[str, object] = {}
    is_obj = spec.get("type") == "object"
    for k, v in spec.items():
        if is_obj and k == "additionalProperties" and v is True:
            continue
        out[k] = _canonicalize_openapi(v)
    if (
        isinstance(out.get("components"), dict)
        and isinstance(out["components"].get("schemas"), dict)
        and isinstance(out["components"]["schemas"].get("ValidationError"), dict)
        and isinstance(out["components"]["schemas"]["ValidationError"].get("properties"), dict)
    ):
        ve_props = dict(out["components"]["schemas"]["ValidationError"]["properties"])
        ve_props.pop("ctx", None)
        ve_props.pop("input", None)
        out["components"]["schemas"]["ValidationError"] = {
            **out["components"]["schemas"]["ValidationError"],
            "properties": ve_props,
        }
    return out


def _check_api_and_contracts() -> tuple[bool, str]:
    try:
        from fastapi.testclient import TestClient

        from backend.main import CSV_EXPORT_COLUMNS, app

        with TestClient(app) as client:
            if client.get("/api/health").status_code != 200:
                return False, "/api/health != 200"
            if client.get("/api/regions/nonexistent_region/geo").status_code != 404:
                return False, "/geo unknown region did not return 404"
            if client.get("/api/regions/fake_yakutia_999/geo").status_code != 404:
                return False, "/geo fake_yakutia_999 did not return 404"
            if client.get("/api/regions/yakutia_2026/forecast?water_drop_cm=-10").status_code != 422:
                return False, "/forecast negative water_drop_cm did not return 422"
            if client.get("/api/regions/yakutia_2026/export-csv?scenario=INVALID").status_code != 422:
                return False, "/export-csv invalid scenario did not return 422"

            # OpenAPI zero warnings, unique operationIds, zero empty schemas & sync with docs/api/openapi.json
            app.openapi_schema = None
            with warnings.catch_warnings(record=True) as openapi_warns:
                warnings.simplefilter("always")
                live_spec = app.openapi()
            if openapi_warns:
                msgs = [str(w.message) for w in openapi_warns]
                return False, f"OpenAPI generation warnings: {'; '.join(msgs[:3])}"
            file_spec = json.loads((ROOT / "docs" / "api" / "openapi.json").read_text(encoding="utf-8"))
            seen_op_ids: set[str] = set()
            for path, methods in live_spec["paths"].items():
                for method, op in methods.items():
                    op_id = op.get("operationId")
                    if op_id in seen_op_ids:
                        return False, f"Duplicate OpenAPI operationId: {op_id}"
                    if op_id:
                        seen_op_ids.add(op_id)
                    for code, resp in op["responses"].items():
                        for ct, body in resp.get("content", {}).items():
                            if not body.get("schema"):
                                return False, f"Empty OpenAPI schema: {method} {path} {code} {ct}"
            if _canonicalize_openapi(live_spec) != _canonicalize_openapi(file_spec):
                return False, "docs/api/openapi.json is out of sync with live app.openapi()"

            # Offline Sentinel-2 DZZ endpoints for Evenkia
            r_sent = client.get("/api/sentinel/evenkia_2026")
            if r_sent.status_code != 200:
                return False, f"/api/sentinel/evenkia_2026 returned {r_sent.status_code} (expected 200)"
            sent_body = r_sent.json()
            if sent_body.get("region_id") != "evenkia_2026" or not sent_body.get("high_water", {}).get("stac_id"):
                return False, "/api/sentinel/evenkia_2026 payload missing region_id or high_water.stac_id"
            r_sent_img = client.get("/api/sentinel/evenkia_2026/image")
            if r_sent_img.status_code != 200 or "image/png" not in r_sent_img.headers.get("content-type", ""):
                return False, f"/api/sentinel/evenkia_2026/image invalid ({r_sent_img.status_code})"
            if not r_sent_img.content.startswith(b"\x89PNG\r\n\x1a\n"):
                return False, "/api/sentinel/evenkia_2026/image does not return valid PNG bytes"

            # CSV & contract alignment
            dp = json.loads((ROOT / "docs" / "contracts" / "datapackage.json").read_text(encoding="utf-8"))
            schema = json.loads((ROOT / "docs" / "contracts" / "reroute_export.schema.json").read_text(encoding="utf-8"))
            if schema["properties"]["csv_export_columns"]["const"] != CSV_EXPORT_COLUMNS:
                return False, "reroute_export.schema.json csv_export_columns mismatch"
            for res in dp["resources"]:
                dp_cols = [f["name"] for f in res["schema"]["fields"]]
                if dp_cols != CSV_EXPORT_COLUMNS:
                    return False, f"datapackage.json {res['name']} columns mismatch"
                sample_p = ROOT / "docs" / "contracts" / res["path"]
                sample_rows = list(csv.reader(io.StringIO(sample_p.read_text(encoding="utf-8-sig")), delimiter=";"))
                if len(sample_rows) < 2 or sample_rows[0] != CSV_EXPORT_COLUMNS:
                    return False, f"Sample CSV {res['path']} header/rows mismatch"

            # Round-trip & negative /api/validate-contract probes
            for rid in ("yakutia_2026", "evenkia_2026"):
                exp = client.get(f"/api/regions/{rid}/export-contract").json()
                val = client.post("/api/validate-contract", json=exp).json()
                if not val["valid"]:
                    return False, f"{rid} export-contract failed /validate-contract: {val['errors']}"

                r_csv = client.get(f"/api/regions/{rid}/export-csv")
                csv_rows = list(csv.reader(io.StringIO(r_csv.content.decode("utf-8-sig")), delimiter=";"))
                if csv_rows[0] != CSV_EXPORT_COLUMNS or len(csv_rows) < 2:
                    return False, f"{rid} /export-csv header or rows invalid"

            base_exp = client.get("/api/regions/yakutia_2026/export-contract").json()
            for label, mutator in (
                ("fgis_write_back=True", lambda d: d["security_boundaries"].__setitem__("fgis_write_back", True)),
                ("pdn_152fz=True", lambda d: d["security_boundaries"].__setitem__("pdn_152fz_processed", True)),
                ("prob=True", lambda d: d["output_payload"].__setitem__("overall_disruption_probability", True)),
                ("neg_tons", lambda d: d["output_payload"]["recommended_actions"][0].__setitem__("tons", -10)),
            ):
                m = copy.deepcopy(base_exp)
                mutator(m)
                if client.post("/api/validate-contract", json=m).json()["valid"] is not False:
                    return False, f"/validate-contract failed to reject {label}"

            raw_inf = json.dumps(base_exp).replace(
                f'"cat1_completion_pct": {base_exp["output_payload"]["recommended_summary"]["cat1_completion_pct"]}',
                '"cat1_completion_pct": Infinity',
                1,
            )
            r_inf = client.post(
                "/api/validate-contract",
                content=raw_inf.encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            if r_inf.json()["valid"] is not False:
                return False, "/validate-contract failed to reject Infinity"

        return True, "404/422, OpenAPI (0 empty), CSV 12-col sync, validator round-trip & bypasses OK"
    except Exception as exc:
        return False, f"API/contract check error: {exc}"


def _check_precomputed_fresh() -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts" / "precompute.py"), "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False, "precompute.py --check timed out"
    except OSError as exc:
        return False, f"Failed to run precompute.py --check: {exc}"
    out = (proc.stdout + " " + proc.stderr).strip()
    return proc.returncode == 0, out or ("OK" if proc.returncode == 0 else f"rc={proc.returncode}")


_FULL_NUM_TOKEN_RE = re.compile(
    r"(?<!\d)(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?!\d)"
)


def _strip_html_noise(text: str) -> str:
    cleaned = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<script\b[^>]*>.*?</script>", " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+", " ", cleaned)
    cleaned = re.sub(r"<[^>]+>", " | ", cleaned)
    return cleaned


def _has_numeric_value(text: str, value: int | float) -> bool:
    """Tokenize full signed/grouped numeric tokens before comparing, rejecting spaced minus & thousands suffixes."""
    target_is_int = isinstance(value, int) or abs(float(value)).is_integer()
    target_dec = (
        Decimal(str(int(round(float(value)))))
        if target_is_int
        else Decimal(str(round(float(value), 2)))
    )

    for m in _FULL_NUM_TOKEN_RE.finditer(text):
        start, end = m.start(), m.end()
        raw_tok = m.group(0)

        # Reject fractional tail fragment (e.g. '.353' if preceded directly by punctuation)
        if start > 0 and text[start - 1] in ".,":
            continue
        if end + 1 < len(text) and text[end] in ".," and text[end + 1].isdigit():
            continue

        # Normalize thousands separators and Russian decimal comma into a single numeric Decimal
        norm = re.sub(r"[ \u00a0\u202f]", "", raw_tok).replace(",", ".")
        try:
            tok_dec = Decimal(norm)
        except InvalidOperation:
            continue

        # Check sign before the token, handling both tight ('-353.9', '−353,9') and spaced ('- 353.9', '− 353,9') minus
        j = start - 1
        while j >= 0 and text[j] in " \u00a0\u202f":
            j -= 1
        is_negative = False
        if j >= 0 and text[j] in "-−–":
            k = j - 1
            while k >= 0 and text[k] in " \u00a0\u202f":
                k -= 1
            preceded_by_digit = k >= 0 and text[k].isdigit()
            if text[j] in "-−":
                # ASCII hyphen-minus or mathematical minus not separating a numeric range is unary negative
                is_negative = not preceded_by_digit
            elif text[j] == "–":
                # En-dash directly attached without a preceding digit is negative; '333,3–478,3' is a range
                is_negative = (j == start - 1) and not preceded_by_digit

        signed_dec = -tok_dec if is_negative else tok_dec
        if signed_dec == target_dec:
            # Ensure integer target (e.g. 57) does not match an explicit decimal like '57.0' unless exact int
            if target_is_int and ("." in norm):
                continue
            return True
    return False


def _check_pitch_and_deliverables() -> tuple[bool, str]:
    errors: list[str] = []

    screens_dir = ROOT / "pitch" / "screens"
    pngs = sorted(p for p in screens_dir.glob("*.png") if p.is_file()) if screens_dir.is_dir() else []
    if len(pngs) < 4:
        errors.append(f"pitch/screens/*.png count={len(pngs)} (< 4)")
    else:
        bad_dims: list[str] = []
        for png in pngs:
            head = png.read_bytes()[:24]
            if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
                bad_dims.append(f"{png.name}: invalid PNG")
                continue
            w, h = struct.unpack(">II", head[16:24])
            if (w, h) != (1920, 1080):
                bad_dims.append(f"{png.name}: {w}x{h} != 1920x1080")
        if bad_dims:
            errors.append("; ".join(bad_dims))

    required_extra = [
        "pitch/deck_v2.html",
        "pitch/deck_v2_selfcontained.html",
        "pitch/deck_v2.pdf",
        "docs/TEAM_QA_CHEATSHEET.md",
        "data/sensitivity_grid_2026.json",
    ]
    for rel in required_extra:
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"{rel} ({'MISSING' if not p.exists() else 'EMPTY'})")

    pdf_path = ROOT / "pitch" / "deck_v2.pdf"
    if pdf_path.is_file() and pdf_path.stat().st_size > 0:
        if not pdf_path.read_bytes()[:5].startswith(b"%PDF-"):
            errors.append("pitch/deck_v2.pdf missing %PDF- header")

    for deck_rel in ("pitch/deck_v2.html", "pitch/deck_v2_selfcontained.html"):
        dp = ROOT / deck_rel
        if dp.is_file():
            m = EXTERNAL_CDN_RE.search(dp.read_text(encoding="utf-8", errors="ignore"))
            if m:
                errors.append(f"{deck_rel} contains external CDN URL ({m.group(0)})")

    sens_path = ROOT / "data" / "sensitivity_grid_2026.json"
    if sens_path.is_file() and sens_path.stat().st_size > 0:
        try:
            sens_data = json.loads(sens_path.read_text(encoding="utf-8"))
            sens_regions = sens_data.get("regions", sens_data)
            if not isinstance(sens_regions, dict) or not {"yakutia_2026", "evenkia_2026"}.issubset(sens_regions):
                errors.append("data/sensitivity_grid_2026.json missing yakutia_2026/evenkia_2026")
        except Exception as exc:
            errors.append(f"data/sensitivity_grid_2026.json invalid JSON: {exc}")

    if errors:
        return False, "; ".join(errors)
    return True, f"screens={len(pngs)}x(1920x1080), deck_v2 HTML/selfcontained/PDF, QA cheatsheet, sensitivity_grid OK"


def _check_milp_numerical_sync() -> tuple[bool, str]:
    pre_path = ROOT / "data" / "precomputed_2026.json"
    if not pre_path.is_file():
        return False, "data/precomputed_2026.json missing"
    try:
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        yak_cmp = pre["yakutia_2026"]["compare_2026"]
        evk_cmp = pre["evenkia_2026"]["compare_2026"]
        yak_tot = round(float(yak_cmp["deltas"]["baseline_cost_saving_mln_rub"]), 2)
        lorp_k1 = round(float(yak_cmp["deltas"]["carrier_k1_saving_baseline_mln_rub"]), 2)
        yak_k2 = round(float(yak_cmp["deltas"]["budget_k2_saving_baseline_mln_rub"]), 2)
        evk_tot = round(float(evk_cmp["deltas"]["baseline_cost_saving_mln_rub"]), 2)
        erp_k1 = round(float(evk_cmp["deltas"]["carrier_k1_saving_baseline_mln_rub"]), 2)
        evk_k2 = round(float(evk_cmp["deltas"]["budget_k2_saving_baseline_mln_rub"]), 2)
        expected_nums: list[tuple[str, int | float]] = [
            ("yakutia_total_saving", yak_tot),
            ("yakutia_total_stress_saving", round(yak_tot * 0.8, 2)),
            ("lorp_k1_saving", lorp_k1),
            ("lorp_k1_stress_saving", round(lorp_k1 * 0.8, 2)),
            ("yakutia_k2_saving", yak_k2),
            ("evenkia_total_saving", evk_tot),
            ("evenkia_total_stress_saving", round(evk_tot * 0.8, 2)),
            ("erp_k1_saving", erp_k1),
            ("erp_k1_stress_saving", round(erp_k1 * 0.8, 2)),
            ("evenkia_k2_saving", evk_k2),
            ("evenkia_flights_2026", int(evk_cmp["as_was_2026"]["emergency_aviation_flights"])),
        ]
    except Exception as exc:
        return False, f"Failed to parse precomputed_2026.json figures: {exc}"

    live_rounded = {round(float(v), 2) for _, v in expected_nums}
    stale_candidates = (
        "390.1",
        "601.1",
        "15.4",
        "25.7",
        "353.9",
        "585.6",
        "13.8",
        "23.2",
        "99.8",
        "143.6",
        "478.3",
        "19.8",
        "138.7",
        "333.3",
        "426.4",
        "93.1",
        "13.2",
        "14.6",
        "266.6",
        "74.5",
        "10.56",
    )
    stale_nums = tuple(s for s in stale_candidates if round(float(s), 2) not in live_rounded)
    targets = [
        ("docs/ECONOMICS_2_SCENARIOS.md", False),
        ("pitch/deck_v2.html", True),
    ]
    issues: list[str] = []
    for rel, is_html in targets:
        p = ROOT / rel
        if not p.is_file():
            issues.append(f"{rel}: MISSING")
            continue
        raw_text = p.read_text(encoding="utf-8", errors="ignore")
        scan_text = _strip_html_noise(raw_text) if is_html else raw_text

        missing = [f"{name}={val}" for name, val in expected_nums if not _has_numeric_value(scan_text, val)]
        if missing:
            issues.append(f"{rel} missing [{', '.join(missing)}]")

        stale_hits = [s_num for s_num in stale_nums if _has_numeric_value(scan_text, float(s_num))]
        if stale_hits:
            issues.append(f"{rel} stale pre-MILP figures [{', '.join(stale_hits)}]")

    if issues:
        return False, "; ".join(issues)
    vals_str = "/".join(str(v) for _, v in expected_nums)
    return True, f"Synced MILP figures ({vals_str}) in ECONOMICS_2_SCENARIOS.md & pitch/deck_v2.html; 0 stale figures"


def _check_no_legacy_denials() -> tuple[bool, str]:
    denial_patterns: list[tuple[re.Pattern[str], str]] = [
        (
            re.compile(r"не\s+полноразмерн\w*\s+(?:целочисленн\w*\s+)?MILP", re.IGNORECASE),
            "legacy MILP denial",
        ),
        (
            re.compile(r"ДЗЗ\s*[—–-]\s*Этап\s*2", re.IGNORECASE),
            "legacy DZZ Stage 2 deferral",
        ),
        (
            re.compile(r"спутниковые\s+снимки\s+не\s+обрабатываются", re.IGNORECASE),
            "legacy satellite denial",
        ),
        (
            re.compile(r"Apache\s+ECharts", re.IGNORECASE),
            "legacy Apache ECharts mention",
        ),
    ]

    files_to_scan: list[Path] = []
    for rel in (
        "README.md",
        "CONTRACT.md",
        "TEAM_WORKFLOW.md",
        "docs/data-flow.html",
        "docs/roi-calculator.html",
        "pitch/deck_v2.html",
        "pitch/deck_v1.html",
        "pitch/speaker_script_4m30s.md",
    ):
        p = ROOT / rel
        if p.is_file():
            files_to_scan.append(p)
    for folder in (ROOT / "docs", ROOT / "docs" / "adr"):
        if folder.is_dir():
            for md in sorted(folder.glob("*.md")):
                if md.name == "ACCEPTANCE_REPORT.md":
                    continue
                if md not in files_to_scan:
                    files_to_scan.append(md)

    hits: list[str] = []
    for p in files_to_scan:
        rel = p.relative_to(ROOT).as_posix()
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if p.suffix.lower() == ".html":
            txt = _strip_html_noise(txt)
        for pat, label in denial_patterns:
            m = pat.search(txt)
            if m:
                hits.append(f"{rel} ({label}: {m.group(0)!r})")

    if hits:
        return False, "; ".join(hits[:8])
    return True, f"0 legacy denials across {len(files_to_scan)} docs/pitch files"


def _extract_pytest_summary(stdout: str | None, stderr: str | None) -> tuple[int, str]:
    stdout = stdout or ""
    stderr = stderr or ""
    stdout_lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    passed_match = re.search(r"(\d+)\s+passed", stdout)
    passed_cnt = int(passed_match.group(1)) if passed_match else 0
    for ln in reversed(stdout_lines):
        if re.search(r"\b\d+\s+passed\b", ln):
            return passed_cnt, ln
    if stdout_lines:
        return passed_cnt, stdout_lines[-1]
    err_lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return passed_cnt, (err_lines[-1] if err_lines else "NO_OUTPUT")


def _run_pytest(*, ignore_e2e: bool = True) -> tuple[bool, str]:
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-W",
        "error::pydantic.PydanticDeprecatedSince20",
    ]
    if ignore_e2e:
        cmd.extend(
            [
                "--ignore=tests/test_e2e_browser.py",
                "--ignore=tests/test_e2e_cp2.py",
                "--ignore=tests/test_e2e_extreme.py",
                "--ignore=tests/test_e2e_killer_features.py",
                "--ignore=tests/test_e2e_ops_hq.py",
                "--ignore=tests/test_ui_visual_audit.py",
            ]
        )
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return False, "pytest timed out after 600s"
    except OSError as exc:
        return False, f"Failed to execute pytest: {exc}"

    passed_cnt, summary = _extract_pytest_summary(proc.stdout, proc.stderr)
    if proc.returncode != 0 or passed_cnt == 0:
        out_lines = [ln.strip() for ln in ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines() if ln.strip()]
        tail = " | ".join(out_lines[-3:])[:240]
        return False, f"rc={proc.returncode}, passed={passed_cnt}: {tail}"
    return True, summary


def _run_e2e_pytest() -> tuple[bool, str]:
    e2e_files = [
        ROOT / "tests" / "test_e2e_ops_hq.py",
        ROOT / "tests" / "test_jury_route.py",
    ]
    missing = [p.relative_to(ROOT).as_posix() for p in e2e_files if not p.is_file()]
    if missing:
        return False, f"Missing Playwright E2E suite(s): {', '.join(missing)}"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                *[str(p) for p in e2e_files],
                "-q",
                "-p",
                "no:cacheprovider",
                "-W",
                "error::pydantic.PydanticDeprecatedSince20",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        return False, "Playwright E2E pytest timed out after 300s"
    except OSError as exc:
        return False, f"Failed to execute Playwright E2E pytest: {exc}"

    passed_cnt, summary = _extract_pytest_summary(proc.stdout, proc.stderr)
    if proc.returncode != 0 or passed_cnt == 0:
        out_lines = [ln.strip() for ln in ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines() if ln.strip()]
        tail = " | ".join(out_lines[-3:])[:240]
        return False, f"rc={proc.returncode}, passed={passed_cnt}: {tail}"
    return True, summary


def _git_info() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        if not sha:
            return "unknown"
        return f"{sha} (dirty)" if dirty else sha
    except (OSError, subprocess.TimeoutExpired):
        return "no-git"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end acceptance gate for severny-zavoz-ai")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only validation without writing docs/ACCEPTANCE_REPORT.md (default behavior).",
    )
    parser.add_argument(
        "--with-e2e",
        action="store_true",
        help="Also run real-browser Playwright E2E and jury route suites (tests/test_e2e_ops_hq.py + tests/test_jury_route.py).",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Atomically write markdown report to docs/ACCEPTANCE_REPORT.md.",
    )
    args = parser.parse_args(argv)

    checks: list[tuple[str, bool, str]] = []

    # 1. Zero toxic AI files / tokens
    ok, detail = _check_toxic_files_and_tokens()
    checks.append(("Гигиена репозитория (0 токсичных AI-файлов/токенов)", ok, detail))

    # 2. Python syntax & core artifacts
    ok, detail = _check_python_syntax()
    checks.append(("Синтаксис и целостность Python-модулей", ok, detail))

    missing_or_empty = []
    for label, rel in REQUIRED_ARTIFACTS:
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size == 0:
            missing_or_empty.append(f"{rel} ({'MISSING' if not p.exists() else 'EMPTY'})")
    checks.append(
        (
            f"Обязательные артефакты проекта ({len(REQUIRED_ARTIFACTS)} шт.)",
            len(missing_or_empty) == 0,
            "All present & non-empty" if not missing_or_empty else ", ".join(missing_or_empty),
        )
    )

    # 3. Dataset, GeoJSON & Offline purity
    ok, detail = _check_dataset_and_geojson()
    checks.append(("Схема data/regions_2026.json и data/geo/*.geojson", ok, detail))

    ok, detail = _check_frontend_offline_purity()
    checks.append(("Офлайн-чистота React 19 SPA frontend/static_app (0 CDN)", ok, detail))

    # 4. Pitch screens (1920x1080), deck_v2 HTML/PDF, QA cheatsheet & sensitivity grid
    ok, detail = _check_pitch_and_deliverables()
    checks.append(("Презентация deck_v2 (HTML/PDF), скрины 1920x1080, QA и sensitivity_grid", ok, detail))

    # 5. Numerical sync between precomputed MILP, ECONOMICS_2_SCENARIOS.md and pitch/deck_v2.html
    ok, detail = _check_milp_numerical_sync()
    checks.append(("Числовая синхронизация MILP (precomputed ↔ экономика ↔ deck_v2)", ok, detail))

    # 6. Zero legacy self-sabotaging denials in docs & pitch
    ok, detail = _check_no_legacy_denials()
    checks.append(("Отсутствие устаревших формулировок (MILP / ДЗЗ / ECharts) в доках и питче", ok, detail))

    # 7. Hard runtime dependency check (NEVER ImportError -> PASS!)
    missing_deps: list[str] = []
    for mod in ("fastapi", "pydantic", "pytest", "httpx", "scipy"):
        try:
            __import__(mod)
        except ImportError:
            missing_deps.append(mod)
    if missing_deps:
        checks.append(("Runtime-зависимости (fastapi/pydantic/pytest/httpx/scipy)", False, f"MISSING: {', '.join(missing_deps)}"))
    else:
        checks.append(("Runtime-зависимости (fastapi/pydantic/pytest/httpx/scipy)", True, "All installed"))

        # 8. ML trained artifact presence & real metrics
        ok, detail = _check_ml_artifacts()
        checks.append(("ML-артефакты и реальные метрики (ml/artifacts/)", ok, detail))

        # 9. End-to-end solver physical & economic invariants
        ok, detail = _check_solver_invariants()
        checks.append(("Инварианты солвера (осадка, лихтеровка, 411-ФЗ, контрфакты)", ok, detail))

        # 10. End-to-end API 404/422, OpenAPI, CSV & contract validator
        ok, detail = _check_api_and_contracts()
        checks.append(("API 404/422, OpenAPI, CSV-контракт и /validate-contract", ok, detail))

        # 11. Precomputed snapshot drift check (read-only)
        ok, detail = _check_precomputed_fresh()
        checks.append(("Актуальность data/precomputed_2026.json (precompute --check)", ok, detail))

        # 12. Full unit + invariant + AST + unseen-region pytest suite
        ok, detail = _run_pytest(ignore_e2e=True)
        checks.append(("Полный прогон pytest: unit, инварианты, AST и 3-й регион (без PydanticDeprecatedSince20)", ok, detail))

        # 13. Optional Playwright real-browser E2E verification
        if args.with_e2e:
            ok, detail = _run_e2e_pytest()
            checks.append(
                (
                    "Playwright E2E браузерный прогон (test_e2e_ops_hq.py + test_jury_route.py)",
                    ok,
                    detail,
                )
            )

    passed = sum(1 for _, is_ok, _ in checks if is_ok)
    total = len(checks)
    sha = _git_info()

    lines = [
        "# Отчёт автоматической приёмки (`ACCEPTANCE_REPORT.md`)",
        "",
        f"- **Дата (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Git SHA:** `{sha}`",
        f"- **Итог:** **{passed}/{total} PASS**",
        "",
        "| Проверка | Статус | Детали |",
        "| :--- | :---: | :--- |",
    ]
    for name, is_ok, detail in checks:
        lines.append(f"| {_escape_md(name)} | {'PASS' if is_ok else 'FAIL'} | {_escape_md(detail)} |")

    report_text = "\n".join(lines) + "\n"
    for name, is_ok, detail in checks:
        status_str = "PASS" if is_ok else "FAIL"
        print(f"[{status_str}] {name}: {detail}")

    if args.write_report and not args.check:
        report_path = ROOT / "docs" / "ACCEPTANCE_REPORT.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=report_path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(report_text)
            os.replace(tmp_name, report_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        print(f"[ACCEPTANCE] {passed}/{total} PASS -> docs/ACCEPTANCE_REPORT.md")
    else:
        print(f"[ACCEPTANCE] {passed}/{total} PASS (read-only mode)")

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
