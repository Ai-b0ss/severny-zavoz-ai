from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.skip(
    reason="HUD v7 contract (.panel-dock inspector, Ctrl+K palette, drop-in, season scrubber) was replaced by the Geo center + Ops HQ v8; the new contract is covered by tests/test_e2e_ops_hq.py"
)
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from backend.main import CSV_EXPORT_COLUMNS, RIVER_MEASURE_TYPES, SEASON_SPECS

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_SCHEMA_PATH = ROOT / "docs" / "contracts" / "reroute_export.schema.json"
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
VALID_PROVENANCE = {"FACT_2026", "MODEL", "ASSUMPTION"}


@dataclass
class _ExtremeSession:
    url: str
    context: BrowserContext
    page: Page
    blocked_external: list[str]
    console_errors: list[str]
    page_errors: list[str]
    http_5xx: list[str]
    http_4xx: list[str]

    def reset_errors(self) -> None:
        self.blocked_external.clear()
        self.console_errors.clear()
        self.page_errors.clear()
        self.http_5xx.clear()
        self.http_4xx.clear()

    def assert_clean(self, context_label: str = "") -> None:
        prefix = f"[{context_label}] " if context_label else ""
        assert self.blocked_external == [], f"{prefix}External network requests attempted: {self.blocked_external}"
        assert self.console_errors == [], f"{prefix}Browser console.error detected: {self.console_errors}"
        assert self.page_errors == [], f"{prefix}Uncaught pageerror detected: {self.page_errors}"
        assert self.http_5xx == [], f"{prefix}HTTP 5xx responses detected: {self.http_5xx}"
        assert self.http_4xx == [], f"{prefix}Unexpected HTTP 4xx responses detected: {self.http_4xx}"


def _find_chrome_binary() -> str | None:
    for name in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "chrome",
        "msedge",
    ):
        found = shutil.which(name)
        if found:
            return found

    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    prog_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")

    candidates = [
        str(Path(prog_files) / "Google" / "Chrome" / "Application" / "chrome.exe"),
        str(Path(prog_files_x86) / "Google" / "Chrome" / "Application" / "chrome.exe"),
        str(Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe") if local_app else "",
        str(Path(prog_files_x86) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
        str(Path(prog_files) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate

    if local_app:
        pw_root = Path(local_app) / "ms-playwright"
        if pw_root.is_dir():
            for exe in sorted(pw_root.glob("chromium-*/chrome-win*/chrome.exe"), reverse=True):
                if exe.is_file():
                    return str(exe)
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _health_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=1.5) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("status") == "ok" and bool(data.get("frontend_ready"))
    except Exception:
        return False


@pytest.fixture(scope="module")
def extreme_server_url() -> str:
    """Start live uvicorn backend.main:app on a dedicated OS-assigned ephemeral port with guaranteed teardown."""
    port = _pick_free_port()
    assert port != 8000, "Ephemeral port must not collide with default 8000"
    url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if _health_ready(url):
                break
            if proc.poll() is not None:
                raise RuntimeError(f"uvicorn exited prematurely with code {proc.returncode}")
            time.sleep(0.1)
        else:
            raise RuntimeError(f"uvicorn failed /api/health at {url} within 25s")
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)


@pytest.fixture(scope="module")
def extreme_browser() -> Browser:
    chrome_bin = _find_chrome_binary()
    launch_kwargs: dict[str, Any] = {
        "headless": True,
        "args": [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--no-sandbox",
            "--disable-dev-shm-usage",
        ],
    }
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(**launch_kwargs)
        except Exception:
            if not chrome_bin:
                raise
            launch_kwargs["executable_path"] = chrome_bin
            browser = p.chromium.launch(**launch_kwargs)
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture(scope="module")
def extreme_session(extreme_browser: Browser, extreme_server_url: str) -> _ExtremeSession:
    """Single warm, offline-firewalled Chromium context with downloads enabled."""
    context = extreme_browser.new_context(
        viewport={"width": 1920, "height": 1080},
        device_scale_factor=1,
        accept_downloads=True,
    )
    blocked_external: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    http_5xx: list[str] = []
    http_4xx: list[str] = []

    parsed_base = urllib.parse.urlparse(extreme_server_url)
    allowed_netloc = parsed_base.netloc

    def _route_guard(route: Any) -> None:
        req_url = route.request.url
        parsed = urllib.parse.urlparse(req_url)
        if parsed.scheme in {"data", "blob", "about"}:
            route.continue_()
            return
        if parsed.scheme in {"http", "https"} and parsed.netloc == allowed_netloc:
            route.continue_()
            return
        if parsed.hostname in {"127.0.0.1", "localhost"} and parsed.port == parsed_base.port:
            route.continue_()
            return
        blocked_external.append(req_url)
        route.abort("blockedbyclient")

    context.route("**/*", _route_guard)
    page = context.new_page()

    def _on_response(resp: Any) -> None:
        if resp.status >= 500:
            http_5xx.append(f"{resp.status} {resp.url}")
        elif resp.status >= 400 and not resp.url.rstrip("/").endswith("/favicon.ico"):
            http_4xx.append(f"{resp.status} {resp.url}")

    def _on_console(msg: Any) -> None:
        if msg.type != "error":
            return
        if "favicon.ico" in msg.text:
            return
        if "status of 404" in msg.text and not http_4xx and not http_5xx:
            return
        console_errors.append(msg.text)

    page.on("response", _on_response)
    page.on("console", _on_console)
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))

    page.goto(extreme_server_url, wait_until="domcontentloaded", timeout=25000)
    page.wait_for_selector(".panel-dock", timeout=15000)
    # The tactical HUD starts with the inspector collapsed to its KPI pill on the "Окна" tab;
    # the analytical suites start from the open inspector on the forecast tab.
    page.locator(".dock-launcher").click()
    page.locator('button[data-tab="forecast"]').click()
    page.wait_for_selector(".kpi-grid", timeout=15000)
    page.wait_for_selector('[data-map-surface="true"]', timeout=15000)
    _wait_no_skeleton(page)

    session = _ExtremeSession(
        url=extreme_server_url,
        context=context,
        page=page,
        blocked_external=blocked_external,
        console_errors=console_errors,
        page_errors=page_errors,
        http_5xx=http_5xx,
        http_4xx=http_4xx,
    )
    try:
        yield session
    finally:
        context.close()


@pytest.fixture(scope="module")
def baseline_api_truth(extreme_session: _ExtremeSession) -> dict[str, Any]:
    """Fetch canonical API ground truth once per module for strict UI-vs-API consistency checks."""
    req = extreme_session.page.request
    base = extreme_session.url
    regions = {r["region_id"]: r for r in req.get(f"{base}/api/regions?season=all").json()}
    forecasts = {
        rid: req.get(f"{base}/api/regions/{rid}/forecast?water_drop_cm=0&season=all").json()
        for rid in ("yakutia_2026", "evenkia_2026")
    }
    compares = {
        rid: req.get(f"{base}/api/regions/{rid}/compare-2026").json()
        for rid in ("yakutia_2026", "evenkia_2026")
    }
    return {"regions": regions, "forecasts": forecasts, "compares": compares}


def _wait_no_skeleton(page: Page, timeout: int = 12000) -> None:
    page.wait_for_function("() => !document.querySelector('.panel-skeleton')", timeout=timeout)


def _wait_two_frames(page: Page) -> None:
    page.evaluate("() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")


def _select_region(page: Page, region_id: str) -> None:
    surface = page.locator('[data-map-surface="true"]')
    if surface.get_attribute("data-region") != region_id:
        page.locator(f'button[data-region="{region_id}"]').click()
        page.wait_for_function(
            "(rid) => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-region') === rid",
            arg=region_id,
            timeout=10000,
        )
    _wait_no_skeleton(page)


def _select_tab(page: Page, tab_id: str) -> None:
    btn = page.locator(f'button[data-tab="{tab_id}"]')
    if btn.get_attribute("aria-selected") != "true":
        btn.click()
        page.wait_for_function(
            "(tid) => document.querySelector(`button[data-tab=\"${tid}\"]`)?.getAttribute('aria-selected') === 'true'",
            arg=tab_id,
            timeout=8000,
        )
    _wait_no_skeleton(page)


def _select_map_mode(page: Page, label: str, expected_mode: str) -> None:
    mode_btn = page.locator('div[aria-label="Режим карты"] button', has_text=label).first
    mode_btn.click()
    page.wait_for_function(
        "(m) => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-mode') === m",
        arg=expected_mode,
        timeout=8000,
    )


def _ensure_dock_open(page: Page) -> None:
    if page.locator(".shell.dock-collapsed").count() > 0:
        page.locator(".dock-launcher").click()
        page.wait_for_function(
            "() => !document.querySelector('.shell')?.classList.contains('dock-collapsed')",
            timeout=5000,
        )


def _is_reroute_post(
    resp: Any,
    rid: str,
    *,
    scenario: str | None = None,
    water_drop_cm: int | None = None,
    early_warning_days: int | None = None,
    allow_lighterage: bool | None = None,
    allow_winter_road: bool | None = None,
    season: str | None = None,
) -> bool:
    if f"/api/regions/{rid}/reroute" not in resp.url or resp.request.method != "POST" or resp.status != 200:
        return False
    if season is not None:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(resp.url).query)
        if qs.get("season", ["all"])[0] != season:
            return False
    try:
        body = resp.request.post_data_json or {}
    except Exception:
        return False
    if scenario is not None and body.get("scenario") != scenario:
        return False
    if water_drop_cm is not None and body.get("water_drop_cm") != water_drop_cm:
        return False
    if early_warning_days is not None and body.get("early_warning_days") != early_warning_days:
        return False
    if allow_lighterage is not None and body.get("allow_lighterage") is not allow_lighterage:
        return False
    if allow_winter_road is not None and body.get("allow_winter_road") is not allow_winter_road:
        return False
    return True


def _assert_all_images_loaded(page: Page, label: str) -> None:
    broken = page.evaluate(
        """async () => {
            const imgs = Array.from(document.querySelectorAll('img'));
            await Promise.all(imgs.map((img) => {
                if (img.complete) return Promise.resolve();
                return new Promise((res) => {
                    img.addEventListener('load', res, { once: true });
                    img.addEventListener('error', res, { once: true });
                    setTimeout(res, 5000);
                });
            }));
            return imgs
                .filter((img) => !img.complete || img.naturalWidth === 0)
                .map((img) => img.getAttribute('src') || img.alt || 'unknown');
        }"""
    )
    assert broken == [], f"[{label}] Broken <img> elements detected: {broken}"


def _assert_no_horizontal_overflow(
    page: Page,
    label: str,
    *,
    check_dock: bool = False,
    check_cards: bool = False,
) -> None:
    dims = page.evaluate(
        """() => {
            const dock = document.querySelector('.dock-scroll');
            const clippedCards = [];
            document.querySelectorAll(
                '.dock-scroll > .card, .dock-scroll > .kpi-grid, .dock-scroll > .inverse-deck, ' +
                '.dock-scroll > .decision-proof-stack, .dock-scroll > .passport-wrapper'
            ).forEach((el) => {
                if (el.scrollWidth > el.clientWidth + 2) {
                    const title = el.querySelector('.card-title')?.textContent?.trim() || el.className || el.tagName;
                    clippedCards.push(`${title}:${el.scrollWidth}>${el.clientWidth}`);
                }
            });
            return {
                scrollW: document.documentElement.scrollWidth,
                clientW: document.documentElement.clientWidth,
                innerW: window.innerWidth,
                dockScrollW: dock ? dock.scrollWidth : 0,
                dockClientW: dock ? dock.clientWidth : 0,
                clippedCards,
            };
        }"""
    )
    assert dims["scrollW"] <= dims["clientW"] + 1, (
        f"[{label}] Document horizontal overflow: scrollWidth={dims['scrollW']} > clientWidth={dims['clientW']} "
        f"(innerWidth={dims['innerW']})"
    )
    if check_dock:
        assert dims["dockScrollW"] <= dims["dockClientW"] + 1, (
            f"[{label}] Dock horizontal overflow: scrollWidth={dims['dockScrollW']} > clientWidth={dims['dockClientW']}"
        )
    if check_cards:
        assert dims["clippedCards"] == [], f"[{label}] Clipped dock cards detected: {dims['clippedCards']}"


def _validate_contract_against_schema(payload: dict[str, Any], expected_region_id: str) -> None:
    schema = json.loads(CONTRACT_SCHEMA_PATH.read_text(encoding="utf-8"))

    for req_key in schema["required"]:
        assert req_key in payload, f"Downloaded JSON contract missing required key {req_key!r}"

    assert re.fullmatch(r"^\d+\.\d+\.\d+$", str(payload["contract_version"]))
    assert payload["deployment_mode"] == schema["properties"]["deployment_mode"]["const"]
    assert payload["fgis_modification_required"] is False
    assert isinstance(payload["standards"], list) and len(payload["standards"]) >= 1
    assert payload["csv_export_columns"] == CSV_EXPORT_COLUMNS
    assert payload["csv_export_columns"] == schema["properties"]["csv_export_columns"]["const"]

    sb = payload["security_boundaries"]
    for sb_key, sb_spec in schema["properties"]["security_boundaries"]["properties"].items():
        assert sb.get(sb_key) is sb_spec["const"], f"security_boundaries.{sb_key} != {sb_spec['const']!r}"

    us = payload["update_schedule"]
    for us_key in schema["properties"]["update_schedule"]["required"]:
        assert isinstance(us.get(us_key), str) and len(us[us_key].strip()) > 0

    ic = payload["input_contract"]
    assert isinstance(ic.get("required_fields"), list) and len(ic["required_fields"]) >= 1
    assert ic.get("closed_government_data_required") is False

    roadmap = payload["shadow_mode_roadmap"]
    assert isinstance(roadmap, list) and len(roadmap) >= 1
    for st in roadmap:
        for st_key in schema["properties"]["shadow_mode_roadmap"]["items"]["required"]:
            assert st_key in st
        assert st["fgis_write"] is False
        assert st["pdn_152fz"] is False

    op = payload["output_payload"]
    op_schema = schema["properties"]["output_payload"]
    for op_key in op_schema["required"]:
        assert op_key in op, f"output_payload missing required key {op_key!r}"
    assert op["region_id"] == expected_region_id
    assert op["overall_risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert 0.0 <= float(op["overall_disruption_probability"]) <= 1.0

    fm = op["fleet_metrics"]
    for fm_key in op_schema["properties"]["fleet_metrics"]["required"]:
        assert fm_key in fm, f"fleet_metrics missing required key {fm_key!r}"

    sm = op["recommended_summary"]
    for sm_key in op_schema["properties"]["recommended_summary"]["required"]:
        assert sm_key in sm, f"recommended_summary missing required key {sm_key!r}"
    assert 99.0 <= float(sm["cat1_completion_pct"]) <= 100.0
    assert sm["provenance"] in VALID_PROVENANCE

    actions = op["recommended_actions"]
    assert isinstance(actions, list) and len(actions) >= 1
    assert op["recommended_actions_count"] == len(actions)
    action_req = op_schema["properties"]["recommended_actions"]["items"]["required"]
    for act in actions:
        for a_key in action_req:
            assert a_key in act, f"recommended_action missing key {a_key!r}"
        assert float(act["tons"]) > 0
        assert float(act["cost_mln_rub"]) >= 0
        assert act["provenance"] in VALID_PROVENANCE


def _validate_csv_bytes(raw_bytes: bytes, expected_region_id: str, expected_season: str = "all") -> list[list[str]]:
    assert raw_bytes.startswith(b"\xef\xbb\xbf"), "Downloaded CSV missing UTF-8 BOM (EF BB BF)"
    text_with_bom = raw_bytes.decode("utf-8")
    assert text_with_bom.startswith("\ufeff"), "Decoded CSV string must start with UTF-8 BOM '\\ufeff'"

    decoded = raw_bytes.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(decoded), delimiter=";"))
    assert len(rows) >= 2, f"Expected CSV header + >=1 data row, got {len(rows)} rows"
    assert len(rows[0]) == 12, f"Expected exact 12 CSV columns, got {len(rows[0])}: {rows[0]}"
    assert rows[0] == CSV_EXPORT_COLUMNS, f"CSV header mismatch: {rows[0]} != {CSV_EXPORT_COLUMNS}"
    assert CYRILLIC_RE.search(decoded), "CSV export missing readable Cyrillic text"

    allowed_measures = SEASON_SPECS[expected_season]["measure_types"]
    idx_region = CSV_EXPORT_COLUMNS.index("region_id")
    idx_measure = CSV_EXPORT_COLUMNS.index("measure_type")
    idx_cat = CSV_EXPORT_COLUMNS.index("cargo_category_411fz")
    idx_tons = CSV_EXPORT_COLUMNS.index("tons")
    idx_cost = CSV_EXPORT_COLUMNS.index("cost_mln_rub")
    idx_depth = CSV_EXPORT_COLUMNS.index("physical_depth_cm")
    idx_draft = CSV_EXPORT_COLUMNS.index("required_draft_cm")
    idx_prov = CSV_EXPORT_COLUMNS.index("provenance")
    idx_expl = CSV_EXPORT_COLUMNS.index("explanation_ru")

    for r_idx, row in enumerate(rows[1:], start=1):
        assert len(row) == 12, f"CSV row {r_idx} has {len(row)} columns (expected 12)"
        assert row[idx_region] == expected_region_id
        assert int(row[idx_cat]) in (1, 2, 3)
        assert float(row[idx_tons]) > 0.0
        assert float(row[idx_cost]) >= 0.0
        assert row[idx_prov] in VALID_PROVENANCE
        assert len(row[idx_expl].strip()) > 0
        if allowed_measures is not None:
            assert row[idx_measure] in allowed_measures, (
                f"CSV row {r_idx} measure_type={row[idx_measure]!r} not allowed for season={expected_season!r}"
            )
        if row[idx_measure] in RIVER_MEASURE_TYPES:
            assert float(row[idx_draft]) > 0.0
            assert float(row[idx_depth]) >= float(row[idx_draft])
    return rows


# ---------------------------------------------------------------------------
# 1. All 4 Screens + All 4 Tabs on BOTH Yakutia & Evenkia (including DZZ)
# ---------------------------------------------------------------------------


def test_all_screens_and_tabs_on_both_regions(
    extreme_session: _ExtremeSession,
    baseline_api_truth: dict[str, Any],
) -> None:
    """Walk all 4 dock tabs and all 4 jury screens across both Yakutia and Evenkia with real data assertions."""
    extreme_session.reset_errors()
    page = extreme_session.page
    page.set_viewport_size({"width": 1920, "height": 1080})
    _ensure_dock_open(page)

    tab_buttons = page.locator(".dock-tabs button[role='tab']")
    assert tab_buttons.count() == 6
    assert [tab_buttons.nth(i).inner_text().strip() for i in range(6)] == [
        "Окна",
        "Прогноз",
        "411-ФЗ",
        "Стресс-тест",
        "2026",
        "Контракт",
    ]

    regions_api = baseline_api_truth["regions"]
    assert {"yakutia_2026", "evenkia_2026"}.issubset(regions_api.keys())
    centers_by_region: dict[str, str] = {}

    for rid in ("yakutia_2026", "evenkia_2026"):
        _select_region(page, rid)
        reg_meta = regions_api[rid]
        fc_api = baseline_api_truth["forecasts"][rid]
        cmp_api = baseline_api_truth["compares"][rid]

        page.wait_for_function(
            "(exp) => (document.querySelector('.dock-region-title')?.textContent || '').includes(exp)",
            arg=reg_meta["name"],
            timeout=10000,
        )
        center_attr = page.locator('[data-map-surface="true"]').get_attribute("data-center")
        assert center_attr, f"Missing data-center on map surface for {rid}"
        centers_by_region[rid] = center_attr

        # --- Tab 1: Прогноз (+ ДЗЗ Sentinel-2 on Evenkia) — Jury Screen 1 (Yakutia plan) & Screen 2 (Evenkia fact) ---
        _select_tab(page, "forecast")
        if rid == "yakutia_2026":
            _select_map_mode(page, "План системы", "plan")
        else:
            _select_map_mode(page, "Факт 2026", "fact")

        page.wait_for_selector('[data-testid="walkforward-strip"]', timeout=10000)
        page.wait_for_selector('[data-testid="draft-cross-section"]', timeout=10000)
        page.wait_for_selector('[data-testid="hydrograph-card"]', timeout=10000)

        dead_gap_text = page.locator('[data-testid="kpi-dead-gap-card"]').inner_text()
        assert f"{fc_api['dead_gap_days']} сут" in dead_gap_text

        shoal_items = page.locator(".shoal-list .shoal-item")
        assert shoal_items.count() == len(fc_api["nodes"])
        for idx, node in enumerate(fc_api["nodes"]):
            shoal_items.nth(idx).scroll_into_view_if_needed()
            shoal_items.nth(idx).click()
            page.wait_for_function(
                "(shoal) => (document.querySelector('[data-testid=\"draft-cross-section\"]')?.innerText || '').includes(shoal)",
                arg=node["limiting_shoal"],
                timeout=8000,
            )

        dock_text = page.locator(".panel-dock").inner_text()
        sentinel_card = page.locator('[data-testid="sentinel-evenkia-card"]')
        sentinel_card.wait_for(state="visible", timeout=10000)
        assert "ДЗЗ Sentinel-2" in dock_text
        if rid == "evenkia_2026":
            assert "Штормовая блокировка" not in dock_text, (
                "Evenkia Forecast panel falsely shows 'Штормовая блокировка' when storm_date is null"
            )
        _assert_all_images_loaded(page, f"{rid}:forecast")

        # --- Tab 2: 411-ФЗ — Jury Screen 3 on Yakutia (HiGHS MILP + DecisionProof + Counterfactuals + Journal) ---
        _select_tab(page, "reroute")
        page.wait_for_selector('[data-testid="decision-proof-panel"]', timeout=10000)
        page.wait_for_selector('[data-testid="counterfactual-deck"]', timeout=10000)
        page.wait_for_selector('[data-testid="decision-journal-card"]', timeout=10000)

        proof_text = page.locator('[data-testid="decision-proof-panel"]').inner_text()
        assert "HiGHS MILP" in proof_text
        assert "OPTIMAL" in proof_text
        assert "0 посадок" in proof_text
        assert "MandateGuard" in proof_text
        assert "₽/см" in proof_text

        cf_text = page.locator('[data-testid="counterfactual-deck"]').inner_text()
        assert "ущерб недопоставки 2-й кат. + авиамост 1-й кат." in cf_text
        assert "стресс-оценка: 2-я кат. авиамостом" not in cf_text

        proof_btns = page.locator('[data-testid="rejected-measures-block"] button.proof-row-btn')
        if proof_btns.count() > 0:
            first_btn = proof_btns.first
            first_btn.scroll_into_view_if_needed()
            initial_exp = first_btn.get_attribute("aria-expanded")
            first_btn.click()
            assert first_btn.get_attribute("aria-expanded") != initial_exp
            first_btn.click()
            assert first_btn.get_attribute("aria-expanded") == initial_exp

        journal_card = page.locator('[data-testid="decision-journal-card"]')
        all_count = journal_card.locator(".action-card").count()
        assert all_count >= 1
        for flt_lbl in ("1-я кат.", "2-я кат.", "Лихтеровка", "Авиа", "Все"):
            flt_btn = journal_card.locator(".segmented button.seg-btn", has_text=flt_lbl).first
            flt_btn.scroll_into_view_if_needed()
            flt_btn.click()
            assert "active" in (flt_btn.get_attribute("class") or "")
        assert journal_card.locator(".action-card").count() == all_count

        # --- Tab 3: 2026 — Jury Screen 4 on Evenkia (57 flights + Waterfall + Robustness + 4x5 Sensitivity) ---
        _select_tab(page, "compare")
        page.wait_for_selector('[data-testid="milp-robustness-card"]', timeout=10000)
        page.wait_for_selector('[data-testid="sensitivity-matrix-card"]', timeout=10000)
        page.wait_for_selector('[data-testid="forecast-bias-callout"]', timeout=10000)
        assert page.locator('[data-map-surface="true"]').get_attribute("data-mode") == "diff"

        expected_flights = str(cmp_api["as_was_2026"]["emergency_aviation_flights"])
        compare_text = page.locator(".dock-scroll").inner_text()
        assert expected_flights in compare_text, f"{rid} 2026 tab missing {expected_flights} flights"
        assert "ROBUST" in compare_text or "SENSITIVE" in compare_text
        assert page.locator(".dock-scroll svg rect").count() >= 5

        diff_toggle = page.locator(".dock-scroll button.toggle-chip", has_text="Только различия").first
        compare_rows_all = page.locator(".dock-scroll table.data-table").first.locator("tbody tr").count()
        diff_toggle.click()
        compare_rows_diff = page.locator(".dock-scroll table.data-table").first.locator("tbody tr").count()
        assert 1 <= compare_rows_diff < compare_rows_all
        diff_toggle.click()
        assert page.locator(".dock-scroll table.data-table").first.locator("tbody tr").count() == compare_rows_all

        # --- Tab 4: Контракт (Shadow Mode + Dispatch Passport + Live Validator) ---
        _select_tab(page, "contract")
        page.wait_for_selector('[data-testid="dispatch-passport"]', timeout=10000)
        page.wait_for_selector("textarea.code-editor", timeout=10000)
        page.wait_for_selector("table.roadmap-table tbody tr", timeout=10000)
        assert page.locator("table.roadmap-table tbody tr").count() >= 4
        page.wait_for_function(
            "() => (document.querySelector('.dock-scroll')?.innerText || '').includes('Валиден')",
            timeout=10000,
        )

    assert centers_by_region["yakutia_2026"] != centers_by_region["evenkia_2026"], (
        f"Map center did not change between regions: {centers_by_region}"
    )

    extreme_session.assert_clean("all_screens_and_tabs")


# ---------------------------------------------------------------------------
# 2. All Seasonal Filters & Timeline Scrubber (Data Consistency)
# ---------------------------------------------------------------------------


def test_all_seasonal_filters_and_timeline_scrubber(
    extreme_session: _ExtremeSession,
    baseline_api_truth: dict[str, Any],
) -> None:
    """Verify all 6 timeline steps (Июн..Прогноз 14с) and all 4 season dropdown filters update UI consistently."""
    extreme_session.reset_errors()
    page = extreme_session.page
    page.set_viewport_size({"width": 1920, "height": 1080})
    _ensure_dock_open(page)

    select_el = page.locator(".season-scrubber select.scrubber-select")

    # Start on Evenkia (already active from Test 1) then switch once to Yakutia
    for rid in ("evenkia_2026", "yakutia_2026"):
        _select_region(page, rid)
        _select_tab(page, "forecast")

        if select_el.input_value() != "all":
            select_el.select_option("all")
            _wait_no_skeleton(page)

        timeline = baseline_api_truth["forecasts"][rid]["nodes"][0]["timeline"]
        n_steps = len(timeline)
        assert n_steps >= 3, f"{rid}: expected >=3 causal timeline points, got {n_steps}"

        page.locator(".shoal-list .shoal-item").first.click()

        steps = page.locator(".season-scrubber .scrubber-step")
        assert steps.count() == n_steps
        step_labels = [steps.nth(i).inner_text().strip() for i in range(n_steps)]
        joined_labels = " | ".join(step_labels)
        assert "14с" in joined_labels, f"{rid}: missing '14с' in scrubber steps {step_labels}"
        for pt in timeline[:-1]:
            month_tok = pt["period"].split()[0][:3]
            assert month_tok in joined_labels, f"{rid}: missing {month_tok!r} in scrubber steps {step_labels}"

        hydro_slider = page.locator('[data-testid="hydrograph-card"] svg[role="slider"]')
        for idx, pt in enumerate(timeline):
            steps.nth(idx).click()
            expected_period = pt["period"]
            expected_depth = int(round(float(pt["depth_cm"])))

            page.wait_for_function(
                "(exp) => (document.querySelector('.scrubber-period')?.textContent || '').trim() === exp",
                arg=expected_period,
                timeout=6000,
            )
            assert "active" in (steps.nth(idx).get_attribute("class") or "")
            assert hydro_slider.get_attribute("aria-valuenow") == str(idx)
            assert hydro_slider.get_attribute("aria-valuetext") == expected_period

            cross_text = page.locator('[data-testid="draft-cross-section"]').inner_text()
            assert f"{expected_depth} см" in cross_text
            assert expected_period in cross_text
            assert f"{expected_depth} см" in page.locator(".shoal-list .shoal-item").first.inner_text()

        # Verify keyboard scrubbing directly on hydrograph SVG
        last_idx = n_steps - 1
        back_idx = max(0, last_idx - 2)
        hydro_slider.scroll_into_view_if_needed()
        hydro_slider.focus()
        page.keyboard.press("ArrowLeft")
        page.keyboard.press("ArrowLeft")
        assert hydro_slider.get_attribute("aria-valuenow") == str(back_idx)
        assert page.locator(".scrubber-period").inner_text().strip() == timeline[back_idx]["period"]
        page.keyboard.press("ArrowRight")
        page.keyboard.press("ArrowRight")
        assert hydro_slider.get_attribute("aria-valuenow") == str(last_idx)

        # Exercise all 4 seasonal dropdown filters (navigation, dead_gap, winter, all)
        for season_val, season_ru in (
            ("navigation", "Навигация"),
            ("dead_gap", "Мёртвый зазор"),
            ("winter", "Автозимник"),
            ("all", "Весь сезон"),
        ):
            season_fc = page.request.get(
                f"{extreme_session.url}/api/regions/{rid}/forecast?water_drop_cm=0&season={season_val}"
            ).json()
            expected_step_count = len(season_fc["nodes"][0]["timeline"])
            assert expected_step_count >= 1

            _select_tab(page, "forecast")
            select_el.select_option(season_val)

            page.wait_for_function(
                "(cnt) => document.querySelectorAll('.season-scrubber .scrubber-step').length === cnt",
                arg=expected_step_count,
                timeout=10000,
            )
            _wait_no_skeleton(page)

            allowed_periods = SEASON_SPECS[season_val]["periods"]
            active_period_label = page.locator(".scrubber-period").inner_text().strip()
            if allowed_periods is not None:
                assert active_period_label in allowed_periods

            _select_tab(page, "reroute")
            journal_card = page.locator('[data-testid="decision-journal-card"]')
            journal_card.wait_for(state="visible", timeout=10000)
            if season_val == "all":
                page.wait_for_function(
                    "() => !(document.querySelector('[data-testid=\"decision-journal-card\"]')?.innerText || '').includes('Сезон:')",
                    timeout=10000,
                )
            else:
                page.wait_for_function(
                    "(lbl) => (document.querySelector('[data-testid=\"decision-journal-card\"]')?.innerText || '').includes(lbl)",
                    arg=f"Сезон: {season_ru}",
                    timeout=10000,
                )
            assert journal_card.locator(".action-card").count() >= 1

    extreme_session.assert_clean("seasonal_filters")


# ---------------------------------------------------------------------------
# 3. Sentinel-2B Slider (Drag + Keyboard), Map View Modes & Scenario Toggle
# ---------------------------------------------------------------------------


def _exercise_scenario_toggle(page: Page, rid: str, *, forbid_dzz: bool) -> None:
    scen_btn = page.locator(".sim-toggles button.toggle-chip", has_text="Сценарий:").first
    lead_slider = page.locator('.sim-field input[aria-label*="Заблаговременность"]')
    wd_slider = page.locator('.sim-field input[aria-label*="падение воды"]')

    scen_text = scen_btn.inner_text()
    assert ("Прогноз 14 сут" in scen_text) or ("Осторожный (14 сут)" in scen_text), scen_text
    assert "21 сут" not in scen_text
    assert lead_slider.get_attribute("min") == "5"
    assert lead_slider.get_attribute("max") == "14"
    assert lead_slider.input_value() == "14"
    assert wd_slider.input_value() == "0"
    if forbid_dzz:
        assert "+ ДЗЗ" not in scen_btn.inner_text(), f"{rid} must NOT display '+ ДЗЗ' in scenario label"

    with page.expect_response(
        lambda r, r_id=rid: _is_reroute_post(r, r_id, scenario="baseline", water_drop_cm=20, early_warning_days=14),
        timeout=10000,
    ) as resp_info:
        scen_btn.click()

    stress_body = resp_info.value.json()
    assert stress_body["scenario"] == "baseline"

    page.wait_for_function(
        """() => {
            if (document.querySelector('.panel-skeleton')) return false;
            const btns = Array.from(document.querySelectorAll('.sim-toggles button.toggle-chip'));
            const target = btns.find((b) => (b.textContent || '').includes('Сценарий:'));
            return Boolean(target && (target.textContent || '').includes('Стресс (−20%)'));
        }""",
        timeout=10000,
    )
    assert lead_slider.input_value() == "14"
    assert wd_slider.input_value() == "20"
    assert "21 сут" not in scen_btn.inner_text()
    if forbid_dzz:
        assert "+ ДЗЗ" not in scen_btn.inner_text(), f"{rid} must NOT display '+ ДЗЗ' in scenario label"
    assert "on" in (scen_btn.get_attribute("class") or "")

    cost_str = f"{stress_body['summary']['total_cost_mln_rub']:.1f}".rstrip("0").rstrip(".")
    cost_comma = cost_str.replace(".", ",")
    kpi_text = page.locator(".dock-scroll .kpi-grid").first.inner_text().replace("\u00a0", " ").replace(" ", "")
    assert cost_str in kpi_text or cost_comma in kpi_text

    # Exercise 5..14d lead-time slider bounds inside Stress mode and restore to 14d
    with page.expect_response(
        lambda r, r_id=rid: _is_reroute_post(r, r_id, scenario="baseline", water_drop_cm=20, early_warning_days=10),
        timeout=10000,
    ):
        lead_slider.fill("10")
    assert lead_slider.input_value() == "10"

    # Restore 14d (may be served from React Query cache) and verify state
    lead_slider.fill("14")
    _wait_no_skeleton(page)
    assert lead_slider.input_value() == "14"

    # Toggle back to baseline 14d scenario (may be served from React Query cache)
    scen_btn.click()
    page.wait_for_function(
        """() => {
            if (document.querySelector('.panel-skeleton')) return false;
            const btns = Array.from(document.querySelectorAll('.sim-toggles button.toggle-chip'));
            const target = btns.find((b) => (b.textContent || '').includes('Сценарий:'));
            const txt = target?.textContent || '';
            return Boolean(target && (txt.includes('Прогноз 14 сут') || txt.includes('Осторожный (14 сут)')));
        }""",
        timeout=10000,
    )
    assert lead_slider.input_value() == "14"
    assert wd_slider.input_value() == "0"
    assert "on" not in (scen_btn.get_attribute("class") or "").split()


def test_sentinel_slider_view_modes_and_scenario_toggle(extreme_session: _ExtremeSession) -> None:
    """Test Sentinel-2B wipe slider (pointer drag & keyboard), 3 DZZ modes + lightbox, map modes, and scenario toggle."""
    extreme_session.reset_errors()
    page = extreme_session.page
    page.set_viewport_size({"width": 1920, "height": 1080})
    _ensure_dock_open(page)

    # --- Part A: Scenario Toggle on Yakutia (<= 14d Осторожный <-> Стресс −20%, SAR active, optical narrowing off) ---
    _select_region(page, "yakutia_2026")
    _select_tab(page, "reroute")
    _exercise_scenario_toggle(page, "yakutia_2026", forbid_dzz=True)

    # --- Part B: Switch to Evenkia for Scenario Toggle + Sentinel-2B Curtain Slider ---
    _select_region(page, "evenkia_2026")
    _select_tab(page, "reroute")
    _exercise_scenario_toggle(page, "evenkia_2026", forbid_dzz=False)

    _select_tab(page, "forecast")
    card = page.locator('[data-testid="sentinel-evenkia-card"]')
    card.wait_for(state="visible", timeout=10000)
    card.scroll_into_view_if_needed()

    page.wait_for_function(
        """() => {
            const topImg = document.querySelector('[data-testid="sentinel-evenkia-card"] img.sentinel-wipe-top');
            const baseImg = document.querySelector('[data-testid="sentinel-evenkia-card"] img.sentinel-wipe-img');
            return Boolean(topImg && topImg.complete && topImg.naturalWidth > 0 && baseImg && baseImg.complete && baseImg.naturalWidth > 0);
        }""",
        timeout=10000,
    )

    slider = card.locator('.sentinel-wipe-stage[role="slider"]')
    wipe_line = card.locator(".sentinel-wipe-line")
    wipe_top = card.locator("img.sentinel-wipe-top")
    assert slider.get_attribute("aria-valuenow") == "52"

    # Pointer drag left (~20%) then right (~80%)
    box = slider.bounding_box()
    assert box is not None and box["width"] > 100 and box["height"] > 80
    mid_y = box["y"] + box["height"] / 2.0
    start_x = box["x"] + box["width"] * 0.52
    left_x = box["x"] + box["width"] * 0.20
    right_x = box["x"] + box["width"] * 0.80

    page.mouse.move(start_x, mid_y)
    page.mouse.down()
    page.mouse.move(left_x, mid_y, steps=6)
    val_left = int(slider.get_attribute("aria-valuenow") or "0")
    assert 15 <= val_left <= 25, f"Pointer drag left failed: expected ~20, got {val_left}"
    clip_left = wipe_top.evaluate("el => el.style.clipPath")
    line_left = wipe_line.evaluate("el => el.style.left")
    assert "inset(0" in clip_left and line_left.endswith("%")

    page.mouse.move(right_x, mid_y, steps=8)
    page.mouse.up()
    val_right = int(slider.get_attribute("aria-valuenow") or "0")
    assert 75 <= val_right <= 85, f"Pointer drag right failed: expected ~80, got {val_right}"
    clip_right = wipe_top.evaluate("el => el.style.clipPath")
    line_right = wipe_line.evaluate("el => el.style.left")
    assert clip_right != clip_left and line_right != line_left

    # Keyboard interactions: ArrowLeft (-4), ArrowRight (+4), Shift+ArrowRight (+12), Home (5), End (95)
    slider.focus()
    before_kbd = int(slider.get_attribute("aria-valuenow") or "0")
    page.keyboard.press("ArrowLeft")
    after_left = int(slider.get_attribute("aria-valuenow") or "0")
    assert after_left == max(5, before_kbd - 4)

    page.keyboard.press("ArrowRight")
    after_right = int(slider.get_attribute("aria-valuenow") or "0")
    assert after_right == min(95, after_left + 4)

    page.keyboard.press("Shift+ArrowRight")
    after_shift = int(slider.get_attribute("aria-valuenow") or "0")
    assert after_shift == min(95, after_right + 12)

    page.keyboard.press("Home")
    assert slider.get_attribute("aria-valuenow") == "5"
    page.keyboard.press("End")
    assert slider.get_attribute("aria-valuenow") == "95"

    # Switch Sentinel sub-modes: Отмели MNDWI -> 3 панели + Лупа (lightbox) -> Шторка
    shoals_tab = card.locator('[role="tablist"] button[role="tab"]', has_text="Отмели MNDWI")
    shoals_tab.click()
    assert shoals_tab.get_attribute("aria-selected") == "true"
    assert "6,10" in card.locator(".sentinel-shoals-caption").inner_text()
    _assert_all_images_loaded(page, "sentinel:shoals")

    full_tab = card.locator('[role="tablist"] button[role="tab"]', has_text="3 панели")
    full_tab.click()
    assert full_tab.get_attribute("aria-selected") == "true"
    card.locator("button.sentinel-zoom-btn").click()
    lightbox = page.locator('[role="dialog"][aria-label*="Sentinel-2"]')
    lightbox.wait_for(state="visible", timeout=5000)
    _assert_all_images_loaded(page, "sentinel:lightbox")
    page.keyboard.press("Escape")
    lightbox.wait_for(state="hidden", timeout=5000)

    card.locator('[role="tablist"] button[role="tab"]', has_text="Шторка").click()
    slider.wait_for(state="visible", timeout=5000)

    # --- Part C: Plan toggle (Факт 2026 ↔ План системы) + legend popover + map controls ---
    # The legend is hidden by default and opens as a popover from the "?" control
    assert page.locator(".legend-card").count() == 0
    page.locator('[data-testid="map-legend-btn"]').click()
    page.locator(".legend-card").wait_for(state="visible", timeout=5000)
    for mode_label, mode_key, legend_expect in (
        ("Факт 2026", "fact", "Целевые речные русла"),
        ("План системы", "plan", "Спасённый речной ход"),
    ):
        _select_map_mode(page, mode_label, mode_key)
        assert page.locator('div[aria-label="Режим карты"] button.active').inner_text().strip() == mode_label
        assert legend_expect in page.locator(".legend-card").inner_text()

    page.locator(".legend-header").click()
    assert page.locator(".legend-items").count() == 0
    page.locator(".legend-header").click()
    assert page.locator(".legend-items").count() == 1

    page.locator('button[title="Приблизить"]').click()
    page.locator('button[title="Отдалить"]').click()
    page.locator('button[title="Наклон камеры 2D/3D"]').click()

    page.locator('button[title="Свернуть панель"]').click()
    page.locator(".dock-launcher").wait_for(state="visible", timeout=5000)
    page.locator(".dock-launcher").click()
    page.wait_for_function(
        "() => !document.querySelector('.shell')?.classList.contains('dock-collapsed')",
        timeout=5000,
    )

    extreme_session.assert_clean("sentinel_modes_scenario")


# ---------------------------------------------------------------------------
# 4. HITL Log, A4 Passport 411-FZ Print Flow, Ctrl+K, CSV BOM & JSON Export
# ---------------------------------------------------------------------------


def test_hitl_passport_ctrl_k_and_exports(extreme_session: _ExtremeSession, tmp_path: Path) -> None:
    """Verify HITL dispositions, A4 passport print DOM isolation, Ctrl+K navigation, CSV BOM (12 cols) & JSON schema."""
    extreme_session.reset_errors()
    page = extreme_session.page
    page.set_viewport_size({"width": 1920, "height": 1080})
    _ensure_dock_open(page)
    _select_region(page, "yakutia_2026")
    _select_tab(page, "reroute")

    page.evaluate(
        """() => {
            localStorage.removeItem('sz-hitl-dispositions-v2');
            window.dispatchEvent(new CustomEvent('sz-hitl-dispositions-changed'));
        }"""
    )

    journal_card = page.locator('[data-testid="decision-journal-card"]')
    journal_card.wait_for(state="visible", timeout=10000)
    action_cards = journal_card.locator(".action-card")
    assert action_cards.count() >= 3

    for card_idx, btn_cls, label_ru, card_cls in (
        (0, "accept", "Принято", "disp-accepted"),
        (1, "modify", "Изменено", "disp-modified"),
        (2, "reject", "Отклонено", "disp-rejected"),
    ):
        card_el = action_cards.nth(card_idx)
        btn = card_el.locator(f"button.hitl-btn.{btn_cls}")
        btn.scroll_into_view_if_needed()
        btn.click()
        assert btn.get_attribute("aria-pressed") == "true"
        assert card_cls in (card_el.get_attribute("class") or "")
        assert card_el.locator(".hitl-status-text").inner_text().strip() == label_ru

    rej_btn = action_cards.nth(2).locator("button.hitl-btn.reject")
    rej_btn.click()
    assert rej_btn.get_attribute("aria-pressed") == "false"
    assert action_cards.nth(2).locator(".hitl-status-text").inner_text().strip() == "Ожидает"
    rej_btn.click()
    assert rej_btn.get_attribute("aria-pressed") == "true"

    journal_head_sub = journal_card.locator(".card-head .card-sub").inner_text()
    assert "Принято: 1" in journal_head_sub
    assert "Изменено: 1" in journal_head_sub
    assert "Отклонено: 1" in journal_head_sub

    # Verify A7: semantic HITL marks survive season filter switches (index shift!) & DispatchPassport stays full-season consistent
    season_select = page.locator(".season-scrubber select.scrubber-select")
    season_select.select_option("winter")
    page.wait_for_function(
        "() => (document.querySelector('[data-testid=\"decision-journal-card\"]')?.innerText || '').includes('Сезон: Автозимник')",
        timeout=10000,
    )
    _wait_no_skeleton(page)

    winter_first_accept = journal_card.locator(".action-card").first.locator("button.hitl-btn.accept")
    winter_first_accept.scroll_into_view_if_needed()
    was_already_accepted = winter_first_accept.get_attribute("aria-pressed") == "true"
    if not was_already_accepted:
        winter_first_accept.click()
    assert winter_first_accept.get_attribute("aria-pressed") == "true"

    # Passport under season='winter' must display explicit scope badge AND preserve full-season HITL totals
    _select_tab(page, "contract")
    passport_win = page.locator('[data-testid="dispatch-passport"]')
    passport_win.wait_for(state="visible", timeout=10000)
    scope_text = passport_win.locator('[data-testid="passport-season-scope"]').inner_text()
    assert "Паспорт: полный сезон" in scope_text and "Автозимник" in scope_text
    expected_accepted_after_winter = 1 if was_already_accepted else 2
    assert (
        f"HITL: Принято {expected_accepted_after_winter} / Изм. 1 / Откл. 1"
        in passport_win.locator(".passport-attestation").inner_text()
    )

    # Restore full season and confirm the winter action's HITL mark survived its index shift back into full-season list
    season_select.select_option("all")
    _wait_no_skeleton(page)
    _select_tab(page, "reroute")
    page.wait_for_function(
        "() => !(document.querySelector('[data-testid=\"decision-journal-card\"]')?.innerText || '').includes('Сезон:')",
        timeout=10000,
    )
    restored_sub = journal_card.locator(".card-head .card-sub").inner_text()
    assert f"Принято: {expected_accepted_after_winter}" in restored_sub
    assert "Изменено: 1" in restored_sub and "Отклонено: 1" in restored_sub

    # Unmark the extra winter action so downstream journal/passport checks see clean 1 / 1 / 1 triage
    if not was_already_accepted:
        season_select.select_option("winter")
        page.wait_for_function(
            "() => (document.querySelector('[data-testid=\"decision-journal-card\"]')?.innerText || '').includes('Сезон: Автозимник')",
            timeout=10000,
        )
        journal_card.locator(".action-card").first.locator("button.hitl-btn.accept").click()
        season_select.select_option("all")
        page.wait_for_function(
            "() => !(document.querySelector('[data-testid=\"decision-journal-card\"]')?.innerText || '').includes('Сезон:')",
            timeout=10000,
        )
        _wait_no_skeleton(page)

    # Download HITL Dispatcher Journal JSON via real UI click
    journal_dl_path = tmp_path / "dispatch_journal_yakutia.json"
    try:
        with page.expect_download(timeout=10000) as dl_info:
            journal_card.locator("button", has_text="Журнал JSON").click()
        dl = dl_info.value
        assert dl.suggested_filename.startswith("dispatch_journal_yakutia_2026_")
        assert dl.suggested_filename.endswith(".json")
        dl.save_as(str(journal_dl_path))

        journal_json = json.loads(journal_dl_path.read_text(encoding="utf-8"))
        assert journal_json["region_id"] == "yakutia_2026"
        assert journal_json["workflow"] == "detect_explain_recommend_hitl"
        assert journal_json["disposition_summary"]["accepted"] == 1
        assert journal_json["disposition_summary"]["modified"] == 1
        assert journal_json["disposition_summary"]["rejected"] == 1
        assert journal_json["entries"][0]["dispatcher_status"] == "ACCEPTED"
        assert journal_json["entries"][1]["dispatcher_status"] == "MODIFIED"
        assert journal_json["entries"][2]["dispatcher_status"] == "REJECTED"
    finally:
        if journal_dl_path.exists():
            journal_dl_path.unlink()

    # --- A4 Dispatch Passport 411-FZ Print Flow & DOM Isolation ---
    _select_tab(page, "contract")
    passport = page.locator('[data-testid="dispatch-passport"]')
    passport.wait_for(state="visible", timeout=10000)
    attest_text = passport.locator(".passport-attestation").inner_text()
    assert "fgis_write_back=FALSE" in attest_text
    assert "pdn_152fz=0" in attest_text
    assert "HITL: Принято 1 / Изм. 1 / Откл. 1" in attest_text

    a4_sheet = page.locator("section.dispatch-passport-sheet")
    assert a4_sheet.evaluate("el => getComputedStyle(el).display") == "none"

    page.evaluate(
        """() => {
            window.__origPrint = window.print;
            window.__printCalls = [];
            window.print = () => {
                window.__printCalls.push({
                    datasetPrint: document.documentElement.dataset.print || null,
                    ts: Date.now(),
                });
            };
        }"""
    )
    try:
        print_btn = page.locator('[data-testid="print-dispatch-passport-btn"]')
        print_btn.scroll_into_view_if_needed()
        print_btn.click()

        calls = page.evaluate("() => window.__printCalls")
        assert len(calls) == 1
        assert calls[0]["datasetPrint"] == "dispatch-passport"

        page.evaluate("() => { document.documentElement.dataset.print = 'dispatch-passport'; }")
        page.emulate_media(media="print")
        _wait_two_frames(page)

        assert a4_sheet.evaluate("el => getComputedStyle(el).display") == "block"
        a4_box = a4_sheet.bounding_box()
        assert a4_box is not None and a4_box["width"] > 200 and a4_box["height"] > 200

        for hidden_sel in (".map-stage", ".dock-header", ".passport-preview-card"):
            disp = page.locator(hidden_sel).first.evaluate("el => getComputedStyle(el).display")
            assert disp == "none", f"Print isolation failed: {hidden_sel} has display={disp!r}"

        a4_text = a4_sheet.inner_text()
        assert "ПАСПОРТ ШТАБНОГО РЕШЕНИЯ 411-ФЗ" in a4_text
        assert "Республика Саха (Якутия)" in a4_text
        assert "fgis_write_back = FALSE" in a4_text
        assert "ПДн 152-ФЗ = 0" in a4_text
        assert "КОШЕЛЁК 1" in a4_text and "КОШЕЛЁК 2" in a4_text
        assert "HiGHS MILP" in a4_text and "OPTIMAL" in a4_text
        assert "Посадок на мель: 0" in a4_text
        assert "MandateGuard: PASS" in a4_text
        assert "₽/см" in a4_text
        assert a4_sheet.locator(".passport-a4-table tbody tr").count() >= 3
        table_text = a4_sheet.locator(".passport-a4-table").inner_text()
        assert "Принято" in table_text and "Изменено" in table_text and "Отклонено" in table_text
        assert "FACT_2026" in a4_sheet.locator(".passport-a4-footer").inner_text()
    finally:
        page.emulate_media(media="screen")
        page.evaluate(
            """() => {
                delete document.documentElement.dataset.print;
                if (window.__origPrint) {
                    window.print = window.__origPrint;
                    delete window.__origPrint;
                }
                delete window.__printCalls;
            }"""
        )

    assert a4_sheet.evaluate("el => getComputedStyle(el).display") == "none"

    base_contract_cost_yakutia: float | None = None
    # --- Real Browser CSV Export (UTF-8 BOM + 12 columns) & JSON Contract Export on BOTH regions ---
    for rid in ("yakutia_2026", "evenkia_2026"):
        _select_region(page, rid)
        _select_tab(page, "contract")
        page.wait_for_selector("textarea.code-editor", timeout=10000)

        csv_file = tmp_path / f"{rid}_plan.csv"
        json_file = tmp_path / f"{rid}_contract.json"
        try:
            csv_link = page.locator("a.btn", has_text="Штабной CSV").first
            with page.expect_download(timeout=10000) as csv_dl_info:
                csv_link.click()
            csv_dl = csv_dl_info.value
            assert csv_dl.suggested_filename.startswith(f"{rid}_")
            assert csv_dl.suggested_filename.endswith("_plan.csv")
            csv_dl.save_as(str(csv_file))
            _validate_csv_bytes(csv_file.read_bytes(), expected_region_id=rid, expected_season="all")

            json_btn = page.locator(".dock-scroll button.btn", has_text=re.compile(r"^\s*JSON\s*$")).first
            with page.expect_download(timeout=10000) as json_dl_info:
                json_btn.click()
            json_dl = json_dl_info.value
            assert json_dl.suggested_filename == f"severny_zavoz_contract_{rid}.json"
            json_dl.save_as(str(json_file))

            contract_payload = json.loads(json_file.read_text(encoding="utf-8"))
            _validate_contract_against_schema(contract_payload, expected_region_id=rid)
            if rid == "yakutia_2026":
                base_contract_cost_yakutia = float(
                    contract_payload["output_payload"]["recommended_summary"]["total_cost_mln_rub"]
                )

            val_resp = page.request.post(
                f"{extreme_session.url}/api/validate-contract",
                data=contract_payload,
            )
            assert val_resp.status == 200
            val_body = val_resp.json()
            assert val_body["valid"] is True, f"Downloaded JSON contract failed validator: {val_body['errors']}"
            assert val_body["passed_count"] == val_body["total_checks"]
        finally:
            if csv_file.exists():
                csv_file.unlink()
            if json_file.exists():
                json_file.unlink()

    # Live UI Contract Validator (broken mutation -> syntax error -> restore)
    page.locator("button", has_text="Тест нарушения").click()
    page.locator(".dock-scroll .badge-CRITICAL", has_text="Нарушения").wait_for(state="visible", timeout=8000)
    assert page.locator(".dock-scroll .check-item.fail").count() >= 1

    page.locator("textarea.code-editor").fill("{invalid-json")
    page.locator(".dock-scroll button", has_text="Проверить").click()
    page.locator(".dock-scroll .badge-CRITICAL", has_text="Ошибка JSON").wait_for(state="visible", timeout=6000)
    assert "Невалидный JSON" in page.locator(".dock-scroll .check-list").inner_text()

    page.locator(".dock-scroll button", has_text="Актуальный пакет").click()
    page.locator(".dock-scroll .badge-FACT_2026", has_text="Валиден").wait_for(state="visible", timeout=8000)
    assert page.locator(".dock-scroll .check-item.fail").count() == 0

    # --- Ctrl+K Quick-Jump Modal & Navigation ---
    page.locator(".dock-header").click()
    page.keyboard.press("Control+k")
    dialog = page.locator('[data-testid="quickjump-dialog"]')
    dialog.wait_for(state="visible", timeout=5000)
    search_input = dialog.locator("input.quickjump-input")
    assert search_input.is_visible()

    search_input.fill("несуществующий_объект_xyz999")
    assert "Ничего не найдено" in dialog.locator(".quickjump-empty").inner_text()

    search_input.fill("Якутия")
    assert dialog.locator('button[role="option"]').count() >= 1
    page.keyboard.press("Enter")
    dialog.wait_for(state="hidden", timeout=5000)
    page.wait_for_function(
        "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-region') === 'yakutia_2026'",
        timeout=8000,
    )

    page.locator("button.quickjump-trigger").click()
    dialog.wait_for(state="visible", timeout=5000)
    page.keyboard.press("ArrowDown")
    assert dialog.locator('button[role="option"]').nth(1).get_attribute("aria-selected") == "true"
    page.keyboard.press("ArrowUp")
    assert dialog.locator('button[role="option"]').nth(0).get_attribute("aria-selected") == "true"

    search_input.fill("Шторм Яны")
    with page.expect_response(
        lambda r: _is_reroute_post(r, "yakutia_2026", water_drop_cm=30),
        timeout=10000,
    ) as storm_rr_info:
        page.keyboard.press("Enter")
    storm_cost = float(storm_rr_info.value.json()["summary"]["total_cost_mln_rub"])
    dialog.wait_for(state="hidden", timeout=5000)
    assert page.locator('button[data-tab="reroute"]').get_attribute("aria-selected") == "true"
    assert page.locator('.sim-field input[aria-label*="падение воды"]').input_value() == "30"

    # Verify A5: JSON Contract tab dynamically syncs with live water_drop_cm=30 request params
    _select_tab(page, "contract")
    page.wait_for_function(
        """(expCost) => {
            const ta = document.querySelector('textarea.code-editor');
            if (!ta || !ta.value) return false;
            try {
                const parsed = JSON.parse(ta.value);
                const c = Number(parsed?.output_payload?.recommended_summary?.total_cost_mln_rub);
                return Math.abs(c - expCost) < 0.05;
            } catch {
                return false;
            }
        }""",
        arg=storm_cost,
        timeout=10000,
    )
    assert base_contract_cost_yakutia is not None and abs(storm_cost - base_contract_cost_yakutia) > 1.0, (
        f"Expected wd=30 contract cost ({storm_cost}) to differ from wd=0 ({base_contract_cost_yakutia})"
    )
    page.locator(".dock-scroll .badge-FACT_2026", has_text="Валиден").wait_for(state="visible", timeout=8000)

    page.locator(".dock-header").click()
    page.keyboard.press("Control+k")
    dialog.wait_for(state="visible", timeout=5000)
    search_input.fill("Сброс параметров")
    page.keyboard.press("Enter")
    dialog.wait_for(state="hidden", timeout=5000)
    page.wait_for_function(
        "() => document.querySelector('.sim-field input[aria-label*=\"падение воды\"]')?.value === '0'",
        timeout=8000,
    )

    page.locator(".dock-header").click()
    page.keyboard.press("Control+k")
    dialog.wait_for(state="visible", timeout=5000)
    page.keyboard.press("Escape")
    dialog.wait_for(state="hidden", timeout=5000)

    extreme_session.assert_clean("hitl_passport_ctrl_k_exports")


# ---------------------------------------------------------------------------
# 5. Multi-Viewport Checks (1920x1080 Projector, 1366x768 Laptop, 390x844 Mobile)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "height", "label", "is_desktop"),
    [
        (1920, 1080, "projector_1920x1080", True),
        (1366, 768, "laptop_1366x768", True),
        (390, 844, "mobile_qr_390x844", False),
    ],
)
def test_multi_viewport_integrity(
    extreme_session: _ExtremeSession,
    width: int,
    height: int,
    label: str,
    is_desktop: bool,
) -> None:
    """Assert 0 console/page/5xx/4xx errors across all viewports & 0 horizontal overflow on desktop viewports."""
    extreme_session.reset_errors()
    page = extreme_session.page
    try:
        page.emulate_media(reduced_motion="reduce")
        page.set_viewport_size({"width": width, "height": height})
        _ensure_dock_open(page)
        _wait_two_frames(page)

        for rid in ("yakutia_2026", "evenkia_2026"):
            _select_region(page, rid)
            for tab_id in ("forecast", "reroute", "compare", "contract"):
                _select_tab(page, tab_id)
                _wait_two_frames(page)

                assert page.locator('[data-map-surface="true"]').is_visible()
                assert page.locator(".panel-dock").is_visible()
                assert page.locator(f'button[data-tab="{tab_id}"]').is_visible()

                if is_desktop:
                    _assert_no_horizontal_overflow(
                        page, f"{label}:{rid}:{tab_id}", check_dock=True, check_cards=True
                    )
                    for sel in (
                        f'button[data-region="{rid}"]',
                        f'button[data-tab="{tab_id}"]',
                        ".season-scrubber",
                    ):
                        box = page.locator(sel).first.bounding_box()
                        assert box is not None and box["width"] > 0 and box["height"] > 0, (
                            f"[{label}:{rid}:{tab_id}] {sel} missing/collapsed box"
                        )
                        assert box["x"] >= -1 and box["x"] + box["width"] <= width + 1, (
                            f"[{label}:{rid}:{tab_id}] {sel} exceeds horizontal viewport: {box}"
                        )
                else:
                    _assert_no_horizontal_overflow(
                        page, f"{label}:{rid}:{tab_id}", check_dock=True, check_cards=True
                    )
                    # Phones keep the season + horizon row in the bottom dock, inside the viewport
                    box = page.locator(".season-scrubber").bounding_box()
                    assert box is not None and box["x"] >= -1 and box["x"] + box["width"] <= width + 1

                if rid == "evenkia_2026" and tab_id == "forecast":
                    card = page.locator('[data-testid="sentinel-evenkia-card"]')
                    card.wait_for(state="visible", timeout=10000)
                    _assert_all_images_loaded(page, f"{label}:{rid}:{tab_id}")

        extreme_session.assert_clean(label)
    finally:
        page.emulate_media(reduced_motion="no-preference")
        page.set_viewport_size({"width": 1920, "height": 1080})


# ---------------------------------------------------------------------------
# 6. Edge-Case UI Stress & Live API Resilience
# ---------------------------------------------------------------------------


def test_edge_case_ui_stress_and_api_resilience(extreme_session: _ExtremeSession) -> None:
    """Exercise extreme MILP UI levers and verify fail-closed API error handling without crashes or NaN."""
    extreme_session.reset_errors()
    page = extreme_session.page
    page.set_viewport_size({"width": 1920, "height": 1080})
    _ensure_dock_open(page)
    _select_region(page, "yakutia_2026")
    _select_tab(page, "reroute")

    wd_slider = page.locator('.sim-field input[aria-label*="падение воды"]')
    lead_slider = page.locator('.sim-field input[aria-label*="Заблаговременность"]')
    lgt_btn = page.locator(".sim-toggles button.toggle-chip", has_text="Лихтеровка").first
    win_btn = page.locator(".sim-toggles button.toggle-chip", has_text="Зимник").first

    try:
        with page.expect_response(
            lambda r: _is_reroute_post(r, "yakutia_2026", water_drop_cm=80),
            timeout=10000,
        ):
            wd_slider.fill("80")
        with page.expect_response(
            lambda r: _is_reroute_post(r, "yakutia_2026", water_drop_cm=80, early_warning_days=5),
            timeout=10000,
        ):
            lead_slider.fill("5")
        with page.expect_response(
            lambda r: _is_reroute_post(r, "yakutia_2026", allow_lighterage=False),
            timeout=10000,
        ):
            lgt_btn.click()
        with page.expect_response(
            lambda r: _is_reroute_post(r, "yakutia_2026", allow_lighterage=False, allow_winter_road=False),
            timeout=10000,
        ):
            win_btn.click()

        _wait_no_skeleton(page)
        dock_text = page.locator(".panel-dock").inner_text()
        assert "NaN" not in dock_text and "undefined" not in dock_text and "Infinity" not in dock_text
        assert "0 посадок" in dock_text
        assert "HiGHS MILP" in dock_text
    finally:
        if "✕" in win_btn.inner_text():
            win_btn.click()
        if "✕" in lgt_btn.inner_text():
            lgt_btn.click()
        lead_slider.fill("14")
        wd_slider.fill("0")
        _wait_no_skeleton(page)

    base = extreme_session.url
    r_health = page.request.get(f"{base}/api/health")
    assert r_health.status == 200
    assert r_health.json()["status"] == "ok"

    for path_404 in (
        "/api/regions/unknown_basin_999/forecast",
        "/api/regions/unknown_basin_999/geo",
        "/api/regions/unknown_basin_999/compare-2026",
        "/api/regions/unknown_basin_999/export-csv",
        "/api/sentinel/unknown_basin_999",
        "/api/sentinel/unknown_basin_999/shoals",
    ):
        resp = page.request.get(f"{base}{path_404}")
        assert resp.status == 404, f"Expected 404 for {path_404}, got {resp.status}"
        assert "detail" in resp.json()

    for path_200 in (
        "/api/sentinel/yakutia_2026",
        "/api/sentinel/yakutia_2026/image",
        "/api/sentinel/yakutia_2026/shoals",
        "/api/sentinel/evenkia_2026/shoals",
    ):
        resp = page.request.get(f"{base}{path_200}")
        assert resp.status == 200, f"Expected 200 for {path_200}, got {resp.status}"

    for path_422 in (
        "/api/regions/yakutia_2026/forecast?water_drop_cm=-10",
        "/api/regions/yakutia_2026/forecast?water_drop_cm=999",
        "/api/regions/yakutia_2026/forecast?season=INVALID_SEASON",
        "/api/regions/yakutia_2026/export-csv?scenario=INVALID_SCENARIO",
    ):
        resp = page.request.get(f"{base}{path_422}")
        assert resp.status == 422, f"Expected 422 for {path_422}, got {resp.status}"

    r_bad_sim = page.request.post(
        f"{base}/api/simulate-region",
        data={"region": {"region_id": "", "name": "", "nodes": [], "fleet": []}},
    )
    assert r_bad_sim.status == 422

    base_contract = page.request.get(f"{base}/api/regions/yakutia_2026/export-contract").json()
    raw_inf = json.dumps(base_contract).replace(
        f'"cat1_completion_pct": {base_contract["output_payload"]["recommended_summary"]["cat1_completion_pct"]}',
        '"cat1_completion_pct": Infinity',
        1,
    )
    r_inf = page.request.post(
        f"{base}/api/validate-contract",
        data=raw_inf,
        headers={"Content-Type": "application/json"},
    )
    assert r_inf.status == 200
    assert r_inf.json()["valid"] is False

    mutated = json.loads(json.dumps(base_contract))
    mutated["security_boundaries"]["fgis_write_back"] = True
    r_fgis = page.request.post(f"{base}/api/validate-contract", data=mutated)
    assert r_fgis.status == 200
    assert r_fgis.json()["valid"] is False

    extreme_session.assert_clean("edge_case_resilience")
