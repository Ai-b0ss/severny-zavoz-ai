from __future__ import annotations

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

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class _Cp2Session:
    url: str
    context: BrowserContext
    page: Page
    blocked_external: list[str]
    console_errors: list[str]
    page_errors: list[str]
    bad_responses: list[str]

    def reset_errors(self) -> None:
        self.blocked_external.clear()
        self.console_errors.clear()
        self.page_errors.clear()
        self.bad_responses.clear()

    def assert_clean(self) -> None:
        assert self.blocked_external == [], f"External network requests attempted: {self.blocked_external}"
        assert self.console_errors == [], f"Browser console.error detected: {self.console_errors}"
        assert self.page_errors == [], f"Uncaught pageerror detected: {self.page_errors}"
        assert self.bad_responses == [], f"HTTP >=400 responses detected: {self.bad_responses}"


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


def _url_healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _maybe_save_screenshot(page: Page, filename: str) -> None:
    """Save control screenshot only when CP2_SCREENSHOT_DIR points OUTSIDE the repository."""
    out_dir_raw = os.environ.get("CP2_SCREENSHOT_DIR", "").strip()
    if not out_dir_raw:
        return
    out_dir = Path(out_dir_raw).resolve()
    try:
        out_dir.relative_to(ROOT.resolve())
        raise RuntimeError(f"Refusing to write screenshots inside repository: {out_dir}")
    except ValueError:
        pass
    out_dir.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(out_dir / filename), full_page=False)


@pytest.fixture(scope="module")
def cp2_server_url() -> str:
    port = _pick_free_port()
    url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["OFFLINE_MODE"] = "1"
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
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if _url_healthy(url):
                break
            if proc.poll() is not None:
                raise RuntimeError(f"uvicorn exited prematurely with code {proc.returncode}")
            time.sleep(0.15)
        else:
            raise RuntimeError(f"uvicorn failed to answer /api/health at {url} within 25s")
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)


@pytest.fixture(scope="module")
def cp2_browser() -> Browser:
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
def cp2_session(cp2_browser: Browser, cp2_server_url: str) -> _Cp2Session:
    """Single warm offline-firewalled Chromium session reused across CP2 E2E scenarios."""
    context = cp2_browser.new_context(
        viewport={"width": 1440, "height": 900},
        device_scale_factor=1,
    )
    blocked_external: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []

    parsed_base = urllib.parse.urlparse(cp2_server_url)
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
        if resp.status >= 400 and not resp.url.rstrip("/").endswith("/favicon.ico"):
            bad_responses.append(f"{resp.status} {resp.url}")

    def _on_console(msg: Any) -> None:
        if msg.type != "error":
            return
        if "favicon.ico" in msg.text:
            return
        if "status of 404" in msg.text and not bad_responses:
            return
        console_errors.append(msg.text)

    page.on("response", _on_response)
    page.on("console", _on_console)
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))

    page.goto(cp2_server_url, wait_until="domcontentloaded", timeout=25000)
    page.wait_for_selector(".panel-dock", timeout=15000)
    # The tactical HUD starts with the inspector collapsed to its KPI pill on the "Окна" tab;
    # the analytical suites start from the open inspector on the forecast tab.
    page.locator(".dock-launcher").click()
    page.locator('button[data-tab="forecast"]').click()
    page.wait_for_selector(".kpi-grid", timeout=15000)
    page.wait_for_selector('[data-map-surface="true"]', timeout=15000)

    session = _Cp2Session(
        url=cp2_server_url,
        context=context,
        page=page,
        blocked_external=blocked_external,
        console_errors=console_errors,
        page_errors=page_errors,
        bad_responses=bad_responses,
    )
    try:
        yield session
    finally:
        context.close()


def _select_region(page: Page, region_id: str) -> None:
    cur = page.locator('[data-map-surface="true"]').get_attribute("data-region")
    if cur != region_id:
        page.locator(f'button[data-region="{region_id}"]').click()
        page.wait_for_function(
            "(rid) => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-region') === rid",
            arg=region_id,
            timeout=10000,
        )


def _read_map_flow_attrs(page: Page) -> dict[str, str]:
    # Flow rows live in the legend popover, opened from the "?" map control
    if page.locator(".legend-items").count() == 0:
        page.locator('[data-testid="map-legend-btn"]').click()
        page.locator(".legend-items").wait_for(state="visible", timeout=5000)
    return page.evaluate(
        """() => {
            const el = document.querySelector('[data-map-surface="true"]');
            const legendRows = Array.from(document.querySelectorAll('.legend-flow-row')).map((r) => ({
                mode: r.getAttribute('data-flow-mode') || '',
                tons: r.getAttribute('data-flow-tons') || '',
                width: r.getAttribute('data-flow-width') || '',
            }));
            return {
                liveStress: el?.getAttribute('data-live-stress') || '',
                flowSource: el?.getAttribute('data-flow-source') || '',
                riverTons: el?.getAttribute('data-flow-river-tons') || '',
                lighterageTons: el?.getAttribute('data-flow-lighterage-tons') || '',
                winterTons: el?.getAttribute('data-flow-winter-tons') || '',
                aviationTons: el?.getAttribute('data-flow-aviation-tons') || '',
                aviationFlights: el?.getAttribute('data-flow-aviation-flights') || '',
                legendJson: JSON.stringify(legendRows),
            };
        }"""
    )


def test_cp2_live_stress_map_flow_sync_and_a2ui_cards(cp2_session: _Cp2Session):
    """Stress slider + A2UI breaking-point + FGIS/Murmansk fail-closed refusal update ArcticMap live."""
    cp2_session.reset_errors()
    page = cp2_session.page
    _select_region(page, "yakutia_2026")

    # Open Stress-Test tab & wait for baseline flow snapshot on ArcticMap
    with page.expect_response(
        lambda r: "/api/stress-test" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        page.locator('button[data-tab="stress"]').click()
    page.wait_for_selector('[data-testid="stress-kpi-grid"]', timeout=10000)
    page.wait_for_function(
        """() => {
            const el = document.querySelector('[data-map-surface="true"]');
            return Number(el?.getAttribute('data-flow-river-tons') || '0') > 0;
        }""",
        timeout=10000,
    )
    page.wait_for_timeout(350)

    before_attrs = _read_map_flow_attrs(page)
    assert before_attrs["liveStress"] == "false"
    assert before_attrs["flowSource"] == "baseline"
    _maybe_save_screenshot(page, "cp2_map_before_stress.png")

    # 1. Trigger Perfect Storm preset -> live map flows & legend widths must update
    with page.expect_response(
        lambda r: "/api/stress-test" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        page.locator('[data-testid="stress-preset-perfectstorm"]').click()

    page.wait_for_function(
        """([prevAvia, prevLgt]) => {
            const el = document.querySelector('[data-map-surface="true"]');
            if (!el) return false;
            return (
                el.getAttribute('data-live-stress') === 'true' &&
                (
                    el.getAttribute('data-flow-aviation-flights') !== prevAvia ||
                    el.getAttribute('data-flow-lighterage-tons') !== prevLgt
                )
            );
        }""",
        arg=[before_attrs["aviationFlights"], before_attrs["lighterageTons"]],
        timeout=10000,
    )
    page.wait_for_timeout(350)

    after_stress_attrs = _read_map_flow_attrs(page)
    assert after_stress_attrs["liveStress"] == "true"
    assert after_stress_attrs["flowSource"] == "stress"
    assert after_stress_attrs["legendJson"] != before_attrs["legendJson"]
    assert page.locator('[data-testid="map-live-override-chip"]').is_visible()
    _maybe_save_screenshot(page, "cp2_map_after_stress.png")

    # Reset back to baseline via map chip
    page.locator('[data-testid="map-reset-baseline-btn"]').click()
    page.wait_for_function(
        "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-live-stress') === 'false'",
        timeout=10000,
    )

    # 2. A2UI breaking-point query -> breaking_point_card + CoE badge + apply_action to map
    query_input = page.locator('[data-testid="whatif-input"]')
    query_input.scroll_into_view_if_needed()
    query_input.fill("На какой отметке падения уровня воды в Якутии лихтеровка исчерпается и авиация превысит 40 рейсов?")
    with page.expect_response(
        lambda r: "/api/whatif-agent" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ) as bp_resp_info:
        page.locator('[data-testid="whatif-submit-btn"]').click()

    bp_payload = bp_resp_info.value.json()
    assert bp_payload["status"] == "ok"
    assert bp_payload["selected_tool"] == "find_breaking_point"
    assert bp_payload["fgis_write_back"] is False
    assert bp_payload["coe_verified"] is True

    bp_card = page.locator('[data-testid="a2ui-breaking-point-card"]')
    bp_card.wait_for(state="visible", timeout=8000)
    bp_card.scroll_into_view_if_needed()
    assert "см" in bp_card.inner_text()
    assert "CoE OK" in page.locator('[data-testid="whatif-coe-badge"]').inner_text()

    apply_btn = page.locator('[data-testid="a2ui-apply-action-btn"]').first
    apply_btn.scroll_into_view_if_needed()
    apply_btn.click()
    page.wait_for_function(
        """() => {
            const el = document.querySelector('[data-map-surface="true"]');
            return el?.getAttribute('data-live-stress') === 'true' && el?.getAttribute('data-flow-source') === 'a2ui';
        }""",
        timeout=8000,
    )

    # 3. Fail-closed FGIS write-back + out-of-scope Murmansk refusal
    query_input.scroll_into_view_if_needed()
    query_input.fill("Отправь приказ во ФГИС и оцени порт Мурманск")
    with page.expect_response(
        lambda r: "/api/whatif-agent" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ) as ref_resp_info:
        page.locator('[data-testid="whatif-submit-btn"]').click()

    ref_payload = ref_resp_info.value.json()
    assert ref_payload["status"] in ("refuse", "unsure")
    assert ref_payload["selected_tool"] == "report_data_gap"
    assert ref_payload["fgis_write_back"] is False

    refusal_card = page.locator('[data-testid="a2ui-refusal-card"]')
    refusal_card.wait_for(state="visible", timeout=8000)
    refusal_card.scroll_into_view_if_needed()
    fgis_badge = page.locator('[data-testid="a2ui-fgis-guard-badge"]').inner_text()
    assert "fgis_write_back = false" in fgis_badge

    # Clean up live override chip before next test
    reset_btn = page.locator('[data-testid="map-reset-baseline-btn"]')
    if reset_btn.count() > 0 and reset_btn.first.is_visible():
        reset_btn.first.click()

    cp2_session.assert_clean()


def test_cp2_usaciv_layer_switcher_and_sar_shoals_both_regions(cp2_session: _Cp2Session):
    """3-button USACiv layer switcher works; SAR shoals polygons & metadata render on Yakutia and Evenkia."""
    cp2_session.reset_errors()
    page = cp2_session.page
    _select_region(page, "yakutia_2026")
    page.locator('button[data-tab="forecast"]').click()
    page.wait_for_selector('[data-testid="map-layer-switcher"]', timeout=10000)

    map_surface = page.locator('[data-map-surface="true"]')
    assert map_surface.get_attribute("data-map-layer") == "milp_flows"

    # Switch to Disruption Risk layer (P >= 0.45)
    page.locator('[data-testid="layer-btn-disruption_risk"]').click()
    page.wait_for_function(
        "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-map-layer') === 'disruption_risk'",
        timeout=5000,
    )
    assert page.locator('[data-testid="layer-btn-disruption_risk"]').get_attribute("aria-pressed") == "true"

    # Switch to SAR Shoals layer on Yakutia -> fetches /api/regions/yakutia_2026/shoals-sar
    with page.expect_response(
        lambda r: "/api/regions/yakutia_2026/shoals-sar" in r.url and r.status == 200,
        timeout=10000,
    ) as yak_sar_resp:
        page.locator('[data-testid="layer-btn-sar_shoals"]').click()
    yak_gj = yak_sar_resp.value.json()
    assert yak_gj["type"] == "FeatureCollection"
    assert len(yak_gj["features"]) >= 6

    page.wait_for_function(
        """() => {
            const el = document.querySelector('[data-map-surface="true"]');
            return el?.getAttribute('data-map-layer') === 'sar_shoals' && Number(el?.getAttribute('data-sar-shoals-count') || '0') >= 6;
        }""",
        timeout=8000,
    )
    sar_tooltip = page.locator('[data-testid="map-sar-tooltip"]')
    sar_tooltip.wait_for(state="visible", timeout=8000)
    assert "Sentinel-1 SAR" in sar_tooltip.inner_text()
    assert "FACT_SENTINEL1_SAR" in sar_tooltip.inner_text()
    assert (
        page.locator('[data-testid="sar-shoal-marker"]').count() >= 1
        or page.locator('[data-testid="sar-shoal-polygon"]').count() >= 1
    ), "Expected visible SAR shoal markers/polygons on Yakutia"

    # Switch to Evenkia while SAR layer is active -> fetches /api/regions/evenkia_2026/shoals-sar
    with page.expect_response(
        lambda r: "/api/regions/evenkia_2026/shoals-sar" in r.url and r.status == 200,
        timeout=10000,
    ) as evk_sar_resp:
        _select_region(page, "evenkia_2026")
    evk_gj = evk_sar_resp.value.json()
    assert evk_gj["type"] == "FeatureCollection"
    assert len(evk_gj["features"]) >= 7

    page.wait_for_function(
        """() => {
            const el = document.querySelector('[data-map-surface="true"]');
            return el?.getAttribute('data-region') === 'evenkia_2026' && Number(el?.getAttribute('data-sar-shoals-count') || '0') >= 7;
        }""",
        timeout=8000,
    )
    assert (
        page.locator('[data-testid="sar-shoal-marker"]').count() >= 1
        or page.locator('[data-testid="sar-shoal-polygon"]').count() >= 1
    ), "Expected visible SAR shoal markers/polygons on Evenkia"
    page.wait_for_timeout(350)
    _maybe_save_screenshot(page, "cp2_map_evenkia_sar_shoals.png")

    # Return to MILP flows layer
    page.locator('[data-testid="layer-btn-milp_flows"]').click()
    page.wait_for_function(
        "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-map-layer') === 'milp_flows'",
        timeout=5000,
    )
    cp2_session.assert_clean()


def test_cp2_latch_green_red_pareto_and_provenance_boundaries(cp2_session: _Cp2Session):
    """Closed-loop LATCH green/red commits, QD-Rec Pareto 3-4 cards, and Applicability Boundaries + SHA-256."""
    cp2_session.reset_errors()
    page = cp2_session.page
    _select_region(page, "yakutia_2026")
    page.locator('button[data-tab="reroute"]').click()
    page.wait_for_selector('[data-testid="decision-journal-card"]', timeout=10000)

    # Fetch canonical model_bundle_sha256 from /api/provenance
    prov_resp = page.request.get(f"{cp2_session.url}/api/provenance")
    assert prov_resp.status == 200
    prov_data = prov_resp.json()
    expected_sha = prov_data["model_bundle_sha256"]
    assert re.fullmatch(r"[0-9a-f]{64}", expected_sha)
    assert len(prov_data["applicability_boundaries_ru"]) == 4

    # 1. DecisionProofPanel Applicability Boundaries + Model Bundle SHA-256
    boundaries_card = page.locator('[data-testid="applicability-boundaries-card"]')
    boundaries_card.scroll_into_view_if_needed()
    boundaries_card.wait_for(state="visible", timeout=8000)
    assert "Границы применимости" in boundaries_card.inner_text()
    assert boundaries_card.locator(".boundaries-list li").count() == 4
    sha_badge_text = page.locator('[data-testid="model-bundle-sha256"]').inner_text()
    assert expected_sha[:12] in sha_badge_text, f"Expected SHA prefix {expected_sha[:12]} in {sha_badge_text!r}"

    # 2. QD-Rec Pareto Portfolio (3-4 strategies)
    pareto_btn = page.locator('[data-testid="pareto-load-btn"]')
    pareto_btn.scroll_into_view_if_needed()
    with page.expect_response(
        lambda r: "/api/regions/yakutia_2026/pareto" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        pareto_btn.click()

    pareto_cards = page.locator('[data-testid="pareto-strategy-card"]')
    pareto_cards.first.wait_for(state="visible", timeout=8000)
    assert pareto_cards.count() >= 3
    strategy_ids = [
        pareto_cards.nth(i).get_attribute("data-strategy-id")
        for i in range(pareto_cards.count())
    ]
    assert {"min_budget", "max_cat1_pre_freeze", "min_aviation"}.issubset(set(strategy_ids))

    # Apply Pareto strategy onto ArcticMap
    pareto_cards.nth(1).locator('[data-testid="pareto-apply-map-btn"]').click()
    page.wait_for_function(
        "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-flow-source') === 'pareto'",
        timeout=6000,
    )

    # 3. Closed-loop LATCH GREEN 1-click commit (reject action index 2: yana_bar:LIGHTERAGE:2 -> green <5%, 0 Cat-1 loss)
    action_cards = page.locator('[data-testid="decision-journal-card"] .action-card')
    assert action_cards.count() >= 4
    green_reject_btn = action_cards.nth(2).locator("button.hitl-btn.reject")
    green_reject_btn.scroll_into_view_if_needed()
    with page.expect_response(
        lambda r: "/api/regions/yakutia_2026/hitl/quote" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ) as green_q_resp:
        green_reject_btn.click()
    assert green_q_resp.value.json()["risk_tier"] == "green"

    latch_banner = page.locator('[data-testid="latch-quote-banner"]')
    latch_banner.scroll_into_view_if_needed()
    latch_banner.wait_for(state="visible", timeout=8000)
    assert latch_banner.get_attribute("data-risk-tier") == "green"
    assert page.locator('[data-testid="latch-green-gate"]').is_visible()

    with page.expect_response(
        lambda r: "/api/regions/yakutia_2026/hitl/commit" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ) as green_c_resp:
        page.locator('[data-testid="latch-green-commit-btn"]').click()
    assert green_c_resp.value.json()["fgis_write_back"] is False
    page.locator('[data-testid="latch-committed-badge"]').wait_for(state="visible", timeout=6000)

    # Undo action index 2 rejection, then trigger LATCH RED Anti-Approval-Fatigue gate on action index 7 (yana_ust_kuyga:WINTER_ROAD:2, 18000 t)
    green_reject_btn.scroll_into_view_if_needed()
    green_reject_btn.click()

    red_reject_btn = action_cards.nth(7).locator("button.hitl-btn.reject")
    red_reject_btn.scroll_into_view_if_needed()
    with page.expect_response(
        lambda r: "/api/regions/yakutia_2026/hitl/quote" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ) as red_q_resp:
        red_reject_btn.click()
    assert red_q_resp.value.json()["risk_tier"] == "red"

    page.wait_for_function(
        "() => document.querySelector('[data-testid=\"latch-quote-banner\"]')?.getAttribute('data-risk-tier') === 'red'",
        timeout=8000,
    )
    red_gate = page.locator('[data-testid="latch-red-gate"]')
    red_gate.scroll_into_view_if_needed()
    red_gate.wait_for(state="visible", timeout=6000)

    # Red commit button MUST be disabled before selecting a reason code
    red_commit_btn = page.locator('[data-testid="latch-red-commit-btn"]')
    assert red_commit_btn.is_disabled()

    page.locator('[data-testid="latch-reason-select"]').select_option("FLEET_LIMIT")
    page.locator('[data-testid="latch-reason-comment"]').fill("Проверка красного шлюза штаба 411-ФЗ")
    assert red_commit_btn.is_enabled()

    with page.expect_response(
        lambda r: "/api/regions/yakutia_2026/hitl/commit" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ) as red_c_resp:
        red_commit_btn.click()
    assert red_c_resp.value.json()["risk_tier"] == "red"
    assert red_c_resp.value.json()["fgis_write_back"] is False

    journal_entries = page.locator('[data-testid="latch-journal-entry"]')
    page.wait_for_function(
        "() => document.querySelectorAll('[data-testid=\"latch-journal-entry\"]').length >= 2",
        timeout=6000,
    )
    journal_text = page.locator('[data-testid="latch-disputed-journal"]').inner_text()
    assert "GREEN" in journal_text and "RED" in journal_text

    # Toggle action index 7 back to PENDING for clean state
    red_reject_btn.scroll_into_view_if_needed()
    red_reject_btn.click()

    # 4. DispatchPassport on Contract tab displays Applicability Boundaries, SHA-256 & LATCH journal
    page.locator('button[data-tab="contract"]').click()
    passport_bounds = page.locator('[data-testid="passport-boundaries-card"]')
    passport_bounds.scroll_into_view_if_needed()
    passport_bounds.wait_for(state="visible", timeout=10000)
    assert "Границы применимости" in passport_bounds.inner_text()
    assert passport_bounds.locator(".boundaries-list li").count() == 4

    passport_sha = page.locator('[data-testid="passport-model-sha"]').inner_text()
    assert expected_sha[:12] in passport_sha

    passport_latch = page.locator('[data-testid="passport-latch-journal"]')
    passport_latch.scroll_into_view_if_needed()
    passport_latch.wait_for(state="visible", timeout=6000)
    assert "LATCH SHA-256" in passport_latch.inner_text()

    cp2_session.assert_clean()
