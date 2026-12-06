from __future__ import annotations

import copy
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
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
class _KillerAppSession:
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


@pytest.fixture(scope="module")
def killer_server_url() -> str:
    port = _pick_free_port()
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
def killer_browser() -> Browser:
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
def killer_session(killer_browser: Browser, killer_server_url: str) -> _KillerAppSession:
    """Warm offline-firewalled Chromium session reused across all interactive feature journeys."""
    context = killer_browser.new_context(
        viewport={"width": 1440, "height": 900},
        device_scale_factor=1,
    )
    blocked_external: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []

    parsed_base = urllib.parse.urlparse(killer_server_url)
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

    page.goto(killer_server_url, wait_until="domcontentloaded", timeout=25000)
    page.wait_for_selector(".panel-dock", timeout=15000)
    # The tactical HUD starts with the inspector collapsed to its KPI pill on the "Окна" tab;
    # the analytical suites start from the open inspector on the forecast tab.
    page.locator(".dock-launcher").click()
    page.locator('button[data-tab="forecast"]').click()
    page.wait_for_selector(".kpi-grid", timeout=15000)
    page.wait_for_selector('[data-map-surface="true"]', timeout=15000)

    session = _KillerAppSession(
        url=killer_server_url,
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


def test_stress_test_sliders_live_milp_and_shoal_profile(killer_session: _KillerAppSession):
    """Moving stress-test sliders triggers live /api/stress-test MILP update, latency badge & shoal cross-section."""
    killer_session.reset_errors()
    page = killer_session.page

    # Open Stress-Test tab and await initial baseline /api/stress-test
    with page.expect_response(
        lambda r: "/api/stress-test" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        page.locator('button[data-tab="stress"]').click()

    page.wait_for_selector('[data-testid="stress-kpi-grid"]', timeout=10000)
    page.wait_for_selector('[data-testid="stress-draft-section"]', timeout=10000)

    latency_text = page.locator('[data-testid="stress-latency-badge"]').inner_text()
    assert "HiGHS MILP:" in latency_text and "мс" in latency_text, f"Unexpected latency badge: {latency_text!r}"

    kpi_before = page.locator('[data-testid="stress-kpi-cost"]').inner_text().strip()
    delta_strip_before = page.locator('[data-testid="stress-depth-delta-strip"]').inner_text().strip()

    # Drag depth shift slider to -35 cm -> triggers live HiGHS MILP /api/stress-test
    depth_slider = page.locator('[data-testid="slider-depth-shift"]')
    with page.expect_response(
        lambda r: "/api/stress-test" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        depth_slider.fill("-35")

    page.wait_for_function(
        """(prev) => {
            const el = document.querySelector('[data-testid="stress-depth-delta-strip"]');
            return Boolean(el && el.innerText.includes('35 см') && el.innerText.trim() !== prev);
        }""",
        arg=delta_strip_before,
        timeout=8000,
    )

    # Also test freeze-up shift & aviation tariff sliders via 'Идеальный шторм' preset
    with page.expect_response(
        lambda r: "/api/stress-test" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        page.locator('[data-testid="stress-preset-perfectstorm"]').click()

    page.wait_for_function(
        """(prevKpi) => {
            const el = document.querySelector('[data-testid="stress-kpi-cost"]');
            const txt = (el?.innerText || '').trim();
            return txt.length > 0 && txt !== prevKpi;
        }""",
        arg=kpi_before,
        timeout=8000,
    )

    kpi_after = page.locator('[data-testid="stress-kpi-cost"]').inner_text().strip()
    assert kpi_after != kpi_before, "Stress-test KPIs did not update under Perfect Storm"
    assert "40 см" in page.locator('[data-testid="val-depth-shift"]').inner_text()
    assert "10 сут" in page.locator('[data-testid="val-freeze-shift"]').inner_text()
    assert "+30%" in page.locator('[data-testid="val-aviation-tariff"]').inner_text()

    # Shoal profile SVG updated with stressed cross-section
    shoal_svg = page.locator('[data-testid="stress-draft-section"] svg.draft-svg')
    assert shoal_svg.count() == 1
    assert "−40 см" in page.locator('[data-testid="stress-depth-delta-strip"]').inner_text()

    killer_session.assert_clean()


def test_whatif_agent_russian_query_tool_call_and_slider_sync(killer_session: _KillerAppSession):
    """Submitting a Russian query to What-If advisor displays tool-call badge, MILP numbers, and syncs sliders."""
    killer_session.reset_errors()
    page = killer_session.page

    # Ensure we are on Stress-Test tab
    if page.locator('[data-testid="whatif-agent-card"]').count() == 0:
        page.locator('button[data-tab="stress"]').click()
        page.wait_for_selector('[data-testid="whatif-agent-card"]', timeout=10000)

    mode_badge = page.locator('[data-testid="whatif-mode-badge"]').inner_text()
    assert "HiGHS MILP" in mode_badge

    query_input = page.locator('[data-testid="whatif-input"]')
    query_input.scroll_into_view_if_needed()
    query_input.fill("Что если Бар Яны просядет на 30 см, ледостав раньше на 7 дней и авиа подорожает на 20%?")

    with page.expect_response(
        lambda r: "/api/whatif-agent" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ) as resp_info:
        page.locator('[data-testid="whatif-submit-btn"]').click()

    payload = resp_info.value.json()
    assert payload["parsed_params"]["depth_shift_cm"] == -30
    assert payload["parsed_params"]["freeze_shift_days"] == -7
    assert payload["parsed_params"]["aviation_tariff_pct"] == 20

    page.wait_for_selector('[data-testid="whatif-response"]', timeout=8000)
    tool_pill = page.locator('[data-testid="whatif-tool-call"]').inner_text()
    assert "run_stress_test" in tool_pill
    assert "30 см" in tool_pill
    assert "7 сут" in tool_pill
    assert "+20%" in tool_pill

    answer_text = page.locator('[data-testid="whatif-answer-text"]').inner_text()
    assert len(answer_text.strip()) > 20
    assert re.search(r"\d", answer_text), f"Expected concrete MILP numbers in answer_ru: {answer_text!r}"

    # Verify sliders synced automatically to agent's tool arguments
    assert page.locator('[data-testid="slider-depth-shift"]').input_value() == "-30"
    assert page.locator('[data-testid="slider-freeze-shift"]').input_value() == "-7"
    assert page.locator('[data-testid="slider-aviation-tariff"]').input_value() == "20"

    killer_session.assert_clean()


def test_dropin_kolyma_one_click_and_stress_without_breaking_builtins(killer_session: _KillerAppSession):
    """1-click Kolyma drop-in loads kolyma_2026 live, runs forecast + MILP + Stress-Test, preserves Yakutia/Evenkia."""
    killer_session.reset_errors()
    page = killer_session.page

    # Open Drop-in modal from top region switcher
    dropin_btn = page.locator('[data-testid="open-dropin-region-btn"]')
    dropin_btn.wait_for(state="visible", timeout=8000)
    dropin_btn.click()
    page.wait_for_selector('[data-testid="dropin-region-modal"]', timeout=5000)

    # Click 1-click Kolyma loader
    with page.expect_response(
        lambda r: "/api/regions/drop-in" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        page.locator('[data-testid="dropin-load-kolyma-btn"]').click()

    # Success toast appears & region switches to kolyma_2026
    toast = page.locator('[data-testid="dropin-toast"]')
    toast.wait_for(state="visible", timeout=8000)
    assert "без правки кода" in toast.inner_text()

    page.wait_for_function(
        "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-region') === 'kolyma_2026'",
        timeout=10000,
    )
    assert page.locator('button[data-region="kolyma_2026"]').is_visible()

    # Check Forecast tab renders live Kolyma nodes
    page.locator('button[data-tab="forecast"]').click()
    page.wait_for_function(
        "() => (document.querySelector('.panel-dock')?.innerText || '').includes('Колым')",
        timeout=10000,
    )
    page.wait_for_selector('[data-testid="draft-cross-section"]', timeout=10000)

    # Check 411-ФЗ tab renders live HiGHS MILP plan for Kolyma
    page.locator('button[data-tab="reroute"]').click()
    page.wait_for_selector('[data-testid="decision-journal-card"]', timeout=10000)
    assert "HiGHS MILP" in page.locator(".panel-dock").inner_text()

    # Check Stress-Test works live on Kolyma
    with page.expect_response(
        lambda r: "/api/stress-test" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        page.locator('button[data-tab="stress"]').click()
    page.wait_for_selector('[data-testid="stress-kpi-grid"]', timeout=10000)
    assert "Колым" in page.locator('[data-testid="stress-test-panel"]').inner_text()

    # Verify Yakutia and Evenkia remain intact and switchable
    page.locator('button[data-region="yakutia_2026"]').click()
    page.wait_for_function(
        "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-region') === 'yakutia_2026'",
        timeout=10000,
    )
    page.locator('button[data-region="evenkia_2026"]').click()
    page.wait_for_function(
        "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-region') === 'evenkia_2026'",
        timeout=10000,
    )

    killer_session.assert_clean()


def test_dropin_custom_json_upload_loads_4th_region_cleanly(killer_session: _KillerAppSession):
    """Uploading a custom JSON file registers and renders a 4th basin cleanly with zero overflow."""
    killer_session.reset_errors()
    page = killer_session.page

    # Build a valid synthetic 4th Arctic basin JSON derived from Kolyma template
    tpl_resp = page.request.get(f"{killer_session.url}/api/regions/template/kolyma_2026")
    assert tpl_resp.status == 200
    custom_basin = copy.deepcopy(tpl_resp.json())
    custom_basin["region_id"] = "anabar_test_2026"
    custom_basin["name"] = "Республика Саха — Анабарский бассейн (Тест 4-го региона)"
    custom_basin["short_name"] = "Анабар (Саскылах)"
    custom_basin["rivers"] = ["Анабар"]
    if custom_basin.get("nodes"):
        custom_basin["nodes"][0]["id"] = "anabar_saskylakh"
        custom_basin["nodes"][0]["name"] = "Саскылах / перекат Анабарский"
        custom_basin["nodes"][0]["river"] = "Анабар"
        custom_basin["nodes"][0]["lat"] = 71.96
        custom_basin["nodes"][0]["lon"] = 114.09
    custom_basin.pop("geojson", None)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=False
    ) as tmp:
        json.dump(custom_basin, tmp, ensure_ascii=False, indent=2)
        tmp_path = Path(tmp.name)

    inflight: set[Any] = set()

    def _on_api_req(req: Any) -> None:
        if "/api/" in req.url:
            inflight.add(req)

    def _on_api_done(req: Any) -> None:
        inflight.discard(req)

    def _drain_api_requests(quiet_ms: int = 450, timeout_s: float = 12.0) -> None:
        deadline = time.monotonic() + timeout_s
        quiet_since: float | None = None
        while time.monotonic() < deadline:
            page.wait_for_timeout(50)
            if not inflight:
                if quiet_since is None:
                    quiet_since = time.monotonic()
                elif (time.monotonic() - quiet_since) * 1000.0 >= quiet_ms:
                    return
            else:
                quiet_since = None
        raise AssertionError(f"In-flight API requests failed to drain within {timeout_s}s: {len(inflight)} remaining")

    page.on("request", _on_api_req)
    page.on("requestfinished", _on_api_done)
    page.on("requestfailed", _on_api_done)
    try:
        page.locator('[data-testid="open-dropin-region-btn"]').click()
        page.wait_for_selector('[data-testid="dropin-region-modal"]', timeout=5000)

        with page.expect_response(
            lambda r: "/api/regions/drop-in" in r.url and r.request.method == "POST" and r.status == 200,
            timeout=10000,
        ):
            page.locator('[data-testid="dropin-file-input"]').set_input_files(str(tmp_path))

        page.wait_for_function(
            "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-region') === 'anabar_test_2026'",
            timeout=10000,
        )
        # Drain all SPA fetches (including debounced /api/stress-test) for anabar_test_2026
        _drain_api_requests(quiet_ms=450)
        assert page.locator('button[data-region="anabar_test_2026"]').is_visible()

        # Verify zero horizontal overflow at 1440x900
        dims = page.evaluate(
            "() => ({ scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth })"
        )
        assert dims["scrollW"] <= dims["innerW"] + 1

        # Switch UI back to built-in region and drain ALL in-flight API fetches BEFORE deleting dynamic regions
        # so un-aborted SPA requests for anabar_test_2026 never race against DELETE -> 404.
        page.locator('button[data-region="yakutia_2026"]').click()
        page.wait_for_function(
            "() => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-region') === 'yakutia_2026'",
            timeout=10000,
        )
        _drain_api_requests(quiet_ms=450)

        # Clean up dynamic regions so server returns to pristine built-in state
        for rid in ("anabar_test_2026", "kolyma_2026"):
            del_resp = page.request.delete(f"{killer_session.url}/api/regions/drop-in/{rid}")
            assert del_resp.status == 200

        killer_session.assert_clean()
    finally:
        page.remove_listener("request", _on_api_req)
        page.remove_listener("requestfinished", _on_api_done)
        page.remove_listener("requestfailed", _on_api_done)
        if tmp_path.exists():
            tmp_path.unlink()
