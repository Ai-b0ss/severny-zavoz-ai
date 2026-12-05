from __future__ import annotations

import csv
import io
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
from playwright.sync_api import Browser, BrowserContext, Locator, Page, sync_playwright

from backend.main import CSV_EXPORT_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")


@dataclass
class _AppSession:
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
def live_server_url() -> str:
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
def chromium_browser() -> Browser:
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
def app_session(chromium_browser: Browser, live_server_url: str) -> _AppSession:
    """Single warm offline-firewalled Chromium context/page reused across E2E journeys (<25s total)."""
    context = chromium_browser.new_context(
        viewport={"width": 1440, "height": 900},
        device_scale_factor=1,
    )
    blocked_external: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []

    parsed_base = urllib.parse.urlparse(live_server_url)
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

    page.goto(live_server_url, wait_until="domcontentloaded", timeout=25000)
    page.wait_for_selector(".panel-dock", timeout=15000)
    # The tactical HUD starts with the inspector collapsed to its KPI pill on the "Окна" tab;
    # the analytical suites start from the open inspector on the forecast tab.
    page.locator(".dock-launcher").click()
    page.locator('button[data-tab="forecast"]').click()
    page.wait_for_selector(".kpi-grid", timeout=15000)
    page.wait_for_selector('[data-map-surface="true"]', timeout=15000)

    session = _AppSession(
        url=live_server_url,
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


def _expect_reachable(page: Page, locator: Locator, label: str, *, allow_descendant_only: bool = True) -> None:
    assert locator.count() > 0, f"Control {label!r} not found in DOM"
    target = locator.first
    target.wait_for(state="visible", timeout=8000)
    box = target.bounding_box()
    assert box is not None and box["width"] > 0 and box["height"] > 0, (
        f"Control {label!r} has invalid bounding box: {box}"
    )

    vp = page.viewport_size
    assert vp is not None
    assert box["x"] >= -1, f"Control {label!r} clipped on left: x={box['x']}"
    assert box["y"] >= -1, f"Control {label!r} clipped on top: y={box['y']}"
    assert box["x"] + box["width"] <= vp["width"] + 1, (
        f"Control {label!r} overflows right viewport edge: {box['x'] + box['width']} > {vp['width']}"
    )
    assert box["y"] + box["height"] <= vp["height"] + 1, (
        f"Control {label!r} overflows bottom viewport edge: {box['y'] + box['height']} > {vp['height']}"
    )

    hit_ok = target.evaluate(
        """(el, allowDescOnly) => {
            const rect = el.getBoundingClientRect();
            const cx = rect.left + rect.width / 2;
            const cy = rect.top + rect.height / 2;
            const hit = document.elementFromPoint(cx, cy);
            if (!hit) return { ok: false, hitTag: null };
            const ok = el === hit || el.contains(hit) || (!allowDescOnly && hit.contains(el));
            return {
                ok,
                hitTag: hit.tagName + (hit.className ? '.' + String(hit.className).trim().replace(/\\s+/g, '.') : ''),
                cx,
                cy,
            };
        }""",
        allow_descendant_only,
    )
    assert hit_ok["ok"], (
        f"Control {label!r} is occluded at ({hit_ok.get('cx'):.1f}, {hit_ok.get('cy'):.1f}) "
        f"by {hit_ok.get('hitTag')}"
    )


def test_offline_stand_resilience_and_fonts(app_session: _AppSession):
    """Zero external requests allowed across all tabs/regions; local fonts loaded; 0 console/page/HTTP errors."""
    page = app_session.page

    # Exercise every dock tab and both regions under the strict offline route firewall
    page.locator('button[data-tab="reroute"]').click()
    page.wait_for_selector('[data-testid="decision-journal-card"]', timeout=10000)

    page.locator('button[data-tab="compare"]').click()
    page.wait_for_selector("table.data-table", timeout=10000)

    page.locator('button[data-tab="contract"]').click()
    page.wait_for_selector("textarea.code-editor", timeout=10000)

    page.locator('button[data-tab="forecast"]').click()
    page.wait_for_selector(".kpi-grid", timeout=10000)

    _select_region(page, "evenkia_2026")
    page.wait_for_selector('[data-testid="sentinel-evenkia-card"] img', timeout=10000)
    page.wait_for_function(
        """() => {
            const imgs = Array.from(document.querySelectorAll('[data-testid="sentinel-evenkia-card"] img'));
            return imgs.some((img) => img.complete && img.naturalWidth > 0);
        }""",
        timeout=10000,
    )

    fonts_status = page.evaluate(
        "async () => { if (!document.fonts) return 'unsupported'; await document.fonts.ready; return document.fonts.status; }"
    )
    assert fonts_status == "loaded", f"Expected document.fonts.status == 'loaded', got {fonts_status!r}"
    app_session.assert_clean()


def test_viewport_1366_and_1920_reachability_no_overflow(app_session: _AppSession):
    """At BOTH 1366x768 and 1920x1080: zero horizontal overflow and hit-test reachability of all primary controls."""
    app_session.reset_errors()
    page = app_session.page
    _select_region(page, "yakutia_2026")
    page.locator('button[data-tab="forecast"]').click()
    page.wait_for_selector(".kpi-grid", timeout=10000)

    for width, height in ((1366, 768), (1920, 1080)):
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate("() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")

        dims = page.evaluate(
            "() => ({ scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth })"
        )
        assert dims["scrollW"] <= dims["innerW"] + 1, (
            f"Horizontal overflow at {width}x{height}: scrollWidth={dims['scrollW']} > innerWidth={dims['innerW']}"
        )

        _expect_reachable(page, page.locator('button[data-region="yakutia_2026"]'), f"region yakutia ({width}x{height})")
        _expect_reachable(page, page.locator('button[data-region="evenkia_2026"]'), f"region evenkia ({width}x{height})")

        for tab in ("forecast", "reroute", "compare", "contract"):
            _expect_reachable(page, page.locator(f'button[data-tab="{tab}"]'), f"tab {tab} ({width}x{height})")

        map_surface = page.locator('[data-map-surface="true"]')
        _expect_reachable(page, map_surface, f"map surface ({width}x{height})")
        assert map_surface.get_attribute("data-region") == "yakutia_2026"
        assert map_surface.get_attribute("data-center")

        _expect_reachable(page, page.locator(".season-scrubber select.scrubber-select"), f"season select ({width}x{height})")
        steps = page.locator(".season-scrubber .scrubber-step")
        assert steps.count() >= 2, f"Expected seasonal scrubber steps at {width}x{height}"
        _expect_reachable(page, steps.first, f"first scrubber step ({width}x{height})")
        _expect_reachable(page, steps.last, f"last scrubber step ({width}x{height})")

    app_session.assert_clean()


def test_dual_region_switch_evenkia_sentinel_and_no_fake_storm(app_session: _AppSession):
    """Switch Yakutia -> Evenkia: map center updates, Sentinel-2 card + interactive wipe slider work, NO fake storm."""
    app_session.reset_errors()
    page = app_session.page
    page.set_viewport_size({"width": 1920, "height": 1080})
    _select_region(page, "yakutia_2026")
    page.locator('button[data-tab="forecast"]').click()

    map_surface = page.locator('[data-map-surface="true"]')
    map_surface.wait_for(state="visible", timeout=10000)
    yakutia_center = map_surface.get_attribute("data-center")
    assert yakutia_center, "Missing data-center on [data-map-surface='true'] for Yakutia"

    # Switch to Evenkia and verify map center shifts
    page.locator('button[data-region="evenkia_2026"]').click()
    page.wait_for_function(
        """(prevCenter) => {
            const el = document.querySelector('[data-map-surface="true"]');
            return Boolean(
                el &&
                el.getAttribute('data-region') === 'evenkia_2026' &&
                el.getAttribute('data-center') &&
                el.getAttribute('data-center') !== prevCenter
            );
        }""",
        arg=yakutia_center,
        timeout=10000,
    )

    # Sentinel-2 card renders with loaded image (naturalWidth > 0)
    card = page.locator('[data-testid="sentinel-evenkia-card"]')
    card.wait_for(state="visible", timeout=10000)
    card.scroll_into_view_if_needed()

    img_loaded = page.wait_for_function(
        """() => {
            const imgs = Array.from(document.querySelectorAll('[data-testid="sentinel-evenkia-card"] img'));
            return imgs.some((img) => img.complete && img.naturalWidth > 0);
        }""",
        timeout=10000,
    )
    assert img_loaded.json_value() is True

    # Interactive Sentinel wipe slider responds to ArrowRight
    slider = card.locator('[role="slider"]').first
    slider.wait_for(state="visible", timeout=8000)
    val_before = float(slider.get_attribute("aria-valuenow") or "0")
    slider.focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    val_after = float(slider.get_attribute("aria-valuenow") or "0")
    assert val_after > val_before, (
        f"Sentinel wipe slider aria-valuenow did not increase on ArrowRight: {val_before} -> {val_after}"
    )

    # Evenkia Forecast view must NOT falsely claim 'Штормовая блокировка'
    dock_text = page.locator(".panel-dock").inner_text()
    assert "Штормовая блокировка" not in dock_text, (
        "Evenkia Forecast panel falsely displays 'Штормовая блокировка' despite storm_date=null"
    )
    app_session.assert_clean()


def _wait_settled_reroute_kpi(page: Page, prev_text: str) -> str:
    """Wait until skeleton is gone and settled non-empty KPI text differs from prev_text."""
    page.wait_for_function(
        """(prev) => {
            if (document.querySelector('.panel-skeleton')) return false;
            const el = document.querySelector('.dock-scroll .kpi-grid');
            if (!el) return false;
            const txt = (el.innerText || '').trim();
            return txt.length > 20 && txt.includes('млн') && txt !== prev;
        }""",
        arg=prev_text,
        timeout=10000,
    )
    return page.locator(".dock-scroll .kpi-grid").first.inner_text().strip()


def test_milp_reroute_decision_proof_and_hitl(app_session: _AppSession):
    """411-FZ tab: HiGHS MILP DecisionProofPanel, settled live recalc, HITL reset & dynamic DispatchPassport saving."""
    app_session.reset_errors()
    page = app_session.page
    page.set_viewport_size({"width": 1920, "height": 1080})
    _select_region(page, "yakutia_2026")
    page.locator('button[data-tab="reroute"]').click()
    page.wait_for_selector('[data-testid="decision-journal-card"]', timeout=10000)
    page.wait_for_function(
        "() => !document.querySelector('.panel-skeleton') && Boolean(document.querySelector('.dock-scroll .kpi-grid')?.innerText.includes('млн'))",
        timeout=10000,
    )

    # Fetch live default Yakutia MILP plan to verify UI renders exact API figures
    live_rr = page.request.post(
        f"{app_session.url}/api/regions/yakutia_2026/reroute",
        data={
            "water_drop_cm": 0,
            "early_warning_days": 14,
            "storm_disruption": True,
            "allow_lighterage": True,
            "allow_winter_road": True,
            "scenario": "baseline",
        },
    )
    assert live_rr.status == 200
    live_timely = float(live_rr.json()["summary"]["cat1_timely_pre_freeze_pct"])
    timely_dot = f"{live_timely:.1f}"
    timely_comma = timely_dot.replace(".", ",")

    dock_text = page.locator(".panel-dock").inner_text()
    assert "HiGHS" in dock_text or "MILP" in dock_text, "Missing HiGHS MILP badge in DecisionProofPanel"
    assert "₽/см" in dock_text, "Missing shadow prices (₽/см) in DecisionProofPanel"
    assert "0 посадок на мель" in dock_text or "0 посадок" in dock_text, (
        "Missing '0 посадок на мель' solver integrity readout"
    )
    assert timely_dot in dock_text or timely_comma in dock_text, (
        f"Missing Yakutia cat1_timely_pre_freeze_pct ({timely_dot}%) in 411-ФЗ tab"
    )
    assert any(kw in dock_text for kw in ("Почему", "Отклон", "не дешевле", "заблок")), (
        "Missing rejected cheaper measures section in DecisionProofPanel"
    )

    # 1. Human-in-the-Loop disposition button ('Принято') marks active at wd=0
    hitl_accept = page.locator(
        '[data-testid="decision-journal-card"] button.hitl-btn',
        has_text="Принято",
    ).first
    hitl_accept.scroll_into_view_if_needed()
    hitl_accept.wait_for(state="visible", timeout=8000)
    if hitl_accept.get_attribute("aria-pressed") != "true":
        hitl_accept.click()
        page.wait_for_function(
            "() => document.querySelector('[data-testid=\"decision-journal-card\"] button.hitl-btn.accept')?.getAttribute('aria-pressed') === 'true'",
            timeout=5000,
        )
    assert hitl_accept.get_attribute("aria-pressed") == "true"

    kpi_before = page.locator(".dock-scroll .kpi-grid").first.inner_text().strip()

    # 2. Move water_drop_cm slider -> await real /reroute 200 + detached skeleton + settled non-empty KPIs
    wd_slider = page.locator('.sim-field input[type="range"]').first
    wd_slider.scroll_into_view_if_needed()
    with page.expect_response(
        lambda r: "/api/regions/yakutia_2026/reroute" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        wd_slider.fill("35")
    kpi_after_wd = _wait_settled_reroute_kpi(page, kpi_before)
    assert kpi_after_wd != kpi_before, "KPI summary did not recalculate after moving water_drop_cm slider"

    # Verify HITL approval resets to PENDING when underlying action tonnage/cost changes at wd=35
    hitl_accept_after = page.locator(
        '[data-testid="decision-journal-card"] button.hitl-btn.accept'
    ).first
    hitl_accept_after.scroll_into_view_if_needed()
    assert hitl_accept_after.get_attribute("aria-pressed") == "false", (
        "HITL disposition stayed ACCEPTED after water_drop_cm=35 changed action parameters!"
    )

    # 3. Verify DispatchPassport reflects live wd=35 saving drop against status_quo_2026 in [data-testid="passport-live-saving"]
    page.locator('button[data-tab="contract"]').click()
    saving_wd35_el = page.locator('[data-testid="passport-live-saving"]').first
    saving_wd35_el.wait_for(state="visible", timeout=10000)
    saving_wd35_text = saving_wd35_el.inner_text().strip()
    m_wd35 = re.search(r"([+−-])\s*(\d+(?:[.,]\d+)?)", saving_wd35_text.replace("\u00a0", " "))
    assert m_wd35, f"Expected numeric live saving in [data-testid='passport-live-saving'] at wd=35, got {saving_wd35_text!r}"
    saving_wd35_val = float(m_wd35.group(2).replace(",", ".")) * (-1.0 if m_wd35.group(1) in {"-", "−"} else 1.0)
    assert saving_wd35_val == pytest.approx(21.4, abs=1.0), (
        f"Expected status-quo live saving ~+21.4 mln RUB at wd=35, got {saving_wd35_text!r} ({saving_wd35_val})"
    )

    # Return to 411-ФЗ tab, toggle lighterage off -> await real /reroute 200 + settled KPIs
    page.locator('button[data-tab="reroute"]').click()
    page.wait_for_selector(".dock-scroll .kpi-grid", timeout=10000)
    lgt_btn = page.locator("button.toggle-chip", has_text="Лихтеровка").first
    with page.expect_response(
        lambda r: "/api/regions/yakutia_2026/reroute" in r.url and r.request.method == "POST" and r.status == 200,
        timeout=10000,
    ):
        lgt_btn.click()
    kpi_after_lgt = _wait_settled_reroute_kpi(page, kpi_after_wd)
    assert kpi_after_lgt != kpi_after_wd, "KPI summary did not recalculate after toggling lighterage"

    # Restore default controls (allow_lighterage=True, water_drop_cm=0; may hit TanStack 15s cache)
    lgt_btn.click()
    wd_slider.fill("0")
    _wait_settled_reroute_kpi(page, kpi_after_lgt)

    page.locator('button[data-tab="contract"]').click()
    saving_wd0_el = page.locator('[data-testid="passport-live-saving"]').first
    saving_wd0_el.wait_for(state="visible", timeout=10000)
    saving_wd0_text = saving_wd0_el.inner_text().strip()
    assert saving_wd35_text != saving_wd0_text, (
        f"DispatchPassport [data-testid='passport-live-saving'] did not update between wd=35 and wd=0: {saving_wd35_text!r}"
    )
    m_wd0 = re.search(r"([+−-])\s*(\d+(?:[.,]\d+)?)", saving_wd0_text.replace("\u00a0", " "))
    assert m_wd0, f"Expected numeric live saving in [data-testid='passport-live-saving'] at wd=0, got {saving_wd0_text!r}"
    saving_wd0_val = float(m_wd0.group(2).replace(",", ".")) * (-1.0 if m_wd0.group(1) in {"-", "−"} else 1.0)
    assert saving_wd35_val < saving_wd0_val, (
        f"Expected live saving to drop at wd=35 vs wd=0, got {saving_wd35_val} vs {saving_wd0_val}"
    )
    assert re.search(r"\+\s*\d", saving_wd0_text), (
        f"Expected positive live saving in [data-testid='passport-live-saving'] at wd=0, got {saving_wd0_text!r}"
    )

    app_session.assert_clean()


def test_compare_2026_sensitivity_and_contract_fail_closed(app_session: _AppSession):
    """2026 tab (Evenkia 57 flights + MILP robustness + sensitivity) and Contract tab (CSV BOM + fail-closed + Passport)."""
    app_session.reset_errors()
    page = app_session.page
    page.set_viewport_size({"width": 1920, "height": 1080})

    _select_region(page, "evenkia_2026")
    page.locator('button[data-tab="compare"]').click()
    page.wait_for_selector("table.data-table", timeout=10000)
    page.wait_for_function(
        "() => (document.querySelector('.dock-scroll')?.innerText || '').includes('57')",
        timeout=10000,
    )

    compare_text = page.locator(".dock-scroll").inner_text()
    assert "57" in compare_text, "Evenkia 2026 tab missing FACT_2026 57 emergency flights"
    assert any(kw in compare_text for kw in ("±20%", "ROBUST", "Устойчив", "устойчив", "MILP")), (
        "2026 tab missing MILP robustness section"
    )

    # Sensitivity matrix rendered when sensitivity API is live
    sens_resp = page.request.get(f"{app_session.url}/api/regions/evenkia_2026/sensitivity")
    if sens_resp.status == 200:
        page.wait_for_function(
            """() => {
                const txt = document.querySelector('.dock-scroll')?.innerText || '';
                return txt.includes('Чувствительность') || txt.includes('Матрица') || txt.includes('28 сут');
            }""",
            timeout=8000,
        )

    # Open Contract tab
    page.locator('button[data-tab="contract"]').click()
    page.wait_for_selector("textarea.code-editor", timeout=10000)

    # Verify CSV export via API: UTF-8 BOM + canonical headers + valid Cyrillic rows
    csv_resp = page.request.get(f"{app_session.url}/api/regions/evenkia_2026/export-csv")
    assert csv_resp.status == 200
    raw_bytes = csv_resp.body()
    assert raw_bytes.startswith(b"\xef\xbb\xbf"), "CSV export missing UTF-8 BOM"
    decoded = raw_bytes.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(decoded), delimiter=";"))
    assert rows[0] == CSV_EXPORT_COLUMNS, f"CSV header mismatch: {rows[0]}"
    assert len(rows) >= 2, "CSV export contains no data rows"
    assert CYRILLIC_RE.search(decoded), "CSV export missing readable Cyrillic content"
    for row in rows[1:]:
        assert len(row) == len(CSV_EXPORT_COLUMNS)
        assert float(row[CSV_EXPORT_COLUMNS.index("tons")]) > 0

    # Click 'Тест нарушения' -> verify fail-closed violation badge appears
    page.locator("button", has_text="Тест нарушения").click()
    violation_badge = page.locator(".dock-scroll .badge-CRITICAL", has_text="Нарушения")
    violation_badge.wait_for(state="visible", timeout=8000)
    assert page.locator(".dock-scroll .check-item.fail").count() >= 1

    # Verify Dispatch Passport preview / print button exists
    passport_btn = page.locator(".dock-scroll button", has_text=re.compile(r"Паспорт|Печать", re.IGNORECASE))
    assert passport_btn.count() >= 1, "Dispatch Passport print button not found on Contract tab"
    passport_btn.first.scroll_into_view_if_needed()
    assert passport_btn.first.is_visible()

    app_session.assert_clean()


def test_ctrl_k_palette_theme_and_reduced_motion(app_session: _AppSession):
    """Ctrl+K quick-jump palette open/close, Light <-> Dark theme toggle, and prefers-reduced-motion with 0 errors."""
    app_session.reset_errors()
    page = app_session.page
    page.set_viewport_size({"width": 1440, "height": 900})
    page.emulate_media(reduced_motion="reduce")
    try:
        # Ensure focus is not inside a textarea so Ctrl+K works reliably
        page.locator(".dock-header").click()

        # Ctrl+K opens quick-jump dialog, Escape closes it
        page.keyboard.press("Control+k")
        dialog = page.locator('[role="dialog"]').first
        dialog.wait_for(state="visible", timeout=5000)
        page.keyboard.press("Escape")
        dialog.wait_for(state="hidden", timeout=5000)

        # Light <-> Dark theme toggle
        theme_before = page.evaluate("() => document.documentElement.getAttribute('data-theme') || 'light'")
        theme_btn = page.locator('button[title="Сменить тему"]').first
        theme_btn.click()
        expected_mid = "dark" if theme_before == "light" else "light"
        page.wait_for_function(
            "(exp) => document.documentElement.getAttribute('data-theme') === exp",
            arg=expected_mid,
            timeout=5000,
        )
        theme_btn.click()
        page.wait_for_function(
            "(exp) => (document.documentElement.getAttribute('data-theme') || 'light') === exp",
            arg=theme_before,
            timeout=5000,
        )

        app_session.assert_clean()
    finally:
        page.emulate_media(reduced_motion="no-preference")
