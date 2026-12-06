from __future__ import annotations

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
from typing import Any, Iterator

import pytest

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.skip(
    reason="HUD v7 contract (.panel-dock inspector, Ctrl+K palette, drop-in, season scrubber) was replaced by the Geo center + Ops HQ v8; the new contract is covered by tests/test_e2e_ops_hq.py"
)
from playwright.sync_api import Browser, BrowserContext, Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent

VIEWPORT_SPECS: dict[str, dict[str, Any]] = {
    "desktop_1440x900": {
        "width": 1440,
        "height": 900,
        "is_mobile": False,
        "has_touch": False,
        "device_scale_factor": 1,
    },
    "mobile_390x844": {
        "width": 390,
        "height": 844,
        "is_mobile": True,
        "has_touch": True,
        "device_scale_factor": 2,
    },
}

NAV_TABS: tuple[str, ...] = ("forecast", "reroute", "stress", "compare", "contract")
BUILTIN_REGIONS: tuple[str, ...] = ("yakutia_2026", "evenkia_2026")
TAB_PRIMARY_SELECTORS: dict[str, tuple[str, ...]] = {
    "forecast": (
        ".kpi-grid",
        '[data-testid="walkforward-strip"]',
        '[data-testid="draft-cross-section"]',
        '[data-testid="hydrograph-card"]',
    ),
    "reroute": (
        ".kpi-grid",
        '[data-testid="decision-proof-panel"]',
        '[data-testid="decision-journal-card"]',
    ),
    "stress": (
        '[data-testid="stress-test-panel"]',
        '[data-testid="stress-kpi-grid"]',
        '[data-testid="stress-draft-section"]',
    ),
    "compare": (
        "table.data-table",
        '[data-testid="milp-robustness-card"]',
    ),
    "contract": (
        '[data-testid="dispatch-passport"]',
        "textarea.code-editor",
        "table.roadmap-table",
    ),
}


def _is_allowed_offline_url(req_url: str, allowed_port: int | None) -> bool:
    parsed = urllib.parse.urlparse(req_url)
    if parsed.scheme in {"data", "blob", "about"}:
        return True
    if parsed.scheme in {"http", "https"} and parsed.hostname in {"127.0.0.1", "localhost"}:
        if allowed_port is None or parsed.port == allowed_port:
            return True
    return False


@dataclass
class _VisualAuditSession:
    viewport_name: str
    width: int
    height: int
    is_mobile: bool
    url: str
    allowed_port: int | None
    context: BrowserContext
    page: Page
    observed_urls: list[str]
    external_requests: list[str]
    failed_requests: list[str]
    bad_responses: list[str]
    console_errors: list[str]
    page_errors: list[str]

    def reset_errors(self) -> None:
        self.external_requests.clear()
        self.failed_requests.clear()
        self.bad_responses.clear()
        self.console_errors.clear()
        self.page_errors.clear()

    def assert_clean(self, label: str = "") -> None:
        prefix = f"[{self.viewport_name}{':' + label if label else ''}] "
        disallowed_observed = [
            u for u in self.observed_urls if not _is_allowed_offline_url(u, self.allowed_port)
        ]
        assert self.external_requests == [], (
            f"{prefix}External CDN/internet requests blocked: {self.external_requests}"
        )
        assert disallowed_observed == [], (
            f"{prefix}Non-local network requests observed: {disallowed_observed}"
        )
        assert self.failed_requests == [], f"{prefix}Failed network requests: {self.failed_requests}"
        assert self.bad_responses == [], f"{prefix}HTTP >=400 responses: {self.bad_responses}"
        assert self.console_errors == [], f"{prefix}Browser console.error: {self.console_errors}"
        assert self.page_errors == [], f"{prefix}Uncaught pageerror: {self.page_errors}"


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
def visual_server_url() -> Iterator[str]:
    """Start live offline-mode uvicorn backend.main:app on an ephemeral port with guaranteed teardown."""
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
            if _health_ready(url):
                break
            if proc.poll() is not None:
                raise RuntimeError(f"uvicorn exited prematurely with code {proc.returncode}")
            time.sleep(0.12)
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
def visual_browser() -> Iterator[Browser]:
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


def _create_audit_session(
    browser: Browser,
    base_url: str,
    viewport_name: str,
) -> _VisualAuditSession:
    spec = VIEWPORT_SPECS[viewport_name]
    context = browser.new_context(
        viewport={"width": spec["width"], "height": spec["height"]},
        device_scale_factor=spec["device_scale_factor"],
        is_mobile=spec["is_mobile"],
        has_touch=spec["has_touch"],
    )
    observed_urls: list[str] = []
    external_requests: list[str] = []
    failed_requests: list[str] = []
    bad_responses: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []

    parsed_base = urllib.parse.urlparse(base_url)
    allowed_port = parsed_base.port

    def _route_guard(route: Any) -> None:
        req_url = route.request.url
        observed_urls.append(req_url)
        if _is_allowed_offline_url(req_url, allowed_port):
            route.continue_()
            return
        external_requests.append(req_url)
        route.abort("blockedbyclient")

    context.route("**/*", _route_guard)
    page = context.new_page()

    def _on_request_failed(req: Any) -> None:
        if req.url.rstrip("/").endswith("/favicon.ico"):
            return
        reason = req.failure or "unknown"
        failed_requests.append(f"{req.method} {req.url} ({reason})")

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

    page.on("requestfailed", _on_request_failed)
    page.on("response", _on_response)
    page.on("console", _on_console)
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))

    page.goto(base_url, wait_until="domcontentloaded", timeout=25000)
    page.wait_for_selector(".panel-dock", timeout=15000)
    # The tactical HUD starts with the inspector collapsed to its KPI pill on the "Окна" tab;
    # the analytical suites start from the open inspector on the forecast tab.
    page.locator(".dock-launcher").click()
    page.locator('button[data-tab="forecast"]').click()
    page.wait_for_selector(".kpi-grid", timeout=15000)
    page.wait_for_selector('[data-map-surface="true"]', timeout=15000)
    _wait_settled(page)

    return _VisualAuditSession(
        viewport_name=viewport_name,
        width=spec["width"],
        height=spec["height"],
        is_mobile=spec["is_mobile"],
        url=base_url,
        allowed_port=allowed_port,
        context=context,
        page=page,
        observed_urls=observed_urls,
        external_requests=external_requests,
        failed_requests=failed_requests,
        bad_responses=bad_responses,
        console_errors=console_errors,
        page_errors=page_errors,
    )


@pytest.fixture(scope="module")
def desktop_session(visual_browser: Browser, visual_server_url: str) -> Iterator[_VisualAuditSession]:
    session = _create_audit_session(visual_browser, visual_server_url, "desktop_1440x900")
    try:
        yield session
    finally:
        session.context.close()


@pytest.fixture(scope="module")
def mobile_session(visual_browser: Browser, visual_server_url: str) -> Iterator[_VisualAuditSession]:
    session = _create_audit_session(visual_browser, visual_server_url, "mobile_390x844")
    try:
        yield session
    finally:
        session.context.close()


@pytest.fixture(params=["desktop_1440x900", "mobile_390x844"])
def audit_session(
    request: pytest.FixtureRequest,
    desktop_session: _VisualAuditSession,
    mobile_session: _VisualAuditSession,
) -> _VisualAuditSession:
    if request.param == "desktop_1440x900":
        return desktop_session
    return mobile_session


def _wait_two_frames(page: Page) -> None:
    page.evaluate("() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")


def _wait_settled(page: Page, timeout: int = 12000) -> None:
    page.wait_for_function("() => !document.querySelector('.panel-skeleton')", timeout=timeout)
    _wait_two_frames(page)


def _ensure_dock_open(page: Page) -> None:
    if page.locator(".shell.dock-collapsed").count() > 0:
        page.locator(".dock-launcher").click()
        page.wait_for_function(
            "() => !document.querySelector('.shell')?.classList.contains('dock-collapsed')",
            timeout=5000,
        )


def _select_region(page: Page, region_id: str) -> None:
    surface = page.locator('[data-map-surface="true"]')
    if surface.get_attribute("data-region") != region_id:
        btn = page.locator(f'button[data-region="{region_id}"]')
        btn.scroll_into_view_if_needed()
        btn.click()
        page.wait_for_function(
            "(rid) => document.querySelector('[data-map-surface=\"true\"]')?.getAttribute('data-region') === rid",
            arg=region_id,
            timeout=10000,
        )
    _wait_settled(page)


def _select_tab(page: Page, tab_id: str) -> None:
    btn = page.locator(f'button[data-tab="{tab_id}"]')
    if btn.get_attribute("aria-selected") != "true":
        btn.scroll_into_view_if_needed()
        btn.click()
        page.wait_for_function(
            "(tid) => document.querySelector(`button[data-tab=\"${tid}\"]`)?.getAttribute('aria-selected') === 'true'",
            arg=tab_id,
            timeout=8000,
        )
    _wait_settled(page)


def _assert_no_horizontal_overflow(page: Page, label: str, *, check_dock: bool = True) -> None:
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
                docScrollW: document.documentElement.scrollWidth,
                bodyScrollW: document.body ? document.body.scrollWidth : 0,
                innerW: window.innerWidth,
                dockScrollW: dock ? dock.scrollWidth : 0,
                dockClientW: dock ? dock.clientWidth : 0,
                clippedCards,
            };
        }"""
    )
    assert dims["docScrollW"] <= dims["innerW"] + 2, (
        f"[{label}] Document horizontal overflow: scrollWidth={dims['docScrollW']} > innerWidth={dims['innerW']}"
    )
    assert dims["bodyScrollW"] <= dims["innerW"] + 2, (
        f"[{label}] Body horizontal overflow: body.scrollWidth={dims['bodyScrollW']} > innerWidth={dims['innerW']}"
    )
    if check_dock and dims["dockClientW"] > 0:
        assert dims["dockScrollW"] <= dims["dockClientW"] + 2, (
            f"[{label}] Dock horizontal overflow: dock.scrollWidth={dims['dockScrollW']} > "
            f"dock.clientWidth={dims['dockClientW']}"
        )
        assert dims["clippedCards"] == [], f"[{label}] Clipped dock cards detected: {dims['clippedCards']}"


def _assert_tabular_nums_on_kpis(page: Page, label: str, selector: str = ".kpi-value") -> None:
    report = page.evaluate(
        """(sel) => {
            const els = Array.from(document.querySelectorAll(sel));
            const out = [];
            for (const el of els) {
                const rect = el.getBoundingClientRect();
                const cs = getComputedStyle(el);
                if (rect.width <= 0 || rect.height <= 0 || cs.display === 'none' || cs.visibility === 'hidden') {
                    continue;
                }
                const text = (el.innerText || '').trim();
                const hasDigit = /\\d/.test(text);
                let fvn = (cs.fontVariantNumeric || '').toLowerCase();
                if (!fvn.includes('tabular-nums') && hasDigit) {
                    const numChild = Array.from(el.querySelectorAll('*')).find((child) => {
                        const ct = (child.textContent || '').trim();
                        if (!/\\d/.test(ct)) return false;
                        return (getComputedStyle(child).fontVariantNumeric || '').toLowerCase().includes('tabular-nums');
                    });
                    if (numChild) {
                        fvn = (getComputedStyle(numChild).fontVariantNumeric || '').toLowerCase();
                    }
                }
                out.push({ text, hasDigit, fvn });
            }
            return out;
        }""",
        selector,
    )
    numeric_items = [item for item in report if item["hasDigit"]]
    assert len(numeric_items) >= 1, f"[{label}] Expected >=1 visible numeric KPI matching {selector!r}, got {report}"
    missing_tabular = [item for item in numeric_items if "tabular-nums" not in item["fvn"]]
    assert missing_tabular == [], (
        f"[{label}] KPI metric elements missing font-variant-numeric: tabular-nums: {missing_tabular}"
    )


def _assert_all_images_loaded(page: Page, container_selector: str, label: str) -> None:
    broken = page.evaluate(
        """async (sel) => {
            const root = document.querySelector(sel);
            if (!root) return ['<missing container>'];
            const imgs = Array.from(root.querySelectorAll('img'));
            if (imgs.length === 0) return ['<no img elements>'];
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
        }""",
        container_selector,
    )
    assert broken == [], f"[{label}] Broken/missing images in {container_selector}: {broken}"


def _assert_box_within_viewport_x(
    locator: Locator,
    viewport_width: int,
    label: str,
    *,
    min_width: float = 16.0,
    min_height: float = 16.0,
) -> dict[str, float]:
    locator.wait_for(state="visible", timeout=8000)
    box = locator.bounding_box()
    assert box is not None, f"[{label}] Missing bounding box"
    assert box["width"] >= min_width and box["height"] >= min_height, (
        f"[{label}] Control collapsed or too small: {box}"
    )
    assert box["x"] >= -1.0, f"[{label}] Clipped beyond left viewport edge: {box}"
    assert box["x"] + box["width"] <= viewport_width + 2.0, (
        f"[{label}] Clipped beyond right viewport edge ({viewport_width}px): {box}"
    )
    return box


def _perform_touch_drag(
    page: Page,
    start_x: float,
    end_x: float,
    y: float,
    steps: int = 8,
) -> None:
    """Dispatch real browser touch events via CDP so touch PointerEvents & touch-action are verified end-to-end."""
    cdp = page.context.new_cdp_session(page)
    try:
        cdp.send(
            "Input.dispatchTouchEvent",
            {
                "type": "touchStart",
                "touchPoints": [{"x": round(start_x), "y": round(y), "id": 1}],
            },
        )
        for step in range(1, steps + 1):
            cur_x = start_x + (end_x - start_x) * (step / steps)
            cdp.send(
                "Input.dispatchTouchEvent",
                {
                    "type": "touchMove",
                    "touchPoints": [{"x": round(cur_x), "y": round(y), "id": 1}],
                },
            )
            time.sleep(0.015)
        cdp.send(
            "Input.dispatchTouchEvent",
            {
                "type": "touchEnd",
                "touchPoints": [],
            },
        )
    finally:
        cdp.detach()


# ---------------------------------------------------------------------------
# 1. Offline Purity, Zero Overflow, Navigation Tabs, Region Switch, Modals & KPIs
# ---------------------------------------------------------------------------


def test_offline_purity_tabs_regions_modals_overflow_and_kpis(
    audit_session: _VisualAuditSession,
) -> None:
    """Both 1440x900 & 390x844: 0 console/page/network/external errors, 0 overflow, all tabs/regions/modals & tabular KPIs."""
    page = audit_session.page
    _ensure_dock_open(page)

    # Verify initial load zero horizontal overflow & local webfont readiness
    _assert_no_horizontal_overflow(page, f"{audit_session.viewport_name}:initial_load")
    fonts_status = page.evaluate(
        "async () => { if (!document.fonts) return 'unsupported'; await document.fonts.ready; return document.fonts.status; }"
    )
    assert fonts_status == "loaded", f"Expected local fonts loaded, got {fonts_status!r}"

    # Walk both built-in regions and all 5 navigation tabs
    for rid in BUILTIN_REGIONS:
        _select_region(page, rid)
        _assert_no_horizontal_overflow(page, f"{audit_session.viewport_name}:{rid}:after_region_switch")

        for tab_id in NAV_TABS:
            _select_tab(page, tab_id)
            label = f"{audit_session.viewport_name}:{rid}:{tab_id}"

            # Verify every primary content block of the tab is visible and non-empty
            for sel in TAB_PRIMARY_SELECTORS[tab_id]:
                el = page.locator(sel).first
                el.wait_for(state="visible", timeout=10000)
                box = el.bounding_box()
                assert box is not None and box["width"] > 20 and box["height"] > 10, (
                    f"[{label}] Primary content {sel!r} collapsed: {box}"
                )

            dock_text = page.locator(".dock-scroll").inner_text().strip()
            assert len(dock_text) > 40, f"[{label}] Tab rendered unexpectedly sparse/empty content"
            # Contract validator check descriptions explicitly mention the "NaN/Infinity" rule name,
            # so inspect rendered executive content cards directly on the contract tab.
            if tab_id == "contract":
                sanity_text = (
                    page.locator('[data-testid="dispatch-passport"] .passport-preview-card').inner_text()
                    + "\n"
                    + page.locator("table.roadmap-table").inner_text()
                )
            else:
                sanity_text = dock_text
            for bad_tok in ("NaN", "undefined", "Infinity"):
                assert bad_tok not in sanity_text, f"[{label}] Found {bad_tok!r} in rendered content"

            # Verify zero horizontal overflow on every tab
            _assert_no_horizontal_overflow(page, label)

            # Verify KPI numbers render visibly with tabular-nums on KPI-bearing tabs
            if tab_id in ("forecast", "reroute", "stress"):
                kpi_sel = '[data-testid="stress-kpi-grid"] .kpi-value' if tab_id == "stress" else ".kpi-value"
                _assert_tabular_nums_on_kpis(page, label, selector=kpi_sel)

    # Verify key modals open cleanly, stay within viewport width, and cause zero horizontal overflow
    _select_region(page, "yakutia_2026")
    _select_tab(page, "forecast")

    dropin_btn = page.locator('[data-testid="open-dropin-region-btn"]')
    dropin_btn.scroll_into_view_if_needed()
    dropin_btn.click()
    dropin_modal = page.locator('[data-testid="dropin-region-modal"]')
    dropin_modal.wait_for(state="visible", timeout=5000)
    _wait_two_frames(page)
    _assert_no_horizontal_overflow(page, f"{audit_session.viewport_name}:dropin_modal", check_dock=False)
    _assert_box_within_viewport_x(
        dropin_modal.locator(".dropin-modal"),
        audit_session.width,
        f"{audit_session.viewport_name}:dropin_modal_card",
        min_width=240.0,
        min_height=180.0,
    )
    page.keyboard.press("Escape")
    dropin_modal.wait_for(state="hidden", timeout=5000)

    quickjump_trigger = page.locator("button.quickjump-trigger").first
    if quickjump_trigger.is_visible():
        quickjump_trigger.click()
        qj_dialog = page.locator('[data-testid="quickjump-dialog"]')
        qj_dialog.wait_for(state="visible", timeout=5000)
        _wait_two_frames(page)
        _assert_no_horizontal_overflow(page, f"{audit_session.viewport_name}:quickjump_modal", check_dock=False)
        _assert_box_within_viewport_x(
            qj_dialog,
            audit_session.width,
            f"{audit_session.viewport_name}:quickjump_dialog",
            min_width=240.0,
            min_height=100.0,
        )
        page.keyboard.press("Escape")
        qj_dialog.wait_for(state="hidden", timeout=5000)

    audit_session.assert_clean("tabs_regions_modals_kpis")


# ---------------------------------------------------------------------------
# 2. SentinelCompareSlider: SAR + Optical Evidence & Desktop/Touch Interaction
# ---------------------------------------------------------------------------


def test_sentinel_compare_slider_sar_optical_and_interaction(
    audit_session: _VisualAuditSession,
) -> None:
    """Verify SentinelCompareSlider renders Sentinel-1 SAR & Sentinel-2 optical evidence and drags cleanly on both viewports."""
    audit_session.reset_errors()
    page = audit_session.page
    _ensure_dock_open(page)
    _select_region(page, "evenkia_2026")
    _select_tab(page, "forecast")

    card = page.locator('[data-testid="sentinel-evenkia-card"]')
    card.wait_for(state="visible", timeout=10000)
    card.scroll_into_view_if_needed()
    _wait_two_frames(page)

    _assert_all_images_loaded(
        page,
        '[data-testid="sentinel-evenkia-card"]',
        f"{audit_session.viewport_name}:sentinel_initial",
    )

    # Verify Sentinel-2 optical & Sentinel-1 SAR evidence metadata and metrics
    card_text = card.inner_text()
    assert "Sentinel-2" in card_text, f"Missing Sentinel-2 optical metadata in SentinelCompareSlider: {card_text!r}"
    assert re.search(r"Sentinel-1|\bSAR\b", card_text, re.IGNORECASE), (
        f"Missing Sentinel-1 SAR radar metadata in SentinelCompareSlider: {card_text!r}"
    )
    assert re.search(r"\d+\s*м", card_text), "Missing river width measurement (meters) in SentinelCompareSlider"
    assert "%" in card_text, "Missing relative delta percentage in SentinelCompareSlider"
    assert re.search(r"FACT_2026|FACT_SENTINEL2_STAC", card_text), (
        "Missing FACT_2026 / FACT_SENTINEL2_STAC provenance badge in SentinelCompareSlider"
    )
    _assert_tabular_nums_on_kpis(
        page,
        f"{audit_session.viewport_name}:sentinel_metrics",
        selector='[data-testid="sentinel-evenkia-card"] .sentinel-delta-val',
    )

    # Ensure wipe stage is active and sized cleanly inside viewport
    wipe_tab = card.locator('[role="tablist"] button[role="tab"]', has_text="Шторка").first
    if wipe_tab.get_attribute("aria-selected") != "true":
        wipe_tab.click()
    slider = card.locator('[role="slider"]').first
    slider.scroll_into_view_if_needed()
    box = _assert_box_within_viewport_x(
        slider,
        audit_session.width,
        f"{audit_session.viewport_name}:sentinel_slider",
        min_width=180.0,
        min_height=90.0,
    )

    # Verify touch-action prevents browser scroll hijack during drag
    touch_action = slider.evaluate("el => getComputedStyle(el).touchAction")
    assert touch_action in {"none", "pan-y"}, (
        f"[{audit_session.viewport_name}] Expected touch-action 'none' or 'pan-y' on slider, got {touch_action!r}"
    )

    mid_y = box["y"] + box["height"] * 0.5
    start_x = box["x"] + box["width"] * 0.52
    left_x = box["x"] + box["width"] * 0.22
    right_x = box["x"] + box["width"] * 0.78

    if audit_session.is_mobile:
        # Mobile QR-code touch drag verification via real Chromium CDP touch events
        _perform_touch_drag(page, start_x, left_x, mid_y, steps=8)
        _wait_two_frames(page)
        val_left = int(slider.get_attribute("aria-valuenow") or "0")
        assert 12 <= val_left <= 34, (
            f"[mobile_390x844] Touch drag left did not move Sentinel slider as expected: {val_left}"
        )

        _perform_touch_drag(page, left_x, right_x, mid_y, steps=10)
        _wait_two_frames(page)
        val_right = int(slider.get_attribute("aria-valuenow") or "0")
        assert 66 <= val_right <= 88, (
            f"[mobile_390x844] Touch drag right did not move Sentinel slider as expected: {val_right}"
        )
    else:
        # Desktop mouse drag + keyboard interaction verification
        page.mouse.move(start_x, mid_y)
        page.mouse.down()
        page.mouse.move(left_x, mid_y, steps=8)
        val_left = int(slider.get_attribute("aria-valuenow") or "0")
        assert 14 <= val_left <= 30, f"[desktop_1440x900] Mouse drag left failed: {val_left}"

        page.mouse.move(right_x, mid_y, steps=10)
        page.mouse.up()
        val_right = int(slider.get_attribute("aria-valuenow") or "0")
        assert 70 <= val_right <= 86, f"[desktop_1440x900] Mouse drag right failed: {val_right}"

        slider.focus()
        page.keyboard.press("ArrowLeft")
        after_left = int(slider.get_attribute("aria-valuenow") or "0")
        assert after_left < val_right, f"ArrowLeft did not decrease slider: {val_right} -> {after_left}"

        page.keyboard.press("ArrowRight")
        after_right = int(slider.get_attribute("aria-valuenow") or "0")
        assert after_right > after_left, f"ArrowRight did not increase slider: {after_left} -> {after_right}"

        page.keyboard.press("Home")
        assert int(slider.get_attribute("aria-valuenow") or "0") == 5
        page.keyboard.press("End")
        assert int(slider.get_attribute("aria-valuenow") or "0") == 95

    # Verify MNDWI shoals & 3-panel tabs render cleanly without errors or horizontal overflow
    shoals_tab = card.locator('[role="tablist"] button[role="tab"]', has_text="Отмели MNDWI").first
    shoals_tab.click()
    _wait_two_frames(page)
    _assert_all_images_loaded(
        page,
        '[data-testid="sentinel-evenkia-card"]',
        f"{audit_session.viewport_name}:sentinel_shoals",
    )
    _assert_no_horizontal_overflow(page, f"{audit_session.viewport_name}:sentinel_shoals")

    full_tab = card.locator('[role="tablist"] button[role="tab"]', has_text="3 панели").first
    full_tab.click()
    _wait_two_frames(page)
    _assert_all_images_loaded(
        page,
        '[data-testid="sentinel-evenkia-card"]',
        f"{audit_session.viewport_name}:sentinel_full",
    )
    _assert_no_horizontal_overflow(page, f"{audit_session.viewport_name}:sentinel_full")

    # Restore wipe mode
    wipe_tab.click()
    slider.wait_for(state="visible", timeout=5000)
    _assert_no_horizontal_overflow(page, f"{audit_session.viewport_name}:sentinel_restored")

    audit_session.assert_clean("sentinel_compare_slider")


# ---------------------------------------------------------------------------
# 3. Print-Ready A4 DispatchPassport Layout Integrity
# ---------------------------------------------------------------------------


def test_dispatch_passport_print_a4_layout(audit_session: _VisualAuditSession) -> None:
    """Verify DispatchPassport renders complete content and preserves intact A4 @media print isolation on both viewports."""
    audit_session.reset_errors()
    page = audit_session.page
    _ensure_dock_open(page)
    _select_region(page, "yakutia_2026")
    _select_tab(page, "reroute")
    _select_tab(page, "contract")

    passport = page.locator('[data-testid="dispatch-passport"]')
    passport.wait_for(state="visible", timeout=10000)
    passport.scroll_into_view_if_needed()

    preview_text = passport.locator(".passport-preview-card").inner_text()
    assert "Кошелёк 1" in preview_text and "Кошелёк 2" in preview_text
    assert "fgis_write_back=FALSE" in preview_text
    assert "pdn_152fz=0" in preview_text
    assert "HITL:" in preview_text
    _assert_tabular_nums_on_kpis(
        page,
        f"{audit_session.viewport_name}:passport_preview",
        selector='[data-testid="dispatch-passport"] .passport-wallet-val',
    )

    print_btn = page.locator('[data-testid="print-dispatch-passport-btn"]')
    assert print_btn.is_visible() and print_btn.is_enabled()

    a4_sheet = page.locator("section.dispatch-passport-sheet")
    assert a4_sheet.evaluate("el => getComputedStyle(el).display") == "none", (
        "Printable A4 sheet should stay hidden in screen media"
    )

    try:
        page.evaluate("() => { document.documentElement.dataset.print = 'dispatch-passport'; }")
        page.emulate_media(media="print")
        _wait_two_frames(page)

        assert a4_sheet.evaluate("el => getComputedStyle(el).display") == "block", (
            f"[{audit_session.viewport_name}] A4 DispatchPassport did not activate under print media"
        )
        a4_box = a4_sheet.bounding_box()
        assert a4_box is not None and a4_box["width"] > 200 and a4_box["height"] > 200, (
            f"[{audit_session.viewport_name}] A4 DispatchPassport sheet collapsed in print mode: {a4_box}"
        )

        # Screen-only shell chrome must be hidden in print isolation mode
        for hidden_sel in (".map-stage", ".dock-header", ".passport-preview-card"):
            disp = page.locator(hidden_sel).first.evaluate("el => getComputedStyle(el).display")
            assert disp == "none", (
                f"[{audit_session.viewport_name}] Print isolation leaked {hidden_sel!r} (display={disp!r})"
            )

        a4_text = a4_sheet.inner_text()
        for required_phrase in (
            "ПАСПОРТ ШТАБНОГО РЕШЕНИЯ 411-ФЗ",
            "КОШЕЛЁК 1",
            "КОШЕЛЁК 2",
            "HiGHS MILP",
            "OPTIMAL",
            "Посадок на мель: 0",
            "MandateGuard: PASS",
            "fgis_write_back = FALSE",
            "ПДн 152-ФЗ = 0",
        ):
            assert required_phrase in a4_text, (
                f"[{audit_session.viewport_name}] Missing {required_phrase!r} in printed A4 DispatchPassport"
            )
        for bad_tok in ("NaN", "undefined", "Infinity"):
            assert bad_tok not in a4_text, f"Found {bad_tok!r} in printed A4 DispatchPassport"

        assert a4_sheet.locator(".passport-a4-table tbody tr").count() >= 1
        assert "FACT_2026" in a4_sheet.locator(".passport-a4-footer").inner_text()
    finally:
        page.emulate_media(media="screen")
        page.evaluate("() => { delete document.documentElement.dataset.print; }")
        _wait_two_frames(page)

    assert a4_sheet.evaluate("el => getComputedStyle(el).display") == "none"
    audit_session.assert_clean("dispatch_passport_print_a4")


# ---------------------------------------------------------------------------
# 4. Mobile QR-Code (390x844) Interactive Control Visibility & Zero Clipping
# ---------------------------------------------------------------------------


def test_mobile_390x844_controls_visibility_and_no_clipping(
    mobile_session: _VisualAuditSession,
) -> None:
    """On 390x844 mobile QR-code viewport: all key interactive controls are visible, non-overlapping, and never clip horizontally."""
    mobile_session.reset_errors()
    page = mobile_session.page
    vp_w = mobile_session.width
    _ensure_dock_open(page)
    _select_region(page, "yakutia_2026")
    _select_tab(page, "forecast")

    # 1. Region switcher buttons fit cleanly inside 390px viewport and don't overlap each other
    region_boxes: list[tuple[str, dict[str, float]]] = []
    for sel, name in (
        ('button[data-region="yakutia_2026"]', "region:yakutia_2026"),
        ('button[data-region="evenkia_2026"]', "region:evenkia_2026"),
        ('[data-testid="open-dropin-region-btn"]', "region:dropin_btn"),
    ):
        loc = page.locator(sel).first
        box = _assert_box_within_viewport_x(loc, vp_w, f"mobile:{name}", min_width=24.0, min_height=24.0)
        region_boxes.append((name, box))

    for i in range(len(region_boxes)):
        for j in range(i + 1, len(region_boxes)):
            n1, b1 = region_boxes[i]
            n2, b2 = region_boxes[j]
            same_row = abs(b1["y"] - b2["y"]) < min(b1["height"], b2["height"]) * 0.5
            if same_row:
                overlap_x = min(b1["x"] + b1["width"], b2["x"] + b2["width"]) - max(b1["x"], b2["x"])
                assert overlap_x <= 1.0, f"Mobile region buttons overlap ({n1} vs {n2}): {b1} vs {b2}"

    # 2. All 5 navigation tabs are visible, fit cleanly inside 390px width, and do not overlap
    tab_boxes: list[tuple[str, dict[str, float]]] = []
    for tab_id in NAV_TABS:
        tab_btn = page.locator(f'button[data-tab="{tab_id}"]')
        box = _assert_box_within_viewport_x(
            tab_btn, vp_w, f"mobile:tab:{tab_id}", min_width=28.0, min_height=28.0
        )
        tab_boxes.append((tab_id, box))

    for i in range(len(tab_boxes)):
        for j in range(i + 1, len(tab_boxes)):
            t1, b1 = tab_boxes[i]
            t2, b2 = tab_boxes[j]
            same_row = abs(b1["y"] - b2["y"]) < min(b1["height"], b2["height"]) * 0.5
            if same_row:
                overlap_x = min(b1["x"] + b1["width"], b2["x"] + b2["width"]) - max(b1["x"], b2["x"])
                assert overlap_x <= 1.0, f"Mobile nav tabs overlap ({t1} vs {t2}): {b1} vs {b2}"

    # 3. Map mode buttons & visible top-right icon buttons do not clip beyond 390px
    mode_btns = page.locator('div[aria-label="Режим карты"] button')
    for idx in range(mode_btns.count()):
        btn = mode_btns.nth(idx)
        if btn.is_visible():
            _assert_box_within_viewport_x(btn, vp_w, f"mobile:map_mode:{idx}", min_width=24.0, min_height=24.0)

    icon_btns = page.locator(".map-controls-tr button.icon-btn")
    for idx in range(icon_btns.count()):
        btn = icon_btns.nth(idx)
        if btn.is_visible():
            _assert_box_within_viewport_x(btn, vp_w, f"mobile:map_ctrl:{idx}", min_width=24.0, min_height=24.0)

    # 4. Interactive controls across Reroute, Stress-Test, and Contract tabs stay inside 390px width
    _select_tab(page, "reroute")
    for sel, lbl, min_h in (
        ('.sim-field input[type="range"]', "reroute:slider", 14.0),
        ("button.toggle-chip", "reroute:toggle_chip", 24.0),
        ('[data-testid="decision-journal-card"] button.hitl-btn.accept', "reroute:hitl_accept", 24.0),
    ):
        loc = page.locator(sel).first
        loc.scroll_into_view_if_needed()
        _assert_box_within_viewport_x(loc, vp_w, f"mobile:{lbl}", min_width=24.0, min_height=min_h)

    _select_tab(page, "stress")
    for sel, lbl, min_h in (
        ('[data-testid="slider-depth-shift"]', "stress:depth_slider", 14.0),
        ('[data-testid="stress-preset-perfectstorm"]', "stress:preset_btn", 24.0),
        ('[data-testid="whatif-input"]', "stress:whatif_input", 24.0),
        ('[data-testid="whatif-submit-btn"]', "stress:whatif_submit", 24.0),
    ):
        loc = page.locator(sel).first
        loc.scroll_into_view_if_needed()
        _assert_box_within_viewport_x(loc, vp_w, f"mobile:{lbl}", min_width=24.0, min_height=min_h)

    _select_tab(page, "contract")
    for sel, lbl in (
        ('[data-testid="print-dispatch-passport-btn"]', "contract:print_btn"),
        ('[data-testid="passport-print-btn-inline"]', "contract:passport_inline_print"),
    ):
        loc = page.locator(sel).first
        loc.scroll_into_view_if_needed()
        _assert_box_within_viewport_x(loc, vp_w, f"mobile:{lbl}", min_width=24.0, min_height=24.0)

    # 5. DropInRegionModal controls fit inside 390px viewport cleanly
    _select_tab(page, "forecast")
    page.locator('[data-testid="open-dropin-region-btn"]').click()
    modal = page.locator('[data-testid="dropin-region-modal"]')
    modal.wait_for(state="visible", timeout=5000)
    _wait_two_frames(page)
    for sel, lbl in (
        ('[data-testid="dropin-load-kolyma-btn"]', "dropin:load_kolyma"),
        ('[data-testid="dropin-download-template-btn"]', "dropin:download_tpl"),
        ('button[aria-label="Закрыть окно"]', "dropin:close_btn"),
    ):
        loc = modal.locator(sel).first
        loc.scroll_into_view_if_needed()
        _assert_box_within_viewport_x(loc, vp_w, f"mobile:{lbl}", min_width=24.0, min_height=24.0)
    modal.locator('button[aria-label="Закрыть окно"]').first.click()
    modal.wait_for(state="hidden", timeout=5000)

    _assert_no_horizontal_overflow(page, "mobile_390x844:final")
    mobile_session.assert_clean("mobile_controls_no_clipping")
