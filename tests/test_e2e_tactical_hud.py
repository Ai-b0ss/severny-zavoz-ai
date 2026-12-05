"""Tactical HUD contract: full-screen map, floating islands, collapsible inspector.

Covers the dispatcher-facing behaviour of the HUD shell: the inspector starts collapsed to a KPI
pill, the legend is a popover, the 14-day horizon slider drives the map, and the inspector carries
the navigation-window matrix and the 411-FZ decision passport. Runs fully offline.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import Browser, Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


@pytest.fixture(scope="module")
def hud_server_url() -> Iterator[str]:
    if not (ROOT / "frontend" / "static_app" / "index.html").is_file():
        pytest.skip("frontend/static_app is not built")
    port = _pick_free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 25.0
        while not _healthy(url):
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"uvicorn did not answer at {url}")
            time.sleep(0.15)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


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


@pytest.fixture(scope="module")
def hud_browser() -> Iterator[Browser]:
    chrome_bin = _find_chrome_binary()
    args = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist", "--no-sandbox", "--disable-dev-shm-usage"]
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True, args=args)
        except Exception:
            if not chrome_bin:
                raise
            browser = p.chromium.launch(headless=True, args=args, executable_path=chrome_bin)
        try:
            yield browser
        finally:
            browser.close()


class _Watch:
    def __init__(self) -> None:
        self.external: list[str] = []
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []

    def assert_clean(self) -> None:
        assert self.external == [], f"external requests: {self.external}"
        assert self.console_errors == [], f"console errors: {self.console_errors}"
        assert self.page_errors == [], f"page errors: {self.page_errors}"


def _open(browser: Browser, url: str, width: int, height: int) -> tuple[Page, _Watch]:
    ctx = browser.new_context(viewport={"width": width, "height": height})
    watch = _Watch()
    base = urllib.parse.urlparse(url)

    def guard(route: Any) -> None:
        req = urllib.parse.urlparse(route.request.url)
        if req.scheme in {"data", "blob", "about"} or req.netloc == base.netloc:
            route.continue_()
            return
        watch.external.append(route.request.url)
        route.abort("blockedbyclient")

    ctx.route("**/*", guard)
    page = ctx.new_page()
    page.on("console", lambda m: watch.console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: watch.page_errors.append(str(e)))
    page.goto(url, wait_until="domcontentloaded", timeout=25000)
    page.wait_for_selector(".hud-dock", timeout=15000)
    page.wait_for_function(
        "() => document.querySelector('[data-map-surface]')?.dataset.projection === 'mercator'", timeout=25000
    )
    return page, watch


@pytest.mark.parametrize("viewport", [(1440, 900), (390, 844)], ids=["desktop", "mobile"])
def test_hud_islands_and_collapsed_inspector(hud_browser: Browser, hud_server_url: str, viewport: tuple[int, int]) -> None:
    page, watch = _open(hud_browser, hud_server_url, *viewport)
    vw = viewport[0]

    # Map fills the viewport; the inspector starts collapsed to the KPI pill
    stage = page.locator('[data-map-surface="true"]').bounding_box()
    assert stage and stage["width"] >= vw - 1 and stage["x"] <= 0.5
    assert page.locator(".shell.dock-collapsed").count() == 1
    pill = page.locator('[data-testid="inspector-kpi-pill"]')
    pill_text = pill.inner_text()
    assert "млн ₽" in pill_text and "рейсов" in pill_text and "мелей" in pill_text

    # Every island stays inside the viewport
    for sel in (".hud-tl", ".hud-stack", ".hud-dock", '[data-testid="inspector-kpi-pill"]'):
        box = page.locator(sel).bounding_box()
        assert box, sel
        assert box["x"] >= -0.5 and box["x"] + box["width"] <= vw + 0.5, f"{sel} overflows: {box}"

    # The control stack is 40px wide; the legend only exists as a popover
    stack_box = page.locator(".hud-stack").bounding_box()
    assert stack_box and abs(stack_box["width"] - 40) <= 1
    assert page.locator(".legend-card").count() == 0
    page.locator('[data-testid="map-legend-btn"]').click()
    page.locator(".legend-popover .legend-items").wait_for(state="visible", timeout=5000)
    page.wait_for_timeout(250)
    pop_box = page.locator(".legend-popover").bounding_box()
    tl_box = page.locator(".hud-tl").bounding_box()
    assert pop_box and tl_box
    overlaps = not (
        pop_box["x"] >= tl_box["x"] + tl_box["width"]
        or pop_box["x"] + pop_box["width"] <= tl_box["x"]
        or pop_box["y"] >= tl_box["y"] + tl_box["height"]
    )
    assert not overlaps, f"legend popover covers the basin switch: {pop_box} vs {tl_box}"
    page.locator('button[data-region="evenkia_2026"]').click(trial=True, timeout=3000)
    page.locator('[data-testid="map-legend-btn"]').click()
    assert page.locator(".legend-card").count() == 0

    # Opening the inspector shifts the control stack left of it on desktop
    pill.click()
    page.wait_for_function("() => !document.querySelector('.shell')?.classList.contains('dock-collapsed')", timeout=5000)
    page.wait_for_selector('[data-testid="passability-matrix"]', timeout=15000)
    if vw > 640:
        page.wait_for_timeout(450)
        dock_box = page.locator(".panel-dock").bounding_box()
        stack_box = page.locator(".hud-stack").bounding_box()
        assert dock_box and stack_box and dock_box["width"] <= 381
        assert stack_box["x"] + stack_box["width"] <= dock_box["x"], "control stack hidden behind the inspector"

    page.locator(".insp-close").click()
    page.wait_for_function("() => document.querySelector('.shell')?.classList.contains('dock-collapsed')", timeout=5000)
    watch.assert_clean()
    page.context.close()


def test_passability_matrix_passport_and_horizon(hud_browser: Browser, hud_server_url: str) -> None:
    page, watch = _open(hud_browser, hud_server_url, 1440, 900)
    page.evaluate("() => localStorage.removeItem('sz-dispatch-decisions')")
    page.locator('[data-testid="inspector-kpi-pill"]').click()
    matrix = page.locator('[data-testid="passability-matrix"]')
    matrix.wait_for(state="visible", timeout=15000)

    # 4 fleet profiles × 15 days (day 0..14), every cell carries a status
    assert matrix.locator(".pm-row[data-profile]").count() == 4
    statuses = matrix.locator(".pm-cell").evaluate_all("els => els.map(e => e.dataset.status)")
    assert len(statuses) == 60 and set(statuses) <= {"ok", "risk", "stop"}
    # Under ML v3, the highest-risk summary node on yakutia_2026 is indigirka_sypnoy (14d p50 = 140 cm < loaded draft)
    loaded_last = matrix.locator('.pm-row[data-profile="river_loaded"] .pm-cell').last.get_attribute("data-status")
    assert loaded_last == "stop"

    # Passport: four alternatives, a verdict lands in the local journal
    passport = page.locator('[data-testid="decision-passport-411"]')
    rows = passport.locator("tbody tr")
    assert rows.count() == 4
    labels = [rows.nth(i).locator("th").inner_text().strip() for i in range(4)]
    assert labels == ["Лихтеровка", "Ускорение", "Зимник", "Авиация"]
    passport.locator('[data-testid="passport411-approve"]').click()
    journal = passport.locator('[data-testid="passport411-journal"]')
    journal.wait_for(state="visible", timeout=5000)
    assert "утверждено" in journal.inner_text()
    assert passport.locator('[data-testid="passport411-approve"]').get_attribute("aria-pressed") == "true"

    # Horizon slider: moving to day 14 updates the dock readout and the matrix focus column
    slider = page.locator('[data-testid="horizon-day-slider"]')
    slider.fill("14")
    page.wait_for_function("() => document.querySelector('.horizon-label')?.textContent?.startsWith('Д+14')", timeout=5000)
    assert matrix.locator(".pm-day.is-active").get_attribute("aria-label", timeout=3000).startswith("День 14")
    readout = page.locator('[data-testid="river-readout"]').inner_text()
    assert "140" in readout, readout

    watch.assert_clean()
    page.context.close()
