"""Unified product contract: Geo center (3D→2D) + Ops HQ (7 tabs), Monochrome / Carvex.

Runs the built static_app against a local uvicorn with every non-local request aborted, at a desktop
(1440×900) and a phone (390×844) viewport. Each scenario asserts zero external requests, zero console
errors and zero page errors. Set SZ_E2E_SHOTS=<dir> to keep screenshots of every screen.
"""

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
from pathlib import Path
from typing import Any, Iterator

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import Browser, Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SHOTS = os.environ.get("SZ_E2E_SHOTS")
TABS = ["overview", "alerts", "forecast", "optimization", "monitoring", "retro", "journal"]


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
def server_url() -> Iterator[str]:
    if not (ROOT / "frontend" / "static_app" / "index.html").is_file():
        pytest.skip("frontend/static_app is not built")
    port = _pick_free_port()
    url = f"http://127.0.0.1:{port}"
    env = {**os.environ, "OFFLINE_MODE": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT),
        env=env,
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


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    args = ["--enable-webgl", "--ignore-gpu-blocklist", "--no-sandbox", "--disable-dev-shm-usage"]
    if sys.platform != "win32":
        args = ["--use-gl=angle", "--use-angle=swiftshader", *args]
    with sync_playwright() as p:
        b = None
        for attempt in (
            lambda: p.chromium.launch(channel="chrome", headless=True, args=args),
            lambda: p.chromium.launch(headless=True, args=args),
            lambda: p.chromium.launch(channel="msedge", headless=True, args=args),
        ):
            try:
                b = attempt()
                break
            except Exception:
                continue
        if b is None:
            chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
            if not chrome:
                raise RuntimeError("No Chromium/Chrome executable found for Playwright")
            b = p.chromium.launch(headless=True, args=args, executable_path=chrome)
        try:
            yield b
        finally:
            b.close()


class _Watch:
    def __init__(self) -> None:
        self.external: list[str] = []
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.http_errors: list[str] = []

    def assert_clean(self) -> None:
        assert self.external == [], f"external requests: {self.external}"
        assert self.console_errors == [], f"console errors: {self.console_errors}"
        assert self.page_errors == [], f"page errors: {self.page_errors}"
        assert self.http_errors == [], f"http errors: {self.http_errors}"


def _open(browser: Browser, url: str, width: int, height: int, query: str = "") -> tuple[Page, _Watch]:
    ctx = browser.new_context(viewport={"width": width, "height": height})
    watch = _Watch()
    base = urllib.parse.urlparse(url)

    external_re = re.compile(
        rf"^(?!https?://{re.escape(base.netloc)}(?:/|$)|data:|blob:|about:)",
        re.IGNORECASE,
    )

    def block_external(route: Any) -> None:
        watch.external.append(route.request.url)
        route.abort("blockedbyclient")

    ctx.route(external_re, block_external)
    page = ctx.new_page()
    page.on("console", lambda m: watch.console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: watch.page_errors.append(str(e)))
    page.on("response", lambda r: watch.http_errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    page.goto(f"{url}/{query}", wait_until="domcontentloaded", timeout=25000)
    page.wait_for_selector('[data-testid="sidenav"]', timeout=15000)
    return page, watch


def _shot(page: Page, name: str) -> None:
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(SHOTS) / f"{name}.png"))


def _query(page: Page) -> dict[str, str]:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlparse(page.url).query))


def _wait_map(page: Page) -> None:
    page.wait_for_selector('[data-map-surface="true"]', timeout=25000)
    page.wait_for_selector('[data-testid="timeline-date"]', timeout=25000)


def _ensure_brief_open(page: Page) -> None:
    """On desktop, GeoBrief starts collapsed; expand it before interacting with river controls."""
    toggle = page.locator('[data-testid="geo-brief-toggle"]')
    if toggle.is_visible() and toggle.get_attribute("aria-expanded") == "false":
        toggle.click()


def _ensure_legend_open(page: Page) -> None:
    """GeoLegend starts collapsed; expand it before clicking layer-btn-* controls."""
    head = page.locator('[data-testid="geo-legend"] .geo-legend-head')
    if head.is_visible() and head.get_attribute("aria-expanded") == "false":
        head.click()


_HQ_TAB_GROUP = {
    "overview": "overview",
    "alerts": "overview",
    "forecast": "forecast",
    "optimization": "optimization",
    "advisor": "optimization",
    "monitoring": "monitoring",
    "retro": "monitoring",
    "journal": "monitoring",
}


def _open_hq_tab(page: Page, tab: str) -> None:
    group = _HQ_TAB_GROUP.get(tab, tab)
    page.locator(f'[data-testid="sidenav"] [data-testid="nav-tab-{group}"]').click()
    if tab != group:
        page.locator(f'.hq-view [data-testid="nav-tab-{tab}"]').click()


@pytest.mark.parametrize("viewport", [(1440, 900), (1920, 1080), (390, 844)], ids=["desktop", "desktop_1920", "mobile"])
def test_geo_center_chrome_timeline_and_rivers(browser: Browser, server_url: str, viewport: tuple[int, int]) -> None:
    vw, vh = viewport
    page, watch = _open(browser, server_url, vw, vh)
    _wait_map(page)
    tag = "desktop-1920" if vw >= 1900 else ("desktop" if vw > 640 else "mobile")

    # The old right inspector and top layer block are gone; the new chrome is present
    assert page.locator(".panel-dock").count() == 0
    assert page.locator(".hud-dock").count() == 0
    assert page.locator('[data-testid="open-hq-btn"]').count() == 0, "HQ is reached from the side menu only"
    # Theme switch lives in the side menu head, left of «Свернуть меню» (below it when collapsed)
    assert page.locator('[data-testid="map-theme-toggle"]').count() == 0
    th = page.locator('[data-testid="theme-toggle"]').bounding_box()
    assert th
    if vw > 640:
        tg = page.locator('[data-testid="sidenav-toggle"]').bounding_box()
        assert tg
        if page.locator('[data-testid="sidenav"]').get_attribute("data-collapsed") == "true":
            assert th["y"] > tg["y"] + tg["height"] - 1, "collapsed menu: theme below the toggle"
        else:
            assert th["x"] + th["width"] <= tg["x"] + 1 and abs(th["y"] - tg["y"]) < 2, "theme left of the toggle"
    for sel in ('[data-testid="projection-3D"]', '[data-testid="projection-2D"]',
                '[data-testid="map-zoom-in"]', '[data-testid="map-zoom-out"]', '[data-testid="theme-toggle"]',
                '[data-testid="geo-legend"]', '[data-testid="geo-timeline"]'):
        box = page.locator(sel).bounding_box()
        assert box, sel
        assert box["x"] >= -0.5 and box["x"] + box["width"] <= vw + 0.5, f"{sel} overflows: {box}"
        assert box["y"] >= -0.5 and box["y"] + box["height"] <= vh + 0.5, f"{sel} overflows: {box}"

    # Start screen: the timeline is a compact bar until opened; desktop shows the river brief
    timeline = page.locator('[data-testid="geo-timeline"]')
    assert timeline.get_attribute("data-expanded") == "false"
    assert page.locator('[data-testid="timeline-slider"]').count() == 0
    bar = timeline.bounding_box()
    assert bar and bar["height"] <= 48, f"collapsed timeline is too tall: {bar}"
    brief = page.locator('[data-testid="geo-brief"]')
    # The river brief is on the left and carries the river switch; 3D/2D sits on the right
    assert brief.is_visible()
    bb = brief.bounding_box()
    assert bb and bb["x"] < vw / 2, f"river brief must be on the left: {bb}"
    assert brief.locator('[data-testid^="river-btn-"]').count() == 3
    switch = brief.locator(".geo-rivers")
    assert switch.evaluate("el => el.scrollWidth <= el.clientWidth + 1"), "river switch must fit the card"
    # 3D/2D: a vertical switch right under the zoom / theme stack, aligned with it
    p3 = page.locator('[data-testid="projection-3D"]').bounding_box()
    p2 = page.locator('[data-testid="projection-2D"]').bounding_box()
    zoom_out = page.locator('[data-testid="map-zoom-out"]').bounding_box()
    assert p3 and p2 and zoom_out
    assert p2["y"] > p3["y"] and abs(p2["x"] - p3["x"]) < 1, "3D/2D must be stacked vertically"
    assert p3["y"] > zoom_out["y"] + zoom_out["height"], "3D/2D sits under the map controls"
    assert abs((p3["x"] + p3["width"] / 2) - (zoom_out["x"] + zoom_out["width"] / 2)) < 2, "3D/2D aligned with the controls"
    # Wording: «угроза», never «алерт»
    assert "алерт" not in page.locator('[data-testid="geo-brief"]').inner_text().lower()
    if vw > 640:
        _ensure_brief_open(page)
        assert page.locator('[data-testid^="brief-river-"]').count() == 3
    else:
        assert not page.locator('[data-testid^="brief-river-"]').first.is_visible()
    # The legend shows statuses and the layer switch only
    legend_text = page.locator('[data-testid="geo-legend"]').inner_text()
    assert "Анализируемые реки" not in legend_text and "Алерт на выбранную дату" not in legend_text
    page.locator('[data-testid="timeline-toggle"]').click()
    assert timeline.get_attribute("data-expanded") == "true"

    # Legend never covers the timeline slider
    legend = page.locator('[data-testid="geo-legend"]').bounding_box()
    slider = page.locator('[data-testid="timeline-slider"]').bounding_box()
    assert legend and slider
    overlap = not (
        legend["x"] >= slider["x"] + slider["width"]
        or legend["x"] + legend["width"] <= slider["x"]
        or legend["y"] >= slider["y"] + slider["height"]
        or legend["y"] + legend["height"] <= slider["y"]
    )
    assert not overlap, f"legend covers the slider: {legend} vs {slider}"

    # Three quick-fly rivers move the camera and land in the URL
    for key, region in (("yana", "yakutia_2026"), ("lower-tunguska", "evenkia_2026"), ("indigirka", "yakutia_2026")):
        btn = page.locator(f'[data-testid="river-btn-{key}"]')
        assert btn.get_attribute("data-region") == region
        btn.click()
        page.wait_for_function(f"() => new URLSearchParams(location.search).get('region') === '{key}'", timeout=5000)
    page.wait_for_timeout(1200)
    _shot(page, f"geo-{tag}")

    # 3D globe ↔ 2D map
    page.locator('[data-testid="projection-3D"]').click()
    page.wait_for_function("() => document.querySelector('[data-map-surface]')?.dataset.projection === 'globe'", timeout=15000)
    page.locator('[data-testid="projection-2D"]').click()
    page.wait_for_function("() => document.querySelector('[data-map-surface]')?.dataset.projection === 'mercator'", timeout=15000)

    # Timeline: within the data window there is no badge; 1 January is outside → honest «Нет данных»
    page.locator('[data-testid="tl-asof"]').click()
    assert page.locator('[data-testid="no-data-badge"]').count() == 0
    assert page.locator('[data-testid="timeline-segment"]').inner_text().strip() == "Прогноз на 14 суток"
    asof = _query(page)["date"]
    page.locator('[data-testid="timeline-slider"]').fill("0")
    page.wait_for_function("() => new URLSearchParams(location.search).get('date') === '2026-01-01'", timeout=5000)
    badge = page.locator('[data-testid="no-data-badge"]')
    badge.wait_for(state="visible", timeout=5000)
    assert "Нет данных" in badge.inner_text()
    assert "1 января" in page.locator('[data-testid="timeline-date"]').inner_text()
    _shot(page, f"geo-nodata-{tag}")
    page.locator('[data-testid="tl-asof"]').click()
    page.wait_for_function(f"() => new URLSearchParams(location.search).get('date') === '{asof}'", timeout=5000)
    page.locator('[data-testid="tl-next"]').click()
    page.locator('[data-testid="tl-prev"]').click()
    assert _query(page)["date"] == asof

    # The ruler folds back into the compact bar
    page.locator('[data-testid="timeline-toggle"]').click()
    assert timeline.get_attribute("data-expanded") == "false"

    watch.assert_clean()
    page.context.close()


def test_geo_map_labels_and_node_card(browser: Browser, server_url: str) -> None:
    """Permanent labels carry no probability; hovering a node shows depth, risk and a jump to the HQ."""
    page, watch = _open(browser, server_url, 1440, 900)
    _wait_map(page)
    _ensure_brief_open(page)
    page.locator('[data-testid="river-btn-yana"]').click()
    page.wait_for_selector(".shoal-marker", timeout=15000)
    page.wait_for_timeout(1500)
    _ensure_legend_open(page)
    for layer in ("milp_flows", "disruption_risk"):
        page.locator(f'[data-testid="layer-btn-{layer}"]').click()
        page.wait_for_timeout(400)
        labels = page.locator(".shoal-pill").all_inner_texts()
        assert labels, "no node labels on the map"
        assert not any("P=" in t or "%" in t for t in labels), labels
    marker = page.locator(".shoal-marker:not(.is-culled) .shoal-dot").first
    marker.hover()
    card = page.locator('[data-testid="node-popup"]')
    card.wait_for(state="visible", timeout=5000)
    text = card.inner_text()
    assert "Прогноз глубины" in text and "Вероятность срыва" in text and "%" in text, text
    page.locator('[data-testid="node-open-hq"]').click()
    page.wait_for_selector('[data-testid="tab-forecast"]', timeout=15000)
    assert _query(page)["tab"] == "forecast"
    watch.assert_clean()
    page.context.close()


@pytest.mark.parametrize("viewport", [(1440, 900), (1920, 1080), (390, 844)], ids=["desktop", "desktop_1920", "mobile"])
def test_hq_seven_tabs_nav_and_url_state(browser: Browser, server_url: str, viewport: tuple[int, int]) -> None:
    vw, vh = viewport
    page, watch = _open(browser, server_url, vw, vh)
    _wait_map(page)
    tag = "desktop-1920" if vw >= 1900 else ("desktop" if vw > 640 else "mobile")
    nav = page.locator('[data-testid="sidenav"]')

    # Expanded by default on desktop; on mobile (<=640px) sidenav is a bottom bar without collapse toggle
    if vw > 640:
        expanded = nav.get_attribute("data-collapsed") == "false"
        assert expanded == (vw > 900)
        page.locator('[data-testid="sidenav-toggle"]').click()
        assert (nav.get_attribute("data-collapsed") == "false") != expanded
        page.locator('[data-testid="sidenav-toggle"]').click()
        assert (nav.get_attribute("data-collapsed") == "false") == expanded

    # Geo → HQ from the side menu (on mobile bottom bar, tap the Overview pillar directly)
    if vw <= 640:
        page.locator('[data-testid="sidenav"] [data-testid="nav-tab-overview"]').click()
    else:
        page.locator('[data-testid="nav-hq"]').click()
    page.wait_for_selector('[data-testid="tab-overview"]', timeout=15000)
    assert _query(page)["view"] == "hq"

    assert page.locator('[data-testid="sidenav"] [data-testid^="nav-tab-"]').count() == 4

    for tab in TABS:
        _open_hq_tab(page, tab)
        page.wait_for_selector(f'[data-testid="tab-{tab}"]', timeout=15000)
        assert _query(page)["tab"] == tab
        page.wait_for_timeout(350)
        _shot(page, f"hq-{tab}-{tag}")
        # Nothing on a tab spills outside the viewport horizontally
        overflow = page.evaluate("() => document.querySelector('.hq-view').scrollWidth - document.querySelector('.hq-view').clientWidth")
        assert overflow <= 1, f"{tab} overflows horizontally by {overflow}px"

    # URL state survives a reload
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector('[data-testid="tab-journal"]', timeout=15000)

    # Back to the Geo center: the map is still mounted, no reload of the scene
    page.locator('[data-testid="nav-geo"]').click()
    page.wait_for_selector('[data-testid="timeline-date"]', state="visible", timeout=15000)
    assert _query(page)["view"] == "geo"

    watch.assert_clean()
    page.context.close()


def test_overview_kpis_alerts_and_map_fly(browser: Browser, server_url: str) -> None:
    page, watch = _open(browser, server_url, 1440, 900, "?view=hq&tab=overview&region=yana")
    page.wait_for_selector('[data-testid="kpi-plan-fact"]', timeout=20000)
    kpis = page.locator('[data-testid^="kpi-"]')
    assert kpis.count() == 4, "Overview shows exactly 4 headline KPIs in one row"
    assert page.locator(".kpi-grid .glow-ring").count() == 4
    assert page.locator(".glow-ring").count() == 4, "GlowingEffect is reserved for the Overview KPI cards"
    # Secondary counters stay in the data, in the compact status strip
    for sid in ("status-tons-risk", "status-settlements-risk", "status-decisions"):
        assert page.locator(f'[data-testid="{sid}"]').count() == 1
    # No raw backend codes / API paths on the open screen
    main_text = page.locator("main").inner_text()
    for raw in ("/api/", "/reroute", "/compare-2026", "FACT_2026", "ASSUMPTION", "LIVE_ALLRIVERS", "HiGHS", "LATCH"):
        assert raw not in main_text, raw
    # The critical-threats KPI opens the alert center
    page.locator('[data-testid="kpi-critical-alerts"]').click()
    page.wait_for_function("() => new URLSearchParams(location.search).get('tab') === 'alerts'", timeout=5000)
    page.locator('[data-testid="sidenav"] [data-testid="nav-tab-overview"]').click()
    page.wait_for_selector('[data-testid="kpi-plan-fact"]', timeout=10000)
    page.wait_for_selector('[data-testid="transport-load-icon"]', timeout=25000)
    assert page.locator('[data-testid="transport-load-icon"]').count() >= 2
    saving_kpi_text = page.locator('[data-testid="kpi-saving"]').inner_text()
    assert "К статус-кво 2026" in saving_kpi_text
    assert "К факту 2026" not in saving_kpi_text
    reco_text = page.locator('[data-testid="overview-reco-yakutia_2026"]').inner_text()
    assert "До · статус-кво 2026" in reco_text
    assert "5\xa0228,1" in reco_text or "5 228,1" in reco_text
    assert "5\xa0057,8" in reco_text or "5 057,8" in reco_text

    # Alert center: lifecycle + show on map moves the camera and marks the alert as reviewed
    page.locator('[data-testid="nav-tab-alerts"]').click()
    page.wait_for_selector('[data-testid="alerts-table"] tbody tr', timeout=15000)
    first = page.locator('[data-testid="alert-show-on-map"]').first
    first.click()
    page.wait_for_function("() => new URLSearchParams(location.search).get('view') === 'geo'", timeout=5000)
    pins = page.locator('[data-testid="map-alert-pin"]')
    pins.first.wait_for(state="visible", timeout=15000)
    assert pins.count() >= 1
    pins.first.click()
    pop = page.locator('[data-testid="alert-open-hq"]').first
    pop.wait_for(state="visible", timeout=5000)
    pop.click()
    page.wait_for_function("() => new URLSearchParams(location.search).get('tab') === 'alerts'", timeout=5000)
    watch.assert_clean()
    page.context.close()


def test_hq_date_calendar(browser: Browser, server_url: str) -> None:
    page, watch = _open(browser, server_url, 1440, 900, "?view=hq&tab=overview&region=yana&date=2026-08-14")
    page.wait_for_selector('[data-testid="tab-overview"]', timeout=15000)
    chip = page.locator('[data-testid="hq-date"]')
    assert "14 августа 2026" in chip.inner_text()
    chip.click()
    cal = page.locator('[data-testid="date-picker"]')
    cal.wait_for(state="visible", timeout=5000)
    assert "Август 2026" in page.locator('[data-testid="date-picker-month"]').inner_text()
    page.get_by_role("button", name="Следующий месяц").click()
    assert "Сентябрь 2026" in page.locator('[data-testid="date-picker-month"]').inner_text()
    page.locator('[data-date="2026-09-10"]').click()
    assert cal.count() == 0, "the calendar closes after a pick"
    assert "10 сентября 2026" in chip.inner_text()
    assert _query(page)["date"] == "2026-09-10"
    # Escape closes without changing the date
    chip.click()
    cal.wait_for(state="visible", timeout=5000)
    page.keyboard.press("Escape")
    assert cal.count() == 0
    assert _query(page)["date"] == "2026-09-10"
    watch.assert_clean()
    page.context.close()


def test_optimization_before_after_and_reject_journal(browser: Browser, server_url: str) -> None:
    page, watch = _open(browser, server_url, 1440, 900, "?view=hq&tab=optimization&region=yana")
    page.wait_for_selector('[data-testid="opt-run"]', timeout=20000)
    assert page.locator('[data-testid="border-beam"]').count() == 0, "BorderBeam only while computing"
    assert page.locator('input[type="range"][data-testid="opt-horizon"]').count() == 0
    for g in ("volume", "cost", "risk", "balanced"):
        assert page.locator(f'[data-testid="goal-{g}"]').count() == 1
    for m in ("reallocate", "load", "aviation", "lighterage", "winter"):
        assert page.locator(f'[data-testid="measure-{m}"]').count() == 1

    page.locator('[data-testid="goal-balanced"]').click()
    page.locator('[data-testid="opt-run"]').click()
    page.wait_for_selector('[data-testid="opt-result"]', timeout=60000)
    card = page.locator('[data-testid="opt-run-card"]').inner_text()
    assert "мс" in card or "с" in card

    ba = page.locator('[data-testid="before-after"]')
    ba.wait_for(state="visible", timeout=10000)
    icons = ba.locator('[data-testid="transport-load-icon"]')
    assert icons.count() >= 2
    kinds = set(icons.evaluate_all("els => els.map(e => e.dataset.kind)"))
    assert kinds <= {"tanker", "dryCargo", "pusherBarge", "barge", "truck", "an26"}
    pcts = icons.evaluate_all("els => els.map(e => e.dataset.loadPct)")
    for p in pcts:
        assert p == "" or p is None or 0 <= float(p) <= 100 or float(p) > 100, p
    page.wait_for_selector('[data-testid="opt-passport"]', timeout=10000)
    _shot(page, "hq-optimization-result")

    page.locator('[data-testid="opt-reject"]').click()
    page.locator('[data-testid="opt-reject-reason"]').fill("Проверка e2e: отклонено диспетчером")
    page.locator('[data-testid="opt-reject-confirm"]').click()
    _open_hq_tab(page, "journal")
    page.wait_for_selector('[data-testid="journal-table"]', timeout=10000)
    assert "Проверка e2e" in page.locator('[data-testid="journal-table"]').inner_text()
    watch.assert_clean()
    page.context.close()


def test_forecast_monitoring_retro_honesty(browser: Browser, server_url: str) -> None:
    page, watch = _open(browser, server_url, 1440, 900, "?view=hq&tab=forecast&region=yana")
    page.wait_for_selector('[data-testid="forecast-chart"]', timeout=20000)
    assert page.locator('[data-testid="forecast-chart"] .ref-line.is-critical').count() >= 1
    assert page.locator('[data-testid="forecast-chart"] .asof-line').count() == 1
    # One depth chart only (the duplicate ML v3 curve is gone); the technical block starts collapsed
    assert page.locator('[data-testid="forecast-daily-card"]').count() == 0
    assert page.locator('[data-testid="forecast-retrain"]').count() == 0
    forecast_text = page.locator('[data-testid="tab-forecast"]').inner_text()
    for raw in ("FDD_since", "LIVE_ALLRIVERS", "FACT_2026", "SHA-256", "н/д", "p50 ", "p05 "):
        assert raw not in forecast_text, raw
    page.locator('[data-testid="forecast-tech-toggle"]').click()
    page.locator('[data-testid="forecast-retrain"]').click()
    status = page.locator('[data-testid="retrain-status"]')
    status.wait_for(state="visible", timeout=5000)
    retrain_text = status.inner_text()
    assert "переобучение" in retrain_text.lower() and "ml.train" not in retrain_text

    page.locator('[data-testid="nav-tab-monitoring"]').click()
    page.wait_for_selector('[data-testid="table-deliveries"]', timeout=15000)
    page.locator('[data-testid="mon-sub-fleet"]').click()
    fleet = page.locator('[data-testid="table-fleet"]')
    fleet.wait_for(state="visible", timeout=10000)
    assert "нет данных" in fleet.inner_text(), "fleet GPS is not in the data: must say so"
    page.locator('[data-testid="mon-sub-settlements"]').click()
    page.wait_for_selector('[data-testid="table-settlements"]', timeout=10000)

    page.locator('[data-testid="nav-tab-retro"]').click()
    page.wait_for_selector('[data-testid^="retro-metric-"]', timeout=15000)
    text = page.locator('[data-testid="tab-retro"]').inner_text()
    # Plain-language retro: no provenance captions («Допущение», «Модель», raw source codes)
    assert "Статус-кво" in text
    assert "HiGHS MILP" not in text
    for raw in ("Допущение", "ASSUMPTION", "FACT_2026", "MODEL"):
        assert raw not in text, raw

    # P0 parity invariant: status_quo_2026 > system on RetroTab (never cheaper as_was_2026!)
    yak_card = page.locator('[data-testid="retro-yakutia_2026"]')
    yak_cost = yak_card.locator('[data-testid="retro-metric-cost"]')
    sq_cost = float(yak_cost.get_attribute("data-value-a") or "0")
    sys_cost = float(yak_cost.get_attribute("data-value-b") or "0")
    assert sq_cost > sys_cost > 0, f"Yakutia status quo ({sq_cost}) must exceed system ({sys_cost})"
    assert yak_cost.locator(".pb-delta.is-good").count() == 1
    yak_avia = yak_card.locator('[data-testid="retro-metric-aviation"]')
    assert float(yak_avia.get_attribute("data-value-a") or "0") == 27
    assert float(yak_avia.get_attribute("data-value-b") or "0") == 18
    assert yak_avia.locator(".pb-delta.is-good").count() == 1
    yak_idle = yak_card.locator('[data-testid="retro-idle"]').inner_text()
    assert "Статус-кво: н/д" not in yak_idle
    assert "386,8" in yak_idle
    yak_fact = yak_card.locator('[data-testid="retro-fact"]').inner_text()
    assert "105" in yak_fact and "Факт" in yak_fact

    # Switch to all basins and verify Evenkia parity + neutral zero-delta styling
    page.locator('[data-testid="hq-river-filter"] [data-river="all"]').click()
    ev_card = page.locator('[data-testid="retro-evenkia_2026"]')
    ev_card.wait_for(state="visible", timeout=10000)
    ev_cost = ev_card.locator('[data-testid="retro-metric-cost"]')
    ev_sq = float(ev_cost.get_attribute("data-value-a") or "0")
    ev_sys = float(ev_cost.get_attribute("data-value-b") or "0")
    assert ev_sq > ev_sys > 0, f"Evenkia status quo ({ev_sq}) must exceed system ({ev_sys})"
    assert ev_cost.locator(".pb-delta.is-good").count() == 1
    assert ev_card.locator('[data-testid="retro-metric-aviation"] .pb-delta.is-bad').count() == 0
    ev_idle = ev_card.locator('[data-testid="retro-idle"]').inner_text()
    assert "102,6" in ev_idle
    ev_fact = ev_card.locator('[data-testid="retro-fact"]').inner_text()
    assert "57" in ev_fact and "Факт" in ev_fact

    # Dark theme chart tokens switch to high-contrast light zinc series
    page.locator('[data-testid="nav-geo"]').click()
    page.locator('[data-testid="theme-toggle"]').click()
    page.wait_for_function("() => document.documentElement.getAttribute('data-theme') === 'dark'", timeout=5000)
    dark_tokens = page.evaluate("""() => {
        const s = getComputedStyle(document.documentElement);
        return {
            river: s.getPropertyValue('--chart-mode-river').trim().toUpperCase(),
            barB: s.getPropertyValue('--chart-bar-b').trim().toUpperCase(),
        };
    }""")
    assert dark_tokens["river"] == "#F4F4F5", dark_tokens
    assert dark_tokens["barB"] == "#E4E4E7", dark_tokens

    watch.assert_clean()
    page.context.close()


def test_optimization_offline_accept_respects_health_storage_flag(browser: Browser, server_url: str) -> None:
    """When /api/health reports ops_storage_ready=false, Accept uses local Shadow Mode with 0 HTTP 503s."""
    page, watch = _open(browser, server_url, 1440, 900, "?view=hq&tab=optimization&region=yana")

    def patch_health(route: Any) -> None:
        resp = route.fetch()
        body = json.loads(resp.text())
        body["ops_storage_ready"] = False
        route.fulfill(response=resp, body=json.dumps(body, ensure_ascii=False), headers={**resp.headers, "content-type": "application/json"})

    page.route("**/api/health", patch_health)
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector('[data-testid="opt-run"]', timeout=20000)
    page.locator('[data-testid="goal-balanced"]').click()
    page.locator('[data-testid="opt-run"]').click()
    page.wait_for_selector('[data-testid="opt-result"]', timeout=60000)

    page.locator('[data-testid="opt-accept"]').click()
    page.wait_for_selector('[data-testid="opt-quote"]', timeout=10000)
    assert "Shadow Mode" not in page.locator('[data-testid="opt-quote"]').inner_text()
    page.locator('[data-testid="opt-commit"]').click()
    page.wait_for_selector('[data-testid="opt-decision-status"]', timeout=10000)
    assert "журнал действий" in page.locator('[data-testid="opt-decision-status"]').inner_text()

    watch.assert_clean()
    page.context.close()
