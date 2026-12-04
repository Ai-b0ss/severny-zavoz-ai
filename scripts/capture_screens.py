"""
Автоматический скриншотер 4 экранов интерфейса «Северный завоз AI».
Снимает полные страницы (full_page=True) в ширине 1920px для Якутии и Эвенкии,
дожидаясь полной отрисовки WebGL/MapLibre и Apache ECharts, с проверкой на отсутствие
JS/console/HTTP ошибок.

Запуск:
    python scripts/capture_screens.py --url http://127.0.0.1:8000
    python scripts/capture_screens.py --url http://127.0.0.1:8000 --inject
"""

from __future__ import annotations

import argparse
import base64
import re
import sys
from pathlib import Path
from urllib.parse import urlencode, urlparse, urlunparse, parse_qsl

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCREENS_DIR = ROOT / "pitch" / "screens"
DECK_PATH = ROOT / "pitch" / "deck_v1.html"

PRIMARY_TABS = [
    ("forecast", "screen1_forecast.png", "[ЭКРАН 1 — Вставить скрин 1920×1080 к Сб вечер]"),
    ("reroute", "screen2_reroute.png", "[ЭКРАН 2 — Вставить скрин 1920×1080 к Сб вечер]"),
    ("compare", "screen3_compare.png", "[ЭКРАН 3 — Вставить скрин 1920×1080 к Сб вечер]"),
    ("contract", "screen4_contract.png", "[ЭКРАН 4 — Вставить скрин 1920×1080 к Сб вечер]"),
]

EVENKIA_TABS = [
    ("forecast", "screen1_forecast_evenkia.png", None),
    ("reroute", "screen2_reroute_evenkia.png", None),
    ("compare", "screen3_compare_evenkia.png", None),
]

CHROMIUM_WEBGL_ARGS = [
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--no-sandbox",
]


def _with_capture_param(url: str) -> str:
    parsed = urlparse(url)
    qs = dict(parse_qsl(parsed.query))
    qs["capture"] = "1"
    return urlunparse(parsed._replace(query=urlencode(qs)))


def _launch_browser(playwright_instance):
    """Launch Playwright Chromium, falling back to system Chrome/Edge for offline Windows hosts."""
    launch_errors: list[str] = []
    attempts = [
        ("bundled chromium", {}),
        ("system chrome", {"channel": "chrome"}),
        ("system msedge", {"channel": "msedge"}),
    ]
    for label, extra in attempts:
        try:
            browser = playwright_instance.chromium.launch(
                headless=True,
                args=CHROMIUM_WEBGL_ARGS,
                **extra,
            )
            print(f"[INFO] Запущен браузер: {label}")
            return browser
        except Exception as exc:  # noqa: BLE001
            launch_errors.append(f"{label}: {exc}")
    raise RuntimeError(
        "Не удалось запустить Chromium/Chrome/Edge через Playwright:\n"
        + "\n".join(launch_errors)
    )


def _wait_for_render_ready(page, tab_id: str, timeout_ms: int = 20000) -> None:
    """Wait deterministically for MapLibre WebGL idle + visible ECharts canvases + animation frames."""
    page.wait_for_function("() => window.__appReady === true", timeout=timeout_ms)
    if tab_id == "forecast":
        page.wait_for_function("() => window.__mapReady === true", timeout=timeout_ms)

    # Wait until every visible chart container inside the active panel has a rendered non-zero canvas
    page.wait_for_function(
        """(tid) => {
            const panel = document.getElementById('tab-' + tid);
            if (!panel || !panel.classList.contains('active')) return false;
            const boxes = Array.from(panel.querySelectorAll('.chart-box'));
            for (const box of boxes) {
                const canvas = box.querySelector('canvas');
                if (!canvas || canvas.width === 0 || canvas.height === 0) return false;
            }
            return true;
        }""",
        arg=tab_id,
        timeout=timeout_ms,
    )

    # Flush 2 animation frames + brief GPU/SwiftShader settle
    page.evaluate(
        "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
    )
    page.wait_for_timeout(450)


def _select_region(page, region_id: str, timeout_ms: int = 20000) -> None:
    btn = page.locator(f'button.region-pill[data-region="{region_id}"]')
    if btn.count() == 0:
        raise RuntimeError(f"Кнопка региона '{region_id}' не найдена в интерфейсе")
    with page.expect_response(
        lambda resp: f"/api/regions/{region_id}/compare-2026" in resp.url and resp.status == 200,
        timeout=timeout_ms,
    ):
        btn.click()
    page.wait_for_load_state("networkidle", timeout=timeout_ms)
    page.wait_for_function("() => window.__mapReady === true", timeout=timeout_ms)
    page.wait_for_timeout(400)


def capture(
    url: str,
    out_dir: Path = DEFAULT_SCREENS_DIR,
    both_regions: bool = True,
    allow_errors: bool = False,
) -> list[tuple[Path, str | None]]:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[tuple[Path, str | None]] = []
    page_errors: list[str] = []
    console_errors: list[str] = []
    http_errors: list[str] = []

    target_url = _with_capture_param(url)

    with sync_playwright() as p:
        browser = _launch_browser(p)
        try:
            context = browser.new_context(
                viewport={"width": 1920, "height": 1080},
                device_scale_factor=1,
            )
            page = context.new_page()

            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on(
                "response",
                lambda resp: (
                    http_errors.append(f"HTTP {resp.status} {resp.url}")
                    if resp.status >= 400
                    else None
                ),
            )

            page.goto(target_url, wait_until="networkidle", timeout=25000)
            _wait_for_render_ready(page, "forecast")

            # 1. Default region (Yakutia): all 4 screens full-page
            for tab_id, fname, marker in PRIMARY_TABS:
                btn = page.locator(f'button.tab[data-tab="{tab_id}"]')
                if btn.count() == 0:
                    raise RuntimeError(f"Вкладка '{tab_id}' не найдена")
                btn.click()
                _wait_for_render_ready(page, tab_id)
                out_path = out_dir / fname
                page.screenshot(path=str(out_path), full_page=True)
                print(f"[OK] {out_path}")
                results.append((out_path, marker))

            # 2. Second region (Evenkia): forecast + reroute + compare full-page
            if both_regions:
                # Switch back to forecast tab first so map WebGL settles cleanly
                page.locator('button.tab[data-tab="forecast"]').click()
                _select_region(page, "evenkia_2026")
                for tab_id, fname, marker in EVENKIA_TABS:
                    page.locator(f'button.tab[data-tab="{tab_id}"]').click()
                    _wait_for_render_ready(page, tab_id)
                    out_path = out_dir / fname
                    page.screenshot(path=str(out_path), full_page=True)
                    print(f"[OK] {out_path}")
                    results.append((out_path, marker))
        finally:
            browser.close()

    total_errs = len(page_errors) + len(console_errors) + len(http_errors)
    if total_errs > 0:
        print("\n[ERROR] Обнаружены ошибки при снятии скриншотов:", file=sys.stderr)
        for e in page_errors:
            print(f"  pageerror: {e}", file=sys.stderr)
        for e in console_errors:
            print(f"  console.error: {e}", file=sys.stderr)
        for e in http_errors:
            print(f"  http: {e}", file=sys.stderr)
        if not allow_errors:
            raise SystemExit(1)

    return results


def inject_into_deck(items: list[tuple[Path, str | None]]) -> None:
    html = DECK_PATH.read_text(encoding="utf-8")
    replaced_count = 0
    for img_path, marker in items:
        if not marker or not img_path.exists():
            continue
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        img_tag = (
            f'<img src="data:image/png;base64,{b64}" '
            f'style="width:100%;max-height:56vh;object-fit:contain;border-radius:10px;border:1px solid #223557;background:#f6f8fb;" '
            f'alt="{img_path.stem}" />'
        )
        pattern = re.compile(
            r'<div class="screen-slot">\s*<strong>' + re.escape(marker) + r"</strong>.*?</div>",
            re.DOTALL,
        )
        html, n = pattern.subn(img_tag, html, count=1)
        if n == 0:
            print(f"[WARN] Плейсхолдер не найден в {DECK_PATH.name}: {marker}", file=sys.stderr)
        else:
            replaced_count += n

    if replaced_count == 0:
        raise RuntimeError("Ни один плейсхолдер скриншота не был заменён в презентации")

    out_deck = ROOT / "pitch" / "deck_v2_with_screens.html"
    out_deck.write_text(html, encoding="utf-8", newline="\n")
    print(f"[OK] Собрана самодостаточная презентация ({replaced_count} экранов): {out_deck.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Скриншотер 4 экранов Северный завоз AI")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_SCREENS_DIR)
    ap.add_argument("--single-region", action="store_true", help="Снять только регион по умолчанию")
    ap.add_argument("--allow-errors", action="store_true", help="Не завершать с ошибкой при console/HTTP ошибках")
    ap.add_argument("--inject", action="store_true", help="Вшить скриншоты в pitch/deck_v2_with_screens.html")
    args = ap.parse_args()
    items = capture(
        args.url,
        out_dir=args.out_dir,
        both_regions=not args.single_region,
        allow_errors=args.allow_errors,
    )
    if args.inject:
        inject_into_deck(items)


if __name__ == "__main__":
    main()
