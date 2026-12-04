"""
Автоматический скриншотер 4 экранов жюри (паттерн GoatWhistle scripts/shots.ts).
Снимает 4 экрана интерфейса в 1920x1080 -> pitch/screens/screen1..4.png
и при флаге --inject вшивает их прямо в pitch/deck_v1.html как base64 (100% офлайн HTML!).

Запуск:
    pip install playwright && playwright install chromium
    python scripts/capture_screens.py --url http://127.0.0.1:8000 --inject
"""

from __future__ import annotations

import argparse
import base64
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCREENS_DIR = ROOT / "pitch" / "screens"
DECK_PATH = ROOT / "pitch" / "deck_v1.html"

TABS = [
    ("forecast", "screen1_forecast.png", "[ЭКРАН 1 — Вставить скрин 1920×1080 к Сб вечер]"),
    ("reroute", "screen2_reroute.png", "[ЭКРАН 2 — Вставить скрин 1920×1080 к Сб вечер]"),
    ("compare", "screen3_compare.png", "[ЭКРАН 3 — Вставить скрин 1920×1080 к Сб вечер]"),
    ("contract", "screen4_contract.png", "[ЭКРАН 4 — Вставить скрин 1920×1080 к Сб вечер]"),
]


def capture(url: str) -> list[tuple[Path, str]]:
    from playwright.sync_api import sync_playwright

    SCREENS_DIR.mkdir(parents=True, exist_ok=True)
    results: list[tuple[Path, str]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.goto(url, wait_until="networkidle", timeout=20000)
        for tab_id, fname, marker in TABS:
            btn = page.locator(f'button.tab[data-tab="{tab_id}"]')
            if btn.count() > 0:
                btn.click()
                page.wait_for_timeout(600)
            out_path = SCREENS_DIR / fname
            page.screenshot(path=str(out_path), full_page=False)
            print(f"[OK] {out_path.relative_to(ROOT)}")
            results.append((out_path, marker))
        browser.close()
    return results


def inject_into_deck(items: list[tuple[Path, str]]) -> None:
    html = DECK_PATH.read_text(encoding="utf-8")
    for img_path, marker in items:
        if not img_path.exists():
            continue
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        img_tag = f'<img src="data:image/png;base64,{b64}" style="width:100%;border-radius:10px;border:1px solid #223557;" alt="{img_path.stem}" />'
        pattern = re.compile(r'<div class="screen-slot">\s*<strong>' + re.escape(marker) + r'</strong>.*?</div>', re.DOTALL)
        html = pattern.sub(img_tag, html, count=1)
    out_deck = ROOT / "pitch" / "deck_v2_with_screens.html"
    out_deck.write_text(html, encoding="utf-8", newline="\n")
    print(f"[OK] Собрана самодостаточная презентация: {out_deck.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--inject", action="store_true")
    args = ap.parse_args()
    items = capture(args.url)
    if args.inject:
        inject_into_deck(items)


if __name__ == "__main__":
    main()
