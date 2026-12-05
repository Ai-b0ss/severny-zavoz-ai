"""
Автоматический скриншотер 4 экранов React 19 интерфейса в разрешении 1920x1080.
Сохраняет 4 PNG в pitch/screens/ с проверкой отсутствия ошибок консоли и битых изображений.

Поддерживает два движка:
  1. Playwright (основной — использует Playwright Chromium или системный Chrome/Edge).
  2. Встроенный Chrome Headless CDP fallback (stdlib Python + системный Chrome/Edge),
     если пакет playwright не установлен на машине.

Примеры запуска:
    python scripts/capture_screens.py --auto-server
    python scripts/capture_screens.py --url http://127.0.0.1:18089 --out-dir pitch/screens
    python scripts/capture_screens.py --auto-server --preset tabs --region yakutia_2026
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCREENS_DIR = ROOT / "pitch" / "screens"
DECK_V1_PATH = ROOT / "pitch" / "deck_v1.html"


@dataclass(frozen=True)
class ShotSpec:
    shot_id: str
    filename: str
    region: str
    tab: str
    description: str
    map_mode: str | None = None
    scroll_selector: str | None = None
    scroll_top: int = 0
    wait_selector: str | None = None
    legacy_marker: str = ""


JURY_SHOTS: list[ShotSpec] = [
    ShotSpec(
        shot_id="overview_yakutia",
        filename="screen1_overview_yakutia.png",
        region="yakutia_2026",
        tab="forecast",
        map_mode="План 411-ФЗ",
        scroll_top=0,
        wait_selector='[data-testid="draft-cross-section"]',
        description="Якутия: ГИС-карта, прогноз глубин и профиль осадки",
        legacy_marker="[ЭКРАН 1 — Вставить скрин 1920×1080 к Сб вечер]",
    ),
    ShotSpec(
        shot_id="evenkia_sentinel",
        filename="screen2_evenkia_sentinel.png",
        region="evenkia_2026",
        tab="forecast",
        map_mode="Факт 2026",
        scroll_selector='[data-testid="sentinel-evenkia-card"]',
        wait_selector='[data-testid="sentinel-evenkia-card"]',
        description="Эвенкия: карта Нижней Тунгуски и интерактивный ДЗЗ Sentinel-2",
        legacy_marker="[ЭКРАН 2 — Вставить скрин 1920×1080 к Сб вечер]",
    ),
    ShotSpec(
        shot_id="milp_reroute",
        filename="screen3_milp_reroute.png",
        region="yakutia_2026",
        tab="reroute",
        map_mode="План 411-ФЗ",
        scroll_top=0,
        wait_selector=".kpi-grid",
        description="MILP-солвер 411-ФЗ: DecisionProof, теневые цены, контрфакты и HITL",
        legacy_marker="[ЭКРАН 3 — Вставить скрин 1920×1080 к Сб вечер]",
    ),
    ShotSpec(
        shot_id="evenkia_compare",
        filename="screen4_evenkia_compare.png",
        region="evenkia_2026",
        tab="compare",
        map_mode="Сравнение",
        scroll_top=0,
        wait_selector="table.data-table",
        description="Эвенкия: ретроспектива 57 авиарейсов и Waterfall экономии",
        legacy_marker="[ЭКРАН 4 — Вставить скрин 1920×1080 к Сб вечер]",
    ),
]


def _build_tab_shots(region: str) -> list[ShotSpec]:
    return [
        ShotSpec(
            shot_id="forecast",
            filename="screen1_forecast.png",
            region=region,
            tab="forecast",
            description="Экран 1: прогноз глубин и профиль осадки",
            legacy_marker="[ЭКРАН 1 — Вставить скрин 1920×1080 к Сб вечер]",
        ),
        ShotSpec(
            shot_id="reroute",
            filename="screen2_reroute.png",
            region=region,
            tab="reroute",
            description="Экран 2: корректировка 411-ФЗ и контрфакты",
            legacy_marker="[ЭКРАН 2 — Вставить скрин 1920×1080 к Сб вечер]",
        ),
        ShotSpec(
            shot_id="compare",
            filename="screen3_compare.png",
            region=region,
            tab="compare",
            description="Экран 3: ретроспектива 2026 и Waterfall",
            legacy_marker="[ЭКРАН 3 — Вставить скрин 1920×1080 к Сб вечер]",
        ),
        ShotSpec(
            shot_id="contract",
            filename="screen4_contract.png",
            region=region,
            tab="contract",
            description="Экран 4: открытый контракт обмена и валидатор",
            legacy_marker="[ЭКРАН 4 — Вставить скрин 1920×1080 к Сб вечер]",
        ),
    ]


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
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/health", timeout=2.0) as r:
            return r.status == 200
    except Exception:
        return False


def _start_local_server(port: int) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 25.0
    url = f"http://127.0.0.1:{port}"
    while time.monotonic() < deadline:
        if _url_healthy(url):
            return proc
        if proc.poll() is not None:
            raise RuntimeError("Локальный uvicorn завершился до старта.")
        time.sleep(0.25)
    proc.terminate()
    raise RuntimeError(f"Сервер на {url} не ответил за 25 с.")


def _capture_with_playwright(
    url: str,
    out_dir: Path,
    width: int,
    height: int,
    shots: list[ShotSpec],
    theme: str,
    dock_width: int,
) -> list[tuple[Path, ShotSpec]]:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[tuple[Path, ShotSpec]] = []
    chrome_bin = _find_chrome_binary()
    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as p:
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": [
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--no-sandbox",
            ],
        }
        try:
            browser = p.chromium.launch(**launch_kwargs)
        except Exception:
            if not chrome_bin:
                raise
            launch_kwargs["executable_path"] = chrome_bin
            browser = p.chromium.launch(**launch_kwargs)

        context = browser.new_context(
            viewport={"width": width, "height": height},
            device_scale_factor=1,
        )
        context.add_init_script(
            f"""
            try {{
                localStorage.setItem('sz-theme', {json.dumps(theme)});
                localStorage.setItem('sz-dock-width', {json.dumps(str(dock_width))});
            }} catch {{}}
            """
        )
        page = context.new_page()
        bad_responses: list[str] = []
        page.on(
            "response",
            lambda r: bad_responses.append(f"{r.status} {r.url}")
            if r.status >= 400 and not r.url.rstrip("/").endswith("/favicon.ico")
            else None,
        )
        page.on(
            "console",
            lambda msg: console_errors.append(f"{msg.type}: {msg.text}")
            if msg.type == "error"
            and "favicon.ico" not in msg.text
            and not (
                "status of 404" in msg.text
                and not bad_responses
            )
            else None,
        )
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))

        page.goto(url, wait_until="networkidle", timeout=30000)
        page.evaluate(
            """(th) => {
                document.documentElement.setAttribute('data-theme', th);
                try { localStorage.setItem('sz-theme', th); } catch {}
            }""",
            theme,
        )
        page.wait_for_selector("canvas.maplibregl-canvas, .map-fallback, .panel-dock", timeout=20000)
        page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
        page.wait_for_timeout(1200)

        current_region = "yakutia_2026"
        for spec in shots:
            if spec.region != current_region:
                reg_btn = page.locator(f'button[data-region="{spec.region}"]')
                if reg_btn.count() == 0:
                    raise RuntimeError(f"Кнопка региона {spec.region!r} не найдена в DOM")
                reg_btn.first.click()
                current_region = spec.region
                page.wait_for_load_state("networkidle")
                page.wait_for_timeout(1200)

            tab_btn = page.locator(f'button[data-tab="{spec.tab}"]')
            if tab_btn.count() == 0:
                raise RuntimeError(f"Кнопка вкладки {spec.tab!r} не найдена в DOM")
            tab_btn.first.click()
            page.wait_for_load_state("networkidle")

            if spec.map_mode:
                mode_btn = page.locator("div[aria-label='Режим карты'] button", has_text=spec.map_mode)
                if mode_btn.count() > 0:
                    mode_btn.first.click()

            # Ensure any PanelSkeleton loading placeholder has disappeared before capturing
            page.wait_for_function(
                "() => !document.querySelector('.panel-skeleton')",
                timeout=15000,
            )

            if spec.wait_selector:
                try:
                    page.wait_for_selector(spec.wait_selector, timeout=10000)
                except Exception as exc:
                    raise RuntimeError(
                        f"Не дождались элемента {spec.wait_selector!r} для кадра {spec.shot_id}: {exc}"
                    ) from exc

            # Wait for all images inside the page to finish loading cleanly
            broken_imgs = page.evaluate(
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
            if broken_imgs:
                raise RuntimeError(f"Обнаружены битые изображения на кадре {spec.shot_id}: {broken_imgs}")

            if spec.scroll_selector:
                page.evaluate(
                    """(sel) => {
                        const container = document.querySelector('.dock-scroll');
                        const target = document.querySelector(sel);
                        if (container && target) {
                            const cRect = container.getBoundingClientRect();
                            const tRect = target.getBoundingClientRect();
                            container.scrollTop = Math.max(0, container.scrollTop + (tRect.top - cRect.top) - 10);
                        }
                    }""",
                    spec.scroll_selector,
                )
            else:
                page.evaluate(
                    "(top) => { const el = document.querySelector('.dock-scroll'); if (el) el.scrollTop = top; }",
                    spec.scroll_top,
                )

            page.wait_for_timeout(1000)
            out_path = out_dir / spec.filename
            page.screenshot(path=str(out_path), full_page=False)
            print(f"[OK][playwright] {out_path} ({width}x{height}) — {spec.description}")
            results.append((out_path, spec))

        browser.close()

    if bad_responses:
        raise RuntimeError(f"Обнаружены ошибочные HTTP-ответы: {bad_responses}")
    if page_errors:
        raise RuntimeError(f"Обнаружены неперехваченные ошибки страницы: {page_errors}")
    if console_errors:
        raise RuntimeError(f"Обнаружены console.error в браузере: {console_errors}")
    return results


class _MiniCDP:
    """Minimal stdlib RFC-6455 WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str) -> None:
        m = re.match(r"^ws://([^:/]+):(\d+)(/.*)$", ws_url)
        if not m:
            raise ValueError(f"Unsupported ws_url: {ws_url}")
        host, port_s, path = m.group(1), m.group(2), m.group(3)
        self.sock = socket.create_connection((host, int(port_s)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port_s}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP handshake failed")
            resp += chunk
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected.encode("ascii") not in resp:
            raise ConnectionError("Invalid WebSocket accept header")
        self._buf = resp.split(b"\r\n\r\n", 1)[1]
        self._msg_id = 0

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("CDP socket closed")
            self._buf += chunk
        out = self._buf[:n]
        self._buf = self._buf[n:]
        return out

    def _send_text(self, payload: str) -> None:
        data = payload.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        n = len(data)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self.sock.sendall(bytes(header) + masked)

    def _recv_frame(self) -> tuple[int, bytes]:
        b1, b2 = self._recv_exact(2)
        opcode = b1 & 0x0F
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        if b2 & 0x80:
            mask = self._recv_exact(4)
            raw = self._recv_exact(length)
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(raw))
        else:
            payload = self._recv_exact(length)
        return opcode, payload

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._msg_id += 1
        mid = self._msg_id
        self._send_text(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            opcode, payload = self._recv_frame()
            if opcode == 0x8:
                raise ConnectionError("CDP closed by Chrome")
            if opcode != 0x1:
                continue
            msg = json.loads(payload.decode("utf-8"))
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result", {})

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def _capture_with_chrome_cdp(
    url: str,
    out_dir: Path,
    width: int,
    height: int,
    shots: list[ShotSpec],
    theme: str,
    dock_width: int,
) -> list[tuple[Path, ShotSpec]]:
    chrome_bin = _find_chrome_binary()
    if not chrome_bin:
        raise RuntimeError(
            "Не найдены ни playwright, ни системный Chrome/Chromium/Edge. "
            "Установите: pip install playwright && playwright install chromium"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    cdp_port = _pick_free_port()
    profile_dir = tempfile.mkdtemp(prefix="sz-capture-chrome-")
    chrome_cmd = [
        chrome_bin,
        "--headless=new",
        f"--remote-debugging-port={cdp_port}",
        f"--user-data-dir={profile_dir}",
        f"--window-size={width},{height}",
        "--no-first-run",
        "--no-default-browser-check",
        "--hide-scrollbars",
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "about:blank",
    ]
    proc = subprocess.Popen(
        chrome_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    results: list[tuple[Path, ShotSpec]] = []
    cdp: _MiniCDP | None = None
    try:
        ws_url = ""
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1.0) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                page_targets = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if page_targets:
                    ws_url = page_targets[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.2)
        if not ws_url:
            raise RuntimeError("Headless Chrome не открыл CDP endpoint.")

        cdp = _MiniCDP(ws_url)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
        )
        cdp.call("Page.navigate", {"url": url})

        ready_deadline = time.monotonic() + 20.0
        while time.monotonic() < ready_deadline:
            res = cdp.call(
                "Runtime.evaluate",
                {
                    "expression": (
                        "Boolean((document.querySelector('canvas.maplibregl-canvas') || document.querySelector('.map-fallback')) "
                        "&& document.querySelector('button[data-tab=\"forecast\"]') "
                        "&& document.querySelector('.kpi-grid'))"
                    ),
                    "returnByValue": True,
                },
            )
            if res.get("result", {}).get("value") is True:
                break
            time.sleep(0.25)

        cdp.call(
            "Runtime.evaluate",
            {
                "expression": f"""
                (async () => {{
                    document.documentElement.setAttribute('data-theme', {json.dumps(theme)});
                    try {{
                        localStorage.setItem('sz-theme', {json.dumps(theme)});
                        localStorage.setItem('sz-dock-width', {json.dumps(str(dock_width))});
                    }} catch {{}}
                    const sh = document.querySelector('.shell');
                    if (sh) sh.style.setProperty('--dock-width', '{dock_width}px');
                    if (document.fonts) await document.fonts.ready;
                    return true;
                }})()
                """,
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
        time.sleep(1.2)

        current_region = "yakutia_2026"
        for spec in shots:
            if spec.region != current_region:
                cdp.call(
                    "Runtime.evaluate",
                    {
                        "expression": f"document.querySelector('button[data-region={json.dumps(spec.region)}]')?.click()",
                        "returnByValue": True,
                    },
                )
                current_region = spec.region
                time.sleep(1.5)

            cdp.call(
                "Runtime.evaluate",
                {
                    "expression": f"""
                    (() => {{
                        const btn = document.querySelector('button[data-tab={json.dumps(spec.tab)}]');
                        if (btn) btn.click();
                        return Boolean(btn);
                    }})()
                    """,
                    "returnByValue": True,
                },
            )
            time.sleep(1.0)
            if spec.scroll_selector:
                cdp.call(
                    "Runtime.evaluate",
                    {
                        "expression": f"""
                        (() => {{
                            const c = document.querySelector('.dock-scroll');
                            const t = document.querySelector({json.dumps(spec.scroll_selector)});
                            if (c && t) {{
                                const cr = c.getBoundingClientRect();
                                const tr = t.getBoundingClientRect();
                                c.scrollTop = Math.max(0, c.scrollTop + (tr.top - cr.top) - 10);
                            }}
                        }})()
                        """,
                        "returnByValue": True,
                    },
                )
            else:
                cdp.call(
                    "Runtime.evaluate",
                    {
                        "expression": f"(() => {{ const c = document.querySelector('.dock-scroll'); if (c) c.scrollTop = {spec.scroll_top}; }})()",
                        "returnByValue": True,
                    },
                )
            time.sleep(0.9)
            shot = cdp.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
            out_path = out_dir / spec.filename
            out_path.write_bytes(base64.b64decode(shot["data"]))
            print(f"[OK][chrome-cdp] {out_path} ({width}x{height}) — {spec.description}")
            results.append((out_path, spec))
    finally:
        if cdp is not None:
            cdp.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(profile_dir, ignore_errors=True)

    return results


def capture(
    url: str,
    out_dir: Path = SCREENS_DIR,
    width: int = 1920,
    height: int = 1080,
    region: str = "yakutia_2026",
    theme: str = "light",
    engine: str = "auto",
    preset: str = "jury",
    dock_width: int = 620,
) -> list[tuple[Path, ShotSpec]]:
    shots = JURY_SHOTS if preset == "jury" else _build_tab_shots(region)
    if engine == "playwright":
        return _capture_with_playwright(url, out_dir, width, height, shots, theme, dock_width)
    if engine == "cdp":
        return _capture_with_chrome_cdp(url, out_dir, width, height, shots, theme, dock_width)

    try:
        import playwright  # noqa: F401

        return _capture_with_playwright(url, out_dir, width, height, shots, theme, dock_width)
    except Exception as exc:
        print(f"[WARN] Playwright fallback to Chrome CDP ({exc})")
        return _capture_with_chrome_cdp(url, out_dir, width, height, shots, theme, dock_width)


def inject_into_deck(items: list[tuple[Path, ShotSpec]]) -> None:
    if not DECK_V1_PATH.is_file():
        return
    html = DECK_V1_PATH.read_text(encoding="utf-8")
    for img_path, spec in items:
        if not img_path.exists() or not spec.legacy_marker:
            continue
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        img_tag = (
            f'<img src="data:image/png;base64,{b64}" '
            f'style="width:100%;border-radius:8px;border:1px solid #d0d7de;" alt="{img_path.stem}" />'
        )
        pattern = re.compile(
            r'<div class="screen-slot">\s*<strong>' + re.escape(spec.legacy_marker) + r"</strong>.*?</div>",
            re.DOTALL,
        )
        html = pattern.sub(img_tag, html, count=1)
    out_deck = ROOT / "pitch" / "deck_v2_with_screens.html"
    out_deck.write_text(html, encoding="utf-8", newline="\n")
    print(f"[OK] Собрана презентация со скриншотами: {out_deck.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Авто-скриншотер 4 экранов Северный завоз AI (1920x1080)")
    ap.add_argument("--url", default="http://127.0.0.1:18089", help="URL работающего FastAPI приложения")
    ap.add_argument("--auto-server", action="store_true", help="Поднять локальный uvicorn автоматически")
    ap.add_argument("--out-dir", type=Path, default=SCREENS_DIR, help="Папка вывода PNG (по умолчанию pitch/screens)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--dock-width", type=int, default=620, help="Ширина правой панели аналитики (px)")
    ap.add_argument("--preset", default="jury", choices=["jury", "tabs"], help="Набор кадров (jury — 4 главных экрана)")
    ap.add_argument("--region", default="yakutia_2026", choices=["yakutia_2026", "evenkia_2026"])
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    ap.add_argument("--engine", default="auto", choices=["auto", "playwright", "cdp"])
    ap.add_argument("--inject", action="store_true", help="Вшить PNG в legacy deck_v2_with_screens.html")
    args = ap.parse_args()

    proc: subprocess.Popen[bytes] | None = None
    target_url = args.url
    try:
        if args.auto_server or not _url_healthy(target_url):
            port = _pick_free_port()
            target_url = f"http://127.0.0.1:{port}"
            print(f"[INFO] Поднимаю локальный FastAPI сервер на {target_url} ...")
            proc = _start_local_server(port)
        items = capture(
            url=target_url,
            out_dir=args.out_dir,
            width=args.width,
            height=args.height,
            region=args.region,
            theme=args.theme,
            engine=args.engine,
            preset=args.preset,
            dock_width=args.dock_width,
        )
        if args.inject:
            inject_into_deck(items)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    main()
