"""
Автоматический скриншотер 4 экранов жюри.
Снимает 4 экрана React 19 интерфейса в 1920x1080 -> pitch/screens/screen1..4.png
и при флаге --inject вшивает их в pitch/deck_v2_with_screens.html как base64 (100% офлайн HTML).

Поддерживает два движка:
  1. Playwright (основной — использует Playwright Chromium или системный Chrome/Chromium).
  2. Встроенный zero-dependency Chrome Headless CDP fallback (stdlib Python + системный Chrome),
     если пакет playwright не установлен на машине.

Примеры запуска:
    python scripts/capture_screens.py --auto-server
    python scripts/capture_screens.py --url http://127.0.0.1:8011 --out-dir pitch/screens
    python scripts/capture_screens.py --url http://127.0.0.1:8011 --region evenkia_2026 --inject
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
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCREENS_DIR = ROOT / "pitch" / "screens"
DECK_PATH = ROOT / "pitch" / "deck_v1.html"

TABS = [
    ("forecast", "screen1_forecast.png", "[ЭКРАН 1 — Вставить скрин 1920×1080 к Сб вечер]"),
    ("reroute", "screen2_reroute.png", "[ЭКРАН 2 — Вставить скрин 1920×1080 к Сб вечер]"),
    ("compare", "screen3_compare.png", "[ЭКРАН 3 — Вставить скрин 1920×1080 к Сб вечер]"),
    ("contract", "screen4_contract.png", "[ЭКРАН 4 — Вставить скрин 1920×1080 к Сб вечер]"),
]


def _find_chrome_binary() -> str | None:
    for name in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
    ):
        found = shutil.which(name)
        if found:
            return found
    for candidate in (
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if Path(candidate).exists():
            return candidate
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _url_healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/health", timeout=1.5) as r:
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
    deadline = time.monotonic() + 20.0
    url = f"http://127.0.0.1:{port}"
    while time.monotonic() < deadline:
        if _url_healthy(url):
            return proc
        if proc.poll() is not None:
            raise RuntimeError("Локальный uvicorn завершился до старта.")
        time.sleep(0.25)
    proc.terminate()
    raise RuntimeError(f"Сервер на {url} не ответил за 20 с.")


def _capture_with_playwright(
    url: str,
    out_dir: Path,
    width: int,
    height: int,
    region: str,
    theme: str,
) -> list[tuple[Path, str]]:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[tuple[Path, str]] = []
    chrome_bin = _find_chrome_binary()

    with sync_playwright() as p:
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": [
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
            ],
        }
        try:
            browser = p.chromium.launch(**launch_kwargs)
        except Exception:
            if not chrome_bin:
                raise
            launch_kwargs["executable_path"] = chrome_bin
            browser = p.chromium.launch(**launch_kwargs)

        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
        page.goto(url, wait_until="networkidle", timeout=30000)
        page.evaluate(
            """(th) => {
                document.documentElement.setAttribute('data-theme', th);
                try { localStorage.setItem('sz-theme', th); } catch {}
            }""",
            theme,
        )
        page.wait_for_selector("canvas.maplibregl-canvas, .panel-dock", timeout=15000)
        page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")

        if region != "yakutia_2026":
            reg_btn = page.locator(f'button[data-region="{region}"]')
            if reg_btn.count() > 0:
                reg_btn.first.click()
                page.wait_for_timeout(1200)
        else:
            page.wait_for_timeout(1200)

        for tab_id, fname, marker in TABS:
            btn = page.locator(f'button[data-tab="{tab_id}"]')
            if btn.count() > 0:
                btn.first.click()
                page.evaluate(
                    "() => { const el = document.querySelector('.dock-scroll'); if (el) el.scrollTop = 0; }"
                )
                page.wait_for_timeout(900)
            out_path = out_dir / fname
            page.screenshot(path=str(out_path), full_page=False)
            print(f"[OK][playwright] {out_path} ({width}x{height})")
            results.append((out_path, marker))

        browser.close()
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
    region: str,
    theme: str,
) -> list[tuple[Path, str]]:
    chrome_bin = _find_chrome_binary()
    if not chrome_bin:
        raise RuntimeError(
            "Не найдены ни playwright, ни системный Chrome/Chromium. "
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
    results: list[tuple[Path, str]] = []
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

        # Wait for map canvas, KPI grid and web fonts
        ready_deadline = time.monotonic() + 20.0
        while time.monotonic() < ready_deadline:
            res = cdp.call(
                "Runtime.evaluate",
                {
                    "expression": (
                        "Boolean(document.querySelector('canvas.maplibregl-canvas') "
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
                    try {{ localStorage.setItem('sz-theme', {json.dumps(theme)}); }} catch {{}}
                    if (document.fonts) await document.fonts.ready;
                    return true;
                }})()
                """,
                "awaitPromise": True,
                "returnByValue": True,
            },
        )

        if region != "yakutia_2026":
            cdp.call(
                "Runtime.evaluate",
                {
                    "expression": f"document.querySelector('button[data-region={json.dumps(region)}]')?.click()",
                    "returnByValue": True,
                },
            )
        time.sleep(1.5)

        for tab_id, fname, marker in TABS:
            cdp.call(
                "Runtime.evaluate",
                {
                    "expression": f"""
                    (() => {{
                        const btn = document.querySelector('button[data-tab={json.dumps(tab_id)}]');
                        if (btn) btn.click();
                        const sc = document.querySelector('.dock-scroll');
                        if (sc) sc.scrollTop = 0;
                        return Boolean(btn);
                    }})()
                    """,
                    "returnByValue": True,
                },
            )
            time.sleep(1.0)
            shot = cdp.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
            out_path = out_dir / fname
            out_path.write_bytes(base64.b64decode(shot["data"]))
            print(f"[OK][chrome-cdp] {out_path} ({width}x{height})")
            results.append((out_path, marker))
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
) -> list[tuple[Path, str]]:
    if engine == "playwright":
        return _capture_with_playwright(url, out_dir, width, height, region, theme)
    if engine == "cdp":
        return _capture_with_chrome_cdp(url, out_dir, width, height, region, theme)

    try:
        import playwright  # noqa: F401

        return _capture_with_playwright(url, out_dir, width, height, region, theme)
    except Exception:
        return _capture_with_chrome_cdp(url, out_dir, width, height, region, theme)


def inject_into_deck(items: list[tuple[Path, str]]) -> None:
    html = DECK_PATH.read_text(encoding="utf-8")
    for img_path, marker in items:
        if not img_path.exists():
            continue
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        img_tag = (
            f'<img src="data:image/png;base64,{b64}" '
            f'style="width:100%;border-radius:8px;border:1px solid #d0d7de;" alt="{img_path.stem}" />'
        )
        pattern = re.compile(
            r'<div class="screen-slot">\s*<strong>' + re.escape(marker) + r"</strong>.*?</div>",
            re.DOTALL,
        )
        html = pattern.sub(img_tag, html, count=1)
    out_deck = ROOT / "pitch" / "deck_v2_with_screens.html"
    out_deck.write_text(html, encoding="utf-8", newline="\n")
    print(f"[OK] Собрана самодостаточная презентация: {out_deck.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Авто-скриншотер 4 экранов Северный завоз AI (1920x1080)")
    ap.add_argument("--url", default="http://127.0.0.1:8011", help="URL работающего FastAPI приложения")
    ap.add_argument("--auto-server", action="store_true", help="Поднять локальный uvicorn автоматически")
    ap.add_argument("--out-dir", type=Path, default=SCREENS_DIR, help="Папка вывода PNG (по умолчанию pitch/screens)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--region", default="yakutia_2026", choices=["yakutia_2026", "evenkia_2026"])
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    ap.add_argument("--engine", default="auto", choices=["auto", "playwright", "cdp"])
    ap.add_argument("--inject", action="store_true", help="Вшить PNG как base64 в pitch/deck_v2_with_screens.html")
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
