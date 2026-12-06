"""Офлайн-материализация дневного индекса Оперативного штаба: data/ops_materialized_2026.json.

Запуск: OFFLINE_MODE=1 python scripts/build_ops_materialized.py [--check]
Использует тот же ML v3 прогноз и rolling LP, что /compare-2026; внешних запросов нет.
Пересобирать после изменения данных, модели (переобучение) или solver/rolling.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OFFLINE_MODE", "1")

from backend.ops.materialized import MATERIALIZED_PATH, build_materialized  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Проверить, что файл совпадает с текущим расчётом")
    args = parser.parse_args(argv)
    regions = {r["region_id"]: r for r in json.loads((ROOT / "data" / "regions_2026.json").read_text("utf-8"))["regions"]}
    scrubber = json.loads((ROOT / "data" / "forecast_scrubber_2026.json").read_text("utf-8"))
    t0 = time.perf_counter()
    payload = build_materialized(regions, scrubber)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        current = MATERIALIZED_PATH.read_text("utf-8").replace("\r\n", "\n") if MATERIALIZED_PATH.exists() else ""
        if current != text:
            print("[FAIL] data/ops_materialized_2026.json устарел: запустите scripts/build_ops_materialized.py", file=sys.stderr)
            return 1
        print("[OK] data/ops_materialized_2026.json актуален")
        return 0
    tmp = MATERIALIZED_PATH.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, MATERIALIZED_PATH)
    print(f"[OK] {MATERIALIZED_PATH.relative_to(ROOT)} ({len(text.encode()) / 1e6:.2f} МБ) за {time.perf_counter() - t0:.1f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
