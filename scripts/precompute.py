from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.forecast_model import build_region_forecast
from solver.models import RerouteRequest, to_dict
from solver.optimizer import compare_2026_retrospective, compute_counterfactuals


def _load_regions() -> dict[str, dict]:
    raw = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
    return {r["region_id"]: r for r in raw["regions"]}


def _atomic_write_utf8_lf(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp.write(payload)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def build_precomputed_snapshot() -> dict:
    snap: dict = {}
    for rid, region in _load_regions().items():
        fc = build_region_forecast(region, water_drop_cm=0)
        cmp = compare_2026_retrospective(region)
        default_cf = to_dict(
            compute_counterfactuals(
                region,
                RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline"),
                forecast=fc,
            )
        )
        snap[rid] = {
            "forecast": fc,
            "compare_2026": cmp,
            "default_counterfactuals": default_cf,
        }
    return snap


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Precompute offline forecast & solver snapshot.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that data/precomputed_2026.json matches current output without writing.",
    )
    parser.add_argument(
        "--skip-openapi",
        action="store_true",
        help="Skip writing docs/api/openapi.json (only write/check data/precomputed_2026.json).",
    )
    args = parser.parse_args(argv)

    precomp_path = ROOT / "data" / "precomputed_2026.json"
    precomp_text = json.dumps(build_precomputed_snapshot(), ensure_ascii=False, indent=2) + "\n"

    if args.check:
        if not precomp_path.exists():
            print(f"[FAIL] Missing {precomp_path}", file=sys.stderr)
            return 1
        existing = precomp_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing != precomp_text:
            print("[FAIL] data/precomputed_2026.json is out of date. Run python scripts/precompute.py.", file=sys.stderr)
            return 1
        print("[OK] data/precomputed_2026.json is up to date.")
        return 0

    _atomic_write_utf8_lf(precomp_path, precomp_text)

    if not args.skip_openapi:
        from backend.main import app

        api_path = ROOT / "docs" / "api" / "openapi.json"
        api_text = json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n"
        _atomic_write_utf8_lf(api_path, api_text)
        print("[OK] data/precomputed_2026.json & docs/api/openapi.json")
    else:
        print("[OK] data/precomputed_2026.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
