from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.main import _load_regions, app
from ml.forecast_model import build_region_forecast
from solver.optimizer import compare_2026_retrospective

def main() -> None:
    snap = {rid: {"forecast": build_region_forecast(r), "compare_2026": compare_2026_retrospective(r)} for rid, r in _load_regions().items()}
    (ROOT / "data" / "precomputed_2026.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
    api_dir = ROOT / "docs" / "api"; api_dir.mkdir(parents=True, exist_ok=True)
    (api_dir / "openapi.json").write_text(json.dumps(app.openapi(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] precomputed_2026.json & docs/api/openapi.json")

if __name__ == "__main__":
    main()
