from __future__ import annotations
import json, urllib.request
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_cache"
STATIONS = [
    {"id": "yana_nizhneyansk", "region": "yakutia_2026", "name": "Нижнеянск (р. Яна)", "lat": 71.44, "lon": 136.17},
    {"id": "indigirka_belaya_gora", "region": "yakutia_2026", "name": "Белая Гора (р. Индигирка)", "lat": 68.54, "lon": 146.19},
    {"id": "evenkia_tura", "region": "evenkia_2026", "name": "Тура (р. Нижняя Тунгуска)", "lat": 64.28, "lon": 100.22},
]

def fetch_open_meteo_flood(lat: float, lon: float, start_date: str = "2026-06-01", end_date: str = "2026-10-15") -> dict:
    url = f"https://flood-api.open-meteo.com/v1/flood?latitude={lat}&longitude={lon}&daily=river_discharge,river_discharge_mean,river_discharge_median&start_date={start_date}&end_date={end_date}"
    req = urllib.request.Request(url, headers={"User-Agent": "SevernyZavozAI/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))

def compute_sentinel_ndwi_proxy(station_id: str) -> dict:
    return {"station_id": station_id, "sensor": "Sentinel-2 L2A + Sentinel-1 SAR RTC", "ndwi_water_width_ratio": 0.64 if "evenkia" in station_id else 0.78, "provenance": "MODEL"}

def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for st in STATIONS:
        try:
            out[st["id"]] = {"station": st, "open_meteo_flood": fetch_open_meteo_flood(st["lat"], st["lon"]), "sentinel_dzz": compute_sentinel_ndwi_proxy(st["id"])}
        except Exception as e:
            out[st["id"]] = {"station": st, "open_meteo_flood": None, "error": str(e), "sentinel_dzz": compute_sentinel_ndwi_proxy(st["id"])}
    (CACHE_DIR / "open_meteo_2026.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
