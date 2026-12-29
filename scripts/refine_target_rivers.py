"""One-off offline generator of the surveyed target-river centrelines (not used at runtime).

Downloads the main-stem waterway relations of the Yana, Indigirka, Lower Tunguska and Kolyma,
stitches their ways into one continuous line per river (oriented source -> mouth), simplifies it
and writes ``frontend/public/map/rivers_target.geojson``. The first part of every MultiLineString
is the navigable main stem — the vehicle animation travels along it.

Data: © OpenStreetMap contributors, Open Database License (ODbL).

Usage::

    python scripts/refine_target_rivers.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend" / "static_app" / "map" / "rivers_target.geojson"
CACHE = ROOT / "data" / "raw_cache" / "rivers"
API = "https://api.openstreetmap.org/api/0.6/relation/{rid}/full.json"
USER_AGENT = "arctic-tile-builder/1.0"
ATTRIBUTION = "© OpenStreetMap contributors (ODbL)"

# relation id, english name, russian name, region id
RIVERS: tuple[tuple[int, str, str, str], ...] = (
    (173183, "Lower Tunguska", "Нижняя Тунгуска", "evenkia_2026"),
    (170226, "Indigirka", "Индигирка", "yakutia_2026"),
    (176123, "Yana", "Яна", "yakutia_2026"),
    (170956, "Kolyma", "Колыма", "kolyma_2026"),
)

Point = tuple[float, float]


def fetch_relation(rid: int) -> dict:
    cached = CACHE / f"rel_{rid}.json"
    if not cached.is_file():
        req = urllib.request.Request(API.format(rid=rid), headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=240) as resp:
            payload = resp.read()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(payload)
        time.sleep(2.0)
    return json.loads(cached.read_text(encoding="utf-8"))


def km(a: Point, b: Point) -> float:
    k = math.cos(math.radians((a[1] + b[1]) / 2))
    return math.hypot((a[0] - b[0]) * k, a[1] - b[1]) * 111.2


def length_km(line: list[Point]) -> float:
    return sum(km(a, b) for a, b in zip(line, line[1:]))


def stitch(ways: list[list[int]]) -> list[list[int]]:
    """Merges ways that meet end-to-end (degree-2 joints only) into continuous chains."""
    segs = [list(w) for w in ways]
    while True:
        ends: dict[int, list[int]] = defaultdict(list)
        for i, seg in enumerate(segs):
            ends[seg[0]].append(i)
            ends[seg[-1]].append(i)
        joint = next(((n, ids) for n, ids in ends.items() if len(ids) == 2 and ids[0] != ids[1]), None)
        if joint is None:
            return segs
        node, (i, j) = joint
        a = segs[i] if segs[i][-1] == node else segs[i][::-1]
        b = segs[j] if segs[j][0] == node else segs[j][::-1]
        segs = [s for k, s in enumerate(segs) if k not in (i, j)]
        segs.append(a + b[1:])


def simplify(line: list[Point], tolerance_m: float) -> list[Point]:
    """Iterative Douglas-Peucker on a local equirectangular metre grid."""
    if len(line) < 3:
        return line
    keep = [False] * len(line)
    keep[0] = keep[-1] = True
    stack = [(0, len(line) - 1)]
    while stack:
        lo, hi = stack.pop()
        k = math.cos(math.radians((line[lo][1] + line[hi][1]) / 2)) * 111_200
        ax, ay = line[lo][0] * k, line[lo][1] * 111_200
        dx, dy = line[hi][0] * k - ax, line[hi][1] * 111_200 - ay
        norm = dx * dx + dy * dy
        worst, index = 0.0, -1
        for i in range(lo + 1, hi):
            px, py = line[i][0] * k - ax, line[i][1] * 111_200 - ay
            t = 0.0 if norm == 0 else max(0.0, min(1.0, (px * dx + py * dy) / norm))
            d = math.hypot(px - t * dx, py - t * dy)
            if d > worst:
                worst, index = d, i
        if worst > tolerance_m and index > 0:
            keep[index] = True
            stack.extend(((lo, index), (index, hi)))
    return [p for p, k_ in zip(line, keep) if k_]


def build_feature(rid: int, name: str, river_ru: str, region_id: str, tolerance_m: float, side_km: float) -> dict:
    elements = fetch_relation(rid)["elements"]
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
    ways = {e["id"]: e["nodes"] for e in elements if e["type"] == "way"}
    relation = next(e for e in elements if e["type"] == "relation" and e["id"] == rid)

    def lines_for(role: str) -> list[list[Point]]:
        members = [ways[m["ref"]] for m in relation["members"] if m["type"] == "way" and m.get("role") == role]
        lines = [[nodes[n] for n in chain] for chain in stitch(members)]
        return sorted(lines, key=length_km, reverse=True)

    main = lines_for("main_stream")
    if not main:
        raise SystemExit(f"{name}: relation {rid} has no main stem")
    stem = main[0]
    # Orient source -> mouth: the Lower Tunguska flows west, the other three flow north.
    if name == "Lower Tunguska":
        if stem[0][0] < stem[-1][0]:
            stem = stem[::-1]
    elif stem[0][1] > stem[-1][1]:
        stem = stem[::-1]
    parts = [stem] + [line for line in main[1:] + lines_for("side_stream") if length_km(line) >= side_km]
    coords = [[[round(x, 5), round(y, 5)] for x, y in simplify(p, tolerance_m)] for p in parts]
    print(f"  {name}: main stem {length_km(stem):.0f} km, {len(coords)} part(s), {sum(map(len, coords))} vertices")
    return {
        "type": "Feature",
        "properties": {"name": name, "river_ru": river_ru, "region_id": region_id},
        "geometry": {"type": "MultiLineString", "coordinates": coords},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tolerance-m", type=float, default=70.0, help="simplification tolerance in metres")
    ap.add_argument("--side-km", type=float, default=10.0, help="shortest side channel worth drawing")
    args = ap.parse_args()
    features = [build_feature(*river, args.tolerance_m, args.side_km) for river in RIVERS]
    collection = {"type": "FeatureCollection", "attribution": ATTRIBUTION, "features": features}
    OUT.write_text(json.dumps(collection, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Done: {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
