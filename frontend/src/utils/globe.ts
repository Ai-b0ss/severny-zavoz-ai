/**
 * Globe → basin helpers for ArcticMap (MapLibre GL v5, 100% offline, zero dependencies).
 *
 * - projection / camera constants for the 3D Arctic globe entry
 * - geodesic densification for aviation corridors (great-circle arcs)
 * - navigation graticule (60/70/80°N + meridians) as GeoJSON
 * - comet-style line-gradient for MILP flow pulses
 * - QualityGovernor (FPS hysteresis → pixel ratio) and fatal-error classification
 * - orthographic projection for the no-WebGL SVG globe
 */

export const GLOBE_CAMERA = {
  center: [118, 68.5] as [number, number],
  zoom: 1.6,
  pitch: 0,
  bearing: 0,
};

/**
 * Globe ↔ basin threshold (Google Earth / MapLibre v5 "press-down" model):
 * the sphere flattens into the tactical 2D map once zoom reaches 2.35 and rolls back
 * into the globe when zooming out below 2.3 — a small hysteresis band so the dock and
 * HUD never flicker while the wheel hovers around the threshold.
 */
export const GLOBE_ENTER_ZOOM = 2.3;
export const GLOBE_EXIT_ZOOM = 2.35;

export function nextProjectionMode(prev: "globe" | "mercator", zoom: number): "globe" | "mercator" {
  if (prev === "globe") return zoom >= GLOBE_EXIT_ZOOM ? "mercator" : "globe";
  return zoom < GLOBE_ENTER_ZOOM ? "globe" : "mercator";
}

/**
 * Pure sphere below z2.3, unrolled to plain mercator by z3: scroll-zoom itself flattens the
 * globe into the tactical 2D map and rolls it back up on zoom-out. Region cameras (z ≥ 4.15)
 * stay pure mercator, so every existing fitBounds/flyTo frame is unchanged.
 */
export const GLOBE_PROJECTION = {
  type: ["interpolate", ["linear"], ["zoom"], GLOBE_ENTER_ZOOM, "vertical-perspective", 3, "mercator"],
} as const;

/** Calm idle rotation over the globe (earth3dmap-style, slower than amCharts' 12°/s). */
export const GLOBE_SPIN_DEG_PER_S = 5;
/** Idle time after the last interaction before the globe resumes spinning. */
export const GLOBE_SPIN_RESUME_MS = 7000;

/** Cubic Hermite smoothstep — no rubber-band tail at the end of a camera flight. */
export const smoothstep = (t: number): number => t * t * (3 - 2 * t);

/** Globe → basin descent timings (blueprint §D: 380–520 ms, curve 1.25, speed 1.85). */
export const GLOBE_DESCENT = { duration: 520, curve: 1.25, speed: 1.85 } as const;

/**
 * Horizon slant of a point on the globe as seen from the camera centre:
 * dot(nodeNormal, cameraDirection) ∈ [-1, 1]; 1 = straight below the camera, ≤ 0 = behind the limb.
 */
export function globeSlant(lon: number, lat: number, centerLon: number, centerLat: number): number {
  const p1 = lat * D2R;
  const p2 = centerLat * D2R;
  return Math.sin(p1) * Math.sin(p2) + Math.cos(p1) * Math.cos(p2) * Math.cos((lon - centerLon) * D2R);
}

/**
 * amCharts-style label budget: a label survives only if it faces the camera (slant > 0.18)
 * and its importance × slant, scaled by zoom, buys enough pixels for its text length.
 */
export function labelVisibleOnGlobe(label: string, importance: number, slant: number, zoom: number): boolean {
  if (slant <= 0.18) return false;
  const zoomScale = 2 ** zoom * 20;
  return Math.sqrt(Math.max(0, importance) * slant) * zoomScale >= label.length * 4.4;
}

/** Fallback beacon coordinates for basins that the API does not frame precisely. */
export const BASIN_BEACON_COORDS: Record<string, [number, number]> = {
  yakutia_2026: [141.0, 69.75],
  evenkia_2026: [100.22, 64.28],
  kolyma_2026: [155.5, 67.4],
};

/** Shortest signed longitude delta (never spin the long way around). */
export function shortestLonDelta(currentLon: number, targetLon: number): number {
  return ((((targetLon - currentLon + 540) % 360) + 360) % 360) - 180;
}

/** Antimeridian-safe longitude next to a reference longitude. */
export function wrapLngNear(lng: number, refLng: number): number {
  return lng + 360 * Math.round((refLng - lng) / 360);
}

const D2R = Math.PI / 180;
const R2D = 180 / Math.PI;

/** Great-circle interpolation between two lon/lat points (`segments` pieces). */
export function geodesicArc(a: [number, number], b: [number, number], segments = 24): [number, number][] {
  const [lon1, lat1] = [a[0] * D2R, a[1] * D2R];
  const [lon2, lat2] = [b[0] * D2R, b[1] * D2R];
  const d =
    2 *
    Math.asin(
      Math.sqrt(
        Math.sin((lat2 - lat1) / 2) ** 2 + Math.cos(lat1) * Math.cos(lat2) * Math.sin((lon2 - lon1) / 2) ** 2
      )
    );
  if (!Number.isFinite(d) || d < 1e-6) return [a, b];
  const out: [number, number][] = [];
  for (let i = 0; i <= segments; i++) {
    const f = i / segments;
    const A = Math.sin((1 - f) * d) / Math.sin(d);
    const B = Math.sin(f * d) / Math.sin(d);
    const x = A * Math.cos(lat1) * Math.cos(lon1) + B * Math.cos(lat2) * Math.cos(lon2);
    const y = A * Math.cos(lat1) * Math.sin(lon1) + B * Math.cos(lat2) * Math.sin(lon2);
    const z = A * Math.sin(lat1) + B * Math.sin(lat2);
    const lat = Math.atan2(z, Math.sqrt(x * x + y * y)) * R2D;
    let lon = Math.atan2(y, x) * R2D;
    if (out.length) lon = wrapLngNear(lon, out[out.length - 1][0]);
    out.push([lon, lat]);
  }
  return out;
}

interface LineFeature {
  type: "Feature";
  properties: Record<string, unknown> | null;
  geometry: { type: string; coordinates: unknown };
}

/** Densifies every vertex pair of aviation corridors into smooth great-circle arcs. */
export function densifyAviationCorridors<T extends { features: LineFeature[] }>(fc: T): T {
  const features = fc.features.map((f) => {
    if (f?.properties?.kind !== "aviation") return f;
    const densify = (coords: [number, number][]): [number, number][] => {
      if (!Array.isArray(coords) || coords.length < 2) return coords;
      const dense: [number, number][] = [];
      for (let i = 0; i < coords.length - 1; i++) {
        const seg = geodesicArc(coords[i], coords[i + 1], 24);
        dense.push(...(i === 0 ? seg : seg.slice(1)));
      }
      return dense;
    };
    if (f.geometry?.type === "LineString") {
      return { ...f, geometry: { type: "LineString", coordinates: densify(f.geometry.coordinates as [number, number][]) } };
    }
    if (f.geometry?.type === "MultiLineString") {
      const lines = (f.geometry.coordinates as [number, number][][]).map(densify);
      return { ...f, geometry: { type: "MultiLineString", coordinates: lines } };
    }
    return f;
  });
  return { ...fc, features };
}

/** Navigation graticule: parallels 60/70/80°N and meridians every 30° (no political borders). */
export function buildGraticule(): { type: "FeatureCollection"; features: LineFeature[] } {
  const features: LineFeature[] = [];
  for (const lat of [50, 60, 70, 80]) {
    const coords: [number, number][] = [];
    for (let lon = -180; lon <= 180; lon += 4) coords.push([lon, lat]);
    features.push({ type: "Feature", properties: { kind: "parallel", lat }, geometry: { type: "LineString", coordinates: coords } });
  }
  for (let lon = -180; lon < 180; lon += 30) {
    const coords: [number, number][] = [];
    for (let lat = 40; lat <= 88; lat += 2) coords.push([lon, lat]);
    features.push({ type: "Feature", properties: { kind: "meridian", lon }, geometry: { type: "LineString", coordinates: coords } });
  }
  return { type: "FeatureCollection", features };
}

function withAlpha(color: string, alpha: number): string {
  const hex = color.trim().match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
  if (hex) {
    let h = hex[1];
    if (h.length === 3) h = h.split("").map((c) => c + c).join("");
    const r = parseInt(h.slice(0, 2), 16);
    const g = parseInt(h.slice(2, 4), 16);
    const b = parseInt(h.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  const rgb = color.trim().match(/^rgba?\(([^)]+)\)$/i);
  if (rgb) {
    const [r, g, b] = rgb[1].split(",").map((v) => v.trim());
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  return alpha === 0 ? "rgba(0, 0, 0, 0)" : color;
}

/**
 * `line-gradient` for a light pulse travelling along a line (`phase` in 0..1).
 * A soft tail of `tail` line-progress fades into the bright head.
 */
export function cometGradient(phase: number, color: string, tail = 0.16): unknown[] {
  const clear = withAlpha(color, 0);
  const head = withAlpha(color, 0.95);
  const raw: [number, string][] = [
    [0, clear],
    [phase - tail, clear],
    [phase - tail * 0.45, withAlpha(color, 0.35)],
    [phase, head],
    [phase + 0.02, clear],
    [1, clear],
  ];
  const stops: [number, string][] = [];
  for (const [p, c] of raw) {
    const clamped = Math.min(1, Math.max(0, p));
    if (stops.length && clamped <= stops[stops.length - 1][0]) continue;
    stops.push([Number(clamped.toFixed(4)), c]);
  }
  if (stops.length < 2) return ["interpolate", ["linear"], ["line-progress"], 0, clear, 1, clear];
  return ["interpolate", ["linear"], ["line-progress"], ...stops.flat()];
}

/** Gradient that reveals a line from 0 up to `progress` (used for the 900 ms "draw"). */
export function revealGradient(progress: number, color: string): unknown[] {
  const p = Math.min(0.999, Math.max(0.001, progress));
  const edge = Math.min(1, p + 0.06);
  return [
    "interpolate",
    ["linear"],
    ["line-progress"],
    0,
    withAlpha(color, 0.9),
    p,
    withAlpha(color, 0.9),
    edge,
    withAlpha(color, 0),
    ...(edge < 1 ? [1, withAlpha(color, 0)] : []),
  ];
}

/** Golden-ratio phase offset so neighbouring pulses never bunch up. */
export const goldenPhase = (i: number): number => (i * 0.618034) % 1;

/**
 * Duck-typed fatal-error check (compatible with MapLibre v5 and v6+).
 * A single missing tile never knocks the WebGL map into the SVG fallback.
 */
export function isFatalMapError(ev: { error?: unknown; sourceId?: unknown; tile?: unknown }, started: boolean): boolean {
  const err = ev.error as { name?: string; message?: string } | undefined;
  if (err?.name === "GPUInitializationError") return true;
  if ("sourceId" in ev || "tile" in ev) return false;
  if (typeof err?.message === "string" && /webgl|gpu|context/i.test(err.message)) return !started || /lost/i.test(err.message);
  return false;
}

interface PixelRatioTarget {
  setPixelRatio(pixelRatio: number): void;
}

/**
 * QualityGovernor: while the camera moves, sample FPS in 1 s windows. Two consecutive
 * windows under 40 FPS drop the pixel ratio to 1.5; it is restored above 55 FPS or 1.5 s
 * after the camera settles. Never touches anything when DPR ≤ 1.5.
 */
export class QualityGovernor {
  private readonly hiDpr: number;
  private readonly loDpr: number;
  private lowWindows = 0;
  private degraded = false;
  private frames = 0;
  private windowStart = 0;
  private raf = 0;
  private restoreTimer = 0;

  constructor(private readonly map: PixelRatioTarget) {
    const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    this.hiDpr = Math.min(dpr, 2);
    this.loDpr = Math.min(dpr, 1.5);
  }

  get initialPixelRatio(): number {
    return this.hiDpr;
  }

  onMoveStart = (): void => {
    if (this.hiDpr <= this.loDpr) return;
    window.clearTimeout(this.restoreTimer);
    if (this.raf) return;
    this.frames = 0;
    this.windowStart = performance.now();
    const tick = (now: number) => {
      this.frames += 1;
      const elapsed = now - this.windowStart;
      if (elapsed >= 1000) {
        const fps = (this.frames * 1000) / elapsed;
        this.frames = 0;
        this.windowStart = now;
        if (fps < 40) {
          this.lowWindows += 1;
          if (this.lowWindows >= 2 && !this.degraded) this.apply(true);
        } else {
          this.lowWindows = 0;
          if (fps > 55 && this.degraded) this.apply(false);
        }
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  };

  onMoveEnd = (): void => {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.lowWindows = 0;
    window.clearTimeout(this.restoreTimer);
    if (this.degraded) {
      this.restoreTimer = window.setTimeout(() => this.apply(false), 1500);
    }
  };

  dispose(): void {
    if (this.raf) cancelAnimationFrame(this.raf);
    window.clearTimeout(this.restoreTimer);
  }

  private apply(degrade: boolean): void {
    this.degraded = degrade;
    try {
      this.map.setPixelRatio(degrade ? this.loDpr : this.hiDpr);
    } catch {
      /* map already removed */
    }
  }
}

/** Orthographic projection (for the SVG globe). Returns null for the far hemisphere. */
export function projectOrthographic(
  lon: number,
  lat: number,
  center: [number, number],
  radius: number,
  cx: number,
  cy: number
): [number, number] | null {
  const lam = (lon - center[0]) * D2R;
  const phi = lat * D2R;
  const phi0 = center[1] * D2R;
  const cosc = Math.sin(phi0) * Math.sin(phi) + Math.cos(phi0) * Math.cos(phi) * Math.cos(lam);
  if (cosc < 0) return null;
  const x = radius * Math.cos(phi) * Math.sin(lam);
  const y = radius * (Math.cos(phi0) * Math.sin(phi) - Math.sin(phi0) * Math.cos(phi) * Math.cos(lam));
  return [cx + x, cy - y];
}

/** SVG path for a lon/lat polyline on the orthographic globe (breaks at the horizon). */
export function orthoPath(
  coords: number[][],
  center: [number, number],
  radius: number,
  cx: number,
  cy: number,
  close = false
): string {
  let d = "";
  let pen = false;
  for (const pt of coords) {
    if (!Array.isArray(pt) || pt.length < 2) continue;
    const p = projectOrthographic(pt[0], pt[1], center, radius, cx, cy);
    if (!p) {
      pen = false;
      continue;
    }
    d += `${pen ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`;
    pen = true;
  }
  return close && d ? `${d}Z` : d;
}

/** Visibility watcher: calls `onHidden` when the tab is hidden, `onVisible` when it returns. */
export function watchMapVisibility(onHidden: () => void, onVisible: () => void): () => void {
  const handler = () => (document.hidden ? onHidden() : onVisible());
  document.addEventListener("visibilitychange", handler);
  return () => document.removeEventListener("visibilitychange", handler);
}

// 1×1 transparent PNG returned when a Blue Marble tile is missing (never a visible 404 hole)
const EMPTY_TILE = Uint8Array.from(
  atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="),
  (c) => c.charCodeAt(0)
).buffer;
const tileCache = new Map<string, Promise<ArrayBuffer>>();

export const BLUEMARBLE_PROTOCOL = "offline-bm";

/**
 * Protocol handler for `offline-bm://map/tiles/bluemarble/{z}/{x}/{y}.webp`.
 * Requests are deliberately NOT aborted when the camera moves: each tile is fetched once,
 * cached in memory and reused, so fast globe flights never leave aborted/failed requests.
 */
export function loadBlueMarbleTile(params: { url: string }): Promise<{ data: ArrayBuffer }> {
  const path = params.url.replace(`${BLUEMARBLE_PROTOCOL}://`, "/");
  let pending = tileCache.get(path);
  if (!pending) {
    pending = fetch(path)
      .then((r) => (r.ok ? r.arrayBuffer() : EMPTY_TILE))
      .catch(() => EMPTY_TILE);
    tileCache.set(path, pending);
  }
  return pending.then((data) => ({ data: data.slice(0) }));
}
