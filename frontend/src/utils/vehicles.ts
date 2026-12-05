/**
 * Animated transport models on the delivery routes (100% offline, no extra dependencies).
 *
 * - river vessel, lighter, An-26 (with a ground shadow) and 6×6 winter-road tractor drawn on <canvas> at 2×
 * - vehicles travel strictly along the route geometry and turn with the segment azimuth
 * - speed is constant in screen pixels, so motion stays calm at every zoom
 * - hidden over the globe; a single static frame under `prefers-reduced-motion`
 */

import type maplibregl from "maplibre-gl";

export type VehicleKind = "barge" | "lighter" | "plane" | "truck";
export const VEHICLE_KINDS: VehicleKind[] = ["barge", "lighter", "plane", "truck"];
export type FleetCounts = Record<VehicleKind, number>;
export type LngLat = [number, number];

/** Below this zoom the globe overview would turn into clutter. */
export const VEHICLE_MIN_ZOOM = 3.2;
const SOURCE = "fleet-geo";
const FRAME_MS = 85;
/** Calm cruise speeds in screen pixels per second. */
const SPEED_PX: Record<VehicleKind, number> = { barge: 11, lighter: 8, truck: 12, plane: 30 };
/** Emergency sorties drawn for the archived "as it was in 2026" season. */
const FACT_PLANES = 7;
const MAX_PLANES = 9;
/** Share of a round trip a vessel covers per day of the forecast horizon. */
const DAY_SHARE = 0.045;

// ---------------------------------------------------------------------------
// Fleet composition
// ---------------------------------------------------------------------------

export interface FleetInput {
  mapMode: "fact" | "plan" | "diff";
  seasonFilter: "all" | "navigation" | "dead_gap" | "winter";
  riverTons: number;
  lighterageTons: number;
  winterRoadTons: number;
  aviationTons: number;
  aviationFlights: number;
  /** Emergency flights of the 2026 season; the plan fleet is drawn relative to it. */
  factFlights: number | null;
  allowWinterRoad: boolean;
}

/**
 * "Fact 2026" is aviation-heavy with a stalled river fleet; the MILP plan favours barges,
 * lighterage and winter road, and its aircraft shrink in proportion to the sorties saved.
 */
export function composeFleet(input: FleetInput): FleetCounts {
  const hasFlows = input.riverTons + input.lighterageTons + input.winterRoadTons + input.aviationTons > 1;
  let fleet: FleetCounts;
  if (input.mapMode === "fact") {
    fleet = { barge: 2, lighter: 0, truck: 1, plane: FACT_PLANES };
  } else {
    const flying = input.aviationFlights > 0 || input.aviationTons > 0.5;
    const ratio = input.aviationFlights / Math.max(1, input.factFlights ?? 100);
    fleet = {
      barge: !hasFlows || input.riverTons > 0.5 ? 5 : 0,
      lighter: input.lighterageTons > 0.5 ? 3 : 0,
      truck: input.winterRoadTons > 0.5 ? 4 : input.allowWinterRoad ? 2 : 0,
      plane: flying ? Math.max(1, Math.min(MAX_PLANES, Math.round(FACT_PLANES * ratio))) : 0,
    };
  }
  if (input.seasonFilter === "navigation") {
    fleet = { ...fleet, plane: Math.min(fleet.plane, 1), truck: 0 };
  } else if (input.seasonFilter === "dead_gap") {
    fleet = { ...fleet, barge: 0, lighter: 0, truck: 0 };
  } else if (input.seasonFilter === "winter") {
    fleet = { barge: 0, lighter: 0, plane: Math.min(fleet.plane, 2), truck: fleet.truck ? fleet.truck + 1 : 0 };
  }
  return fleet;
}

// ---------------------------------------------------------------------------
// Route geometry
// ---------------------------------------------------------------------------

export interface Route {
  points: LngLat[];
  /** Cumulative length in km at every vertex. */
  at: number[];
  length: number;
}

const D2R = Math.PI / 180;

function km(a: LngLat, b: LngLat): number {
  const k = Math.cos(((a[1] + b[1]) / 2) * D2R);
  return Math.hypot((b[0] - a[0]) * k, b[1] - a[1]) * 111.2;
}

export function makeRoute(points: LngLat[]): Route {
  const at = [0];
  for (let i = 1; i < points.length; i++) at.push(at[i - 1] + km(points[i - 1], points[i]));
  return { points, at, length: at[at.length - 1] ?? 0 };
}

export function pointOnRoute(route: Route, s: number): LngLat {
  const { points, at, length } = route;
  const target = Math.max(0, Math.min(length, s));
  let lo = 0;
  let hi = at.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (at[mid] <= target) lo = mid;
    else hi = mid;
  }
  const span = at[hi] - at[lo];
  const f = span > 0 ? (target - at[lo]) / span : 0;
  const a = points[lo];
  const b = points[hi] ?? a;
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
}

function slice(route: Route, from: number, to: number): Route {
  const inner = route.points.filter((_, i) => route.at[i] > from && route.at[i] < to);
  return makeRoute([pointOnRoute(route, from), ...inner, pointOnRoute(route, to)]);
}

/** Distance along the route of the point closest to `target`, or null when farther than `maxKm`. */
function locate(route: Route, target: LngLat, maxKm: number): number | null {
  let best = maxKm;
  let found: number | null = null;
  const k = Math.cos(target[1] * D2R);
  for (let i = 0; i < route.points.length - 1; i++) {
    const a = route.points[i];
    const b = route.points[i + 1];
    const dx = (b[0] - a[0]) * k;
    const dy = b[1] - a[1];
    const norm = dx * dx + dy * dy;
    const t = norm > 0 ? Math.max(0, Math.min(1, ((target[0] - a[0]) * k * dx + (target[1] - a[1]) * dy) / norm)) : 0;
    const d = Math.hypot((target[0] - a[0]) * k - t * dx, target[1] - a[1] - t * dy) * 111.2;
    if (d < best) {
      best = d;
      found = route.at[i] + (route.at[i + 1] - route.at[i]) * t;
    }
  }
  return found;
}

const MIN_LEG_KM = 20;

function legsBetween(route: Route, marks: number[]): Route[] {
  const sorted = [...marks].sort((a, b) => a - b);
  const legs: Route[] = [];
  for (let i = 0; i < sorted.length - 1; i++) {
    if (sorted[i + 1] - sorted[i] >= MIN_LEG_KM) legs.push(slice(route, sorted[i], sorted[i + 1]));
  }
  return legs;
}

/**
 * Operational legs of a river (oriented source → mouth): between neighbouring ports, plus the
 * approach from the mouth side of the last port. The unused upstream tail carries no vessels.
 */
export function riverLegs(line: LngLat[], stops: LngLat[], approachKm = 420): Route[] {
  const route = makeRoute(line);
  const marks = stops.map((p) => locate(route, p, 30)).filter((s): s is number => s !== null);
  if (!marks.length) return [];
  const last = Math.max(...marks);
  return legsBetween(route, [...marks, Math.min(route.length, last + approachKm)]);
}

/** Legs of a road or air corridor: the whole line, split where it passes a forecast node. */
export function corridorLegs(line: LngLat[], stops: LngLat[]): Route[] {
  const route = makeRoute(line);
  if (route.length < MIN_LEG_KM) return [];
  const marks = stops.map((p) => locate(route, p, 30)).filter((s): s is number => s !== null);
  return legsBetween(route, [0, ...marks, route.length]);
}

/** Short shuttle windows around the shoals where cargo is transhipped onto shallow barges. */
export function shoalWindows(line: LngLat[], shoals: LngLat[], halfKm = 45): Route[] {
  const route = makeRoute(line);
  return shoals.flatMap((p) => {
    const s = locate(route, p, 30);
    if (s === null) return [];
    const from = Math.max(0, s - halfKm);
    const to = Math.min(route.length, s + halfKm);
    return to - from >= MIN_LEG_KM ? [slice(route, from, to)] : [];
  });
}

// ---------------------------------------------------------------------------
// Icons — one engineering top-down series, bow / nose up
// ---------------------------------------------------------------------------

/** Every model is rasterised at 2× and registered with pixelRatio 2, so it stays crisp on Retina. */
const RATIO = 2;
const HALO_PX = 1.5;

export type HaloTone = "dark" | "light";
const HALO_COLOR: Record<HaloTone, string> = { dark: "rgba(12, 12, 11, 0.9)", light: "rgba(250, 249, 247, 0.95)" };
const LINE = "rgba(21, 21, 20, 0.62)";

/** Icon name of each model kind in the sprite. */
export const VEHICLE_ICON: Record<VehicleKind, string> = {
  barge: "river_vessel",
  lighter: "lighter",
  truck: "winter_truck",
  plane: "aircraft",
};

type Pass = "halo" | "body";
type PathFn = (g: CanvasRenderingContext2D) => void;

class Pen {
  constructor(
    readonly g: CanvasRenderingContext2D,
    readonly pass: Pass,
    readonly halo: string
  ) {}

  /** Halo pass: the outline grown by HALO_PX; body pass: the fill plus a hairline edge. */
  shape(path: PathFn, fill: string, edge = 0.6): void {
    const { g } = this;
    g.beginPath();
    path(g);
    g.closePath();
    if (this.pass === "halo") {
      g.fillStyle = this.halo;
      g.fill();
      g.strokeStyle = this.halo;
      g.lineWidth = HALO_PX * 2;
      g.stroke();
      return;
    }
    g.fillStyle = fill;
    g.fill();
    if (edge > 0) {
      g.strokeStyle = LINE;
      g.lineWidth = edge;
      g.stroke();
    }
  }

  rect(x: number, y: number, w: number, h: number, fill: string, r = 0.8, edge = 0.6): void {
    this.shape((g) => g.roundRect(x, y, w, h, r), fill, edge);
  }

  /** Detail strokes exist only in the body pass. */
  line(points: number[][], color: string, width: number): void {
    if (this.pass === "halo") return;
    const { g } = this;
    g.beginPath();
    points.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.strokeStyle = color;
    g.lineWidth = width;
    g.stroke();
  }
}

function canvasIcon(w: number, h: number, halo: string, draw: (p: Pen) => void): ImageData {
  const canvas = document.createElement("canvas");
  canvas.width = w * RATIO;
  canvas.height = h * RATIO;
  const g = canvas.getContext("2d");
  if (!g) return new ImageData(w * RATIO, h * RATIO);
  g.scale(RATIO, RATIO);
  g.translate(w / 2, h / 2);
  g.lineJoin = "round";
  g.lineCap = "round";
  draw(new Pen(g, "halo", halo));
  draw(new Pen(g, "body", halo));
  return g.getImageData(0, 0, canvas.width, canvas.height);
}

const HULL = "#f2f1ee";
const DECK_DARK = "#2b2e30";

function wake(p: Pen, fromY: number, spread: number, length: number): void {
  if (p.pass === "halo") return;
  const { g } = p;
  const grad = g.createLinearGradient(0, fromY, 0, fromY + length);
  grad.addColorStop(0, "rgba(235, 246, 252, 0.7)");
  grad.addColorStop(1, "rgba(235, 246, 252, 0)");
  g.strokeStyle = grad;
  g.lineWidth = 0.9;
  for (const side of [-1, 1]) {
    g.beginPath();
    g.moveTo(side * 2.6, fromY);
    g.quadraticCurveTo(side * (spread * 0.45), fromY + length * 0.5, side * spread, fromY + length);
    g.stroke();
  }
}

/** Dry-cargo river vessel: pointed bow, long hold with hatch covers, wheelhouse aft, wake. */
function drawRiverVessel(p: Pen): void {
  wake(p, 19, 6.5, 13);
  p.shape((g) => {
    g.moveTo(0, -24);
    g.bezierCurveTo(3.4, -20, 5.6, -15, 5.6, -9);
    g.lineTo(5.6, 16);
    g.quadraticCurveTo(5.6, 19.6, 2.6, 20);
    g.lineTo(-2.6, 20);
    g.quadraticCurveTo(-5.6, 19.6, -5.6, 16);
    g.lineTo(-5.6, -9);
    g.bezierCurveTo(-5.6, -15, -3.4, -20, 0, -24);
  }, HULL, 0.7);
  p.rect(-3.9, -14, 7.8, 21, "#1f6f9f", 0.6);
  p.line([[-3.9, -7], [3.9, -7]], "rgba(255,255,255,0.55)", 0.5);
  p.line([[-3.9, 0], [3.9, 0]], "rgba(255,255,255,0.55)", 0.5);
  p.rect(-3.8, 9.5, 7.6, 7.2, "#ffffff", 0.8);
  p.rect(-3, 10.6, 6, 1.6, DECK_DARK, 0.3, 0);
  p.line([[0, -21.5], [0, -17]], "rgba(21,21,20,0.35)", 0.5);
}

/** Shallow-draft lighter: wide flat deck with a bow ramp, pushed by a compact tug astern. */
function drawLighter(p: Pen): void {
  wake(p, 23, 5.5, 10);
  p.shape((g) => {
    g.moveTo(-5.2, -23);
    g.lineTo(5.2, -23);
    g.lineTo(7.2, -19);
    g.lineTo(-7.2, -19);
  }, "#b9b4aa", 0.6);
  p.rect(-7.2, -19, 14.4, 26, "#d9a24a", 0.9, 0.7);
  p.rect(-5.4, -16.6, 10.8, 8.6, "#efe6d4", 0.5);
  p.rect(-5.4, -6.4, 10.8, 8.6, "#efe6d4", 0.5);
  p.line([[-7.2, 4.6], [7.2, 4.6]], "rgba(21,21,20,0.35)", 0.5);
  p.shape((g) => {
    g.moveTo(-4.4, 8.2);
    g.lineTo(4.4, 8.2);
    g.lineTo(4.4, 18.5);
    g.quadraticCurveTo(4.4, 22.4, 0, 22.6);
    g.quadraticCurveTo(-4.4, 22.4, -4.4, 18.5);
  }, HULL, 0.7);
  p.rect(-2.8, 11, 5.6, 5.4, "#ffffff", 0.7);
  p.rect(-2.2, 11.8, 4.4, 1.3, DECK_DARK, 0.3, 0);
}

/** Arctic 6×6 tractor with a tank body and a semitrailer: cab ahead, axles to scale. */
function drawWinterTruck(p: Pen): void {
  const axle = (y: number, half: number) => {
    p.rect(-half - 1.8, y - 1.6, 1.8, 3.2, DECK_DARK, 0.4, 0);
    p.rect(half, y - 1.6, 1.8, 3.2, DECK_DARK, 0.4, 0);
  };
  for (const y of [-17.5, -6.5, -3]) axle(y, 4.6);
  for (const y of [13, 16.6, 20.2]) axle(y, 4.8);
  p.rect(-4.8, -22, 9.6, 7.4, "#d6542b", 1.2, 0.7);
  p.rect(-3.8, -21.2, 7.6, 2.1, DECK_DARK, 0.5, 0);
  p.rect(-4.6, -14.2, 9.2, 13, "#c9d1d8", 2.6, 0.7);
  p.line([[-4.6, -9.8], [4.6, -9.8]], "rgba(21,21,20,0.3)", 0.5);
  p.line([[-4.6, -5.4], [4.6, -5.4]], "rgba(21,21,20,0.3)", 0.5);
  p.rect(-1, -0.6, 2, 2.4, DECK_DARK, 0.3, 0);
  p.rect(-5, 2.2, 10, 20.6, HULL, 0.9, 0.7);
  for (const y of [6.4, 10.6, 14.8, 19]) p.line([[-5, y], [5, y]], "rgba(21,21,20,0.22)", 0.5);
}

/** An-26 transport, nose up: straight high wing, two turboprops, tailplane. */
function drawAircraft(p: Pen, body = HULL, detail = "#2b2e30"): void {
  p.shape((g) => {
    g.moveTo(-20, -2.4);
    g.lineTo(-4, -4.6);
    g.lineTo(4, -4.6);
    g.lineTo(20, -2.4);
    g.lineTo(20, 0.4);
    g.lineTo(4, 1.6);
    g.lineTo(-4, 1.6);
    g.lineTo(-20, 0.4);
  }, body, 0.7);
  for (const x of [-7.6, 7.6]) {
    p.rect(x - 1.7, -8.6, 3.4, 10, body, 1.4, 0.6);
    p.line([[x - 4.4, -9.2], [x + 4.4, -9.2]], detail, 0.8);
  }
  p.shape((g) => {
    g.moveTo(-8, 15.4);
    g.lineTo(-1.6, 13.2);
    g.lineTo(1.6, 13.2);
    g.lineTo(8, 15.4);
    g.lineTo(8, 17.4);
    g.lineTo(-8, 17.4);
  }, body, 0.7);
  p.shape((g) => {
    g.moveTo(0, -20);
    g.bezierCurveTo(1.9, -19, 2.5, -16.5, 2.5, -13);
    g.lineTo(2.5, 10);
    g.lineTo(1.1, 19.5);
    g.lineTo(-1.1, 19.5);
    g.lineTo(-2.5, 10);
    g.lineTo(-2.5, -13);
    g.bezierCurveTo(-2.5, -16.5, -1.9, -19, 0, -20);
  }, body, 0.7);
  p.rect(-1.6, -17.2, 3.2, 1.8, detail, 0.6, 0);
  p.line([[0, -12], [0, 9]], "rgba(0, 98, 255, 0.55)", 0.7);
}

interface IconSpec {
  name: string;
  w: number;
  h: number;
  draw: (p: Pen) => void;
}

const ICON_SPECS: IconSpec[] = [
  { name: "river_vessel", w: 16, h: 66, draw: drawRiverVessel },
  { name: "lighter", w: 20, h: 66, draw: drawLighter },
  { name: "winter_truck", w: 16, h: 50, draw: drawWinterTruck },
  { name: "aircraft", w: 46, h: 46, draw: (p) => drawAircraft(p) },
];

function registerIcons(map: maplibregl.Map): void {
  const add = (id: string, data: ImageData) => {
    if (!map.hasImage(id)) map.addImage(id, data, { pixelRatio: RATIO });
  };
  for (const tone of ["dark", "light"] as const) {
    for (const spec of ICON_SPECS) add(`veh-${spec.name}-${tone}`, canvasIcon(spec.w, spec.h, HALO_COLOR[tone], spec.draw));
  }
  add(
    "veh-aircraft-shadow",
    canvasIcon(46, 46, "rgba(0,0,0,0)", (p) => {
      p.g.filter = "blur(1.4px)";
      if (p.pass === "body") drawAircraft(p, "#000000", "#000000");
    })
  );
}

// ---------------------------------------------------------------------------
// Style fragments
// ---------------------------------------------------------------------------

export function fleetSource(): maplibregl.GeoJSONSourceSpecification {
  return { type: "geojson", data: { type: "FeatureCollection", features: [] } };
}

export const FLEET_LAYER_IDS = ["fleet-surface", "fleet-air"] as const;

const iconExpr = (tone: HaloTone) => ["concat", "veh-", ["get", "icon"], "-", tone] as unknown as maplibregl.ExpressionSpecification;

export function fleetLayers(tone: HaloTone = "dark"): maplibregl.SymbolLayerSpecification[] {
  const layer = (
    id: string,
    kinds: VehicleKind[],
    icon: unknown,
    paint: maplibregl.SymbolLayerSpecification["paint"] = {}
  ): maplibregl.SymbolLayerSpecification => ({
    id,
    type: "symbol",
    source: SOURCE,
    minzoom: VEHICLE_MIN_ZOOM,
    filter: ["in", ["get", "kind"], ["literal", kinds]],
    layout: {
      "icon-image": icon as maplibregl.ExpressionSpecification,
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2.5, 0.5, 4.5, 0.66, 7, 0.82, 10, 1, 12.5, 1.15],
      "icon-rotate": ["get", "bearing"],
      "icon-rotation-alignment": "map",
      "icon-pitch-alignment": "map",
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
    },
    paint,
  });
  return [
    layer("fleet-surface", ["barge", "lighter", "truck"], iconExpr(tone)),
    // The shadow falls down-right on screen, whatever the heading
    layer("fleet-air-shadow", ["plane"], "veh-aircraft-shadow", {
      "icon-opacity": 0.32,
      "icon-translate": [9, 12],
      "icon-translate-anchor": "viewport",
    }),
    layer("fleet-air", ["plane"], iconExpr(tone)),
  ];
}

/** Switches the halo tone of every model (dark over imagery, light over the light scheme). */
export function setFleetHalo(map: maplibregl.Map, tone: HaloTone): void {
  for (const id of FLEET_LAYER_IDS) {
    if (map.getLayer(id)) map.setLayoutProperty(id, "icon-image", iconExpr(tone));
  }
}

/** A stretch of `line` of ±`halfKm` around the point nearest to `target` (within 30 km), or null. */
export function segmentAround(line: LngLat[], target: LngLat, halfKm: number): LngLat[] | null {
  const route = makeRoute(line);
  const s = locate(route, target, 30);
  if (s === null) return null;
  return slice(route, Math.max(0, s - halfKm), Math.min(route.length, s + halfKm)).points;
}

// ---------------------------------------------------------------------------
// Animation
// ---------------------------------------------------------------------------

interface Vehicle {
  kind: VehicleKind;
  leg: Route;
  /** Odometer over the round trip: [0, length) outbound, [length, 2·length) homebound. */
  odo: number;
}

const golden = (i: number): number => (i * 0.618034 + 0.17) % 1;

export class FleetAnimator {
  private vehicles: Vehicle[] = [];
  private features: GeoJSON.Feature<GeoJSON.Point>[] = [];
  private fc: GeoJSON.FeatureCollection<GeoJSON.Point> = { type: "FeatureCollection", features: [] };
  private readonly emptyFc: GeoJSON.FeatureCollection<GeoJSON.Point> = { type: "FeatureCollection", features: [] };
  private source: maplibregl.GeoJSONSource | null = null;
  private raf = 0;
  private last = 0;
  private cleared = false;
  private paused = false;
  private shouldAnimate = false;
  private day = 0;

  constructor(private readonly map: maplibregl.Map) {
    registerIcons(map);
  }

  /** Replaces the fleet; vehicles that stay on an unchanged leg keep their position. */
  setScene(legs: Record<VehicleKind, Route[]>, counts: FleetCounts, animate: boolean): void {
    const previous = this.vehicles;
    this.vehicles = VEHICLE_KINDS.flatMap((kind) => {
      const available = legs[kind];
      if (!available.length) return [];
      // Longest legs absorb the extra vehicles once every leg has one
      const ordered = [...available].sort((a, b) => b.length - a.length);
      return Array.from({ length: counts[kind] }, (_, i) => {
        const leg = ordered[i % ordered.length];
        const old = previous.filter((v) => v.kind === kind)[i];
        const keeps = old && Math.abs(old.leg.length - leg.length) < 0.01;
        const phase = golden(i + VEHICLE_KINDS.indexOf(kind) * 3);
        return { kind, leg, odo: keeps ? old.odo : phase * leg.length * 2 };
      });
    });
    // Pre-allocate GeoJSON Feature objects once per scene to avoid per-frame allocations
    this.features = this.vehicles.map((v) => ({
      type: "Feature" as const,
      properties: { kind: v.kind, icon: VEHICLE_ICON[v.kind], bearing: 0 },
      geometry: { type: "Point" as const, coordinates: [0, 0] },
    }));
    this.fc.features = this.features;
    this.shouldAnimate = animate;
    this.stop();
    this.cleared = false;
    this.draw();
    if (animate && this.vehicles.length) {
      if (!this.paused) {
        this.last = performance.now();
        this.raf = requestAnimationFrame(this.tick);
      }
    } else {
      this.map.on("zoomend", this.draw);
    }
  }

  /** Pauses the animation loop (e.g. when the tab is hidden). */
  pause(): void {
    this.paused = true;
    if (this.raf) {
      cancelAnimationFrame(this.raf);
      this.raf = 0;
    }
  }

  /** Resumes the animation loop without teleporting vehicles. */
  resume(): void {
    if (!this.paused) return;
    this.paused = false;
    this.last = performance.now();
    if (this.shouldAnimate && this.vehicles.length && !this.raf) {
      this.raf = requestAnimationFrame(this.tick);
    }
  }

  /** Moves the fleet to another day of the forecast horizon (a fixed share of the round trip per day). */
  setDay(day: number): void {
    const delta = day - this.day;
    this.day = day;
    if (!delta) return;
    for (const v of this.vehicles) {
      const cycle = v.leg.length * 2;
      v.odo = (((v.odo + delta * cycle * DAY_SHARE) % cycle) + cycle) % cycle;
    }
    this.draw();
  }

  dispose(): void {
    this.stop();
    this.vehicles = [];
    this.features = [];
    this.fc.features = [];
    this.source = null;
  }

  private stop(): void {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.map.off("zoomend", this.draw);
  }

  private tick = (now: number): void => {
    this.raf = requestAnimationFrame(this.tick);
    if (
      this.paused ||
      document.hidden ||
      this.map.isMoving() ||
      this.map.isZooming() ||
      this.map.isRotating()
    ) {
      this.last = now;
      return;
    }
    const elapsed = now - this.last;
    if (elapsed < FRAME_MS) return;
    this.last = now;
    const zoom = this.map.getZoom();
    if (zoom < VEHICLE_MIN_ZOOM) {
      if (!this.cleared) this.write(this.emptyFc);
      this.cleared = true;
      return;
    }
    this.cleared = false;
    // Cap the step so a stalled tab never teleports the fleet
    const seconds = Math.min(elapsed, 120) / 1000;
    const kmPerPx = this.kmPerPixel(zoom);
    for (const v of this.vehicles) v.odo = (v.odo + SPEED_PX[v.kind] * kmPerPx * seconds) % (v.leg.length * 2);
    this.draw();
  };

  private kmPerPixel(zoom: number): number {
    return (40075 * Math.cos(this.map.getCenter().lat * D2R)) / (512 * 2 ** zoom);
  }

  private draw = (): void => {
    const zoom = this.map.getZoom();
    if (!this.vehicles.length || zoom < VEHICLE_MIN_ZOOM) {
      if (!this.cleared) this.write(this.emptyFc);
      this.cleared = true;
      return;
    }
    this.cleared = false;
    const lookAhead = Math.max(0.25, this.kmPerPixel(zoom) * 9);
    for (let i = 0; i < this.vehicles.length; i++) {
      const v = this.vehicles[i];
      const feat = this.features[i];
      const homebound = v.odo >= v.leg.length;
      const s = homebound ? v.leg.length * 2 - v.odo : v.odo;
      // Heading is taken across a few screen pixels so meanders never make a model jitter
      const a = pointOnRoute(v.leg, s - lookAhead);
      const b = pointOnRoute(v.leg, s + lookAhead);
      const azimuth = Math.atan2((b[0] - a[0]) * Math.cos(((a[1] + b[1]) / 2) * D2R), b[1] - a[1]) / D2R;
      const pos = pointOnRoute(v.leg, s);
      const props = feat.properties as { kind: VehicleKind; icon: string; bearing: number };
      props.bearing = Math.round((azimuth + (homebound ? 180 : 0) + 360) % 360);
      feat.geometry.coordinates[0] = pos[0];
      feat.geometry.coordinates[1] = pos[1];
    }
    this.write(this.fc);
  };

  private write(data: GeoJSON.FeatureCollection<GeoJSON.Point>): void {
    if (!this.source) {
      this.source = (this.map.getSource(SOURCE) as maplibregl.GeoJSONSource | undefined) ?? null;
    }
    this.source?.setData(data);
  }
}
