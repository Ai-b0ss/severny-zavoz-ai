/**
 * Animated transport models on the delivery routes (100% offline, no extra dependencies).
 *
 * - barge / lighter, An-26 (with a ground shadow) and winter-road tractor icons drawn on <canvas>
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
export const VEHICLE_MIN_ZOOM = 2.5;
const SOURCE = "fleet-geo";
const FRAME_MS = 33;
/** Calm cruise speeds in screen pixels per second. */
const SPEED_PX: Record<VehicleKind, number> = { barge: 11, lighter: 8, truck: 12, plane: 30 };
/** Emergency sorties drawn for the archived "as it was in 2026" season. */
const FACT_PLANES = 7;
const MAX_PLANES = 9;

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
// Icons
// ---------------------------------------------------------------------------

const RATIO = 3;

function canvasIcon(w: number, h: number, draw: (g: CanvasRenderingContext2D) => void): ImageData {
  const canvas = document.createElement("canvas");
  canvas.width = w * RATIO;
  canvas.height = h * RATIO;
  const g = canvas.getContext("2d");
  if (!g) return new ImageData(w * RATIO, h * RATIO);
  g.scale(RATIO, RATIO);
  g.translate(w / 2, h / 2);
  g.lineJoin = "round";
  g.lineCap = "round";
  draw(g);
  return g.getImageData(0, 0, canvas.width, canvas.height);
}

function polygon(g: CanvasRenderingContext2D, points: number[][], fill: string, stroke = "#06131f", width = 1.1) {
  g.beginPath();
  points.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
  g.closePath();
  g.fillStyle = fill;
  g.fill();
  if (width > 0) {
    g.strokeStyle = stroke;
    g.lineWidth = width;
    g.stroke();
  }
}

/** Top view, bow up: a pushed barge with hatch covers, its tug astern and a faint wake. */
function drawVessel(g: CanvasRenderingContext2D, deck: string, hatch: string) {
  for (const side of [-1, 1]) {
    const wake = g.createLinearGradient(0, 14, 0, 34);
    wake.addColorStop(0, "rgba(236, 249, 255, 0.8)");
    wake.addColorStop(1, "rgba(236, 249, 255, 0)");
    g.strokeStyle = wake;
    g.lineWidth = 1.3;
    g.beginPath();
    g.moveTo(side * 3, 15);
    g.quadraticCurveTo(side * 5, 23, side * 9.5, 33);
    g.stroke();
  }
  polygon(g, [[0, -21], [5.5, -14], [5.5, 6], [-5.5, 6], [-5.5, -14]], deck);
  for (const y of [-12.5, -6.5, -0.5]) polygon(g, [[-3.4, y], [3.4, y], [3.4, y + 4.6], [-3.4, y + 4.6]], hatch, "#06131f", 0.5);
  polygon(g, [[-4.6, 6.8], [4.6, 6.8], [4.6, 13], [2.8, 16], [-2.8, 16], [-4.6, 13]], "#f8fafc");
  polygon(g, [[-2.6, 8.4], [2.6, 8.4], [2.6, 12], [-2.6, 12]], "#33475b", "#06131f", 0.5);
}

/** An-26 silhouette, nose up: straight high wing with two turboprops. */
function drawPlane(g: CanvasRenderingContext2D, body: string, trim: string, stroke: string, width: number) {
  polygon(g, [[-18, -1.6], [-4, -4.2], [4, -4.2], [18, -1.6], [18, 1], [4, 1.8], [-4, 1.8], [-18, 1]], body, stroke, width);
  for (const x of [-7.5, 7.5]) {
    polygon(g, [[x - 1.7, -7.6], [x + 1.7, -7.6], [x + 1.7, 3.2], [x - 1.7, 3.2]], trim, stroke, width * 0.7);
    if (width > 0) {
      g.strokeStyle = stroke;
      g.lineWidth = 0.9;
      g.beginPath();
      g.moveTo(x - 4.2, -8.2);
      g.lineTo(x + 4.2, -8.2);
      g.stroke();
    }
  }
  polygon(g, [[-8, 12], [-2, 10.4], [2, 10.4], [8, 12], [8, 14], [-8, 14]], body, stroke, width);
  polygon(g, [[0, -17], [2.4, -13.5], [2.4, 8], [1, 16], [-1, 16], [-2.4, 8], [-2.4, -13.5]], body, stroke, width);
  if (width > 0) polygon(g, [[-1.5, -13.4], [1.5, -13.4], [1.7, -11], [-1.7, -11]], trim, stroke, 0);
}

/** Arctic tractor with a covered trailer, followed by the second vehicle of the convoy. */
function drawConvoy(g: CanvasRenderingContext2D) {
  for (const [dy, scale] of [[-8, 1], [12.5, 0.8]] as const) {
    g.save();
    g.translate(0, dy);
    g.scale(scale, scale);
    for (const y of [-8.5, -2.5, 5, 9]) {
      for (const x of [-6, 4]) polygon(g, [[x, y], [x + 2, y], [x + 2, y + 3.2], [x, y + 3.2]], "#06131f", "#06131f", 0);
    }
    polygon(g, [[-4.6, -11], [4.6, -11], [4.6, -4.5], [-4.6, -4.5]], "#ff8a3d");
    polygon(g, [[-3.3, -9.6], [3.3, -9.6], [3.3, -7.2], [-3.3, -7.2]], "#1f3447", "#06131f", 0.4);
    polygon(g, [[-4.8, -3.2], [4.8, -3.2], [4.8, 13], [-4.8, 13]], "#d9e6ff");
    for (const y of [1, 5.2, 9.4]) polygon(g, [[-4.4, y], [4.4, y], [4.4, y + 0.8], [-4.4, y + 0.8]], "#6f86b8", "#06131f", 0);
    g.restore();
  }
}

function registerIcons(map: maplibregl.Map): void {
  const icons: [string, ImageData][] = [
    ["veh-barge", canvasIcon(24, 72, (g) => drawVessel(g, "#e2e8f0", "#1f9ad6"))],
    ["veh-lighter", canvasIcon(24, 72, (g) => drawVessel(g, "#ffe3a3", "#d97706"))],
    ["veh-plane", canvasIcon(42, 42, (g) => drawPlane(g, "#ffffff", "#e11d48", "#2a0a12", 1))],
    [
      "veh-plane-shadow",
      canvasIcon(42, 42, (g) => {
        g.filter = "blur(1.4px)";
        drawPlane(g, "#000000", "#000000", "#000000", 0);
      }),
    ],
    ["veh-truck", canvasIcon(18, 48, drawConvoy)],
  ];
  for (const [name, data] of icons) {
    if (!map.hasImage(name)) map.addImage(name, data, { pixelRatio: RATIO });
  }
}

// ---------------------------------------------------------------------------
// Style fragments
// ---------------------------------------------------------------------------

export function fleetSource(): maplibregl.GeoJSONSourceSpecification {
  return { type: "geojson", data: { type: "FeatureCollection", features: [] } };
}

export function fleetLayers(): maplibregl.SymbolLayerSpecification[] {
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
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2.5, 0.6, 4.5, 0.85, 7, 1.05, 11, 1.35],
      "icon-rotate": ["get", "bearing"],
      "icon-rotation-alignment": "map",
      "icon-pitch-alignment": "map",
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
    },
    paint,
  });
  return [
    layer("fleet-surface", ["barge", "lighter", "truck"], ["concat", "veh-", ["get", "kind"]]),
    // The shadow falls down-right on screen, whatever the heading
    layer("fleet-air-shadow", ["plane"], "veh-plane-shadow", {
      "icon-opacity": 0.36,
      "icon-translate": [9, 12],
      "icon-translate-anchor": "viewport",
    }),
    layer("fleet-air", ["plane"], "veh-plane"),
  ];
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
  private raf = 0;
  private last = 0;
  private cleared = false;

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
    this.stop();
    this.cleared = false;
    this.draw();
    if (animate && this.vehicles.length) {
      this.last = performance.now();
      this.raf = requestAnimationFrame(this.tick);
    } else {
      this.map.on("zoomend", this.draw);
    }
  }

  dispose(): void {
    this.stop();
    this.vehicles = [];
  }

  private stop(): void {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.map.off("zoomend", this.draw);
  }

  private tick = (now: number): void => {
    this.raf = requestAnimationFrame(this.tick);
    const elapsed = now - this.last;
    if (elapsed < FRAME_MS) return;
    this.last = now;
    if (document.hidden) return;
    const zoom = this.map.getZoom();
    if (zoom < VEHICLE_MIN_ZOOM) {
      if (!this.cleared) this.write([]);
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
    const lookAhead = Math.max(0.25, this.kmPerPixel(this.map.getZoom()) * 9);
    this.write(
      this.vehicles.map((v) => {
        const homebound = v.odo >= v.leg.length;
        const s = homebound ? v.leg.length * 2 - v.odo : v.odo;
        // Heading is taken across a few screen pixels so meanders never make a model jitter
        const a = pointOnRoute(v.leg, s - lookAhead);
        const b = pointOnRoute(v.leg, s + lookAhead);
        const azimuth = Math.atan2((b[0] - a[0]) * Math.cos(((a[1] + b[1]) / 2) * D2R), b[1] - a[1]) / D2R;
        return {
          type: "Feature",
          properties: { kind: v.kind, bearing: Math.round((azimuth + (homebound ? 180 : 0) + 360) % 360) },
          geometry: { type: "Point", coordinates: pointOnRoute(v.leg, s) },
        };
      })
    );
  };

  private write(features: GeoJSON.Feature[]): void {
    const source = this.map.getSource(SOURCE) as maplibregl.GeoJSONSource | undefined;
    source?.setData({ type: "FeatureCollection", features });
  }
}
