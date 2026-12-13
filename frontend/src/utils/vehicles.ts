/**
 * Animated transport models on the delivery routes (100% offline, no extra dependencies).
 *
 * - High-detail top-down engineering sprites rendered on <canvas> at 2× Retina:
 *   · river vessel (separate loaded outbound & ballast homebound sprites + stalled Fact 2026 anchorage state)
 *   · pusher-tug + shallow-draft lighter barge (паузка)
 *   · Antonov An-26 transport with spinning propeller discs, nav lights and ground shadow
 *   · Arctic 6×6 fuel tanker semitrailer with warm dual headlight beams
 * - Dispatch-coupled motion: smooth port deceleration, unloading dwell with gradual turn-around,
 *   loaded outbound (p50 + 15 cm) → empty return (p05), Fact 2026 demurrage near choked rifts,
 *   and live hover telemetry per unit.
 * - Hidden over the globe; a single static frame under `prefers-reduced-motion`.
 */

import type maplibregl from "maplibre-gl";

export type VehicleKind = "barge" | "lighter" | "plane" | "truck";
export const VEHICLE_KINDS: VehicleKind[] = ["barge", "lighter", "plane", "truck"];
export type FleetCounts = Record<VehicleKind, number>;
export type LngLat = [number, number];

/** Below this zoom the globe overview would turn into clutter. */
export const VEHICLE_MIN_ZOOM = 4.2;
const SOURCE = "fleet-geo";
const FRAME_MS = 33;
/** Smooth, realistic cruise speeds in screen pixels per second. */
const SPEED_PX: Record<VehicleKind, number> = { barge: 14, lighter: 10.5, truck: 16, plane: 38 };
/** Emergency sorties drawn for the archived "as it was in 2026" season. */
const FACT_PLANES = 5;
const MAX_PLANES = 4;
/** Share of a round trip a vessel covers per day of the forecast horizon. */
const DAY_SHARE = 0.045;

// ---------------------------------------------------------------------------
// Fleet composition & dispatch context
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

export interface FleetCriticalNode {
  name: string;
  lon: number;
  lat: number;
  depthCm?: number;
  draftCm?: number;
}

export interface FleetSceneContext {
  mapMode: "fact" | "plan" | "diff";
  regionId: string;
  criticalNodes?: FleetCriticalNode[];
  aviationFlights?: number;
  factFlights?: number | null;
  lighterageTons?: number;
}

/**
 * "Fact 2026" is aviation-heavy with a stalled river fleet; the MILP plan favours barges,
 * lighterage and winter road, and its aircraft shrink strictly in proportion to real sorties.
 */
export function composeFleet(input: FleetInput): FleetCounts {
  const hasFlows = input.riverTons + input.lighterageTons + input.winterRoadTons + input.aviationTons > 1;
  let fleet: FleetCounts;
  if (input.mapMode === "fact") {
    fleet = { barge: 4, lighter: 0, truck: 2, plane: FACT_PLANES };
  } else {
    const flying = input.aviationFlights > 0 || input.aviationTons > 0.5;
    const ratio = input.aviationFlights / Math.max(1, input.factFlights ?? 100);
    fleet = {
      barge: !hasFlows || input.riverTons > 0.5 ? 10 : 0,
      lighter: input.lighterageTons > 0.5 ? 3 : 0,
      truck: input.winterRoadTons > 0.5 ? 4 : input.allowWinterRoad ? 2 : 0,
      plane: flying
        ? Math.max(2, Math.min(MAX_PLANES, Math.round(FACT_PLANES * ratio) + 1))
        : 2,
    };
  }
  if (input.seasonFilter === "navigation") {
    fleet = { ...fleet, plane: Math.max(2, Math.min(fleet.plane, 3)), truck: 0 };
  } else if (input.seasonFilter === "dead_gap") {
    fleet = { ...fleet, barge: 0, lighter: 0, truck: 0 };
  } else if (input.seasonFilter === "winter") {
    fleet = { barge: 0, lighter: 0, plane: Math.min(fleet.plane, 2), truck: fleet.truck ? Math.min(5, fleet.truck + 1) : 0 };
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
export function riverLegs(line: LngLat[], stops: LngLat[], _approachKm = 420): Route[] {
  const route = makeRoute(line);
  if (route.length < MIN_LEG_KM) return [];
  const marks = stops.map((p) => locate(route, p, 35)).filter((s): s is number => s !== null);
  return legsBetween(route, [0, ...marks, route.length]);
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
// Icons — high-detail engineering top-down series, bow / nose up (2× Retina)
// ---------------------------------------------------------------------------

/** Every model is rasterised at 2× and registered with pixelRatio 2, so it stays crisp on Retina. */
const RATIO = 2;
const HALO_PX = 1.4;

export type HaloTone = "dark" | "light";
const HALO_COLOR: Record<HaloTone, string> = { dark: "rgba(9, 12, 16, 0.92)", light: "rgba(250, 249, 247, 0.95)" };
const LINE = "rgba(15, 19, 24, 0.72)";

type SpriteName =
  | "river_vessel"
  | "river_vessel_empty"
  | "river_vessel_stalled"
  | "lighter"
  | "winter_truck"
  | "aircraft";

/** Default icon name of each model kind in the sprite. */
export const VEHICLE_ICON: Record<VehicleKind, SpriteName> = {
  barge: "river_vessel",
  lighter: "lighter",
  truck: "winter_truck",
  plane: "aircraft",
};

type Pass = "halo" | "body";
type PathFn = (g: CanvasRenderingContext2D) => void;
type FillLike = string | CanvasGradient;

class Pen {
  constructor(
    readonly g: CanvasRenderingContext2D,
    readonly pass: Pass,
    readonly halo: string
  ) {}

  /** Halo pass: the outline grown by HALO_PX; body pass: the fill plus a crisp hairline edge. */
  shape(path: PathFn, fill: FillLike, edge = 0.65): void {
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

  rect(x: number, y: number, w: number, h: number, fill: FillLike, r = 0.8, edge = 0.6): void {
    this.shape((g) => g.roundRect(x, y, w, h, r), fill, edge);
  }

  circle(x: number, y: number, r: number, fill: FillLike, edge = 0): void {
    if (this.pass === "halo") return;
    const { g } = this;
    g.beginPath();
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fillStyle = fill;
    g.fill();
    if (edge > 0) {
      g.strokeStyle = LINE;
      g.lineWidth = edge;
      g.stroke();
    }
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


/** Crisp AIS-style directional river vessel marker (bow up). */
function drawRiverVessel(p: Pen, mode: "loaded" | "empty" | "stalled"): void {
  const fill =
    mode === "stalled" ? "#f59e0b" : mode === "empty" ? "#94a3b8" : "#38bdf8";
  const stroke = 0.85;
  p.shape(
    (g) => {
      g.moveTo(0, -11.5);
      g.quadraticCurveTo(4.2, -6.5, 4.4, -2.5);
      g.lineTo(4.4, 8.2);
      g.quadraticCurveTo(4.2, 10.4, 2.2, 10.8);
      g.lineTo(-2.2, 10.8);
      g.quadraticCurveTo(-4.2, 10.4, -4.4, 8.2);
      g.lineTo(-4.4, -2.5);
      g.quadraticCurveTo(-4.2, -6.5, 0, -11.5);
    },
    fill,
    stroke
  );
  if (p.pass === "body") {
    p.line(
      [
        [0, -8.5],
        [0, -3.2],
      ],
      "rgba(255,255,255,0.72)",
      1.0
    );
    p.rect(-2.4, 4.4, 4.8, 2.6, "#f8fafc", 0.6, 0);
  }
}

/** Crisp AIS-style shallow-draft barge / lighter marker (bow up). */
function drawLighter(p: Pen): void {
  p.shape(
    (g) => {
      g.moveTo(-3.6, -10.0);
      g.lineTo(3.6, -10.0);
      g.lineTo(4.8, -7.2);
      g.lineTo(4.8, 8.4);
      g.quadraticCurveTo(4.6, 10.2, 2.8, 10.4);
      g.lineTo(-2.8, 10.4);
      g.quadraticCurveTo(-4.6, 10.2, -4.8, 8.4);
      g.lineTo(-4.8, -7.2);
    },
    "#2dd4bf",
    0.85
  );
  if (p.pass === "body") {
    p.rect(-2.7, -6.5, 5.4, 10.6, "rgba(15, 23, 42, 0.22)", 0.7, 0);
    p.rect(-2.4, 5.6, 4.8, 2.4, "#f8fafc", 0.5, 0);
  }
}

/** Crisp GIS tactical convoy marker for winter-road transport (nose up). */
function drawWinterTruck(p: Pen): void {
  // Compact articulated convoy silhouette: orange cab + clean light cargo body
  p.rect(-3.1, -9.8, 6.2, 5.4, "#fb923c", 1.8, 0.8);
  p.rect(-3.4, -3.2, 6.8, 12.8, "#f1f5f9", 1.1, 0.8);
  if (p.pass === "body") {
    p.rect(-2.0, -8.4, 4.0, 1.5, "rgba(15, 23, 42, 0.55)", 0.5, 0);
    p.line(
      [
        [0, -1.2],
        [0, 7.6],
      ],
      "rgba(15, 23, 42, 0.22)",
      0.9
    );
  }
}

/** Crisp ADS-B / Flightradar24 minimalist aircraft silhouette (nose up). */
function drawAircraft(p: Pen, solidShadow = false): void {
  const fill = solidShadow ? "#090d14" : "#f8fafc";
  const edge = solidShadow ? 0 : 0.85;
  p.shape(
    (g) => {
      // Nose
      g.moveTo(0, -11.8);
      g.quadraticCurveTo(1.5, -9.8, 1.6, -5.2);
      // Right swept wing
      g.lineTo(11.4, 0.8);
      g.lineTo(11.4, 2.8);
      g.lineTo(1.6, -0.4);
      // Aft fuselage
      g.lineTo(1.3, 6.8);
      // Right horizontal stabilizer
      g.lineTo(5.2, 9.6);
      g.lineTo(5.2, 11.1);
      g.lineTo(0.8, 9.8);
      g.lineTo(0, 11.2);
      // Left mirror
      g.lineTo(-0.8, 9.8);
      g.lineTo(-5.2, 11.1);
      g.lineTo(-5.2, 9.6);
      g.lineTo(-1.3, 6.8);
      g.lineTo(-1.6, -0.4);
      g.lineTo(-11.4, 2.8);
      g.lineTo(-11.4, 0.8);
      g.lineTo(-1.6, -5.2);
      g.quadraticCurveTo(-1.5, -9.8, 0, -11.8);
    },
    fill,
    edge
  );
}

interface IconSpec {
  name: SpriteName;
  w: number;
  h: number;
  draw: (p: Pen) => void;
}

const ICON_SPECS: IconSpec[] = [
  { name: "river_vessel", w: 18, h: 30, draw: (p) => drawRiverVessel(p, "loaded") },
  { name: "river_vessel_empty", w: 18, h: 30, draw: (p) => drawRiverVessel(p, "empty") },
  { name: "river_vessel_stalled", w: 18, h: 30, draw: (p) => drawRiverVessel(p, "stalled") },
  { name: "lighter", w: 18, h: 28, draw: drawLighter },
  { name: "winter_truck", w: 18, h: 26, draw: drawWinterTruck },
  { name: "aircraft", w: 30, h: 30, draw: (p) => drawAircraft(p, false) },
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
    canvasIcon(30, 30, "rgba(0,0,0,0)", (p) => {
      p.g.filter = "blur(1.2px)";
      if (p.pass === "body") drawAircraft(p, true);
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
      "icon-size": ["interpolate", ["linear"], ["zoom"], 4.2, 0.78, 5.6, 0.96, 7.5, 1.10, 10, 1.22, 12.5, 1.32],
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
      "icon-opacity": 0.24,
      "icon-translate": [5, 7],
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
// Animation & dispatch physics
// ---------------------------------------------------------------------------

interface Vehicle {
  kind: VehicleKind;
  leg: Route;
  /** Odometer along leg: [0, length) for one-way convoy legs, [0, 2*length) for single-unit ping-pong. */
  odo: number;
  /** True when all units on this leg flow in one direction at identical speed (mathematically zero collisions). */
  oneWay: boolean;
  /** Direction for one-way legs: false = outbound loaded, true = homebound ballast. */
  reverse: boolean;
  /** True when a river vessel is stalled on anchorage near a shallow rift in Fact 2026. */
  stalled: boolean;
  stalledS: number;
  riftName?: string;
}

const golden = (i: number): number => (i * 0.618034 + 0.17) % 1;

function headingAt(route: Route, s: number, lookAhead: number, reverse: boolean): number {
  const a = pointOnRoute(route, s - lookAhead);
  const b = pointOnRoute(route, s + lookAhead);
  const az = Math.atan2((b[0] - a[0]) * Math.cos(((a[1] + b[1]) / 2) * D2R), b[1] - a[1]) / D2R;
  return (az + (reverse ? 180 : 0) + 360) % 360;
}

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
  private ctx: FleetSceneContext = { mapMode: "plan", regionId: "yakutia_2026" };

  constructor(private readonly map: maplibregl.Map) {
    registerIcons(map);
  }

  /** Replaces the fleet; vehicles that stay on an unchanged leg keep their position. */
  setScene(
    legs: Record<VehicleKind, Route[]>,
    counts: FleetCounts,
    animate: boolean,
    ctx?: FleetSceneContext
  ): void {
    if (ctx) this.ctx = ctx;
    const previous = this.vehicles.filter((v) => !v.stalled);
    // Trim endpoints slightly so vehicles turn around / wrap cleanly away from port & shoal markers
    const trimLeg = (leg: Route): Route => {
      if (leg.length < 40) return leg;
      const pad = Math.min(leg.length * 0.08, 22);
      return slice(leg, pad, leg.length - pad);
    };

    // Minimum distance between consecutive units in a same-direction convoy on the same leg
    const MIN_CONVOY_KM: Record<VehicleKind, number> = {
      barge: 175,
      lighter: 95,
      truck: 240,
      plane: 260,
    };

    const next: Vehicle[] = VEHICLE_KINDS.flatMap((kind) => {
      const available = legs[kind];
      const targetCount = counts[kind];
      if (!available.length || targetCount <= 0) return [];
      const trimmed = available
        .map(trimLeg)
        .filter((l) => l.length >= MIN_LEG_KM)
        .sort((a, b) => b.length - a.length);
      if (!trimmed.length) return [];

      // Allocate slots across legs proportionally via round-robin respecting each leg's physical capacity
      const slotCap = trimmed.map((l) =>
        kind === "lighter" ? 1 : Math.max(1, Math.floor(l.length / MIN_CONVOY_KM[kind]))
      );
      const assigned = trimmed.map(() => 0);
      let remaining = targetCount;
      while (remaining > 0) {
        let progressed = false;
        for (let idx = 0; idx < trimmed.length && remaining > 0; idx++) {
          if (assigned[idx] < slotCap[idx]) {
            assigned[idx] += 1;
            remaining -= 1;
            progressed = true;
          }
        }
        if (!progressed) break;
      }

      const prevOfKind = previous.filter((v) => v.kind === kind);
      const out: Vehicle[] = [];
      let prevIdx = 0;
      for (let legIdx = 0; legIdx < trimmed.length; legIdx++) {
        const n = assigned[legIdx];
        if (!n) continue;
        const leg = trimmed[legIdx];
        // One-way synchronized convoy on every leg with 2+ units (or any river barge leg) => zero head-on crossings
        const oneWay = n > 1 || kind === "barge";
        const reverse = (legIdx + VEHICLE_KINDS.indexOf(kind)) % 2 === 1;
        const phaseShift = golden(legIdx + VEHICLE_KINDS.indexOf(kind) * 7) / n;
        for (let sIdx = 0; sIdx < n; sIdx++) {
          const old = prevOfKind[prevIdx++];
          const keeps =
            old &&
            old.oneWay === oneWay &&
            old.reverse === reverse &&
            Math.abs(old.leg.length - leg.length) < 0.5;
          const frac = ((sIdx / n) + phaseShift) % 1;
          const initialOdo = oneWay
            ? frac * leg.length
            : (reverse ? leg.length : 0) + (0.2 + frac * 0.6) * leg.length;
          out.push({
            kind,
            leg,
            odo: keeps ? old.odo : initialOdo,
            oneWay,
            reverse,
            stalled: false,
            stalledS: 0,
          });
        }
      }
      return out;
    });

    // In "Fact / Status-quo" mode, show 1–2 river vessels stalled on anchorage near choked rifts
    if (this.ctx.mapMode === "fact" && counts.barge > 0 && legs.barge.length > 0) {
      const crit = this.ctx.criticalNodes ?? [];
      const seenLegs = new Set<Route>();
      for (const node of crit.slice(0, 2)) {
        const pt: LngLat = [node.lon, node.lat];
        let bestLeg: Route | null = null;
        let bestS: number | null = null;
        for (const leg of legs.barge) {
          if (seenLegs.has(leg)) continue;
          const s = locate(leg, pt, 35);
          if (s !== null) {
            bestLeg = leg;
            bestS = s;
            break;
          }
        }
        if (bestLeg && bestS !== null) {
          seenLegs.add(bestLeg);
          // Anchor ~22 km away from the exact rift dot so the icon sits cleanly beside the marker
          const offset = bestS > bestLeg.length * 0.5 ? -22 : 22;
          const anchorS = Math.max(8, Math.min(bestLeg.length - 8, bestS + offset));
          next.push({
            kind: "barge",
            leg: bestLeg,
            odo: anchorS,
            oneWay: true,
            reverse: false,
            stalled: true,
            stalledS: anchorS,
            riftName: node.name,
          });
        }
      }
    }

    this.vehicles = next;
    // Pre-allocate GeoJSON Feature objects once per scene to avoid per-frame allocations
    this.features = this.vehicles.map((v) => ({
      type: "Feature" as const,
      properties: { kind: v.kind, icon: VEHICLE_ICON[v.kind], bearing: 0, tooltip: "" },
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

  /** Pauses the animation loop (e.g. when the tab is hidden or Ops HQ covers the map). */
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
      if (v.stalled) continue;
      const cycle = v.oneWay ? v.leg.length : v.leg.length * 2;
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
    if (this.paused || document.hidden) {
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
    for (const v of this.vehicles) {
      if (v.stalled) continue;
      const len = v.leg.length;
      if (len <= 0.1) continue;
      const modeScale = this.ctx.mapMode === "fact" && v.kind === "barge" ? 0.65 : 1;
      const cycle = v.oneWay ? len : len * 2;
      v.odo = (v.odo + SPEED_PX[v.kind] * kmPerPx * seconds * modeScale) % cycle;
    }
    this.draw();
  };

  private kmPerPixel(zoom: number): number {
    return (40075 * Math.cos(this.map.getCenter().lat * D2R)) / (512 * 2 ** zoom);
  }

  private tooltipFor(v: Vehicle, homebound: boolean): string {
    const isEvenkia = this.ctx.regionId.includes("evenkia");
    if (v.stalled) {
      const rate = isEvenkia ? "210" : "247";
      const place = v.riftName ? ` у «${v.riftName}»` : " у переката";
      return `Простой флота (Факт 2026) · Ожидание глубины${place} · ${rate} тыс. ₽/судо-сут`;
    }
    if (v.kind === "barge") {
      return homebound
        ? "Речное судно (порожний возврат) · Осадка 140 см (гарантия p05)"
        : "Речное судно (груз 1-й кат.) · Осадка 290 см (p50 + 15 см УКЦ)";
    }
    if (v.kind === "lighter") {
      return "Толкач + баржа-паузка · Осадка 190 см · Челночный проход мелководья";
    }
    if (v.kind === "truck") {
      return "Автозимник (бензовоз 6×6) · Дозавоз после ледостава · 411-ФЗ";
    }
    if (this.ctx.mapMode === "fact") {
      const f = this.ctx.factFlights;
      return f
        ? `Ан-26 (аварийный авиамост · Факт 2026) · ${Math.round(f)} рейсов за сезон`
        : "Ан-26 (аварийный авиамост · Факт 2026) · Экстренный вывоз";
    }
    const planF = this.ctx.aviationFlights ?? 0;
    return planF > 0
      ? `Ан-26 (план HiGHS LP · 411-ФЗ) · ${Math.round(planF)} рейсов · Точечный дозавоз`
      : "Ан-26 (дежурный борт 411-ФЗ)";
  }

  private draw = (): void => {
    const zoom = this.map.getZoom();
    if (!this.vehicles.length || zoom < VEHICLE_MIN_ZOOM) {
      if (!this.cleared) this.write(this.emptyFc);
      this.cleared = true;
      return;
    }
    this.cleared = false;
    const kmPerPx = this.kmPerPixel(zoom);
    // Tight tangent lookAhead so vessels hug river meanders cleanly without cutting across bends
    const lookAhead = Math.max(0.25, Math.min(7.5, kmPerPx * 2.8));
    // Screen-space deconfliction thresholds (in km at current zoom) so icons never stack or cover port badges
    const minSurfaceSepKm = kmPerPx * 28;
    const minAirSepKm = kmPerPx * 36;
    const minPortClearKm = kmPerPx * 20;
    const critPts: LngLat[] = (this.ctx.criticalNodes ?? []).map((n) => [n.lon, n.lat]);
    const placedSurface: LngLat[] = [];
    const placedAir: LngLat[] = [];
    const visible: GeoJSON.Feature<GeoJSON.Point>[] = [];

    for (let i = 0; i < this.vehicles.length; i++) {
      const v = this.vehicles[i];
      const feat = this.features[i];
      const props = feat.properties as { kind: VehicleKind; icon: SpriteName; bearing: number; tooltip: string };

      if (v.stalled) {
        const pos = pointOnRoute(v.leg, v.stalledS);
        props.icon = "river_vessel_stalled";
        props.bearing = Math.round(headingAt(v.leg, v.stalledS, lookAhead, false));
        props.tooltip = this.tooltipFor(v, false);
        feat.geometry.coordinates[0] = pos[0];
        feat.geometry.coordinates[1] = pos[1];
        placedSurface.push(pos);
        visible.push(feat);
        continue;
      }

      const homebound = v.oneWay ? v.reverse : v.odo >= v.leg.length;
      const s = v.oneWay
        ? (v.reverse ? v.leg.length - v.odo : v.odo)
        : (homebound ? v.leg.length * 2 - v.odo : v.odo);
      // Strictly dead-center on the exact river/corridor polyline (zero lateral drift)
      const pos = pointOnRoute(v.leg, s);

      const isAir = v.kind === "plane";
      if (!isAir) {
        // Keep surface icons clear of critical port/shoal exclamation badges and each other
        if (critPts.some((p) => km(p, pos) < minPortClearKm)) continue;
        if (placedSurface.some((p) => km(p, pos) < minSurfaceSepKm)) continue;
        placedSurface.push(pos);
      } else {
        if (placedAir.some((p) => km(p, pos) < minAirSepKm)) continue;
        placedAir.push(pos);
      }

      if (v.kind === "barge") {
        props.icon = homebound ? "river_vessel_empty" : "river_vessel";
      } else {
        props.icon = VEHICLE_ICON[v.kind];
      }

      const bearing = headingAt(v.leg, s, lookAhead, homebound);
      props.bearing = Math.round(bearing);
      props.tooltip = this.tooltipFor(v, homebound);
      feat.geometry.coordinates[0] = pos[0];
      feat.geometry.coordinates[1] = pos[1];
      visible.push(feat);
    }
    this.fc.features = visible;
    this.write(this.fc);
  };

  private write(data: GeoJSON.FeatureCollection<GeoJSON.Point>): void {
    if (!this.source) {
      this.source = (this.map.getSource(SOURCE) as maplibregl.GeoJSONSource | undefined) ?? null;
    }
    this.source?.setData(data);
  }
}
