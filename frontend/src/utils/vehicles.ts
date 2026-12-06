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
export const VEHICLE_MIN_ZOOM = 3.2;
const SOURCE = "fleet-geo";
const FRAME_MS = 33;
/** Smooth, realistic cruise speeds in screen pixels per second. */
const SPEED_PX: Record<VehicleKind, number> = { barge: 14, lighter: 10.5, truck: 16, plane: 38 };
/** Port/runway dwell duration (seconds) for realistic turnaround instead of instant 180° flips. */
const DWELL_SEC: Record<VehicleKind, number> = { barge: 2.2, lighter: 1.8, truck: 1.7, plane: 1.0 };
/** Emergency sorties drawn for the archived "as it was in 2026" season. */
const FACT_PLANES = 4;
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
    fleet = { barge: 1, lighter: 0, truck: 1, plane: FACT_PLANES };
  } else {
    const flying = input.aviationFlights > 0 || input.aviationTons > 0.5;
    const ratio = input.aviationFlights / Math.max(1, input.factFlights ?? 100);
    fleet = {
      barge: !hasFlows || input.riverTons > 0.5 ? 3 : 0,
      lighter: input.lighterageTons > 0.5 ? (input.lighterageTons > 5000 ? 2 : 1) : 0,
      truck: input.winterRoadTons > 0.5 ? 2 : input.allowWinterRoad ? 1 : 0,
      plane: flying ? Math.max(input.aviationFlights >= 10 ? 2 : 1, Math.min(MAX_PLANES, Math.round(FACT_PLANES * ratio))) : 0,
    };
  }
  if (input.seasonFilter === "navigation") {
    fleet = { ...fleet, plane: Math.min(fleet.plane, 2), truck: 0 };
  } else if (input.seasonFilter === "dead_gap") {
    fleet = { ...fleet, barge: 0, lighter: 0, truck: 0 };
  } else if (input.seasonFilter === "winter") {
    fleet = { barge: 0, lighter: 0, plane: Math.min(fleet.plane, 2), truck: fleet.truck ? Math.min(3, fleet.truck + 1) : 0 };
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

const DECK_DARK = "#21272e";

function hullGrad(g: CanvasRenderingContext2D, halfW: number, bright = "#f7f6f3", mid = "#e4e6e9", edge = "#bfc7d0"): CanvasGradient {
  const grad = g.createLinearGradient(-halfW, 0, halfW, 0);
  grad.addColorStop(0, edge);
  grad.addColorStop(0.38, bright);
  grad.addColorStop(0.68, mid);
  grad.addColorStop(1, edge);
  return grad;
}

function bowWave(p: Pen, bowY: number, spread: number, len: number, alpha = 0.65): void {
  if (p.pass === "halo") return;
  const { g } = p;
  const grad = g.createLinearGradient(0, bowY, 0, bowY + len);
  grad.addColorStop(0, `rgba(235, 248, 255, ${alpha})`);
  grad.addColorStop(1, "rgba(235, 248, 255, 0)");
  g.strokeStyle = grad;
  g.lineWidth = 1.05;
  for (const side of [-1, 1]) {
    g.beginPath();
    g.moveTo(0, bowY - 0.5);
    g.quadraticCurveTo(side * (spread * 0.62), bowY + len * 0.35, side * spread, bowY + len);
    g.stroke();
  }
}

function sternWake(p: Pen, fromY: number, spread: number, length: number, alpha = 0.72): void {
  if (p.pass === "halo") return;
  const { g } = p;
  // Soft inner foam core
  const foam = g.createLinearGradient(0, fromY, 0, fromY + length * 0.85);
  foam.addColorStop(0, `rgba(224, 244, 255, ${alpha * 0.52})`);
  foam.addColorStop(1, "rgba(224, 244, 255, 0)");
  g.fillStyle = foam;
  g.beginPath();
  g.moveTo(-2.4, fromY);
  g.lineTo(2.4, fromY);
  g.lineTo(spread * 0.72, fromY + length * 0.85);
  g.lineTo(-spread * 0.72, fromY + length * 0.85);
  g.closePath();
  g.fill();
  // Crisp outer Kelvin wake arms
  const arm = g.createLinearGradient(0, fromY, 0, fromY + length);
  arm.addColorStop(0, `rgba(236, 249, 255, ${alpha})`);
  arm.addColorStop(1, "rgba(236, 249, 255, 0)");
  g.strokeStyle = arm;
  g.lineWidth = 0.95;
  for (const side of [-1, 1]) {
    g.beginPath();
    g.moveTo(side * 2.5, fromY);
    g.quadraticCurveTo(side * (spread * 0.45), fromY + length * 0.5, side * spread, fromY + length);
    g.stroke();
  }
}

function navLights(p: Pen, x: number, y: number, r = 0.9): void {
  if (p.pass === "halo") return;
  p.circle(-x, y, r, "#ef4444"); // Port (red)
  p.circle(x, y, r, "#22c55e"); // Starboard (green)
}

/**
 * Dry-cargo / fuel river vessel ("Ленанефть / СТ"):
 * - `mode="loaded"`: full cargo hatches + deck piping + strong bow wave & wake (290 cm draft, p50 + 15 cm)
 * - `mode="empty"`: recessed dark ballast hold + lighter wake (140 cm draft, p05 return)
 * - `mode="stalled"`: no wake + amber-red standby beacon ring (Fact 2026 demurrage)
 */
function drawRiverVessel(p: Pen, mode: "loaded" | "empty" | "stalled"): void {
  const { g } = p;
  if (mode === "stalled" && p.pass === "body") {
    // Pulsed-look static standby ring around stalled hull
    g.save();
    g.beginPath();
    g.ellipse(0, -1, 11.8, 28, 0, 0, Math.PI * 2);
    g.fillStyle = "rgba(245, 158, 11, 0.16)";
    g.fill();
    g.strokeStyle = "rgba(245, 158, 11, 0.88)";
    g.lineWidth = 1.25;
    g.setLineDash([3.2, 2.4]);
    g.stroke();
    g.restore();
  }
  if (mode === "loaded") {
    bowWave(p, -26, 7.2, 11, 0.65);
    sternWake(p, 20, 7.6, 15, 0.78);
  } else if (mode === "empty") {
    bowWave(p, -26, 5.5, 8, 0.42);
    sternWake(p, 20, 6.0, 11, 0.52);
  }
  // Sculpted steel hull with red-rust boot-top accent on loaded/stalled
  const hullFill = p.pass === "body" ? hullGrad(g, 6.2, "#f8f7f4", "#e3e7ec", "#b7c0cb") : "#ffffff";
  p.shape(
    (ctx) => {
      ctx.moveTo(0, -26);
      ctx.bezierCurveTo(3.8, -22, 6.2, -16, 6.2, -9.5);
      ctx.lineTo(6.2, 16.5);
      ctx.quadraticCurveTo(6.2, 20.5, 2.8, 21);
      ctx.lineTo(-2.8, 21);
      ctx.quadraticCurveTo(-6.2, 20.5, -6.2, 16.5);
      ctx.lineTo(-6.2, -9.5);
      ctx.bezierCurveTo(-6.2, -16, -3.8, -22, 0, -26);
    },
    hullFill,
    0.75
  );
  // Forecastle dark deck & bow centerline
  if (p.pass === "body") {
    p.shape(
      (ctx) => {
        ctx.moveTo(0, -24.2);
        ctx.bezierCurveTo(2.4, -21.2, 4.1, -17.5, 4.3, -15.5);
        ctx.lineTo(-4.3, -15.5);
        ctx.bezierCurveTo(-4.1, -17.5, -2.4, -21.2, 0, -24.2);
      },
      "#36414d",
      0.35
    );
    p.line(
      [
        [0, -23.5],
        [0, -17.2],
      ],
      "rgba(255,255,255,0.45)",
      0.6
    );
  }
  // Cargo holds: vivid loaded hatches + piping vs recessed empty hold
  if (mode === "empty") {
    p.rect(-4.3, -14.2, 8.6, 22.8, "#333e49", 0.7, 0.55);
    if (p.pass === "body") {
      p.rect(-3.5, -13.3, 7.0, 21.0, "#27313b", 0.4, 0);
      for (const y of [-9.5, -5.5, -1.5, 2.5, 6.0]) {
        p.line(
          [
            [-3.3, y],
            [3.3, y],
          ],
          "rgba(180, 196, 212, 0.22)",
          0.55
        );
      }
    }
  } else {
    const hatchGrad = p.pass === "body" ? hullGrad(g, 4.4, "#2d87c2", "#1c6799", "#144b70") : "#1c6799";
    p.rect(-4.4, -14.2, 8.8, 22.8, hatchGrad, 0.8, 0.55);
    if (p.pass === "body") {
      // 3 discrete cargo hatch bays + orange fuel manifold spine
      for (const y of [-7.0, 0.5]) {
        p.line(
          [
            [-4.3, y],
            [4.3, y],
          ],
          "rgba(240, 248, 255, 0.65)",
          0.7
        );
      }
      p.line(
        [
          [0, -13.4],
          [0, 7.8],
        ],
        mode === "stalled" ? "#f59e0b" : "#e36432",
        1.15
      );
      for (const y of [-10.8, -3.3, 4.2]) {
        p.rect(-2.8, y - 1.3, 5.6, 2.6, "rgba(255,255,255,0.2)", 0.35, 0);
      }
    }
  }
  // Tiered white aft superstructure, panoramic bridge & radar
  p.rect(-4.3, 9.6, 8.6, 8.2, "#ffffff", 1.0, 0.55);
  p.rect(-3.4, 10.6, 6.8, 2.1, DECK_DARK, 0.45, 0);
  if (p.pass === "body") {
    p.rect(-2.2, 13.6, 4.4, 2.6, "#dce3ea", 0.5, 0.35);
    p.circle(0, 14.9, 0.8, mode === "stalled" ? "#ef4444" : "#38bdf8");
    navLights(p, 5.2, 11.4, 0.85);
  }
}

/** Shallow-draft Arctic pusher-tug + lighter barge (паузка, 190 cm draft). */
function drawLighter(p: Pen): void {
  const { g } = p;
  bowWave(p, -25.5, 8.8, 8.5, 0.52);
  sternWake(p, 24.5, 6.8, 12, 0.68);
  // Wide flat steel bow ramp
  p.shape(
    (ctx) => {
      ctx.moveTo(-6.0, -25.5);
      ctx.lineTo(6.0, -25.5);
      ctx.lineTo(8.2, -21.2);
      ctx.lineTo(-8.2, -21.2);
    },
    "#8e98a3",
    0.65
  );
  // Wide shallow deck barge hull
  const bargeFill = p.pass === "body" ? hullGrad(g, 8.2, "#ebb654", "#d69833", "#ad751e") : "#d69833";
  p.rect(-8.2, -21.2, 16.4, 27.6, bargeFill, 1.1, 0.7);
  if (p.pass === "body") {
    // Side bulwarks & organized deck cargo (containers + fuel packs)
    p.rect(-6.3, -18.8, 5.7, 10.4, "#f4ecdc", 0.55, 0.4);
    p.rect(0.6, -18.8, 5.7, 10.4, "#246c9c", 0.55, 0.4);
    p.rect(-6.3, -6.8, 12.6, 10.2, "#efe4cd", 0.55, 0.4);
    p.line(
      [
        [-6.2, -1.7],
        [6.2, -1.7],
      ],
      "rgba(21,21,20,0.28)",
      0.55
    );
    // Twin steel push-knees (упоры сцепки)
    p.rect(-4.2, 5.8, 1.9, 3.6, DECK_DARK, 0.3, 0);
    p.rect(2.3, 5.8, 1.9, 3.6, DECK_DARK, 0.3, 0);
  }
  // Compact pusher-tug astern
  const tugFill = p.pass === "body" ? hullGrad(g, 5.0, "#f8f7f4", "#dde3ea", "#b4bec9") : "#f2f1ee";
  p.shape(
    (ctx) => {
      ctx.moveTo(-4.8, 8.6);
      ctx.lineTo(4.8, 8.6);
      ctx.lineTo(4.8, 19.6);
      ctx.quadraticCurveTo(4.8, 24.0, 0, 24.4);
      ctx.quadraticCurveTo(-4.8, 24.0, -4.8, 19.6);
    },
    tugFill,
    0.7
  );
  p.rect(-3.3, 11.4, 6.6, 6.2, "#ffffff", 0.8, 0.5);
  p.rect(-2.5, 12.2, 5.0, 1.6, DECK_DARK, 0.35, 0);
  if (p.pass === "body") {
    p.circle(-1.2, 16.0, 0.65, "#475569");
    p.circle(1.2, 16.0, 0.65, "#475569");
    navLights(p, 4.4, 13.0, 0.8);
  }
}

/** Arctic 6×6 winter-road fuel tanker tractor with warm dual headlight cones. */
function drawWinterTruck(p: Pen): void {
  const { g } = p;
  // Warm dual headlight beams on body pass only (no dark halo around light)
  if (p.pass === "body") {
    for (const side of [-1, 1]) {
      const lx = side * 3.4;
      const beam = g.createLinearGradient(lx, -22, lx, -34);
      beam.addColorStop(0, "rgba(255, 246, 200, 0.56)");
      beam.addColorStop(1, "rgba(255, 246, 200, 0)");
      g.fillStyle = beam;
      g.beginPath();
      g.moveTo(lx - 0.9, -22.5);
      g.lineTo(lx + 0.9, -22.5);
      g.lineTo(lx + 3.4, -34);
      g.lineTo(lx - 3.4, -34);
      g.closePath();
      g.fill();
    }
  }
  const axle = (y: number, half: number) => {
    p.rect(-half - 2.0, y - 1.8, 2.0, 3.6, DECK_DARK, 0.45, 0);
    p.rect(half, y - 1.8, 2.0, 3.6, DECK_DARK, 0.45, 0);
  };
  for (const y of [-17.5, -6.5, -2.5]) axle(y, 5.0);
  for (const y of [13.2, 17.2, 21.2]) axle(y, 5.2);

  // Polar-orange Arctic cab
  const cabFill = p.pass === "body" ? hullGrad(g, 5.2, "#ef6735", "#d94f22", "#a93814") : "#d94f22";
  p.rect(-5.2, -22.8, 10.4, 8.2, cabFill, 1.4, 0.7);
  p.rect(-4.1, -21.8, 8.2, 2.3, DECK_DARK, 0.55, 0);
  // Tractor mid-chassis tank & fifth wheel
  const tankFill = p.pass === "body" ? hullGrad(g, 5.2, "#f2f6fa", "#c7d1dc", "#8e9ba8") : "#cbd5e1";
  p.rect(-4.8, -14.2, 9.6, 13.0, tankFill, 2.8, 0.65);
  p.rect(-1.2, -0.8, 2.4, 2.6, DECK_DARK, 0.3, 0);
  // Cylindrical fuel tanker semitrailer with specular sheen & manway hatches
  p.rect(-5.4, 2.0, 10.8, 22.8, tankFill, 3.2, 0.7);
  if (p.pass === "body") {
    p.line(
      [
        [0, -13.0],
        [0, -2.2],
      ],
      "rgba(255,255,255,0.6)",
      0.8
    );
    p.line(
      [
        [-5.2, 6.2],
        [5.2, 6.2],
      ],
      "#e35a2b",
      1.15
    );
    for (const y of [10.0, 15.2, 20.4]) {
      p.circle(0, y, 1.25, "#64748b", 0.35);
    }
    // Tail brake lights & amber roof beacon
    p.circle(0, -18.2, 0.85, "#fbbf24");
    p.circle(-3.8, 24.4, 0.8, "#ef4444");
    p.circle(3.8, 24.4, 0.8, "#ef4444");
  }
}

/** Antonov An-26 transport aircraft: high straight wing, spinning turboprop discs, nav lights. */
function drawAircraft(p: Pen, solidShadow = false): void {
  const { g } = p;
  const wingFill: FillLike = solidShadow
    ? "#000000"
    : p.pass === "body"
      ? hullGrad(g, 23, "#ffffff", "#e5ecf3", "#b8c5d4")
      : "#ffffff";
  const bodyFill: FillLike = solidShadow
    ? "#000000"
    : p.pass === "body"
      ? hullGrad(g, 3.0, "#ffffff", "#e9eff5", "#bcc7d4")
      : "#ffffff";
  const detail = solidShadow ? "#000000" : DECK_DARK;

  // High straight tapered wing
  p.shape(
    (ctx) => {
      ctx.moveTo(-23.5, -2.2);
      ctx.lineTo(-4.8, -5.0);
      ctx.lineTo(4.8, -5.0);
      ctx.lineTo(23.5, -2.2);
      ctx.lineTo(23.5, 0.7);
      ctx.lineTo(4.8, 2.2);
      ctx.lineTo(-4.8, 2.2);
      ctx.lineTo(-23.5, 0.7);
    },
    wingFill,
    solidShadow ? 0 : 0.7
  );
  // Flap/aileron line
  if (!solidShadow && p.pass === "body") {
    p.line(
      [
        [-21.5, -0.3],
        [-5.2, 0.9],
      ],
      "rgba(30,41,59,0.28)",
      0.55
    );
    p.line(
      [
        [5.2, 0.9],
        [21.5, -0.3],
      ],
      "rgba(30,41,59,0.28)",
      0.55
    );
  }
  // Twin turboprop engine nacelles + translucent spinning propeller discs
  for (const x of [-8.4, 8.4]) {
    p.rect(x - 1.85, -9.8, 3.7, 11.4, bodyFill, 1.5, solidShadow ? 0 : 0.6);
    if (!solidShadow && p.pass === "body") {
      // Translucent spinning prop blur disc
      g.save();
      g.beginPath();
      g.ellipse(x, -10.4, 4.9, 1.25, 0, 0, Math.PI * 2);
      g.fillStyle = "rgba(226, 240, 255, 0.55)";
      g.fill();
      g.strokeStyle = "rgba(15, 23, 42, 0.45)";
      g.lineWidth = 0.65;
      g.stroke();
      g.restore();
    } else if (solidShadow && p.pass === "body") {
      p.line(
        [
          [x - 4.6, -10.2],
          [x + 4.6, -10.2],
        ],
        detail,
        0.9
      );
    }
  }
  // Tailplane
  p.shape(
    (ctx) => {
      ctx.moveTo(-9.2, 16.4);
      ctx.lineTo(-1.8, 13.8);
      ctx.lineTo(1.8, 13.8);
      ctx.lineTo(9.2, 16.4);
      ctx.lineTo(9.2, 18.6);
      ctx.lineTo(-9.2, 18.6);
    },
    wingFill,
    solidShadow ? 0 : 0.65
  );
  // Sculpted cylindrical fuselage
  p.shape(
    (ctx) => {
      ctx.moveTo(0, -22.5);
      ctx.bezierCurveTo(2.2, -21.2, 2.9, -18.2, 2.9, -14.2);
      ctx.lineTo(2.9, 10.6);
      ctx.lineTo(1.2, 21.5);
      ctx.lineTo(-1.2, 21.5);
      ctx.lineTo(-2.9, 10.6);
      ctx.lineTo(-2.9, -14.2);
      ctx.bezierCurveTo(-2.9, -18.2, -2.2, -21.2, 0, -22.5);
    },
    bodyFill,
    solidShadow ? 0 : 0.72
  );
  if (!solidShadow && p.pass === "body") {
    // Cockpit glass, polar aviation stripe & dorsal fin highlight
    p.rect(-1.85, -19.2, 3.7, 2.0, detail, 0.7, 0);
    p.line(
      [
        [0, -13.5],
        [0, 11.0],
      ],
      "rgba(0, 98, 255, 0.72)",
      0.85
    );
    p.line(
      [
        [0, 12.8],
        [0, 20.8],
      ],
      "rgba(30, 41, 59, 0.45)",
      0.95
    );
    // Wingtip nav lights (red port, green starboard) + tail strobe
    p.circle(-23.2, -0.8, 1.05, "#ef4444");
    p.circle(23.2, -0.8, 1.05, "#22c55e");
    p.circle(0, 21.4, 0.85, "#ffffff");
  }
}

interface IconSpec {
  name: SpriteName;
  w: number;
  h: number;
  draw: (p: Pen) => void;
}

const ICON_SPECS: IconSpec[] = [
  { name: "river_vessel", w: 22, h: 76, draw: (p) => drawRiverVessel(p, "loaded") },
  { name: "river_vessel_empty", w: 22, h: 76, draw: (p) => drawRiverVessel(p, "empty") },
  { name: "river_vessel_stalled", w: 28, h: 76, draw: (p) => drawRiverVessel(p, "stalled") },
  { name: "lighter", w: 26, h: 78, draw: drawLighter },
  { name: "winter_truck", w: 24, h: 70, draw: drawWinterTruck },
  { name: "aircraft", w: 54, h: 54, draw: (p) => drawAircraft(p, false) },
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
    canvasIcon(54, 54, "rgba(0,0,0,0)", (p) => {
      p.g.filter = "blur(1.6px)";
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
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2.5, 0.46, 4.5, 0.64, 7, 0.82, 10, 1.0, 12.5, 1.15],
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
      "icon-opacity": 0.34,
      "icon-translate": [10, 14],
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
  /** Odometer over the round trip: [0, length) outbound, [length, 2·length) homebound. */
  odo: number;
  /** Remaining dwell seconds at port/runway turn-around (0 while cruising). */
  dwell: number;
  dwellTotal: number;
  turnFrom: number;
  turnTo: number;
  /** Exponentially damped heading (degrees) so ships never twitch on river meanders. */
  smoothBearing: number | null;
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

function slerpAngle(from: number, to: number, t: number): number {
  const smooth = t * t * (3 - 2 * t);
  let diff = ((to - from + 540) % 360) - 180;
  if (Math.abs(diff) > 179.5) diff = 180;
  return (from + diff * smooth + 360) % 360;
}

function dampAngle(current: number, target: number, alpha: number): number {
  const diff = ((target - current + 540) % 360) - 180;
  return (current + diff * alpha + 360) % 360;
}

/** 3-point Gaussian centerline smoothing so vessels glide along the fairway instead of jerking on sharp meanders. */
function fairwayPoint(route: Route, s: number, halfWindowKm: number): LngLat {
  if (halfWindowKm <= 0.1 || route.length < halfWindowKm * 3) return pointOnRoute(route, s);
  const c = pointOnRoute(route, s);
  const a = pointOnRoute(route, s - halfWindowKm);
  const b = pointOnRoute(route, s + halfWindowKm);
  return [a[0] * 0.22 + c[0] * 0.56 + b[0] * 0.22, a[1] * 0.22 + c[1] * 0.56 + b[1] * 0.22];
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
    const next: Vehicle[] = VEHICLE_KINDS.flatMap((kind) => {
      const available = legs[kind];
      if (!available.length) return [];
      const ordered = [...available].sort((a, b) => b.length - a.length);
      return Array.from({ length: counts[kind] }, (_, i) => {
        const leg = ordered[i % ordered.length];
        const old = previous.filter((v) => v.kind === kind)[i];
        const keeps = old && Math.abs(old.leg.length - leg.length) < 0.01;
        const phase = golden(i + VEHICLE_KINDS.indexOf(kind) * 3);
        return {
          kind,
          leg,
          odo: keeps ? old.odo : phase * leg.length * 2,
          dwell: keeps ? old.dwell : 0,
          dwellTotal: keeps ? old.dwellTotal : DWELL_SEC[kind],
          turnFrom: keeps ? old.turnFrom : 0,
          turnTo: keeps ? old.turnTo : 0,
          smoothBearing: keeps ? old.smoothBearing : null,
          stalled: false,
          stalledS: 0,
        };
      });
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
            dwell: 0,
            dwellTotal: 0,
            turnFrom: 0,
            turnTo: 0,
            smoothBearing: null,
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
      const cycle = v.leg.length * 2;
      v.dwell = 0;
      v.smoothBearing = null;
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
    const lookAheadBase = Math.max(0.5, kmPerPx * 10);
    const lookAheadRiver = Math.max(1.8, kmPerPx * 22);
    const rampKm = Math.max(6, kmPerPx * 28);

    for (const v of this.vehicles) {
      if (v.stalled) continue;
      const len = v.leg.length;
      if (len <= 0.1) continue;
      const isWater = v.kind === "barge" || v.kind === "lighter";
      const lookAhead = isWater ? lookAheadRiver : lookAheadBase;

      // Port / runway turnaround dwell with smooth rotation
      if (v.dwell > 0) {
        v.dwell = Math.max(0, v.dwell - seconds);
        const progress = v.dwellTotal > 0 ? 1 - v.dwell / v.dwellTotal : 1;
        const turnT = Math.max(0, Math.min(1, (progress - 0.35) / 0.65));
        v.smoothBearing = slerpAngle(v.turnFrom, v.turnTo, turnT);
        continue;
      }

      const homebound = v.odo >= len;
      const s = homebound ? len * 2 - v.odo : v.odo;
      const distEnd = Math.min(s, len - s);
      // Smoothly ease speed near port approaches
      const ease = Math.min(1, Math.max(0.32, distEnd / rampKm));
      // Fact-mode river vessels move cautiously
      const modeScale = this.ctx.mapMode === "fact" && v.kind === "barge" ? 0.65 : 1;
      const step = SPEED_PX[v.kind] * kmPerPx * seconds * ease * modeScale;
      const prevOdo = v.odo;
      const nextOdo = prevOdo + step;

      if (!homebound && nextOdo >= len) {
        // Arrived at destination port → pause to unload and smoothly turn homebound
        v.odo = len;
        v.dwellTotal = DWELL_SEC[v.kind];
        v.dwell = v.dwellTotal;
        v.turnFrom = v.smoothBearing ?? headingAt(v.leg, len, lookAhead, false);
        v.turnTo = headingAt(v.leg, len, lookAhead, true);
      } else if (homebound && nextOdo >= len * 2) {
        // Returned to base port → pause to load and smoothly turn outbound
        v.odo = 0;
        v.dwellTotal = DWELL_SEC[v.kind];
        v.dwell = v.dwellTotal;
        v.turnFrom = v.smoothBearing ?? headingAt(v.leg, 0, lookAhead, true);
        v.turnTo = headingAt(v.leg, 0, lookAhead, false);
      } else {
        v.odo = nextOdo % (len * 2);
        const newHomebound = v.odo >= len;
        const newS = newHomebound ? len * 2 - v.odo : v.odo;
        const target = headingAt(v.leg, newS, lookAhead, newHomebound);
        if (v.smoothBearing === null) {
          v.smoothBearing = target;
        } else {
          // Low-pass angular inertia: ships glide smoothly around meanders without wobbling
          const rate = isWater ? 2.6 : 5.5;
          v.smoothBearing = dampAngle(v.smoothBearing, target, 1 - Math.exp(-seconds * rate));
        }
      }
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
      if (v.dwell > 0) {
        return homebound
          ? "Речное судно · Разгрузка груза 1-й кат. в порту · 411-ФЗ"
          : "Речное судно · Погрузка ТЭР на базе · Проверка осадки 290 см";
      }
      return homebound
        ? "Речное судно (порожний возврат) · Осадка 140 см (гарантия p05)"
        : "Речное судно (груз 1-й кат.) · Осадка 290 см (p50 + 15 см УКЦ)";
    }
    if (v.kind === "lighter") {
      return v.dwell > 0
        ? "Толкач + баржа-паузка · Перевалка груза на рейде переката"
        : "Толкач + баржа-паузка · Осадка 190 см · Челночный проход мелководья";
    }
    if (v.kind === "truck") {
      return v.dwell > 0
        ? "Автозимник (бензовоз 6×6) · Слив топлива в пункте доставки"
        : "Автозимник (бензовоз 6×6) · Дозавоз после ледостава · 411-ФЗ";
    }
    if (this.ctx.mapMode === "fact") {
      const f = this.ctx.factFlights;
      return f
        ? `Ан-26 (аварийный авиамост · Факт 2026) · ${Math.round(f)} рейсов за сезон`
        : "Ан-26 (аварийный авиамост · Факт 2026) · Экстренный вывоз";
    }
    const planF = this.ctx.aviationFlights ?? 0;
    return planF > 0
      ? `Ан-26 (план MILP · 411-ФЗ) · ${Math.round(planF)} рейсов · Точечный дозавоз`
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
    const lookAheadBase = Math.max(0.5, kmPerPx * 10);
    const lookAheadRiver = Math.max(1.8, kmPerPx * 22);
    const fairwayHalfKm = Math.min(14, kmPerPx * 6);
    for (let i = 0; i < this.vehicles.length; i++) {
      const v = this.vehicles[i];
      const feat = this.features[i];
      const props = feat.properties as { kind: VehicleKind; icon: SpriteName; bearing: number; tooltip: string };
      const isWater = v.kind === "barge" || v.kind === "lighter";
      const lookAhead = isWater ? lookAheadRiver : lookAheadBase;

      if (v.stalled) {
        const pos = fairwayPoint(v.leg, v.stalledS, fairwayHalfKm);
        props.icon = "river_vessel_stalled";
        props.bearing = Math.round(headingAt(v.leg, v.stalledS, lookAhead, false) * 10) / 10;
        props.tooltip = this.tooltipFor(v, false);
        feat.geometry.coordinates[0] = pos[0];
        feat.geometry.coordinates[1] = pos[1];
        continue;
      }

      const homebound = v.odo >= v.leg.length;
      const s = homebound ? v.leg.length * 2 - v.odo : v.odo;
      const pos = isWater ? fairwayPoint(v.leg, s, fairwayHalfKm) : pointOnRoute(v.leg, s);

      if (v.kind === "barge") {
        props.icon = homebound && v.dwell === 0 ? "river_vessel_empty" : "river_vessel";
      } else {
        props.icon = VEHICLE_ICON[v.kind];
      }

      if (v.smoothBearing === null) {
        v.smoothBearing = headingAt(v.leg, s, lookAhead, homebound);
      }
      props.bearing = Math.round(v.smoothBearing * 10) / 10;

      props.tooltip = this.tooltipFor(v, homebound);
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
