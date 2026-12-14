import { useEffect, useMemo, useRef, useState } from "react";
import maplibregl, { type StyleSpecification } from "maplibre-gl";
import { Minus, Plus, Radio, X } from "lucide-react";
import {
  api,
  cleanNodeShort,
  fmtSarArea,
  fmtSarSignal,
  normalizeSarProps,
  type NormalizedSarShoal,
  type ForecastNode,
  type RegionForecast,
  type RegionItem,
  type SarShoalsGeoJson,
  type SeasonFilter,
} from "../api/client";
import {
  BASIN_BEACON_COORDS,
  BLUEMARBLE_PROTOCOL,
  loadBlueMarbleTile,
  GLOBE_CAMERA,
  GLOBE_PROJECTION,
  GLOBE_EXIT_ZOOM,
  GLOBE_FLAT_ZOOM,
  GLOBE_DESCENT,
  GLOBE_SPIN_DEG_PER_S,
  nextProjectionMode,
  smoothstep,
  globeSlant,
  labelVisibleOnGlobe,
  QualityGovernor,
  mapPixelRatio,
  buildGraticule,
  densifyAviationCorridors,
  goldenPhase,
  isFatalMapError,
  orthoPath,
  projectOrthographic,
  revealGradient,
  watchMapVisibility,
} from "../utils/globe";
import {
  MAP_CREDITS_RIVERS,
  MAP_CREDITS_SATELLITE,
  SAT_PROTOCOL,
  applyRules,
  basemapRules,
  loadBasinTile,
  mapColorsFor,
  patchStyle,
  preloadBasinTiles,
  satelliteLayers,
  satelliteSources,
  type BasemapMode,
  type MapColors,
} from "../utils/basemap";
import { PLACE_SOURCE, placeFeatures, placeLayers, placeSource, preparePlaceLabels } from "../utils/places";
import {
  FLEET_LAYER_IDS,
  FleetAnimator,
  VEHICLE_KINDS,
  segmentAround,
  setFleetHalo,
  composeFleet,
  corridorLegs,
  fleetLayers,
  fleetSource,
  riverLegs,
  shoalWindows,
  type FleetSceneContext,
  type LngLat,
  type Route,
  type VehicleKind,
} from "../utils/vehicles";
import { depthAt } from "../utils/horizon";
import type { RiskStatus } from "../ops/model";
import { GLOBE_OVERVIEW_EVENT } from "./QuickJumpModal";

export type MapCompareMode = "fact" | "plan" | "diff";
export type MapLayerMode = "milp_flows" | "disruption_risk" | "sar_shoals";

export interface NodeFlowBreakdown {
  riverTons: number;
  lighterageTons: number;
  winterRoadTons: number;
  aviationTons: number;
}

export interface MapFlowSnapshot {
  source: "baseline" | "stress" | "a2ui" | "latch" | "pareto";
  regionId: string;
  labelRu: string;
  isLiveOverride: boolean;
  depthShiftCm?: number;
  freezeShiftDays?: number;
  aviationTariffPct?: number;
  riverTons: number;
  lighterageTons: number;
  winterRoadTons: number;
  aviationTons: number;
  aviationFlights: number;
  deficitTons?: number;
  byNode?: Record<string, NodeFlowBreakdown>;
}

/** One-off "route draw" layers (line-gradient overlays shown while a plan appears). */
const FLOW_PULSE_LAYERS = [
  "flow-pulse-river",
  "flow-pulse-lighterage",
  "flow-pulse-winter",
  "flow-pulse-aviation",
] as const;
type FlowPulseLayer = (typeof FLOW_PULSE_LAYERS)[number];
const FLOW_DRAW_MS = 900;
/** Half of the 12px status dot of an HTML node marker. */
const NODE_DOT_RADIUS = 6;
const FINE_POINTER_QUERY = "(hover: hover) and (pointer: fine)";
const HAS_GLOBE_RASTER = typeof __BLUEMARBLE__ !== "undefined" && __BLUEMARBLE__;
const HAS_BASIN_TILES = typeof __SATBASINS__ !== "undefined" && __SATBASINS__;
/** Route lines stay thin and translucent so the real channel reads through; the models carry motion. */
const ROUTE_ALPHA = 0.7;
const routeWidth = (flowWidth: number) => Number(Math.max(0.9, Math.min(2.6, flowWidth * 0.42)).toFixed(2));

/** Soft river bed under the centreline: widens with zoom so it follows the real channel. */
function riverBedWidthExpr(region: string): maplibregl.ExpressionSpecification {
  const at = (active: number, other: number) => ["case", ["==", ["get", "region_id"], region], active, other];
  return ["interpolate", ["linear"], ["zoom"], 4, at(4.5, 2.5), 8, at(9, 4), 12, at(18, 6)] as unknown as maplibregl.ExpressionSpecification;
}

/** River centreline widths per zoom and active basin. */
function riverWidthExpr(region: string, active: number, extra = 0, scale = 1): maplibregl.ExpressionSpecification {
  const at = (factor: number) => [
    "case",
    ["==", ["get", "region_id"], region],
    Number((active * factor * scale + extra).toFixed(2)),
    Number((1.4 * factor * scale + extra).toFixed(2)),
  ];
  return ["interpolate", ["linear"], ["zoom"], 4, at(0.7), 7, at(0.6), 11, at(0.74)] as unknown as maplibregl.ExpressionSpecification;
}

/** Depth shown for a rift: the season period, or the day picked on the 14-day horizon. */
function nodeDepthCm(n: ForecastNode, seasonIndex: number, lastIdx: number, day: number, deltaCm: number): number {
  const base = seasonIndex >= lastIdx ? depthAt(n, day).p50 : (n.timeline[seasonIndex]?.depth_cm ?? n.forecast_min_depth_cm);
  return Math.max(0, Math.round(base + deltaCm));
}

function computeFlowStrokeWidth(
  mode: "river" | "lighterage" | "winter_road" | "aviation",
  tons: number,
  totalTons: number,
  aviationFlights = 0
): number {
  const safeTotal = Math.max(1, totalTons);
  const share = Math.max(0, Math.min(1, tons / safeTotal));
  if (mode === "river") {
    return Number((2.0 + Math.sqrt(share) * 4.2).toFixed(2));
  }
  if (mode === "lighterage") {
    if (tons <= 0.5) return 0;
    return Number((2.2 + Math.sqrt(share) * 4.4).toFixed(2));
  }
  if (mode === "winter_road") {
    if (tons <= 0.5) return 1.4;
    return Number((1.8 + Math.sqrt(share) * 4.2).toFixed(2));
  }
  // Aviation scales vividly by flights & tonnage so stress spikes pop visually
  if (tons <= 0.1 && aviationFlights <= 0) return 1.3;
  const flightBoost = Math.min(3.4, Math.sqrt(Math.max(0, aviationFlights)) * 0.36);
  return Number((1.8 + Math.sqrt(share) * 3.0 + flightBoost).toFixed(2));
}

interface RouteFeature {
  properties?: Record<string, unknown> | null;
  geometry?: { type: string; coordinates: unknown };
}

interface RouteGeo {
  rivers: RouteFeature[];
  corridors: RouteFeature[];
}

function linesOf(feature: RouteFeature): LngLat[][] {
  const g = feature.geometry;
  if (g?.type === "LineString") return [g.coordinates as LngLat[]];
  if (g?.type === "MultiLineString") return g.coordinates as LngLat[][];
  return [];
}

function polygonCentroid(geom?: { type: string; coordinates: unknown }): [number, number] | null {
  if (!geom || !geom.coordinates) return null;
  let ring: number[][] | null = null;
  if (geom.type === "Polygon") {
    ring = (geom.coordinates as number[][][])[0] ?? null;
  } else if (geom.type === "MultiPolygon") {
    ring = (geom.coordinates as number[][][][])[0]?.[0] ?? null;
  }
  if (!ring || ring.length === 0) return null;
  let sumX = 0;
  let sumY = 0;
  let count = 0;
  const limit = ring.length > 1 && ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1]
    ? ring.length - 1
    : ring.length;
  for (let i = 0; i < limit; i++) {
    const pt = ring[i];
    if (Array.isArray(pt) && pt.length >= 2) {
      sumX += pt[0];
      sumY += pt[1];
      count += 1;
    }
  }
  if (count === 0) return null;
  return [sumX / count, sumY / count];
}

interface CameraSpec {
  center: [number, number];
  zoom: number;
  pitch: number;
  bearing: number;
  bounds?: [[number, number], [number, number]];
}

const REGION_CAMERAS: Record<string, CameraSpec> = {
  // North-up, both Yakut rivers in frame (Yana on the left, Indigirka on the right)
  yakutia_2026: {
    center: [141.0, 69.75],
    zoom: 4.6,
    pitch: 0,
    bearing: 0,
    bounds: [
      [133.4, 67.7],
      [149.0, 71.9],
    ],
  },
  // Tightly framed on Lower Tunguska (p. Tura — Ilimpiya corridor, ~12% padding, zero wasted canvas)
  evenkia_2026: {
    center: [101.95, 63.92],
    zoom: 6.55,
    pitch: 14,
    bearing: 0,
    bounds: [
      [98.6, 62.95],
      [105.5, 64.75],
    ],
  },
};

/** Quick river jumps land here or closer: the zoom where the basin satellite tiles are crisp. */
const RIVER_FLY_MIN_ZOOM = 6.2;

const CORRIDOR_KIND_RU: Record<string, string> = {
  smp: "Севморпуть (подвод)",
  winter_road: "Автозимник",
  aviation: "Экстренный авиамост",
};

function escapeHtml(raw: unknown): string {
  return String(raw ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const MARKER_STATUS_RU: Record<string, string> = {
  CRITICAL: "Критическая ситуация",
  HIGH: "Высокий риск срыва",
  WARN: "Прогнозируется проблема",
  MEDIUM: "Прогнозируется проблема",
  LOW: "Штатно",
  NODATA: "Нет данных",
};

/**
 * Node card for hover / click: depth, required depths, disruption probability and a jump to the HQ.
 * The probability lives only here, never on the permanent map label.
 */
function buildNodePopup(
  n: ForecastNode,
  opts: { depth: number; probPct: number; risk: string; noData: boolean; stressCm: number; onOpen: () => void }
): { key: string; el: HTMLDivElement } {
  const key = [n.node_id, opts.depth, opts.probPct, opts.risk, opts.noData ? 1 : 0, opts.stressCm].join("|");
  const el = document.createElement("div");
  el.className = "node-pop";
  el.setAttribute("data-testid", "node-popup");
  const head = document.createElement("div");
  head.className = "node-pop-head";
  head.innerHTML = `<i class="node-pop-dot ${escapeHtml(opts.risk)}"></i><strong>${escapeHtml(cleanNodeShort(n.node_name))}</strong>`;
  const status = document.createElement("div");
  status.className = `node-pop-status ${opts.risk}`;
  status.textContent = MARKER_STATUS_RU[opts.risk] ?? "";
  el.append(head, status);
  if (opts.noData) {
    const empty = document.createElement("div");
    empty.className = "node-pop-sub";
    empty.textContent = "Нет данных за выбранную дату — статус не определён.";
    el.append(empty);
  } else {
    const rows: [string, string][] = [
      ["Прогноз глубины", `${opts.depth} см${opts.stressCm ? ` (${opts.stressCm > 0 ? "+" : ""}${opts.stressCm} см сценарий)` : ""}`],
      ["Нужно судну с грузом", `${n.required_loaded_draft_cm} см`],
      ["Мелкосидящей барже", `${n.lighterage_draft_cm} см`],
      ["Вероятность срыва", `${opts.probPct}%`],
    ];
    const grid = document.createElement("dl");
    grid.className = "node-pop-grid";
    for (const [k, v] of rows) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      grid.append(dt, dd);
    }
    const sub = document.createElement("div");
    sub.className = "node-pop-sub";
    const shoal = n.limiting_shoal?.trim() ?? "";
    const shoalText = !shoal ? "" : /^перекат/i.test(shoal) ? shoal : `Перекат ${shoal}`;
    // «Бар р. Яна / Нижнеянск (входной перекат)» → the settlement after the slash
    const alias = n.node_name.split("/")[1]?.split("(")[0].trim() ?? "";
    const place = /перекат/i.test(alias) ? "" : alias;
    sub.textContent = [place, shoalText].filter(Boolean).join(" · ");
    el.append(grid, sub);
  }
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "alert-pop-btn node-pop-btn";
  btn.setAttribute("data-testid", "node-open-hq");
  btn.append(document.createTextNode("Открыть в Штабе"));
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    opts.onOpen();
  });
  el.append(btn);
  return { key, el };
}


// Blue Marble loads directly via native HTTPS + browser HTTP cache (no eager JS prefetch flood on cold start).

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches)
  );
}

interface FallbackGeoFeature {
  properties?: Record<string, unknown>;
  geometry?: {
    type: string;
    coordinates: unknown;
  };
}

interface FallbackGeoData {
  land: FallbackGeoFeature[];
  riversCtx: FallbackGeoFeature[];
  riversTarget: FallbackGeoFeature[];
  corridors: FallbackGeoFeature[];
}

function isWebGLSupported(): boolean {
  try {
    const canvas = document.createElement("canvas");
    const gl =
      canvas.getContext("webgl2", { failIfMajorPerformanceCaveat: false }) ||
      canvas.getContext("webgl", { failIfMajorPerformanceCaveat: false }) ||
      canvas.getContext("experimental-webgl");
    if (!gl) return false;
    const lose = (gl as WebGLRenderingContext).getExtension?.("WEBGL_lose_context");
    lose?.loseContext();
    return true;
  } catch {
    return false;
  }
}

const DEG2RAD = Math.PI / 180;
function mercY(lat: number): number {
  const c = Math.max(-85, Math.min(85, lat));
  return Math.log(Math.tan(Math.PI / 4 + (c * DEG2RAD) / 2));
}

function projectMercator(
  lon: number,
  lat: number,
  center: [number, number],
  zoom: number,
  w: number,
  h: number
): [number, number] {
  const worldSize = 512 * Math.pow(2, zoom);
  const cx = ((center[0] + 180) / 360) * worldSize;
  const cy = (0.5 - mercY(center[1]) / (2 * Math.PI)) * worldSize;
  const x = w / 2 + (((lon + 180) / 360) * worldSize - cx);
  const y = h / 2 + ((0.5 - mercY(lat) / (2 * Math.PI)) * worldSize - cy);
  return [x, y];
}

function ringToSvgPath(
  ring: number[][],
  center: [number, number],
  zoom: number,
  w: number,
  h: number,
  close: boolean
): string {
  if (!Array.isArray(ring) || ring.length < 2) return "";
  let d = "";
  for (let i = 0; i < ring.length; i++) {
    const pt = ring[i];
    if (!Array.isArray(pt) || pt.length < 2) continue;
    const [x, y] = projectMercator(pt[0], pt[1], center, zoom, w, h);
    d += `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
  }
  return close && d ? `${d}Z` : d;
}

function featureToSvgPath(
  feat: FallbackGeoFeature,
  center: [number, number],
  zoom: number,
  w: number,
  h: number
): string {
  const geom = feat.geometry;
  if (!geom || !geom.coordinates) return "";
  if (geom.type === "LineString") {
    return ringToSvgPath(geom.coordinates as number[][], center, zoom, w, h, false);
  }
  if (geom.type === "MultiLineString") {
    return (geom.coordinates as number[][][])
      .map((line) => ringToSvgPath(line, center, zoom, w, h, false))
      .join(" ");
  }
  if (geom.type === "Polygon") {
    return (geom.coordinates as number[][][])
      .map((ring) => ringToSvgPath(ring, center, zoom, w, h, true))
      .join(" ");
  }
  if (geom.type === "MultiPolygon") {
    return (geom.coordinates as number[][][][])
      .flatMap((poly) => poly.map((ring) => ringToSvgPath(ring, center, zoom, w, h, true)))
      .join(" ");
  }
  return "";
}

interface ArcticMapProps {
  regions: RegionItem[];
  currentRegion: string;
  onSelectRegion: (rid: string) => void;
  forecast: RegionForecast | null;
  selectedNodeId: string | null;
  onSelectNode: (node: ForecastNode) => void;
  mapMode: MapCompareMode;
  onMapModeChange?: (m: MapCompareMode) => void;
  seasonFilter: SeasonFilter;
  onSeasonFilterChange?: (s: SeasonFilter) => void;
  seasonIndex: number;
  onSeasonIndexChange?: (idx: number) => void;
  theme: "light" | "dark";
  /** A transport model was clicked on the map. */
  onSelectVehicle?: () => void;
  /** Day of the 14-day forecast horizon (0 = last observation). */
  horizonDay: number;
  onHorizonDayChange?: (day: number) => void;
  /** Width the inspector covers on the right edge; the camera keeps the channel clear of it. */
  overlayRight: number;
  allowLighterage: boolean;
  allowWinterRoad: boolean;
  onOpenDropIn?: () => void;
  flowSnapshot?: MapFlowSnapshot | null;
  /** Emergency flights of the 2026 season (drives the "Fact 2026" fleet). */
  factAviationFlights?: number | null;
  onResetFlowOverride?: () => void;
  /** Globe ↔ tactical map state (the shell hides the dock over the globe). */
  onProjectionChange?: (mode: "globe" | "mercator") => void;
  /** The Geo center is on screen; when false the fleet loop pauses (the scene stays mounted). */
  active?: boolean;
  /** The selected date has no data: rifts read «н/д» in grey instead of a status. */
  noData?: boolean;
  /** Shared risk status per node on the selected date (same semantics as the HQ). */
  nodeRisk?: Record<string, RiskStatus>;
  /** Geo-referenced alerts active on the selected date («!» markers). */
  alertPins?: MapAlertPin[];
  onAlertOpen?: (alertId: string) => void;
  /** «Открыть в Штабе» from a node card: the forecast tab focused on that node. */
  onNodeOpen?: (node: ForecastNode) => void;
  /** Analytical layer, driven by the compact filter of the legend. */
  layer?: MapLayerMode;
  /** Imperative camera commands for the top bar and the HQ («Показать на карте»). */
  controlRef?: { current: MapControls | null };
}

export interface MapAlertPin {
  id: string;
  lon: number;
  lat: number;
  severity: RiskStatus;
  title: string;
  detail: string;
}

export interface MapControls {
  flyToBounds: (bounds: [[number, number], [number, number]]) => void;
  flyToPoint: (lon: number, lat: number, zoom?: number) => void;
  showGlobe: () => void;
  showBasin: () => void;
  zoomIn: () => void;
  zoomOut: () => void;
}

const RISK_TO_MARKER: Record<RiskStatus, string> = {
  ok: "LOW",
  warn: "WARN",
  high: "HIGH",
  critical: "CRITICAL",
  unknown: "NODATA",
};

let tileProtocolsReady = false;
function ensureTileProtocols(): void {
  if (tileProtocolsReady) return;
  tileProtocolsReady = true;
  maplibregl.addProtocol(BLUEMARBLE_PROTOCOL, loadBlueMarbleTile);
  maplibregl.addProtocol(SAT_PROTOCOL, loadBasinTile);
}

function isDarkTheme(): boolean {
  return document.documentElement.getAttribute("data-theme") === "dark";
}

function skyFor(_c: MapColors) {
  return {
    "sky-color": "rgba(3, 7, 18, 0)",
    "horizon-color": "rgba(38, 130, 232, 0.78)",
    "fog-color": "rgba(12, 42, 86, 0.42)",
    "sky-horizon-blend": 0.32,
    "horizon-fog-blend": 0.48,
    "fog-ground-blend": 0.88,
    "atmosphere-blend": ["interpolate", ["linear"], ["zoom"], 0, 0.86, 3.2, 0.42, 4.15, 0],
  } as maplibregl.SkySpecification;
}

function buildStyleFromTokens(basemap: BasemapMode): StyleSpecification {
  const c = mapColorsFor(basemap);
  const rasterFadeMs = prefersReducedMotion() ? 0 : 280;
  ensureTileProtocols();
  const pulseBase = (id: FlowPulseLayer, source: string, filter: unknown[]): maplibregl.LineLayerSpecification => ({
    id,
    type: "line",
    source,
    filter: filter as maplibregl.FilterSpecification,
    layout: { "line-cap": "round", "line-join": "round", visibility: "none" },
    paint: {
      "line-width": 3,
      "line-opacity": 0.95,
      "line-gradient": ["interpolate", ["linear"], ["line-progress"], 0, "rgba(0,0,0,0)", 1, "rgba(0,0,0,0)"],
    },
  });
  const style: StyleSpecification = {
    version: 8,
    name: "Arctic Basin Offline",
    projection: GLOBE_PROJECTION as unknown as maplibregl.ProjectionSpecification,
    sky: skyFor(c),
    sources: {
      ...(HAS_GLOBE_RASTER
        ? {
            bluemarble: {
              type: "raster" as const,
              tiles: [`${BLUEMARBLE_PROTOCOL}://map/tiles/bluemarble/{z}/{x}/{y}.webp?v=s2022`],
              tileSize: 256,
              minzoom: 0,
              maxzoom: 4,
            },
            // Arctic-only z5 (Siberian basins) — loads only when zoomed into a basin (4x fewer tiles on globe).
            "bluemarble-arctic": {
              type: "raster" as const,
              tiles: [`${BLUEMARBLE_PROTOCOL}://map/tiles/bluemarble/{z}/{x}/{y}.webp?v=s2022`],
              tileSize: 256,
              minzoom: 5,
              maxzoom: 5,
              bounds: [60, 50, 179.99, 82] as [number, number, number, number],
            },
          }
        : {}),
      ...(HAS_BASIN_TILES ? satelliteSources() : {}),
      "fleet-geo": fleetSource(),
      [PLACE_SOURCE]: placeSource(),
      graticule: { type: "geojson", data: buildGraticule() as unknown as GeoJSON.FeatureCollection },
      "arctic-basins-beacons": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "arctic-land": { type: "geojson", data: "/map/arctic_land.geojson" },
      "arctic-admin1": { type: "geojson", data: "/map/arctic_admin1.geojson" },
      "rivers-context": { type: "geojson", data: "/map/rivers_context.geojson" },
      "rivers-target": { type: "geojson", data: "/map/rivers_target.geojson", lineMetrics: true },
      corridors: { type: "geojson", data: "/map/corridors.geojson", lineMetrics: true },
      "dynamic-region-geo": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "sar-shoals-geo": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "risk-nodes-geo": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "river-status-geo": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
    },
    layers: [
      { id: "ocean-bg", type: "background", paint: { "background-color": basemap === "hybrid" ? "#07182c" : c.ocean } },
      ...(HAS_GLOBE_RASTER
        ? [
            {
              id: "bluemarble-raster",
              type: "raster" as const,
              source: "bluemarble",
              paint: { "raster-fade-duration": 240 },
            },
            {
              id: "bluemarble-arctic-raster",
              type: "raster" as const,
              source: "bluemarble-arctic",
              minzoom: 4.0,
              paint: { "raster-fade-duration": 240 },
            },
          ]
        : []),
      ...(HAS_BASIN_TILES ? satelliteLayers(rasterFadeMs) : []),
      {
        id: "globe-graticule",
        type: "line",
        source: "graticule",
        maxzoom: 4.6,
        paint: {
          "line-color": c.coast,
          "line-width": 0.7,
          "line-opacity": ["interpolate", ["linear"], ["zoom"], 1.4, 0.55, 3.4, 0.35, 4.4, 0],
        },
      },
      { id: "arctic-land-fill", type: "fill", source: "arctic-land", paint: { "fill-color": c.land, "fill-opacity": 0.98 } },
      { id: "arctic-coastline", type: "line", source: "arctic-land", paint: { "line-color": c.coast, "line-width": 1.15 } },
      {
        id: "arctic-admin-borders",
        type: "line",
        source: "arctic-admin1",
        // No political/admin lines on the globe — they appear only in the tactical view
        minzoom: 3.6,
        paint: { "line-color": c.border, "line-width": 0.9, "line-dasharray": [4, 3], "line-opacity": 0.85 },
      },
      {
        id: "rivers-context-line",
        type: "line",
        source: "rivers-context",
        paint: { "line-color": c.riverCtx, "line-width": 1.15, "line-opacity": 0.82 },
      },
      {
        id: "corridor-smp",
        type: "line",
        source: "corridors",
        filter: ["==", ["get", "kind"], "smp"],
        paint: { "line-color": c.smp, "line-width": 1.1, "line-dasharray": [6, 4], "line-opacity": 0.56 },
      },
      {
        id: "corridor-winter_road",
        type: "line",
        source: "corridors",
        filter: ["==", ["get", "kind"], "winter_road"],
        paint: { "line-color": c.winter, "line-width": 1.1, "line-dasharray": [3, 3], "line-opacity": 0.6 },
      },
      {
        id: "corridor-aviation",
        type: "line",
        source: "corridors",
        filter: ["==", ["get", "kind"], "aviation"],
        paint: { "line-color": c.avia, "line-width": 1.1, "line-dasharray": [2, 4], "line-opacity": 0.6 },
      },
      // Two-layer tactical river: a soft translucent bed under a crisp fairway centreline
      {
        id: "rivers-target-casing",
        type: "line",
        source: "rivers-target",
        layout: { "line-cap": "round", "line-join": "round" },
        paint: { "line-color": c.riverBed, "line-width": 6, "line-blur": 1.2, "line-opacity": 0.32 },
      },
      {
        id: "rivers-target-glow",
        type: "line",
        source: "rivers-target",
        layout: { "line-cap": "round", "line-join": "round", visibility: "none" },
        paint: { "line-color": c.riverGlow, "line-width": 6, "line-blur": 4, "line-opacity": 0 },
      },
      {
        id: "rivers-target-core",
        type: "line",
        source: "rivers-target",
        layout: { "line-cap": "round", "line-join": "round" },
        paint: { "line-color": c.riverActive, "line-width": 2.4, "line-opacity": 0.95 },
      },
      {
        id: "river-status-line",
        type: "line",
        source: "river-status-geo",
        layout: { "line-cap": "round", "line-join": "round" },
        paint: {
          "line-color": ["match", ["get", "status"], "critical", c.riverCritical, c.riverAttention],
          "line-width": ["interpolate", ["linear"], ["zoom"], 4, 2.6, 8, 3, 12, 3.4],
          "line-opacity": 0.96,
        },
      },
      {
        id: "rivers-lighterage-flow",
        type: "line",
        source: "rivers-target",
        paint: { "line-color": c.lighterage, "line-width": 1.2, "line-dasharray": [3, 5], "line-opacity": 0 },
      },
      {
        id: "dynamic-corridor-winter",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "winter_road"],
        paint: { "line-color": c.winter, "line-width": 1.2, "line-dasharray": [3, 3], "line-opacity": 0.62 },
      },
      {
        id: "dynamic-corridor-aviation",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "aviation"],
        paint: { "line-color": c.avia, "line-width": 1.1, "line-dasharray": [2, 4], "line-opacity": 0.58 },
      },
      {
        id: "dynamic-corridor-smp",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "smp"],
        paint: { "line-color": c.smp, "line-width": 1.2, "line-dasharray": [6, 4], "line-opacity": 0.6 },
      },
      {
        id: "dynamic-river-casing",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "river"],
        paint: { "line-color": c.casing, "line-width": 5.5, "line-blur": 2.2, "line-opacity": 0.55 },
      },
      {
        id: "dynamic-river-glow",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "river"],
        paint: { "line-color": c.riverGlow, "line-width": 6, "line-blur": 4, "line-opacity": 0.32 },
      },
      {
        id: "dynamic-river-core",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "river"],
        paint: { "line-color": c.rescued, "line-width": 2.2, "line-opacity": 0.92 },
      },
      pulseBase("flow-pulse-river", "rivers-target", ["==", ["get", "region_id"], "__none__"]),
      pulseBase("flow-pulse-lighterage", "rivers-target", ["==", ["get", "region_id"], "__none__"]),
      pulseBase("flow-pulse-winter", "corridors", ["==", ["get", "kind"], "__none__"]),
      pulseBase("flow-pulse-aviation", "corridors", ["==", ["get", "kind"], "__none__"]),
      {
        id: "sar-shoals-fill",
        type: "fill",
        source: "sar-shoals-geo",
        layout: { visibility: "none" },
        paint: { "fill-color": c.sarFill, "fill-opacity": 0.4 },
      },
      {
        id: "sar-shoals-casing",
        type: "line",
        source: "sar-shoals-geo",
        layout: { visibility: "none" },
        paint: { "line-color": c.casing, "line-width": 4.6, "line-blur": 1, "line-opacity": 0.75 },
      },
      {
        id: "sar-shoals-outline",
        type: "line",
        source: "sar-shoals-geo",
        layout: { visibility: "none" },
        paint: { "line-color": c.sarOutline, "line-width": 1.8, "line-opacity": 0.98 },
      },
      {
        id: "risk-nodes-halo",
        type: "circle",
        source: "risk-nodes-geo",
        layout: { visibility: "none" },
        paint: {
          // A tight status ring around the node dot, not a blob: the probability itself is in the card
          "circle-radius": ["interpolate", ["linear"], ["get", "prob"], 0.2, 9, 0.45, 11, 0.95, 13],
          "circle-color": [
            "case",
            [">=", ["get", "prob"], 0.7],
            "#e9033a",
            [">=", ["get", "prob"], 0.45],
            "#f59e0b",
            "#30aa6e",
          ],
          "circle-opacity": ["case", [">=", ["get", "prob"], 0.45], 0.16, 0],
          "circle-stroke-width": ["case", [">=", ["get", "prob"], 0.45], 1.6, 0],
          "circle-stroke-opacity": 0.9,
          "circle-stroke-color": [
            "case",
            [">=", ["get", "prob"], 0.7],
            "#e9033a",
            [">=", ["get", "prob"], 0.45],
            "#d97706",
            "#248a57",
          ],
        },
      },
      {
        id: "basin-beacon-halo",
        type: "circle",
        source: "arctic-basins-beacons",
        maxzoom: 4.05,
        paint: {
          "circle-radius": ["case", ["boolean", ["feature-state", "hover"], false], 15, ["==", ["get", "active"], 1], 12, 9],
          "circle-color": c.beacon,
          "circle-opacity": ["interpolate", ["linear"], ["zoom"], 1.4, 0.22, 3.2, 0.16, 3.95, 0],
          "circle-stroke-color": c.beacon,
          "circle-stroke-width": ["case", ["boolean", ["feature-state", "hover"], false], 2, 1.2],
          "circle-stroke-opacity": ["interpolate", ["linear"], ["zoom"], 1.4, 0.9, 3.2, 0.7, 3.95, 0],
          "circle-pitch-alignment": "map",
        },
      },
      {
        id: "basin-beacon-core",
        type: "circle",
        source: "arctic-basins-beacons",
        maxzoom: 4.05,
        paint: {
          "circle-radius": ["case", ["==", ["get", "active"], 1], 4.5, 3.5],
          "circle-color": c.beacon,
          "circle-stroke-color": "#ffffff",
          "circle-stroke-width": 1.5,
          "circle-opacity": ["interpolate", ["linear"], ["zoom"], 3.3, 1, 3.95, 0],
          "circle-stroke-opacity": ["interpolate", ["linear"], ["zoom"], 3.3, 1, 3.95, 0],
        },
      },
    ],
  };
  const patched = patchStyle(style, basemapRules(basemap, isDarkTheme(), HAS_GLOBE_RASTER));
  // Cover partial first frames with the four preloaded z1 tiles until the
  // visible globe is complete. A single opacity transition reveals all z3 tiles.
  if (HAS_GLOBE_RASTER && window.innerWidth <= 640) {
    patched.sources.preview = { ...patched.sources.bluemarble as maplibregl.RasterSourceSpecification, maxzoom: 1 };
    const index = patched.layers.findIndex((layer) => layer.id === "bluemarble-raster");
    // Queue the small preview first. Otherwise MapLibre queues it behind
    // all visible z3 requests even when its bytes are already preloaded.
    patched.layers[index].layout = { visibility: "none" };
    patched.layers.splice(index + 1, 0, {
      id: "globe-preview", type: "raster", source: "preview", maxzoom: 3.5,
      paint: { "raster-fade-duration": 0, "raster-opacity": 1,
        "raster-opacity-transition": { duration: prefersReducedMotion() ? 0 : 360 } },
    });
  }
  return patched;
}

export function ArcticMap({
  regions,
  currentRegion,
  onSelectRegion,
  forecast,
  selectedNodeId,
  onSelectNode,
  mapMode,
  seasonFilter,
  seasonIndex,
  theme,
  onSelectVehicle,
  horizonDay,
  overlayRight,
  allowLighterage,
  allowWinterRoad,
  flowSnapshot = null,
  factAviationFlights = null,
  onResetFlowOverride,
  onProjectionChange,
  active = true,
  noData = false,
  nodeRisk,
  alertPins,
  onAlertOpen,
  onNodeOpen,
  layer,
  controlRef,
}: ArcticMapProps) {
  const mapStageRef = useRef<HTMLDivElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const loadedRef = useRef(false);
  const markersRef = useRef<maplibregl.Marker[]>([]);
  const markerEntriesRef = useRef<{
    regionId: string;
    key: string;
    items: Array<{
      nodeId: string;
      node: ForecastNode;
      marker: maplibregl.Marker;
      el: HTMLDivElement;
      dotEl: HTMLSpanElement;
      nameEl: HTMLSpanElement;
      depthEl: HTMLSpanElement;
      popup: maplibregl.Popup;
      lastPopupHtml: string;
      pinned: boolean;
      hideTimer: number;
      lon: number;
      lat: number;
    }>;
  }>({ regionId: "", key: "", items: [] });
  const sarMarkersRef = useRef<maplibregl.Marker[]>([]);
  const sarCacheRef = useRef<Record<string, SarShoalsGeoJson>>({});
  const [loaded, setLoaded] = useState(false);
  const [fleetReady, setFleetReady] = useState(false);
  const [webglUnavailable, setWebglUnavailable] = useState(false);
  const [fallbackGeo, setFallbackGeo] = useState<FallbackGeoData | null>(null);
  const [dynamicGeoFeatures, setDynamicGeoFeatures] = useState<FallbackGeoFeature[]>([]);
  const [fallbackZoomDelta, setFallbackZoomDelta] = useState(0);
  const [is3D] = useState(true);
  const [hoverText, setHoverText] = useState<string | null>(null);
  const mapLayer: MapLayerMode = layer ?? "milp_flows";
  const [basemap] = useState<BasemapMode>(HAS_GLOBE_RASTER ? "hybrid" : "scheme");
  const basemapRef = useRef(basemap);
  basemapRef.current = basemap;
  const fleetRef = useRef<FleetAnimator | null>(null);
  const [routeGeo, setRouteGeo] = useState<RouteGeo | null>(null);
  const [sarShoals, setSarShoals] = useState<SarShoalsGeoJson | null>(null);
  const [sarLoading, setSarLoading] = useState(false);
  const [hoveredSar, setHoveredSar] = useState<NormalizedSarShoal | null>(null);
  const introEnabled = useRef(!prefersReducedMotion()).current;
  const introPendingRef = useRef(introEnabled);
  const introTimerRef = useRef<number | null>(null);
  const pendingCameraCmdRef = useRef<
    { kind: "bounds"; bounds: [[number, number], [number, number]] } | { kind: "point"; lon: number; lat: number; zoom: number } | null
  >(null);
  const cancelIntro = () => {
    introPendingRef.current = false;
    if (introTimerRef.current !== null) {
      window.clearTimeout(introTimerRef.current);
      introTimerRef.current = null;
    }
  };
  const [projectionMode, setProjectionMode] = useState<"globe" | "mercator">(introEnabled ? "globe" : "mercator");
  const hudLeftStackRef = useRef<HTMLDivElement | null>(null);
  const nodeRiskRef = useRef(nodeRisk);
  nodeRiskRef.current = nodeRisk;
  const nodeRiskKey = nodeRisk ? Object.entries(nodeRisk).map(([k, v]) => `${k}:${v}`).join("|") : "";
  const alertMarkersRef = useRef<maplibregl.Marker[]>([]);
  const onAlertOpenRef = useRef(onAlertOpen);
  onAlertOpenRef.current = onAlertOpen;
  const onNodeOpenRef = useRef(onNodeOpen);
  onNodeOpenRef.current = onNodeOpen;
  const [fallbackView, setFallbackView] = useState<"basin" | "globe">("basin");
  const [hoveredBeacon, setHoveredBeacon] = useState<{ rid: string; name: string; x: number; y: number } | null>(null);
  const onSelectRegionRef = useRef(onSelectRegion);
  onSelectRegionRef.current = onSelectRegion;
  const onSelectNodeRef = useRef(onSelectNode);
  onSelectNodeRef.current = onSelectNode;
  const is3DRef = useRef(is3D);
  is3DRef.current = is3D;
  const onSelectVehicleRef = useRef(onSelectVehicle);
  onSelectVehicleRef.current = onSelectVehicle;
  const currentRegionRef = useRef(currentRegion);
  currentRegionRef.current = currentRegion;
  const flyToRegionRef = useRef<() => void>(() => undefined);

  const flowMetrics = useMemo(() => {
    const riverTons = Math.max(0, flowSnapshot?.riverTons ?? 0);
    const lighterageTons = Math.max(0, flowSnapshot?.lighterageTons ?? 0);
    const winterRoadTons = Math.max(0, flowSnapshot?.winterRoadTons ?? 0);
    const aviationTons = Math.max(0, flowSnapshot?.aviationTons ?? 0);
    const aviationFlights = Math.max(0, flowSnapshot?.aviationFlights ?? 0);
    const totalTons = Math.max(1, riverTons + lighterageTons + winterRoadTons + aviationTons);
    return {
      source: flowSnapshot?.source ?? "baseline",
      labelRu: flowSnapshot?.labelRu ?? "Штатный план системы",
      isLiveOverride: Boolean(flowSnapshot?.isLiveOverride),
      depthShiftCm: flowSnapshot?.depthShiftCm ?? 0,
      riverTons,
      lighterageTons,
      winterRoadTons,
      aviationTons,
      aviationFlights,
      totalTons,
      riverWidth: computeFlowStrokeWidth("river", riverTons, totalTons),
      lighterageWidth: computeFlowStrokeWidth("lighterage", lighterageTons, totalTons),
      winterWidth: computeFlowStrokeWidth("winter_road", winterRoadTons, totalTons),
      aviationWidth: computeFlowStrokeWidth("aviation", aviationTons, totalTons, aviationFlights),
      byNode: flowSnapshot?.byNode ?? null,
    };
  }, [flowSnapshot]);

  // Surveyed route geometry for the transport models (same local files the style already uses)
  useEffect(() => {
    let cancelled = false;
    const load = (url: string): Promise<RouteFeature[]> =>
      fetch(url)
        .then((r) => (r.ok ? r.json() : null))
        .then((fc) => (Array.isArray(fc?.features) ? (fc.features as RouteFeature[]) : []))
        .catch(() => []);
    void Promise.all([load("/map/rivers_target.geojson"), load("/map/corridors.geojson")]).then(([rivers, corridors]) => {
      if (!cancelled) setRouteGeo({ rivers, corridors });
    });
    return () => {
      cancelled = true;
    };
  }, []);

  /** A region with a surveyed channel never shows the generalised river of its upload on top. */
  const hasSurveyedRiver = Boolean(routeGeo?.rivers.some((f) => f.properties?.region_id === currentRegion));

  const isDynamicRegion = useMemo(() => {
    const reg = regions.find((item) => item.region_id === currentRegion);
    return Boolean(reg?.is_dynamic) || (!REGION_CAMERAS[currentRegion] && currentRegion !== "yakutia_2026" && currentRegion !== "evenkia_2026");
  }, [regions, currentRegion]);

  const resolvedCamera = useMemo<CameraSpec>(() => {
    if (REGION_CAMERAS[currentRegion]) return REGION_CAMERAS[currentRegion];
    // Dynamic bbox/centroid framing for any unseen 3rd Arctic region
    if (forecast && forecast.region_id === currentRegion && forecast.nodes.length > 0) {
      const lons = forecast.nodes.map((n) => n.lon);
      const lats = forecast.nodes.map((n) => n.lat);
      const minLon = Math.min(...lons);
      const maxLon = Math.max(...lons);
      const minLat = Math.min(...lats);
      const maxLat = Math.max(...lats);
      const centerLon = (minLon + maxLon) / 2;
      const centerLat = (minLat + maxLat) / 2;
      const lonSpan = Math.max(1.2, maxLon - minLon);
      const latSpan = Math.max(0.6, maxLat - minLat);
      const span = Math.max(lonSpan, latSpan * 2.2);
      const computedZoom = Math.max(3.6, Math.min(6.6, 7.6 - Math.log2(span)));
      const padLon = Math.max(0.6, lonSpan * 0.25);
      const padLat = Math.max(0.35, latSpan * 0.35);
      return {
        center: [centerLon, centerLat],
        zoom: Number(computedZoom.toFixed(2)),
        pitch: 16,
        bearing: 0,
        bounds: [
          [minLon - padLon, minLat - padLat],
          [maxLon + padLon, maxLat + padLat],
        ],
      };
    }
    const r = regions.find((item) => item.region_id === currentRegion);
    if (r) {
      return {
        center: [r.center.lon, r.center.lat],
        zoom: r.center.zoom,
        pitch: 18,
        bearing: 0,
      };
    }
    return REGION_CAMERAS.yakutia_2026;
  }, [currentRegion, regions, forecast]);

  const [telemetry, setTelemetry] = useState<{ zoom: string; center: string }>(() => ({
    zoom: resolvedCamera.zoom.toFixed(2),
    center: `${resolvedCamera.center[0].toFixed(2)},${resolvedCamera.center[1].toFixed(2)}`,
  }));

  const periods = useMemo(
    () =>
      forecast?.nodes[0]?.timeline.map((t) => t.period) ?? [
        "Июн",
        "Июл",
        "Авг (1-15)",
        "Авг (16-31)",
        "Сен (1-15)",
        "Прогноз (14 сут)",
      ],
    [forecast]
  );
  const depthShiftLive = flowMetrics.isLiveOverride ? flowMetrics.depthShiftCm : 0;
  const lastPeriodIdx = periods.length - 1;
  /** The day slider drives the map only on the forecast period. */
  const onHorizon = seasonIndex >= lastPeriodIdx;

  // Initialize MapLibre once (with proactive non-WebGL fallback + rAF hover telemetry)
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    if (!isWebGLSupported()) {
      setWebglUnavailable(true);
      return;
    }
    const cam = introEnabled ? GLOBE_CAMERA : resolvedCamera;
    let map: maplibregl.Map | null = null;
    let hoverRaf = 0;
    let pendingPt: maplibregl.Point | null = null;
    let moving = false;
    let hoveredBeaconId: number | null = null;
    let governor: QualityGovernor | null = null;
    let stopVisibilityWatch: (() => void) | null = null;
    const finePointer = Boolean(window.matchMedia?.(FINE_POINTER_QUERY).matches);

    const clearBeaconHover = () => {
      if (map && hoveredBeaconId !== null) {
        try {
          map.setFeatureState({ source: "arctic-basins-beacons", id: hoveredBeaconId }, { hover: false });
        } catch {
          /* style reloading */
        }
      }
      hoveredBeaconId = null;
      setHoveredBeacon(null);
    };

    const syncTelemetry = () => {
      if (!map) return;
      const c = map.getCenter();
      setTelemetry({
        zoom: map.getZoom().toFixed(2),
        center: `${c.lng.toFixed(2)},${c.lat.toFixed(2)}`,
      });
    };

    try {
      map = new maplibregl.Map({
        container: containerRef.current,
        style: buildStyleFromTokens(basemapRef.current),
        center: cam.center,
        zoom: cam.zoom,
        pitch: prefersReducedMotion() ? 0 : cam.pitch,
        bearing: cam.bearing,
        attributionControl: false,
        minZoom: 1.4,
        // Sentinel-2 is 10 m/px: past z12.5 at these latitudes the imagery only gets blurrier
        maxZoom: 12.5,
        maxTileCacheSize: 600,
        fadeDuration: 150,
        collectResourceTiming: false,
        pixelRatio: mapPixelRatio(),
      });
      mapRef.current = map;
      governor = new QualityGovernor(map);
      if (HAS_GLOBE_RASTER && window.innerWidth <= 640) {
        const target = map;
        const canvas = target.getCanvas();
        canvas.style.opacity = "0";
        canvas.style.transition = prefersReducedMotion() ? "none" : "opacity 300ms ease-out";
        const showGlobe = () => {
          if (!target.isSourceLoaded("preview") && target.getZoom() < 3.5) return;
          target.off("render", showGlobe);
          canvas.style.opacity = "1";
          target.setLayoutProperty("bluemarble-raster", "visibility", "visible");
          const showDetail = () => {
            if (!target.isSourceLoaded("bluemarble")) return;
            target.off("render", showDetail);
            target.setPaintProperty("globe-preview", "raster-opacity", 0);
          };
          target.on("render", showDetail);
        };
        target.on("render", showGlobe);
      }
      const syncProjection = () => {
        if (!map) return;
        const z = map.getZoom();
        setProjectionMode((prev) => nextProjectionMode(prev, z));
      };
      map.on("load", () => {
        if (!map) return;
        const target = map;
        loadedRef.current = true;
        setLoaded(true);
        const canvasEl = map.getCanvas();
        if (!target.getLayer("globe-preview") && canvasEl && !canvasEl.dataset.revealed) {
          canvasEl.dataset.revealed = "1";
          canvasEl.animate?.([{ opacity: 0 }, { opacity: 1 }], { duration: 360, easing: "ease-out" });
        }
        syncTelemetry();
        syncProjection();


        const scheduleIdle = (cb: () => void, timeout = 350) => {
          const w = window as Window & { requestIdleCallback?: (fn: () => void, opts?: { timeout: number }) => number };
          if (typeof w.requestIdleCallback === "function") w.requestIdleCallback(cb, { timeout });
          else window.setTimeout(cb, Math.min(180, timeout));
        };

        // Defer 2× Retina sprite rasterization & place labels off the cold-start frame
        scheduleIdle(() => {
          if (mapRef.current !== target) return;
          fleetRef.current = new FleetAnimator(target);
          setFleetReady(true);
          for (const layer of fleetLayers()) {
            if (!target.getLayer(layer.id)) target.addLayer(layer, "basin-beacon-halo");
          }
          for (const lid of FLEET_LAYER_IDS) {
            target.on("click", lid, () => onSelectVehicleRef.current?.());
            target.on("mouseenter", lid, () => (target.getCanvas().style.cursor = "pointer"));
            target.on("mouseleave", lid, () => (target.getCanvas().style.cursor = ""));
          }
          void preparePlaceLabels(target).then(() => {
            if (mapRef.current !== target) return;
            for (const layer of placeLayers()) {
              if (!target.getLayer(layer.id)) target.addLayer(layer, "fleet-surface");
            }
            applyRules(target, basemapRules(basemapRef.current, isDarkTheme(), HAS_GLOBE_RASTER));
          });
          // Aviation corridors → smooth 24-segment great-circle arcs
          void fetch("/map/corridors.geojson")
            .then((r) => (r.ok ? r.json() : null))
            .then((fc) => {
              if (!fc || mapRef.current !== target || !Array.isArray(fc.features)) return;
              const src = target.getSource("corridors") as maplibregl.GeoJSONSource | undefined;
              src?.setData(densifyAviationCorridors(fc) as unknown as GeoJSON.FeatureCollection);
            })
            .catch(() => undefined);
        }, 320);

        // Warm Sentinel-2 z6..z8 basin tiles immediately in background so zooming into basins is instant with zero chunk pop
        if (HAS_BASIN_TILES) {
          window.setTimeout(() => {
            if (mapRef.current === target && window.matchMedia?.(FINE_POINTER_QUERY).matches) {
              window.setTimeout(() => { if (mapRef.current === target) preloadBasinTiles(); }, 1800);
            }
          }, 20);
        }
      });
      const setMovingClass = (active: boolean) => {
        const stage = mapStageRef.current;
        if (!stage) return;
        stage.classList.toggle("is-moving", active);
        stage.closest(".hud-shell")?.classList.toggle("is-moving", active);
      };
      map.on("zoom", syncProjection);
      map.on("movestart", () => {
        moving = true;
        setMovingClass(true);
        setHoverText(null);
        clearBeaconHover();
        governor?.onMoveStart();
      });
      map.on("moveend", () => {
        moving = false;
        setMovingClass(false);
        syncTelemetry();
        syncProjection();
        governor?.onMoveEnd();
      });
      map.on("click", "basin-beacon-halo", (ev) => {
        const rid = String(ev.features?.[0]?.properties?.region_id ?? "");
        if (!rid) return;
        clearBeaconHover();
        if (rid !== currentRegionRef.current) {
          onSelectRegionRef.current(rid);
        } else {
          flyToRegionRef.current();
        }
      });
      map.on("mousemove", (ev) => {
        if (moving || !loadedRef.current) return;
        pendingPt = ev.point;
        if (hoverRaf) return;
        hoverRaf = requestAnimationFrame(() => {
          hoverRaf = 0;
          if (!map || !pendingPt || moving) return;
          const pt = pendingPt;
          pendingPt = null;
          // Globe view: GPU feature-state hover on basin beacons (fine pointers only)
          if (map.getZoom() < 4.05 && map.getLayer("basin-beacon-halo")) {
            const beacons = map.queryRenderedFeatures(
              [
                [pt.x - 8, pt.y - 8],
                [pt.x + 8, pt.y + 8],
              ],
              { layers: ["basin-beacon-halo"] }
            );
            const b = beacons[0];
            if (b && typeof b.id === "number") {
              if (finePointer && hoveredBeaconId !== b.id) {
                clearBeaconHover();
                hoveredBeaconId = b.id;
                map.setFeatureState({ source: "arctic-basins-beacons", id: b.id }, { hover: true });
              }
              if (finePointer) {
                setHoveredBeacon({
                  rid: String(b.properties?.region_id ?? ""),
                  name: String(b.properties?.name ?? ""),
                  x: pt.x,
                  y: pt.y,
                });
              }
              map.getCanvas().style.cursor = "pointer";
              setHoverText(null);
              return;
            }
            if (hoveredBeaconId !== null) clearBeaconHover();
          }
          const queryLayers = [
            "fleet-air",
            "fleet-surface",
            "sar-shoals-fill",
            "rivers-lighterage-flow",
            "rivers-target-core",
            "dynamic-river-core",
            "corridor-smp",
            "corridor-winter_road",
            "corridor-aviation",
          ].filter((lid) => Boolean(map?.getLayer(lid)));
          if (!queryLayers.length) return;
          const feats = map.queryRenderedFeatures(
            [
              [pt.x - 6, pt.y - 6],
              [pt.x + 6, pt.y + 6],
            ],
            { layers: queryLayers }
          );
          if (!feats.length) {
            setHoverText(null);
            setHoveredSar(null);
            map.getCanvas().style.cursor = "";
            return;
          }
          map.getCanvas().style.cursor = "pointer";
          const topFeat = feats[0];
          const props = (topFeat.properties ?? {}) as Record<string, unknown>;
          if (topFeat.layer?.id === "fleet-air" || topFeat.layer?.id === "fleet-surface") {
            setHoveredSar(null);
            const tip = String(props.tooltip ?? "");
            if (tip) setHoverText(tip);
            return;
          }
          if (topFeat.layer?.id === "sar-shoals-fill") {
            const sar = normalizeSarProps(props);
            setHoveredSar(sar);
            setHoverText(`${sar.name} · ${fmtSarArea(sar.areaKm2)} · ${fmtSarSignal(sar)}`);
            return;
          }
          setHoveredSar(null);
          const kind = String(props.kind ?? "");
          const name = String(props.river_ru ?? props.name ?? props.river ?? "");
          if (kind && CORRIDOR_KIND_RU[kind]) {
            setHoverText(name ? `${CORRIDOR_KIND_RU[kind]} · ${name}` : CORRIDOR_KIND_RU[kind]);
          } else if (name) {
            setHoverText(`Речной коридор · ${name}`);
          } else {
            setHoverText("Целевой арктический коридор");
          }
        });
      });
      map.on("mouseout", () => {
        setHoverText(null);
        setHoveredSar(null);
        clearBeaconHover();
      });
      map.on("webglcontextlost", () => {
        setWebglUnavailable(true);
      });
      map.on("error", (ev) => {
        if (isFatalMapError(ev as { error?: unknown; sourceId?: unknown; tile?: unknown }, loadedRef.current)) {
          setWebglUnavailable(true);
        }
      });
      // Hidden tab → stop camera animation and pause fleet rAF loop
      stopVisibilityWatch = watchMapVisibility(
        () => {
          map?.stop();
          fleetRef.current?.pause();
        },
        () => {
          fleetRef.current?.resume();
        }
      );
    } catch {
      setWebglUnavailable(true);
    }
    return () => {
      if (hoverRaf) cancelAnimationFrame(hoverRaf);
      const stage = mapStageRef.current;
      stage?.classList.remove("is-moving");
      stage?.closest(".hud-shell")?.classList.remove("is-moving");
      governor?.dispose();
      stopVisibilityWatch?.();
      fleetRef.current?.dispose();
      fleetRef.current = null;
      for (const it of markerEntriesRef.current.items) {
        window.clearTimeout(it.hideTimer);
        it.popup.remove();
      }
      markersRef.current.forEach((m) => m.remove());
      markersRef.current = [];
      markerEntriesRef.current = { regionId: "", key: "", items: [] };
      sarMarkersRef.current.forEach((m) => m.remove());
      sarMarkersRef.current = [];
      map?.remove();
      mapRef.current = null;
      loadedRef.current = false;
      setLoaded(false);
    };
  }, []);

  // Load local offline GeoJSON layers only if WebGL fallback is activated
  useEffect(() => {
    if (!webglUnavailable || fallbackGeo) return;
    let cancelled = false;
    const loadJson = async (url: string): Promise<FallbackGeoFeature[]> => {
      try {
        const r = await fetch(url);
        if (!r.ok) return [];
        const data = (await r.json()) as { features?: FallbackGeoFeature[] };
        return Array.isArray(data.features) ? data.features : [];
      } catch {
        return [];
      }
    };
    void Promise.all([
      loadJson("/map/arctic_land.geojson"),
      loadJson("/map/rivers_context.geojson"),
      loadJson("/map/rivers_target.geojson"),
      loadJson("/map/corridors.geojson"),
    ]).then(([land, riversCtx, riversTarget, corridors]) => {
      if (!cancelled) {
        setFallbackGeo({ land, riversCtx, riversTarget, corridors });
      }
    });
    return () => {
      cancelled = true;
    };
  }, [webglUnavailable, fallbackGeo]);

  // Re-apply the basemap paint table on Light <-> Dark theme and Hybrid <-> Scheme switches
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const c = mapColorsFor(basemap);
    applyRules(map, basemapRules(basemap, theme === "dark", HAS_GLOBE_RASTER));
    map.setPaintProperty("rivers-target-glow", "line-color", mapMode === "plan" ? c.rescued : c.riverGlow);
    for (const lid of ["basin-beacon-halo", "basin-beacon-core"]) {
      if (map.getLayer(lid)) map.setPaintProperty(lid, "circle-color", c.beacon);
    }
    if (map.getLayer("basin-beacon-halo")) map.setPaintProperty("basin-beacon-halo", "circle-stroke-color", c.beacon);
    try {
      map.setSky(skyFor(c));
    } catch {
      /* sky unsupported on this GPU path */
    }
    map.setPaintProperty("dynamic-river-core", "line-color", mapMode === "plan" ? c.rescued : c.riverActive);
    map.setPaintProperty("dynamic-river-glow", "line-color", mapMode === "plan" ? c.rescued : c.riverGlow);
  }, [theme, loaded, mapMode, basemap]);

  // Fetch and render live GeoJSON for dynamically loaded 3rd/4th basins
  useEffect(() => {
    const map = mapRef.current;
    const clearSource = () => {
      setDynamicGeoFeatures([]);
      if (map && loaded) {
        const src = map.getSource("dynamic-region-geo") as maplibregl.GeoJSONSource | undefined;
        src?.setData({ type: "FeatureCollection", features: [] });
      }
    };
    if (!isDynamicRegion) {
      clearSource();
      return;
    }
    let cancelled = false;
    void api
      .geo(currentRegion, seasonFilter)
      .then((fc) => {
        if (cancelled) return;
        const feats = Array.isArray(fc?.features) ? fc.features : [];
        setDynamicGeoFeatures(feats);
        if (map && loaded) {
          const src = map.getSource("dynamic-region-geo") as maplibregl.GeoJSONSource | undefined;
          src?.setData({
            type: "FeatureCollection",
            features: feats as unknown as GeoJSON.Feature[],
          });
        }
      })
      .catch(() => {
        if (!cancelled) clearSource();
      });
    return () => {
      cancelled = true;
    };
  }, [isDynamicRegion, currentRegion, seasonFilter, loaded]);

  // Load Sentinel-1 SAR shoals GeoJSON lazily when SAR layer is active
  useEffect(() => {
    setHoveredSar(null);
    if (mapLayer !== "sar_shoals") return;
    const cached = sarCacheRef.current[currentRegion];
    if (cached) {
      setSarShoals(cached);
      return;
    }
    let cancelled = false;
    setSarLoading(true);
    void api
      .getShoalsSarGeoJson(currentRegion)
      .then((fc) => {
        if (cancelled) return;
        const normalized: SarShoalsGeoJson = {
          type: "FeatureCollection",
          region_id: fc?.region_id ?? currentRegion,
          available: fc?.available ?? (Array.isArray(fc?.features) && fc.features.length > 0),
          metadata: fc?.metadata,
          features: Array.isArray(fc?.features) ? fc.features : [],
        };
        sarCacheRef.current[currentRegion] = normalized;
        setSarShoals(normalized);
      })
      .catch(() => {
        if (!cancelled) {
          setSarShoals({ type: "FeatureCollection", region_id: currentRegion, available: false, features: [] });
        }
      })
      .finally(() => {
        if (!cancelled) setSarLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [mapLayer, currentRegion]);

  // Sync SAR shoals GeoJSON & Risk Nodes sources into MapLibre GL
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;

    const sarSrc = map.getSource("sar-shoals-geo") as maplibregl.GeoJSONSource | undefined;
    const sarVisible = mapLayer === "sar_shoals";
    if (sarSrc) {
      sarSrc.setData({
        type: "FeatureCollection",
        features: sarVisible && sarShoals?.features ? (sarShoals.features as unknown as GeoJSON.Feature[]) : [],
      });
    }
    if (map.getLayer("sar-shoals-fill")) {
      map.setLayoutProperty("sar-shoals-fill", "visibility", sarVisible ? "visible" : "none");
    }
    for (const lid of ["sar-shoals-casing", "sar-shoals-outline"]) {
      if (map.getLayer(lid)) map.setLayoutProperty(lid, "visibility", sarVisible ? "visible" : "none");
    }

    const riskSrc = map.getSource("risk-nodes-geo") as maplibregl.GeoJSONSource | undefined;
    const riskVisible = mapLayer === "disruption_risk";
    if (riskSrc) {
      const riskFeatures = (forecast?.nodes ?? []).map((n) => ({
        type: "Feature" as const,
        properties: {
          node_id: n.node_id,
          node_name: n.node_name,
          prob: n.disruption_probability,
          risk_level: n.risk_level,
        },
        geometry: {
          type: "Point" as const,
          coordinates: [n.lon, n.lat],
        },
      }));
      riskSrc.setData({
        type: "FeatureCollection",
        features: riskVisible ? riskFeatures : [],
      });
    }
    if (map.getLayer("risk-nodes-halo")) {
      map.setLayoutProperty("risk-nodes-halo", "visibility", riskVisible ? "visible" : "none");
    }
  }, [loaded, mapLayer, sarShoals, forecast]);

  // Render clickable/hoverable SAR shoal centroid badges in MapLibre when SAR layer is active
  useEffect(() => {
    const map = mapRef.current;
    sarMarkersRef.current.forEach((m) => m.remove());
    sarMarkersRef.current = [];
    if (!map || !loaded || mapLayer !== "sar_shoals" || !sarShoals?.features?.length) return;

    const rankedAreas = sarShoals.features
      .map((f) => normalizeSarProps(f.properties).areaKm2 ?? 0)
      .sort((a, b) => b - a);
    const primaryCutoff = rankedAreas[Math.min(2, Math.max(0, rankedAreas.length - 1))] ?? 0;

    sarShoals.features.forEach((feat) => {
      const c = polygonCentroid(feat.geometry);
      if (!c) return;
      const sar = normalizeSarProps(feat.properties);
      const isPrimary = (sar.areaKm2 ?? 0) >= primaryCutoff && primaryCutoff > 0;
      const el = document.createElement("div");
      el.className = `sar-shoal-marker${isPrimary ? " is-primary" : ""}`;
      el.setAttribute("data-testid", "sar-shoal-marker");
      el.setAttribute("data-sar-provenance", sar.provenance);
      el.innerHTML = `
        <span class="sar-marker-dot"></span>
        <span class="sar-marker-tag">${escapeHtml(fmtSarArea(sar.areaKm2))}</span>
      `;
      el.addEventListener("mouseenter", () => setHoveredSar(sar));
      el.addEventListener("mouseleave", () => setHoveredSar(null));

      const cloud = sar.cloudPct !== null ? `${Math.round(sar.cloudPct)}%` : "—";
      const popup = new maplibregl.Popup({ offset: 14, closeOnClick: false }).setHTML(`
        <div class="map-popup-body">
          <div class="map-popup-title">${escapeHtml(sar.name)}</div>
          ${sar.river ? `<div>Река: <strong>${escapeHtml(sar.river)}</strong> · Орбита: <strong class="mono">${escapeHtml(sar.orbitDate)}</strong></div>` : `<div>Орбита: <strong class="mono">${escapeHtml(sar.orbitDate)}</strong></div>`}
          <div>Площадь отмели: <strong class="mono">${escapeHtml(fmtSarArea(sar.areaKm2))}</strong> · <strong class="mono">${escapeHtml(fmtSarSignal(sar))}</strong></div>
          <div>Облачность в тот же день: <strong class="mono">${escapeHtml(cloud)}</strong>, радарный снимок её не замечает</div>
          ${sar.summary ? `<div class="map-popup-note">${escapeHtml(sar.summary)}</div>` : ""}
        </div>
      `);

      const marker = new maplibregl.Marker({ element: el, anchor: "center" })
        .setLngLat(c)
        .setPopup(popup)
        .addTo(map);
      sarMarkersRef.current.push(marker);
    });

    return () => {
      sarMarkersRef.current.forEach((m) => m.remove());
      sarMarkersRef.current = [];
    };
  }, [loaded, mapLayer, sarShoals]);

  // Apply active region filters, data-driven MILP flow widths, analytical layers & the route draw
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const c = mapColorsFor(basemap);

    const hasLiveFlows = flowMetrics.totalTons > 1;
    // The fairway stays 2–3 px whatever the tonnage; status colour comes from the rift overlay
    const riverWidthActive = 3.2;

    map.setPaintProperty("rivers-target-core", "line-color", [
      "case",
      ["==", ["get", "region_id"], currentRegion],
      c.riverActive,
      c.riverDim,
    ]);
    map.setPaintProperty("rivers-target-core", "line-width", riverWidthExpr(currentRegion, riverWidthActive));
    map.setPaintProperty("rivers-target-casing", "line-width", riverBedWidthExpr(currentRegion));
    map.setPaintProperty("rivers-target-casing", "line-opacity", [
      "case",
      ["==", ["get", "region_id"], currentRegion],
      mapLayer === "sar_shoals" ? 0.22 : 0.34,
      0.14,
    ]);

    if (map.getLayer("rivers-lighterage-flow")) {
      const showLighterage =
        mapLayer === "milp_flows" &&
        seasonFilter !== "winter" &&
        flowMetrics.lighterageTons > 0.5;
      map.setFilter("rivers-lighterage-flow", ["==", ["get", "region_id"], currentRegion]);
      map.setPaintProperty("rivers-lighterage-flow", "line-color", c.lighterage);
      map.setPaintProperty(
        "rivers-lighterage-flow",
        "line-width",
        Number((routeWidth(flowMetrics.lighterageWidth) * 0.8).toFixed(2))
      );
      map.setPaintProperty("rivers-lighterage-flow", "line-opacity", showLighterage ? 0.78 : 0);
    }

    for (const kind of ["smp", "winter_road", "aviation"] as const) {
      const lid = `corridor-${kind}`;
      map.setFilter(lid, ["all", ["==", ["get", "kind"], kind], ["==", ["get", "region_id"], currentRegion]]);
    }

    const layerDim = mapLayer === "milp_flows" ? 1 : 0.32;
    const dynAviaW = hasLiveFlows ? flowMetrics.aviationWidth : 2.2;
    const dynWinW = hasLiveFlows ? flowMetrics.winterWidth : 2.6;
    const aviaActive = flowMetrics.aviationTons > 0.5 || flowMetrics.aviationFlights > 0;
    const winterActive = flowMetrics.winterRoadTons > 0.5;

    const routeAlpha = (lid: string, value: number) => map.setPaintProperty(lid, "line-opacity", Number((value * ROUTE_ALPHA).toFixed(3)));
    const routeLine = (lid: string, width: number) => map.setPaintProperty(lid, "line-width", routeWidth(width));

    if (seasonFilter === "navigation") {
      routeAlpha("corridor-smp", 0.92 * layerDim);
      routeAlpha("corridor-aviation", 0.14 * layerDim);
      routeLine("corridor-aviation", 1.2);
      routeAlpha("corridor-winter_road", 0.14 * layerDim);
      routeLine("corridor-winter_road", 1.2);
    } else if (seasonFilter === "dead_gap") {
      routeAlpha("corridor-smp", 0.2 * layerDim);
      routeAlpha("corridor-aviation", 0.95 * layerDim);
      routeLine("corridor-aviation", Math.max(2.8, dynAviaW));
      routeAlpha("corridor-winter_road", 0.25 * layerDim);
      routeLine("corridor-winter_road", 1.4);
    } else if (seasonFilter === "winter") {
      routeAlpha("corridor-smp", 0.15 * layerDim);
      routeAlpha("corridor-aviation", 0.2 * layerDim);
      routeLine("corridor-aviation", 1.4);
      routeAlpha("corridor-winter_road", 0.96 * layerDim);
      routeLine("corridor-winter_road", Math.max(3.0, dynWinW));
    } else if (mapMode === "fact") {
      routeAlpha("corridor-smp", 0.8 * layerDim);
      routeAlpha("corridor-aviation", 0.95 * layerDim);
      routeLine("corridor-aviation", Math.max(2.8, dynAviaW));
      routeAlpha("corridor-winter_road", 0.45 * layerDim);
      routeLine("corridor-winter_road", dynWinW);
    } else if (mapMode === "plan") {
      routeAlpha("corridor-smp", 0.8 * layerDim);
      routeAlpha("corridor-aviation",
        (flowMetrics.isLiveOverride && aviaActive ? 0.94 : allowLighterage && !aviaActive ? 0.2 : 0.78) * layerDim
      );
      routeLine("corridor-aviation", dynAviaW);
      routeAlpha("corridor-winter_road",
        (allowWinterRoad || winterActive ? 0.92 : 0.15) * layerDim
      );
      routeLine("corridor-winter_road",
        allowWinterRoad || winterActive ? dynWinW : 1.2
      );
    } else {
      routeAlpha("corridor-smp", 0.8 * layerDim);
      routeAlpha("corridor-aviation", 0.65 * layerDim);
      routeLine("corridor-aviation", dynAviaW);
      routeAlpha("corridor-winter_road", 0.9 * layerDim);
      routeLine("corridor-winter_road", dynWinW);
    }

    if (map.getLayer("dynamic-river-core")) {
      for (const [lid, extra, scale] of [["dynamic-river-casing", 3.6, 1], ["dynamic-river-glow", 2, 1.5], ["dynamic-river-core", 0, 1]] as const) {
        map.setPaintProperty(lid, "line-width", Number((riverWidthActive * 0.62 * scale + extra).toFixed(2)));
        map.setFilter(lid, ["==", ["get", "kind"], hasSurveyedRiver ? "__surveyed__" : "river"]);
      }
      routeLine("dynamic-corridor-aviation", dynAviaW);
      routeLine("dynamic-corridor-winter", dynWinW);
    }

    const targetRiverOpacity =
      mapLayer === "sar_shoals" ? 0.6 : seasonFilter === "winter" ? 0.4 : 0.92;
    if (prefersReducedMotion()) {
      if (map.getLayer("rivers-target-core")) {
        map.setPaintProperty("rivers-target-core", "line-opacity", targetRiverOpacity);
      }
      for (const lid of FLOW_PULSE_LAYERS) {
        if (map.getLayer(lid)) map.setLayoutProperty(lid, "visibility", "none");
      }
      return;
    }

    // A single 900 ms line-gradient "draw" announces the routes; continuous motion belongs to the models
    const dark = isDarkTheme();
    const pulseSpecs: { id: FlowPulseLayer; show: boolean; color: string; width: number; filter: unknown[] }[] = [
      {
        id: "flow-pulse-river",
        show: mapLayer === "milp_flows" && seasonFilter !== "winter",
        color: dark ? "#e0f2fe" : "#ffffff",
        width: Math.max(1.4, riverWidthActive * 0.5),
        filter: ["==", ["get", "region_id"], currentRegion],
      },
      {
        id: "flow-pulse-lighterage",
        show: mapLayer === "milp_flows" && seasonFilter !== "winter" && flowMetrics.lighterageTons > 0.5,
        color: c.lighterage,
        width: routeWidth(Math.max(2.2, flowMetrics.lighterageWidth)),
        filter: ["==", ["get", "region_id"], currentRegion],
      },
      {
        id: "flow-pulse-winter",
        show: mapLayer === "milp_flows" && winterActive,
        color: c.winter,
        width: routeWidth(dynWinW),
        filter: ["all", ["==", ["get", "kind"], "winter_road"], ["==", ["get", "region_id"], currentRegion]],
      },
      {
        id: "flow-pulse-aviation",
        show: mapLayer === "milp_flows" && aviaActive,
        color: c.avia,
        width: routeWidth(dynAviaW),
        filter: ["all", ["==", ["get", "kind"], "aviation"], ["==", ["get", "region_id"], currentRegion]],
      },
    ];
    const activePulses = pulseSpecs.filter((p) => p.show && map.getLayer(p.id));
    for (const spec of pulseSpecs) {
      if (!map.getLayer(spec.id)) continue;
      map.setFilter(spec.id, spec.filter as maplibregl.FilterSpecification);
      map.setPaintProperty(spec.id, "line-width", spec.width);
      map.setLayoutProperty(spec.id, "visibility", spec.show ? "visible" : "none");
    }

    let frame = 0;
    let lastTick = 0;
    const start = performance.now();
    const animate = (now: number) => {
      frame = 0;
      if (!mapRef.current) return;
      const elapsed = now - start;
      const t = Math.min(1, elapsed / 420);
      const eased = 1 - Math.pow(1 - t, 3);
      if (map.getLayer("rivers-target-core")) {
        map.setPaintProperty("rivers-target-core", "line-opacity", 0.25 + (targetRiverOpacity - 0.25) * eased);
      }
      const drawing = elapsed < FLOW_DRAW_MS;
      if (drawing && now - lastTick >= 33) {
        lastTick = now;
        for (const spec of activePulses) {
          const gradient = revealGradient(elapsed / FLOW_DRAW_MS, spec.color);
          map.setPaintProperty(spec.id, "line-gradient", gradient as maplibregl.ExpressionSpecification);
        }
      }
      if (drawing) {
        frame = requestAnimationFrame(animate);
        return;
      }
      for (const spec of activePulses) map.setLayoutProperty(spec.id, "visibility", "none");
    };
    frame = requestAnimationFrame(animate);
    return () => {
      if (frame) cancelAnimationFrame(frame);
    };
  }, [currentRegion, mapMode, seasonFilter, loaded, allowLighterage, allowWinterRoad, mapLayer, flowMetrics, basemap, theme, hasSurveyedRiver]);

  // Operational legs of the active basin for each kind of transport model
  const fleetLegs = useMemo<Record<VehicleKind, Route[]>>(() => {
    const legs: Record<VehicleKind, Route[]> = { barge: [], lighter: [], plane: [], truck: [] };
    if (!routeGeo || forecast?.region_id !== currentRegion) return legs;
    const nodes = forecast.nodes;
    const stops = nodes.map((n): LngLat => [n.lon, n.lat]);
    const own = (f: RouteFeature) => f.properties?.region_id === currentRegion;
    const uploaded = (kind: string) => (dynamicGeoFeatures as RouteFeature[]).filter((f) => f.properties?.kind === kind);

    // The first part of a surveyed river is its navigable main stem
    const surveyed = routeGeo.rivers.filter(own).flatMap((f) => linesOf(f).slice(0, 1));
    const rivers = surveyed.length ? surveyed : uploaded("river").flatMap(linesOf);
    const lighterNodes = nodes.filter((n) => (flowMetrics.byNode?.[n.node_id]?.lighterageTons ?? 0) > 0.5);
    const shoals = (lighterNodes.length ? lighterNodes : nodes).map((n): LngLat => [n.lon, n.lat]);
    for (const line of rivers) {
      legs.barge.push(...riverLegs(line, stops));
      legs.lighter.push(...shoalWindows(line, shoals));
    }

    const corridors = (kind: string) => [...routeGeo.corridors.filter((f) => own(f) && f.properties?.kind === kind), ...uploaded(kind)];
    const arcs = densifyAviationCorridors({
      type: "FeatureCollection" as const,
      features: corridors("aviation").map((f) => ({ type: "Feature" as const, properties: { kind: "aviation" }, geometry: f.geometry! })),
    });
    legs.plane = (arcs.features as RouteFeature[]).flatMap(linesOf).flatMap((line) => corridorLegs(line, stops));
    legs.truck = corridors("winter_road").flatMap(linesOf).flatMap((line) => corridorLegs(line, stops));
    return legs;
  }, [routeGeo, forecast, currentRegion, dynamicGeoFeatures, flowMetrics.byNode]);

  const fleetCounts = useMemo(() => {
    const planned = composeFleet({
      mapMode,
      seasonFilter,
      riverTons: flowMetrics.riverTons,
      lighterageTons: flowMetrics.lighterageTons,
      winterRoadTons: flowMetrics.winterRoadTons,
      aviationTons: flowMetrics.aviationTons,
      aviationFlights: flowMetrics.aviationFlights,
      factFlights: factAviationFlights,
      allowWinterRoad,
    });
    // Models belong to the flow layer, and only where a route exists for them
    for (const kind of VEHICLE_KINDS) {
      if (mapLayer !== "milp_flows" || !fleetLegs[kind].length) planned[kind] = 0;
    }
    return planned;
  }, [mapMode, seasonFilter, flowMetrics, factAviationFlights, allowWinterRoad, mapLayer, fleetLegs]);

  const fleetSceneCtx = useMemo<FleetSceneContext>(() => {
    const nodes = forecast?.region_id === currentRegion ? forecast.nodes : [];
    const criticalNodes = [...nodes]
      .map((n) => {
        const depthCm = nodeDepthCm(n, seasonIndex, lastPeriodIdx, horizonDay, depthShiftLive);
        return {
          name: n.limiting_shoal || n.node_name,
          lon: n.lon,
          lat: n.lat,
          depthCm,
          draftCm: n.required_loaded_draft_cm,
          deficit: n.required_loaded_draft_cm - depthCm,
        };
      })
      .filter((n) => n.deficit > -15)
      .sort((a, b) => b.deficit - a.deficit);
    const fallbackCritical =
      criticalNodes.length > 0
        ? criticalNodes
        : nodes.slice(0, 1).map((n) => ({ name: n.limiting_shoal || n.node_name, lon: n.lon, lat: n.lat }));
    return {
      mapMode,
      regionId: currentRegion,
      criticalNodes: fallbackCritical,
      aviationFlights: flowMetrics.aviationFlights,
      factFlights: factAviationFlights,
      lighterageTons: flowMetrics.lighterageTons,
    };
  }, [forecast, currentRegion, seasonIndex, lastPeriodIdx, horizonDay, depthShiftLive, mapMode, flowMetrics.aviationFlights, factAviationFlights, flowMetrics.lighterageTons]);

  useEffect(() => {
    if (loaded && fleetReady) fleetRef.current?.setScene(fleetLegs, fleetCounts, !prefersReducedMotion(), fleetSceneCtx);
  }, [loaded, fleetReady, fleetLegs, fleetCounts, fleetSceneCtx]);

  // Dragging the horizon day moves the fleet along its legs
  useEffect(() => {
    if (loaded) fleetRef.current?.setDay(onHorizon ? horizonDay : 0);
  }, [loaded, horizonDay, onHorizon, fleetLegs, fleetCounts]);

  // Dark halo over imagery or the dark theme, light halo over the light scheme
  useEffect(() => {
    const map = mapRef.current;
    if (map && loaded) setFleetHalo(map, basemap === "hybrid" || theme === "dark" ? "dark" : "light");
  }, [loaded, basemap, theme]);

  // Fairway stretches around each rift tinted by its status on the selected day
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const src = map.getSource("river-status-geo") as maplibregl.GeoJSONSource | undefined;
    if (!src) return;
    const features: GeoJSON.Feature[] = [];
    if (routeGeo && forecast?.region_id === currentRegion && mapLayer !== "sar_shoals") {
      const own = routeGeo.rivers.filter((f) => f.properties?.region_id === currentRegion).flatMap((f) => linesOf(f).slice(0, 1));
      const lines = own.length ? own : (dynamicGeoFeatures as RouteFeature[]).filter((f) => f.properties?.kind === "river").flatMap(linesOf);
      for (const n of forecast.nodes) {
        const shared = nodeRiskRef.current?.[n.node_id];
        const depthNow = nodeDepthCm(n, seasonIndex, lastPeriodIdx, horizonDay, depthShiftLive);
        const status: string = noData
          ? "unknown"
          : shared
            ? shared
            : depthNow < n.lighterage_draft_cm
              ? "critical"
              : depthNow < n.required_loaded_draft_cm
                ? "high"
                : "ok";
        for (const line of lines) {
          const seg = segmentAround(line, [n.lon, n.lat], status === "critical" ? 38 : 30);
          if (!seg || seg.length < 2) continue;
          features.push({ type: "Feature", properties: { status, node_id: n.node_id }, geometry: { type: "LineString", coordinates: seg } });
          break;
        }
      }
    }
    src.setData({ type: "FeatureCollection", features });
  }, [loaded, routeGeo, forecast, currentRegion, mapLayer, seasonIndex, lastPeriodIdx, horizonDay, depthShiftLive, dynamicGeoFeatures, noData, nodeRiskKey]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const src = map.getSource(PLACE_SOURCE) as maplibregl.GeoJSONSource | undefined;
    src?.setData(placeFeatures(forecast?.region_id === currentRegion ? forecast.nodes : []));
  }, [loaded, forecast, currentRegion]);

  // Fly / fitBounds to region whenever currentRegion or async dynamic camera updates
  const camKey = `${resolvedCamera.center[0].toFixed(3)},${resolvedCamera.center[1].toFixed(3)},${resolvedCamera.zoom.toFixed(2)},${resolvedCamera.bounds ? resolvedCamera.bounds.flat().map((v) => v.toFixed(2)).join(",") : "nobounds"}`;

  /** Descend to the active basin (globe → tactical mercator when coming from the overview). */
  const flyToRegion = (opts: { intro?: boolean } = {}) => {
    if (!opts.intro) cancelIntro();
    const map = mapRef.current;
    if (!map) return;
    const cam = resolvedCamera;
    const reduced = prefersReducedMotion();
    const fromGlobe = map.getZoom() < GLOBE_FLAT_ZOOM;
    // Intro keeps a slower hero descent; every other globe → basin hop is a quick 520 ms swoop.
    const duration = opts.intro ? 2800 : fromGlobe ? GLOBE_DESCENT.duration : undefined;
    if (cam.bounds) {
      // Leave room for the river brief on the left and the compact timeline bar at the bottom
      const wide = map.getContainer().clientWidth > 900;
      const padding = { top: 82, bottom: 80, left: wide ? 410 : 48, right: wide ? 84 : 48 };
      const fit = map.cameraForBounds(cam.bounds, { padding, maxZoom: 6.75, bearing: cam.bearing });
      const sw = cam.bounds[0];
      const ne = cam.bounds[1];
      // A basin always lands on the flat map: on narrow screens the fit would fall back onto the globe
      const zoom = Math.max(fit?.zoom ?? cam.zoom, GLOBE_FLAT_ZOOM + 0.2);
      const center = fit?.center ?? [(sw[0] + ne[0]) / 2, (sw[1] + ne[1]) / 2];
      const target = { center, zoom, pitch: is3D ? cam.pitch : 0, bearing: cam.bearing };
      if (reduced && opts.intro) map.jumpTo(target);
      else if (fromGlobe) map.easeTo({ ...target, duration: duration ?? GLOBE_DESCENT.duration, easing: smoothstep, essential: true });
      else map.easeTo({ ...target, duration: duration ?? 1100, easing: smoothstep, essential: true });
    } else if (reduced && opts.intro) {
      map.jumpTo({
        center: cam.center,
        zoom: cam.zoom,
        pitch: is3D ? cam.pitch : 0,
        bearing: cam.bearing,
      });
    } else {
      map.easeTo({
        center: cam.center,
        zoom: cam.zoom,
        pitch: is3D ? cam.pitch : 0,
        bearing: cam.bearing,
        duration: duration ?? (fromGlobe ? GLOBE_DESCENT.duration : 1100),
        easing: smoothstep,
        essential: true,
      });
    }
  };
  flyToRegionRef.current = () => flyToRegion();

  useEffect(() => {
    const cam = resolvedCamera;
    setTelemetry({
      zoom: cam.zoom.toFixed(2),
      center: `${cam.center[0].toFixed(2)},${cam.center[1].toFixed(2)}`,
    });
    const map = mapRef.current;
    if (!map || !loaded) return;
    if (pendingCameraCmdRef.current) {
      const cmd = pendingCameraCmdRef.current;
      pendingCameraCmdRef.current = null;
      if (cmd.kind === "bounds") flyToBounds(cmd.bounds);
      else flyToPoint(cmd.lon, cmd.lat, cmd.zoom);
      return;
    }
    if (introPendingRef.current) {
      // Hero entry: hold the Arctic globe for a beat, then descend into the basin
      introPendingRef.current = false;
      introTimerRef.current = window.setTimeout(() => {
        introTimerRef.current = null;
        flyToRegion({ intro: true });
      }, 450);
      return () => {
        if (introTimerRef.current !== null) {
          window.clearTimeout(introTimerRef.current);
          introTimerRef.current = null;
        }
      };
    }
    flyToRegion();
  }, [currentRegion, loaded, camKey]);

  // Basin beacons on the globe (one per built-in or dropped-in region)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const src = map.getSource("arctic-basins-beacons") as maplibregl.GeoJSONSource | undefined;
    if (!src) return;
    const features = regions.map((r, idx) => {
      const coords: [number, number] = BASIN_BEACON_COORDS[r.region_id] ?? [r.center.lon, r.center.lat];
      return {
        type: "Feature" as const,
        id: idx + 1,
        properties: {
          region_id: r.region_id,
          name: r.short_name.split("(")[0].trim() || r.name,
          active: r.region_id === currentRegion ? 1 : 0,
        },
        geometry: { type: "Point" as const, coordinates: coords },
      };
    });
    src.setData({ type: "FeatureCollection", features });
  }, [loaded, regions, currentRegion]);

  // Report globe ↔ tactical state to the shell (dock hides over the globe)
  const onProjectionChangeRef = useRef(onProjectionChange);
  onProjectionChangeRef.current = onProjectionChange;
  useEffect(() => {
    onProjectionChangeRef.current?.(webglUnavailable ? "mercator" : projectionMode);
  }, [projectionMode, webglUnavailable]);

  // Calm one-shot idle spin over the globe (~8 s, smooth ease-out to rest) so we never burn
  // 60 FPS forever; the first pointer/wheel/touch/key/focus stops it immediately.
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded || projectionMode !== "globe" || webglUnavailable || prefersReducedMotion()) return;
    const container = map.getContainer();
    let spinning = false;
    let disposed = false;
    let startTimer = 0;
    const SPIN_DURATION_MS = 8000;
    const SPIN_DEG = (GLOBE_SPIN_DEG_PER_S * SPIN_DURATION_MS) / 1000;

    const startSpin = () => {
      startTimer = 0;
      if (disposed || document.visibilityState !== "visible") return;
      if (map.isMoving() || map.getZoom() >= GLOBE_EXIT_ZOOM) return;
      const c = map.getCenter();
      spinning = true;
      map.easeTo({
        center: [c.lng + SPIN_DEG, c.lat],
        duration: SPIN_DURATION_MS,
        easing: smoothstep,
        essential: false,
      });
      map.once("moveend", () => {
        spinning = false;
      });
    };
    const stop = () => {
      window.clearTimeout(startTimer);
      startTimer = 0;
      if (spinning) {
        spinning = false;
        map.stop();
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Shift" || e.key === "Alt" || e.key === "Meta") return;
      stop();
    };
    container.addEventListener("pointerdown", stop, true);
    container.addEventListener("wheel", stop, { capture: true, passive: true });
    container.addEventListener("touchstart", stop, { capture: true, passive: true });
    window.addEventListener("keydown", onKey, true);
    document.addEventListener("focusin", stop, true);
    document.addEventListener("visibilitychange", stop);
    // Let the arrival flight (globe overview / zoom-out) settle before the calm showcase turn
    startTimer = window.setTimeout(startSpin, 1400);

    return () => {
      disposed = true;
      window.clearTimeout(startTimer);
      if (spinning) {
        spinning = false;
        map.stop();
      }
      container.removeEventListener("pointerdown", stop, true);
      container.removeEventListener("wheel", stop, true);
      container.removeEventListener("touchstart", stop, true);
      window.removeEventListener("keydown", onKey, true);
      document.removeEventListener("focusin", stop, true);
      document.removeEventListener("visibilitychange", stop);
    };
  }, [loaded, projectionMode, webglUnavailable]);

  // Place names (rivers, ports, rifts) appear together with the flat 2D map, never on the globe
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const apply = () => {
      for (const id of ["place-river-labels", "place-port-labels", "place-shoal-labels", "place-port-dots"]) {
        if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", projectionMode === "mercator" ? "visible" : "none");
      }
    };
    apply();
    // The place layers are added once the label font is ready: catch them as they arrive
    map.on("styledata", apply);
    return () => {
      map.off("styledata", apply);
    };
  }, [loaded, projectionMode]);

  // Horizon label culling on the globe: labels facing away from the camera or
  // without enough pixel budget fade out; overlapping survivors yield to the riskier node.
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    let raf = 0;
    let wasCulled = true;
    const CULL_BELOW_ZOOM = GLOBE_FLAT_ZOOM;
    const cull = () => {
      raf = 0;
      const zoom = map.getZoom();
      if (zoom >= CULL_BELOW_ZOOM) {
        if (wasCulled) {
          for (const m of markersRef.current) m.getElement().classList.remove("is-culled");
          wasCulled = false;
        }
        declutterFlat();
        return;
      }
      for (const m of markersRef.current) m.getElement().classList.remove("is-label-folded");
      wasCulled = true;
      const center = map.getCenter();
      const onSphere = zoom < GLOBE_FLAT_ZOOM;
      const candidates = markersRef.current
        .map((m) => {
          const el = m.getElement();
          const ll = m.getLngLat();
          const slant = onSphere ? globeSlant(ll.lng, ll.lat, center.lng, center.lat) : 1;
          const label = el.dataset.label ?? "";
          const importance = Number(el.dataset.importance ?? "0.5");
          return { el, ll, slant, label, importance, ok: labelVisibleOnGlobe(label, importance, slant, zoom) };
        })
        .sort((a, b) => b.importance - a.importance);
      const placed: { x0: number; x1: number; y0: number; y1: number }[] = [];
      for (const c of candidates) {
        let visible = c.ok;
        if (visible) {
          const pt = map.project(c.ll);
          const width = c.label.length * 6.6 + 64;
          const box = { x0: pt.x - NODE_DOT_RADIUS, x1: pt.x - NODE_DOT_RADIUS + width, y0: pt.y - 13, y1: pt.y + 13 };
          visible = !placed.some((p) => box.x0 < p.x1 && box.x1 > p.x0 && box.y0 < p.y1 && box.y1 > p.y0);
          if (visible) placed.push(box);
        }
        c.el.classList.toggle("is-culled", !visible);
      }
    };
    // Keep the dot georeferenced. Flip the caption near the right edge
    // and reserve the top controls and timeline on small screens.
    const declutterFlat = () => {
      const width = map.getContainer().clientWidth;
      const height = map.getContainer().clientHeight;
      for (const m of markersRef.current) {
        const el = m.getElement();
        const { x, y } = map.project(m.getLngLat());
        const right = width - (y < 185 ? 64 : 8);
        const labelWidth = el.offsetWidth + 4;
        const left = width <= 640 && x + labelWidth > right;
        el.classList.toggle("caption-left", left);
        el.classList.toggle("is-label-folded", width <= 640 &&
          (y < 72 || y > height - 136 || (left && x < labelWidth + 8)));
      }
    };
    const request = () => {
      if (!raf) raf = requestAnimationFrame(cull);
    };
    map.on("move", request);
    request();
    return () => {
      map.off("move", request);
      if (raf) cancelAnimationFrame(raf);
    };
  }, [loaded, forecast?.region_id, forecast?.nodes.length, mapLayer, noData]);

  // Analytical layers live in the tactical view: switching to SAR / risk on the globe descends first
  useEffect(() => {
    if (!loaded || mapLayer === "milp_flows") return;
    const map = mapRef.current;
    if (map && map.getZoom() < GLOBE_FLAT_ZOOM) flyToRegion();
  }, [mapLayer, loaded]);

  // Islands stacked next to the dock (KPI pill) and under the top-left island (left stack,
  // dropin toast, legend popover on phones) follow their real heights
  useEffect(() => {
    const leftStack = hudLeftStackRef.current;
    if (!leftStack || typeof ResizeObserver === "undefined") return;
    const root = document.documentElement.style;
    const syncHeights = () => {
      const lh = Math.round(leftStack.offsetHeight);
      root.setProperty("--hud-left-stack-h", lh > 0 ? `${lh + 8}px` : "0px");
    };
    const ro = new ResizeObserver(syncHeights);
    ro.observe(leftStack);
    syncHeights();
    return () => ro.disconnect();
  }, []);

  const prevOverlayRightRef = useRef(0);
  // The map always fills the viewport; the inspector only shifts the camera's visual centre
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    if (prevOverlayRightRef.current === overlayRight) return;
    prevOverlayRightRef.current = overlayRight;
    map.easeTo({
      padding: { top: 0, bottom: 0, left: 0, right: overlayRight },
      duration: prefersReducedMotion() ? 0 : 320,
      easing: (t) => 1 - Math.pow(1 - t, 3),
      essential: true,
    });
  }, [overlayRight, loaded]);

  // Render / update HTML markers in place (never destroy/recreate on horizonDay or risk ticks)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded || !forecast) return;

    const depthDelta = flowMetrics.isLiveOverride ? flowMetrics.depthShiftCm : 0;
    const nodes = forecast.nodes;
    const nextKey = `${forecast.region_id}|${nodes.map((n) => n.node_id).join(",")}`;

    const markerRisk = (n: ForecastNode, liveDepth: number): string => {
      if (noData) return "NODATA";
      const shared = nodeRiskRef.current?.[n.node_id];
      if (shared) return RISK_TO_MARKER[shared];
      return liveDepth < n.lighterage_draft_cm ? "CRITICAL" : liveDepth < n.required_loaded_draft_cm ? "HIGH" : "LOW";
    };

    const nodePopup = (n: ForecastNode, liveDepth: number, probPct: number, liveRisk: string) =>
      buildNodePopup(n, {
        depth: liveDepth,
        probPct,
        risk: liveRisk,
        noData,
        stressCm: depthDelta,
        onOpen: () => onNodeOpenRef.current?.(n),
      });
    // Permanent label: name + depth (flows) or name only (risk); probability only in the card
    const labelMetric = (liveDepth: number) => (noData ? "нет данных" : mapLayer === "disruption_risk" ? "" : `${liveDepth} см`);

    const existing = markerEntriesRef.current;
    if (existing.key === nextKey && existing.items.length === nodes.length) {
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const entry = existing.items[i];
        entry.node = n;
        const liveDepth = nodeDepthCm(n, seasonIndex, lastPeriodIdx, horizonDay, depthDelta);
        const liveRisk = markerRisk(n, liveDepth);
        const probPct = Math.round(n.disruption_probability * 100);
        const riskHighlight = mapLayer === "disruption_risk" && n.disruption_probability >= 0.45;
        const shortName = cleanNodeShort(n.node_name);

        entry.el.classList.toggle("selected", selectedNodeId === n.node_id);
        entry.el.classList.toggle("risk-alert", riskHighlight);
        entry.el.dataset.label = shortName;
        entry.el.dataset.importance = String(0.35 + 0.65 * Math.min(1, Math.max(0, n.disruption_probability)));
        entry.el.setAttribute("data-disruption-prob", String(n.disruption_probability));

        const nextDotClass = `shoal-dot ${liveRisk}`;
        if (entry.dotEl.className !== nextDotClass) entry.dotEl.className = nextDotClass;
        if (entry.nameEl.textContent !== shortName) entry.nameEl.textContent = shortName;
        const nextDepthClass = `shoal-depth readout ${liveRisk}`;
        if (entry.depthEl.className !== nextDepthClass) entry.depthEl.className = nextDepthClass;
        const nextMetric = labelMetric(liveDepth);
        if (entry.depthEl.textContent !== nextMetric) entry.depthEl.textContent = nextMetric;
        entry.depthEl.hidden = !nextMetric;

        if (entry.lon !== n.lon || entry.lat !== n.lat) {
          entry.lon = n.lon;
          entry.lat = n.lat;
          entry.marker.setLngLat([n.lon, n.lat]);
        }

        const card = nodePopup(n, liveDepth, probPct, liveRisk);
        if (entry.lastPopupHtml !== card.key) {
          entry.lastPopupHtml = card.key;
          entry.popup.setDOMContent(card.el);
        }
      }
      return;
    }

    for (const it of existing.items) {
      window.clearTimeout(it.hideTimer);
      it.popup.remove();
    }
    markersRef.current.forEach((m) => m.remove());
    markersRef.current = [];
    const nextItems: typeof markerEntriesRef.current.items = [];

    nodes.forEach((n) => {
      const liveDepth = nodeDepthCm(n, seasonIndex, lastPeriodIdx, horizonDay, depthDelta);
      const liveRisk = markerRisk(n, liveDepth);
      const probPct = Math.round(n.disruption_probability * 100);
      const riskHighlight = mapLayer === "disruption_risk" && n.disruption_probability >= 0.45;
      const shortName = cleanNodeShort(n.node_name);

      const el = document.createElement("div");
      el.className = `shoal-marker ${selectedNodeId === n.node_id ? "selected" : ""} ${riskHighlight ? "risk-alert" : ""}`;
      // Globe label budget (horizon culling): label text + importance = disruption risk
      el.dataset.label = shortName;
      el.dataset.importance = String(0.35 + 0.65 * Math.min(1, Math.max(0, n.disruption_probability)));
      el.setAttribute("data-node-id", n.node_id);
      el.setAttribute("data-disruption-prob", String(n.disruption_probability));

      const dotEl = document.createElement("span");
      dotEl.className = `shoal-dot ${liveRisk}`;
      const pillEl = document.createElement("span");
      pillEl.className = "shoal-pill";
      const nameEl = document.createElement("span");
      nameEl.className = "shoal-name";
      nameEl.textContent = shortName;
      const depthEl = document.createElement("span");
      depthEl.className = `shoal-depth readout ${liveRisk}`;
      depthEl.textContent = labelMetric(liveDepth);
      depthEl.hidden = !depthEl.textContent;
      pillEl.append(nameEl, depthEl);
      el.append(dotEl, pillEl);

      const card = nodePopup(n, liveDepth, probPct, liveRisk);
      const popup = new maplibregl.Popup({ offset: 14, closeOnClick: true, maxWidth: "280px", className: "node-popup" })
        .setLngLat([n.lon, n.lat])
        .setDOMContent(card.el);

      // The status dot sits exactly on the node; the label pill trails to the right of the channel point
      const marker = new maplibregl.Marker({ element: el, anchor: "left", offset: [-NODE_DOT_RADIUS, 0] })
        .setLngLat([n.lon, n.lat])
        .addTo(map);

      const entry = {
        nodeId: n.node_id,
        node: n,
        marker,
        el,
        dotEl,
        nameEl,
        depthEl,
        popup,
        lastPopupHtml: card.key,
        pinned: false,
        hideTimer: 0,
        lon: n.lon,
        lat: n.lat,
      };

      // Hover shows the card, leaving hides it (with a grace period to reach its button); a click pins it
      const showCard = () => {
        window.clearTimeout(entry.hideTimer);
        if (!entry.popup.isOpen()) entry.popup.setLngLat([entry.lon, entry.lat]).addTo(map);
      };
      const hideCardSoon = () => {
        window.clearTimeout(entry.hideTimer);
        if (entry.pinned) return;
        entry.hideTimer = window.setTimeout(() => {
          if (!entry.pinned) entry.popup.remove();
        }, 220);
      };
      popup.on("open", () => {
        const pe = popup.getElement();
        pe?.addEventListener("mouseenter", () => window.clearTimeout(entry.hideTimer));
        pe?.addEventListener("mouseleave", hideCardSoon);
      });
      popup.on("close", () => {
        entry.pinned = false;
      });
      el.addEventListener("mouseenter", showCard);
      el.addEventListener("mouseleave", hideCardSoon);

      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const currentNode = entry.node;
        onSelectNodeRef.current(currentNode);
        showCard();
        entry.pinned = true;
        const targetZoom = Math.max(map.getZoom(), RIVER_FLY_MIN_ZOOM);
        if (prefersReducedMotion()) {
          map.jumpTo({ center: [currentNode.lon, currentNode.lat], zoom: targetZoom, pitch: is3DRef.current ? 30 : 0 });
        } else {
          map.flyTo({
            center: [currentNode.lon, currentNode.lat],
            zoom: targetZoom,
            pitch: is3DRef.current ? 30 : 0,
            speed: 1.2,
            easing: smoothstep,
            essential: true,
          });
        }
      });

      markersRef.current.push(marker);
      nextItems.push(entry);
    });

    markerEntriesRef.current = { regionId: forecast.region_id, key: nextKey, items: nextItems };
  }, [forecast, loaded, seasonIndex, lastPeriodIdx, horizonDay, selectedNodeId, periods, mapLayer, flowMetrics.isLiveOverride, flowMetrics.depthShiftCm, noData, nodeRiskKey]);

  // «!» alert markers for geo-referenced alerts active on the selected date
  const alertPinsKey = (alertPins ?? []).map((a) => `${a.id}:${a.severity}`).join("|");
  useEffect(() => {
    const map = mapRef.current;
    alertMarkersRef.current.forEach((m) => m.remove());
    alertMarkersRef.current = [];
    if (!map || !loaded || !alertPins?.length) return;
    // Several alerts on one rift share a single «!» (worst severity first)
    const groups = new Map<string, MapAlertPin[]>();
    for (const pin of alertPins) {
      const key = `${pin.lon.toFixed(3)},${pin.lat.toFixed(3)}`;
      groups.set(key, [...(groups.get(key) ?? []), pin]);
    }
    for (const pins of groups.values()) {
      const lead = pins[0];
      const el = document.createElement("button");
      el.type = "button";
      el.className = `alert-pin risk-${lead.severity}`;
      const glyph = document.createElement("span");
      glyph.className = "alert-pin-glyph";
      glyph.setAttribute("aria-hidden", "true");
      glyph.textContent = "!";
      el.appendChild(glyph);
      el.setAttribute("data-testid", "map-alert-pin");
      el.setAttribute("data-alert-id", lead.id);
      el.setAttribute("aria-label", `Угроза: ${lead.title}${pins.length > 1 ? ` и ещё ${pins.length - 1}` : ""}`);
      el.title = lead.title;

      const box = document.createElement("div");
      box.className = "alert-pop";
      for (const pin of pins.slice(0, 3)) {
        const row = document.createElement("div");
        row.className = "alert-pop-row";
        const head = document.createElement("div");
        head.className = `alert-pop-title risk-${pin.severity}`;
        head.textContent = pin.title;
        const body = document.createElement("div");
        body.className = "alert-pop-detail";
        body.textContent = pin.detail;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "alert-pop-btn";
        btn.append(document.createTextNode("Открыть в Штабе"));
        btn.setAttribute("data-testid", "alert-open-hq");
        btn.addEventListener("click", () => onAlertOpenRef.current?.(pin.id));
        row.append(head, body, btn);
        box.append(row);
      }
      if (pins.length > 3) {
        const more = document.createElement("div");
        more.className = "alert-pop-more";
        more.textContent = `Ещё ${pins.length - 3} в Центре угроз`;
        box.append(more);
      }
      const popup = new maplibregl.Popup({ offset: 16, closeOnClick: true, maxWidth: "300px", className: "alert-popup" }).setDOMContent(box);
      const marker = new maplibregl.Marker({ element: el, anchor: "bottom", offset: [0, -14] })
        .setLngLat([lead.lon, lead.lat])
        .setPopup(popup)
        .addTo(map);
      alertMarkersRef.current.push(marker);
    }
    return () => {
      alertMarkersRef.current.forEach((m) => m.remove());
      alertMarkersRef.current = [];
    };
  }, [loaded, alertPinsKey]);

  // Hidden behind the HQ: pause the fleet loop like a hidden tab; resize when shown again
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    if (active) {
      map.resize();
      fleetRef.current?.resume();
    } else {
      map.stop();
      fleetRef.current?.pause();
    }
  }, [active, loaded]);

  const flyToGlobe = () => {
    cancelIntro();
    pendingCameraCmdRef.current = null;
    if (webglUnavailable) {
      setFallbackView("globe");
      return;
    }
    const map = mapRef.current;
    if (!map) return;
    const target = { ...GLOBE_CAMERA };
    if (prefersReducedMotion()) {
      map.jumpTo(target);
    } else {
      map.easeTo({ ...target, duration: 1650, easing: smoothstep, essential: true });
    }
  };

  const handleGlobeOverview = () => {
    cancelIntro();
    if (webglUnavailable) {
      setFallbackView((v) => (v === "globe" ? "basin" : "globe"));
      return;
    }
    const map = mapRef.current;
    if (!map) return;
    if (map.getZoom() < GLOBE_EXIT_ZOOM) {
      flyToRegion();
      return;
    }
    flyToGlobe();
  };

  const handleZoomIn = () => {
    if (webglUnavailable) {
      setFallbackZoomDelta((z) => Math.min(2.0, Number((z + 0.45).toFixed(2))));
      return;
    }
    mapRef.current?.zoomIn({ duration: prefersReducedMotion() ? 0 : 220 });
  };

  const handleZoomOut = () => {
    if (webglUnavailable) {
      setFallbackZoomDelta((z) => Math.max(-1.2, Number((z - 0.45).toFixed(2))));
      return;
    }
    mapRef.current?.zoomOut({ duration: prefersReducedMotion() ? 0 : 220 });
  };

  const flyToBounds = (bounds: [[number, number], [number, number]]) => {
    cancelIntro();
    if (webglUnavailable) {
      setFallbackView("basin");
      return;
    }
    const map = mapRef.current;
    if (!map || !loadedRef.current) {
      pendingCameraCmdRef.current = { kind: "bounds", bounds };
      return;
    }
    pendingCameraCmdRef.current = null;
    const padding = { top: 96, bottom: 150, left: 72, right: 72 };
    const duration = prefersReducedMotion() ? 0 : map.getZoom() < GLOBE_FLAT_ZOOM ? GLOBE_DESCENT.duration : 1100;
    // Land straight on the sharp basin imagery: never frame a river wider than z6.2
    const fit = map.cameraForBounds(bounds, { padding, maxZoom: 7.2, bearing: 0 });
    if (fit?.center && fit.zoom != null) {
      map.flyTo({
        center: fit.center,
        zoom: Math.max(RIVER_FLY_MIN_ZOOM, fit.zoom),
        pitch: 18,
        bearing: 0,
        duration,
        easing: smoothstep,
        essential: true,
      });
      return;
    }
    map.fitBounds(bounds, { padding, maxZoom: 7.2, pitch: 18, bearing: 0, duration, easing: smoothstep, essential: true });
  };
  const flyToPoint = (lon: number, lat: number, zoom = 6.4) => {
    cancelIntro();
    if (webglUnavailable) {
      setFallbackView("basin");
      return;
    }
    const map = mapRef.current;
    if (!map || !loadedRef.current) {
      pendingCameraCmdRef.current = { kind: "point", lon, lat, zoom };
      return;
    }
    pendingCameraCmdRef.current = null;
    if (prefersReducedMotion()) {
      map.jumpTo({ center: [lon, lat], zoom, pitch: 24 });
    } else {
      const fromGlobe = map.getZoom() < GLOBE_FLAT_ZOOM;
      map.flyTo({
        center: [lon, lat],
        zoom,
        pitch: 24,
        ...(fromGlobe ? { duration: GLOBE_DESCENT.duration, curve: GLOBE_DESCENT.curve } : { speed: 1.1, curve: 1.4 }),
        easing: smoothstep,
        essential: true,
      });
    }
  };

  const globeOverviewRef = useRef(handleGlobeOverview);
  globeOverviewRef.current = handleGlobeOverview;
  useEffect(() => {
    const onGlobe = () => globeOverviewRef.current();
    window.addEventListener(GLOBE_OVERVIEW_EVENT, onGlobe);
    return () => window.removeEventListener(GLOBE_OVERVIEW_EVENT, onGlobe);
  }, []);

  const fbCam = resolvedCamera;
  const fbW = 960;
  const fbH = 640;
  const fbZoom = fbCam.zoom - 0.25 + fallbackZoomDelta;
  const fbCenterLon = fbCam.center[0];
  const fbCenterLat = fbCam.center[1];

  // Memoize SVG fallback geometry paths so horizon/hover/mode re-renders never re-project GeoJSON
  const fallbackPaths = useMemo(() => {
    if (!webglUnavailable || !fallbackGeo) return null;
    const center: [number, number] = [fbCenterLon, fbCenterLat];
    return {
      land: fallbackGeo.land.map((feat) => featureToSvgPath(feat, center, fbZoom, fbW, fbH)),
      riversCtx: fallbackGeo.riversCtx.map((feat) => featureToSvgPath(feat, center, fbZoom, fbW, fbH)),
      corridors: fallbackGeo.corridors
        .filter((feat) => feat.properties?.region_id === currentRegion)
        .map((feat) => ({
          kind: String(feat.properties?.kind ?? ""),
          d: featureToSvgPath(feat, center, fbZoom, fbW, fbH),
        })),
      riversTarget: fallbackGeo.riversTarget.map((feat) => ({
        isActive: feat.properties?.region_id === currentRegion,
        d: featureToSvgPath(feat, center, fbZoom, fbW, fbH),
      })),
    };
  }, [webglUnavailable, fallbackGeo, fbCenterLon, fbCenterLat, fbZoom, currentRegion]);

  const dynamicFallbackPaths = useMemo(() => {
    if (!webglUnavailable || !isDynamicRegion || !dynamicGeoFeatures.length) return [];
    const center: [number, number] = [fbCenterLon, fbCenterLat];
    return dynamicGeoFeatures
      .map((feat) => ({
        kind: String(feat.properties?.kind ?? ""),
        d: featureToSvgPath(feat, center, fbZoom, fbW, fbH),
      }))
      .filter((item) => Boolean(item.d));
  }, [webglUnavailable, isDynamicRegion, dynamicGeoFeatures, fbCenterLon, fbCenterLat, fbZoom]);

  const sarFallbackPaths = useMemo(() => {
    if (!webglUnavailable || mapLayer !== "sar_shoals" || !sarShoals?.features?.length) return [];
    const center: [number, number] = [fbCenterLon, fbCenterLat];
    return sarShoals.features
      .map((feat) => ({
        feat,
        d: featureToSvgPath(feat as unknown as FallbackGeoFeature, center, fbZoom, fbW, fbH),
      }))
      .filter((item) => Boolean(item.d));
  }, [webglUnavailable, mapLayer, sarShoals, fbCenterLon, fbCenterLat, fbZoom]);

  const zoomAttr = webglUnavailable ? fbZoom.toFixed(2) : telemetry.zoom;
  const centerAttr = webglUnavailable
    ? `${fbCam.center[0].toFixed(2)},${fbCam.center[1].toFixed(2)}`
    : telemetry.center;

  const corridorOpacity = (kind: string): number => {
    const dim = mapLayer === "milp_flows" ? 1 : 0.3;
    if (seasonFilter === "navigation") return (kind === "smp" ? 0.92 : 0.16) * dim;
    if (seasonFilter === "dead_gap") return (kind === "aviation" ? 0.95 : 0.2) * dim;
    if (seasonFilter === "winter") return (kind === "winter_road" ? 0.96 : 0.18) * dim;
    if (mapMode === "fact") return (kind === "aviation" ? 0.95 : kind === "smp" ? 0.8 : 0.45) * dim;
    if (mapMode === "plan") {
      if (kind === "aviation") {
        const aviaLive = flowMetrics.aviationTons > 0.5 || flowMetrics.aviationFlights > 0;
        return (flowMetrics.isLiveOverride && aviaLive ? 0.94 : allowLighterage && !aviaLive ? 0.22 : 0.78) * dim;
      }
      if (kind === "winter_road") return (allowWinterRoad || flowMetrics.winterRoadTons > 0.5 ? 0.92 : 0.16) * dim;
      return 0.8 * dim;
    }
    return (kind === "winter_road" ? 0.9 : 0.7) * dim;
  };

  const sarCount = sarShoals?.features?.length ?? 0;
  const projectionAttr = webglUnavailable ? (fallbackView === "globe" ? "globe" : "mercator") : projectionMode;
  const showFallbackGlobe = webglUnavailable && fallbackView === "globe";

  if (controlRef) {
    controlRef.current = {
      flyToBounds,
      flyToPoint,
      showGlobe: () => {
        flyToGlobe();
      },
      showBasin: () => {
        cancelIntro();
        if (webglUnavailable) {
          setFallbackView("basin");
          return;
        }
        flyToRegion();
      },
      zoomIn: handleZoomIn,
      zoomOut: handleZoomOut,
    };
  }

  return (
    <div
      ref={mapStageRef}
      className="map-stage"
      data-map-surface="true"
      data-region={currentRegion}
      data-mode={mapMode}
      data-map-layer={mapLayer}
      data-live-stress={String(flowMetrics.isLiveOverride)}
      data-flow-source={flowMetrics.source}
      data-flow-river-tons={String(Math.round(flowMetrics.riverTons))}
      data-flow-lighterage-tons={String(Math.round(flowMetrics.lighterageTons))}
      data-flow-winter-tons={String(Math.round(flowMetrics.winterRoadTons))}
      data-flow-aviation-tons={String(Math.round(flowMetrics.aviationTons))}
      data-flow-aviation-flights={String(Math.round(flowMetrics.aviationFlights))}
      data-sar-shoals-count={String(sarCount)}
      data-zoom={zoomAttr}
      data-center={centerAttr}
      data-projection={projectionAttr}
      data-basemap={webglUnavailable ? "scheme" : basemap}
      data-fleet-barges={String(fleetCounts.barge)}
      data-fleet-lighters={String(fleetCounts.lighter)}
      data-fleet-planes={String(fleetCounts.plane)}
      data-fleet-trucks={String(fleetCounts.truck)}
    >
      <div className="globe-cosmos" aria-hidden="true">
        <svg className="globe-cosmos-svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">
          <defs>
            <radialGradient id="cosmos-limb-glow" cx="50%" cy="50%" r="48%">
              <stop offset="0%" stopColor="#1e3a6d" stopOpacity="0.26" />
              <stop offset="55%" stopColor="#0f2347" stopOpacity="0.10" />
              <stop offset="100%" stopColor="#030712" stopOpacity="0" />
            </radialGradient>
          </defs>
          <rect width="1600" height="900" fill="url(#cosmos-limb-glow)" />
          <g>
            <circle cx="263" cy="347" r="1.15" fill="#e2eeff" opacity="0.66" />
            <circle cx="477" cy="635" r="1.15" fill="#bfdbfe" opacity="0.46" />
            <circle cx="1558" cy="811" r="1.15" fill="#e2eeff" opacity="0.4" />
            <circle cx="1277" cy="102" r="0.65" fill="#e2eeff" opacity="0.32" />
            <circle cx="940" cy="31" r="1.0" fill="#f8fafc" opacity="0.52" />
            <circle cx="833" cy="277" r="0.85" fill="#cbd5e1" opacity="0.67" />
            <circle cx="790" cy="783" r="1.15" fill="#cbd5e1" opacity="0.5" />
            <circle cx="203" cy="590" r="1.15" fill="#bfdbfe" opacity="0.33" />
            <circle cx="308" cy="680" r="1.15" fill="#cbd5e1" opacity="0.33" />
            <circle cx="764" cy="492" r="1.0" fill="#bfdbfe" opacity="0.23" />
            <circle cx="258" cy="455" r="1.15" fill="#bfdbfe" opacity="0.58" />
            <circle cx="835" cy="557" r="0.85" fill="#bfdbfe" opacity="0.6" />
            <circle cx="1070" cy="550" r="0.65" fill="#f8fafc" opacity="0.47" />
            <circle cx="120" cy="741" r="1.15" fill="#e2eeff" opacity="0.62" />
            <circle cx="1489" cy="657" r="1.0" fill="#bfdbfe" opacity="0.42" />
            <circle cx="488" cy="144" r="1.0" fill="#cbd5e1" opacity="0.52" />
            <circle cx="1166" cy="431" r="0.85" fill="#bfdbfe" opacity="0.45" />
            <circle cx="843" cy="463" r="0.75" fill="#cbd5e1" opacity="0.33" />
            <circle cx="38" cy="53" r="0.75" fill="#bfdbfe" opacity="0.51" />
            <circle cx="1090" cy="521" r="0.85" fill="#cbd5e1" opacity="0.64" />
            <circle cx="1438" cy="517" r="1.0" fill="#bfdbfe" opacity="0.44" />
            <circle cx="909" cy="591" r="0.65" fill="#cbd5e1" opacity="0.6" />
            <circle cx="957" cy="851" r="0.65" fill="#cbd5e1" opacity="0.4" />
            <circle cx="947" cy="207" r="1.0" fill="#bfdbfe" opacity="0.6" />
            <circle cx="151" cy="684" r="0.85" fill="#cbd5e1" opacity="0.63" />
            <circle cx="217" cy="219" r="1.0" fill="#e2eeff" opacity="0.25" />
            <circle cx="208" cy="20" r="1.0" fill="#e2eeff" opacity="0.47" />
            <circle cx="1269" cy="832" r="0.75" fill="#e2eeff" opacity="0.3" />
            <circle cx="1559" cy="579" r="0.85" fill="#cbd5e1" opacity="0.51" />
            <circle cx="336" cy="25" r="0.85" fill="#bfdbfe" opacity="0.51" />
            <circle cx="1432" cy="757" r="0.75" fill="#bfdbfe" opacity="0.45" />
            <circle cx="1224" cy="154" r="1.15" fill="#cbd5e1" opacity="0.62" />
            <circle cx="192" cy="447" r="0.75" fill="#cbd5e1" opacity="0.65" />
            <circle cx="1059" cy="441" r="1.0" fill="#f8fafc" opacity="0.58" />
            <circle cx="790" cy="34" r="0.65" fill="#e2eeff" opacity="0.37" />
            <circle cx="125" cy="873" r="0.85" fill="#e2eeff" opacity="0.5" />
            <circle cx="72" cy="542" r="1.0" fill="#cbd5e1" opacity="0.34" />
            <circle cx="941" cy="353" r="0.65" fill="#bfdbfe" opacity="0.43" />
            <circle cx="1190" cy="653" r="0.75" fill="#f8fafc" opacity="0.26" />
            <circle cx="908" cy="658" r="0.85" fill="#f8fafc" opacity="0.41" />
            <circle cx="1409" cy="747" r="0.65" fill="#e2eeff" opacity="0.45" />
            <circle cx="420" cy="682" r="0.75" fill="#e2eeff" opacity="0.2" />
            <circle cx="945" cy="792" r="0.75" fill="#e2eeff" opacity="0.42" />
            <circle cx="284" cy="681" r="1.15" fill="#f8fafc" opacity="0.29" />
            <circle cx="348" cy="697" r="0.75" fill="#bfdbfe" opacity="0.37" />
            <circle cx="1111" cy="444" r="0.65" fill="#f8fafc" opacity="0.37" />
            <circle cx="724" cy="198" r="0.85" fill="#bfdbfe" opacity="0.41" />
            <circle cx="609" cy="498" r="0.75" fill="#bfdbfe" opacity="0.34" />
            <circle cx="930" cy="142" r="1.15" fill="#cbd5e1" opacity="0.58" />
            <circle cx="213" cy="239" r="0.75" fill="#e2eeff" opacity="0.18" />
            <circle cx="950" cy="681" r="0.85" fill="#f8fafc" opacity="0.38" />
            <circle cx="75" cy="380" r="0.75" fill="#f8fafc" opacity="0.36" />
            <circle cx="244" cy="655" r="0.85" fill="#f8fafc" opacity="0.46" />
            <circle cx="1187" cy="321" r="1.15" fill="#f8fafc" opacity="0.31" />
            <circle cx="227" cy="820" r="0.85" fill="#bfdbfe" opacity="0.23" />
            <circle cx="370" cy="128" r="0.65" fill="#f8fafc" opacity="0.56" />
            <circle cx="1342" cy="665" r="0.65" fill="#cbd5e1" opacity="0.43" />
            <circle cx="1224" cy="877" r="0.65" fill="#cbd5e1" opacity="0.33" />
            <circle cx="350" cy="287" r="0.85" fill="#bfdbfe" opacity="0.21" />
            <circle cx="546" cy="444" r="0.65" fill="#f8fafc" opacity="0.21" />
            <circle cx="67" cy="337" r="0.65" fill="#cbd5e1" opacity="0.23" />
            <circle cx="665" cy="818" r="1.0" fill="#e2eeff" opacity="0.48" />
            <circle cx="847" cy="343" r="1.15" fill="#bfdbfe" opacity="0.29" />
            <circle cx="892" cy="712" r="0.65" fill="#cbd5e1" opacity="0.52" />
            <circle cx="816" cy="318" r="0.85" fill="#bfdbfe" opacity="0.21" />
            <circle cx="68" cy="308" r="0.85" fill="#e2eeff" opacity="0.32" />
            <circle cx="628" cy="806" r="1.0" fill="#e2eeff" opacity="0.34" />
            <circle cx="1130" cy="370" r="0.75" fill="#e2eeff" opacity="0.46" />
            <circle cx="352" cy="653" r="0.65" fill="#f8fafc" opacity="0.24" />
            <circle cx="1090" cy="382" r="1.15" fill="#cbd5e1" opacity="0.5" />
            <circle cx="78" cy="454" r="1.15" fill="#bfdbfe" opacity="0.24" />
            <circle cx="806" cy="406" r="0.75" fill="#f8fafc" opacity="0.57" />
            <circle cx="276" cy="207" r="1.15" fill="#bfdbfe" opacity="0.19" />
            <circle cx="542" cy="825" r="0.75" fill="#e2eeff" opacity="0.29" />
            <circle cx="586" cy="574" r="1.0" fill="#cbd5e1" opacity="0.39" />
            <circle cx="303" cy="661" r="1.15" fill="#f8fafc" opacity="0.22" />
            <circle cx="1152" cy="58" r="1.15" fill="#cbd5e1" opacity="0.59" />
            <circle cx="1316" cy="552" r="0.85" fill="#e2eeff" opacity="0.21" />
            <circle cx="1305" cy="268" r="1.0" fill="#f8fafc" opacity="0.21" />
            <circle cx="1410" cy="540" r="0.75" fill="#bfdbfe" opacity="0.64" />
            <circle cx="1468" cy="388" r="0.75" fill="#cbd5e1" opacity="0.46" />
            <circle cx="723" cy="225" r="0.85" fill="#bfdbfe" opacity="0.36" />
            <circle cx="1143" cy="850" r="1.0" fill="#cbd5e1" opacity="0.63" />
            <circle cx="404" cy="182" r="1.0" fill="#e2eeff" opacity="0.26" />
            <circle cx="745" cy="853" r="1.15" fill="#e2eeff" opacity="0.53" />
            <circle cx="1328" cy="196" r="0.65" fill="#cbd5e1" opacity="0.33" />
            <circle cx="302" cy="751" r="0.65" fill="#e2eeff" opacity="0.68" />
            <circle cx="1112" cy="242" r="1.15" fill="#e2eeff" opacity="0.33" />
            <circle cx="825" cy="409" r="1.15" fill="#f8fafc" opacity="0.66" />
            <circle cx="1061" cy="127" r="0.65" fill="#bfdbfe" opacity="0.25" />
            <circle cx="703" cy="580" r="0.85" fill="#f8fafc" opacity="0.34" />
            <circle cx="352" cy="319" r="0.85" fill="#cbd5e1" opacity="0.45" />
            <circle cx="294" cy="417" r="0.75" fill="#e2eeff" opacity="0.67" />
            <circle cx="1260" cy="683" r="1.0" fill="#cbd5e1" opacity="0.65" />
            <circle cx="1120" cy="194" r="1.15" fill="#cbd5e1" opacity="0.19" />
            <circle cx="1124" cy="168" r="0.75" fill="#e2eeff" opacity="0.19" />
            <circle cx="1074" cy="703" r="0.65" fill="#e2eeff" opacity="0.6" />
            <circle cx="773" cy="329" r="0.75" fill="#f8fafc" opacity="0.45" />
            <circle cx="279" cy="128" r="0.85" fill="#e2eeff" opacity="0.42" />
            <circle cx="800" cy="288" r="1.15" fill="#e2eeff" opacity="0.33" />
            <circle cx="732" cy="505" r="1.0" fill="#f8fafc" opacity="0.24" />
            <circle cx="754" cy="719" r="1.0" fill="#cbd5e1" opacity="0.64" />
            <circle cx="189" cy="90" r="0.65" fill="#cbd5e1" opacity="0.58" />
            <circle cx="563" cy="791" r="0.75" fill="#bfdbfe" opacity="0.26" />
            <circle cx="1056" cy="595" r="0.85" fill="#bfdbfe" opacity="0.34" />
            <circle cx="845" cy="341" r="0.75" fill="#bfdbfe" opacity="0.28" />
            <circle cx="470" cy="725" r="0.85" fill="#cbd5e1" opacity="0.56" />
            <circle cx="859" cy="871" r="1.15" fill="#f8fafc" opacity="0.37" />
            <circle cx="924" cy="780" r="1.15" fill="#f8fafc" opacity="0.51" />
            <circle cx="903" cy="294" r="0.85" fill="#cbd5e1" opacity="0.6" />
          </g>
        </svg>
      </div>
      <div ref={containerRef} className="map-canvas" />
      {showFallbackGlobe && (
        <OrthoGlobeFallback
          fallbackGeo={fallbackGeo}
          regions={regions}
          currentRegion={currentRegion}
          onPickRegion={(rid) => {
            setFallbackView("basin");
            if (rid !== currentRegion) onSelectRegion(rid);
          }}
        />
      )}
      {webglUnavailable && !showFallbackGlobe && (
        <div className="map-fallback" role="region" aria-label="Офлайн-карта арктического бассейна (SVG-режим)">
          <svg viewBox={`0 0 ${fbW} ${fbH}`} preserveAspectRatio="xMidYMid slice" className="map-fallback-svg">
            <rect x="0" y="0" width={fbW} height={fbH} fill="var(--map-ocean)" />
            {fallbackPaths ? (
              <>
                {fallbackPaths.land.map((dPath, i) => (
                  <path
                    key={`land-${i}`}
                    d={dPath}
                    fill="var(--map-land)"
                    stroke="var(--map-coast)"
                    strokeWidth="1.2"
                  />
                ))}
                {fallbackPaths.riversCtx.map((dPath, i) => (
                  <path
                    key={`rctx-${i}`}
                    d={dPath}
                    fill="none"
                    stroke="var(--map-river-ctx)"
                    strokeWidth="1.2"
                    opacity="0.8"
                  />
                ))}
                {fallbackPaths.corridors.map(({ kind, d: dPath }, i) => {
                  const stroke =
                    kind === "smp"
                      ? "var(--map-smp)"
                      : kind === "winter_road"
                        ? "var(--map-winter)"
                        : "var(--map-avia)";
                  const dash = kind === "smp" ? "8 5" : kind === "winter_road" ? "6 4" : "5 5";
                  const flowTons =
                    kind === "winter_road"
                      ? flowMetrics.winterRoadTons
                      : kind === "aviation"
                        ? flowMetrics.aviationTons
                        : flowMetrics.riverTons;
                  const strokeW =
                    kind === "winter_road"
                      ? flowMetrics.winterWidth
                      : kind === "aviation"
                        ? flowMetrics.aviationWidth
                        : 2.2;
                  const isAnimated = mapLayer === "milp_flows" && (kind === "aviation" ? flowMetrics.aviationFlights > 0 || flowTons > 0.5 : flowTons > 0.5);
                  return (
                    <path
                      key={`cor-${i}`}
                      d={dPath}
                      fill="none"
                      stroke={stroke}
                      strokeWidth={strokeW}
                      strokeDasharray={dash}
                      opacity={corridorOpacity(kind)}
                      className={isAnimated ? "svg-flow-animated" : undefined}
                      data-flow-mode={kind === "winter_road" || kind === "aviation" ? kind : undefined}
                      data-flow-tons={kind === "winter_road" || kind === "aviation" ? String(Math.round(flowTons)) : undefined}
                      data-flow-width={String(strokeW)}
                    />
                  );
                })}
                {fallbackPaths.riversTarget.map(({ isActive, d: dPath }, i) => {
                  const activeStroke =
                    mapLayer === "disruption_risk"
                      ? "#d97706"
                      : mapMode === "plan"
                        ? "var(--map-rescued)"
                        : "var(--map-river-active)";
                  const riverW = isActive ? flowMetrics.riverWidth : 1.6;
                  return (
                    <g key={`rtgt-${i}`}>
                      {isActive && (
                        <path
                          d={dPath}
                          fill="none"
                          stroke={activeStroke}
                          strokeWidth={Math.max(7, riverW + 4.5)}
                          opacity={mapLayer === "sar_shoals" ? 0.14 : seasonFilter === "winter" ? 0.14 : 0.24}
                          strokeLinecap="round"
                        />
                      )}
                      <path
                        d={dPath}
                        fill="none"
                        stroke={isActive ? activeStroke : "var(--map-river-dim)"}
                        strokeWidth={riverW}
                        opacity={isActive ? (mapLayer === "sar_shoals" ? 0.65 : seasonFilter === "winter" ? 0.45 : 0.96) : 0.6}
                        strokeLinecap="round"
                        data-flow-mode={isActive ? "river" : undefined}
                        data-flow-tons={isActive ? String(Math.round(flowMetrics.riverTons)) : undefined}
                        data-flow-width={isActive ? String(riverW) : undefined}
                      />
                      {isActive && mapLayer === "milp_flows" && flowMetrics.lighterageTons > 0.5 && (
                        <path
                          d={dPath}
                          fill="none"
                          stroke="var(--status-warning-solid)"
                          strokeWidth={Math.max(2.2, flowMetrics.lighterageWidth)}
                          strokeDasharray="6 6"
                          opacity={seasonFilter === "winter" ? 0.2 : 0.92}
                          strokeLinecap="round"
                          className="svg-flow-animated svg-flow-fast"
                          data-flow-mode="lighterage"
                          data-flow-tons={String(Math.round(flowMetrics.lighterageTons))}
                          data-flow-width={String(flowMetrics.lighterageWidth)}
                        />
                      )}
                    </g>
                  );
                })}
                {isDynamicRegion &&
                  dynamicFallbackPaths.map(({ kind, d: dPath }, i) => {
                    if (kind === "river" && !hasSurveyedRiver) {
                      const activeStroke = mapMode === "plan" ? "var(--map-rescued)" : "var(--map-river-active)";
                      return (
                        <g key={`dyn-riv-${i}`}>
                          <path d={dPath} fill="none" stroke={activeStroke} strokeWidth={flowMetrics.riverWidth + 4} opacity="0.24" strokeLinecap="round" />
                          <path
                            d={dPath}
                            fill="none"
                            stroke={activeStroke}
                            strokeWidth={flowMetrics.riverWidth}
                            opacity="0.96"
                            strokeLinecap="round"
                            data-flow-mode="river"
                            data-flow-tons={String(Math.round(flowMetrics.riverTons))}
                          />
                          {mapLayer === "milp_flows" && flowMetrics.lighterageTons > 0.5 && (
                            <path
                              d={dPath}
                              fill="none"
                              stroke="var(--status-warning-solid)"
                              strokeWidth={Math.max(2.2, flowMetrics.lighterageWidth)}
                              strokeDasharray="6 6"
                              opacity="0.92"
                              className="svg-flow-animated svg-flow-fast"
                              data-flow-mode="lighterage"
                              data-flow-tons={String(Math.round(flowMetrics.lighterageTons))}
                            />
                          )}
                        </g>
                      );
                    }
                    if (kind === "winter_road" || kind === "aviation" || kind === "smp") {
                      const stroke =
                        kind === "smp"
                          ? "var(--map-smp)"
                          : kind === "winter_road"
                            ? "var(--map-winter)"
                            : "var(--map-avia)";
                      const dash = kind === "smp" ? "8 5" : kind === "winter_road" ? "6 4" : "5 5";
                      const strokeW =
                        kind === "winter_road"
                          ? flowMetrics.winterWidth
                          : kind === "aviation"
                            ? flowMetrics.aviationWidth
                            : 2.2;
                      return (
                        <path
                          key={`dyn-cor-${i}`}
                          d={dPath}
                          fill="none"
                          stroke={stroke}
                          strokeWidth={strokeW}
                          strokeDasharray={dash}
                          opacity={corridorOpacity(kind)}
                          className={mapLayer === "milp_flows" ? "svg-flow-animated" : undefined}
                        />
                      );
                    }
                    return null;
                  })}
              </>
            ) : (
              <>
                <rect x="0" y="0" width={fbW} height={fbH} fill="var(--map-land)" />
                <path d="M 120 520 Q 340 380, 480 280 T 780 120" fill="none" stroke="var(--map-river-active)" strokeWidth={flowMetrics.riverWidth} />
                <path d="M 140 500 L 720 320" fill="none" stroke="var(--map-winter)" strokeWidth={flowMetrics.winterWidth} strokeDasharray="5 4" />
                <path d="M 160 490 L 640 190" fill="none" stroke="var(--map-avia)" strokeWidth={flowMetrics.aviationWidth} strokeDasharray="3 4" />
              </>
            )}

            {/* SVG Fallback: Sentinel-1 SAR Shoals Polygons (layer: sar_shoals) */}
            {mapLayer === "sar_shoals" &&
              sarFallbackPaths.map(({ feat, d: dPath }, idx) => {
                const p = feat.properties;
                return (
                  <path
                    key={`sar-poly-${p.id ?? idx}`}
                    d={dPath}
                    fill="var(--status-sar-solid)"
                    fillOpacity="0.42"
                    stroke="var(--map-sar)"
                    strokeWidth="2.2"
                    className="sar-shoal-svg-poly"
                    data-testid="sar-shoal-polygon"
                    data-sar-shoal={p.id ?? String(idx)}
                    data-sar-provenance={p.provenance ?? "FACT_SENTINEL1_SAR"}
                    onMouseEnter={() => setHoveredSar(normalizeSarProps(p))}
                    onMouseLeave={() => setHoveredSar(null)}
                    onClick={() => setHoveredSar(normalizeSarProps(p))}
                  />
                );
              })}

            {forecast?.nodes.map((n) => {
              const [cx, cy] = projectMercator(n.lon, n.lat, fbCam.center, fbZoom, fbW, fbH);
              const baseDepth = n.timeline[seasonIndex]?.depth_cm ?? n.forecast_min_depth_cm;
              const dNow = Math.max(0, Math.round(baseDepth + depthShiftLive));
              const liveRisk =
                dNow < n.lighterage_draft_cm
                  ? "CRITICAL"
                  : dNow < n.required_loaded_draft_cm
                    ? "HIGH"
                    : "LOW";
              const dotColor =
                liveRisk === "CRITICAL"
                  ? "var(--status-danger-solid)"
                  : liveRisk === "HIGH"
                    ? "var(--status-warning-solid)"
                    : "var(--status-success-solid)";
              const textColor =
                liveRisk === "CRITICAL"
                  ? "var(--status-danger)"
                  : liveRisk === "HIGH"
                    ? "var(--status-warning)"
                    : "var(--status-success)";
              const isSelected = selectedNodeId === n.node_id;
              const shortName = cleanNodeShort(n.node_name);
              const probPct = Math.round(n.disruption_probability * 100);
              const labelMetric = mapLayer === "disruption_risk" ? `P=${probPct}%` : `${dNow} см`;
              const pillW = Math.max(114, Math.round(shortName.length * 6.4 + labelMetric.length * 7.2 + 34));
              const highProb = n.disruption_probability >= 0.45;
              const haloR = Math.round(16 + n.disruption_probability * 30);
              return (
                <g key={n.node_id} style={{ cursor: "pointer" }} onClick={() => onSelectNode(n)}>
                  {mapLayer === "disruption_risk" && (
                    <circle
                      cx={cx}
                      cy={cy}
                      r={haloR}
                      fill={n.disruption_probability >= 0.7 ? "#e9033a" : highProb ? "#f59e0b" : "#30aa6e"}
                      fillOpacity={highProb ? 0.28 : 0.12}
                      stroke={n.disruption_probability >= 0.7 ? "#e9033a" : highProb ? "#d97706" : "#248a57"}
                      strokeWidth={highProb ? 2 : 1}
                      data-risk-node={n.node_id}
                      data-disruption-prob={String(n.disruption_probability)}
                    />
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isSelected ? 9 : 7}
                    fill={dotColor}
                    stroke="#ffffff"
                    strokeWidth="2.2"
                  />
                  <rect
                    x={cx + 12}
                    y={cy - 13}
                    width={pillW}
                    height="24"
                    rx="6"
                    fill="var(--surface-raised)"
                    stroke={isSelected ? "var(--accent-primary)" : "var(--border-strong)"}
                    strokeWidth={isSelected ? 1.8 : 1}
                  />
                  <text
                    x={cx + 20}
                    y={cy + 3}
                    fill="var(--text-primary)"
                    fontSize="11.5"
                    fontWeight="600"
                    fontFamily="var(--font-sans)"
                  >
                    {cleanNodeShort(n.node_name)}{" "}
                    <tspan fill={textColor} fontFamily="var(--font-mono)">
                      {labelMetric}
                    </tspan>
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      )}

      {/* Left overlay stack below top-left island: zero overlap across live override, SAR card & hover chip */}
      <div ref={hudLeftStackRef} className="hud-left-stack">
        {flowMetrics.isLiveOverride && (
          <div className="map-live-override-chip floatingSurface" data-testid="map-live-override-chip" role="status">
            <span className="map-live-dot" />
            <span className="map-live-label">{flowMetrics.labelRu}</span>
            {onResetFlowOverride && (
              <button
                type="button"
                className="map-live-reset-btn"
                data-testid="map-reset-baseline-btn"
                onClick={onResetFlowOverride}
                title="Вернуть карту к базовому плану 411-ФЗ"
              >
                <X size={11} /> К базе
              </button>
            )}
          </div>
        )}

        {/* Sentinel-1 SAR Shoal Interactive Metadata Tooltip Card */}
        {mapLayer === "sar_shoals" && (hoveredSar || (sarShoals && sarShoals.features.length > 0)) && (
          <div
            className="map-sar-card"
            data-testid="map-sar-tooltip"
            role="status"
            aria-live="polite"
          >
            {hoveredSar ? (
              <>
                <div className="map-sar-head">
                  <strong>{hoveredSar.name}</strong>
                </div>
                <div className="map-sar-meta mono">
                  <span>Снимок {hoveredSar.orbitDate}</span>
                </div>
                <div className="map-sar-grid mono">
                  <span>Площадь: <strong>{fmtSarArea(hoveredSar.areaKm2)}</strong></span>
                  <span><strong>{fmtSarSignal(hoveredSar)}</strong></span>
                  <span>
                    Облачность: <strong>{hoveredSar.cloudPct !== null ? `${Math.round(hoveredSar.cloudPct)}%` : "—"}</strong>
                  </span>
                </div>
                {hoveredSar.summary && <div className="map-sar-desc">{hoveredSar.summary}</div>}
              </>
            ) : (
              <div className="map-sar-summary-line">
                <Radio size={13} className="map-sar-icon" aria-hidden="true" />
                <span>
                  <strong>Отмели по радарным снимкам:</strong> {sarLoading ? "загрузка…" : `${sarCount} · наведите на отмель`}
                </span>
              </div>
            )}
          </div>
        )}

        {/* Subtle rAF-throttled corridor hover telemetry chip */}
        {hoverText && mapLayer !== "sar_shoals" && (
          <div className="map-hover-chip" role="status" aria-live="polite">
            {hoverText}
          </div>
        )}
      </div>

      {/* Top-right control stack: zoom (theme lives in the side menu, projection right below this stack) */}
      <div className="map-controls-tr hud-stack floatingSurface" role="toolbar" aria-label="Управление картой" aria-orientation="vertical">
        <button type="button" className="icon-btn" onClick={handleZoomIn} title="Приблизить" aria-label="Приблизить" data-testid="map-zoom-in">
          <Plus size={16} aria-hidden="true" />
        </button>
        <button type="button" className="icon-btn" onClick={handleZoomOut} title="Отдалить" aria-label="Отдалить" data-testid="map-zoom-out">
          <Minus size={16} aria-hidden="true" />
        </button>
      </div>

      {hoveredBeacon && projectionAttr === "globe" && (
        <div
          className="globe-beacon-card floatingSurface"
          style={{ transform: `translate3d(${Math.round(hoveredBeacon.x + 14)}px, ${Math.round(hoveredBeacon.y - 18)}px, 0)` }}
          aria-hidden="true"
        >
          <strong>{hoveredBeacon.name}</strong>
          <span>{hoveredBeacon.rid === currentRegion ? "Активный бассейн · клик — спуститься" : "Клик — перейти в бассейн"}</span>
        </div>
      )}

      {HAS_GLOBE_RASTER && !webglUnavailable && (
        <div className="map-credits">
          {basemap === "hybrid" ? `${MAP_CREDITS_SATELLITE} · ` : ""}
          {MAP_CREDITS_RIVERS}
        </div>
      )}
    </div>
  );
}

const ORTHO_W = 960;
const ORTHO_H = 640;
const ORTHO_CENTER: [number, number] = [118, 72];

interface OrthoGlobeProps {
  fallbackGeo: FallbackGeoData | null;
  regions: RegionItem[];
  currentRegion: string;
  onPickRegion: (rid: string) => void;
}

/** No-WebGL globe: orthographic SVG hemisphere of the Arctic with 60/70/80°N grid and basin beacons. */
function OrthoGlobeFallback({ fallbackGeo, regions, currentRegion, onPickRegion }: OrthoGlobeProps) {
  const r = 290;
  const cx = ORTHO_W / 2;
  const cy = ORTHO_H / 2 + 20;
  const graticule = useMemo(() => {
    const paths: string[] = [];
    for (const lat of [60, 70, 80]) {
      const coords: number[][] = [];
      for (let lon = -180; lon <= 180; lon += 3) coords.push([lon, lat]);
      paths.push(orthoPath(coords, ORTHO_CENTER, r, cx, cy));
    }
    for (let lon = -180; lon < 180; lon += 30) {
      const coords: number[][] = [];
      for (let lat = 40; lat <= 90; lat += 2) coords.push([lon, lat]);
      paths.push(orthoPath(coords, ORTHO_CENTER, r, cx, cy));
    }
    return paths;
  }, [cx, cy]);
  const land = useMemo(() => {
    if (!fallbackGeo) return [] as string[];
    return fallbackGeo.land.flatMap((f) => {
      const g = f.geometry;
      if (!g) return [];
      const polys =
        g.type === "Polygon" ? [g.coordinates as number[][][]] : g.type === "MultiPolygon" ? (g.coordinates as number[][][][]) : [];
      return polys.map((poly) => orthoPath(poly[0] ?? [], ORTHO_CENTER, r, cx, cy, true));
    });
  }, [fallbackGeo, cx, cy]);
  const beacons = regions
    .map((reg) => {
      const ll = BASIN_BEACON_COORDS[reg.region_id] ?? [reg.center.lon, reg.center.lat];
      const pt = projectOrthographic(ll[0], ll[1], ORTHO_CENTER, r, cx, cy);
      return pt ? { reg, pt } : null;
    })
    .filter((b): b is { reg: RegionItem; pt: [number, number] } => b !== null);
  const hub = projectOrthographic(132, 72.5, ORTHO_CENTER, r, cx, cy);

  return (
    <div className="map-fallback map-fallback-globe" role="region" aria-label="Глобус Арктики (SVG-режим)">
      <svg viewBox={`0 0 ${ORTHO_W} ${ORTHO_H}`} preserveAspectRatio="xMidYMid meet" className="map-fallback-svg">
        <circle cx={cx} cy={cy} r={r + 6} className="ortho-limb" />
        <circle cx={cx} cy={cy} r={r} className="ortho-ocean" />
        {land.map((d, i) => (
          <path key={`ol-${i}`} d={d} className="ortho-land" />
        ))}
        {graticule.map((d, i) => (
          <path key={`og-${i}`} d={d} className="ortho-grid" />
        ))}
        {hub &&
          beacons.map(({ reg, pt }, i) => {
            const mx = (hub[0] + pt[0]) / 2;
            const my = Math.min(hub[1], pt[1]) - 46;
            return (
              <path
                key={`arc-${reg.region_id}`}
                d={`M${hub[0].toFixed(1)},${hub[1].toFixed(1)} Q${mx.toFixed(1)},${my.toFixed(1)} ${pt[0].toFixed(1)},${pt[1].toFixed(1)}`}
                pathLength={1}
                className="ortho-arc"
                style={{ animationDelay: `${(-goldenPhase(i) * 2.4).toFixed(2)}s` }}
              />
            );
          })}
        {beacons.map(({ reg, pt }) => {
          const active = reg.region_id === currentRegion;
          const label = reg.short_name.split("(")[0].trim();
          return (
            <g
              key={reg.region_id}
              className={`ortho-beacon ${active ? "active" : ""}`}
              role="button"
              tabIndex={0}
              aria-label={`Перейти в бассейн: ${label}`}
              data-globe-beacon={reg.region_id}
              onClick={() => onPickRegion(reg.region_id)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onPickRegion(reg.region_id);
                }
              }}
            >
              <circle cx={pt[0]} cy={pt[1]} r={active ? 13 : 10} className="ortho-beacon-halo" />
              <circle cx={pt[0]} cy={pt[1]} r={active ? 5 : 4} className="ortho-beacon-core" />
              <text x={pt[0] + 16} y={pt[1] + 4} className="ortho-beacon-label">
                {label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
