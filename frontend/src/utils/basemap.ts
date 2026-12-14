/**
 * "Tactical hybrid" basemap (100% offline).
 *
 * - the globe raster stays underneath at every zoom, so nothing ever flashes to a blank canvas
 * - basin satellite tiles cross-fade in on top of it (z6..z8 basins, z9..z10 river corridors,
 *   z11..z12 ports and shoals), listed in a manifest so a missing tile is never requested
 * - the z6 basin level is also served at a 128 px tile size from map zoom ~3.6, so the medium
 *   distance (z4–z6) is drawn from downsampled Sentinel-2 instead of an overzoomed Blue Marble
 * - one paint table drives both the initial style and every runtime theme / mode switch
 */

import type maplibregl from "maplibre-gl";
import { decodeTileImage, fetchTile, prefetchTiles, transparentTile, type TileImage } from "./globe";

export type BasemapMode = "hybrid" | "scheme";

export const SAT_PROTOCOL = "offline-sat";
const SAT_ROOT = "/map/tiles/sat_basins";
/** Envelope of every bundled satellite tile; the manifest narrows requests further. */
const SAT_BOUNDS: [number, number, number, number] = [84.4, 55.0, 168.7, 76.5];

/** Data credits required by the imagery and centreline licences. */
export const MAP_CREDITS_SATELLITE = "Спутник: Sentinel-2 cloudless 2016 © EOX, CC BY 4.0 · NASA Blue Marble";
export const MAP_CREDITS_RIVERS = "Русла: © OpenStreetMap (ODbL)";

interface SatLevel {
  id: string;
  /** First / last tile zoom of the bundled pyramid this source reads. */
  minzoom: number;
  maxzoom: number;
  /** Map zoom where the layer starts to fade in and where it is fully opaque. */
  fadeFrom: number;
  fadeTo: number;
  /** 128 px tiles are picked up two zoom levels earlier and drawn downsampled (crisp). */
  tileSize: 128 | 256;
}

// MapLibre uses 512 CSS pixels per world tile. A 128 px source selects z+2
// (two source pixels per CSS pixel), without changing the 256 px WebP files.
const retina = typeof window !== "undefined" && window.innerWidth <= 640 && window.devicePixelRatio >= 2;
const detailSize = retina ? 128 : 256;
const SAT_PYRAMID: SatLevel[] = [
  // Fade Sentinel-2 in smoothly only once entering basin zoom (z4.0+) so rectangular tile bounds are never visible on the globe
  // Keep z6 underneath the sparse z7/8 coverage, including during rapid zooms.
  { id: "sat-basin-far", minzoom: 6, maxzoom: 6, fadeFrom: 3.6, fadeTo: 4.7, tileSize: 128 },
  { id: "sat-basin", minzoom: 7, maxzoom: 8, fadeFrom: retina ? 4.5 : 5.5, fadeTo: retina ? 5 : 6, tileSize: detailSize },
  { id: "sat-corridor", minzoom: 9, maxzoom: 10, fadeFrom: retina ? 6.5 : 7.5, fadeTo: retina ? 7 : 8, tileSize: detailSize },
  { id: "sat-ports", minzoom: 11, maxzoom: 12, fadeFrom: retina ? 8.5 : 9.5, fadeTo: retina ? 9 : 10, tileSize: detailSize },
];

type TileRanges = Record<string, Record<string, [number, number][]>>;
let manifest: Promise<TileRanges> | null = null;

function loadManifest(): Promise<TileRanges> {
  manifest ??= fetch(`${SAT_ROOT}/manifest.json`)
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
    .then((j: { levels?: TileRanges }) => j.levels ?? {})
    .catch(() => {
      manifest = null;
      return {};
    });
  return manifest;
}

/**
 * Protocol handler for `offline-sat://map/tiles/sat_basins/{z}/{x}/{y}.webp`.
 * Anything outside the bundled coverage resolves to a transparent tile without a request,
 * letting the coarser satellite level or the globe raster show through.
 */
export async function loadBasinTile(params: { url: string }): Promise<{ data: TileImage }> {
  const path = params.url.replace(`${SAT_PROTOCOL}://`, "/");
  const match = /\/(\d+)\/(\d+)\/(\d+)\.webp$/.exec(path);
  if (!match) return { data: await decodeTileImage(transparentTile()) };
  const [, z, x, y] = match;
  const levels = await loadManifest();
  const row = Number(y);
  const covered = levels[z]?.[x]?.some(([from, to]) => row >= from && row <= to);
  return covered ? fetchTile(path) : { data: await decodeTileImage(transparentTile()) };
}

export function satelliteSources(): Record<string, maplibregl.RasterSourceSpecification> {
  return Object.fromEntries(
    SAT_PYRAMID.map(({ id, minzoom, maxzoom, tileSize }) => [
      id,
      {
        type: "raster",
        tiles: [`${SAT_PROTOCOL}:/${SAT_ROOT}/{z}/{x}/{y}.webp`],
        tileSize,
        minzoom,
        maxzoom,
        bounds: SAT_BOUNDS,
      } satisfies maplibregl.RasterSourceSpecification,
    ])
  );
}

export function satelliteLayers(fadeMs: number): maplibregl.RasterLayerSpecification[] {
  return SAT_PYRAMID.map(({ id, fadeFrom }) => ({
    id: `${id}-raster`,
    type: "raster",
    source: id,
    minzoom: fadeFrom,
    paint: { "raster-fade-duration": fadeMs },
  }));
}

/** Colours read from the CSS tokens of the active theme. */
export interface MapColors {
  ocean: string;
  land: string;
  coast: string;
  border: string;
  riverCtx: string;
  riverActive: string;
  riverGlow: string;
  riverDim: string;
  riverBed: string;
  riverAttention: string;
  riverCritical: string;
  riverOk: string;
  riverWarn: string;
  riverUnknown: string;
  smp: string;
  winter: string;
  avia: string;
  rescued: string;
  lighterage: string;
  sarFill: string;
  sarOutline: string;
  beacon: string;
  sky: string;
  horizon: string;
  accent: string;
  casing: string;
  satGround: string;
  label: string;
  labelHalo: string;
}

export function readMapColors(): MapColors {
  const cs = getComputedStyle(document.documentElement);
  const g = (v: string, fb: string) => cs.getPropertyValue(v).trim() || fb;
  return {
    ocean: g("--map-ocean", "#dcebf7"),
    land: g("--map-land", "#f7f8fa"),
    coast: g("--map-coast", "#b8cfe2"),
    border: g("--map-border", "#dfe4ea"),
    riverCtx: g("--map-river-ctx", "#96c2e8"),
    riverActive: g("--map-river-active", "#017bfe"),
    riverGlow: g("--map-river-glow", "#4da3fe"),
    riverDim: g("--map-river-dim", "#a7b5bd"),
    riverBed: g("--map-river-ctx", "#9cc3d6"),
    riverAttention: g("--map-river-attention", "#d9870f"),
    riverCritical: g("--map-river-critical", "#a52d25"),
    riverOk: g("--map-river-ok", "#16a34a"),
    riverWarn: g("--map-river-warn", "#eab308"),
    riverUnknown: g("--map-river-unknown", "#71717a"),
    smp: g("--map-smp", "#0284c7"),
    winter: g("--map-winter", "#1d4ed8"),
    avia: g("--map-avia", "#e9033a"),
    rescued: g("--map-rescued", "#30aa6e"),
    lighterage: g("--status-warning-solid", "#f59e0b"),
    sarFill: g("--status-sar-solid", "#ea580c"),
    sarOutline: g("--map-sar", "#ea580c"),
    beacon: g("--globe-beacon", "#0284c7"),
    sky: g("--globe-sky", "#dcebf8"),
    horizon: g("--globe-horizon", "#eef6fc"),
    accent: g("--accent-primary", "#0056b3"),
    casing: g("--map-hybrid-casing", "#04111d"),
    satGround: g("--map-hybrid-ground", "#25332f"),
    label: g("--text-primary", "#0f172a"),
    labelHalo: g("--surface-raised", "#ffffff"),
  };
}

/** Over imagery the data layers switch to the bright satellite palette in both themes. */
export function mapColorsFor(mode: BasemapMode): MapColors {
  const base = readMapColors();
  if (mode !== "hybrid") return base;
  const cs = getComputedStyle(document.documentElement);
  const g = (v: string, fb: string) => cs.getPropertyValue(v).trim() || fb;
  return {
    ...base,
    riverActive: g("--map-hybrid-river", "#0099e6"),
    riverGlow: g("--map-hybrid-river", "#0099e6"),
    riverDim: g("--map-hybrid-river-dim", "#9fb4bf"),
    riverBed: g("--map-hybrid-river-bed", "#7fcff2"),
    rescued: g("--map-hybrid-rescued", "#4ee3a0"),
    smp: g("--map-hybrid-smp", "#8fdcff"),
    winter: g("--map-hybrid-winter", "#b4ccff"),
    avia: g("--map-hybrid-avia", "#ff8da1"),
    lighterage: g("--map-hybrid-lighterage", "#ffc53d"),
    label: g("--map-hybrid-label", "#f8fafc"),
    labelHalo: base.casing,
  };
}

const byZoom = (...stops: unknown[]) => ["interpolate", ["linear"], ["zoom"], ...stops];

/** Globe raster: dissolves into the vector map in "scheme", stays as the satellite floor in "hybrid". */
function globeRasterPaint(mode: BasemapMode, dark: boolean): Record<string, unknown> {
  if (mode === "scheme") {
    return {
      "raster-opacity": dark ? byZoom(1.5, 0.95, 3.8, 0.45, 5.0, 0.0) : byZoom(1.5, 0.9, 3.8, 0.32, 5.0, 0.0),
      "raster-brightness-min": dark ? 0.0 : 0.12,
      "raster-brightness-max": dark ? 0.78 : 0.98,
      "raster-saturation": dark ? -0.18 : -0.3,
      "raster-contrast": dark ? 0.14 : 0.0,
    };
  }
  return {
    "raster-opacity": 1,
    "raster-brightness-min": dark ? 0.04 : 0.07,
    "raster-brightness-max": dark ? 0.94 : 1.0,
    "raster-saturation": 0.04,
    "raster-contrast": 0.05,
    "raster-resampling": "linear",
  };
}

/**
 * One calm tactical surface: slightly desaturated, a touch of contrast so channels and sandbars
 * read, and linear resampling so overzoomed pixels blend instead of turning into blocks.
 */
function satellitePaint(dark: boolean): Record<string, unknown> {
  return {
    "raster-saturation": 0.04,
    "raster-contrast": 0.14,
    "raster-brightness-min": 0.0,
    "raster-brightness-max": dark ? 0.84 : 0.88,
    "raster-resampling": "linear",
  };
}

export interface PaintRule {
  layer: string;
  kind: "paint" | "layout";
  prop: string;
  value: unknown;
}

/** Every basemap-dependent style value for the given mode and theme. */
export function basemapRules(mode: BasemapMode, dark: boolean, hasGlobeRaster: boolean): PaintRule[] {
  const c = mapColorsFor(mode);
  const hybrid = mode === "hybrid";
  const rules: PaintRule[] = [];
  const paint = (layer: string, values: Record<string, unknown>) => {
    for (const [prop, value] of Object.entries(values)) rules.push({ layer, kind: "paint", prop, value });
  };

  paint("ocean-bg", {
    "background-color": hybrid ? byZoom(3.2, "#07182c", 4.6, c.satGround) : c.ocean,
  });
  paint("bluemarble-raster", globeRasterPaint(mode, dark));
  paint("bluemarble-arctic-raster", globeRasterPaint(mode, dark));
  for (const { id, fadeFrom, fadeTo } of SAT_PYRAMID) {
    const layer = `${id}-raster`;
    rules.push({ layer, kind: "layout", prop: "visibility", value: hybrid ? "visible" : "none" });
    paint(layer, { ...satellitePaint(dark), "raster-opacity": byZoom(fadeFrom, 0, fadeTo, 1) });
  }
  paint("arctic-land-fill", {
    "fill-color": c.land,
    // Land fades in while the globe raster dissolves (z2.6 → z4.4); imagery replaces it in hybrid
    "fill-opacity": hybrid ? 0 : hasGlobeRaster ? byZoom(2.6, 0.0, 4.4, 0.98) : 0.98,
  });
  // The generalised coastline and context rivers would contradict real imagery up close
  paint("arctic-coastline", {
    "line-color": hybrid ? c.label : c.coast,
    "line-opacity": hybrid ? byZoom(1.5, 0.28, 2.5, 0.12, 3.1, 0) : 1,
  });
  paint("arctic-admin-borders", {
    "line-color": hybrid ? c.label : c.border,
    "line-opacity": hybrid ? byZoom(3.6, 0.3, 7, 0.14) : 0.85,
  });
  paint("rivers-context-line", {
    "line-color": hybrid ? c.riverDim : c.riverCtx,
    "line-opacity": hybrid ? byZoom(3.5, 0.55, 5.4, 0.3, 6.4, 0) : 0.82,
  });
  paint("globe-graticule", { "line-color": hybrid ? c.label : c.coast });
  paint("corridor-smp", { "line-color": c.smp });
  paint("corridor-winter_road", { "line-color": c.winter });
  paint("corridor-aviation", { "line-color": c.avia });
  paint("dynamic-corridor-smp", { "line-color": c.smp });
  paint("dynamic-corridor-winter", { "line-color": c.winter });
  paint("dynamic-corridor-aviation", { "line-color": c.avia });
  paint("rivers-target-casing", { "line-color": c.riverBed });
  paint("river-status-line", {
    "line-color": [
      "match",
      ["get", "status"],
      "critical",
      c.riverCritical,
      "ok",
      c.riverOk,
      "warn",
      c.riverWarn,
      "unknown",
      c.riverUnknown,
      c.riverAttention,
    ],
  });
  paint("dynamic-river-casing", { "line-color": c.casing, "line-opacity": hybrid ? 0.55 : 0 });
  paint("sar-shoals-casing", { "line-color": c.casing, "line-opacity": hybrid ? 0.75 : 0 });
  paint("sar-shoals-fill", { "fill-color": c.sarFill, "fill-opacity": hybrid ? 0.3 : 0.4 });
  paint("sar-shoals-outline", { "line-color": c.sarOutline });
  for (const layer of ["place-port-labels", "place-shoal-labels", "place-river-labels"]) {
    paint(layer, { "text-color": c.label, "text-halo-color": c.labelHalo });
  }
  paint("place-port-dots", { "circle-color": c.label, "circle-stroke-color": c.labelHalo });
  return rules;
}

/** Writes the rules into a style object before the map is created (no first-frame flash). */
export function patchStyle(style: maplibregl.StyleSpecification, rules: PaintRule[]): maplibregl.StyleSpecification {
  for (const rule of rules) {
    const layer = style.layers.find((l) => l.id === rule.layer) as unknown as
      | Record<string, Record<string, unknown> | undefined>
      | undefined;
    if (layer) layer[rule.kind] = { ...layer[rule.kind], [rule.prop]: rule.value };
  }
  return style;
}

export function applyRules(map: maplibregl.Map, rules: PaintRule[]): void {
  for (const rule of rules) {
    if (!map.getLayer(rule.layer)) continue;
    if (rule.kind === "layout") map.setLayoutProperty(rule.layer, rule.prop, rule.value);
    else map.setPaintProperty(rule.layer, rule.prop, rule.value);
  }
}

let preloadedBasins = false;

/** Pre-warms z6 and z7 Sentinel-2 tiles into the in-memory LRU during idle time. */
export function preloadBasinTiles(): void {
  if (preloadedBasins) return;
  preloadedBasins = true;
  void loadManifest().then((levels) => {
    const paths: string[] = [];
    for (const z of ["6", "7", "8"]) {
      const cols = levels[z];
      if (!cols) continue;
      for (const [x, ranges] of Object.entries(cols)) {
        for (const [from, to] of ranges) {
          for (let y = from; y <= to; y++) {
            paths.push(`${SAT_ROOT}/${z}/${x}/${y}.webp`);
          }
        }
      }
    }
    prefetchTiles(paths, 10);
  });
}
