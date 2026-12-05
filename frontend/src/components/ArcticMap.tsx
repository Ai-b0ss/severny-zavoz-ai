import { useEffect, useMemo, useRef, useState } from "react";
import maplibregl, { type StyleSpecification } from "maplibre-gl";
import {
  ChevronDown,
  ChevronUp,
  Compass,
  Layers,
  Minus,
  Moon,
  Navigation,
  PanelRightClose,
  PanelRightOpen,
  Plus,
  PlusCircle,
  RotateCcw,
  Sun,
} from "lucide-react";
import {
  api,
  cleanNodeShort,
  formatPeriodShort,
  type ForecastNode,
  type RegionForecast,
  type RegionItem,
  RISK_LABEL_RU,
  type SeasonFilter,
} from "../api/client";

export type MapCompareMode = "fact" | "plan" | "diff";

interface CameraSpec {
  center: [number, number];
  zoom: number;
  pitch: number;
  bearing: number;
  bounds?: [[number, number], [number, number]];
}

const REGION_CAMERAS: Record<string, CameraSpec> = {
  yakutia_2026: { center: [141.0, 69.75], zoom: 4.15, pitch: 22, bearing: -4 },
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
  onMapModeChange: (m: MapCompareMode) => void;
  seasonFilter: SeasonFilter;
  onSeasonFilterChange: (s: SeasonFilter) => void;
  seasonIndex: number;
  onSeasonIndexChange: (idx: number) => void;
  theme: "light" | "dark";
  onToggleTheme: (e: React.MouseEvent<HTMLButtonElement>) => void;
  dockOpen: boolean;
  onToggleDock: () => void;
  allowLighterage: boolean;
  allowWinterRoad: boolean;
  onOpenDropIn: () => void;
}

function readMapColors() {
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
    riverDim: g("--map-river-dim", "#9ab3c8"),
    smp: g("--map-smp", "#0284c7"),
    winter: g("--map-winter", "#8f52cc"),
    avia: g("--map-avia", "#e9033a"),
    rescued: g("--map-rescued", "#30aa6e"),
  };
}

function buildStyleFromTokens(): StyleSpecification {
  const c = readMapColors();
  return {
    version: 8,
    name: "Arctic Basin Offline",
    sources: {
      "arctic-land": { type: "geojson", data: "/map/arctic_land.geojson" },
      "arctic-admin1": { type: "geojson", data: "/map/arctic_admin1.geojson" },
      "rivers-context": { type: "geojson", data: "/map/rivers_context.geojson" },
      "rivers-target": { type: "geojson", data: "/map/rivers_target.geojson", lineMetrics: true },
      corridors: { type: "geojson", data: "/map/corridors.geojson", lineMetrics: true },
      "dynamic-region-geo": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
    },
    layers: [
      { id: "ocean-bg", type: "background", paint: { "background-color": c.ocean } },
      { id: "arctic-land-fill", type: "fill", source: "arctic-land", paint: { "fill-color": c.land, "fill-opacity": 0.98 } },
      { id: "arctic-coastline", type: "line", source: "arctic-land", paint: { "line-color": c.coast, "line-width": 1.15 } },
      {
        id: "arctic-admin-borders",
        type: "line",
        source: "arctic-admin1",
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
        paint: { "line-color": c.smp, "line-width": 2.2, "line-dasharray": [6, 4], "line-opacity": 0.8 },
      },
      {
        id: "corridor-winter_road",
        type: "line",
        source: "corridors",
        filter: ["==", ["get", "kind"], "winter_road"],
        paint: { "line-color": c.winter, "line-width": 2.2, "line-dasharray": [3, 3], "line-opacity": 0.85 },
      },
      {
        id: "corridor-aviation",
        type: "line",
        source: "corridors",
        filter: ["==", ["get", "kind"], "aviation"],
        paint: { "line-color": c.avia, "line-width": 2.2, "line-dasharray": [2, 4], "line-opacity": 0.85 },
      },
      {
        id: "rivers-target-glow",
        type: "line",
        source: "rivers-target",
        paint: { "line-color": c.riverGlow, "line-width": 9, "line-blur": 5, "line-opacity": 0.34 },
      },
      {
        id: "rivers-target-core",
        type: "line",
        source: "rivers-target",
        paint: { "line-color": c.riverActive, "line-width": 3.5, "line-opacity": 0.96 },
      },
      {
        id: "dynamic-corridor-winter",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "winter_road"],
        paint: { "line-color": c.winter, "line-width": 2.4, "line-dasharray": [3, 3], "line-opacity": 0.88 },
      },
      {
        id: "dynamic-corridor-aviation",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "aviation"],
        paint: { "line-color": c.avia, "line-width": 2.2, "line-dasharray": [2, 4], "line-opacity": 0.82 },
      },
      {
        id: "dynamic-corridor-smp",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "smp"],
        paint: { "line-color": c.smp, "line-width": 2.4, "line-dasharray": [6, 4], "line-opacity": 0.85 },
      },
      {
        id: "dynamic-river-glow",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "river"],
        paint: { "line-color": c.riverGlow, "line-width": 9, "line-blur": 5, "line-opacity": 0.42 },
      },
      {
        id: "dynamic-river-core",
        type: "line",
        source: "dynamic-region-geo",
        filter: ["==", ["get", "kind"], "river"],
        paint: { "line-color": c.rescued, "line-width": 3.8, "line-opacity": 0.96 },
      },
    ],
  };
}

export function ArcticMap({
  regions,
  currentRegion,
  onSelectRegion,
  forecast,
  selectedNodeId,
  onSelectNode,
  mapMode,
  onMapModeChange,
  seasonFilter,
  onSeasonFilterChange,
  seasonIndex,
  onSeasonIndexChange,
  theme,
  onToggleTheme,
  dockOpen,
  onToggleDock,
  allowLighterage,
  allowWinterRoad,
  onOpenDropIn,
}: ArcticMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const loadedRef = useRef(false);
  const markersRef = useRef<maplibregl.Marker[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [webglUnavailable, setWebglUnavailable] = useState(false);
  const [fallbackGeo, setFallbackGeo] = useState<FallbackGeoData | null>(null);
  const [dynamicGeoFeatures, setDynamicGeoFeatures] = useState<FallbackGeoFeature[]>([]);
  const [fallbackZoomDelta, setFallbackZoomDelta] = useState(0);
  const [legendOpen, setLegendOpen] = useState(true);
  const [is3D, setIs3D] = useState(true);
  const [hoverText, setHoverText] = useState<string | null>(null);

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

  // Initialize MapLibre once (with proactive non-WebGL fallback + rAF hover telemetry)
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    if (!isWebGLSupported()) {
      setWebglUnavailable(true);
      return;
    }
    const cam = resolvedCamera;
    let map: maplibregl.Map | null = null;
    let hoverRaf = 0;
    let pendingPt: maplibregl.Point | null = null;
    let moving = false;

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
        style: buildStyleFromTokens(),
        center: cam.center,
        zoom: cam.zoom,
        pitch: prefersReducedMotion() ? 0 : cam.pitch,
        bearing: cam.bearing,
        attributionControl: false,
        minZoom: 2.8,
        maxZoom: 9.5,
      });
      mapRef.current = map;
      map.on("load", () => {
        loadedRef.current = true;
        setLoaded(true);
        syncTelemetry();
      });
      map.on("movestart", () => {
        moving = true;
        setHoverText(null);
      });
      map.on("moveend", () => {
        moving = false;
        syncTelemetry();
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
          const queryLayers = [
            "rivers-target-core",
            "dynamic-river-core",
            "corridor-smp",
            "corridor-winter_road",
            "corridor-aviation",
          ].filter((lid) => Boolean(map?.getLayer(lid)));
          if (!queryLayers.length) return;
          const feats = map.queryRenderedFeatures(
            [
              [pt.x - 5, pt.y - 5],
              [pt.x + 5, pt.y + 5],
            ],
            { layers: queryLayers }
          );
          if (!feats.length) {
            setHoverText(null);
            map.getCanvas().style.cursor = "";
            return;
          }
          map.getCanvas().style.cursor = "pointer";
          const props = (feats[0].properties ?? {}) as Record<string, unknown>;
          const kind = String(props.kind ?? "");
          const name = String(props.name ?? props.river ?? "");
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
      });
      map.on("webglcontextlost", () => {
        setWebglUnavailable(true);
      });
      map.on("error", (ev) => {
        const msg = String((ev as { error?: { message?: string } })?.error?.message ?? "").toLowerCase();
        if (!loadedRef.current && (msg.includes("webgl") || msg.includes("context"))) {
          setWebglUnavailable(true);
        }
      });
    } catch {
      setWebglUnavailable(true);
    }
    return () => {
      if (hoverRaf) cancelAnimationFrame(hoverRaf);
      markersRef.current.forEach((m) => m.remove());
      markersRef.current = [];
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

  // Re-apply CSS-token colors dynamically on Light <-> Dark theme switch
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const c = readMapColors();
    map.setPaintProperty("ocean-bg", "background-color", c.ocean);
    map.setPaintProperty("arctic-land-fill", "fill-color", c.land);
    map.setPaintProperty("arctic-coastline", "line-color", c.coast);
    map.setPaintProperty("arctic-admin-borders", "line-color", c.border);
    map.setPaintProperty("rivers-context-line", "line-color", c.riverCtx);
    map.setPaintProperty("corridor-smp", "line-color", c.smp);
    map.setPaintProperty("corridor-winter_road", "line-color", c.winter);
    map.setPaintProperty("corridor-aviation", "line-color", c.avia);
    map.setPaintProperty("rivers-target-glow", "line-color", mapMode === "plan" ? c.rescued : c.riverGlow);
    if (map.getLayer("dynamic-river-core")) {
      map.setPaintProperty("dynamic-river-core", "line-color", mapMode === "plan" ? c.rescued : c.riverActive);
      map.setPaintProperty("dynamic-river-glow", "line-color", mapMode === "plan" ? c.rescued : c.riverGlow);
      map.setPaintProperty("dynamic-corridor-winter", "line-color", c.winter);
      map.setPaintProperty("dynamic-corridor-aviation", "line-color", c.avia);
      map.setPaintProperty("dynamic-corridor-smp", "line-color", c.smp);
    }
  }, [theme, loaded, mapMode]);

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

  // Apply active region filters, compare mode styling, and reduced-motion-safe line reveal
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const c = readMapColors();

    const activeColor = mapMode === "plan" ? c.rescued : c.riverActive;
    map.setPaintProperty("rivers-target-core", "line-color", [
      "case",
      ["==", ["get", "region_id"], currentRegion],
      activeColor,
      c.riverDim,
    ]);
    map.setPaintProperty("rivers-target-core", "line-width", [
      "case",
      ["==", ["get", "region_id"], currentRegion],
      mapMode === "plan" ? 4.0 : 3.4,
      1.6,
    ]);
    map.setPaintProperty("rivers-target-glow", "line-opacity", [
      "case",
      ["==", ["get", "region_id"], currentRegion],
      mapMode === "plan" ? 0.5 : 0.34,
      0.06,
    ]);

    for (const kind of ["smp", "winter_road", "aviation"] as const) {
      const lid = `corridor-${kind}`;
      map.setFilter(lid, ["all", ["==", ["get", "kind"], kind], ["==", ["get", "region_id"], currentRegion]]);
    }

    if (seasonFilter === "navigation") {
      map.setPaintProperty("corridor-smp", "line-opacity", 0.92);
      map.setPaintProperty("corridor-aviation", "line-opacity", 0.14);
      map.setPaintProperty("corridor-aviation", "line-width", 1.2);
      map.setPaintProperty("corridor-winter_road", "line-opacity", 0.14);
      map.setPaintProperty("corridor-winter_road", "line-width", 1.2);
    } else if (seasonFilter === "dead_gap") {
      map.setPaintProperty("corridor-smp", "line-opacity", 0.2);
      map.setPaintProperty("corridor-aviation", "line-opacity", 0.95);
      map.setPaintProperty("corridor-aviation", "line-width", 2.8);
      map.setPaintProperty("corridor-winter_road", "line-opacity", 0.25);
      map.setPaintProperty("corridor-winter_road", "line-width", 1.4);
    } else if (seasonFilter === "winter") {
      map.setPaintProperty("corridor-smp", "line-opacity", 0.15);
      map.setPaintProperty("corridor-aviation", "line-opacity", 0.2);
      map.setPaintProperty("corridor-aviation", "line-width", 1.4);
      map.setPaintProperty("corridor-winter_road", "line-opacity", 0.96);
      map.setPaintProperty("corridor-winter_road", "line-width", 3.0);
    } else if (mapMode === "fact") {
      map.setPaintProperty("corridor-smp", "line-opacity", 0.8);
      map.setPaintProperty("corridor-aviation", "line-opacity", 0.95);
      map.setPaintProperty("corridor-aviation", "line-width", 2.8);
      map.setPaintProperty("corridor-winter_road", "line-opacity", 0.45);
    } else if (mapMode === "plan") {
      map.setPaintProperty("corridor-smp", "line-opacity", 0.8);
      map.setPaintProperty("corridor-aviation", "line-opacity", allowLighterage ? 0.2 : 0.7);
      map.setPaintProperty("corridor-aviation", "line-width", 1.4);
      map.setPaintProperty("corridor-winter_road", "line-opacity", allowWinterRoad ? 0.92 : 0.15);
      map.setPaintProperty("corridor-winter_road", "line-width", allowWinterRoad ? 2.8 : 1.2);
    } else {
      map.setPaintProperty("corridor-smp", "line-opacity", 0.8);
      map.setPaintProperty("corridor-aviation", "line-opacity", 0.65);
      map.setPaintProperty("corridor-aviation", "line-width", 2.0);
      map.setPaintProperty("corridor-winter_road", "line-opacity", 0.9);
      map.setPaintProperty("corridor-winter_road", "line-width", 2.6);
    }

    const targetRiverOpacity = seasonFilter === "winter" ? 0.35 : 0.97;
    if (prefersReducedMotion()) {
      if (map.getLayer("rivers-target-core")) {
        map.setPaintProperty("rivers-target-core", "line-opacity", targetRiverOpacity);
      }
      return;
    }

    let frame = 0;
    const start = performance.now();
    const animate = (now: number) => {
      const t = Math.min(1, (now - start) / 420);
      const eased = 1 - Math.pow(1 - t, 3);
      if (map.getLayer("rivers-target-core")) {
        map.setPaintProperty("rivers-target-core", "line-opacity", 0.25 + (targetRiverOpacity - 0.25) * eased);
      }
      if (t < 1) frame = requestAnimationFrame(animate);
    };
    frame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frame);
  }, [currentRegion, mapMode, seasonFilter, loaded, allowLighterage, allowWinterRoad]);

  // Fly / fitBounds to region whenever currentRegion or async dynamic camera updates
  const camKey = `${resolvedCamera.center[0].toFixed(3)},${resolvedCamera.center[1].toFixed(3)},${resolvedCamera.zoom.toFixed(2)},${resolvedCamera.bounds ? resolvedCamera.bounds.flat().map((v) => v.toFixed(2)).join(",") : "nobounds"}`;

  useEffect(() => {
    const cam = resolvedCamera;
    setTelemetry({
      zoom: cam.zoom.toFixed(2),
      center: `${cam.center[0].toFixed(2)},${cam.center[1].toFixed(2)}`,
    });
    const map = mapRef.current;
    if (!map || !loaded) return;
    const reduced = prefersReducedMotion();
    if (cam.bounds) {
      map.fitBounds(cam.bounds, {
        padding: { top: 82, bottom: 96, left: 64, right: 112 },
        maxZoom: 6.75,
        pitch: is3D ? cam.pitch : 0,
        bearing: cam.bearing,
        duration: reduced ? 0 : 750,
      });
    } else if (reduced) {
      map.jumpTo({
        center: cam.center,
        zoom: cam.zoom,
        pitch: is3D ? cam.pitch : 0,
        bearing: cam.bearing,
      });
    } else {
      map.flyTo({
        center: cam.center,
        zoom: cam.zoom,
        pitch: is3D ? cam.pitch : 0,
        bearing: cam.bearing,
        speed: 1.15,
        curve: 1.35,
        essential: true,
      });
    }
  }, [currentRegion, loaded, camKey]);

  // Resize MapLibre smoothly when dock width/state changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const t = setTimeout(() => map.resize(), 290);
    return () => clearTimeout(t);
  }, [dockOpen]);

  // Render markers with live seasonal scrubber depth
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded || !forecast) return;
    markersRef.current.forEach((m) => m.remove());
    markersRef.current = [];

    forecast.nodes.forEach((n) => {
      const liveDepth = n.timeline[seasonIndex]?.depth_cm ?? n.forecast_min_depth_cm;
      const liveRisk =
        liveDepth < n.lighterage_draft_cm
          ? "CRITICAL"
          : liveDepth < n.required_loaded_draft_cm
            ? "HIGH"
            : "LOW";

      const el = document.createElement("div");
      el.className = `shoal-marker ${selectedNodeId === n.node_id ? "selected" : ""}`;
      el.innerHTML = `
        <span class="shoal-dot ${escapeHtml(liveRisk)}"></span>
        <span class="shoal-pill">
          <span>${escapeHtml(cleanNodeShort(n.node_name))}</span>
          <span class="shoal-depth ${escapeHtml(liveRisk)}">${escapeHtml(liveDepth)} см</span>
        </span>
      `;

      const hydroLabel = n.hydropost_status.includes("SENTINEL")
        ? "Спутник Sentinel-2 / SAR (пост в архиве)"
        : "Гидропост AllRivers + GloFAS";

      const popup = new maplibregl.Popup({ offset: 18, closeOnClick: false }).setHTML(`
        <div style="min-width:225px">
          <div style="font-weight:700;font-size:13px;margin-bottom:4px">${escapeHtml(n.node_name)}</div>
          <div style="font-size:11px;opacity:0.78;margin-bottom:7px">${escapeHtml(hydroLabel)}</div>
          <div>Перекат: <strong>${escapeHtml(n.limiting_shoal)}</strong></div>
          <div>Глубина (${escapeHtml(periods[seasonIndex] ?? "прогноз")}): <strong style="font-family:var(--font-mono)">${escapeHtml(liveDepth)} см</strong></div>
          <div>Осадка в грузу: <strong style="font-family:var(--font-mono)">${escapeHtml(n.required_loaded_draft_cm)} см</strong> · Лихтеровка: <strong style="font-family:var(--font-mono)">${escapeHtml(n.lighterage_draft_cm)} см</strong></div>
          <div>Риск срыва: <strong>${escapeHtml(Math.round(n.disruption_probability * 100))}% (${escapeHtml(RISK_LABEL_RU[n.risk_level])})</strong></div>
        </div>
      `);

      const marker = new maplibregl.Marker({ element: el, anchor: "center" })
        .setLngLat([n.lon, n.lat])
        .setPopup(popup)
        .addTo(map);

      el.addEventListener("click", () => {
        onSelectNode(n);
        if (prefersReducedMotion()) {
          map.jumpTo({ center: [n.lon, n.lat], zoom: 6.1, pitch: is3D ? 30 : 0 });
        } else {
          map.flyTo({ center: [n.lon, n.lat], zoom: 6.1, pitch: is3D ? 30 : 0, speed: 1.2, essential: true });
        }
      });

      markersRef.current.push(marker);
    });
  }, [forecast, loaded, seasonIndex, selectedNodeId, periods, is3D]);

  const handleResetView = () => {
    if (webglUnavailable) {
      setFallbackZoomDelta(0);
      return;
    }
    const map = mapRef.current;
    if (!map) return;
    const cam = resolvedCamera;
    if (cam.bounds) {
      map.fitBounds(cam.bounds, {
        padding: { top: 82, bottom: 96, left: 64, right: 112 },
        maxZoom: 6.75,
        pitch: is3D ? cam.pitch : 0,
        bearing: cam.bearing,
        duration: prefersReducedMotion() ? 0 : 750,
      });
    } else if (prefersReducedMotion()) {
      map.jumpTo({ center: cam.center, zoom: cam.zoom, pitch: is3D ? cam.pitch : 0, bearing: cam.bearing });
    } else {
      map.flyTo({ center: cam.center, zoom: cam.zoom, pitch: is3D ? cam.pitch : 0, bearing: cam.bearing, speed: 1.15 });
    }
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

  const handleToggle3D = () => {
    const next = !is3D;
    setIs3D(next);
    mapRef.current?.easeTo({ pitch: next ? 24 : 0, duration: prefersReducedMotion() ? 0 : 350 });
  };

  const fbCam = resolvedCamera;
  const fbW = 960;
  const fbH = 640;
  const fbZoom = fbCam.zoom - 0.25 + fallbackZoomDelta;

  const zoomAttr = webglUnavailable ? fbZoom.toFixed(2) : telemetry.zoom;
  const centerAttr = webglUnavailable
    ? `${fbCam.center[0].toFixed(2)},${fbCam.center[1].toFixed(2)}`
    : telemetry.center;

  const corridorOpacity = (kind: string): number => {
    if (seasonFilter === "navigation") return kind === "smp" ? 0.92 : 0.16;
    if (seasonFilter === "dead_gap") return kind === "aviation" ? 0.95 : 0.2;
    if (seasonFilter === "winter") return kind === "winter_road" ? 0.96 : 0.18;
    if (mapMode === "fact") return kind === "aviation" ? 0.95 : kind === "smp" ? 0.8 : 0.45;
    if (mapMode === "plan") {
      if (kind === "aviation") return allowLighterage ? 0.22 : 0.7;
      if (kind === "winter_road") return allowWinterRoad ? 0.92 : 0.16;
      return 0.8;
    }
    return kind === "winter_road" ? 0.9 : 0.7;
  };

  return (
    <div
      className="map-stage"
      data-map-surface="true"
      data-region={currentRegion}
      data-mode={mapMode}
      data-zoom={zoomAttr}
      data-center={centerAttr}
    >
      <div ref={containerRef} className="map-canvas" />
      {webglUnavailable && (
        <div className="map-fallback" role="region" aria-label="Офлайн-карта арктического бассейна (SVG-режим)">
          <svg viewBox={`0 0 ${fbW} ${fbH}`} preserveAspectRatio="xMidYMid slice" className="map-fallback-svg">
            <rect x="0" y="0" width={fbW} height={fbH} fill="var(--map-ocean)" />
            {fallbackGeo ? (
              <>
                {fallbackGeo.land.map((feat, i) => (
                  <path
                    key={`land-${i}`}
                    d={featureToSvgPath(feat, fbCam.center, fbZoom, fbW, fbH)}
                    fill="var(--map-land)"
                    stroke="var(--map-coast)"
                    strokeWidth="1.2"
                  />
                ))}
                {fallbackGeo.riversCtx.map((feat, i) => (
                  <path
                    key={`rctx-${i}`}
                    d={featureToSvgPath(feat, fbCam.center, fbZoom, fbW, fbH)}
                    fill="none"
                    stroke="var(--map-river-ctx)"
                    strokeWidth="1.2"
                    opacity="0.8"
                  />
                ))}
                {fallbackGeo.corridors
                  .filter((feat) => feat.properties?.region_id === currentRegion)
                  .map((feat, i) => {
                    const kind = String(feat.properties?.kind ?? "");
                    const stroke =
                      kind === "smp"
                        ? "var(--map-smp)"
                        : kind === "winter_road"
                          ? "var(--map-winter)"
                          : "var(--map-avia)";
                    const dash = kind === "smp" ? "8 5" : kind === "winter_road" ? "4 4" : "3 5";
                    return (
                      <path
                        key={`cor-${i}`}
                        d={featureToSvgPath(feat, fbCam.center, fbZoom, fbW, fbH)}
                        fill="none"
                        stroke={stroke}
                        strokeWidth="2.4"
                        strokeDasharray={dash}
                        opacity={corridorOpacity(kind)}
                      />
                    );
                  })}
                {fallbackGeo.riversTarget.map((feat, i) => {
                  const isActive = feat.properties?.region_id === currentRegion;
                  const dPath = featureToSvgPath(feat, fbCam.center, fbZoom, fbW, fbH);
                  const activeStroke = mapMode === "plan" ? "var(--map-rescued)" : "var(--map-river-active)";
                  return (
                    <g key={`rtgt-${i}`}>
                      {isActive && (
                        <path
                          d={dPath}
                          fill="none"
                          stroke={activeStroke}
                          strokeWidth="8"
                          opacity={seasonFilter === "winter" ? 0.14 : 0.24}
                          strokeLinecap="round"
                        />
                      )}
                      <path
                        d={dPath}
                        fill="none"
                        stroke={isActive ? activeStroke : "var(--map-river-dim)"}
                        strokeWidth={isActive ? 3.4 : 1.6}
                        opacity={isActive ? (seasonFilter === "winter" ? 0.45 : 0.96) : 0.6}
                        strokeLinecap="round"
                      />
                    </g>
                  );
                })}
                {isDynamicRegion &&
                  dynamicGeoFeatures.map((feat, i) => {
                    const kind = String(feat.properties?.kind ?? "");
                    const dPath = featureToSvgPath(feat, fbCam.center, fbZoom, fbW, fbH);
                    if (!dPath) return null;
                    if (kind === "river") {
                      const activeStroke = mapMode === "plan" ? "var(--map-rescued)" : "var(--map-river-active)";
                      return (
                        <g key={`dyn-riv-${i}`}>
                          <path d={dPath} fill="none" stroke={activeStroke} strokeWidth="8" opacity="0.24" strokeLinecap="round" />
                          <path d={dPath} fill="none" stroke={activeStroke} strokeWidth="3.6" opacity="0.96" strokeLinecap="round" />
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
                      const dash = kind === "smp" ? "8 5" : kind === "winter_road" ? "4 4" : "3 5";
                      return (
                        <path
                          key={`dyn-cor-${i}`}
                          d={dPath}
                          fill="none"
                          stroke={stroke}
                          strokeWidth="2.4"
                          strokeDasharray={dash}
                          opacity={corridorOpacity(kind)}
                        />
                      );
                    }
                    return null;
                  })}
              </>
            ) : (
              <>
                <rect x="0" y="0" width={fbW} height={fbH} fill="var(--map-land)" />
                <path d="M 120 520 Q 340 380, 480 280 T 780 120" fill="none" stroke="var(--map-river-active)" strokeWidth="4" />
                <path d="M 140 500 L 720 320" fill="none" stroke="var(--map-winter)" strokeWidth="2.4" strokeDasharray="5 4" />
                <path d="M 160 490 L 640 190" fill="none" stroke="var(--map-avia)" strokeWidth="2.2" strokeDasharray="3 4" />
              </>
            )}

            {forecast?.nodes.map((n) => {
              const [cx, cy] = projectMercator(n.lon, n.lat, fbCam.center, fbZoom, fbW, fbH);
              const dNow = n.timeline[seasonIndex]?.depth_cm ?? n.forecast_min_depth_cm;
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
              const pillW = Math.max(108, Math.round(shortName.length * 6.4 + String(dNow).length * 7.5 + 42));
              return (
                <g key={n.node_id} style={{ cursor: "pointer" }} onClick={() => onSelectNode(n)}>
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
                      {dNow} см
                    </tspan>
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      )}

      {/* Top-left floating bar: Brand + Region switcher + Map Mode (Fact / Plan / Diff) */}
      <div className="map-topbar">
        <div className="glass-pill brand-chip">
          <span className="brand-mark">
            <Navigation size={15} strokeWidth={2.4} />
          </span>
          <div className="brand-text">
            <span className="brand-name">Северный завоз</span>
            <span className="brand-meta">411-ФЗ · Советчик диспетчера (Shadow Mode)</span>
          </div>
        </div>

        <div className="segmented segmented-glass" role="group" aria-label="Выбор региона">
          {regions.map((r) => (
            <button
              key={r.region_id}
              type="button"
              data-region={r.region_id}
              className={`seg-btn ${currentRegion === r.region_id ? "active-accent" : ""}`}
              onClick={() => onSelectRegion(r.region_id)}
              title={r.name}
            >
              {r.short_name.split("(")[0].trim()}
              {r.is_dynamic && <span className="dynamic-region-dot" title="Динамически загруженный бассейн" />}
            </button>
          ))}
          <button
            type="button"
            data-testid="open-dropin-region-btn"
            className="seg-btn seg-btn-dropin"
            onClick={onOpenDropIn}
            title="Загрузить 3-й регион (Колыма / свой JSON) без правки кода"
            aria-label="Загрузить 3-й регион (Колыма / JSON)"
          >
            <PlusCircle size={13} />
            <span>
              3-й регион<span className="dropin-btn-extra"> (Колыма / JSON)</span>
            </span>
          </button>
        </div>

        <div className="segmented segmented-glass" role="group" aria-label="Режим карты">
          <button
            type="button"
            className={`seg-btn ${mapMode === "fact" ? "active" : ""}`}
            onClick={() => onMapModeChange("fact")}
          >
            Факт 2026
          </button>
          <button
            type="button"
            className={`seg-btn ${mapMode === "plan" ? "active" : ""}`}
            onClick={() => onMapModeChange("plan")}
          >
            План 411-ФЗ
          </button>
          <button
            type="button"
            className={`seg-btn ${mapMode === "diff" ? "active" : ""}`}
            onClick={() => onMapModeChange("diff")}
          >
            Сравнение
          </button>
        </div>
      </div>

      {/* Subtle rAF-throttled corridor hover telemetry chip */}
      {hoverText && (
        <div className="map-hover-chip" role="status" aria-live="polite">
          {hoverText}
        </div>
      )}

      {/* Top-right controls: Theme (View Transitions), Dock toggle, Zoom, 3D, Reset */}
      <div className="map-controls-tr">
        <button type="button" className="icon-btn" onClick={onToggleTheme} title="Сменить тему" aria-label="Сменить тему">
          {theme === "light" ? <Moon size={16} aria-hidden="true" /> : <Sun size={16} aria-hidden="true" />}
        </button>
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleDock}
          title={dockOpen ? "Свернуть панель" : "Открыть панель"}
          aria-label={dockOpen ? "Свернуть панель" : "Открыть панель"}
        >
          {dockOpen ? <PanelRightClose size={16} aria-hidden="true" /> : <PanelRightOpen size={16} aria-hidden="true" />}
        </button>
        <button type="button" className="icon-btn" onClick={handleZoomIn} title="Приблизить" aria-label="Приблизить">
          <Plus size={16} aria-hidden="true" />
        </button>
        <button type="button" className="icon-btn" onClick={handleZoomOut} title="Отдалить" aria-label="Отдалить">
          <Minus size={16} aria-hidden="true" />
        </button>
        <button
          type="button"
          className="icon-btn icon-btn-secondary"
          onClick={handleToggle3D}
          title="Наклон камеры 2D/3D"
          aria-label="Наклон камеры 2D/3D"
        >
          <Compass size={16} aria-hidden="true" />
        </button>
        <button
          type="button"
          className="icon-btn icon-btn-secondary"
          onClick={handleResetView}
          title="Сбросить вид"
          aria-label="Сбросить вид"
        >
          <RotateCcw size={15} aria-hidden="true" />
        </button>
      </div>

      {/* Bottom flex bar: collapsible legend + seasonal scrubber (never overlaps) */}
      <div className="map-bottom-bar">
        <div className="map-legend-wrap">
          <div className="legend-card">
            <div className="legend-header" onClick={() => setLegendOpen((v) => !v)}>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Layers size={13} /> Легенда
              </span>
              {legendOpen ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
            </div>
            {legendOpen && (
              <div className="legend-items">
                <div className="legend-row">
                  <span className={`swatch ${mapMode === "plan" ? "swatch-rescued" : "swatch-river"}`} />
                  <span>{mapMode === "plan" ? "Спасённый речной ход" : "Целевые речные русла"}</span>
                </div>
                <div className="legend-row"><span className="swatch swatch-smp" /><span>Севморпуть</span></div>
                <div className="legend-row"><span className="swatch swatch-winter" /><span>Автозимник</span></div>
                <div className="legend-row"><span className="swatch swatch-avia" /><span>Авиамост Ан-26 / Ми-8</span></div>
                <div className="legend-row"><span className="swatch-dot" /><span>Лимитирующий перекат</span></div>
              </div>
            )}
          </div>
        </div>

        <div className="season-scrubber">
          <div className="scrubber-meta">
            <select
              className="scrubber-select"
              value={seasonFilter}
              onChange={(e) => onSeasonFilterChange(e.target.value as SeasonFilter)}
              aria-label="Сезонный фильтр"
            >
              <option value="all">Весь сезон</option>
              <option value="navigation">Навигация</option>
              <option value="dead_gap">Мёртвый зазор</option>
              <option value="winter">Автозимник</option>
            </select>
            <span className="scrubber-period">{periods[seasonIndex] ?? "Прогноз (14 сут)"}</span>
          </div>
          <div className="scrubber-steps" role="group" aria-label="Временной скраббер сезона">
            {periods.map((p, idx) => (
              <button
                key={p}
                type="button"
                className={`scrubber-step ${seasonIndex === idx ? "active" : ""} ${p.includes("шторм") || p.includes("Прогноз") ? "storm" : ""}`}
                onClick={() => onSeasonIndexChange(idx)}
              >
                {formatPeriodShort(p)}
              </button>
            ))}
          </div>
        </div>
      </div>

      {!dockOpen && (
        <button type="button" className="dock-launcher" onClick={onToggleDock}>
          <PanelRightOpen size={15} /> Открыть аналитику
        </button>
      )}
    </div>
  );
}
