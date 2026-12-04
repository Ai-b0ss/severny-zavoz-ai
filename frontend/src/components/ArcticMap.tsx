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
  RotateCcw,
  Sun,
} from "lucide-react";
import {
  cleanNodeShort,
  type ForecastNode,
  type RegionForecast,
  type RegionItem,
  RISK_LABEL_RU,
  type SeasonFilter,
} from "../api/client";

export type MapCompareMode = "fact" | "plan" | "diff";

const REGION_CAMERAS: Record<string, { center: [number, number]; zoom: number; pitch: number; bearing: number }> = {
  yakutia_2026: { center: [141.0, 69.75], zoom: 4.15, pitch: 22, bearing: -4 },
  evenkia_2026: { center: [101.6, 63.95], zoom: 5.15, pitch: 22, bearing: 4 },
};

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
}: ArcticMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const markersRef = useRef<maplibregl.Marker[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [webglUnavailable, setWebglUnavailable] = useState(false);
  const [legendOpen, setLegendOpen] = useState(true);
  const [is3D, setIs3D] = useState(true);

  const periods = useMemo(
    () => forecast?.nodes[0]?.timeline.map((t) => t.period) ?? ["Июн", "Июл", "Авг (нач.)", "Авг (шторм)", "Сен", "Окт (лёд)"],
    [forecast]
  );

  // Initialize MapLibre once (with graceful non-WebGL fallback)
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const cam = REGION_CAMERAS[currentRegion] ?? REGION_CAMERAS.yakutia_2026;
    let map: maplibregl.Map | null = null;
    try {
      map = new maplibregl.Map({
        container: containerRef.current,
        style: buildStyleFromTokens(),
        center: cam.center,
        zoom: cam.zoom,
        pitch: cam.pitch,
        bearing: cam.bearing,
        attributionControl: false,
        minZoom: 2.8,
        maxZoom: 9.5,
      });
      mapRef.current = map;
      map.on("load", () => setLoaded(true));
      map.on("error", () => {
        if (!mapRef.current) setWebglUnavailable(true);
      });
    } catch {
      setWebglUnavailable(true);
    }
    return () => {
      markersRef.current.forEach((m) => m.remove());
      markersRef.current = [];
      map?.remove();
      mapRef.current = null;
      setLoaded(false);
    };
  }, []);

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
  }, [theme, loaded, mapMode]);

  // Apply active region filters + Before/After/Diff mode styling + animated line reveal (GoatWhistle casechamp pattern)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const c = readMapColors();

    const activeColor = mapMode === "plan" ? c.rescued : mapMode === "diff" ? c.riverActive : c.riverActive;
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

    // Corridor filters & visual semantics for Fact 2026 vs Plan 411-FZ vs Diff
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
      // Diff mode: show baseline aviation dashed + rescued river/winter strong
      map.setPaintProperty("corridor-smp", "line-opacity", 0.8);
      map.setPaintProperty("corridor-aviation", "line-opacity", 0.65);
      map.setPaintProperty("corridor-aviation", "line-width", 2.0);
      map.setPaintProperty("corridor-winter_road", "line-opacity", 0.9);
      map.setPaintProperty("corridor-winter_road", "line-width", 2.6);
    }

    // Subtle animated route pulse on mode/region switch
    let frame = 0;
    const start = performance.now();
    const targetRiverOpacity = seasonFilter === "winter" ? 0.35 : 0.97;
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

  // Fly to region when currentRegion changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const cam = REGION_CAMERAS[currentRegion] ?? REGION_CAMERAS.yakutia_2026;
    map.flyTo({
      center: cam.center,
      zoom: cam.zoom,
      pitch: is3D ? cam.pitch : 0,
      bearing: cam.bearing,
      speed: 1.15,
      curve: 1.35,
      essential: true,
    });
  }, [currentRegion, loaded]);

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
        <span class="shoal-dot ${liveRisk}"></span>
        <span class="shoal-pill">
          <span>${cleanNodeShort(n.node_name)}</span>
          <span class="shoal-depth ${liveRisk}">${liveDepth} см</span>
        </span>
      `;

      const hydroLabel =
        n.hydropost_status === "ARCHIVED_USE_SENTINEL_AND_OPENMETEO"
          ? "Спутник Sentinel-2 / SAR (пост в архиве)"
          : "Гидропост AllRivers + GloFAS";

      const popup = new maplibregl.Popup({ offset: 18, closeOnClick: false }).setHTML(`
        <div style="min-width:225px">
          <div style="font-weight:700;font-size:13px;margin-bottom:4px">${n.node_name}</div>
          <div style="font-size:11px;opacity:0.78;margin-bottom:7px">${hydroLabel}</div>
          <div>Перекат: <strong>${n.limiting_shoal}</strong></div>
          <div>Глубина (${periods[seasonIndex] ?? "прогноз"}): <strong style="font-family:var(--font-mono)">${liveDepth} см</strong></div>
          <div>Осадка в грузу: <strong style="font-family:var(--font-mono)">${n.required_loaded_draft_cm} см</strong> · Лихтеровка: <strong style="font-family:var(--font-mono)">${n.lighterage_draft_cm} см</strong></div>
          <div>Риск срыва: <strong>${Math.round(n.disruption_probability * 100)}% (${RISK_LABEL_RU[n.risk_level]})</strong></div>
        </div>
      `);

      const marker = new maplibregl.Marker({ element: el, anchor: "center" })
        .setLngLat([n.lon, n.lat])
        .setPopup(popup)
        .addTo(map);

      el.addEventListener("click", () => {
        onSelectNode(n);
        map.flyTo({ center: [n.lon, n.lat], zoom: 6.1, pitch: is3D ? 30 : 0, speed: 1.2, essential: true });
      });

      markersRef.current.push(marker);
    });
  }, [forecast, loaded, seasonIndex, selectedNodeId, periods, is3D]);

  const handleResetView = () => {
    const map = mapRef.current;
    if (!map) return;
    const cam = REGION_CAMERAS[currentRegion] ?? REGION_CAMERAS.yakutia_2026;
    map.flyTo({ center: cam.center, zoom: cam.zoom, pitch: is3D ? cam.pitch : 0, bearing: cam.bearing, speed: 1.15 });
  };

  const handleToggle3D = () => {
    const next = !is3D;
    setIs3D(next);
    mapRef.current?.easeTo({ pitch: next ? 24 : 0, duration: 350 });
  };

  return (
    <div className="map-stage">
      <div ref={containerRef} className="map-canvas" />
      {webglUnavailable && forecast && (
        <div className="map-fallback" role="region" aria-label="Схема речного бассейна (без WebGL)">
          <svg viewBox="0 0 640 420" className="map-fallback-svg">
            <rect x="0" y="0" width="640" height="420" fill="var(--map-land)" />
            <path d="M 80 370 Q 220 260, 320 200 T 520 70" fill="none" stroke="var(--map-river-active)" strokeWidth="4" />
            <path d="M 90 360 L 500 220" fill="none" stroke="var(--map-winter)" strokeWidth="2.2" strokeDasharray="5 4" />
            <path d="M 110 350 L 420 120" fill="none" stroke="var(--map-avia)" strokeWidth="2" strokeDasharray="3 4" />
            {forecast.nodes.map((n, idx) => {
              const cx = 180 + idx * 140;
              const cy = 290 - idx * 75;
              const dNow = n.timeline[seasonIndex]?.depth_cm ?? n.forecast_min_depth_cm;
              return (
                <g key={n.node_id} style={{ cursor: "pointer" }} onClick={() => onSelectNode(n)}>
                  <circle cx={cx} cy={cy} r="7" fill="var(--status-danger-solid)" stroke="#fff" strokeWidth="2" />
                  <text x={cx + 12} y={cy + 4} fill="var(--text-primary)" fontSize="12" fontWeight="600" fontFamily="var(--font-sans)">
                    {cleanNodeShort(n.node_name)} ({dNow} см)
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
            <span className="brand-meta">411-ФЗ, арктическая навигация</span>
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
            </button>
          ))}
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

      {/* Top-right controls: Theme (View Transitions), Dock toggle, Zoom, 3D, Reset */}
      <div className="map-controls-tr">
        <button type="button" className="icon-btn" onClick={onToggleTheme} title="Сменить тему">
          {theme === "light" ? <Moon size={16} /> : <Sun size={16} />}
        </button>
        <button type="button" className="icon-btn" onClick={onToggleDock} title={dockOpen ? "Свернуть панель" : "Открыть панель"}>
          {dockOpen ? <PanelRightClose size={16} /> : <PanelRightOpen size={16} />}
        </button>
        <button type="button" className="icon-btn" onClick={() => mapRef.current?.zoomIn({ duration: 220 })} title="Приблизить">
          <Plus size={16} />
        </button>
        <button type="button" className="icon-btn" onClick={() => mapRef.current?.zoomOut({ duration: 220 })} title="Отдалить">
          <Minus size={16} />
        </button>
        <button type="button" className="icon-btn" onClick={handleToggle3D} title="Наклон камеры 2D/3D">
          <Compass size={16} />
        </button>
        <button type="button" className="icon-btn" onClick={handleResetView} title="Сбросить вид">
          <RotateCcw size={15} />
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
            <span className="scrubber-period">{periods[seasonIndex] ?? "Авг (шторм)"}</span>
          </div>
          <div className="scrubber-steps" role="group" aria-label="Временной скраббер сезона">
            {periods.map((p, idx) => (
              <button
                key={p}
                type="button"
                className={`scrubber-step ${seasonIndex === idx ? "active" : ""} ${p.includes("шторм") ? "storm" : ""}`}
                onClick={() => onSeasonIndexChange(idx)}
              >
                {p.replace(" (нач.)", "").replace(" (шторм)", " шторм").replace(" (лёд)", " лёд")}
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
