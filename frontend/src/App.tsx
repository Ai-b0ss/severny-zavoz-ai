import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  FileCheck2,
  Sliders,
} from "lucide-react";
import {
  api,
  type ForecastNode,
  type RerouteRequest,
} from "./api/client";
import { ArcticMap, type MapCompareMode } from "./components/ArcticMap";
import { ComparePanel } from "./components/ComparePanel";
import { ContractPanel } from "./components/ContractPanel";
import { ForecastPanel } from "./components/ForecastPanel";
import { ReroutePanel } from "./components/ReroutePanel";

type DockTab = "forecast" | "reroute" | "compare" | "contract";

const DEFAULT_REQUEST: RerouteRequest = {
  water_drop_cm: 0,
  early_warning_days: 14,
  storm_disruption: true,
  allow_lighterage: true,
  allow_winter_road: true,
  scenario: "baseline",
};

export function App() {
  const [currentRegion, setCurrentRegion] = useState<string>("yakutia_2026");
  const [activeTab, setActiveTab] = useState<DockTab>("forecast");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [mapMode, setMapMode] = useState<MapCompareMode>("plan");
  const [seasonIndex, setSeasonIndex] = useState<number>(3); // Aug storm peak by default
  const [request, setRequest] = useState<RerouteRequest>(DEFAULT_REQUEST);
  const [dockOpen, setDockOpen] = useState<boolean>(true);
  const [dockWidth, setDockWidth] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem("sz-dock-width"));
      if (saved >= 380 && saved <= 760) return saved;
    } catch {
      /* ignore */
    }
    return 530;
  });
  const [resizing, setResizing] = useState(false);
  const [theme, setTheme] = useState<"light" | "dark">(() =>
    document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light"
  );
  const startXRef = useRef(0);
  const startWRef = useRef(530);

  // View Transitions radial circle reveal (GoatWhistle innoglobal/gleam)
  const toggleTheme = useCallback(
    (e: React.MouseEvent<HTMLButtonElement>) => {
      const next: "light" | "dark" = theme === "light" ? "dark" : "light";
      const x = e.clientX;
      const y = e.clientY;
      document.documentElement.style.setProperty("--vt-x", `${x}px`);
      document.documentElement.style.setProperty("--vt-y", `${y}px`);

      const apply = () => {
        document.documentElement.setAttribute("data-theme", next);
        try {
          localStorage.setItem("sz-theme", next);
        } catch {
          /* ignore */
        }
        setTheme(next);
      };

      const doc = document as Document & {
        startViewTransition?: (cb: () => void) => unknown;
      };
      if (typeof doc.startViewTransition === "function") {
        doc.startViewTransition(apply);
      } else {
        apply();
      }
    },
    [theme]
  );

  // Draggable PanelResizer (GoatWhistle casechamp pattern)
  const onResizeStart = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    startXRef.current = e.clientX;
    startWRef.current = dockWidth;
    setResizing(true);
  };

  useEffect(() => {
    if (!resizing) return;
    const onMove = (e: PointerEvent) => {
      const delta = startXRef.current - e.clientX;
      const clamped = Math.max(380, Math.min(760, startWRef.current + delta));
      setDockWidth(clamped);
    };
    const onUp = () => {
      setResizing(false);
      try {
        localStorage.setItem("sz-dock-width", String(dockWidth));
      } catch {
        /* ignore */
      }
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [resizing, dockWidth]);

  // Queries
  const regionsQuery = useQuery({
    queryKey: ["regions"],
    queryFn: api.regions,
  });

  const forecastQuery = useQuery({
    queryKey: ["forecast", currentRegion, request.water_drop_cm],
    queryFn: () => api.forecast(currentRegion, request.water_drop_cm),
  });

  const rerouteQuery = useQuery({
    queryKey: ["reroute", currentRegion, request],
    queryFn: () => api.reroute(currentRegion, request),
  });

  const cfQuery = useQuery({
    queryKey: ["counterfactuals", currentRegion, request],
    queryFn: () => api.counterfactuals(currentRegion, request),
  });

  const compareQuery = useQuery({
    queryKey: ["compare2026", currentRegion],
    queryFn: () => api.compare2026(currentRegion),
  });

  const contractQuery = useQuery({
    queryKey: ["exportContract", currentRegion],
    queryFn: () => api.exportContract(currentRegion),
  });

  const handleSelectRegion = (rid: string) => {
    setCurrentRegion(rid);
    setSelectedNodeId(null);
  };

  const handleSelectNode = (node: ForecastNode) => {
    setSelectedNodeId(node.node_id);
    if (!dockOpen) setDockOpen(true);
  };

  const activeRegionObj = regionsQuery.data?.find((r) => r.region_id === currentRegion);

  return (
    <div
      className={`shell ${!dockOpen ? "dock-collapsed" : ""} ${resizing ? "resizing" : ""}`}
      style={{ ["--dock-width" as string]: `${dockWidth}px` }}
    >
      <ArcticMap
        regions={regionsQuery.data ?? []}
        currentRegion={currentRegion}
        onSelectRegion={handleSelectRegion}
        forecast={forecastQuery.data ?? null}
        selectedNodeId={selectedNodeId}
        onSelectNode={handleSelectNode}
        mapMode={mapMode}
        onMapModeChange={setMapMode}
        seasonIndex={seasonIndex}
        onSeasonIndexChange={setSeasonIndex}
        theme={theme}
        onToggleTheme={toggleTheme}
        dockOpen={dockOpen}
        onToggleDock={() => setDockOpen((v) => !v)}
        allowLighterage={request.allow_lighterage}
        allowWinterRoad={request.allow_winter_road}
      />

      <aside className="panel-dock" aria-label="Рабочая панель аналитики">
        <div className="panel-resizer" onPointerDown={onResizeStart} title="Перетащите для изменения ширины панели" />

        <div className="dock-header">
          <div className="dock-header-row">
            <div className="dock-title-group">
              <span className="dock-region-title">
                {activeRegionObj?.name ?? "Загрузка региона..."}
              </span>
            </div>
            {activeRegionObj && (
              <span className="badge badge-FACT_2026 mono">
                План {Math.round(activeRegionObj.planned_tons / 1000)} тыс. т
              </span>
            )}
          </div>

          <div className="dock-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              className={`dock-tab ${activeTab === "forecast" ? "active" : ""}`}
              onClick={() => setActiveTab("forecast")}
            >
              <Activity size={13} /> Прогноз
            </button>
            <button
              type="button"
              role="tab"
              className={`dock-tab ${activeTab === "reroute" ? "active" : ""}`}
              onClick={() => {
                setActiveTab("reroute");
                setMapMode("plan");
              }}
            >
              <Sliders size={13} /> 411-ФЗ
            </button>
            <button
              type="button"
              role="tab"
              className={`dock-tab ${activeTab === "compare" ? "active" : ""}`}
              onClick={() => {
                setActiveTab("compare");
                setMapMode("diff");
              }}
            >
              <BarChart3 size={13} /> 2026
            </button>
            <button
              type="button"
              role="tab"
              className={`dock-tab ${activeTab === "contract" ? "active" : ""}`}
              onClick={() => setActiveTab("contract")}
            >
              <FileCheck2 size={13} /> Контракт
            </button>
          </div>
        </div>

        <div className="dock-scroll">
          {activeTab === "forecast" && forecastQuery.data && (
            <ForecastPanel
              forecast={forecastQuery.data}
              selectedNodeId={selectedNodeId}
              onSelectNode={handleSelectNode}
              seasonIndex={seasonIndex}
              onSeasonIndexChange={setSeasonIndex}
              waterDropCm={request.water_drop_cm}
            />
          )}

          {activeTab === "reroute" && rerouteQuery.data && (
            <ReroutePanel
              request={request}
              onChangeRequest={setRequest}
              plan={rerouteQuery.data}
              counterfactuals={cfQuery.data ?? null}
              isFetching={rerouteQuery.isFetching || cfQuery.isFetching}
              onRefresh={() => {
                void forecastQuery.refetch();
                void rerouteQuery.refetch();
                void cfQuery.refetch();
              }}
            />
          )}

          {activeTab === "compare" && compareQuery.data && (
            <ComparePanel compare={compareQuery.data} />
          )}

          {activeTab === "contract" && contractQuery.data && (
            <ContractPanel
              regionId={currentRegion}
              request={request}
              contract={contractQuery.data}
            />
          )}
        </div>
      </aside>
    </div>
  );
}
