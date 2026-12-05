import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Check, Command, Flame, RefreshCw, X } from "lucide-react";
import {
  api,
  fmt,
  type DropInRegionResponse,
  type ForecastNode,
  type RerouteRequest,
  type SeasonFilter,
} from "./api/client";
import {
  ArcticMap,
  type MapCompareMode,
  type MapFlowSnapshot,
} from "./components/ArcticMap";
import { ComparePanel } from "./components/ComparePanel";
import { ContractPanel } from "./components/ContractPanel";
import { DropInRegionModal } from "./components/DropInRegionModal";
import { ForecastPanel } from "./components/ForecastPanel";
import { QuickJumpModal } from "./components/QuickJumpModal";
import { ReroutePanel } from "./components/ReroutePanel";
import { StressTestPanel } from "./components/StressTestPanel";

type DockTab = "forecast" | "reroute" | "stress" | "compare" | "contract";

const DEFAULT_REQUEST: RerouteRequest = {
  water_drop_cm: 0,
  early_warning_days: 14,
  storm_disruption: true,
  allow_lighterage: true,
  allow_winter_road: true,
  scenario: "baseline",
};

function PanelSkeleton({ label }: { label: string }) {
  return (
    <div className="panel-skeleton" role="status" aria-label={label}>
      <div className="kpi-grid">
        {[0, 1, 2, 3].map((k) => (
          <div key={k} className="kpi-card">
            <div className="skel-line skel-sm" />
            <div className="skel-line skel-lg" />
            <div className="skel-line skel-md" />
          </div>
        ))}
      </div>
      <div className="card">
        <div className="skel-line skel-md" />
        <div className="skel-block" />
      </div>
      <div className="card">
        <div className="skel-line skel-md" />
        <div className="skel-line skel-full" />
        <div className="skel-line skel-full" />
      </div>
    </div>
  );
}

function PanelError({
  title,
  detail,
  onRetry,
}: {
  title: string;
  detail?: string;
  onRetry: () => void;
}) {
  return (
    <div className="card panel-error" role="alert">
      <div className="row-between">
        <strong style={{ display: "inline-flex", alignItems: "center", gap: 6, color: "var(--status-danger)" }}>
          <AlertTriangle size={15} /> {title}
        </strong>
        <button type="button" className="btn btn-primary btn-xs" onClick={onRetry}>
          <RefreshCw size={12} /> Повторить
        </button>
      </div>
      {detail && <div className="meta-line mono">{detail}</div>}
    </div>
  );
}

export function App() {
  const queryClient = useQueryClient();
  const [currentRegion, setCurrentRegion] = useState<string>("yakutia_2026");
  const [activeTab, setActiveTab] = useState<DockTab>("forecast");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [mapMode, setMapMode] = useState<MapCompareMode>("plan");
  const [seasonFilter, setSeasonFilter] = useState<SeasonFilter>("all");
  const [seasonIndex, setSeasonIndex] = useState<number>(5);
  const [request, setRequest] = useState<RerouteRequest>(DEFAULT_REQUEST);
  const [activeStressFlow, setActiveStressFlow] = useState<MapFlowSnapshot | null>(null);
  const [stressResetNonce, setStressResetNonce] = useState<number>(0);
  const [dockOpen, setDockOpen] = useState<boolean>(true);
  const [quickJumpOpen, setQuickJumpOpen] = useState<boolean>(false);
  const [dropInOpen, setDropInOpen] = useState<boolean>(false);
  const [dropInToast, setDropInToast] = useState<{
    message: string;
    regionId: string;
  } | null>(null);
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

  // Global Ctrl+K / Cmd+K quick-jump dispatcher
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setQuickJumpOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  // View Transitions radial circle reveal (respects prefers-reduced-motion)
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

      const reduced =
        typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      const doc = document as Document & {
        startViewTransition?: (cb: () => void) => unknown;
      };
      if (!reduced && typeof doc.startViewTransition === "function") {
        doc.startViewTransition(apply);
      } else {
        apply();
      }
    },
    [theme]
  );

  // Draggable panel resizer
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
    queryKey: ["regions", seasonFilter],
    queryFn: () => api.regions(seasonFilter),
  });

  const forecastQuery = useQuery({
    queryKey: ["forecast", currentRegion, request.water_drop_cm, seasonFilter],
    queryFn: () => api.forecast(currentRegion, request.water_drop_cm, seasonFilter),
  });

  const rerouteQuery = useQuery({
    queryKey: ["reroute", currentRegion, request, seasonFilter],
    queryFn: () => api.reroute(currentRegion, request, seasonFilter),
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
    queryKey: ["exportContract", currentRegion, request],
    queryFn: () => api.exportContract(currentRegion, request),
  });

  const provenanceQuery = useQuery({
    queryKey: ["provenance"],
    queryFn: () => api.getProvenance(),
    staleTime: 300_000,
    retry: false,
  });

  const baselineFlowSnapshot = useMemo<MapFlowSnapshot | null>(() => {
    const plan = rerouteQuery.data;
    if (!plan) return null;
    const s = plan.summary;
    const byNode: NonNullable<MapFlowSnapshot["byNode"]> = {};
    for (const a of plan.actions) {
      if (!byNode[a.node_id]) {
        byNode[a.node_id] = { riverTons: 0, lighterageTons: 0, winterRoadTons: 0, aviationTons: 0 };
      }
      if (a.measure_type === "LIGHTERAGE") byNode[a.node_id].lighterageTons += a.tons;
      else if (a.measure_type === "WINTER_ROAD") byNode[a.node_id].winterRoadTons += a.tons;
      else if (a.measure_type === "AVIATION_LAST_RESORT") byNode[a.node_id].aviationTons += a.tons;
      else if (a.measure_type === "ACCELERATE_RIVER" || a.measure_type === "REALLOCATE_VESSEL") {
        byNode[a.node_id].riverTons += a.tons;
      }
    }
    const standardRiver = Math.max(
      0,
      s.delivered_tons - s.lighterage_tons - s.winter_road_tons - s.aviation_tons
    );
    return {
      source: "baseline",
      regionId: plan.region_id,
      labelRu: "Штатный план MILP",
      isLiveOverride: false,
      riverTons: standardRiver,
      lighterageTons: s.lighterage_tons,
      winterRoadTons: s.winter_road_tons,
      aviationTons: s.aviation_tons,
      aviationFlights: s.aviation_flights_count,
      deficitTons: s.unmet_tons ?? 0,
      byNode,
    };
  }, [rerouteQuery.data]);

  const effectiveFlowSnapshot =
    activeStressFlow && activeStressFlow.regionId === currentRegion
      ? activeStressFlow
      : baselineFlowSnapshot;

  const handleSelectRegion = useCallback((rid: string) => {
    setCurrentRegion(rid);
    setSelectedNodeId(null);
    setActiveStressFlow((prev) => (prev && prev.regionId === rid ? prev : null));
  }, []);

  const handleResetFlowOverride = useCallback(() => {
    setActiveStressFlow(null);
    setStressResetNonce((n) => n + 1);
  }, []);

  const handleSelectNode = useCallback(
    (node: ForecastNode) => {
      setSelectedNodeId(node.node_id);
      if (!dockOpen) setDockOpen(true);
    },
    [dockOpen]
  );

  const handleSeasonFilterChange = useCallback((next: SeasonFilter) => {
    setSeasonFilter(next);
    setSeasonIndex(5);
  }, []);

  const handleSelectTab = useCallback((tab: DockTab) => {
    setActiveTab(tab);
    if (!dockOpen) setDockOpen(true);
    if (tab === "reroute" || tab === "stress") setMapMode("plan");
    if (tab === "compare") setMapMode("diff");
  }, [dockOpen]);

  const handleDropInLoaded = useCallback(
    (res: DropInRegionResponse) => {
      void queryClient.invalidateQueries({ queryKey: ["regions"] });
      void queryClient.invalidateQueries({ queryKey: ["forecast", res.region_id] });
      void queryClient.invalidateQueries({ queryKey: ["reroute", res.region_id] });
      void queryClient.invalidateQueries({ queryKey: ["counterfactuals", res.region_id] });
      void queryClient.invalidateQueries({ queryKey: ["compare2026", res.region_id] });
      void queryClient.invalidateQueries({ queryKey: ["exportContract", res.region_id] });
      setCurrentRegion(res.region_id);
      setSelectedNodeId(null);
      setDockOpen(true);
      setDropInToast({
        regionId: res.region_id,
        message: `Бассейн «${res.short_name || res.region_name}» загружен без правки кода за ${fmt(res.solve_time_ms)} мс`,
      });
    },
    [queryClient]
  );

  const handleDropInRemoved = useCallback(
    (rid: string) => {
      void queryClient.invalidateQueries({ queryKey: ["regions"] });
      if (currentRegion === rid) {
        setCurrentRegion("yakutia_2026");
        setSelectedNodeId(null);
      }
      setDropInToast(null);
    },
    [queryClient, currentRegion]
  );

  useEffect(() => {
    if (!dropInToast) return;
    const t = window.setTimeout(() => setDropInToast(null), 9000);
    return () => window.clearTimeout(t);
  }, [dropInToast]);

  const handleApplyPreset = useCallback(
    (presetId: "storm_yana_30" | "lowwater_evenkia_20" | "no_lighterage" | "reset_default") => {
      const regions = regionsQuery.data ?? [];
      if (presetId === "storm_yana_30") {
        const target = regions.find((r) => r.rivers.some((rv) => rv.includes("Яна")))?.region_id ?? "yakutia_2026";
        setCurrentRegion(target);
        setSelectedNodeId(null);
        setRequest({
          ...DEFAULT_REQUEST,
          water_drop_cm: 30,
          storm_disruption: true,
          scenario: "baseline",
        });
        setActiveTab("reroute");
        setMapMode("plan");
      } else if (presetId === "lowwater_evenkia_20") {
        const target =
          regions.find((r) => r.rivers.some((rv) => rv.includes("Тунгуска")))?.region_id ?? "evenkia_2026";
        setCurrentRegion(target);
        setSelectedNodeId(null);
        setRequest({
          ...DEFAULT_REQUEST,
          water_drop_cm: 20,
          storm_disruption: false,
          scenario: "baseline",
        });
        setActiveTab("reroute");
        setMapMode("plan");
      } else if (presetId === "no_lighterage") {
        setRequest((prev) => ({
          ...prev,
          allow_lighterage: false,
        }));
        setActiveTab("reroute");
        setMapMode("plan");
      } else {
        setRequest(DEFAULT_REQUEST);
        setActiveTab("reroute");
        setMapMode("plan");
      }
      setDockOpen(true);
    },
    [regionsQuery.data]
  );

  const activeRegionObj = regionsQuery.data?.find((r) => r.region_id === currentRegion);
  const activeSentinelAvailable =
    forecastQuery.data?.sentinel_available ??
    activeRegionObj?.sentinel_available ??
    Boolean(forecastQuery.data?.nodes.some((n) => n.hydropost_status?.includes("SENTINEL")));
  const periodsCount = forecastQuery.data?.nodes[0]?.timeline.length ?? 6;
  const safeSeasonIndex = Math.max(0, Math.min(seasonIndex, Math.max(0, periodsCount - 1)));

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
        seasonFilter={seasonFilter}
        onSeasonFilterChange={handleSeasonFilterChange}
        seasonIndex={safeSeasonIndex}
        onSeasonIndexChange={setSeasonIndex}
        theme={theme}
        onToggleTheme={toggleTheme}
        dockOpen={dockOpen}
        onToggleDock={() => setDockOpen((v) => !v)}
        allowLighterage={request.allow_lighterage}
        allowWinterRoad={request.allow_winter_road}
        onOpenDropIn={() => setDropInOpen(true)}
        flowSnapshot={effectiveFlowSnapshot}
        onResetFlowOverride={handleResetFlowOverride}
      />

      {dropInToast && (
        <div className="dropin-toast" role="status" aria-live="polite" data-testid="dropin-toast">
          <span className="dropin-toast-icon">
            <Check size={14} />
          </span>
          <span className="dropin-toast-text">{dropInToast.message}</span>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => {
              handleSelectRegion(dropInToast.regionId);
              handleSelectTab("stress");
            }}
          >
            Стресс-тест
          </button>
          <button
            type="button"
            className="dropin-toast-close"
            onClick={() => setDropInToast(null)}
            aria-label="Скрыть уведомление"
          >
            <X size={13} />
          </button>
        </div>
      )}

      <aside className="panel-dock" aria-label="Рабочая панель аналитики">
        <div className="panel-resizer" onPointerDown={onResizeStart} title="Перетащите для изменения ширины панели" />

        <div className="dock-header">
          <div className="dock-header-stack">
            <div className="dock-title-group">
              <span className="dock-region-title">
                {activeRegionObj?.name ?? "Загрузка региона..."}
              </span>
            </div>
            <div className="dock-meta-row">
              {activeRegionObj ? (
                <span className="dock-plan-meta" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <span>План {fmt(activeRegionObj.planned_tons / 1000)} тыс. т</span>
                  <span className={`badge badge-${activeRegionObj.provenance}`} style={{ fontSize: 10.5 }}>
                    {activeRegionObj.provenance}
                  </span>
                </span>
              ) : (
                <span />
              )}
              <button
                type="button"
                className="btn btn-xs quickjump-trigger"
                onClick={() => setQuickJumpOpen(true)}
                title="Быстрый переход и стресс-пресеты (Ctrl+K)"
                aria-label="Открыть палитру команд Ctrl+K"
              >
                <Command size={11} />
                <span className="mono">Ctrl+K</span>
              </button>
            </div>
          </div>

          <div className="dock-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "forecast"}
              data-tab="forecast"
              className={`dock-tab ${activeTab === "forecast" ? "active" : ""}`}
              onClick={() => handleSelectTab("forecast")}
            >
              Прогноз
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "reroute"}
              data-tab="reroute"
              className={`dock-tab ${activeTab === "reroute" ? "active" : ""}`}
              onClick={() => handleSelectTab("reroute")}
            >
              411-ФЗ
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "stress"}
              data-tab="stress"
              className={`dock-tab dock-tab-stress ${activeTab === "stress" ? "active" : ""}`}
              onClick={() => handleSelectTab("stress")}
            >
              <Flame size={12} /> Стресс-тест
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "compare"}
              data-tab="compare"
              className={`dock-tab ${activeTab === "compare" ? "active" : ""}`}
              onClick={() => handleSelectTab("compare")}
            >
              2026
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "contract"}
              data-tab="contract"
              className={`dock-tab ${activeTab === "contract" ? "active" : ""}`}
              onClick={() => handleSelectTab("contract")}
            >
              Контракт
            </button>
          </div>
        </div>

        <div className="dock-scroll">
          {activeTab === "forecast" &&
            (forecastQuery.isError ? (
              <PanelError
                title="Не удалось загрузить гидропрогноз"
                detail={forecastQuery.error instanceof Error ? forecastQuery.error.message : undefined}
                onRetry={() => void forecastQuery.refetch()}
              />
            ) : forecastQuery.data ? (
              <ForecastPanel
                forecast={forecastQuery.data}
                riskProfiles={rerouteQuery.data?.risk_profile ?? []}
                selectedNodeId={selectedNodeId}
                onSelectNode={handleSelectNode}
                seasonIndex={safeSeasonIndex}
                onSeasonIndexChange={setSeasonIndex}
                waterDropCm={request.water_drop_cm}
              />
            ) : (
              <PanelSkeleton label="Загрузка гидропрогноза" />
            ))}

          {activeTab === "reroute" &&
            (rerouteQuery.isError ? (
              <PanelError
                title="Не удалось рассчитать план HiGHS MILP"
                detail={rerouteQuery.error instanceof Error ? rerouteQuery.error.message : undefined}
                onRetry={() => {
                  void rerouteQuery.refetch();
                  void cfQuery.refetch();
                }}
              />
            ) : rerouteQuery.data ? (
              <ReroutePanel
                request={request}
                onChangeRequest={setRequest}
                plan={rerouteQuery.data}
                counterfactuals={cfQuery.data ?? null}
                seasonFilter={seasonFilter}
                sentinelAvailable={activeSentinelAvailable}
                isFetching={rerouteQuery.isFetching || cfQuery.isFetching}
                provenance={provenanceQuery.data ?? null}
                forecast={forecastQuery.data ?? null}
                onApplyFlowOverride={setActiveStressFlow}
                onResetFlowOverride={handleResetFlowOverride}
                onRefresh={() => {
                  void forecastQuery.refetch();
                  void rerouteQuery.refetch();
                  void cfQuery.refetch();
                }}
              />
            ) : (
              <PanelSkeleton label="Расчёт плана корректировки 411-ФЗ" />
            ))}

          {activeTab === "stress" && (
            <StressTestPanel
              regionId={currentRegion}
              regionName={activeRegionObj?.name ?? currentRegion}
              scenario={request.scenario}
              onChangeScenario={(nextScenario) =>
                setRequest((prev) => ({
                  ...prev,
                  scenario: nextScenario,
                  early_warning_days: nextScenario === "optimistic" ? 21 : 14,
                }))
              }
              onSwitchRegion={handleSelectRegion}
              selectedNodeId={selectedNodeId}
              onFlowChange={setActiveStressFlow}
              externalResetNonce={stressResetNonce}
            />
          )}

          {activeTab === "compare" &&
            (compareQuery.isError ? (
              <PanelError
                title="Не удалось загрузить ретроспективу 2026"
                detail={compareQuery.error instanceof Error ? compareQuery.error.message : undefined}
                onRetry={() => void compareQuery.refetch()}
              />
            ) : compareQuery.data ? (
              <ComparePanel
                compare={compareQuery.data}
                sentinelAvailable={activeSentinelAvailable}
              />
            ) : (
              <PanelSkeleton label="Загрузка ретроспективы 2026" />
            ))}

          {activeTab === "contract" &&
            (contractQuery.isError ? (
              <PanelError
                title="Не удалось загрузить контракт Shadow Mode"
                detail={contractQuery.error instanceof Error ? contractQuery.error.message : undefined}
                onRetry={() => void contractQuery.refetch()}
              />
            ) : contractQuery.data ? (
              <ContractPanel
                regionId={currentRegion}
                regionName={activeRegionObj?.name ?? currentRegion}
                request={request}
                seasonFilter={seasonFilter}
                contract={contractQuery.data}
                plan={rerouteQuery.data ?? null}
                compare={compareQuery.data ?? null}
                forecast={forecastQuery.data ?? null}
                provenance={provenanceQuery.data ?? null}
              />
            ) : (
              <PanelSkeleton label="Загрузка контракта данных" />
            ))}
        </div>
      </aside>

      <QuickJumpModal
        open={quickJumpOpen}
        onClose={() => setQuickJumpOpen(false)}
        regions={regionsQuery.data ?? []}
        nodes={forecastQuery.data?.nodes ?? []}
        onSelectRegion={handleSelectRegion}
        onSelectNode={handleSelectNode}
        onSelectTab={handleSelectTab}
        onApplyPreset={handleApplyPreset}
        onOpenDropIn={() => setDropInOpen(true)}
      />

      <DropInRegionModal
        open={dropInOpen}
        onClose={() => setDropInOpen(false)}
        dynamicRegions={(regionsQuery.data ?? []).filter((r) => r.is_dynamic)}
        onLoaded={handleDropInLoaded}
        onSelectRegion={handleSelectRegion}
        onRemoved={handleDropInRemoved}
      />
    </div>
  );
}
