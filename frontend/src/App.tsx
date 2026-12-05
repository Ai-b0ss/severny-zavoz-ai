import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Check, ChevronLeft, Command, Flame, PanelRightClose, RefreshCw, X } from "lucide-react";
import {
  api,
  fmt,
  fmtSigned,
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
import { DecisionPassport411 } from "./components/DecisionPassport411";
import { PassabilityMatrix } from "./components/PassabilityMatrix";
import { DropInRegionModal } from "./components/DropInRegionModal";
import { ForecastPanel } from "./components/ForecastPanel";
import { QuickJumpModal } from "./components/QuickJumpModal";
import { useSlidingIndicator } from "./utils/useSlidingIndicator";
import { ReroutePanel } from "./components/ReroutePanel";
import { StressTestPanel } from "./components/StressTestPanel";

type DockTab = "windows" | "forecast" | "reroute" | "stress" | "compare" | "contract";

/** Inspector width on desktop (440px >=1440px, 380px <=1439px, 360px <=960px); bottom sheet on phones. */
const INSPECTOR_GAP = 16;
function getInspectorWidth(viewportW: number): number {
  if (viewportW >= 1440) return 440;
  if (viewportW <= 960) return 360;
  return 380;
}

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
    <div className="card panel-error state-error" role="alert">
      <div className="row-between">
        <strong style={{ display: "inline-flex", alignItems: "center", gap: 6, color: "var(--status-danger)" }}>
          <AlertTriangle size={15} aria-hidden="true" /> {title}
        </strong>
        <button type="button" className="btn btn-primary btn-xs" onClick={onRetry}>
          <RefreshCw size={12} aria-hidden="true" /> Повторить
        </button>
      </div>
      {detail && <div className="meta-line mono">{detail}</div>}
    </div>
  );
}

/** Shown above still-valid data when a background refetch fails (data is never wiped). */
function RefetchErrorBanner({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="refetch-banner" role="status">
      <AlertTriangle size={13} aria-hidden="true" />
      <span>Не удалось обновить — показаны последние данные</span>
      <button type="button" className="btn btn-xs" onClick={onRetry}>
        <RefreshCw size={12} aria-hidden="true" /> Повторить
      </button>
    </div>
  );
}

const DOCK_TAB_ORDER: readonly DockTab[] = ["windows", "forecast", "reroute", "stress", "compare", "contract"];

export function App() {
  const queryClient = useQueryClient();
  const [currentRegion, setCurrentRegion] = useState<string>("yakutia_2026");
  const [activeTab, setActiveTab] = useState<DockTab>("windows");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [mapMode, setMapMode] = useState<MapCompareMode>("plan");
  const [seasonFilter, setSeasonFilter] = useState<SeasonFilter>("all");
  const [seasonIndex, setSeasonIndex] = useState<number>(5);
  const [request, setRequest] = useState<RerouteRequest>(DEFAULT_REQUEST);
  const [forecastDate, setForecastDate] = useState<string | null>(null);
  const [activeStressFlow, setActiveStressFlow] = useState<MapFlowSnapshot | null>(null);
  const [stressResetNonce, setStressResetNonce] = useState<number>(0);
  const [dockOpen, setDockOpen] = useState<boolean>(false);
  const [horizonDay, setHorizonDay] = useState<number>(0);
  // Over the 3D globe the dock steps aside (whole Earth visible) and slides back in on descent.
  // `globeDockPeek` = the operator explicitly asked for the dock while still on the globe.
  const [globeView, setGlobeView] = useState(false);
  const [globeDockPeek, setGlobeDockPeek] = useState(false);
  const dockVisible = dockOpen && (!globeView || globeDockPeek);
  const handleProjectionChange = useCallback((mode: "globe" | "mercator") => {
    setGlobeView(mode === "globe");
    if (mode !== "globe") setGlobeDockPeek(false);
  }, []);
  const [quickJumpOpen, setQuickJumpOpen] = useState<boolean>(false);
  const dockTabsRef = useRef<HTMLDivElement | null>(null);
  const tabIndicatorRef = useSlidingIndicator(dockTabsRef, activeTab);
  const [dropInOpen, setDropInOpen] = useState<boolean>(false);
  const [dropInToast, setDropInToast] = useState<{
    message: string;
    regionId: string;
  } | null>(null);
  const [viewportWidth, setViewportWidth] = useState<number>(() => window.innerWidth);
  const wideViewport = viewportWidth > 640;
  const [theme, setTheme] = useState<"light" | "dark">(() =>
    document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light"
  );
  useEffect(() => {
    const onResize = () => setViewportWidth(window.innerWidth);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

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

  // Queries (heavy tab-exclusive endpoints gated by activeTab to prevent drop-in teardown races)
  const regionsQuery = useQuery({
    queryKey: ["regions", seasonFilter],
    queryFn: () => api.regions(seasonFilter),
  });

  const activeRegionObj = regionsQuery.data?.find((r) => r.region_id === currentRegion);
  const isCurrentDynamic = Boolean(activeRegionObj?.is_dynamic);

  // Keep the previous result visible (dimmed) while parameters of the SAME region re-solve;
  // switching regions still shows a clean skeleton so data never leaks across basins.
  const sameRegionPlaceholder = <T,>(prev: T | undefined, prevQuery?: { queryKey: readonly unknown[] }) =>
    prevQuery?.queryKey?.[1] === currentRegion ? prev : undefined;

  const forecastQuery = useQuery({
    queryKey: ["forecast", currentRegion, request.water_drop_cm, seasonFilter, forecastDate],
    queryFn: () => api.forecast(currentRegion, request.water_drop_cm, seasonFilter, forecastDate),
    placeholderData: sameRegionPlaceholder,
  });

  const rerouteQuery = useQuery({
    queryKey: ["reroute", currentRegion, request, seasonFilter],
    queryFn: () => api.reroute(currentRegion, request, seasonFilter),
    placeholderData: sameRegionPlaceholder,
  });

  const cfQuery = useQuery({
    queryKey: ["counterfactuals", currentRegion, request],
    queryFn: () => api.counterfactuals(currentRegion, request),
    enabled: activeTab === "reroute",
  });

  const compareQuery = useQuery({
    queryKey: ["compare2026", currentRegion],
    queryFn: () => api.compare2026(currentRegion),
    enabled: activeTab === "compare" || activeTab === "contract" || !isCurrentDynamic,
  });

  const contractQuery = useQuery({
    queryKey: ["exportContract", currentRegion, request],
    queryFn: () => api.exportContract(currentRegion, request),
    enabled: activeTab === "contract",
    placeholderData: sameRegionPlaceholder,
  });

  const provenanceQuery = useQuery({
    queryKey: ["provenance"],
    queryFn: () => api.getProvenance(),
    staleTime: 300_000,
    retry: false,
  });

  const dockRefreshing =
    (activeTab === "forecast" && forecastQuery.isPlaceholderData) ||
    (activeTab === "reroute" && rerouteQuery.isPlaceholderData) ||
    (activeTab === "contract" && contractQuery.isPlaceholderData);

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
      s.delivered_tons - s.lighterage_tons - s.winter_road_tons - s.aviation_tons - (s.deferred_tons ?? 0)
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
    setForecastDate(null);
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
      setGlobeDockPeek(true);
    },
    [dockOpen]
  );

  /** A rift, port or vessel picked on the map opens the inspector on its navigation windows. */
  const handleMapSelectNode = useCallback((node: ForecastNode) => {
    setSelectedNodeId(node.node_id);
    setActiveTab("windows");
    setDockOpen(true);
    setGlobeDockPeek(true);
  }, []);

  const handleMapSelectVehicle = useCallback(() => {
    setActiveTab("windows");
    setDockOpen(true);
    setGlobeDockPeek(true);
  }, []);

  const handleSeasonFilterChange = useCallback((next: SeasonFilter) => {
    setSeasonFilter(next);
    setSeasonIndex(5);
  }, []);

  const handleSelectTab = useCallback((tab: DockTab) => {
    setActiveTab(tab);
    if (!dockOpen) setDockOpen(true);
    setGlobeDockPeek(true);
    if (tab === "reroute" || tab === "stress") setMapMode("plan");
    if (tab === "compare") setMapMode("diff");
  }, [dockOpen]);

  const handleDropInLoaded = useCallback(
    (res: DropInRegionResponse) => {
      // Seed React Query caches directly from drop-in payload to avoid firing redundant parallel MILP requests
      if (res.region_summary) {
        queryClient.setQueryData<typeof regionsQuery.data>(["regions", seasonFilter], (prev) => {
          const list = prev ?? [];
          const filtered = list.filter((r) => r.region_id !== res.region_id);
          return [...filtered, res.region_summary];
        });
      }
      if (res.forecast) {
        queryClient.setQueryData(["forecast", res.region_id, 0, "all", null], res.forecast);
        if (request.water_drop_cm === 0) {
          queryClient.setQueryData(["forecast", res.region_id, request.water_drop_cm, seasonFilter, null], res.forecast);
        }
      }
      if (res.plan) {
        queryClient.setQueryData(["reroute", res.region_id, DEFAULT_REQUEST, "all"], res.plan);
        const isDefaultReq =
          request.water_drop_cm === 0 &&
          request.early_warning_days === 14 &&
          request.storm_disruption &&
          request.allow_lighterage &&
          request.allow_winter_road &&
          request.scenario === "baseline" &&
          seasonFilter === "all";
        if (isDefaultReq) {
          queryClient.setQueryData(["reroute", res.region_id, request, seasonFilter], res.plan);
        }
      }
      void queryClient.invalidateQueries({ queryKey: ["regions"] });
      setCurrentRegion(res.region_id);
      setForecastDate(null);
      setActiveTab("forecast");
      setSelectedNodeId(null);
      setDockOpen(true);
      setDropInToast({
        regionId: res.region_id,
        message: `Бассейн «${res.short_name || res.region_name}» загружен без правки кода за ${fmt(res.solve_time_ms)} мс`,
      });
    },
    [queryClient, request, seasonFilter]
  );

  const handleDropInRemoved = useCallback(
    (rid: string) => {
      void queryClient.invalidateQueries({ queryKey: ["regions"] });
      if (currentRegion === rid) {
        setCurrentRegion("yakutia_2026");
        setForecastDate(null);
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

  const activeSentinelAvailable =
    forecastQuery.data?.sentinel_available ??
    activeRegionObj?.sentinel_available ??
    Boolean(forecastQuery.data?.nodes.some((n) => n.hydropost_status?.includes("SENTINEL")));
  const periodsCount = forecastQuery.data?.nodes[0]?.timeline.length ?? 6;
  const safeSeasonIndex = Math.max(0, Math.min(seasonIndex, Math.max(0, periodsCount - 1)));

  const dynamicRegions = useMemo(
    () => (regionsQuery.data ?? []).filter((r) => r.is_dynamic),
    [regionsQuery.data]
  );

  const handleToggleDock = useCallback(() => {
    if (globeView) {
      // On the globe the button peeks / hides the dock without touching the saved preference
      if (!dockOpen) {
        setDockOpen(true);
        setGlobeDockPeek(true);
      } else {
        setGlobeDockPeek((v) => !v);
      }
      return;
    }
    setDockOpen((v) => !v);
  }, [globeView, dockOpen]);
  const handleOpenDropIn = useCallback(() => setDropInOpen(true), []);
  const handleCloseDropIn = useCallback(() => setDropInOpen(false), []);
  const handleCloseQuickJump = useCallback(() => setQuickJumpOpen(false), []);

  const handleTabKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      const idx = DOCK_TAB_ORDER.indexOf(activeTab);
      if (idx < 0) return;
      let nextIdx = -1;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % DOCK_TAB_ORDER.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + DOCK_TAB_ORDER.length) % DOCK_TAB_ORDER.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = DOCK_TAB_ORDER.length - 1;
      if (nextIdx >= 0) {
        e.preventDefault();
        const nextTab = DOCK_TAB_ORDER[nextIdx];
        handleSelectTab(nextTab);
        document.getElementById(`dock-tab-${nextTab}`)?.focus();
      }
    },
    [activeTab, handleSelectTab]
  );

  const isDefaultRequest =
    request.water_drop_cm === DEFAULT_REQUEST.water_drop_cm &&
    request.early_warning_days === DEFAULT_REQUEST.early_warning_days &&
    request.storm_disruption === DEFAULT_REQUEST.storm_disruption &&
    request.allow_lighterage === DEFAULT_REQUEST.allow_lighterage &&
    request.allow_winter_road === DEFAULT_REQUEST.allow_winter_road &&
    request.scenario === DEFAULT_REQUEST.scenario &&
    seasonFilter === "all";

  const execStrip = useMemo(() => {
    const planSummary = rerouteQuery.data?.summary ?? null;
    const planDiag = rerouteQuery.data?.solver_diagnostics ?? null;
    const fc = forecastQuery.data ?? null;
    const cmp = compareQuery.data ?? null;

    const cat1Pct =
      planSummary?.cat1_timely_pre_freeze_pct != null && Number.isFinite(planSummary.cat1_timely_pre_freeze_pct)
        ? planSummary.cat1_timely_pre_freeze_pct
        : planSummary?.cat1_completion_pct != null && Number.isFinite(planSummary.cat1_completion_pct)
          ? planSummary.cat1_completion_pct
          : null;
    const groundings = planDiag?.groundings_count ?? planSummary?.groundings_count ?? 0;

    const hasStatusQuo = cmp?.status_quo_2026 != null;
    const usePrecomputedBaseline =
      isDefaultRequest &&
      hasStatusQuo &&
      cmp?.deltas?.baseline_cost_saving_mln_rub != null &&
      Number.isFinite(cmp.deltas.baseline_cost_saving_mln_rub);

    const totalCost = usePrecomputedBaseline
      ? (cmp.baseline_scenario?.summary?.total_cost_mln_rub ??
        cmp.scenario_runs?.baseline?.total_cost_mln_rub ??
        planSummary?.total_cost_mln_rub ??
        null)
      : planSummary?.total_cost_mln_rub != null && Number.isFinite(planSummary.total_cost_mln_rub)
        ? planSummary.total_cost_mln_rub
        : null;

    const baseCompareCost =
      cmp?.status_quo_2026?.total_cost_mln_rub != null && Number.isFinite(cmp.status_quo_2026.total_cost_mln_rub)
        ? cmp.status_quo_2026.total_cost_mln_rub
        : cmp?.as_was_2026?.estimated_total_cost_mln_rub != null &&
            Number.isFinite(cmp.as_was_2026.estimated_total_cost_mln_rub)
          ? cmp.as_was_2026.estimated_total_cost_mln_rub
          : null;

    const savingVs2026 = usePrecomputedBaseline
      ? Number(cmp.deltas.baseline_cost_saving_mln_rub.toFixed(1))
      : totalCost != null && baseCompareCost != null
        ? Number((baseCompareCost - totalCost).toFixed(1))
        : null;

    const aviaFlights = usePrecomputedBaseline
      ? (cmp.baseline_scenario?.summary?.aviation_flights_count ??
        cmp.scenario_runs?.baseline?.aviation_flights ??
        planSummary?.aviation_flights_count ??
        null)
      : planSummary?.aviation_flights_count != null && Number.isFinite(planSummary.aviation_flights_count)
        ? planSummary.aviation_flights_count
        : null;
    const factFlights =
      cmp?.status_quo_2026?.aviation_flights != null && Number.isFinite(cmp.status_quo_2026.aviation_flights)
        ? cmp.status_quo_2026.aviation_flights
        : cmp?.as_was_2026?.emergency_aviation_flights != null &&
            Number.isFinite(cmp.as_was_2026.emergency_aviation_flights)
          ? cmp.as_was_2026.emergency_aviation_flights
          : null;

    const riskPct =
      fc?.overall_disruption_probability != null && Number.isFinite(fc.overall_disruption_probability)
        ? Math.round(fc.overall_disruption_probability * 100)
        : null;
    const deadGapDays =
      fc?.dead_gap_days != null && Number.isFinite(fc.dead_gap_days) ? fc.dead_gap_days : null;

    return {
      cat1Pct,
      groundings,
      totalCost,
      savingVs2026,
      aviaFlights,
      factFlights,
      hasStatusQuo,
      riskPct,
      riskLevel: fc?.overall_risk_level ?? null,
      deadGapDays,
    };
  }, [rerouteQuery.data, forecastQuery.data, compareQuery.data, isDefaultRequest]);

  const windowsNode = useMemo(() => {
    const nodes = forecastQuery.data?.nodes ?? [];
    return (
      nodes.find((n) => n.node_id === selectedNodeId) ??
      [...nodes].sort((a, b) => b.disruption_probability - a.disruption_probability)[0] ??
      null
    );
  }, [forecastQuery.data, selectedNodeId]);
  const windowsRisk = rerouteQuery.data?.risk_profile?.find((r) => r.node_id === windowsNode?.node_id) ?? null;
  const liveShiftCm = effectiveFlowSnapshot?.isLiveOverride ? (effectiveFlowSnapshot.depthShiftCm ?? 0) : 0;
  const overlayRight = dockVisible && wideViewport ? getInspectorWidth(viewportWidth) + INSPECTOR_GAP : 0;
  const flightsDelta =
    execStrip.aviaFlights != null && execStrip.factFlights != null ? execStrip.aviaFlights - execStrip.factFlights : null;

  return (
    <div
      className={`shell hud-shell ${!dockVisible ? "dock-collapsed" : ""} ${globeView ? "globe-view" : ""}`}
      style={{ ["--map-overlay-right" as string]: `${overlayRight}px` }}
    >
      <ArcticMap
        regions={regionsQuery.data ?? []}
        currentRegion={currentRegion}
        onSelectRegion={handleSelectRegion}
        forecast={forecastQuery.data ?? null}
        selectedNodeId={selectedNodeId}
        onSelectNode={handleMapSelectNode}
        onSelectVehicle={handleMapSelectVehicle}
        horizonDay={horizonDay}
        onHorizonDayChange={setHorizonDay}
        overlayRight={overlayRight}
        mapMode={mapMode}
        onMapModeChange={setMapMode}
        seasonFilter={seasonFilter}
        onSeasonFilterChange={handleSeasonFilterChange}
        seasonIndex={safeSeasonIndex}
        onSeasonIndexChange={setSeasonIndex}
        theme={theme}
        onToggleTheme={toggleTheme}
        onProjectionChange={handleProjectionChange}
        allowLighterage={request.allow_lighterage}
        allowWinterRoad={request.allow_winter_road}
        onOpenDropIn={handleOpenDropIn}
        flowSnapshot={effectiveFlowSnapshot}
        factAviationFlights={execStrip.factFlights}
        onResetFlowOverride={handleResetFlowOverride}
      />

      {dropInToast && (
        <div className="dropin-toast" role="status" aria-live="polite" data-testid="dropin-toast">
          <span className="dropin-toast-icon" aria-hidden="true">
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
            <X size={13} aria-hidden="true" />
          </button>
        </div>
      )}

      {!dockVisible && (
        <button
          type="button"
          className="dock-launcher kpi-pill floatingSurface"
          onClick={handleToggleDock}
          data-testid="inspector-kpi-pill"
          aria-label="Открыть инспектор: экономия, авиарейсы и посадки на мель"
        >
          <span className={`kpi-pill-val readout ${(execStrip.savingVs2026 ?? 0) > 0 ? "is-good" : ""}`}>
            {execStrip.savingVs2026 != null ? `${fmtSigned(execStrip.savingVs2026)} млн ₽` : "— млн ₽"}
          </span>
          <span className="kpi-pill-sep" aria-hidden="true" />
          <span className="kpi-pill-val readout">
            {flightsDelta != null ? `${fmtSigned(flightsDelta)} рейсов` : "— рейсов"}
          </span>
          <span className="kpi-pill-sep" aria-hidden="true" />
          <span className="kpi-pill-val readout">{execStrip.groundings} мелей</span>
          <ChevronLeft size={15} className="kpi-pill-chevron" aria-hidden="true" />
        </button>
      )}

      <aside
        className="panel-dock floatingSurface"
        aria-label="Инспектор диспетчера"
        aria-hidden={!dockVisible ? true : undefined}
        inert={!dockVisible ? true : undefined}
      >
        <div className="dock-header">
          <div className="dock-header-stack">
            <div className="dock-title-group">
              <span className="dock-region-title">
                {activeRegionObj?.name ?? "Загрузка региона..."}
              </span>
              <button
                type="button"
                className="insp-close"
                onClick={handleToggleDock}
                title="Свернуть панель"
                aria-label="Свернуть панель"
              >
                <PanelRightClose size={16} aria-hidden="true" />
              </button>
            </div>
            <div className="dock-meta-row">
              {activeRegionObj ? (
                <span className="dock-plan-meta tabular-nums">
                  <span>План {fmt(activeRegionObj.planned_tons / 1000)} тыс. т</span>
                  <span className={`badge badge-${activeRegionObj.provenance}`}>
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
                <Command size={11} aria-hidden="true" />
                <span className="mono">Ctrl+K</span>
              </button>
            </div>
          </div>

          {/* At-a-Glance Executive Pipeline Summary Strip */}
          <div className="exec-kpi-strip" data-testid="exec-kpi-strip" aria-label="Сводные показатели конвейера 411-ФЗ">
            <div className="exec-kpi-cell">
              <span className="exec-kpi-label">Кат. 1 (411-ФЗ)</span>
              <span className="exec-kpi-val tabular-nums ok">
                {execStrip.cat1Pct != null ? `${fmt(execStrip.cat1Pct)}%` : "—"}
              </span>
              <span className="exec-kpi-sub tabular-nums">
                {execStrip.groundings} посадок · MILP
              </span>
            </div>
            <div className="exec-kpi-cell">
              <span className="exec-kpi-label">План / Экономия</span>
              <span className="exec-kpi-val tabular-nums">
                {execStrip.totalCost != null ? `${fmt(execStrip.totalCost)} млн ₽` : "—"}
              </span>
              <span className="exec-kpi-sub tabular-nums">
                {execStrip.savingVs2026 != null
                  ? `${execStrip.hasStatusQuo ? "к SQ" : "к 2026"}: ${fmtSigned(execStrip.savingVs2026)} млн`
                  : "Расчёт HiGHS"}
              </span>
            </div>
            <div className="exec-kpi-cell">
              <span className="exec-kpi-label">Авиамост</span>
              <span
                className={`exec-kpi-val tabular-nums ${
                  execStrip.aviaFlights != null && execStrip.factFlights != null && execStrip.aviaFlights < execStrip.factFlights
                    ? "ok"
                    : ""
                }`}
              >
                {execStrip.aviaFlights != null ? `${execStrip.aviaFlights} р.` : "—"}
              </span>
              <span className="exec-kpi-sub tabular-nums">
                {execStrip.factFlights != null
                  ? `${execStrip.hasStatusQuo ? "SQ" : "2026"}: ${execStrip.factFlights} р.`
                  : "резерв Ан-26"}
              </span>
            </div>
            <div className="exec-kpi-cell">
              <span className="exec-kpi-label">Риск / Зазор</span>
              <span
                className={`exec-kpi-val tabular-nums ${
                  execStrip.riskLevel === "CRITICAL" ? "danger" : execStrip.riskLevel === "HIGH" ? "warn" : ""
                }`}
              >
                {execStrip.riskPct != null ? `${execStrip.riskPct}%` : "—"}
              </span>
              <span className="exec-kpi-sub tabular-nums">
                {execStrip.deadGapDays != null ? `зазор ${execStrip.deadGapDays} сут` : "горизонт 14с"}
              </span>
            </div>
          </div>

          <div
            ref={dockTabsRef}
            className="dock-tabs"
            role="tablist"
            aria-label="Этапы диспетчерского конвейера"
            onKeyDown={handleTabKeyDown}
          >
            <button
              id="dock-tab-windows"
              type="button"
              role="tab"
              aria-selected={activeTab === "windows"}
              data-tab="windows"
              className={`dock-tab ${activeTab === "windows" ? "active" : ""}`}
              onClick={() => handleSelectTab("windows")}
            >
              Окна
            </button>
            <button
              id="dock-tab-forecast"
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
              id="dock-tab-reroute"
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
              id="dock-tab-stress"
              type="button"
              role="tab"
              aria-selected={activeTab === "stress"}
              data-tab="stress"
              className={`dock-tab dock-tab-stress ${activeTab === "stress" ? "active" : ""}`}
              onClick={() => handleSelectTab("stress")}
            >
              <Flame size={12} aria-hidden="true" /> Стресс-тест
            </button>
            <button
              id="dock-tab-compare"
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
              id="dock-tab-contract"
              type="button"
              role="tab"
              aria-selected={activeTab === "contract"}
              data-tab="contract"
              className={`dock-tab ${activeTab === "contract" ? "active" : ""}`}
              onClick={() => handleSelectTab("contract")}
            >
              Контракт
            </button>
            <span ref={tabIndicatorRef} className="dock-tab-indicator" aria-hidden="true" />
          </div>
        </div>

        <div
          className="dock-scroll"
          role="tabpanel"
          aria-labelledby={`dock-tab-${activeTab}`}
          aria-busy={dockRefreshing}
          data-refreshing={dockRefreshing ? "true" : undefined}
        >
          {activeTab === "windows" &&
            (forecastQuery.data && windowsNode && rerouteQuery.data ? (
              <div className="insp-windows">
                <div className="insp-node-chips" role="group" aria-label="Проблемный участок">
                  {forecastQuery.data.nodes.map((n) => (
                    <button
                      key={n.node_id}
                      type="button"
                      className={`insp-chip ${n.node_id === windowsNode.node_id ? "is-active" : ""}`}
                      aria-pressed={n.node_id === windowsNode.node_id}
                      onClick={() => setSelectedNodeId(n.node_id)}
                    >
                      <span className={`insp-chip-dot risk-${n.risk_level}`} aria-hidden="true" />
                      {n.node_name.split("/")[0].split("(")[0].trim()}
                    </button>
                  ))}
                </div>
                <PassabilityMatrix
                  node={windowsNode}
                  risk={windowsRisk}
                  asOf={forecastQuery.data.as_of_date ?? null}
                  day={horizonDay}
                  shiftCm={liveShiftCm}
                  onDayChange={setHorizonDay}
                />
                <DecisionPassport411 node={windowsNode} plan={rerouteQuery.data} forecast={forecastQuery.data} />
              </div>
            ) : forecastQuery.isError && !forecastQuery.data ? (
              <PanelError
                title="Не удалось загрузить гидропрогноз"
                detail={forecastQuery.error instanceof Error ? forecastQuery.error.message : undefined}
                onRetry={() => void forecastQuery.refetch()}
              />
            ) : (
              <PanelSkeleton label="Загрузка окон навигации" />
            ))}

          {activeTab === "forecast" &&
            (forecastQuery.isError && !forecastQuery.data ? (
              <PanelError
                title="Не удалось загрузить гидропрогноз"
                detail={forecastQuery.error instanceof Error ? forecastQuery.error.message : undefined}
                onRetry={() => void forecastQuery.refetch()}
              />
            ) : forecastQuery.data ? (
              <>
              {forecastQuery.isError && <RefetchErrorBanner onRetry={() => void forecastQuery.refetch()} />}
              <ForecastPanel
                forecast={forecastQuery.data}
                riskProfiles={rerouteQuery.data?.risk_profile ?? []}
                selectedNodeId={selectedNodeId}
                onSelectNode={handleSelectNode}
                seasonIndex={safeSeasonIndex}
                onSeasonIndexChange={setSeasonIndex}
                waterDropCm={request.water_drop_cm}
                selectedDate={forecastDate}
                onSelectDate={setForecastDate}
              />
              </>
            ) : (
              <PanelSkeleton label="Загрузка гидропрогноза" />
            ))}

          {activeTab === "reroute" &&
            (rerouteQuery.isError && !rerouteQuery.data ? (
              <PanelError
                title="Не удалось рассчитать план HiGHS MILP"
                detail={rerouteQuery.error instanceof Error ? rerouteQuery.error.message : undefined}
                onRetry={() => {
                  void rerouteQuery.refetch();
                  void cfQuery.refetch();
                }}
              />
            ) : rerouteQuery.data ? (
              <>
              {rerouteQuery.isError && <RefetchErrorBanner onRetry={() => void rerouteQuery.refetch()} />}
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
              </>
            ) : (
              <PanelSkeleton label="Расчёт плана корректировки 411-ФЗ" />
            ))}

          {activeTab === "stress" && (
            <StressTestPanel
              regionId={currentRegion}
              regionName={activeRegionObj?.name ?? currentRegion}
              scenario={request.scenario}
              onChangeScenario={() =>
                setRequest((prev) => ({
                  ...prev,
                  scenario: "baseline",
                  early_warning_days: Math.min(prev.early_warning_days, 14),
                }))
              }
              onSwitchRegion={handleSelectRegion}
              selectedNodeId={selectedNodeId}
              onFlowChange={setActiveStressFlow}
              externalResetNonce={stressResetNonce}
            />
          )}

          {activeTab === "compare" &&
            (compareQuery.isError && !compareQuery.data ? (
              <PanelError
                title="Не удалось загрузить ретроспективу 2026"
                detail={compareQuery.error instanceof Error ? compareQuery.error.message : undefined}
                onRetry={() => void compareQuery.refetch()}
              />
            ) : compareQuery.data ? (
              <>
              {compareQuery.isError && <RefetchErrorBanner onRetry={() => void compareQuery.refetch()} />}
              <ComparePanel
                compare={compareQuery.data}
                sentinelAvailable={activeSentinelAvailable}
              />
              </>
            ) : (
              <PanelSkeleton label="Загрузка ретроспективы 2026" />
            ))}

          {activeTab === "contract" &&
            (contractQuery.isError && !contractQuery.data ? (
              <PanelError
                title="Не удалось загрузить контракт Shadow Mode"
                detail={contractQuery.error instanceof Error ? contractQuery.error.message : undefined}
                onRetry={() => void contractQuery.refetch()}
              />
            ) : contractQuery.data ? (
              <>
              {contractQuery.isError && <RefetchErrorBanner onRetry={() => void contractQuery.refetch()} />}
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
              </>
            ) : (
              <PanelSkeleton label="Загрузка контракта данных" />
            ))}
        </div>
      </aside>

      <QuickJumpModal
        open={quickJumpOpen}
        onClose={handleCloseQuickJump}
        regions={regionsQuery.data ?? []}
        nodes={forecastQuery.data?.nodes ?? []}
        onSelectRegion={handleSelectRegion}
        onSelectNode={handleSelectNode}
        onSelectTab={handleSelectTab}
        onApplyPreset={handleApplyPreset}
        onOpenDropIn={handleOpenDropIn}
      />

      <DropInRegionModal
        open={dropInOpen}
        onClose={handleCloseDropIn}
        dynamicRegions={dynamicRegions}
        onLoaded={handleDropInLoaded}
        onSelectRegion={handleSelectRegion}
        onRemoved={handleDropInRemoved}
      />
    </div>
  );
}
