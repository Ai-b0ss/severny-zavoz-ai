import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { keepPreviousData, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { MotionConfig, motion } from "motion/react";
import { api, cleanNodeShort, setCachedOpsStorageReady, type RerouteRequest } from "./api/client";
import { OpsApiError, opsApi, type ServerAlert, type ServerAlertStatus } from "./api/ops";
import { ArcticMap, type MapAlertPin, type MapCompareMode, type MapControls, type MapFlowSnapshot, type MapLayerMode } from "./components/ArcticMap";
import { GeoBrief, GeoLegend, GeoTimeline, GeoTopBar, type RiverBrief } from "./components/geo/GeoOverlay";
import { SideNav, HQ_TAB_META } from "./components/shell/SideNav";
import { OverviewTab } from "./components/hq/OverviewTab";
import { AlertsTab } from "./components/hq/AlertsTab";
import { ForecastTab } from "./components/hq/ForecastTab";
import { OptimizationTab } from "./components/hq/OptimizationTab";
import { MonitoringTab } from "./components/hq/MonitoringTab";
import { RetroTab } from "./components/hq/RetroTab";
import { JournalTab } from "./components/hq/JournalTab";
import { OpsContext, type OpsContextValue, type OptimizationTarget, type RegionBundle } from "./ops/context";
import { humanizeCodes } from "./ops/labels";
import {
  RIVERS,
  RIVER_REGION_IDS,
  alertActiveOn,
  deriveAlerts,
  loadAlertStates,
  loadJournal,
  buildScrubberView,
  mapParamsAt,
  type ScrubberPayload,
  newId,
  nodeStateAt,
  readUrlState,
  riverByKey,
  saveAlertStates,
  saveJournal,
  segmentAt,
  worstRisk,
  writeUrlState,
  type AlertLifecycle,
  type AlertStateMap,
  type HqTab,
  type LocalJournalEntry,
  type OpsAlert,
  type RiskStatus,
  type RiverFilter,
  type RiverKey,
  type View,
} from "./ops/model";

/** Plan of the system: the same default request the optimiser precomputes (fixed 14-day horizon). */
const DEFAULT_REQUEST: RerouteRequest = {
  water_drop_cm: 0,
  early_warning_days: 14,
  storm_disruption: true,
  allow_lighterage: true,
  allow_winter_road: true,
  scenario: "baseline",
};

const TABS: Record<HqTab, () => React.JSX.Element> = {
  overview: OverviewTab,
  alerts: AlertsTab,
  forecast: ForecastTab,
  optimization: OptimizationTab,
  monitoring: MonitoringTab,
  retro: RetroTab,
  journal: JournalTab,
};

const LIFECYCLE_FROM_SERVER: Record<ServerAlertStatus, AlertLifecycle> = {
  detected: "detected",
  reviewed: "reviewed",
  decision_made: "decided",
  resolved: "resolved",
};
const LIFECYCLE_TO_SERVER: Record<AlertLifecycle, ServerAlertStatus> = {
  detected: "detected",
  reviewed: "reviewed",
  decided: "decision_made",
  resolved: "resolved",
};
const SEVERITY_FROM_SERVER: Record<string, OpsAlert["severity"]> = { CRITICAL: "critical", HIGH: "high", MEDIUM: "warn", LOW: "warn", UNKNOWN: "warn" };

/** Server alert → the alert shape the map and the HQ already render (same alert_id everywhere). */
function fromServerAlert(a: ServerAlert): OpsAlert {
  return {
    id: a.alert_id,
    kind: a.type,
    severity: SEVERITY_FROM_SERVER[a.severity] ?? "warn",
    title: humanizeCodes(a.title),
    detail: humanizeCodes(a.description),
    regionId: a.region_id,
    river: a.river,
    nodeId: a.node_id,
    nodeName: a.title.includes(":") ? cleanNodeShort(a.title.split(":").slice(1).join(":").trim()) : null,
    lon: a.geo ? a.lon : null,
    lat: a.geo ? a.lat : null,
    validFrom: a.first_as_of_date,
    validTo: a.last_as_of_date,
    source: "Сервер штаба",
    provenance: "MODEL",
  };
}

const errText = (e: unknown) => (e instanceof Error ? e.message : e ? String(e) : null);

export function App() {
  const initial = useRef(readUrlState()).current;
  const [view, setView] = useState<View>(initial.view);
  const [geoMounted, setGeoMounted] = useState<boolean>(initial.view === "geo");
  useEffect(() => {
    if (view === "geo") setGeoMounted(true);
  }, [view]);
  const [tab, setTabState] = useState<HqTab>(initial.tab);
  const [filter, setFilterState] = useState<RiverFilter>(initial.region);
  const [date, setDateState] = useState<string | null>(initial.date);
  const [navCollapsed, setNavCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem("sz-nav-collapsed") === "1" || window.innerWidth < 900;
    } catch {
      return false;
    }
  });
  const [mapRegion, setMapRegion] = useState<string>(riverByKey(initial.region)?.regionId ?? RIVERS[0].regionId);
  const [mapMode, setMapMode] = useState<MapCompareMode>("plan");
  const [mapLayer, setMapLayer] = useState<MapLayerMode>("milp_flows");
  const [projection, setProjection] = useState<"globe" | "mercator">("globe");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [localAlertStates, setAlertStates] = useState<AlertStateMap>(() => loadAlertStates());
  const [journal, setJournal] = useState<LocalJournalEntry[]>(() => loadJournal());
  const [optimizationTarget, setOptimizationTarget] = useState<OptimizationTarget | null>(null);
  const [focusAlertId, setFocusAlertId] = useState<string | null>(null);
  const [focusNodeId, setFocusNodeId] = useState<string | null>(null);
  const [pendingFly, setPendingFly] = useState<{ kind: "bounds"; bounds: [[number, number], [number, number]] } | { kind: "point"; lon: number; lat: number } | null>(null);
  const mapControls = useRef<MapControls | null>(null);
  const [theme, setTheme] = useState<"light" | "dark">(() =>
    document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light"
  );

  /* ---------------------------------------------------------------- data */

  const [storageProbe, setStorageProbe] = useState<boolean | null>(null);
  const regionsQuery = useQuery({ queryKey: ["regions", "all"], queryFn: () => api.regions("all") });
  const healthQuery = useQuery({ queryKey: ["health"], queryFn: () => api.health(), staleTime: 300_000, retry: false });
  const regions = regionsQuery.data ?? [];
  const healthStorageReady =
    typeof healthQuery.data?.ops_storage_ready === "boolean" ? healthQuery.data.ops_storage_ready : null;
  const opsStorageReady = healthStorageReady ?? storageProbe;
  const reportOpsStorageReady = useCallback((ready: boolean) => {
    setCachedOpsStorageReady(ready);
    setStorageProbe(ready);
  }, []);

  const ids = RIVER_REGION_IDS;
  const forecastQs = useQueries({ queries: ids.map((rid) => ({ queryKey: ["ops-forecast", rid], queryFn: () => api.forecast(rid, 0, "all") })) });
  const scrubberQs = useQueries({ queries: ids.map((rid) => ({ queryKey: ["ops-scrubber", rid], queryFn: () => api.forecastScrubber(rid), staleTime: 300_000 })) });
  const planQs = useQueries({ queries: ids.map((rid) => ({ queryKey: ["ops-plan", rid], queryFn: () => api.reroute(rid, DEFAULT_REQUEST, "all"), staleTime: 300_000 })) });
  const compareQs = useQueries({ queries: ids.map((rid) => ({ queryKey: ["ops-compare", rid], queryFn: () => api.compare2026(rid), staleTime: 300_000 })) });
  const queryClient = useQueryClient();
  // HQ server storage (PostgreSQL): gated on /api/health ops_storage_ready so standalone offline mode emits 0 HTTP 503s.
  const auditQuery = useQuery({
    queryKey: ["ops-audit"],
    queryFn: () => opsApi.audit(200),
    enabled: opsStorageReady === true,
    retry: false,
    staleTime: 15_000,
    refetchInterval: (q) => (q.state.status === "success" ? 30_000 : false),
  });
  const serverReady = opsStorageReady === true && auditQuery.isSuccess;
  const provenanceQuery = useQuery({ queryKey: ["provenance"], queryFn: () => api.getProvenance(), staleTime: 300_000, retry: false });

  const bundles = useMemo<Record<string, RegionBundle>>(() => {
    const out: Record<string, RegionBundle> = {};
    ids.forEach((rid, i) => {
      const fq = forecastQs[i];
      const firstErr = [fq, scrubberQs[i], planQs[i], compareQs[i]].map((q) => errText(q.error)).find(Boolean) ?? null;
      out[rid] = {
        regionId: rid,
        region: regions.find((r) => r.region_id === rid),
        forecast: fq.data,
        scrubber: buildScrubberView(scrubberQs[i].data as ScrubberPayload | null | undefined, fq.data),
        plan: planQs[i].data,
        compare: compareQs[i].data,
        journal: undefined,
        loading: fq.isLoading || scrubberQs[i].isLoading || planQs[i].isLoading,
        error: firstErr,
        forecastUpdatedAt: fq.dataUpdatedAt,
        refetchForecast: async () => {
          const r = await fq.refetch({ throwOnError: true });
          return r;
        },
        refetchJournal: () => queryClient.invalidateQueries({ queryKey: ["ops-audit"] }),
      };
    });
    return out;
  }, [ids, regions, forecastQs, scrubberQs, planQs, compareQs, queryClient]);

  const derivedAlerts = useMemo<OpsAlert[]>(
    () => ids.flatMap((rid) => deriveAlerts(rid, bundles[rid]?.forecast, bundles[rid]?.scrubber, bundles[rid]?.plan)),
    [ids, bundles]
  );

  // Default date: the forecast issue date of the river in focus (never "today" outside the data)
  useEffect(() => {
    if (date) return;
    const asOf = bundles[mapRegion]?.scrubber?.as_of_date;
    if (asOf) setDateState(asOf);
  }, [date, bundles, mapRegion]);

  /* ---------------------------------------------------------------- state sync */

  useEffect(() => {
    writeUrlState({ view, tab, region: filter, date });
  }, [view, tab, filter, date]);

  useEffect(() => {
    document.title =
      view === "geo"
        ? "Геоинформационный центр — Северный завоз AI"
        : `${HQ_TAB_META[tab].label} · Оперативный штаб — Северный завоз AI`;
  }, [view, tab]);

  useEffect(() => saveAlertStates(localAlertStates), [localAlertStates]);
  useEffect(() => saveJournal(journal), [journal]);
  useEffect(() => {
    try {
      localStorage.setItem("sz-nav-collapsed", navCollapsed ? "1" : "0");
    } catch {
      /* ignore */
    }
  }, [navCollapsed]);

  const addJournal = useCallback((e: Omit<LocalJournalEntry, "id" | "at" | "source">) => {
    setJournal((prev) => [...prev, { ...e, id: newId(), at: new Date().toISOString(), source: "local" }]);
  }, []);

  const serverAlertByIdRef = useRef<Map<string, ServerAlert>>(new Map());
  const refreshServerRef = useRef<() => void>(() => undefined);
  const [serverError, setServerError] = useState<string | null>(null);

  const setAlertStatus = useCallback(
    (alert: OpsAlert, status: AlertLifecycle, note?: string) => {
      const server = serverAlertByIdRef.current.get(alert.id);
      if (server) {
        // The server is the source of truth: walk the lifecycle forward one step at a time
        const order = ["detected", "reviewed", "decision_made", "resolved"] as const;
        const target = LIFECYCLE_TO_SERVER[status];
        void (async () => {
          setServerError(null);
          try {
            let cur = server;
            for (let i = order.indexOf(cur.status) + 1; i <= order.indexOf(target); i++) {
              const step = order[i];
              const reason =
                note?.trim() ||
                (step === "reviewed" ? "Принято в работу" : step === "decision_made" ? "Решение принято диспетчером" : "Ситуация устранена");
              cur = await opsApi.patchAlert(cur.alert_id, {
                status: step,
                expected_version: cur.version,
                reason,
                ...(step === "resolved" ? { confirm_resolution: true } : {}),
              });
            }
          } catch (e) {
            setServerError(e instanceof OpsApiError && e.code === "version_conflict" ? "Алерт уже изменён другим диспетчером, данные обновлены" : errText(e));
          } finally {
            refreshServerRef.current();
          }
        })();
        return;
      }
      setAlertStates((prev) => {
        const cur = prev[alert.id];
        if (cur?.status === status) return prev;
        const at = new Date().toISOString();
        return { ...prev, [alert.id]: { status, history: [...(cur?.history ?? []), { at, status, note }] } };
      });
      const labels: Record<AlertLifecycle, string> = { detected: "Обнаружен", reviewed: "Рассмотрен", decided: "Решение принято", resolved: "Устранён" };
      addJournal({ kind: "alert", regionId: alert.regionId, title: `Статус алерта: «${labels[status]}»`, detail: `${alert.title}${note ? ` · ${note}` : ""}` });
    },
    [addJournal]
  );

  const setFilter = useCallback((f: RiverFilter) => {
    setFilterState(f);
    const spec = riverByKey(f);
    if (spec) setMapRegion(spec.regionId);
  }, []);

  const setTab = useCallback((t: HqTab) => {
    setTabState(t);
    setView("hq");
  }, []);

  const showOnMap = useCallback((t: { lon: number | null; lat: number | null; regionId: string; river?: string | null }) => {
    setMapRegion(t.regionId);
    const spec = RIVERS.find((r) => r.river === t.river);
    if (spec) setFilterState(spec.key);
    setView("geo");
    if (t.lon != null && t.lat != null) setPendingFly({ kind: "point", lon: t.lon, lat: t.lat });
  }, []);

  const openOptimization = useCallback((t: OptimizationTarget) => {
    setOptimizationTarget({ ...t });
    setTabState("optimization");
    setView("hq");
  }, []);

  const onRiver = useCallback(
    (k: RiverKey) => {
      const spec = riverByKey(k)!;
      setFilter(k);
      setPendingFly({ kind: "bounds", bounds: spec.bounds });
    },
    [setFilter]
  );

  // Camera commands run after the map has taken the new region/visibility (child effects first)
  useEffect(() => {
    if (!pendingFly || view !== "geo" || !geoMounted) return;
    const t = window.setTimeout(() => {
      const ctl = mapControls.current;
      if (!ctl) return;
      if (pendingFly.kind === "bounds") ctl.flyToBounds(pendingFly.bounds);
      else ctl.flyToPoint(pendingFly.lon, pendingFly.lat);
      setPendingFly(null);
    }, 80);
    return () => window.clearTimeout(t);
  }, [pendingFly, view, geoMounted, mapRegion]);

  const toggleTheme = useCallback(() => {
    const next = theme === "light" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("sz-theme", next);
    } catch {
      /* ignore */
    }
    setTheme(next);
  }, [theme]);

  /* ---------------------------------------------------------------- map wiring */

  const mapBundle = bundles[mapRegion];
  const effectiveDate = date ?? mapBundle?.scrubber?.as_of_date ?? null;

  /* ---------------------------------------------------------------- HQ server: alerts, snapshot */

  const serverAlertsQuery = useQuery({
    queryKey: ["ops-alerts", effectiveDate],
    queryFn: () => opsApi.alerts(effectiveDate!),
    enabled: serverReady && Boolean(effectiveDate),
    placeholderData: keepPreviousData,
    retry: false,
  });
  const serverAlerts = serverReady ? serverAlertsQuery.data?.items ?? null : null;
  const serverAlertById = useMemo(() => new Map((serverAlerts ?? []).map((a) => [a.alert_id, a])), [serverAlerts]);
  const alerts = useMemo<OpsAlert[]>(() => (serverAlerts ? serverAlerts.map(fromServerAlert) : derivedAlerts), [serverAlerts, derivedAlerts]);
  // Lifecycle of server alerts comes from the server; the browser keeps it only for offline alerts
  const alertStates = useMemo<AlertStateMap>(() => {
    if (!serverAlerts) return localAlertStates;
    const out: AlertStateMap = {};
    for (const a of serverAlerts) {
      out[a.alert_id] = {
        status: LIFECYCLE_FROM_SERVER[a.status],
        history: (a.status_history ?? []).map((h) => ({ at: h.at ?? a.detected_at, status: LIFECYCLE_FROM_SERVER[h.status], note: h.reason ?? undefined })),
      };
    }
    return out;
  }, [serverAlerts, localAlertStates]);

  const snapshotRiver = filter === "all" ? null : riverByKey(filter) ?? null;
  const snapshotQuery = useQuery({
    queryKey: ["ops-snapshot", effectiveDate, snapshotRiver?.key ?? "all"],
    queryFn: () => opsApi.snapshot(effectiveDate!, snapshotRiver?.regionId ?? null, snapshotRiver?.river ?? null),
    enabled: serverReady && Boolean(effectiveDate),
    placeholderData: keepPreviousData,
    retry: false,
  });

  const refreshServer = useCallback(() => {
    for (const key of ["ops-audit", "ops-alerts", "ops-snapshot"]) void queryClient.invalidateQueries({ queryKey: [key] });
  }, [queryClient]);
  serverAlertByIdRef.current = serverAlertById;
  refreshServerRef.current = refreshServer;
  const mapParams = useMemo(
    () => (effectiveDate ? mapParamsAt(mapBundle?.forecast, mapBundle?.scrubber, effectiveDate) : { seasonIndex: 5, horizonDay: 0, noData: true }),
    [mapBundle?.forecast, mapBundle?.scrubber, effectiveDate]
  );
  const nodeRisk = useMemo(() => {
    const out: Record<string, RiskStatus> = {};
    for (const n of mapBundle?.forecast?.nodes ?? []) out[n.node_id] = effectiveDate ? nodeStateAt(n, mapBundle?.scrubber, effectiveDate).status : "unknown";
    return out;
  }, [mapBundle?.forecast, mapBundle?.scrubber, effectiveDate]);

  const riverStatus = useMemo(() => {
    const out = {} as Record<RiverKey, RiskStatus>;
    for (const r of RIVERS) {
      const b = bundles[r.regionId];
      const st = (b?.forecast?.nodes ?? []).filter((n) => n.river === r.river).map((n) => (effectiveDate ? nodeStateAt(n, b?.scrubber, effectiveDate).status : "unknown"));
      const known = st.filter((s) => s !== "unknown");
      out[r.key] = known.length ? worstRisk(known) : "unknown";
    }
    return out;
  }, [bundles, effectiveDate]);

  /** Start-screen brief: active alerts and the worst rift per river on the selected date. */
  const riverBrief = useMemo(() => {
    const out = {} as Record<RiverKey, RiverBrief>;
    for (const r of RIVERS) {
      const b = bundles[r.regionId];
      const states = (b?.forecast?.nodes ?? [])
        .filter((n) => n.river === r.river)
        .map((n) => ({ n, status: effectiveDate ? nodeStateAt(n, b?.scrubber, effectiveDate).status : ("unknown" as RiskStatus) }))
        .filter((x) => x.status !== "unknown");
      const worstStatus = states.length ? worstRisk(states.map((x) => x.status)) : null;
      const worst = worstStatus ? states.find((x) => x.status === worstStatus)! : null;
      out[r.key] = {
        alerts: effectiveDate
          ? alerts.filter((a) => a.river === r.river && alertActiveOn(a, effectiveDate) && alertStates[a.id]?.status !== "resolved").length
          : 0,
        worst: worst ? { name: cleanNodeShort(worst.n.node_name), status: worst.status } : null,
      };
    }
    return out;
  }, [bundles, alerts, alertStates, effectiveDate]);

  const alertPins = useMemo<MapAlertPin[]>(
    () =>
      effectiveDate
        ? alerts
            .filter((a) => a.regionId === mapRegion && a.lon != null && a.lat != null && alertActiveOn(a, effectiveDate) && alertStates[a.id]?.status !== "resolved")
            .sort((a, b) => ["critical", "high", "warn"].indexOf(a.severity) - ["critical", "high", "warn"].indexOf(b.severity))
            .map((a) => ({ id: a.id, lon: a.lon!, lat: a.lat!, severity: a.severity, title: a.title, detail: a.detail }))
        : [],
    [alerts, alertStates, mapRegion, effectiveDate]
  );

  const flowSnapshot = useMemo<MapFlowSnapshot | null>(() => {
    const plan = mapBundle?.plan;
    if (!plan) return null;
    const s = plan.summary;
    const byNode: NonNullable<MapFlowSnapshot["byNode"]> = {};
    for (const a of plan.actions) {
      byNode[a.node_id] ??= { riverTons: 0, lighterageTons: 0, winterRoadTons: 0, aviationTons: 0 };
      if (a.measure_type === "LIGHTERAGE") byNode[a.node_id].lighterageTons += a.tons;
      else if (a.measure_type === "WINTER_ROAD") byNode[a.node_id].winterRoadTons += a.tons;
      else if (a.measure_type === "AVIATION_LAST_RESORT") byNode[a.node_id].aviationTons += a.tons;
      else if (a.measure_type === "ACCELERATE_RIVER" || a.measure_type === "REALLOCATE_VESSEL") byNode[a.node_id].riverTons += a.tons;
    }
    return {
      source: "baseline",
      regionId: plan.region_id,
      labelRu: "План системы",
      isLiveOverride: false,
      riverTons: Math.max(0, s.delivered_tons - s.lighterage_tons - s.winter_road_tons - s.aviation_tons - (s.deferred_tons ?? 0)),
      lighterageTons: s.lighterage_tons,
      winterRoadTons: s.winter_road_tons,
      aviationTons: s.aviation_tons,
      aviationFlights: s.aviation_flights_count,
      deficitTons: s.unmet_tons ?? 0,
      byNode,
    };
  }, [mapBundle?.plan]);

  const openAlertCount = alerts.filter((a) => effectiveDate && alertActiveOn(a, effectiveDate) && alertStates[a.id]?.status !== "resolved").length;
  const activeSegment = effectiveDate ? segmentAt(mapBundle?.scrubber, effectiveDate) : null;
  const timelineDomains = useMemo(
    () =>
      (filter === "all" ? RIVER_REGION_IDS : [mapRegion]).map((rid) => ({
        label: bundles[rid]?.region?.short_name ?? rid,
        scrubber: bundles[rid]?.scrubber,
      })),
    [filter, mapRegion, bundles]
  );

  const ctx: OpsContextValue = {
    regions,
    bundles,
    provenance: provenanceQuery.data,
    opsStorageReady,
    reportOpsStorageReady,
    filter,
    setFilter,
    date: effectiveDate,
    setDate: setDateState,
    tab,
    setTab,
    alerts,
    alertStates,
    setAlertStatus,
    journal,
    addJournal,
    showOnMap,
    openOptimization,
    optimizationTarget,
    focusAlertId,
    setFocusAlertId,
    focusNodeId,
    setFocusNodeId,
    server: {
      ready: serverReady,
      snapshot: snapshotQuery.data ?? null,
      audit: auditQuery.data?.items ?? [],
      error: serverError,
      refresh: refreshServer,
    },
  };

  const TabView = TABS[tab];

  return (
    <OpsContext.Provider value={ctx}>
      <div className={`app-shell view-${view}`} data-view={view} data-tab={tab}>
        <SideNav
          view={view}
          tab={tab}
          collapsed={navCollapsed}
          onToggle={() => setNavCollapsed((v) => !v)}
          onView={setView}
          onTab={setTab}
          openAlerts={openAlertCount}
        />
        <main className="app-main">
          <section className="geo-view shell hud-shell" aria-label="Геоинформационный центр" aria-hidden={view !== "geo"} inert={view !== "geo" ? true : undefined}>
            {geoMounted && (
              <ArcticMap
                regions={regions}
                currentRegion={mapRegion}
                onSelectRegion={(rid) => {
                  setMapRegion(rid);
                  const first = RIVERS.find((r) => r.regionId === rid);
                  if (first && riverByKey(filter)?.regionId !== rid) setFilterState(first.key);
                }}
                forecast={mapBundle?.forecast ?? null}
                selectedNodeId={selectedNodeId}
                onSelectNode={(n) => setSelectedNodeId(n.node_id)}
                horizonDay={mapParams.horizonDay}
                overlayRight={0}
                mapMode={mapMode}
                seasonFilter="all"
                seasonIndex={mapParams.seasonIndex}
                theme={theme}
                onToggleTheme={toggleTheme}
                onProjectionChange={setProjection}
                allowLighterage
                allowWinterRoad
                flowSnapshot={flowSnapshot}
                factAviationFlights={mapBundle?.compare?.as_was_2026.emergency_aviation_flights ?? null}
                active={view === "geo"}
                noData={mapParams.noData}
                nodeRisk={nodeRisk}
                alertPins={alertPins}
                onAlertOpen={(id) => {
                  setFocusAlertId(id);
                  setTab("alerts");
                }}
                onNodeOpen={(n) => {
                  const spec = RIVERS.find((r) => r.river === n.river);
                  if (spec) setFilterState(spec.key);
                  setSelectedNodeId(n.node_id);
                  setFocusNodeId(n.node_id);
                  setTab("forecast");
                }}
                layer={mapLayer}
                controlRef={mapControls}
              />
            )}
            <GeoTopBar
              filter={filter}
              onRiver={onRiver}
              projection={projection}
              onProjection={(p) => (p === "globe" ? mapControls.current?.showGlobe() : mapControls.current?.showBasin())}
              onOpenHq={() => setView("hq")}
              riverStatus={riverStatus}
            />
            <GeoBrief date={effectiveDate} filter={filter} onRiver={onRiver} riverStatus={riverStatus} brief={riverBrief} />
            <div className="geo-bottom">
              <GeoLegend layer={mapLayer} onLayer={setMapLayer} />
              {effectiveDate && (
                <GeoTimeline
                  date={effectiveDate}
                  onDate={setDateState}
                  domains={timelineDomains}
                  activeSegment={activeSegment}
                  asOf={mapBundle?.scrubber?.as_of_date ?? null}
                  mapMode={mapMode}
                  onMapMode={setMapMode}
                />
              )}
            </div>
          </section>
          {view === "hq" && (
            <section className="hq-view" aria-label={`Оперативный штаб — ${HQ_TAB_META[tab].label}`}>
              <MotionConfig reducedMotion="user">
                <motion.div key={tab} className="hq-fade" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2, ease: "easeOut" }}>
                  <TabView />
                </motion.div>
              </MotionConfig>
            </section>
          )}
        </main>
      </div>
    </OpsContext.Provider>
  );
}
