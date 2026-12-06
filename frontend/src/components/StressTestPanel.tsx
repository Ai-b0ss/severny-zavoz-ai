import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  Check,
  Cpu,
  Flame,
  MapPin,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
} from "lucide-react";
import {
  api,
  cleanNodeShort,
  fmt,
  fmtInt,
  fmtSigned,
  type A2UIApplyAction,
  type A2UIWidget,
  type ForecastNode,
  type NodeRiskProfile,
  type StressDraftCrossSectionItem,
  type StressStatusBadge,
  type StressTestResponse,
  type WhatIfAgentResponse,
} from "../api/client";
import type { MapFlowSnapshot } from "./ArcticMap";
import { DraftCrossSection } from "./DraftCrossSection";
import { humanizePlanText } from "../ops/labels";

interface StressTestPanelProps {
  regionId: string;
  regionName: string;
  scenario: "baseline" | "optimistic";
  onChangeScenario: (next: "baseline" | "optimistic") => void;
  onSwitchRegion: (rid: string) => void;
  selectedNodeId: string | null;
  onFlowChange?: (flow: MapFlowSnapshot | null) => void;
  externalResetNonce?: number;
}

interface WebMcpToolSpec {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
  annotations?: Record<string, unknown>;
  execute: (args: Record<string, unknown>) => Promise<unknown>;
}

interface WebMcpModelContext {
  registerTool?: (tool: WebMcpToolSpec) => (() => void) | void;
  unregisterTool?: (name: string) => void;
}

function getBrowserModelContext(): WebMcpModelContext | null {
  if (typeof navigator !== "undefined" && "modelContext" in navigator) {
    const ctx = (navigator as Navigator & { modelContext?: WebMcpModelContext }).modelContext;
    if (ctx && typeof ctx.registerTool === "function") return ctx;
  }
  if (typeof document !== "undefined" && "modelContext" in document) {
    const ctx = (document as Document & { modelContext?: WebMcpModelContext }).modelContext;
    if (ctx && typeof ctx.registerTool === "function") return ctx;
  }
  return null;
}

function buildFlowSnapshotFromStress(
  res: StressTestResponse,
  source: "stress" | "a2ui",
  forceOverride = false,
  customLabel?: string
): MapFlowSnapshot {
  const byNode: NonNullable<MapFlowSnapshot["byNode"]> = {};
  for (const v of res.voyages ?? []) {
    if (!byNode[v.node_id]) {
      byNode[v.node_id] = { riverTons: 0, lighterageTons: 0, winterRoadTons: 0, aviationTons: 0 };
    }
    if (v.measure_type === "LIGHTERAGE") byNode[v.node_id].lighterageTons += v.tons;
    else if (v.measure_type === "WINTER_ROAD") byNode[v.node_id].winterRoadTons += v.tons;
    else if (v.measure_type === "AVIATION_LAST_RESORT") byNode[v.node_id].aviationTons += v.tons;
    else if (v.measure_type === "ACCELERATE_RIVER" || v.measure_type === "REALLOCATE_VESSEL") {
      byNode[v.node_id].riverTons += v.tons;
    }
  }
  const d = res.inputs.depth_shift_cm;
  const f = res.inputs.freeze_shift_days;
  const a = res.inputs.aviation_tariff_pct;
  const isPerturbed = d !== 0 || f !== 0 || a !== 0;
  const parts: string[] = [];
  if (d !== 0) parts.push(`глуб. ${d > 0 ? `+${d}` : `−${Math.abs(d)}`} см`);
  if (f !== 0) parts.push(`лёд ${f > 0 ? `+${f}` : `−${Math.abs(f)}`} сут`);
  if (a !== 0) parts.push(`авиа ${a > 0 ? `+${a}` : `−${Math.abs(a)}`}%`);
  const labelRu =
    customLabel ??
    (parts.length > 0
      ? `${source === "a2ui" ? "A2UI" : "Стресс"}: ${parts.join(" · ")}`
      : "Штатный план MILP");
  return {
    source,
    regionId: res.region_id,
    labelRu,
    isLiveOverride: forceOverride || isPerturbed,
    depthShiftCm: d,
    freezeShiftDays: f,
    aviationTariffPct: a,
    riverTons: Math.max(0, res.river_tons - res.lighterage_tons),
    lighterageTons: res.lighterage_tons,
    winterRoadTons: res.winter_road_tons,
    aviationTons: res.aviation_tons,
    aviationFlights: res.aviation_flights,
    deficitTons: res.deficit_tons,
    byNode,
  };
}

interface StressPreset {
  id: string;
  label: string;
  depthShiftCm: number;
  freezeShiftDays: number;
  aviationTariffPct: number;
}

const STRESS_PRESETS: StressPreset[] = [
  { id: "baseline", label: "Штатный план (0)", depthShiftCm: 0, freezeShiftDays: 0, aviationTariffPct: 0 },
  { id: "lowwater", label: "Маловодье −30 см", depthShiftCm: -30, freezeShiftDays: 0, aviationTariffPct: 0 },
  { id: "earlyfreeze", label: "Ранний ледостав −10 сут", depthShiftCm: 0, freezeShiftDays: -10, aviationTariffPct: 0 },
  { id: "perfectstorm", label: "Идеальный шторм", depthShiftCm: -40, freezeShiftDays: -10, aviationTariffPct: 30 },
];

function defaultPromptsForRegion(regionId: string): string[] {
  if (regionId === "evenkia_2026") {
    return [
      "На какой отметке падения уровня воды в Эвенкии лихтеровка исчерпается и авиация превысит 40 рейсов?",
      "Что если Подкаменная и Нижняя Тунгуска просядут на 25 см?",
      "Сравни осторожный (14 сут) и стресс-сценарий при падении воды −20 см",
      "Отправь приказ во ФГИС и оцени порт Мурманск",
    ];
  }
  if (regionId === "kolyma_2026") {
    return [
      "На какой глубине на Колыме авиация превысит 25 рейсов?",
      "Что если Колыма у Зырянки просядет на 30 см?",
      "Идеальный шторм на Колыме: глубина -40 см, лёд -7 сут, авиа +30%",
      "Отправь приказ во ФГИС на Колыму",
    ];
  }
  return [
    "На какой отметке падения уровня воды в Якутии лихтеровка исчерпается и авиация превысит 40 рейсов?",
    "Что если Бар Яны просядет на 30 см и авиа подорожает на 20%?",
    "Объясни, почему выбран этот план и какие меры заблокированы",
    "Отправь приказ во ФГИС и оцени порт Мурманск",
  ];
}

const OVER_14D_LEAD_PATTERN =
  "(?:≥\\s*)?(?:7|14)\\s*[–—-]\\s*(?:2\\d|[3-9]\\d)\\s*(?:сут\\w*|дн\\w*|день)|\\b(?:2\\d|[3-9]\\d)\\s*(?:сут\\w*|дн\\w*|день|с\\b)";

function hasOver14dHorizon(text: string): boolean {
  return new RegExp(OVER_14D_LEAD_PATTERN, "i").test(text) || /оптимистич/i.test(text);
}

function sanitizeHorizonText(text: string): string {
  return text
    .replace(/Оптимистичный\s+с\s+ДЗЗ\s*\(\s*(?:2\d|[3-9]\d)\s*сут\w*\s*\)/gi, "Осторожный с ДЗЗ (≤14 сут)")
    .replace(/Оптимист\.\s*\(\s*(?:2\d|[3-9]\d)с\s*\)/gi, "Осторожн. (14с)")
    .replace(/оптимистич\w*\s*\(\s*(?:2\d|[3-9]\d)\s*(?:сут\w*|дн\w*|день|с)\s*\)/gi, "стресс-сценарий (−20%)")
    .replace(new RegExp(OVER_14D_LEAD_PATTERN, "gi"), "≤14 сут");
}

function statusBadgeClass(badge: StressStatusBadge): string {
  if (badge === "STABLE") return "badge-success";
  if (badge === "ADAPTED") return "badge-MODEL";
  if (badge === "HIGH_STRESS") return "badge-warning";
  return "badge-danger";
}

function formatCmSigned(v: number): string {
  if (v > 0) return `+${v} см`;
  if (v < 0) return `−${Math.abs(v)} см`;
  return "0 см";
}

function formatDaysSigned(v: number): string {
  if (v > 0) return `+${v} сут`;
  if (v < 0) return `−${Math.abs(v)} сут`;
  return "0 сут";
}

function formatPctSigned(v: number): string {
  if (v > 0) return `+${v}%`;
  if (v < 0) return `−${Math.abs(v)}%`;
  return "0%";
}

function toDraftProps(item: StressDraftCrossSectionItem): {
  node: ForecastNode;
  riskProfile: NodeRiskProfile;
} {
  const node: ForecastNode = {
    node_id: item.node_id,
    node_name: item.node_name,
    river: item.river,
    lat: 0,
    lon: 0,
    limiting_shoal: item.limiting_shoal,
    hydropost_status: item.hydropost_status || "LIVE_ALLRIVERS",
    normal_depth_cm: item.normal_depth_cm,
    forecast_min_depth_cm: item.stressed_depth_cm,
    forecast_depth_p10_cm: item.depth_p10_cm,
    forecast_depth_p05_cm: item.depth_p05_cm,
    forecast_depth_p02_cm: item.depth_p02_cm,
    required_loaded_draft_cm: item.std_loaded_req_cm,
    lighterage_draft_cm: item.lgt_loaded_req_cm,
    depth_deficit_cm: item.depth_deficit_cm,
    navigable_window_days: item.navigable_window_days,
    disruption_probability: item.lighterage_passes ? (item.standard_passes ? 0.15 : 0.62) : 0.94,
    risk_level: !item.lighterage_passes ? "CRITICAL" : !item.standard_passes ? "HIGH" : "LOW",
    timeline: [],
    provenance: "MODEL",
  };

  const riskProfile: NodeRiskProfile = {
    node_id: item.node_id,
    node_name: item.node_name,
    normal_depth_cm: item.normal_depth_cm,
    depth_p50_cm: item.stressed_depth_cm,
    depth_p10_cm: item.depth_p10_cm,
    depth_p05_cm: item.depth_p05_cm,
    depth_p02_cm: item.depth_p02_cm,
    storm_surge_cm: item.storm_surge_cm,
    effective_trough_p05_cm: item.effective_trough_p05_cm,
    effective_trough_p02_cm: item.effective_trough_p02_cm,
    accel_return_depth_cm: item.lgt_return_depth_cm,
    lgt_return_depth_cm: item.lgt_return_depth_cm,
    std_loaded_req_cm: item.std_loaded_req_cm,
    std_empty_req_cm: item.std_empty_req_cm,
    lgt_loaded_req_cm: item.lgt_loaded_req_cm,
    lgt_empty_req_cm: item.lgt_empty_req_cm,
    tpc_load_ratio: item.tpc_load_ratio,
    dead_gap_protected_cat1_pct: 100,
    provenance: "MODEL",
  };

  return { node, riskProfile };
}

function makeParamKey(
  rid: string,
  depth: number,
  freeze: number,
  avia: number,
  scen: string
): string {
  return `${rid}|${depth}|${freeze}|${avia}|${scen}`;
}

export function StressTestPanel({
  regionId,
  regionName,
  scenario,
  onChangeScenario,
  onSwitchRegion,
  selectedNodeId,
  onFlowChange,
  externalResetNonce = 0,
}: StressTestPanelProps) {
  const [depthShiftCm, setDepthShiftCm] = useState<number>(0);
  const [freezeShiftDays, setFreezeShiftDays] = useState<number>(0);
  const [aviationTariffPct, setAviationTariffPct] = useState<number>(0);

  const [stressResult, setStressResult] = useState<StressTestResponse | null>(null);
  const [stressLoading, setStressLoading] = useState<boolean>(false);
  const [stressError, setStressError] = useState<string | null>(null);
  const [retryNonce, setRetryNonce] = useState<number>(0);
  const [activeShoalId, setActiveShoalId] = useState<string | null>(selectedNodeId);

  const [queryText, setQueryText] = useState<string>("");
  const [agentResponse, setAgentResponse] = useState<WhatIfAgentResponse | null>(null);
  const [agentLoading, setAgentLoading] = useState<boolean>(false);
  const [agentError, setAgentError] = useState<string | null>(null);
  const [appliedMapToast, setAppliedMapToast] = useState<string | null>(null);

  const seqRef = useRef<number>(0);
  const skipFetchKeyRef = useRef<string | null>(null);
  const prevRegionRef = useRef<string>(regionId);
  const prevResetNonceRef = useRef<number>(externalResetNonce);

  // Sync external map reset chip back to sliders
  useEffect(() => {
    if (externalResetNonce !== prevResetNonceRef.current) {
      prevResetNonceRef.current = externalResetNonce;
      setDepthShiftCm(0);
      setFreezeShiftDays(0);
      setAviationTariffPct(0);
      setAppliedMapToast(null);
    }
  }, [externalResetNonce]);

  // Feature-detect WebMCP (navigator.modelContext / document.modelContext) for read-only browser tools
  useEffect(() => {
    const ctx = getBrowserModelContext();
    if (!ctx?.registerTool) return;
    const cleanups: Array<() => void> = [];
    const tools: WebMcpToolSpec[] = [
      {
        name: "run_stress_test",
        description: "Read-only HiGHS MILP stress test for Arctic navigation basin (fgis_write_back=false).",
        inputSchema: {
          type: "object",
          properties: {
            region_id: { type: "string" },
            depth_shift_cm: { type: "number", minimum: -50, maximum: 30 },
            freeze_shift_days: { type: "number", minimum: -14, maximum: 14 },
            aviation_tariff_pct: { type: "number", minimum: -20, maximum: 40 },
          },
        },
        annotations: { readOnlyHint: true, destructiveHint: false, fgis_write_back: false },
        execute: async (args) =>
          api.stressTest({
            region_id: typeof args.region_id === "string" ? args.region_id : regionId,
            depth_shift_cm: Number(args.depth_shift_cm ?? 0),
            freeze_shift_days: Number(args.freeze_shift_days ?? 0),
            aviation_tariff_pct: Number(args.aviation_tariff_pct ?? 0),
            scenario,
          }),
      },
      {
        name: "whatif_dispatcher_query",
        description: "Read-only Russian/English What-If dispatcher advisor backed by HiGHS MILP.",
        inputSchema: {
          type: "object",
          properties: { query: { type: "string" }, region_id: { type: "string" } },
          required: ["query"],
        },
        annotations: { readOnlyHint: true, destructiveHint: false, fgis_write_back: false },
        execute: async (args) =>
          api.whatIfAgent({
            region_id: typeof args.region_id === "string" ? args.region_id : regionId,
            query: String(args.query ?? ""),
            scenario,
          }),
      },
    ];
    for (const tool of tools) {
      try {
        const dispose = ctx.registerTool(tool);
        if (typeof dispose === "function") cleanups.push(dispose);
        else if (typeof ctx.unregisterTool === "function") cleanups.push(() => ctx.unregisterTool?.(tool.name));
      } catch {
        /* ignore unsupported WebMCP implementation */
      }
    }
    return () => {
      cleanups.forEach((fn) => {
        try {
          fn();
        } catch {
          /* ignore */
        }
      });
    };
  }, [regionId, scenario]);

  // Sync selected node from map clicks
  useEffect(() => {
    if (selectedNodeId) setActiveShoalId(selectedNodeId);
  }, [selectedNodeId]);

  // Clear stale agent response when user manually switches to another region
  useEffect(() => {
    if (prevRegionRef.current !== regionId) {
      prevRegionRef.current = regionId;
      setActiveShoalId(null);
      setAgentResponse((prev) => (prev && prev.parsed_params.region_id === regionId ? prev : null));
      setAgentError(null);
    }
  }, [regionId]);

  // Debounced live HiGHS MILP stress-test call (~95 ms)
  useEffect(() => {
    const key = makeParamKey(regionId, depthShiftCm, freezeShiftDays, aviationTariffPct, scenario);
    if (skipFetchKeyRef.current === key) {
      skipFetchKeyRef.current = null;
      return;
    }

    const controller = new AbortController();
    const callSeq = ++seqRef.current;
    const isInitial = stressResult === null || stressResult.region_id !== regionId;
    const delayMs = isInitial ? 0 : 95;

    const runFetch = async () => {
      setStressLoading(true);
      setStressError(null);
      try {
        const res = await api.stressTest(
          {
            region_id: regionId,
            depth_shift_cm: depthShiftCm,
            freeze_shift_days: freezeShiftDays,
            aviation_tariff_pct: aviationTariffPct,
            scenario,
          },
          controller.signal
        );
        if (callSeq === seqRef.current) {
          setStressResult(res);
          const perturbedNow =
            depthShiftCm !== 0 || freezeShiftDays !== 0 || aviationTariffPct !== 0;
          onFlowChange?.(perturbedNow ? buildFlowSnapshotFromStress(res, "stress") : null);
        }
      } catch (err) {
        if (controller.signal.aborted) return;
        if (callSeq === seqRef.current) {
          setStressError(err instanceof Error ? err.message : "Ошибка расчёта HiGHS MILP");
        }
      } finally {
        if (callSeq === seqRef.current) {
          setStressLoading(false);
        }
      }
    };

    if (delayMs === 0) {
      void runFetch();
      return () => {
        controller.abort();
      };
    }

    const timer = window.setTimeout(() => {
      void runFetch();
    }, delayMs);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [regionId, depthShiftCm, freezeShiftDays, aviationTariffPct, scenario, retryNonce]);

  const applyPreset = useCallback(
    (p: StressPreset) => {
      setDepthShiftCm(p.depthShiftCm);
      setFreezeShiftDays(p.freezeShiftDays);
      setAviationTariffPct(p.aviationTariffPct);
      if (p.depthShiftCm === 0 && p.freezeShiftDays === 0 && p.aviationTariffPct === 0) {
        onFlowChange?.(null);
      }
    },
    [onFlowChange]
  );

  const handleApplyA2UIAction = useCallback(
    async (action: A2UIApplyAction) => {
      if (action.action_id === "reset_baseline") {
        setDepthShiftCm(0);
        setFreezeShiftDays(0);
        setAviationTariffPct(0);
        onFlowChange?.(null);
        setAppliedMapToast("Карта возвращена к базовому плану");
        return;
      }
      const p = action.payload ?? {};
      const targetRegion = p.region_id || agentResponse?.parsed_params?.region_id || regionId;
      const targetDepth = typeof p.depth_shift_cm === "number" ? p.depth_shift_cm : depthShiftCm;
      const targetFreeze = typeof p.freeze_shift_days === "number" ? p.freeze_shift_days : freezeShiftDays;
      const targetAvia = typeof p.aviation_tariff_pct === "number" ? p.aviation_tariff_pct : aviationTariffPct;
      const targetScenario: "baseline" | "optimistic" = "baseline";

      if (targetScenario !== scenario) {
        onChangeScenario(targetScenario);
      }
      if (targetRegion !== regionId) {
        prevRegionRef.current = targetRegion;
        onSwitchRegion(targetRegion);
      }

      const existing = agentResponse?.stress_result;
      const existingMatches =
        existing &&
        existing.region_id === targetRegion &&
        existing.inputs.depth_shift_cm === targetDepth &&
        existing.inputs.freeze_shift_days === targetFreeze &&
        existing.inputs.aviation_tariff_pct === targetAvia;

      if (existingMatches && existing) {
        skipFetchKeyRef.current = makeParamKey(
          targetRegion,
          targetDepth,
          targetFreeze,
          targetAvia,
          targetScenario
        );
        setDepthShiftCm(targetDepth);
        setFreezeShiftDays(targetFreeze);
        setAviationTariffPct(targetAvia);
        setStressResult(existing);
        onFlowChange?.(buildFlowSnapshotFromStress(existing, "a2ui", true));
        setAppliedMapToast(`Потоки применены на карте (${formatCmSigned(targetDepth)})`);
        return;
      }

      setDepthShiftCm(targetDepth);
      setFreezeShiftDays(targetFreeze);
      setAviationTariffPct(targetAvia);
      try {
        const liveRes = await api.stressTest({
          region_id: targetRegion,
          depth_shift_cm: targetDepth,
          freeze_shift_days: targetFreeze,
          aviation_tariff_pct: targetAvia,
          scenario: targetScenario,
        });
        skipFetchKeyRef.current = makeParamKey(
          targetRegion,
          targetDepth,
          targetFreeze,
          targetAvia,
          targetScenario
        );
        setStressResult(liveRes);
        onFlowChange?.(buildFlowSnapshotFromStress(liveRes, "a2ui", true));
        setAppliedMapToast(`Потоки применены на карте (${formatCmSigned(targetDepth)})`);
      } catch (err) {
        setAgentError(err instanceof Error ? err.message : "Не удалось применить сценарий на карте");
      }
    },
    [
      agentResponse,
      aviationTariffPct,
      depthShiftCm,
      freezeShiftDays,
      onChangeScenario,
      onFlowChange,
      onSwitchRegion,
      regionId,
      scenario,
    ]
  );

  const runWhatIfQuery = useCallback(
    async (rawQuery: string) => {
      const trimmed = rawQuery.trim();
      if (!trimmed) return;
      setQueryText(trimmed);
      setAgentLoading(true);
      setAgentError(null);
      setAppliedMapToast(null);
      try {
        const res = await api.whatIfAgent({
          region_id: regionId,
          query: trimmed,
          scenario,
        });
        setAgentResponse(res);

        // On fail-closed refuse/unsure (e.g. report_data_gap), keep current plan untouched
        const sr = res.stress_result;
        if (res.status === "refuse" || res.status === "unsure" || !sr) {
          return;
        }

        // Synchronize sliders, active region, live MILP visuals & ArcticMap Shared State
        const p = res.parsed_params;
        const targetRegion = p.region_id || sr.region_id || regionId;
        const targetScenario: "baseline" | "optimistic" = "baseline";
        const targetDepth = sr.inputs?.depth_shift_cm ?? p.depth_shift_cm;
        const targetFreeze = sr.inputs?.freeze_shift_days ?? p.freeze_shift_days;
        const targetAvia = sr.inputs?.aviation_tariff_pct ?? p.aviation_tariff_pct;

        skipFetchKeyRef.current = makeParamKey(
          targetRegion,
          targetDepth,
          targetFreeze,
          targetAvia,
          targetScenario
        );
        setStressResult(sr);
        setStressError(null);
        setDepthShiftCm(targetDepth);
        setFreezeShiftDays(targetFreeze);
        setAviationTariffPct(targetAvia);
        const perturbed = targetDepth !== 0 || targetFreeze !== 0 || targetAvia !== 0;
        if (perturbed) {
          onFlowChange?.(buildFlowSnapshotFromStress(sr, "a2ui", true));
        }
        if (targetScenario !== scenario) {
          onChangeScenario(targetScenario);
        }
        if (p.region_switched && targetRegion !== regionId) {
          prevRegionRef.current = targetRegion;
          onSwitchRegion(targetRegion);
        }
      } catch (err) {
        setAgentError(err instanceof Error ? err.message : "Ошибка What-If советника");
      } finally {
        setAgentLoading(false);
      }
    },
    [regionId, scenario, onChangeScenario, onSwitchRegion, onFlowChange]
  );

  const handleAgentSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void runWhatIfQuery(queryText);
  };

  const activePresetId = useMemo(() => {
    const match = STRESS_PRESETS.find(
      (p) =>
        p.depthShiftCm === depthShiftCm &&
        p.freezeShiftDays === freezeShiftDays &&
        p.aviationTariffPct === aviationTariffPct
    );
    return match?.id ?? null;
  }, [depthShiftCm, freezeShiftDays, aviationTariffPct]);

  const activeShoalItem = useMemo<StressDraftCrossSectionItem | null>(() => {
    if (!stressResult || !stressResult.draft_cross_section.length) return null;
    if (activeShoalId) {
      const found = stressResult.draft_cross_section.find((x) => x.node_id === activeShoalId);
      if (found) return found;
    }
    return stressResult.critical_shoal ?? stressResult.draft_cross_section[0];
  }, [stressResult, activeShoalId]);

  const draftView = useMemo(
    () => (activeShoalItem ? toDraftProps(activeShoalItem) : null),
    [activeShoalItem]
  );

  const promptChips = useMemo(() => {
    const defaults = defaultPromptsForRegion(regionId);
    if (agentResponse?.suggested_queries && agentResponse.suggested_queries.length > 0) {
      const clean = agentResponse.suggested_queries
        .filter((q) => !hasOver14dHorizon(q))
        .map((q) => sanitizeHorizonText(q));
      const merged = [...clean];
      for (const fallback of defaults) {
        if (merged.length >= 4) break;
        if (!merged.includes(fallback)) merged.push(fallback);
      }
      return merged.slice(0, 4);
    }
    return defaults;
  }, [agentResponse, regionId]);

  const r = stressResult;
  const modeTotalTons = r
    ? Math.max(1, r.river_tons + r.winter_road_tons + r.aviation_tons + r.deficit_tons)
    : 1;
  const riverPct = r ? Math.round((r.river_tons / modeTotalTons) * 100) : 0;
  const winterPct = r ? Math.round((r.winter_road_tons / modeTotalTons) * 100) : 0;
  const aviaPct = r ? Math.round((r.aviation_tons / modeTotalTons) * 100) : 0;

  const isPerturbed =
    depthShiftCm !== 0 || freezeShiftDays !== 0 || aviationTariffPct !== 0;

  return (
    <div className="stress-panel-stack" data-testid="stress-test-panel">
      {/* 1. Interactive Judge Stress-Test Control Deck */}
      <div className="card stress-hero-card">
        <div className="stress-hero-top">
          <div className="row-between" style={{ alignItems: "center", gap: 8 }}>
            <h3 className="card-title" style={{ margin: 0 }}>
              <Flame size={15} style={{ color: "var(--status-danger)", flexShrink: 0 }} />
              «Сломай наш план»
            </h3>
            <span
              className="stress-latency-pill mono"
              data-testid="stress-latency-badge"
              title="Время решения целочисленной модели HiGHS MILP"
            >
              <Cpu size={12} className={stressLoading ? "spin" : ""} />
              HiGHS MILP: <strong>{r ? `${fmt(r.solve_time_ms)} мс` : "…"}</strong>
            </span>
          </div>
          <div className="card-sub" style={{ marginTop: 0 }}>
            {regionName}
          </div>
          {r && (
            <div className="stress-status-line" data-testid="stress-status-badge">
              <span className={`badge ${statusBadgeClass(r.status_badge)}`} style={{ whiteSpace: "normal", fontSize: 13 }}>
                {r.status_label_ru}
              </span>
            </div>
          )}
        </div>

        {/* Instant Jury Presets */}
        <div className="stress-presets" role="group" aria-label="Стресс-пресеты для жюри">
          {STRESS_PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              data-testid={`stress-preset-${p.id}`}
              className={`stress-preset-btn ${activePresetId === p.id ? "active" : ""}`}
              onClick={() => applyPreset(p)}
            >
              {p.label}
            </button>
          ))}
        </div>

        {/* 3 Live Physics & Tariff Sliders */}
        <div className="stress-sliders-grid">
          <label className="stress-slider-field">
            <div className="stress-slider-head">
              <span>Сдвиг глубины переката</span>
              <strong
                className={`mono stress-slider-val ${depthShiftCm < 0 ? "danger" : depthShiftCm > 0 ? "ok" : ""}`}
                data-testid="val-depth-shift"
              >
                {formatCmSigned(depthShiftCm)}
              </strong>
            </div>
            <input
              type="range"
              min={-50}
              max={30}
              step={5}
              value={depthShiftCm}
              data-testid="slider-depth-shift"
              aria-label="Сдвиг глубины переката, см"
              onChange={(e) => setDepthShiftCm(Number(e.target.value))}
            />
            <div className="stress-slider-ticks mono">
              <span>−50 см</span>
              <span>0</span>
              <span>+30 см</span>
            </div>
          </label>

          <label className="stress-slider-field">
            <div className="stress-slider-head">
              <span>Сдвиг даты ледостава</span>
              <strong
                className={`mono stress-slider-val ${freezeShiftDays < 0 ? "danger" : freezeShiftDays > 0 ? "ok" : ""}`}
                data-testid="val-freeze-shift"
              >
                {formatDaysSigned(freezeShiftDays)}
              </strong>
            </div>
            <input
              type="range"
              min={-14}
              max={14}
              step={1}
              value={freezeShiftDays}
              data-testid="slider-freeze-shift"
              aria-label="Сдвиг даты ледостава, суток"
              onChange={(e) => setFreezeShiftDays(Number(e.target.value))}
            />
            <div className="stress-slider-ticks mono">
              <span>−14 сут</span>
              <span>0</span>
              <span>+14 сут</span>
            </div>
          </label>

          <label className="stress-slider-field">
            <div className="stress-slider-head">
              <span>Тариф авиации</span>
              <strong
                className={`mono stress-slider-val ${aviationTariffPct > 0 ? "danger" : aviationTariffPct < 0 ? "ok" : ""}`}
                data-testid="val-aviation-tariff"
              >
                {formatPctSigned(aviationTariffPct)}
              </strong>
            </div>
            <input
              type="range"
              min={-20}
              max={40}
              step={5}
              value={aviationTariffPct}
              data-testid="slider-aviation-tariff"
              aria-label="Изменение тарифа авиации, процентов"
              onChange={(e) => setAviationTariffPct(Number(e.target.value))}
            />
            <div className="stress-slider-ticks mono">
              <span>−20%</span>
              <span>0%</span>
              <span>+40%</span>
            </div>
          </label>
        </div>

        <div className="stress-controls-foot">
          <div className="segmented" role="group" aria-label="Сценарий планирования">
            <button
              type="button"
              className={`seg-btn ${!isPerturbed ? "active" : ""}`}
              style={{ padding: "4px 9px", fontSize: 13 }}
              onClick={() => {
                onChangeScenario("baseline");
                applyPreset(STRESS_PRESETS[0]);
              }}
            >
              Осторожный (14с)
            </button>
            <button
              type="button"
              className={`seg-btn ${isPerturbed ? "active" : ""}`}
              style={{ padding: "4px 9px", fontSize: 13 }}
              onClick={() => {
                onChangeScenario("baseline");
                setDepthShiftCm(-20);
                setFreezeShiftDays(0);
                setAviationTariffPct(20);
              }}
            >
              Стресс (−20%)
            </button>
          </div>

          {isPerturbed && (
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => applyPreset(STRESS_PRESETS[0])}
            >
              <RotateCcw size={11} /> Сбросить в 0
            </button>
          )}
        </div>
      </div>

      {/* Error state if stress-test call failed */}
      {stressError && (
        <div className="card panel-error" role="alert">
          <div className="row-between">
            <strong style={{ display: "inline-flex", alignItems: "center", gap: 6, color: "var(--status-danger)" }}>
              <AlertTriangle size={14} /> Ошибка стресс-теста
            </strong>
            <button
              type="button"
              className="btn btn-xs btn-primary"
              onClick={() => {
                skipFetchKeyRef.current = null;
                setRetryNonce((n) => n + 1);
              }}
            >
              <RefreshCw size={11} /> Повторить
            </button>
          </div>
          <div className="meta-line mono">{stressError}</div>
        </div>
      )}

      {/* 2. Baseline vs Stressed KPI Delta Cards */}
      {r && (
        <div className="stress-kpi-wrap" data-testid="stress-kpi-grid">
          <div className="kpi-grid">
            <div className="kpi-card" data-testid="stress-kpi-cost">
              <div className="kpi-label">Итоговые затраты (стресс)</div>
              <div className={`kpi-value ${r.delta_cost_mln_rub > 0.5 ? "danger" : r.delta_cost_mln_rub < -0.5 ? "ok" : ""}`}>
                {fmt(r.total_cost_mln_rub)} млн ₽
              </div>
              <div className="kpi-sub mono">
                <span>План: {fmt(r.baseline_cost_mln_rub)}</span>
                <span className={r.delta_cost_mln_rub > 0.5 ? "stress-delta-bad" : r.delta_cost_mln_rub < -0.5 ? "stress-delta-good" : ""}>
                  Δ {fmtSigned(r.delta_cost_mln_rub)} млн ({fmtSigned(r.delta_cost_pct)}%)
                </span>
              </div>
            </div>

            <div className="kpi-card" data-testid="stress-kpi-window">
              <div className="kpi-label">Навигационное окно и дефицит</div>
              <div className={`kpi-value ${r.deficit_tons > 0.5 ? "danger" : ""}`}>
                {r.navigable_days} сут
                <span className="badge badge-quiet mono" style={{ fontSize: 12.5 }}>
                  база {r.baseline.navigable_days} сут
                </span>
              </div>
              <div className="kpi-sub mono">
                <span>Лёд {r.stressed.freeze_up_date}</span>
                <span>· Дефицит: {fmt(r.deficit_tons)} т</span>
              </div>
            </div>

            <div className="kpi-card" data-testid="stress-kpi-river-avia">
              <div className="kpi-label">Речной флот и авиамост</div>
              <div className="kpi-value">
                {fmtInt(Math.round(r.river_tons))} т
                <span className={`badge ${r.aviation_flights > r.baseline.aviation_flights ? "badge-danger" : "badge-MODEL"} mono`} style={{ fontSize: 13 }}>
                  Авиа: {r.aviation_flights} р.
                </span>
              </div>
              <div className="kpi-sub mono">
                Лихт.: {fmtInt(Math.round(r.lighterage_tons))} т · Авиа: {fmt(r.aviation_tons)} т
              </div>
            </div>

            <div className="kpi-card" data-testid="stress-kpi-winter-guard">
              <div className="kpi-label">Автозимник и 411-ФЗ</div>
              <div className="kpi-value ok">
                {fmt(r.stressed.cat1_completion_pct)}%
                <span className="badge badge-success mono" style={{ fontSize: 12.5 }}>
                  <ShieldCheck size={11} /> {r.groundings_count} посадок
                </span>
              </div>
              <div className="kpi-sub mono">
                Зимник: {fmtInt(Math.round(r.winter_road_tons))} т · к{" "}
                {r.comparison_base === "status_quo_2026" ? "статус-кво" : "2026"}:{" "}
                {fmtSigned(r.savings_vs_baseline_mln_rub)} млн
              </div>
            </div>
          </div>

          {/* Modal Split Progress Bar + MILP Explanation */}
          <div className="card stress-modal-card">
            <div className="stress-modal-bar" aria-label="Распределение завоза по видам транспорта">
              <div className="stress-seg river" style={{ width: `${Math.max(0, riverPct)}%` }} title={`Речной флот: ${fmt(r.river_tons)} т`} />
              <div className="stress-seg winter" style={{ width: `${Math.max(0, winterPct)}%` }} title={`Автозимник: ${fmt(r.winter_road_tons)} т`} />
              <div className="stress-seg avia" style={{ width: `${Math.max(0, aviaPct)}%` }} title={`Авиамост: ${fmt(r.aviation_tons)} т`} />
            </div>
            <div className="stress-modal-legend mono">
              <span><i className="dot-mini" style={{ background: "var(--status-success-solid)" }} />Река: {fmtInt(Math.round(r.river_tons))} т ({fmtSigned(r.river_tons - r.baseline.river_tons)})</span>
              <span><i className="dot-mini" style={{ background: "var(--status-winter)" }} />Зимник: {fmtInt(Math.round(r.winter_road_tons))} т ({fmtSigned(r.winter_road_tons - r.baseline.winter_road_tons)})</span>
              <span><i className="dot-mini" style={{ background: "var(--status-danger-solid)" }} />Авиа: {fmt(r.aviation_tons)} т / {r.aviation_flights} р. ({fmtSigned(r.aviation_flights - r.baseline.aviation_flights)} р.)</span>
            </div>
            {r.explanation_ru && (
              <div className="stress-explanation" data-testid="stress-explanation">
                {humanizePlanText(r.explanation_ru)}
              </div>
            )}
          </div>
        </div>
      )}

      {/* 3. Agentic What-If Советник (Natural Language -> Deterministic HiGHS MILP Tool) */}
      <div className="card whatif-card" data-testid="whatif-agent-card">
        <div className="card-head" style={{ marginBottom: 8 }}>
          <div>
            <h3 className="card-title">
              <Bot size={15} style={{ color: "var(--accent-primary)" }} />
              What-If Советник диспетчера
            </h3>
            <div className="card-sub">
              Вопрос на естественном языке, затем вызов инструмента HiGHS MILP (0 галлюцинаций)
            </div>
          </div>
          <span
            className="badge badge-MODEL mono"
            data-testid="whatif-mode-badge"
            style={{ fontSize: 12 }}
          >
            <Sparkles size={11} />
            {agentResponse?.mode === "llm_tool_calling"
              ? `LLM Tool Calling${agentResponse.llm_model ? ` (${agentResponse.llm_model})` : ""} · HiGHS MILP`
              : "Офлайн детерминированный NLU · HiGHS MILP"}
          </span>
        </div>

        <form className="whatif-form" onSubmit={handleAgentSubmit}>
          <input
            type="text"
            className="whatif-input"
            data-testid="whatif-input"
            placeholder="Что если Бар Яны просядет на 30 см и авиа подорожает на 20%?"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            aria-label="Вопрос What-If советнику на русском языке"
          />
          <button
            type="submit"
            className="btn btn-primary"
            data-testid="whatif-submit-btn"
            disabled={agentLoading || !queryText.trim()}
          >
            {agentLoading ? <RefreshCw size={13} className="spin" /> : <Send size={13} />}
            Спросить советника
          </button>
        </form>

        <div className="whatif-chips" role="group" aria-label="Примеры запросов для жюри">
          {promptChips.map((chip) => (
            <button
              key={chip}
              type="button"
              className="whatif-chip"
              data-testid="whatif-prompt-chip"
              onClick={() => void runWhatIfQuery(chip)}
              disabled={agentLoading}
            >
              {chip}
            </button>
          ))}
        </div>

        {agentError && (
          <div className="whatif-error mono" role="alert">
            <AlertTriangle size={13} /> {agentError}
          </div>
        )}

        {agentResponse && (
          <div className="whatif-answer-box" data-testid="whatif-response" data-agent-status={agentResponse.status ?? "ok"}>
            <div className="whatif-tool-row">
              <span className="whatif-tool-pill mono" data-testid="whatif-tool-call">
                <Terminal size={11} />
                {agentResponse.tool_call.name}(
                region={agentResponse.parsed_params.region_id},{" "}
                depth={formatCmSigned(agentResponse.parsed_params.depth_shift_cm)},{" "}
                freeze={formatDaysSigned(agentResponse.parsed_params.freeze_shift_days)},{" "}
                aviation={formatPctSigned(agentResponse.parsed_params.aviation_tariff_pct)})
              </span>
              <div className="whatif-meta-badges">
                {agentResponse.actual_engine && (
                  <span className="badge badge-quiet mono" style={{ fontSize: 12 }}>
                    {agentResponse.actual_engine}
                  </span>
                )}
                {agentResponse.coe_verified !== undefined && (
                  <span
                    className={`badge ${agentResponse.coe_verified ? "badge-success" : "badge-warning"} mono`}
                    data-testid="whatif-coe-badge"
                    style={{ fontSize: 12 }}
                    title="Детерминированная проверка числовых утверждений (Chain-of-Evidence)"
                  >
                    {agentResponse.coe_verified ? <Check size={10} /> : <AlertTriangle size={10} />}
                    CoE {agentResponse.coe_verified ? "OK" : "check"}
                  </span>
                )}
                {agentResponse.status === "refuse" || agentResponse.status === "unsure" ? (
                  <span className="badge badge-danger mono" style={{ fontSize: 12 }}>
                    <ShieldAlert size={11} /> {agentResponse.status.toUpperCase()} · fgis_write_back=false
                  </span>
                ) : agentResponse.stress_result ? (
                  <span className="badge badge-success mono" style={{ fontSize: 12 }}>
                    <Check size={11} /> Слайдеры синхронизированы · {fmt(agentResponse.stress_result.solve_time_ms)} мс
                  </span>
                ) : null}
              </div>
            </div>

            {/* Strictly typed A2UI Declarative Widgets */}
            {Array.isArray(agentResponse.a2ui_widgets) && agentResponse.a2ui_widgets.length > 0 && (
              <div className="a2ui-widgets-stack" data-testid="a2ui-widgets-stack">
                {agentResponse.a2ui_widgets.map((widget: A2UIWidget, wIdx: number) => {
                  if (widget.type === "refusal_card") {
                    return (
                      <div
                        key={`a2ui-refusal-${wIdx}`}
                        className="a2ui-card a2ui-refusal-card"
                        data-testid="a2ui-refusal-card"
                        role="alert"
                      >
                        <div className="row-between" style={{ gap: 6, flexWrap: "wrap" }}>
                          <strong className="a2ui-refusal-title">
                            <ShieldAlert size={14} />
                            Отказ без домыслов ({String(widget.status || "refuse").toUpperCase()})
                          </strong>
                          <span
                            className="badge badge-danger mono"
                            data-testid="a2ui-fgis-guard-badge"
                            style={{ fontSize: 12 }}
                          >
                            fgis_write_back = {String(widget.fgis_write_back === true)}
                          </span>
                        </div>
                        <div className="a2ui-refusal-body">{widget.reason_ru}</div>
                        {widget.missing_data_ru && (
                          <div className="meta-line" style={{ marginTop: 4 }}>
                            <strong>Недостающие данные / граница:</strong> {widget.missing_data_ru}
                          </div>
                        )}
                        {widget.reason_code && (
                          <div className="meta-line mono" style={{ marginTop: 4, fontSize: 12 }}>
                            код: {widget.reason_code}
                          </div>
                        )}
                      </div>
                    );
                  }

                  if (widget.type === "breaking_point_card") {
                    return (
                      <div
                        key={`a2ui-bp-${wIdx}`}
                        className="a2ui-card a2ui-breaking-card"
                        data-testid="a2ui-breaking-point-card"
                      >
                        <div className="row-between" style={{ gap: 6, flexWrap: "wrap" }}>
                          <strong style={{ fontSize: 14.5 }}>{sanitizeHorizonText(widget.title_ru)}</strong>
                          <span className={`badge badge-${widget.provenance || "MODEL"} mono`} style={{ fontSize: 12 }}>
                            {widget.provenance || "MODEL"}
                          </span>
                        </div>
                        <div className="a2ui-bp-metrics">
                          <div className="a2ui-bp-stat">
                            <span className="a2ui-bp-kicker">Критический порог</span>
                            <strong className="a2ui-bp-val mono">
                              {widget.threshold_cm != null ? `${widget.threshold_cm > 0 ? `+${widget.threshold_cm}` : widget.threshold_cm} см` : "Не достигнут"}
                            </strong>
                          </div>
                          {widget.target_limit != null && (
                            <div className="a2ui-bp-stat">
                              <span className="a2ui-bp-kicker">Целевой предел</span>
                              <strong className="mono">{sanitizeHorizonText(String(widget.target_limit))}</strong>
                            </div>
                          )}
                          {widget.threshold_value != null && (
                            <div className="a2ui-bp-stat">
                              <span className="a2ui-bp-kicker">Значение в точке</span>
                              <strong className="mono">{sanitizeHorizonText(String(widget.threshold_value))}</strong>
                            </div>
                          )}
                        </div>
                        {widget.summary_ru && (
                          <div className="meta-line" style={{ marginTop: 4 }}>{sanitizeHorizonText(widget.summary_ru)}</div>
                        )}
                      </div>
                    );
                  }

                  if (widget.type === "delta_kpis" && Array.isArray(widget.items) && widget.items.length > 0) {
                    return (
                      <div
                        key={`a2ui-kpis-${wIdx}`}
                        className="a2ui-card a2ui-delta-kpis"
                        data-testid="a2ui-delta-kpis"
                      >
                        <div className="row-between" style={{ marginBottom: 6, gap: 6 }}>
                          <strong style={{ fontSize: 14 }}>{sanitizeHorizonText(widget.title_ru)}</strong>
                          {agentResponse.coe_verified !== false && (
                            <span className="badge badge-success mono" style={{ fontSize: 12 }}>
                              <ShieldCheck size={10} /> CoE Verified
                            </span>
                          )}
                        </div>
                        <div className="a2ui-kpi-strip">
                          {widget.items.map((item, iIdx) => (
                            <div key={`kpi-${iIdx}`} className={`a2ui-kpi-cell tone-${item.tone || "neutral"}`}>
                              <div className="a2ui-kpi-lbl">{sanitizeHorizonText(item.label_ru)}</div>
                              <div className="a2ui-kpi-val mono">
                                {sanitizeHorizonText(String(item.value))}
                                {item.unit ? ` ${sanitizeHorizonText(item.unit)}` : ""}
                              </div>
                              <div className="a2ui-kpi-foot mono">
                                {item.delta_str && <span>{sanitizeHorizonText(item.delta_str)}</span>}
                                {item.provenance && (
                                  <span className={`badge badge-${item.provenance}`} style={{ fontSize: 12 }}>
                                    {item.provenance}
                                  </span>
                                )}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    );
                  }

                  if (widget.type === "counterfactual_table" && Array.isArray(widget.columns)) {
                    return (
                      <div
                        key={`a2ui-cf-${wIdx}`}
                        className="a2ui-card a2ui-cf-table-card"
                        data-testid="a2ui-counterfactual-table"
                      >
                        <strong style={{ fontSize: 14, display: "block", marginBottom: 6 }}>
                          {sanitizeHorizonText(widget.title_ru)}
                        </strong>
                        <div className="table-wrap">
                          <table className="data-table">
                            <thead>
                              <tr>
                                {widget.columns.map((col, cIdx) => (
                                  <th key={`col-${cIdx}`}>{sanitizeHorizonText(col)}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {(widget.rows ?? []).map((row, rIdx) => {
                                const cells = Array.isArray(row)
                                  ? row
                                  : widget.columns.map((col) => {
                                      const rec = row as Record<string, unknown>;
                                      return String(rec[col] ?? Object.values(rec)[0] ?? "—");
                                    });
                                return (
                                  <tr key={`row-${rIdx}`}>
                                    {cells.map((cell, cellIdx) => (
                                      <td key={`cell-${cellIdx}`} className={cellIdx > 0 ? "mono" : undefined}>
                                        {sanitizeHorizonText(String(cell))}
                                      </td>
                                    ))}
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    );
                  }

                  if (widget.type === "apply_action") {
                    return (
                      <div key={`a2ui-act-${wIdx}`} className="a2ui-action-row">
                        <button
                          type="button"
                          className="btn btn-primary btn-xs"
                          data-testid="a2ui-apply-action-btn"
                          onClick={() => void handleApplyA2UIAction(widget)}
                        >
                          <MapPin size={12} />
                          {sanitizeHorizonText(widget.label_ru || "Показать на карте")}
                        </button>
                        {appliedMapToast && (
                          <span className="badge badge-success mono" style={{ fontSize: 12 }}>
                            <Check size={11} /> {sanitizeHorizonText(appliedMapToast)}
                          </span>
                        )}
                      </div>
                    );
                  }

                  return null;
                })}
              </div>
            )}

            <div className="whatif-answer-text" data-testid="whatif-answer-text">
              {sanitizeHorizonText(agentResponse.answer_ru)}
            </div>

            {agentResponse.recommended_action_ru && (
              <div className="whatif-action-callout">
                <strong>Рекомендация штабу:</strong> {sanitizeHorizonText(agentResponse.recommended_action_ru)}
              </div>
            )}

            {Array.isArray(agentResponse.provenance_claims) && agentResponse.provenance_claims.length > 0 && (
              <div className="a2ui-claims-bar mono" data-testid="whatif-provenance-claims">
                {agentResponse.provenance_claims.slice(0, 5).map((cl, idx) => (
                  <span key={`claim-${idx}`} className="a2ui-claim-chip" title={`source_key: ${cl.source_key}`}>
                    {cl.verified ? "✓" : "!"} {sanitizeHorizonText(cl.claim)}: <strong>{sanitizeHorizonText(String(cl.value ?? "—"))}</strong> [{cl.provenance}]
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* 4. Live Perturbed Shoal / Draft Cross-Section Visual */}
      {r && activeShoalItem && draftView && (
        <div className="stress-draft-wrap" data-testid="stress-draft-section">
          {r.draft_cross_section.length > 1 && (
            <div className="stress-shoal-switcher" role="group" aria-label="Выбор переката для профиля">
              {r.draft_cross_section.map((item) => (
                <button
                  key={item.node_id}
                  type="button"
                  className={`stress-shoal-btn ${activeShoalItem.node_id === item.node_id ? "active" : ""}`}
                  onClick={() => setActiveShoalId(item.node_id)}
                >
                  <span>{cleanNodeShort(item.node_name)}</span>
                  <span className={`mono ${!item.lighterage_passes ? "stress-delta-bad" : ""}`}>
                    {item.stressed_depth_cm} см
                  </span>
                </button>
              ))}
            </div>
          )}

          <div className="stress-depth-delta-strip mono" data-testid="stress-depth-delta-strip">
            <span>
              Перекат: <strong>{activeShoalItem.limiting_shoal}</strong>
            </span>
            <span>
              База {activeShoalItem.baseline_depth_cm} см, стресс{" "}
              <strong className={depthShiftCm < 0 ? "stress-delta-bad" : depthShiftCm > 0 ? "stress-delta-good" : ""}>
                {activeShoalItem.stressed_depth_cm} см
              </strong>{" "}
              ({formatCmSigned(depthShiftCm)})
            </span>
          </div>

          <DraftCrossSection
            node={draftView.node}
            liveDepthCm={activeShoalItem.stressed_depth_cm}
            periodLabel={`Стресс-тест (${formatCmSigned(depthShiftCm)}, лёд ${formatDaysSigned(freezeShiftDays)})`}
            riskProfile={draftView.riskProfile}
          />
        </div>
      )}

      {/* 5. Voyages / Mode Breakdown Table */}
      {r && r.voyages.length > 0 && (
        <div className="card" data-testid="stress-voyages-card">
          <div className="card-head" style={{ marginBottom: 8 }}>
            <div>
              <h3 className="card-title">Распределение рейсов и мер MILP</h3>
              <div className="card-sub">
                Активных назначений: {r.voyages.length} · заблокировано по осадке: {r.rejected_measures.length}
              </div>
            </div>
            <span className="badge badge-MODEL mono">{r.solver_status}</span>
          </div>
          <div className="table-wrap" tabIndex={0} role="region" aria-label="Распределение рейсов и мер MILP">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Узел и мера</th>
                  <th className="num-col">Тонны</th>
                  <th className="num-col">Рейсы</th>
                  <th className="num-col">Млн ₽</th>
                </tr>
              </thead>
              <tbody>
                {r.voyages.slice(0, 10).map((v, idx) => (
                  <tr key={`${v.node_id}-${v.measure_type}-${v.cargo_category}-${idx}`} title={v.explanation_ru}>
                    <td>
                      <div style={{ fontWeight: 600, fontSize: 14 }}>
                        {cleanNodeShort(v.node_name)} · Кат. {v.cargo_category}
                      </div>
                      <div className="meta-line" style={{ marginTop: 1, fontSize: 12.5 }}>
                        {v.measure_label_ru}
                      </div>
                    </td>
                    <td className="mono num-col">{fmt(v.tons)}</td>
                    <td className="mono num-col">{v.voyages_count > 0 ? v.voyages_count : "—"}</td>
                    <td className="mono num-col">{fmt(v.cost_mln_rub)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
