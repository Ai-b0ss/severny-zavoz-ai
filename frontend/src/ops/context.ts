import { createContext, useContext } from "react";
import type {
  Compare2026Response,
  HitlJournalResponse,
  ProvenanceResponse,
  RegionForecast,
  RegionItem,
  ReroutePlan,
} from "../api/client";
import type { AuditEvent, OpsSnapshot } from "../api/ops";
import type {
  AlertLifecycle,
  AlertStateMap,
  ForecastScrubber,
  HqTab,
  LocalJournalEntry,
  OpsAlert,
  RiverFilter,
} from "./model";

export interface RegionBundle {
  regionId: string;
  region: RegionItem | undefined;
  forecast: RegionForecast | undefined;
  scrubber: ForecastScrubber | undefined;
  plan: ReroutePlan | undefined;
  compare: Compare2026Response | undefined;
  journal: HitlJournalResponse | undefined;
  loading: boolean;
  error: string | null;
  forecastUpdatedAt: number;
  refetchForecast: () => Promise<unknown>;
  refetchJournal: () => Promise<unknown>;
}

export interface OptimizationTarget {
  regionId: string;
  nodeId: string | null;
  alertId: string | null;
}

export interface OpsContextValue {
  regions: RegionItem[];
  bundles: Record<string, RegionBundle>;
  provenance: ProvenanceResponse | undefined;
  opsStorageReady: boolean | null;
  reportOpsStorageReady: (ready: boolean) => void;
  filter: RiverFilter;
  setFilter: (f: RiverFilter) => void;
  date: string | null;
  setDate: (d: string) => void;
  tab: HqTab;
  setTab: (t: HqTab) => void;
  alerts: OpsAlert[];
  alertStates: AlertStateMap;
  setAlertStatus: (alert: OpsAlert, status: AlertLifecycle, note?: string) => void;
  journal: LocalJournalEntry[];
  addJournal: (e: Omit<LocalJournalEntry, "id" | "at" | "source">) => void;
  showOnMap: (target: { lon: number | null; lat: number | null; regionId: string; river?: string | null }) => void;
  openOptimization: (t: OptimizationTarget) => void;
  optimizationTarget: OptimizationTarget | null;
  focusAlertId: string | null;
  setFocusAlertId: (id: string | null) => void;
  /** Node to open in the forecast tab («Открыть в Штабе» from the map). */
  focusNodeId: string | null;
  setFocusNodeId: (id: string | null) => void;
  /** HQ server (PostgreSQL storage): availability, the snapshot on the date, the unified audit. */
  server: {
    ready: boolean;
    snapshot: OpsSnapshot | null;
    audit: AuditEvent[];
    error: string | null;
    refresh: () => void;
  };
}

export const OpsContext = createContext<OpsContextValue | null>(null);

export function useOps(): OpsContextValue {
  const v = useContext(OpsContext);
  if (!v) throw new Error("OpsContext is missing");
  return v;
}
