import { useCallback, useEffect, useState } from "react";
import {
  api,
  getCachedOpsStorageReady,
  isStorageUnavailableError,
  resolveOpsStorageReady,
  setCachedOpsStorageReady,
  type HitlJournalEntry,
  type RerouteAction,
} from "../api/client";

export type DispositionStatus = "PENDING" | "ACCEPTED" | "MODIFIED" | "REJECTED";

export interface DispositionRecord {
  status: DispositionStatus;
  updatedAt: string;
  note?: string;
}

export type DispositionMap = Record<string, DispositionRecord>;

export interface LatchReasonOption {
  code: string;
  label_ru: string;
}

export const LATCH_REASON_OPTIONS: LatchReasonOption[] = [
  { code: "FLEET_LIMIT", label_ru: "Ограничение флота" },
  { code: "ICE_HYDRO_CONDITION", label_ru: "Ледовая/путевая обстановка" },
  { code: "HQ_PRIORITY_411FZ", label_ru: "Приоритет штаба 411-ФЗ" },
  { code: "BUDGET_CAP", label_ru: "Бюджетный лимит" },
  { code: "OTHER", label_ru: "Иная причина" },
];

export const LATCH_REASON_LABEL_MAP: Record<string, string> = Object.fromEntries(
  LATCH_REASON_OPTIONS.map((o) => [o.code, o.label_ru])
);

const STORAGE_KEY = "sz-hitl-dispositions-v2";
const EVENT_NAME = "sz-hitl-dispositions-changed";
const LATCH_STORAGE_KEY = "sz-hitl-latch-journal-v1";
const LATCH_EVENT_NAME = "sz-hitl-latch-journal-changed";

export function makeSolverActionKey(action: RerouteAction): string {
  return `${action.node_id}:${action.measure_type}:${action.cargo_category}`;
}

export const DISPOSITION_LABEL_RU: Record<DispositionStatus, string> = {
  PENDING: "Ожидает",
  ACCEPTED: "Принято",
  MODIFIED: "Изменено",
  REJECTED: "Отклонено",
};

/**
 * Builds the semantic operational & physical fingerprint for a single recommendation
 * (excluding mutable array index so switching season filters preserves HITL marks,
 * while recalculating water_drop_cm, p05 shifts, or toggles still resets stale marks).
 */
function makeActionSemanticBase(regionId: string, action: RerouteAction): string {
  const volumeTons = Number(action.tons ?? 0).toFixed(1);
  const costMln = Number(action.cost_mln_rub ?? 0).toFixed(2);
  const voyages = action.voyages_count ?? 0;
  const physDepth = action.physical_depth_cm ?? 0;
  const reqDraft = action.required_draft_cm ?? 0;
  const retDepth = action.return_depth_cm ?? 0;
  const reqEmpty = action.required_empty_draft_cm ?? 0;
  return `${regionId}::${action.node_id}::${action.measure_type}::cat${action.cargo_category}::t${volumeTons}::c${costMln}::v${voyages}::p${physDepth}::d${reqDraft}::r${retDepth}::e${reqEmpty}`;
}

export function makeActionDispositionKey(
  regionId: string,
  action: RerouteAction,
  duplicateOccurrence = 0
): string {
  const base = makeActionSemanticBase(regionId, action);
  return duplicateOccurrence > 0 ? `${base}::dup${duplicateOccurrence}` : base;
}

/**
 * Generates stable semantic disposition keys for an action list without coupling
 * unique actions to their array position. Rare identical actions within the same
 * list are disambiguated by occurrence count within their own semantic signature.
 */
export function makeActionDispositionKeys(regionId: string, actions: RerouteAction[]): string[] {
  const seen = new Map<string, number>();
  return actions.map((action) => {
    const base = makeActionSemanticBase(regionId, action);
    const occ = seen.get(base) ?? 0;
    seen.set(base, occ + 1);
    return occ > 0 ? `${base}::dup${occ}` : base;
  });
}

export function readDispositions(): DispositionMap {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object") return {};
    return parsed as DispositionMap;
  } catch {
    return {};
  }
}

export function writeDispositions(next: DispositionMap): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    /* ignore storage quota errors */
  }
  window.dispatchEvent(new CustomEvent(EVENT_NAME));
}

export function setActionDisposition(
  key: string,
  status: DispositionStatus,
  note?: string
): DispositionMap {
  const current = readDispositions();
  const next: DispositionMap = { ...current };
  if (status === "PENDING") {
    delete next[key];
  } else {
    next[key] = {
      status,
      updatedAt: new Date().toISOString(),
      ...(note ? { note } : {}),
    };
  }
  writeDispositions(next);
  return next;
}

export function useDispositions(): {
  dispositions: DispositionMap;
  setStatus: (key: string, status: DispositionStatus, note?: string) => void;
  clearRegion: (regionId: string) => void;
} {
  const [dispositions, setDispositions] = useState<DispositionMap>(() => readDispositions());

  useEffect(() => {
    const sync = () => setDispositions(readDispositions());
    window.addEventListener(EVENT_NAME, sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(EVENT_NAME, sync);
      window.removeEventListener("storage", sync);
    };
  }, []);

  const setStatus = (key: string, status: DispositionStatus, note?: string) => {
    const updated = setActionDisposition(key, status, note);
    setDispositions(updated);
  };

  const clearRegion = (regionId: string) => {
    const current = readDispositions();
    const prefix = `${regionId}::`;
    const next: DispositionMap = {};
    for (const [k, v] of Object.entries(current)) {
      if (!k.startsWith(prefix)) next[k] = v;
    }
    writeDispositions(next);
    setDispositions(next);
  };

  return { dispositions, setStatus, clearRegion };
}

export function summarizeDispositions(
  regionId: string,
  actions: RerouteAction[],
  dispositions: DispositionMap
): { accepted: number; modified: number; rejected: number; pending: number; total: number } {
  let accepted = 0;
  let modified = 0;
  let rejected = 0;
  let pending = 0;
  const keys = makeActionDispositionKeys(regionId, actions);
  keys.forEach((key) => {
    const rec = dispositions[key];
    const st = rec?.status ?? "PENDING";
    if (st === "ACCEPTED") accepted += 1;
    else if (st === "MODIFIED") modified += 1;
    else if (st === "REJECTED") rejected += 1;
    else pending += 1;
  });
  return { accepted, modified, rejected, pending, total: actions.length };
}

function latchEntryFingerprint(entry: HitlJournalEntry): string {
  if (entry.idempotency_key) return `idem:${entry.idempotency_key}`;
  if (entry.commit_id) return `cid:${entry.commit_id}`;
  return `q:${entry.region_id}:${entry.quote_id}:${entry.plan_sha256}`;
}

export function readAllLatchJournal(): HitlJournalEntry[] {
  try {
    const raw = localStorage.getItem(LATCH_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? (parsed as HitlJournalEntry[]) : [];
  } catch {
    return [];
  }
}

export function readLatchJournal(regionId?: string): HitlJournalEntry[] {
  const all = readAllLatchJournal();
  if (!regionId) return all;
  return all.filter((e) => e.region_id === regionId);
}

function writeAllLatchJournal(entries: HitlJournalEntry[]): void {
  try {
    localStorage.setItem(LATCH_STORAGE_KEY, JSON.stringify(entries.slice(0, 80)));
  } catch {
    /* ignore storage quota errors */
  }
  window.dispatchEvent(new CustomEvent(LATCH_EVENT_NAME));
}

export function saveLatchJournalEntry(entry: HitlJournalEntry): HitlJournalEntry[] {
  const current = readAllLatchJournal();
  const fp = latchEntryFingerprint(entry);
  const filtered = current.filter((e) => latchEntryFingerprint(e) !== fp);
  const next = [entry, ...filtered];
  writeAllLatchJournal(next);
  return next.filter((e) => e.region_id === entry.region_id);
}

export function mergeLatchJournalForRegion(
  regionId: string,
  serverEntries: HitlJournalEntry[]
): HitlJournalEntry[] {
  const current = readAllLatchJournal();
  const otherRegions = current.filter((e) => e.region_id !== regionId);
  const localRegion = current.filter((e) => e.region_id === regionId);
  const mergedMap = new Map<string, HitlJournalEntry>();
  for (const e of serverEntries) {
    mergedMap.set(latchEntryFingerprint(e), e);
  }
  for (const e of localRegion) {
    const fp = latchEntryFingerprint(e);
    if (!mergedMap.has(fp)) mergedMap.set(fp, e);
  }
  const regionMerged = Array.from(mergedMap.values()).sort((a, b) =>
    String(b.committed_at_utc ?? "").localeCompare(String(a.committed_at_utc ?? ""))
  );
  writeAllLatchJournal([...regionMerged, ...otherRegions]);
  return regionMerged;
}

export function useLatchJournal(
  regionId: string,
  opsStorageReady?: boolean | null
): {
  entries: HitlJournalEntry[];
  addEntry: (entry: HitlJournalEntry) => void;
  refresh: () => void;
} {
  const [entries, setEntries] = useState<HitlJournalEntry[]>(() => readLatchJournal(regionId));

  const fetchFromServer = useCallback(() => {
    if (opsStorageReady === false) {
      return () => {};
    }
    let cancelled = false;
    const knownReady = opsStorageReady ?? getCachedOpsStorageReady();
    if (knownReady === false) {
      return () => {
        cancelled = true;
      };
    }

    const load = async () => {
      const ready = knownReady ?? (await resolveOpsStorageReady());
      if (cancelled || ready === false) return;
      try {
        const resp = await api.getHitlJournal(regionId);
        if (cancelled) return;
        if (resp && Array.isArray(resp.entries)) {
          const merged = mergeLatchJournalForRegion(regionId, resp.entries);
          setEntries(merged);
        }
      } catch (err) {
        if (isStorageUnavailableError(err)) {
          setCachedOpsStorageReady(false);
        }
        /* localStorage fallback remains active offline */
      }
    };

    void load();
    return () => {
      cancelled = true;
    };
  }, [regionId, opsStorageReady]);

  useEffect(() => {
    setEntries(readLatchJournal(regionId));
    return fetchFromServer();
  }, [regionId, fetchFromServer]);

  useEffect(() => {
    const sync = () => setEntries(readLatchJournal(regionId));
    window.addEventListener(LATCH_EVENT_NAME, sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(LATCH_EVENT_NAME, sync);
      window.removeEventListener("storage", sync);
    };
  }, [regionId]);

  const addEntry = useCallback((entry: HitlJournalEntry) => {
    const updated = saveLatchJournalEntry(entry);
    setEntries(updated);
  }, []);

  const refresh = useCallback(() => {
    fetchFromServer();
  }, [fetchFromServer]);

  return { entries, addEntry, refresh };
}
