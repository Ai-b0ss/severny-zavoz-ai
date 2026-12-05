import { useEffect, useState } from "react";
import type { RerouteAction } from "../api/client";

export type DispositionStatus = "PENDING" | "ACCEPTED" | "MODIFIED" | "REJECTED";

export interface DispositionRecord {
  status: DispositionStatus;
  updatedAt: string;
  note?: string;
}

export type DispositionMap = Record<string, DispositionRecord>;

const STORAGE_KEY = "sz-hitl-dispositions-v2";
const EVENT_NAME = "sz-hitl-dispositions-changed";

export const DISPOSITION_LABEL_RU: Record<DispositionStatus, string> = {
  PENDING: "Ожидает",
  ACCEPTED: "Принято",
  MODIFIED: "Изменено",
  REJECTED: "Отклонено",
};

/**
 * Fingerprints each recommendation by its operational & physical payload (tonnage, cost,
 * voyages, outbound/return depths and drafts) so recalculating water_drop_cm, p05 shifts,
 * or toggles resets stale ACCEPTED/REJECTED marks back to PENDING automatically.
 */
export function makeActionDispositionKey(regionId: string, action: RerouteAction, index: number): string {
  const volumeTons = Number(action.tons ?? 0).toFixed(1);
  const costMln = Number(action.cost_mln_rub ?? 0).toFixed(2);
  const voyages = action.voyages_count ?? 0;
  const physDepth = action.physical_depth_cm ?? 0;
  const reqDraft = action.required_draft_cm ?? 0;
  const retDepth = action.return_depth_cm ?? 0;
  const reqEmpty = action.required_empty_draft_cm ?? 0;
  return `${regionId}::${action.node_id}::${action.measure_type}::cat${action.cargo_category}::t${volumeTons}::c${costMln}::v${voyages}::p${physDepth}::d${reqDraft}::r${retDepth}::e${reqEmpty}::${index}`;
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
  actions.forEach((a, idx) => {
    const rec = dispositions[makeActionDispositionKey(regionId, a, idx)];
    const st = rec?.status ?? "PENDING";
    if (st === "ACCEPTED") accepted += 1;
    else if (st === "MODIFIED") modified += 1;
    else if (st === "REJECTED") rejected += 1;
    else pending += 1;
  });
  return { accepted, modified, rejected, pending, total: actions.length };
}
