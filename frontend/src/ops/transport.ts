import type { MeasureType, RegionFleetItem, RegionItem, RerouteAction } from "../api/client";
import type { TransportKind } from "../components/TransportLoadIcon";

/** Fleet type of the region dataset that carries a measure. */
export const MEASURE_FLEET_TYPE: Partial<Record<MeasureType, string>> = {
  ACCELERATE_RIVER: "RIVER_STANDARD",
  PARTIAL_LOAD: "RIVER_STANDARD",
  REALLOCATE_VESSEL: "RIVER_STANDARD",
  LIGHTERAGE: "LIGHTERAGE_BARGE",
  WINTER_ROAD: "WINTER_ROAD",
  AVIATION_LAST_RESORT: "AVIATION_AN26",
};

/** Silhouette for a fleet entry, read from its dataset type and description. */
export function kindForFleet(f: RegionFleetItem | undefined, measure: MeasureType): TransportKind {
  const type = f?.type ?? MEASURE_FLEET_TYPE[measure] ?? "";
  if (type === "LIGHTERAGE_BARGE") return "barge";
  if (type === "WINTER_ROAD") return "truck";
  if (type === "AVIATION_AN26") return "an26";
  const name = f?.name ?? "";
  if (/толкач/i.test(name)) return "pusherBarge";
  if (/танкер/i.test(name) && !/сухогруз/i.test(name)) return "tanker";
  return "dryCargo";
}

export interface TransportGroup {
  key: string;
  kind: TransportKind;
  fleetType: string;
  label: string;
  tons: number;
  voyages: number;
  /** null when the region dataset has no capacity for this fleet type → «н/д». */
  capacityTons: number | null;
  costMlnRub: number;
  measures: MeasureType[];
}

export interface CargoOnlyGroup {
  key: "UNMET_DEMAND" | "DEFERRED";
  label: string;
  tons: number;
}

/** Plan actions grouped per transport type, capacities straight from the region catalog. */
export function groupByTransport(
  actions: RerouteAction[],
  region: RegionItem | undefined
): { groups: TransportGroup[]; cargo: CargoOnlyGroup[] } {
  const groups = new Map<string, TransportGroup>();
  const cargo = new Map<string, CargoOnlyGroup>();
  for (const a of actions) {
    const mt = a.measure_type as string;
    if (mt === "UNMET_DEMAND" || mt === "DEFERRED") {
      const key = mt as CargoOnlyGroup["key"];
      const prev = cargo.get(key) ?? { key, label: key === "UNMET_DEMAND" ? "Недовоз (неудовлетворённый спрос)" : "Отложенный груз", tons: 0 };
      prev.tons += a.tons;
      cargo.set(key, prev);
      continue;
    }
    const fleetType = MEASURE_FLEET_TYPE[a.measure_type];
    if (!fleetType) continue;
    const fleet = region?.fleet?.find((f) => f.type === fleetType);
    const g =
      groups.get(fleetType) ??
      ({
        key: fleetType,
        kind: kindForFleet(fleet, a.measure_type),
        fleetType,
        label: fleet?.name.split("(")[0].trim() ?? fleetType,
        tons: 0,
        voyages: 0,
        capacityTons: fleet?.capacity_tons ?? null,
        costMlnRub: 0,
        measures: [],
      } as TransportGroup);
    g.tons += a.tons;
    g.voyages += a.voyages_count ?? 0;
    g.costMlnRub += a.cost_mln_rub;
    if (!g.measures.includes(a.measure_type)) g.measures.push(a.measure_type);
    groups.set(fleetType, g);
  }
  const order = ["RIVER_STANDARD", "LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"];
  return {
    groups: [...groups.values()].sort((a, b) => order.indexOf(a.fleetType) - order.indexOf(b.fleetType)),
    cargo: [...cargo.values()],
  };
}

export const MEASURE_RU: Record<string, string> = {
  ACCELERATE_RIVER: "Ускоренный рейс",
  PARTIAL_LOAD: "Частичная загрузка",
  REALLOCATE_VESSEL: "Перераспределение судна",
  LIGHTERAGE: "Перевалка на баржи",
  WINTER_ROAD: "Автозимник",
  AVIATION_LAST_RESORT: "Авиадоставка",
  UNMET_DEMAND: "Недовоз",
  DEFERRED: "Отложено",
};
