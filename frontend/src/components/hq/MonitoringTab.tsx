import { useMemo, useState } from "react";
import type { ColumnDef } from "@tanstack/react-table";
import { Plane, Ship, Truck, Waves, type LucideIcon } from "lucide-react";
import type { RerouteAction } from "../../api/client";
import { useOps } from "../../ops/context";
import {
  RISK_META,
  addDays,
  fmtDate,
  fmtNum,
  fmtPct,
  nodeMatchesFilter,
  nodeStateAt,
  regionIdsFor,
  riskRank,
  worstRisk,
  type RiskStatus,
} from "../../ops/model";
import { MEASURE_FLEET_TYPE, MEASURE_RU } from "../../ops/transport";
import { averageLoadPct } from "../TransportLoadIcon";
import { RiskBadge, RiskDot } from "../geo/GeoOverlay";
import { DataTable } from "./DataTable";
import { Card, HqHeader, ProvTag } from "./ui";
import { humanizePlanText } from "../../ops/labels";

type Sub = "deliveries" | "fleet" | "settlements";

const FLEET_ICON: Record<string, LucideIcon> = {
  RIVER_STANDARD: Ship,
  LIGHTERAGE_BARGE: Waves,
  WINTER_ROAD: Truck,
  AVIATION_AN26: Plane,
};

interface DeliveryRow extends RerouteAction {
  regionId: string;
  dueDate: string | null;
  nodeStatus: RiskStatus;
}

interface FleetRow {
  id: string;
  regionId: string;
  region: string;
  type: string;
  name: string;
  rivers: string;
  capacity: number;
  voyages: number;
  tons: number;
  loadPct: number | null;
  status: RiskStatus;
  provenance: string;
}

interface SettlementRow {
  id: string;
  name: string;
  river: string;
  population: number | null;
  demand: number | null;
  cat1: number | null;
  delivered: number | null;
  factPct: number | null;
  status: RiskStatus;
  depth: number | null;
  provenance: string;
}

export function MonitoringTab() {
  const { bundles, filter, date } = useOps();
  const [sub, setSub] = useState<Sub>("deliveries");
  const list = regionIdsFor(filter).map((id) => bundles[id]).filter(Boolean);

  const nodeStatus = (regionId: string, nodeId: string): RiskStatus => {
    const b = bundles[regionId];
    const n = b?.forecast?.nodes.find((x) => x.node_id === nodeId);
    return n && date ? nodeStateAt(n, b.scrubber, date).status : "unknown";
  };

  const deliveries = useMemo<DeliveryRow[]>(
    () =>
      list.flatMap((b) =>
        (b.plan?.actions ?? [])
          .filter((a) => nodeMatchesFilter(a.river, filter))
          .map((a) => ({
            ...a,
            regionId: b.regionId,
            dueDate: b.scrubber?.as_of_date ? addDays(b.scrubber.as_of_date, a.lead_time_days) : null,
            nodeStatus: nodeStatus(b.regionId, a.node_id),
          }))
      ),
    [list, filter, date]
  );

  const fleet = useMemo<FleetRow[]>(
    () =>
      list.flatMap((b) =>
        (b.region?.fleet ?? []).map((f) => {
          const acts = (b.plan?.actions ?? []).filter((a) => MEASURE_FLEET_TYPE[a.measure_type] === f.type && nodeMatchesFilter(a.river, filter));
          const tons = acts.reduce((s, a) => s + a.tons, 0);
          const voyages = acts.reduce((s, a) => s + (a.voyages_count ?? 0), 0);
          const statuses = Array.from(new Set(acts.map((a) => nodeStatus(b.regionId, a.node_id))));
          return {
            id: `${b.regionId}:${f.type}`,
            regionId: b.regionId,
            region: b.region?.short_name ?? b.regionId,
            type: f.type,
            name: f.name,
            rivers: Array.from(new Set(acts.map((a) => a.river))).join(", ") || "—",
            capacity: f.capacity_tons,
            voyages,
            tons,
            loadPct: voyages > 0 ? averageLoadPct(tons, f.capacity_tons, voyages) : null,
            status: statuses.length ? (statuses.every((s) => s === "unknown") ? "unknown" : worstRisk(statuses.filter((s) => s !== "unknown"))) : "unknown",
            provenance: f.provenance,
          };
        })
      ),
    [list, filter, date]
  );

  const settlements = useMemo<SettlementRow[]>(
    () =>
      list.flatMap((b) =>
        (b.region?.nodes ?? [])
          .filter((n) => nodeMatchesFilter(n.river, filter))
          .map((n) => {
            const fn = b.forecast?.nodes.find((x) => x.node_id === n.node_id);
            const st = fn && date ? nodeStateAt(fn, b.scrubber, date) : null;
            const demand = n.demand_cat1_tons != null && n.demand_cat2_tons != null ? n.demand_cat1_tons + n.demand_cat2_tons : null;
            return {
              id: n.node_id,
              name: n.name,
              river: n.river,
              population: n.population ?? null,
              demand,
              cat1: n.demand_cat1_tons ?? null,
              delivered: n.delivered_fact_tons ?? null,
              factPct: demand && n.delivered_fact_tons != null ? (100 * n.delivered_fact_tons) / demand : null,
              status: st?.status ?? "unknown",
              depth: st?.depthCm ?? null,
              provenance: n.provenance,
            };
          })
      ),
    [list, filter, date]
  );

  const deliveryCols = useMemo<ColumnDef<DeliveryRow, unknown>[]>(
    () => [
      { id: "status", header: "Участок", accessorFn: (r) => riskRank(r.nodeStatus), cell: ({ row }) => <RiskBadge status={row.original.nodeStatus} /> },
      { id: "node", header: "Пункт", accessorFn: (r) => r.node_name, cell: ({ row }) => <span className="cell-title"><strong>{row.original.node_name.split("(")[0]}</strong><span className="muted">{row.original.river}</span></span> },
      { id: "measure", header: "Мера", accessorFn: (r) => MEASURE_RU[r.measure_type] ?? r.measure_type },
      { id: "cat", header: "Кат.", accessorFn: (r) => r.cargo_category },
      { id: "tons", header: "Тонн", accessorFn: (r) => r.tons, cell: ({ getValue }) => <span className="tnum">{fmtNum(getValue() as number)}</span> },
      { id: "voy", header: "Рейсы", accessorFn: (r) => r.voyages_count ?? null, cell: ({ getValue }) => <span className="tnum">{fmtNum(getValue() as number | null)}</span> },
      { id: "cost", header: "Млн ₽", accessorFn: (r) => r.cost_mln_rub, cell: ({ getValue }) => <span className="tnum">{fmtNum(getValue() as number, 1)}</span> },
      { id: "due", header: "Срок (план)", accessorFn: (r) => r.dueDate ?? "", cell: ({ row }) => <span className="tnum">{fmtDate(row.original.dueDate)}</span> },
      { id: "gps", header: "GPS факт", enableSorting: false, cell: () => <span className="muted" title="GPS-трекинг судов в данных нет: позиции по модельному плану">нет данных · модельный план</span> },
    ],
    []
  );

  const fleetCols = useMemo<ColumnDef<FleetRow, unknown>[]>(
    () => [
      {
        id: "type",
        header: "Тип",
        accessorFn: (r) => r.name,
        cell: ({ row }) => {
          const Icon = FLEET_ICON[row.original.type] ?? Ship;
          return (
            <span className="cell-icon">
              <Icon size={16} aria-hidden="true" />
              <span className="cell-title">
                <strong>{row.original.name.split("(")[0]}</strong>
                <span className="muted">{row.original.region}</span>
              </span>
            </span>
          );
        },
      },
      { id: "rivers", header: "Река", accessorFn: (r) => r.rivers },
      { id: "cap", header: "Вместимость, т", accessorFn: (r) => r.capacity, cell: ({ getValue }) => <span className="tnum">{fmtNum(getValue() as number, 2)}</span> },
      { id: "voy", header: "Рейсы (план)", accessorFn: (r) => r.voyages, cell: ({ getValue }) => <span className="tnum">{fmtNum(getValue() as number)}</span> },
      { id: "tons", header: "Тонн (план)", accessorFn: (r) => r.tons, cell: ({ getValue }) => <span className="tnum">{fmtNum(getValue() as number)}</span> },
      {
        id: "load",
        header: "Загрузка",
        accessorFn: (r) => r.loadPct ?? -1,
        cell: ({ row }) => (
          <span className="load-ind" title="Средняя загрузка рейса по плану">
            <span className="load-track">
              <span className="load-fill" style={{ width: `${Math.min(100, row.original.loadPct ?? 0)}%` }} />
            </span>
            <span className="tnum">{row.original.loadPct == null ? "нет данных" : `${Math.round(row.original.loadPct)}%`}</span>
          </span>
        ),
      },
      {
        id: "status",
        header: "Статус маршрута",
        accessorFn: (r) => riskRank(r.status),
        cell: ({ row }) => (
          <span className="cell-icon">
            <RiskDot status={row.original.status} /> {RISK_META[row.original.status].short}
          </span>
        ),
      },
      { id: "gps", header: "Позиция", enableSorting: false, cell: () => <span className="muted" title="GPS-трекинг судов в данных нет: позиции по модельному плану">нет данных · модельный план</span> },
    ],
    []
  );

  const settlementCols = useMemo<ColumnDef<SettlementRow, unknown>[]>(
    () => [
      { id: "status", header: "Статус", accessorFn: (r) => riskRank(r.status), cell: ({ row }) => <RiskBadge status={row.original.status} /> },
      { id: "name", header: "Населённый пункт / узел", accessorFn: (r) => r.name, cell: ({ row }) => <span className="cell-title"><strong>{row.original.name}</strong><span className="muted">{row.original.river}</span></span> },
      { id: "pop", header: "Население", accessorFn: (r) => r.population, cell: ({ getValue }) => <span className="tnum">{fmtNum(getValue() as number | null)}</span> },
      { id: "demand", header: "Спрос, т", accessorFn: (r) => r.demand, cell: ({ getValue }) => <span className="tnum">{fmtNum(getValue() as number | null)}</span> },
      { id: "fact", header: "Завезено 2026", accessorFn: (r) => r.factPct, cell: ({ row }) => <span className="tnum">{fmtNum(row.original.delivered)} т · {fmtPct(row.original.factPct)}</span> },
      { id: "depth", header: "Глубина на дату", accessorFn: (r) => r.depth, cell: ({ getValue }) => <span className="tnum">{getValue() == null ? "нет данных" : `${getValue()} см`}</span> },
      { id: "stock", header: "Остаток склада", enableSorting: false, cell: () => <span className="muted">нет данных складов</span> },
    ],
    []
  );

  return (
    <div className="hq-page" data-testid="tab-monitoring">
      <HqHeader title="Мониторинг логистики" />
      <div className="ui-seg sub-tabs" role="tablist" aria-label="Разделы мониторинга">
        {(
          [
            ["deliveries", "Поставки"],
            ["fleet", "Флот"],
            ["settlements", "Населённые пункты и склады"],
          ] as const
        ).map(([id, label]) => (
          <button key={id} type="button" role="tab" aria-selected={sub === id} className={`ui-seg-btn ${sub === id ? "is-active" : ""}`} onClick={() => setSub(id)} data-testid={`mon-sub-${id}`}>
            {label}
          </button>
        ))}
      </div>
      <Card>
        {sub === "deliveries" && (
          <DataTable
            testId="table-deliveries"
            data={deliveries}
            columns={deliveryCols}
            searchPlaceholder="Поиск поставок"
            initialSort={[{ id: "status", desc: true }]}
            renderDetail={(r) => (
              <div className="alert-detail">
                <p>{humanizePlanText(r.explanation_ru)}</p>
                <p className="muted small">
                  {r.measure_label_ru}
                  {(r.required_draft_cm ?? 0) > 0
                    ? ` · глубина ${fmtNum(r.physical_depth_cm ?? null)} см · осадка ${fmtNum(r.required_draft_cm ?? null)} см · запас под килем ${fmtNum(r.under_keel_clearance_cm ?? null)} см`
                    : ""}
                  <ProvTag p={r.provenance} />
                </p>
              </div>
            )}
          />
        )}
        {sub === "fleet" && (
          <DataTable
            testId="table-fleet"
            data={fleet}
            columns={fleetCols}
            searchPlaceholder="Поиск по флоту"
            renderDetail={(r) => (
              <div className="alert-detail">
                <p>{r.name}</p>
                <p className="muted small">
                  Расчётный тип флота из данных региона. Фактические позиции судов (GPS/АИС) в прототип не поступают — показан план рейсов.
                </p>
              </div>
            )}
          />
        )}
        {sub === "settlements" && (
          <DataTable
            testId="table-settlements"
            data={settlements}
            columns={settlementCols}
            searchPlaceholder="Поиск пунктов"
            initialSort={[{ id: "status", desc: true }]}
            renderDetail={(r) => (
              <div className="alert-detail">
                <p>
                  Спрос 1-й категории: <b className="tnum">{fmtNum(r.cat1)} т</b> из {fmtNum(r.demand)} т.
                </p>
                <p className="muted small">Складские остатки в открытых данных отсутствуют — значения не подставляются.</p>
              </div>
            )}
          />
        )}
      </Card>
    </div>
  );
}
