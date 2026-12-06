import { useEffect, useMemo, useState } from "react";
import type { ColumnDef } from "@tanstack/react-table";
import { MapPin, Wand2 } from "lucide-react";
import { useOps } from "../../ops/context";
import {
  ALERT_KIND_RU,
  ALERT_LIFECYCLE,
  ALERT_LIFECYCLE_RU,
  RISK_META,
  alertActiveOn,
  fmtDate,
  fmtDateTime,
  nodeMatchesFilter,
  regionIdsFor,
  riskRank,
  type AlertKind,
  type AlertLifecycle,
  type OpsAlert,
} from "../../ops/model";
import { RiskBadge } from "../geo/GeoOverlay";
import { DataTable } from "./DataTable";
import { Card, ErrorNote, HqHeader } from "./ui";

type Scope = "date" | "all";

export function AlertsTab() {
  const ops = useOps();
  const { alerts, alertStates, filter, date, focusAlertId, setFocusAlertId } = ops;
  const [kind, setKind] = useState<AlertKind | "all">("all");
  const [life, setLife] = useState<AlertLifecycle | "all">("all");
  const [scope, setScope] = useState<Scope>("all");

  useEffect(() => {
    if (focusAlertId) setScope("all");
  }, [focusAlertId]);

  const scoped = useMemo(() => {
    const ids = regionIdsFor(filter);
    return alerts
      .filter((a) => ids.includes(a.regionId))
      .filter((a) => filter === "all" || !a.river || nodeMatchesFilter(a.river, filter));
  }, [alerts, filter]);

  const rows = useMemo(() => {
    return scoped
      .filter((a) => kind === "all" || a.kind === kind)
      .filter((a) => life === "all" || (alertStates[a.id]?.status ?? "detected") === life)
      .filter((a) => scope === "all" || (date != null && alertActiveOn(a, date)))
      .sort((a, b) => (a.id === focusAlertId ? -1 : b.id === focusAlertId ? 1 : riskRank(b.severity) - riskRank(a.severity)));
  }, [scoped, alertStates, kind, life, scope, date, focusAlertId]);

  const counts = useMemo(() => {
    const c: Record<AlertLifecycle, number> = { detected: 0, reviewed: 0, decided: 0, resolved: 0 };
    for (const a of scoped) c[alertStates[a.id]?.status ?? "detected"] += 1;
    return c;
  }, [scoped, alertStates]);

  const columns = useMemo<ColumnDef<OpsAlert, unknown>[]>(
    () => [
      {
        id: "severity",
        header: "Серьёзность",
        accessorFn: (a) => riskRank(a.severity),
        cell: ({ row }) => <RiskBadge status={row.original.severity} label={RISK_META[row.original.severity].short} />,
      },
      { id: "kind", header: "Тип", accessorFn: (a) => ALERT_KIND_RU[a.kind] },
      {
        id: "title",
        header: "Угроза",
        accessorFn: (a) => `${a.title} ${a.nodeName ?? ""} ${a.river ?? ""}`,
        cell: ({ row }) => (
          <div className="cell-title">
            <strong>{row.original.title}</strong>
            <span className="muted">{[row.original.river, row.original.nodeName].filter(Boolean).join(" · ") || "Весь регион"}</span>
          </div>
        ),
      },
      {
        id: "valid",
        header: "Период",
        accessorFn: (a) => a.validFrom ?? "",
        cell: ({ row }) => (
          <span className="tnum cell-nowrap">
            {fmtDate(row.original.validFrom)} — {fmtDate(row.original.validTo)}
          </span>
        ),
      },
      {
        id: "status",
        header: "Статус",
        accessorFn: (a) => ALERT_LIFECYCLE.indexOf(alertStates[a.id]?.status ?? "detected"),
        cell: ({ row }) => {
          const cur = alertStates[row.original.id]?.status ?? "detected";
          return (
            <select
              className="ui-select"
              value={cur}
              aria-label="Статус угрозы"
              data-testid="alert-status-select"
              onChange={(e) => ops.setAlertStatus(row.original, e.target.value as AlertLifecycle)}
            >
              {ALERT_LIFECYCLE.map((s) => (
                <option key={s} value={s}>
                  {ALERT_LIFECYCLE_RU[s]}
                </option>
              ))}
            </select>
          );
        },
      },
      {
        id: "actions",
        header: "Действия",
        enableSorting: false,
        cell: ({ row }) => (
          <div className="row-actions">
            <button
              type="button"
              className="ui-btn ui-btn-sm"
              disabled={row.original.lon == null}
              onClick={() => {
                if ((alertStates[row.original.id]?.status ?? "detected") === "detected") {
                  ops.setAlertStatus(row.original, "reviewed", "Просмотрен на карте");
                }
                ops.showOnMap(row.original);
              }}
              data-testid="alert-show-on-map"
            >
              <MapPin size={13} aria-hidden="true" /> Показать на карте
            </button>
            <button
              type="button"
              className="ui-btn ui-btn-sm"
              onClick={() => ops.openOptimization({ regionId: row.original.regionId, nodeId: row.original.nodeId, alertId: row.original.id })}
              data-testid="alert-find-solution"
            >
              <Wand2 size={13} aria-hidden="true" /> Подобрать решение
            </button>
          </div>
        ),
      },
    ],
    [alertStates, ops]
  );

  return (
    <div className="hq-page" data-testid="tab-alerts">
      <HqHeader title="Центр угроз" />
      {ops.server.error && <ErrorNote text={ops.server.error} onRetry={ops.server.refresh} />}
      <div className="life-strip" aria-label="Жизненный цикл угроз">
        {ALERT_LIFECYCLE.map((s, i) => (
          <button
            key={s}
            type="button"
            className={`life-step ${life === s ? "is-active" : ""}`}
            aria-pressed={life === s}
            onClick={() => setLife(life === s ? "all" : s)}
          >
            <span className="life-idx">{i + 1}</span>
            <span>{ALERT_LIFECYCLE_RU[s]}</span>
            <b className="tnum">{counts[s]}</b>
          </button>
        ))}
      </div>
      <Card title="Реестр угроз" sub="Прогнозные — риск срыва навигации по прогнозу глубины; логистические — отклонённые меры и недовоз; технические — качество данных гидропостов. «Решение принято» ещё не значит «Устранена».">
        <DataTable
          testId="alerts-table"
          data={rows}
          columns={columns}
          getRowId={(a) => a.id}
          searchPlaceholder="Поиск по угрозам"
          empty="Угроз по фильтрам нет"
          toolbar={
            <>
              <select className="ui-select" value={kind} onChange={(e) => setKind(e.target.value as AlertKind | "all")} aria-label="Тип угрозы">
                <option value="all">Все типы</option>
                <option value="forecast">Прогнозные</option>
                <option value="logistics">Логистические</option>
                <option value="technical">Технические</option>
              </select>
              <div className="ui-seg ui-seg-sm" role="group" aria-label="Период">
                <button type="button" className={`ui-seg-btn ${scope === "all" ? "is-active" : ""}`} aria-pressed={scope === "all"} onClick={() => setScope("all")}>
                  Все
                </button>
                <button
                  type="button"
                  className={`ui-seg-btn ${scope === "date" ? "is-active" : ""}`}
                  aria-pressed={scope === "date"}
                  onClick={() => {
                    setScope("date");
                    setFocusAlertId(null);
                  }}
                >
                  На выбранную дату
                </button>
              </div>
            </>
          }
          renderDetail={(a) => {
            const st = alertStates[a.id];
            return (
              <div className="alert-detail">
                <p>{a.detail}</p>
                <div className="alert-detail-meta">
                  {a.nodeName && <span>Участок: {a.nodeName}</span>}
                </div>
                {st?.history?.length ? (
                  <ol className="alert-history">
                    {st.history.map((h, i) => (
                      <li key={i}>
                        <span className="tnum">{fmtDateTime(h.at)}</span> — {ALERT_LIFECYCLE_RU[h.status]}
                        {h.note ? ` · ${h.note}` : ""}
                      </li>
                    ))}
                  </ol>
                ) : (
                  <p className="muted">Смен статуса ещё не было.</p>
                )}
              </div>
            );
          }}
        />
      </Card>
    </div>
  );
}
