import { useMemo, useState } from "react";
import type { ColumnDef } from "@tanstack/react-table";
import { useOps } from "../../ops/context";
import { JOURNAL_KIND_RU, fmtDateTime, fmtNum, type JournalKind } from "../../ops/model";
import { DataTable } from "./DataTable";
import { humanizeAuditText } from "../../ops/labels";
import { Card, HqHeader } from "./ui";

/** Audit events worth a dispatcher's attention, in plain words (bootstrap/system noise is skipped). */
const AUDIT_RU: Record<string, { kind: JournalKind; title: string }> = {
  alert_status_changed: { kind: "alert", title: "Изменён статус угрозы" },
  hitl_quote_created: { kind: "decision", title: "Решение подготовлено к подтверждению" },
  hitl_commit: { kind: "decision", title: "Решение диспетчера записано" },
  recommendation_accepted: { kind: "decision", title: "Рекомендация принята" },
  recommendation_rejected: { kind: "decision", title: "Рекомендация отклонена" },
  plan_created: { kind: "run", title: "Сформирован план перевозок" },
  job_succeeded: { kind: "run", title: "Расчёт завершён" },
  job_failed: { kind: "run", title: "Расчёт завершился ошибкой" },
  model_published: { kind: "run", title: "Опубликована новая версия модели" },
};

interface Row {
  id: string;
  at: string;
  kind: JournalKind;
  regionId: string;
  region: string;
  title: string;
  detail: string;
  source: "Сервер штаба" | "Локально";
}

export function JournalTab() {
  const { bundles, journal, regions, server } = useOps();
  const [kind, setKind] = useState<JournalKind | "all">("all");
  const [region, setRegion] = useState<string>("all");
  const regionName = (id: string) => regions.find((r) => r.region_id === id)?.short_name ?? id;

  const rows = useMemo<Row[]>(() => {
    const serverState = server;
    const legacy: Row[] = Object.values(bundles).flatMap((b) =>
      (b.journal?.entries ?? []).map((e) => ({
        id: e.commit_id ?? e.quote_id,
        at: e.committed_at_utc ?? "",
        kind: "decision" as const,
        regionId: e.region_id,
        region: regionName(e.region_id),
        title: `Решение диспетчера: ${e.risk_tier === "red" ? "красный" : "зелёный"} уровень риска, требования 411-ФЗ — ${({ PASS: "в норме", OK: "в норме", WARN: "под риском", FAIL: "нарушение", BREACH: "нарушение" } as Record<string, string>)[e.slo_411fz_status] ?? e.slo_411fz_status}`,
        detail: `${e.reason_text ?? "Без комментария"} · бюджет ${fmtNum(e.delta_cost_mln_rub, 1)} млн ₽, авиарейсы ${fmtNum(e.delta_aviation_flights)} · ${e.approved_by ?? "—"}`,
        source: "Сервер штаба" as const,
      }))
    );
    // Unified HQ audit (PostgreSQL): every alert transition, plan, job and decision
    const audit: Row[] = serverState.ready
      ? serverState.audit
          .filter((e) => AUDIT_RU[e.event_type])
          .map((e) => ({
            id: e.event_id,
            at: e.occurred_at,
            kind: AUDIT_RU[e.event_type].kind,
            regionId: e.region_id ?? "",
            region: e.region_id ? regionName(e.region_id) : "Все регионы",
            title: AUDIT_RU[e.event_type].title,
            detail: humanizeAuditText(regions.reduce((t, r) => t.split(r.region_id).join(r.short_name), e.summary_ru)),
            source: "Сервер штаба" as const,
          }))
      : [];
    // With the server on, alert transitions live in the audit: the browser keeps only its own runs
    const local: Row[] = journal
      .filter((j) => !serverState.ready || j.kind !== "alert")
      .map((j) => ({ ...j, region: regionName(j.regionId), source: "Локально" as const }));
    return [...legacy, ...audit, ...local]
      .filter((r) => kind === "all" || r.kind === kind)
      .filter((r) => region === "all" || r.regionId === region);
  }, [bundles, journal, kind, region, regions, server]);

  const columns = useMemo<ColumnDef<Row, unknown>[]>(
    () => [
      { id: "at", header: "Время", accessorFn: (r) => r.at, cell: ({ row }) => <span className="tnum">{fmtDateTime(row.original.at)}</span> },
      { id: "kind", header: "Событие", accessorFn: (r) => JOURNAL_KIND_RU[r.kind] },
      { id: "region", header: "Регион", accessorFn: (r) => r.region },
      { id: "title", header: "Описание", accessorFn: (r) => `${r.title} ${r.detail}`, cell: ({ row }) => <span className="cell-title"><strong>{row.original.title}</strong><span className="muted">{row.original.detail}</span></span> },
    ],
    []
  );

  return (
    <div className="hq-page" data-testid="tab-journal">
      <HqHeader title="Журнал действий" />
      <Card
        title="Журнал решений диспетчера"
        sub={server.ready ? "Единый журнал сервера штаба: угрозы, расчёты и решения" : "Сервер штаба недоступен: показаны действия, сохранённые в этом браузере"}
      >
        <DataTable
          testId="journal-table"
          data={rows}
          columns={columns}
          getRowId={(r) => r.id}
          initialSort={[{ id: "at", desc: true }]}
          searchPlaceholder="Поиск по журналу"
          empty="Действий пока нет"
          toolbar={
            <>
              <select className="ui-select" value={kind} onChange={(e) => setKind(e.target.value as JournalKind | "all")} aria-label="Тип события" data-testid="journal-kind">
                <option value="all">Все события</option>
                <option value="decision">Решение диспетчера</option>
                <option value="alert">Угроза</option>
                <option value="run">Запуск расчёта</option>
              </select>
              <select className="ui-select" value={region} onChange={(e) => setRegion(e.target.value)} aria-label="Регион">
                <option value="all">Все регионы</option>
                {regions.map((r) => (
                  <option key={r.region_id} value={r.region_id}>
                    {r.short_name}
                  </option>
                ))}
              </select>
            </>
          }
        />
      </Card>
    </div>
  );
}
