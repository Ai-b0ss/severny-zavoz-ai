import { useMemo, useState } from "react";
import type { ColumnDef } from "@tanstack/react-table";
import { useOps } from "../../ops/context";
import { JOURNAL_KIND_RU, fmtDateTime, fmtNum, type JournalKind } from "../../ops/model";
import { DataTable } from "./DataTable";
import { Card, HqHeader } from "./ui";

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
  const { bundles, journal, regions } = useOps();
  const [kind, setKind] = useState<JournalKind | "all">("all");
  const [region, setRegion] = useState<string>("all");
  const regionName = (id: string) => regions.find((r) => r.region_id === id)?.short_name ?? id;

  const rows = useMemo<Row[]>(() => {
    const server: Row[] = Object.values(bundles).flatMap((b) =>
      (b.journal?.entries ?? []).map((e) => ({
        id: e.commit_id ?? e.quote_id,
        at: e.committed_at_utc ?? "",
        kind: "decision" as const,
        regionId: e.region_id,
        region: regionName(e.region_id),
        title: `Решение диспетчера: ${e.risk_tier === "red" ? "красный" : "зелёный"} уровень риска, требования 411-ФЗ — ${({ PASS: "в норме", OK: "в норме", WARN: "под риском", FAIL: "нарушение", BREACH: "нарушение" } as Record<string, string>)[e.slo_411fz_status] ?? e.slo_411fz_status}`,
        detail: `${e.reason_text ?? "Без комментария"} · Δ ${fmtNum(e.delta_cost_mln_rub, 1)} млн ₽, авиарейсы ${fmtNum(e.delta_aviation_flights)} · ${e.approved_by ?? "—"}`,
        source: "Сервер штаба" as const,
      }))
    );
    const local: Row[] = journal.map((j) => ({ ...j, region: regionName(j.regionId), source: "Локально" as const }));
    return [...server, ...local]
      .filter((r) => kind === "all" || r.kind === kind)
      .filter((r) => region === "all" || r.regionId === region);
  }, [bundles, journal, kind, region, regions]);

  const columns = useMemo<ColumnDef<Row, unknown>[]>(
    () => [
      { id: "at", header: "Время", accessorFn: (r) => r.at, cell: ({ row }) => <span className="tnum">{fmtDateTime(row.original.at)}</span> },
      { id: "kind", header: "Событие", accessorFn: (r) => JOURNAL_KIND_RU[r.kind] },
      { id: "region", header: "Регион", accessorFn: (r) => r.region },
      { id: "title", header: "Описание", accessorFn: (r) => `${r.title} ${r.detail}`, cell: ({ row }) => <span className="cell-title"><strong>{row.original.title}</strong><span className="muted">{row.original.detail}</span></span> },
      { id: "source", header: "Источник", accessorFn: (r) => r.source },
    ],
    []
  );

  return (
    <div className="hq-page" data-testid="tab-journal">
      <HqHeader title="Журнал действий" />
      <Card title="Журнал решений диспетчера" sub="Решения, записанные на сервере штаба, и локальные действия (сохраняются в браузере между перезагрузками)">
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
                <option value="alert">Алерт</option>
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
