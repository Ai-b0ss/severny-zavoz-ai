import { useOps } from "../../ops/context";
import { humanizeCodes } from "../../ops/labels";
import { fmtNum, regionIdsFor } from "../../ops/model";
import { Legend, PairedBars, SwatchBox, type PairedMetric } from "./Charts";
import { Card, ErrorNote, HqHeader, Skeleton } from "./ui";

export function RetroTab() {
  const { bundles, filter } = useOps();
  const list = regionIdsFor(filter).map((id) => bundles[id]).filter(Boolean);
  return (
    <div className="hq-page" data-testid="tab-retro">
      <HqHeader title="Ретроспектива" />
      <p className="muted">
        Навигация 2026: «Статус-кво» — сезонный прогон без прогноза глубин на едином движке флота, «С системой» — оптимальный план (горизонт ≤14 сут) на тех же данных. Справочный факт навигации 2026 указан отдельно.
      </p>
      <Legend
        items={[
          { label: "Статус-кво", swatch: <SwatchBox color="var(--chart-bar-a)" /> },
          { label: "С системой", swatch: <SwatchBox color="var(--chart-bar-b)" /> },
        ]}
      />
      {list.map((b) => {
        const c = b.compare;
        if (!c) {
          return b.error ? <ErrorNote key={b.regionId} text={b.error} /> : <Skeleton key={b.regionId} h={240} />;
        }
        const was = c.as_was_2026;
        const sq = c.status_quo_2026 ?? null;
        const fp = was.field_provenance ?? {};
        const plan = c.baseline_scenario;
        const metrics: PairedMetric[] = [
          {
            id: "cost",
            label: "Затраты на завоз",
            unit: "млн ₽",
            a: sq?.total_cost_mln_rub ?? was.estimated_total_cost_mln_rub,
            b: plan.summary.total_cost_mln_rub,
            provenanceA: sq?.provenance ?? fp.estimated_total_cost_mln_rub ?? was.provenance,
            provenanceB: plan.summary.provenance,
            format: (v) => fmtNum(v, 1),
            better: "lower",
          },
          {
            id: "shortfall",
            label: "Срыв доставки рекой",
            unit: "т",
            a: was.shortfall_tons,
            b: plan.summary.unmet_tons ?? 0,
            provenanceA: fp.shortfall_tons ?? was.provenance,
            provenanceB: plan.summary.provenance,
            format: (v) => fmtNum(v),
            better: "lower",
          },
          {
            id: "aviation",
            label: "Авиарейсы",
            unit: "рейс.",
            a: sq?.aviation_flights ?? was.emergency_aviation_flights,
            b: plan.summary.aviation_flights_count,
            provenanceA: sq?.provenance ?? fp.emergency_aviation_flights ?? was.provenance,
            provenanceB: plan.summary.provenance,
            format: (v) => fmtNum(v),
            better: "lower",
          },
          {
            id: "groundings",
            label: "Посадки на мель",
            unit: "шт",
            a: null,
            b: plan.solver_diagnostics?.groundings_count ?? plan.summary.groundings_count ?? null,
            provenanceA: "",
            provenanceB: "MODEL",
            format: (v) => fmtNum(v),
            better: "lower",
          },
        ];
        const fm = plan.fleet_metrics;
        return (
          <Card key={b.regionId} title={c.region_name} sub={humanizeCodes(was.summary_ru)} testId={`retro-${b.regionId}`}>
            <PairedBars metrics={metrics} labelA="Статус-кво" labelB="С системой" />
            <div className="retro-foot">
              <div className="retro-idle" data-testid="retro-idle">
                <strong>Простои флота</strong>
                <span>
                  Статус-кво:{" "}
                  <b className="tnum">
                    {sq?.idle_vessel_days != null ? `${fmtNum(sq.idle_vessel_days, 1)} судо-сут` : "простои в сезоне 2026 не учитывались"}
                  </b>{" "}
                  · С системой: сокращение на{" "}
                  <b className="tnum">{fmtNum(fm?.saved_vessel_days ?? null, 1)} судо-сут</b> ({fmtNum(fm?.demurrage_saving_mln_rub ?? null, 1)} млн ₽)
                </span>
              </div>
              <div className="retro-idle" data-testid="retro-fact">
                <strong>Факт навигации 2026</strong>
                <span>
                  Недовоз рекой: <b className="tnum">{fmtNum(was.shortfall_tons)} т</b> · Экстренная авиация:{" "}
                  <b className="tnum">{fmtNum(was.emergency_aviation_flights)} рейс.</b> ({fmtNum(was.emergency_aviation_tons)} т)
                </span>
              </div>
              <p className="muted small">{humanizeCodes(was.provenance_notes)}</p>
            </div>
          </Card>
        );
      })}
    </div>
  );
}
