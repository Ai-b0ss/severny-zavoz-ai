import { useOps } from "../../ops/context";
import { humanizeCodes } from "../../ops/labels";
import { fmtNum, regionIdsFor } from "../../ops/model";
import { Legend, PairedBars, SwatchBox, type PairedMetric } from "./Charts";
import { Card, ErrorNote, HqHeader, ProvTag, Skeleton } from "./ui";

export function RetroTab() {
  const { bundles, filter } = useOps();
  const list = regionIdsFor(filter).map((id) => bundles[id]).filter(Boolean);
  return (
    <div className="hq-page" data-testid="tab-retro">
      <HqHeader title="Ретроспектива" />
      <p className="muted">
        Навигация 2026: «Статус-кво» — как прошёл сезон, «С корректировками системы» — оптимальный план на тех же данных. У каждого значения
        отмечено происхождение: факт, модель или допущение.
      </p>
      <Legend
        items={[
          { label: "Статус-кво", swatch: <SwatchBox color="#D4D4D8" /> },
          { label: "С системой", swatch: <SwatchBox color="#3F3F46" /> },
        ]}
      />
      {list.map((b) => {
        const c = b.compare;
        if (!c) {
          return b.error ? <ErrorNote key={b.regionId} text={b.error} /> : <Skeleton key={b.regionId} h={240} />;
        }
        const was = c.as_was_2026;
        const fp = was.field_provenance ?? {};
        const plan = c.baseline_scenario;
        const metrics: PairedMetric[] = [
          {
            id: "cost",
            label: "Затраты на завоз",
            unit: "млн ₽",
            a: was.estimated_total_cost_mln_rub,
            b: plan.summary.total_cost_mln_rub,
            provenanceA: fp.estimated_total_cost_mln_rub ?? was.provenance,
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
            a: was.emergency_aviation_flights,
            b: plan.summary.aviation_flights_count,
            provenanceA: fp.emergency_aviation_flights ?? was.provenance,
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
                  Статус-кво: простои в сезоне 2026 не учитывались · С системой: сокращение на{" "}
                  <b className="tnum">{fmtNum(fm?.saved_vessel_days ?? null, 1)} судо-сут</b> ({fmtNum(fm?.demurrage_saving_mln_rub ?? null, 1)} млн ₽){" "}
                  <ProvTag p={fm?.provenance ?? "MODEL"} />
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
