import { useOps } from "../../ops/context";
import { fmtNum, humanizeProvenanceNotes, regionIdsFor } from "../../ops/model";
import { Legend, PairedBars, SwatchBox, type PairedMetric } from "./Charts";
import { Card, ErrorNote, HqHeader, ProvTag, Skeleton } from "./ui";

export function RetroTab() {
  const { bundles, filter } = useOps();
  const list = regionIdsFor(filter).map((id) => bundles[id]).filter(Boolean);
  return (
    <div className="hq-page" data-testid="tab-retro">
      <HqHeader title="Ретроспектива" />
      <p className="muted">
        Навигация 2026: «Статус-кво» — причинный расчёт без прогноза глубины (та же модель флота), «С корректировками системы» — базовый сценарий HiGHS LP
        (горизонт ≤14 сут). Каждое значение помечено: Факт / Модель / Допущение.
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
            provenanceA: sq ? (sq.provenance ?? "MODEL") : (fp.estimated_total_cost_mln_rub ?? was.provenance),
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
            provenanceA: sq ? (sq.provenance ?? "MODEL") : (fp.emergency_aviation_flights ?? was.provenance),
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
            provenanceA: "н/д",
            provenanceB: "MODEL",
            format: (v) => fmtNum(v),
            better: "lower",
          },
        ];
        const fm = plan.fleet_metrics;
        return (
          <Card key={b.regionId} title={c.region_name} sub={was.summary_ru} testId={`retro-${b.regionId}`}>
            <PairedBars metrics={metrics} labelA="Статус-кво" labelB="С системой" />
            <div className="retro-foot">
              <div className="retro-idle" data-testid="retro-idle">
                <strong>Простои флота</strong>
                <span>
                  Статус-кво:{" "}
                  {sq?.idle_vessel_days != null ? (
                    <b className="tnum">{fmtNum(sq.idle_vessel_days, 1)} судо-сут</b>
                  ) : (
                    <>
                      <b>н/д</b> (нет учёта простоев сезона 2026)
                    </>
                  )}{" "}
                  · С системой: сокращение на{" "}
                  <b className="tnum">{fmtNum(fm?.saved_vessel_days ?? null, 1)} судо-сут</b> ({fmtNum(fm?.demurrage_saving_mln_rub ?? null, 1)} млн ₽){" "}
                  <ProvTag p={fm?.provenance ?? "MODEL"} />
                </span>
              </div>
              <p className="muted small">
                Факт сезона 2026 (справочно): авиарейсы{" "}
                <b className="tnum">{fmtNum(was.emergency_aviation_flights)}</b>, недовоз рекой{" "}
                <b className="tnum">{fmtNum(was.shortfall_tons)} т</b>{" "}
                <ProvTag p={fp.emergency_aviation_flights ?? was.provenance} />.{" "}
                {humanizeProvenanceNotes(was.provenance_notes)}
              </p>
            </div>
          </Card>
        );
      })}
    </div>
  );
}
