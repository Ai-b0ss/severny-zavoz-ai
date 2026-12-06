import type { ReactElement } from "react";
import type { ForecastDay, ForecastNode, RegionForecast } from "../api/client";
import { fmtDate } from "../ops/model";

const QUANTILE_HELP =
  "p05: осторожная оценка глубины, хуже бывает в 5% случаев. p10: хуже бывает в 10% случаев. p50: середина прогноза.";

function dateLabel(date?: string | null): string {
  return date ? `${date.slice(8, 10)}.${date.slice(5, 7)}` : "—";
}

function humanizeFreezeProxy(proxy?: string | null): string {
  if (!proxy) return "";
  const m = /^FDD_since_September_(\d+)$/i.exec(proxy.trim());
  if (m) {
    return `Сумма отрицательных температур (FDD с сентября, порог −${m[1]} °C·сут)`;
  }
  return proxy.replace(/_/g, " ");
}

const SOURCE_LABEL_RU: Record<string, string> = {
  FACT_2026: "Факт 2026",
  FACT_SENTINEL2_STAC: "Факт ДЗЗ",
  FACT_SENTINEL1_SAR: "Факт ДЗЗ",
  MODEL: "Модель",
  ASSUMPTION: "Допущение",
  CLIMATOLOGY: "Климатология",
};

function sourceBadge(source: string): ReactElement {
  const provenance = source === "CLIMATOLOGY" ? "ASSUMPTION" : source;
  const label = SOURCE_LABEL_RU[source] ?? source;
  return (
    <span className={`prov-tag prov-${provenance}`} title={`Источник: ${label}`}>
      {label}
    </span>
  );
}

function curvePath(
  days: ForecastDay[],
  key: keyof ForecastDay,
  x: (i: number) => number,
  y: (v: number) => number
): string {
  return days
    .map((day, index) => `${index === 0 ? "M" : "L"}${x(index)} ${y(day[key] as number)}`)
    .join(" ");
}

function DailyCurve({ node }: { node: ForecastNode }): ReactElement {
  const days = node.days ?? [];
  const width = 820;
  const height = 230;
  const left = 44;
  const right = 18;
  const top = 16;
  const bottom = 32;
  const values = days.flatMap((day) => [
    day.depth_p01_cm,
    day.depth_p02_cm,
    day.depth_p05_cm,
    day.depth_p10_cm,
    day.depth_p50_cm,
  ]);
  values.push(node.required_loaded_draft_cm, node.lighterage_draft_cm);
  const low = Math.max(0, Math.floor((Math.min(...values) - 15) / 50) * 50);
  const high = Math.ceil((Math.max(...values) + 15) / 50) * 50;
  const x = (index: number): number =>
    left + (index * (width - left - right)) / Math.max(1, days.length - 1);
  const y = (value: number): number =>
    top + ((high - value) * (height - top - bottom)) / Math.max(1, high - low);
  const band = `${curvePath(days, "depth_p10_cm", x, y)} ${days
    .slice()
    .reverse()
    .map((day, index) => `L${x(days.length - index - 1)} ${y(day.depth_p05_cm)}`)
    .join(" ")} Z`;
  const ticks = Array.from(
    { length: Math.floor((high - low) / 50) + 1 },
    (_, index) => low + index * 50
  );

  return (
    <div className="card forecast-v3-card" data-testid="forecast-daily-card">
      <div className="card-head">
        <div>
          <h3 className="card-title">Глубина на 14 суток: {node.node_name}</h3>
          <div className="card-sub" title={QUANTILE_HELP}>
            Линия p50, полоса p05–p10, пунктир p01 и p02 ⓘ
          </div>
        </div>
        {sourceBadge("MODEL")}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="forecast-daily-svg"
        role="img"
        aria-label={`Дневной прогноз глубины для ${node.node_name}`}
      >
        {ticks.map((tick) => (
          <g key={tick}>
            <line
              x1={left}
              x2={width - right}
              y1={y(tick)}
              y2={y(tick)}
              stroke="var(--hairline)"
            />
            <text
              x={left - 8}
              y={y(tick) + 3.5}
              textAnchor="end"
              fontSize="11"
              fill="var(--text-muted)"
            >
              {tick}
            </text>
          </g>
        ))}
        <path d={band} fill="var(--accent-primary)" opacity="0.16" />
        <path
          d={curvePath(days, "depth_p01_cm", x, y)}
          fill="none"
          stroke="var(--status-danger)"
          strokeDasharray="2 4"
          strokeWidth="1.3"
        />
        <path
          d={curvePath(days, "depth_p02_cm", x, y)}
          fill="none"
          stroke="var(--status-warning)"
          strokeDasharray="4 3"
          strokeWidth="1.3"
        />
        <path
          d={curvePath(days, "depth_p50_cm", x, y)}
          fill="none"
          stroke="var(--accent-primary)"
          strokeWidth="2.4"
        />
        <line
          x1={left}
          x2={width - right}
          y1={y(node.required_loaded_draft_cm)}
          y2={y(node.required_loaded_draft_cm)}
          stroke="var(--status-danger)"
          strokeDasharray="6 3"
        />
        <line
          x1={left}
          x2={width - right}
          y1={y(node.lighterage_draft_cm)}
          y2={y(node.lighterage_draft_cm)}
          stroke="var(--status-warning)"
          strokeDasharray="6 3"
        />
        <text
          x={width - right - 4}
          y={y(node.required_loaded_draft_cm) - 5}
          textAnchor="end"
          fontSize="11"
          fill="var(--status-danger)"
          style={{ paintOrder: "stroke", stroke: "var(--ui-surface)", strokeWidth: 3 }}
        >
          Судно {node.required_loaded_draft_cm} см
        </text>
        <text
          x={width - right - 4}
          y={y(node.lighterage_draft_cm) - 5}
          textAnchor="end"
          fontSize="11"
          fill="var(--status-warning)"
          style={{ paintOrder: "stroke", stroke: "var(--ui-surface)", strokeWidth: 3 }}
        >
          Лихтер {node.lighterage_draft_cm} см
        </text>
        {days.map((day, index) => (
          <g key={day.date}>
            <circle
              cx={x(index)}
              cy={y(day.depth_p05_cm)}
              r="3.5"
              fill={day.passable_std_at_p05 ? "var(--status-success)" : "var(--status-danger)"}
            >
              <title>
                {fmtDate(day.date)}: p05 {day.depth_p05_cm} см; стандартное судно{" "}
                {day.passable_std_at_p05 ? "проходимо" : "не проходит"}; вероятность ниже осадки{" "}
                {Math.round(day.p_below_std_draft * 100)}%
              </title>
            </circle>
            {index % 2 === 0 && (
              <text
                x={x(index)}
                y={height - 10}
                textAnchor="middle"
                fontSize="10.5"
                fill="var(--text-muted)"
              >
                {dateLabel(day.date)}
              </text>
            )}
          </g>
        ))}
      </svg>
      <div className="forecast-legend">
        <span className="p50">● p50</span>
        <span>Полоса p05–p10</span>
        <span>·· p01 / p02</span>
        <span className="ok">● Проходимо по p05</span>
        <span className="danger">● Не проходит по p05</span>
      </div>
    </div>
  );
}

export function ForecastV3Details({
  forecast,
  node,
}: {
  forecast: RegionForecast;
  node: ForecastNode;
}): ReactElement | null {
  const hasDetails = Boolean(
    node.days?.length ||
      node.route?.length ||
      forecast.freeze_up_forecast ||
      forecast.ice_road_readiness ||
      forecast.storm_downtime_risk
  );
  if (!hasDetails) return null;
  const freeze = forecast.freeze_up_forecast;
  const iceRoad = forecast.ice_road_readiness;
  const stormRisk = forecast.storm_downtime_risk;
  return (
    <div className="forecast-v3-stack">
      {node.days && node.days.length > 0 && <DailyCurve node={node} />}
      {freeze && (
        <div className="card forecast-v3-card">
          <div className="row-between">
            <h3 className="card-title">Прогноз ледостава</h3>
            {sourceBadge(freeze.provenance)}
          </div>
          <div className="tnum" title="p10, p50, p90: ранняя, средняя и поздняя даты">
            p10 {fmtDate(freeze.p10)} · p50 {fmtDate(freeze.p50)} · p90 {fmtDate(freeze.p90)}
          </div>
          {freeze.proxy && <div className="card-sub">Метод: {humanizeFreezeProxy(freeze.proxy)}</div>}
        </div>
      )}
      {iceRoad && iceRoad.opening_dates && (
        <div className="card forecast-v3-card" data-testid="ice-road-readiness-card">
          <div className="row-between">
            <h3 className="card-title">Готовность автозимников (10 / 20 / 30 т)</h3>
            {sourceBadge(iceRoad.provenance)}
          </div>
          <div className="card-sub">
            Закон Стефана (ОДМ 218.2.030-2013) · ансамбль {iceRoad.climatology_years} лет · р. {iceRoad.river}
            {iceRoad.observed_ice_cm > 0
              ? ` · лёд ${iceRoad.observed_ice_cm} см (FDD ${iceRoad.observed_fdd})`
              : ""}
          </div>
          <div className="forecast-decade-list">
            {(["10t", "20t", "30t"] as const).map((cls) => {
              const entry = iceRoad.opening_dates[cls];
              if (!entry) return null;
              const label = cls === "10t" ? "10 т (40 см)" : cls === "20t" ? "20 т (55 см)" : "30 т (70 см)";
              const delayStr =
                entry.delay_vs_climatology_days > 0
                  ? `+${entry.delay_vs_climatology_days} сут к норме`
                  : entry.delay_vs_climatology_days < 0
                    ? `${entry.delay_vs_climatology_days} сут к норме`
                    : "в норме";
              return (
                <div className="forecast-decade-row" key={cls}>
                  <strong>{label}</strong>
                  <span className="tnum">
                    p10 {fmtDate(entry.p10_date)} · <strong>p50 {fmtDate(entry.p50_date)}</strong> · p90{" "}
                    {fmtDate(entry.p90_date)}
                  </span>
                  <span>
                    {delayStr}
                    {entry.gap_after_freeze_days != null
                      ? ` · разрыв после ледостава ${entry.gap_after_freeze_days} сут`
                      : ""}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}
      {stormRisk && (
        <div className="card forecast-v3-card" data-testid="storm-downtime-card">
          <div className="row-between">
            <h3 className="card-title">Штормовой риск лихтеровки (14 сут)</h3>
            {sourceBadge(stormRisk.provenance)}
          </div>
          <div className="card-sub">
            Ожидаемый штормовой простой: <strong>{stormRisk.expected_storm_days_14d} сут</strong> · пик вероятности{" "}
            <strong>{Math.round(stormRisk.max_storm_prob_14d * 100)}%</strong> (порог ≥{stormRisk.wind_threshold_ms} м/с
            или порывы ≥{stormRisk.gust_threshold_ms} м/с)
          </div>
          {stormRisk.by_point && Object.keys(stormRisk.by_point).length > 0 && (
            <div className="forecast-decade-list">
              {Object.values(stormRisk.by_point).map((pt) => (
                <div className="forecast-decade-row" key={pt.point_id}>
                  <strong>
                    {pt.river} ({pt.point_id})
                  </strong>
                  <span>
                    Ветер {pt.observed_wind_ms != null ? `${pt.observed_wind_ms} м/с` : "н/д"}
                    {pt.observed_gust_ms != null ? ` (порывы ${pt.observed_gust_ms} м/с)` : ""}
                  </span>
                  <span>
                    Простой {pt.expected_storm_days_14d} сут · макс. {Math.round(pt.max_storm_prob_14d * 100)}%
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
      {node.route && node.route.length > 0 && (
        <div className="card forecast-v3-card">
          <h3 className="card-title">Маршрут к узлу</h3>
          <div className="card-sub">
            Якорь: глубина по бюллетеню на дату измерения или расчётная опора
          </div>
          <div className="forecast-decade-list">
            {node.route.map((segment) => (
              <div className="forecast-decade-row" key={segment.segment_id}>
                <strong>{segment.name_ru}</strong>
                <span>Проход через {segment.transit_offset_days} сут после отправления</span>
                {segment.anchor ? (
                  <span>
                    Якорь {fmtDate(segment.anchor.date)}: {segment.anchor.depth_cm} см
                    {segment.anchor.method === "bulletin_carried" &&
                    segment.anchor.age_days != null
                      ? ` (перенесён, ${segment.anchor.age_days} сут)`
                      : ""}{" "}
                    {sourceBadge(segment.anchor.source)}
                  </span>
                ) : (
                  <span>Якорь не указан</span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
      <div className="meta-line">
        Выпуск {fmtDate(forecast.issued_at ?? forecast.as_of_date)} ·{" "}
        {forecast.model_version ? `модель ${forecast.model_version}` : "Версия модели не указана"}{" "}
        {forecast.scenario && sourceBadge(forecast.scenario.provenance)}
      </div>
    </div>
  );
}
