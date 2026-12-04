let currentRegion = "yakutia_2026";
const fmt = (n) => new Intl.NumberFormat("ru-RU").format(n);
const badge = (t, c) => `<span class="badge badge-${c}">${t}</span>`;
const apiGet = async (p) => (await fetch(p)).json();
const apiPost = async (p, b) => (await fetch(p, {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b)})).json();

async function initRegions() {
  const regions = await apiGet("/api/regions");
  const sel = document.getElementById("regionSelect");
  sel.innerHTML = regions.map(r => `<option value="${r.region_id}">${r.short_name}</option>`).join("");
  sel.value = currentRegion;
  sel.addEventListener("change", () => { currentRegion = sel.value; refreshAll(); });
}

async function loadForecast() {
  const wd = Number(document.getElementById("waterDrop").value || 0);
  const f = await apiGet(`/api/regions/${currentRegion}/forecast?water_drop_cm=${wd}`);
  document.getElementById("forecastKpis").innerHTML = `
    <div class="kpi"><div class="kpi-label">Вероятность срыва</div><div class="kpi-val">${Math.round(f.overall_disruption_probability*100)}% ${badge(f.overall_risk_level, f.overall_risk_level)}</div><div class="kpi-sub">${badge("MODEL","MODEL")} горизонт ${f.metrics.horizon_days} сут</div></div>
    <div class="kpi"><div class="kpi-label">Закрытие навигации</div><div class="kpi-val">${f.freeze_up_date}</div><div class="kpi-sub">${badge("FACT_2026","FACT_2026")}</div></div>
    <div class="kpi"><div class="kpi-label">«Мёртвый зазор»</div><div class="kpi-val">${f.dead_gap_days} сут</div><div class="kpi-sub">зимник: ${f.winter_road_open_date}</div></div>
    <div class="kpi"><div class="kpi-label">MAE / ROC-AUC</div><div class="kpi-val">${f.metrics.mae_depth_cm} см / ${f.metrics.roc_auc_disruption}</div><div class="kpi-sub">${f.metrics.model_type}</div></div>`;
  document.getElementById("nodesList").innerHTML = f.nodes.map(n => `<div class="node-item"><div class="row-between"><strong>${n.node_name}</strong>${badge(`${Math.round(n.disruption_probability*100)}% • ${n.risk_level}`, n.risk_level)}</div><div class="meta">Перекат: <strong>${n.limiting_shoal}</strong> • Мин. глубина: <strong>${n.forecast_min_depth_cm} см</strong> (осадка ${n.required_loaded_draft_cm} / лихтеровка ${n.lighterage_draft_cm} см) • Окно: <strong>${n.navigable_window_days} сут</strong></div></div>`).join("");
  document.getElementById("modelMetrics").innerHTML = `<p><strong>${f.region_name}</strong></p><ul>${f.metrics.data_sources.map(s=>`<li>${s}</li>`).join("")}</ul>`;
}

async function runReroute() {
  const plan = await apiPost(`/api/regions/${currentRegion}/reroute`, {
    water_drop_cm: Number(document.getElementById("waterDrop").value),
    early_warning_days: Number(document.getElementById("warningDays").value),
    storm_disruption: true, allow_lighterage: document.getElementById("allowLighterage").checked,
    allow_winter_road: document.getElementById("allowWinterRoad").checked, scenario: document.getElementById("scenarioSelect").value,
  });
  const s = plan.summary;
  document.getElementById("rerouteKpis").innerHTML = `
    <div class="kpi"><div class="kpi-label">1-я категория (411-ФЗ)</div><div class="kpi-val">${s.cat1_completion_pct}%</div><div class="kpi-sub">${fmt(s.cat1_delivered_tons)} / ${fmt(s.cat1_planned_tons)} т</div></div>
    <div class="kpi"><div class="kpi-label">Стоимость плана</div><div class="kpi-val">${fmt(s.total_cost_mln_rub)} млн ₽</div><div class="kpi-sub">${badge("MODEL","MODEL")}</div></div>
    <div class="kpi"><div class="kpi-label">Лихтеровка</div><div class="kpi-val">${fmt(s.lighterage_tons)} т</div><div class="kpi-sub">вместо авиамоста</div></div>
    <div class="kpi"><div class="kpi-label">Авиа (крайняя мера)</div><div class="kpi-val">${fmt(s.aviation_tons)} т (${s.aviation_flights_count} р.)</div><div class="kpi-sub">минимум на зазор</div></div>`;
  document.getElementById("actionsList").innerHTML = plan.actions.map(a => `<div class="action-item"><div class="row-between"><strong>${a.measure_label_ru} — ${a.node_name}</strong><span>${badge(`Кат. ${a.cargo_category}`, a.cargo_category===1?"FACT_2026":"ASSUMPTION")} ${badge(`${fmt(a.tons)} т • ${fmt(a.cost_mln_rub)} млн ₽`, "MODEL")}</span></div><div class="meta">${a.explanation_ru}</div></div>`).join("");
}

async function loadCompare() {
  const c = await apiGet(`/api/regions/${currentRegion}/compare-2026`);
  const f = c.as_was_2026, b = c.baseline_scenario.summary, o = c.optimistic_scenario.summary, d = c.deltas;
  document.getElementById("compareDeltas").innerHTML = `
    <div class="kpi"><div class="kpi-label">Экономия (Базовый)</div><div class="kpi-val" style="color:var(--ok)">+${fmt(d.baseline_cost_saving_mln_rub)} млн ₽</div><div class="kpi-sub">${badge("MODEL","MODEL")}</div></div>
    <div class="kpi"><div class="kpi-label">Экономия (Оптимист. + ДЗЗ)</div><div class="kpi-val" style="color:var(--ok)">+${fmt(d.optimistic_cost_saving_mln_rub)} млн ₽</div><div class="kpi-sub">21 сут предупреждение</div></div>
    <div class="kpi"><div class="kpi-label">Предотвращено авиарейсов</div><div class="kpi-val">${d.baseline_avia_flights_avoided}–${d.optimistic_avia_flights_avoided}</div><div class="kpi-sub">Ан-26 / Ми-8</div></div>
    <div class="kpi"><div class="kpi-label">1-я категория</div><div class="kpi-val">${d.cat1_completion_baseline_pct}%</div><div class="kpi-sub">жизнеобеспечение</div></div>`;
  document.getElementById("compareColumns").innerHTML = `
    <div class="card"><h3>Как было в 2026 ${badge("FACT_2026","FACT_2026")}</h3><p class="meta">${f.summary_ru}</p><ul><li>Рекой: <strong>${fmt(f.river_delivered_tons)} т (${f.river_completion_pct}%)</strong></li><li>Авиа: <strong>${fmt(f.emergency_aviation_tons)} т (~${f.emergency_aviation_flights} р.)</strong></li><li>Стоимость: <strong>${fmt(f.estimated_total_cost_mln_rub)} млн ₽</strong></li></ul></div>
    <div class="card"><h3>Как было бы — Базовый ${badge("MODEL","MODEL")}</h3><ul><li>1-я кат.: <strong>${b.cat1_completion_pct}%</strong></li><li>Лихтеровка: <strong>${fmt(b.lighterage_tons)} т</strong></li><li>Авиа: <strong>${fmt(b.aviation_tons)} т (${b.aviation_flights_count} р.)</strong></li><li>Итого: <strong>${fmt(b.total_cost_mln_rub)} млн ₽</strong></li></ul></div>
    <div class="card"><h3>Как было бы — Оптимистичный ${badge("MODEL","MODEL")}</h3><ul><li>1-я кат.: <strong>${o.cat1_completion_pct}%</strong></li><li>Лихтеровка: <strong>${fmt(o.lighterage_tons)} т</strong></li><li>Авиа: <strong>${fmt(o.aviation_tons)} т (${o.aviation_flights_count} р.)</strong></li><li>Итого: <strong>${fmt(o.total_cost_mln_rub)} млн ₽</strong></li></ul></div>`;
  document.getElementById("compareProvenance").innerHTML = `<strong>Прозрачность допущений:</strong> ${f.provenance_notes}`;
}

async function loadContract() {
  const exp = await apiGet(`/api/regions/${currentRegion}/export-contract`);
  document.getElementById("contractMeta").innerHTML = `<p><strong>Режим:</strong> ${exp.deployment_mode}</p><p><strong>Изменение ФГИС:</strong> НЕТ (false)</p><ul><li>${exp.update_schedule.hydrometeo_ingest}</li><li>${exp.update_schedule.satellite_dzz_ingest}</li><li>${exp.update_schedule.reroute_trigger}</li></ul>`;
  document.getElementById("contractJson").textContent = JSON.stringify(exp, null, 2);
}

async function refreshAll() { await Promise.all([loadForecast(), runReroute(), loadCompare(), loadContract()]); }

document.querySelectorAll(".tab").forEach(btn => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
  btn.classList.add("active"); document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
}));
const wd = document.getElementById("waterDrop"), wr = document.getElementById("warningDays");
wd.addEventListener("input", () => document.getElementById("waterDropVal").textContent = `${wd.value} см`);
wr.addEventListener("input", () => document.getElementById("warningDaysVal").textContent = `${wr.value} сут`);
document.getElementById("runRerouteBtn").addEventListener("click", async () => { await loadForecast(); await runReroute(); });
(async () => { await initRegions(); await refreshAll(); })();
