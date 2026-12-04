/* Северный завоз AI — Командный центр (100% Offline: MapLibre GL JS + Apache ECharts) */

let currentRegion = "yakutia_2026";
let regionsRegistry = [];
let latestForecast = null;
let latestPlan = null;
let latestCompare = null;
let latestContract = null;
let currentActionFilter = "ALL";
let selectedNodeId = null;

// MapLibre & ECharts instances
let arcticMap = null;
let mapLoaded = false;
let mapMarkers = [];
let depthChart = null;
let ganttChart = null;
let cfChart = null;
let waterfallChart = null;

const REGION_VIEWS = {
  yakutia_2026: { center: [140.2, 69.6], zoom: 4.35, pitch: 24, bearing: -4 },
  evenkia_2026: { center: [101.2, 63.9], zoom: 5.1, pitch: 24, bearing: 4 },
};

const fmt = (n) => new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 }).format(n);
const badge = (t, c) => `<span class="badge badge-${c}">${t}</span>`;
const apiGet = async (p) => {
  const res = await fetch(p);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
};
const apiPost = async (p, b) => {
  const res = await fetch(p, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(b),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
};

function currentRerouteRequest() {
  return {
    water_drop_cm: Number(document.getElementById("waterDrop").value || 0),
    early_warning_days: Number(document.getElementById("warningDays").value || 14),
    storm_disruption: document.getElementById("stormDisruption").checked,
    allow_lighterage: document.getElementById("allowLighterage").checked,
    allow_winter_road: document.getElementById("allowWinterRoad").checked,
    scenario: document.getElementById("scenarioSelect").value,
  };
}

function updateOfflineBadge() {
  const el = document.getElementById("offlineBadge");
  const dot = document.getElementById("apiStatusDot");
  if (!navigator.onLine) {
    el.textContent = "Офлайн-режим активен (OK)";
    dot.classList.add("offline");
  } else {
    el.textContent = "100% Офлайн-готов";
    dot.classList.remove("offline");
  }
}
window.addEventListener("online", updateOfflineBadge);
window.addEventListener("offline", updateOfflineBadge);

/* ==================== MAPLIBRE GL JS (OFFLINE) ==================== */
function initMap() {
  if (typeof maplibregl === "undefined") {
    document.getElementById("arcticMap").innerHTML =
      '<div style="padding:24px;color:#fca5a5">MapLibre GL JS не загружен.</div>';
    return;
  }
  const view = REGION_VIEWS[currentRegion] || REGION_VIEWS.yakutia_2026;
  arcticMap = new maplibregl.Map({
    container: "arcticMap",
    style: "/static/map/style.json",
    center: view.center,
    zoom: view.zoom,
    pitch: view.pitch,
    bearing: view.bearing,
    attributionControl: false,
    minZoom: 2.8,
    maxZoom: 9.5,
  });

  arcticMap.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-right");

  arcticMap.on("load", () => {
    mapLoaded = true;
    applyMapRegionFilters();
    if (latestForecast) renderMapMarkers(latestForecast);
  });
}

function applyMapRegionFilters() {
  if (!arcticMap || !mapLoaded) return;
  const activeRegion = currentRegion;
  // Emphasize active region's rivers and corridors
  if (arcticMap.getLayer("rivers-target-core")) {
    arcticMap.setPaintProperty("rivers-target-core", "line-color", [
      "case",
      ["==", ["get", "region_id"], activeRegion],
      "#38bdf8",
      "#335c81",
    ]);
    arcticMap.setPaintProperty("rivers-target-core", "line-width", [
      "case",
      ["==", ["get", "region_id"], activeRegion],
      3.6,
      1.8,
    ]);
  }
  if (arcticMap.getLayer("rivers-target-glow")) {
    arcticMap.setPaintProperty("rivers-target-glow", "line-opacity", [
      "case",
      ["==", ["get", "region_id"], activeRegion],
      0.48,
      0.1,
    ]);
  }
  for (const lid of ["corridor-smp", "corridor-winter-road", "corridor-aviation"]) {
    if (arcticMap.getLayer(lid)) {
      const kind = lid.replace("corridor-", "");
      arcticMap.setFilter(lid, [
        "all",
        ["==", ["get", "kind"], kind],
        ["==", ["get", "region_id"], activeRegion],
      ]);
    }
  }
}

function flyToRegion(rid) {
  if (!arcticMap) return;
  const v = REGION_VIEWS[rid] || REGION_VIEWS.yakutia_2026;
  arcticMap.flyTo({
    center: v.center,
    zoom: v.zoom,
    pitch: v.pitch,
    bearing: v.bearing,
    speed: 1.15,
    curve: 1.35,
    essential: true,
  });
}

function flyToNode(node) {
  if (!arcticMap || !node) return;
  selectedNodeId = node.node_id;
  document.querySelectorAll(".node-item").forEach((el) => {
    el.classList.toggle("selected", el.dataset.nodeId === node.node_id);
  });
  arcticMap.flyTo({
    center: [node.lon, node.lat],
    zoom: 6.4,
    pitch: 32,
    speed: 1.2,
    essential: true,
  });
}

function renderMapMarkers(forecast) {
  if (!arcticMap || !mapLoaded) return;
  mapMarkers.forEach((m) => m.remove());
  mapMarkers = [];

  forecast.nodes.forEach((n) => {
    const el = document.createElement("div");
    el.className = "shoal-marker";
    const shortTitle = n.node_name.split("(")[0].split("/")[0].trim().replace(/^8 отдалённых посёлков /, "");
    el.innerHTML = `
      <span class="shoal-dot ${n.risk_level}"></span>
      <span class="shoal-pill">${shortTitle}<small>${n.forecast_min_depth_cm} см</small></span>
    `;

    const hydroBadge =
      n.hydropost_status === "ARCHIVED_USE_SENTINEL_AND_OPENMETEO"
        ? '<span class="badge badge-dzz">ДЗЗ Sentinel-2/SAR (пост в архиве)</span>'
        : '<span class="badge badge-FACT_2026">Гидропост AllRivers</span>';

    const popupHtml = `
      <div style="min-width:230px">
        <div style="font-weight:800;font-size:13.5px;margin-bottom:6px">${n.node_name}</div>
        <div style="margin-bottom:8px">${badge(`${Math.round(n.disruption_probability * 100)}% • ${n.risk_level}`, n.risk_level)} ${hydroBadge}</div>
        <div>Перекат: <strong>${n.limiting_shoal}</strong></div>
        <div>Мин. глубина: <strong>${n.forecast_min_depth_cm} см</strong> (норма ${n.normal_depth_cm} см)</div>
        <div>Осадка: <strong>${n.required_loaded_draft_cm} см</strong> • Лихтеровка: <strong>${n.lighterage_draft_cm} см</strong></div>
        <div>Дефицит глубины: <strong style="color:#fca5a5">${n.depth_deficit_cm} см</strong> • Окно: <strong>${n.navigable_window_days} сут</strong></div>
      </div>
    `;

    const popup = new maplibregl.Popup({ offset: 18, closeOnClick: false }).setHTML(popupHtml);
    const marker = new maplibregl.Marker({ element: el, anchor: "center" })
      .setLngLat([n.lon, n.lat])
      .setPopup(popup)
      .addTo(arcticMap);

    el.addEventListener("click", () => {
      selectedNodeId = n.node_id;
      document.querySelectorAll(".node-item").forEach((item) => {
        item.classList.toggle("selected", item.dataset.nodeId === n.node_id);
      });
    });
    mapMarkers.push(marker);
  });
}

/* ==================== ECHARTS: SCREEN 1 (CONNECTED) ==================== */
function renderForecastCharts(f) {
  if (typeof echarts === "undefined") return;
  const depthEl = document.getElementById("waterDepthChart");
  const ganttEl = document.getElementById("navGanttChart");

  if (!depthChart) depthChart = echarts.init(depthEl);
  if (!ganttChart) ganttChart = echarts.init(ganttEl);

  const periods = f.nodes[0]?.timeline?.map((t) => t.period) || ["Июн", "Июл", "Авг (нач.)", "Авг (шторм)", "Сен", "Окт (лёд)"];
  const loadedDraft = f.nodes[0]?.required_loaded_draft_cm || 290;
  const lighterDraft = f.nodes[0]?.lighterage_draft_cm || 220;
  const palette = ["#38bdf8", "#f59e0b", "#a78bfa", "#22c55e"];

  const depthSeries = f.nodes.map((n, idx) => ({
    name: n.node_name.split("(")[0].trim(),
    type: "line",
    smooth: 0.25,
    symbolSize: 8,
    lineStyle: { width: 3, color: palette[idx % palette.length] },
    itemStyle: { color: palette[idx % palette.length] },
    areaStyle: idx === 0 ? { color: "rgba(56, 189, 248, 0.12)" } : undefined,
    data: n.timeline.map((t) => t.depth_cm),
    markLine:
      idx === 0
        ? {
            silent: true,
            symbol: "none",
            label: { color: "#e2e8f0", fontSize: 11, fontWeight: 700, position: "insideEndTop" },
            data: [
              {
                yAxis: loadedDraft,
                name: `Осадка в грузу (${loadedDraft} см)`,
                lineStyle: { color: "#ef4444", type: "dashed", width: 2 },
                label: { formatter: `Осадка в грузу: ${loadedDraft} см`, color: "#fca5a5" },
              },
              {
                yAxis: lighterDraft,
                name: `Лихтеровка (${lighterDraft} см)`,
                lineStyle: { color: "#f59e0b", type: "dashed", width: 2 },
                label: { formatter: `Лихтеровка / порожнём: ${lighterDraft} см`, color: "#fcd34d", position: "insideStartBottom" },
              },
            ],
          }
        : undefined,
    markArea:
      idx === 0
        ? {
            silent: true,
            itemStyle: { color: "rgba(239, 68, 68, 0.12)" },
            label: { show: true, position: "insideTop", color: "#fca5a5", fontSize: 10 },
            data: [[{ name: "Шторм / мелководье", xAxis: "Авг (шторм)" }, { xAxis: "Сен" }]],
          }
        : undefined,
  }));

  depthChart.setOption(
    {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0d182b",
        borderColor: "#38bdf8",
        textStyle: { color: "#f1f5f9", fontSize: 12 },
      },
      legend: {
        top: 0,
        left: 0,
        textStyle: { color: "#cbd5e1", fontSize: 11 },
      },
      toolbox: {
        right: 6,
        top: -2,
        feature: {
          saveAsImage: {
            title: "PNG 2×",
            pixelRatio: 2,
            backgroundColor: "#0d182b",
            name: `depth_${f.region_id}`,
          },
        },
        iconStyle: { borderColor: "#94a3b8" },
      },
      grid: { left: 50, right: 20, top: 56, bottom: 32 },
      xAxis: {
        type: "category",
        data: periods,
        axisLabel: { color: "#94a3b8", fontSize: 11 },
        axisLine: { lineStyle: { color: "#1f3558" } },
      },
      yAxis: {
        type: "value",
        name: "см",
        nameGap: 10,
        min: (v) => Math.max(50, Math.floor((v.min - 35) / 50) * 50),
        interval: 50,
        axisLabel: { color: "#94a3b8", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(31, 53, 88, 0.6)", type: "dashed" } },
        nameTextStyle: { color: "#94a3b8", padding: [0, 24, 0, 0] },
      },
      series: depthSeries,
    },
    true
  );

  // Synchronized Gantt of navigation windows & dead gap (months Jun -> Feb = 0..240 days from Jun 1)
  const categories = f.nodes.map((n) => n.node_name.split("(")[0].split("/")[0].trim().replace(/^8 отдалённых посёлков /, ""));
  const ganttData = [];
  f.nodes.forEach((n, idx) => {
    const openDays = Math.min(82, n.navigable_window_days);
    const lgtDays = 26;
    const stormStart = Math.max(openDays - 6, 52);
    const freezeDay = 122; // ~Oct 1–3
    const winterOpen = freezeDay + f.dead_gap_days; // dead gap 110–145 days

    // [categoryIdx, startDay, endDay, phaseName, color]
    ganttData.push({ value: [idx, 0, openDays, "Открытая река (≥ осадки)"], itemStyle: { color: "#22c55e" } });
    ganttData.push({ value: [idx, openDays, Math.min(freezeDay, openDays + lgtDays), "Мелководье / лихтеровка"], itemStyle: { color: "#f59e0b" } });
    ganttData.push({ value: [idx, stormStart, stormStart + 7, "Шторм / замыв переката"], itemStyle: { color: "#ef4444" } });
    ganttData.push({ value: [idx, freezeDay, winterOpen, `«Мёртвый зазор» (${f.dead_gap_days} сут)`], itemStyle: { color: "rgba(239, 68, 68, 0.42)", borderColor: "#ef4444", borderWidth: 1 } });
    ganttData.push({ value: [idx, winterOpen, winterOpen + 45, "Автозимник"], itemStyle: { color: "#a78bfa" } });
  });

  const dayToMonthLabel = (val) => {
    const months = ["Июн", "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек", "Янв", "Фев", "Мар", "Апр"];
    const idx = Math.round(val / 30);
    return months[Math.max(0, Math.min(months.length - 1, idx))];
  };

  ganttChart.setOption(
    {
      backgroundColor: "transparent",
      tooltip: {
        backgroundColor: "#0d182b",
        borderColor: "#38bdf8",
        textStyle: { color: "#f1f5f9", fontSize: 12 },
        formatter: (p) => {
          const [catIdx, start, end, phase] = p.value;
          return `<strong>${categories[catIdx]}</strong><br/>${phase}<br/>Длительность: <strong>${Math.round(end - start)} сут</strong>`;
        },
      },
      toolbox: {
        right: 6,
        top: -2,
        feature: {
          saveAsImage: {
            title: "PNG 2×",
            pixelRatio: 2,
            backgroundColor: "#0d182b",
            name: `gantt_${f.region_id}`,
          },
        },
        iconStyle: { borderColor: "#94a3b8" },
      },
      grid: { left: 130, right: 20, top: 34, bottom: 32 },
      xAxis: {
        type: "value",
        min: 0,
        max: 300,
        interval: 30,
        axisLabel: { color: "#94a3b8", fontSize: 10.5, formatter: dayToMonthLabel },
        splitLine: { lineStyle: { color: "rgba(31, 53, 88, 0.55)", type: "dashed" } },
      },
      yAxis: {
        type: "category",
        data: categories,
        axisLabel: { color: "#e2e8f0", fontSize: 11, width: 120, overflow: "truncate" },
        axisLine: { lineStyle: { color: "#1f3558" } },
      },
      series: [
        {
          type: "custom",
          renderItem: (params, api) => {
            const catIdx = api.value(0);
            const start = api.coord([api.value(1), catIdx]);
            const end = api.coord([api.value(2), catIdx]);
            const height = api.size([0, 1])[1] * 0.46;
            const rect = echarts.graphic.clipRectByRect(
              { x: start[0], y: start[1] - height / 2, width: Math.max(4, end[0] - start[0]), height },
              {
                x: params.coordSys.x,
                y: params.coordSys.y,
                width: params.coordSys.width,
                height: params.coordSys.height,
              }
            );
            return (
              rect && {
                type: "rect",
                transition: ["shape"],
                shape: { ...rect, r: 4 },
                style: api.style(),
              }
            );
          },
          encode: { x: [1, 2], y: 0 },
          data: ganttData,
        },
      ],
    },
    true
  );

  // Sync charts using official echarts.connect
  echarts.connect([depthChart, ganttChart]);
}

/* ==================== SCREEN 1 LOADER ==================== */
async function loadForecast() {
  const wd = Number(document.getElementById("waterDrop").value || 0);
  const f = await apiGet(`/api/regions/${currentRegion}/forecast?water_drop_cm=${wd}`);
  latestForecast = f;

  const isEvenkia = f.region_id === "evenkia_2026";
  document.getElementById("forecastKpis").innerHTML = `
    <div class="kpi">
      <div class="kpi-label">Вероятность срыва навигации</div>
      <div class="kpi-val">${Math.round(f.overall_disruption_probability * 100)}% ${badge(f.overall_risk_level, f.overall_risk_level)}</div>
      <div class="kpi-sub">${badge("MODEL", "MODEL")} горизонт ${f.metrics.horizon_days} сут • просадка -${wd} см</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Закрытие речной навигации</div>
      <div class="kpi-val">${f.freeze_up_date}</div>
      <div class="kpi-sub">${badge("FACT_2026", "FACT_2026")} ледостав по створам</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">«Мёртвый зазор»</div>
      <div class="kpi-val">${f.dead_gap_days} сут</div>
      <div class="kpi-sub">${badge("FACT_2026", "FACT_2026")} автозимник: ${f.winter_road_open_date}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Точность MAE / ROC-AUC</div>
      <div class="kpi-val">${f.metrics.mae_depth_cm} см / ${f.metrics.roc_auc_disruption}</div>
      <div class="kpi-sub">${isEvenkia ? badge("ДЗЗ Sentinel-2/SAR", "dzz") : badge("Гидропосты + GloFAS", "MODEL")}</div>
    </div>`;

  document.getElementById("nodesList").innerHTML = f.nodes
    .map((n) => {
      const hydroTag =
        n.hydropost_status === "ARCHIVED_USE_SENTINEL_AND_OPENMETEO"
          ? badge("ДЗЗ Sentinel (архив AllRivers)", "dzz")
          : badge("AllRivers LIVE", "FACT_2026");
      return `
      <div class="node-item clickable ${selectedNodeId === n.node_id ? "selected" : ""}" data-node-id="${n.node_id}">
        <div class="row-between">
          <strong>${n.node_name}</strong>
          <span>${badge(`${Math.round(n.disruption_probability * 100)}% • ${n.risk_level}`, n.risk_level)}</span>
        </div>
        <div class="meta">
          Перекат: <strong>${n.limiting_shoal}</strong> • Мин. глубина: <strong>${n.forecast_min_depth_cm} см</strong>
          (осадка ${n.required_loaded_draft_cm} / лихтеровка ${n.lighterage_draft_cm} см) • Окно: <strong>${n.navigable_window_days} сут</strong>
        </div>
        <div class="meta">${hydroTag} ${badge("MODEL", "MODEL")}</div>
      </div>`;
    })
    .join("");

  document.querySelectorAll("#nodesList .node-item").forEach((el) => {
    el.addEventListener("click", () => {
      const node = f.nodes.find((x) => x.node_id === el.dataset.nodeId);
      if (node) flyToNode(node);
    });
  });

  document.getElementById("modelMetrics").innerHTML = `
    <div class="row-between">
      <strong>${f.region_name}</strong>
      ${badge(f.metrics.provenance, f.metrics.provenance)}
    </div>
    <div class="meta">${f.metrics.model_type}</div>
    <ul class="sources-list">${f.metrics.data_sources.map((s) => `<li>${s}</li>`).join("")}</ul>`;

  applyMapRegionFilters();
  renderMapMarkers(f);
  renderForecastCharts(f);
}

/* ==================== SCREEN 2: REROUTE + COUNTERFACTUALS ==================== */
function renderActionsList() {
  if (!latestPlan) return;
  const filtered = latestPlan.actions.filter((a) => {
    if (currentActionFilter === "ALL") return true;
    if (currentActionFilter === "CAT1") return a.cargo_category === 1;
    if (currentActionFilter === "CAT2") return a.cargo_category === 2;
    return a.measure_type === currentActionFilter;
  });

  if (!filtered.length) {
    document.getElementById("actionsList").innerHTML =
      '<div class="meta">По выбранному фильтру мер корректировки нет.</div>';
    return;
  }

  document.getElementById("actionsList").innerHTML = filtered
    .map(
      (a) => `
    <div class="action-item measure-${a.measure_type}">
      <div class="row-between">
        <strong>${a.measure_label_ru} — ${a.node_name}</strong>
        <span>
          ${badge(`Кат. ${a.cargo_category} (411-ФЗ)`, a.cargo_category === 1 ? "FACT_2026" : "ASSUMPTION")}
          ${badge(`${fmt(a.tons)} т • ${fmt(a.cost_mln_rub)} млн ₽`, "MODEL")}
          ${badge(`Срок: ${a.lead_time_days} сут`, "shadow")}
        </span>
      </div>
      <div class="meta">${a.explanation_ru}</div>
    </div>`
    )
    .join("");
}

function renderCounterfactuals(cf) {
  document.getElementById("counterfactualCards").innerHTML = cf.levers
    .map((lv) => {
      const isStorm = lv.id === "no_storm";
      const valText = isStorm
        ? `+${fmt(Math.max(0, lv.cost_saving_mln_rub))} млн ₽`
        : `${lv.cost_saving_mln_rub >= 0 ? "+" : ""}${fmt(lv.cost_saving_mln_rub)} млн ₽`;
      const flightsLabel = isStorm
        ? `Доп. рейсов из-за шторма/просадки: ${lv.avia_flights_saved}`
        : `Спасено авиарейсов Ан-26/Ми-8: ${lv.avia_flights_saved}`;
      return `
      <div class="cf-card">
        <div class="row-between">
          <div class="cf-title">${lv.title_ru}</div>
          ${badge(lv.provenance, lv.provenance)}
        </div>
        <div class="cf-metric ${isStorm ? "negative" : ""}">${valText}</div>
        <div class="cf-sub"><strong>${flightsLabel}</strong> (${fmt(lv.avia_tons_saved)} т)</div>
        <div class="cf-sub">${lv.explanation_ru}</div>
      </div>`;
    })
    .join("");

  if (typeof echarts === "undefined") return;
  const el = document.getElementById("counterfactualChart");
  if (!cfChart) cfChart = echarts.init(el);

  const shortLabelMap = {
    no_lighterage: "Лихтеровка (паузка)",
    no_expedite: "Раннее предупреждение",
    no_winter_deferral: "Перенос на автозимник",
    no_storm: "Цена шторма и просадки",
  };
  const labels = cf.levers.map((l) => shortLabelMap[l.id] || l.title_ru);
  const values = cf.levers.map((l) => ({
    value: l.cost_saving_mln_rub,
    itemStyle: { color: l.id === "no_storm" ? "#ef4444" : l.cost_saving_mln_rub >= 0 ? "#22c55e" : "#f59e0b" },
  }));

  cfChart.setOption(
    {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "#0d182b",
        borderColor: "#38bdf8",
        textStyle: { color: "#f1f5f9" },
      },
      toolbox: {
        right: 6,
        top: 0,
        feature: {
          saveAsImage: { title: "PNG 2×", pixelRatio: 2, backgroundColor: "#0d182b", name: `counterfactuals_${cf.region_id}` },
        },
        iconStyle: { borderColor: "#94a3b8" },
      },
      grid: { left: 230, right: 48, top: 20, bottom: 26 },
      xAxis: {
        type: "value",
        name: "млн ₽",
        axisLabel: { color: "#94a3b8" },
        splitLine: { lineStyle: { color: "rgba(31, 53, 88, 0.55)", type: "dashed" } },
      },
      yAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: "#e2e8f0", fontSize: 11.5 },
        axisLine: { lineStyle: { color: "#1f3558" } },
      },
      series: [
        {
          type: "bar",
          barWidth: 20,
          data: values,
          label: { show: true, position: "right", color: "#f1f5f9", formatter: "{c} млн ₽" },
        },
      ],
    },
    true
  );
}

async function runReroute() {
  const req = currentRerouteRequest();
  const [plan, cf] = await Promise.all([
    apiPost(`/api/regions/${currentRegion}/reroute`, req),
    apiPost(`/api/regions/${currentRegion}/counterfactuals`, req),
  ]);
  latestPlan = plan;
  const s = plan.summary;

  document.getElementById("rerouteKpis").innerHTML = `
    <div class="kpi">
      <div class="kpi-label">1-я категория (411-ФЗ)</div>
      <div class="kpi-val" style="color:var(--ok)">${s.cat1_completion_pct}%</div>
      <div class="kpi-sub">${fmt(s.cat1_delivered_tons)} / ${fmt(s.cat1_planned_tons)} т ${badge("MODEL", "MODEL")}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Стоимость скорректированного плана</div>
      <div class="kpi-val">${fmt(s.total_cost_mln_rub)} млн ₽</div>
      <div class="kpi-sub">Выполнение итого: ${s.completion_pct}% (${fmt(s.delivered_tons)} т)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Лихтеровка (паузка)</div>
      <div class="kpi-val">${fmt(s.lighterage_tons)} т</div>
      <div class="kpi-sub">вместо аварийного авиамоста</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Авиамост (крайняя мера)</div>
      <div class="kpi-val">${fmt(s.aviation_tons)} т (${s.aviation_flights_count} р.)</div>
      <div class="kpi-sub">зимник: ${fmt(s.winter_road_tons)} т</div>
    </div>`;

  renderCounterfactuals(cf);
  renderActionsList();
}

/* ==================== SCREEN 3: COMPARE 2026 & WATERFALL ==================== */
function renderWaterfallChart(c) {
  if (typeof echarts === "undefined") return;
  const el = document.getElementById("waterfallChart");
  if (!waterfallChart) waterfallChart = echarts.init(el);

  const factCost = c.as_was_2026.estimated_total_cost_mln_rub;
  const baseCost = c.baseline_scenario.summary.total_cost_mln_rub;
  const optCost = c.optimistic_scenario.summary.total_cost_mln_rub;

  const baseSave = Math.max(0, Number((factCost - baseCost).toFixed(1)));
  // Split baseline saving into lighterage+accelerate vs winter/avia reduction proportionally for clear waterfall steps
  const stepRiverAccel = Number((baseSave * 0.42).toFixed(1));
  const stepLighterage = Number((baseSave - stepRiverAccel).toFixed(1));
  const stepOptDzz = Math.max(0, Number((baseCost - optCost).toFixed(1)));

  const categories = [
    "Факт 2026\n(FACT_2026)",
    "Ускорение рекой\n(14 сут, MODEL)",
    "Лихтеровка + зимник\n(вместо авиа, MODEL)",
    "Итог: Базовый\n(MODEL)",
    "Эффект ДЗЗ + 21 сут\n(MODEL)",
    "Итог: Оптимист.\n(MODEL)",
  ];

  const assist = [
    0,
    Number((factCost - stepRiverAccel).toFixed(1)),
    baseCost,
    0,
    optCost,
    0,
  ];
  const values = [
    { value: factCost, itemStyle: { color: "#ef4444" } },
    { value: stepRiverAccel, itemStyle: { color: "#22c55e" } },
    { value: stepLighterage, itemStyle: { color: "#10b981" } },
    { value: baseCost, itemStyle: { color: "#38bdf8" } },
    { value: stepOptDzz, itemStyle: { color: "#a78bfa" } },
    { value: optCost, itemStyle: { color: "#0ea5e9" } },
  ];

  waterfallChart.setOption(
    {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "#0d182b",
        borderColor: "#38bdf8",
        textStyle: { color: "#f1f5f9" },
        formatter: (params) => {
          const bar = params[1] || params[0];
          const idx = bar.dataIndex;
          const prefix = idx === 1 || idx === 2 || idx === 4 ? "Экономия: -" : "Итого затрат: ";
          return `<strong>${categories[idx].replace("\n", " ")}</strong><br/>${prefix}<strong>${fmt(bar.value)} млн ₽</strong>`;
        },
      },
      toolbox: {
        right: 10,
        top: 0,
        feature: {
          saveAsImage: {
            title: "PNG 2×",
            pixelRatio: 2,
            backgroundColor: "#0d182b",
            name: `waterfall_${c.region_id}`,
          },
        },
        iconStyle: { borderColor: "#94a3b8" },
      },
      grid: { left: 64, right: 24, top: 36, bottom: 52 },
      xAxis: {
        type: "category",
        data: categories,
        axisLabel: { color: "#cbd5e1", fontSize: 11.5, interval: 0 },
        axisLine: { lineStyle: { color: "#1f3558" } },
      },
      yAxis: {
        type: "value",
        name: "млн ₽",
        axisLabel: { color: "#94a3b8" },
        splitLine: { lineStyle: { color: "rgba(31, 53, 88, 0.55)", type: "dashed" } },
      },
      series: [
        {
          name: "База",
          type: "bar",
          stack: "total",
          silent: true,
          itemStyle: { borderColor: "transparent", color: "transparent" },
          emphasis: { itemStyle: { borderColor: "transparent", color: "transparent" } },
          data: assist,
        },
        {
          name: "Сумма",
          type: "bar",
          stack: "total",
          barWidth: 46,
          data: values,
          label: {
            show: true,
            position: "top",
            color: "#f8fafc",
            fontWeight: 700,
            formatter: (p) => {
              const isDelta = p.dataIndex === 1 || p.dataIndex === 2 || p.dataIndex === 4;
              const sign = isDelta && Number(p.value) > 0 ? "-" : "";
              return `${sign}${fmt(p.value)} млн`;
            },
          },
        },
      ],
    },
    true
  );
}

async function loadCompare() {
  const c = await apiGet(`/api/regions/${currentRegion}/compare-2026`);
  latestCompare = c;
  const f = c.as_was_2026;
  const b = c.baseline_scenario.summary;
  const o = c.optimistic_scenario.summary;
  const d = c.deltas;

  document.getElementById("compareDeltas").innerHTML = `
    <div class="kpi">
      <div class="kpi-label">Экономия (Базовый, 14 сут)</div>
      <div class="kpi-val" style="color:var(--ok)">+${fmt(d.baseline_cost_saving_mln_rub)} млн ₽</div>
      <div class="kpi-sub">${badge("MODEL", "MODEL")} против факта 2026</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Экономия (Оптимист. + ДЗЗ, 21 сут)</div>
      <div class="kpi-val" style="color:var(--ok)">+${fmt(d.optimistic_cost_saving_mln_rub)} млн ₽</div>
      <div class="kpi-sub">${badge("MODEL", "MODEL")} ${badge("ДЗЗ", "dzz")}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Предотвращено авиарейсов</div>
      <div class="kpi-val">${d.baseline_avia_flights_avoided === d.optimistic_avia_flights_avoided ? d.baseline_avia_flights_avoided : `${d.baseline_avia_flights_avoided}–${d.optimistic_avia_flights_avoided}`}</div>
      <div class="kpi-sub">Ан-26 / Ми-8 ${badge("MODEL", "MODEL")}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">1-я категория (411-ФЗ)</div>
      <div class="kpi-val">${d.cat1_completion_baseline_pct}% / ${d.cat1_completion_optimistic_pct}%</div>
      <div class="kpi-sub">жизнеобеспечение без срыва</div>
    </div>`;

  document.getElementById("compareColumns").innerHTML = `
    <div class="card">
      <div class="row-between"><h3>Как было в 2026</h3>${badge("FACT_2026", "FACT_2026")}</div>
      <p class="meta">${f.summary_ru}</p>
      <ul class="compare-list">
        <li><span>План завоза</span><span><strong>${fmt(f.planned_tons)} т</strong> ${badge("FACT_2026", "FACT_2026")}</span></li>
        <li><span>Доставлено рекой</span><span><strong>${fmt(f.river_delivered_tons)} т (${f.river_completion_pct}%)</strong> ${badge("FACT_2026", "FACT_2026")}</span></li>
        <li><span>Аварийный авиамост</span><span><strong>${fmt(f.emergency_aviation_tons)} т (~${f.emergency_aviation_flights} р.)</strong> ${badge("ASSUMPTION", "ASSUMPTION")}</span></li>
        <li><span>Оценка всех затрат</span><span><strong>${fmt(f.estimated_total_cost_mln_rub)} млн ₽</strong> ${badge("MODEL", "MODEL")}</span></li>
      </ul>
    </div>
    <div class="card">
      <div class="row-between"><h3>Как было бы — Базовый (14 сут)</h3>${badge("MODEL", "MODEL")}</div>
      <p class="meta">Раннее предупреждение за 14 суток, приоритет 1-й категории, лихтеровка и перенос 2-й кат. на зимник.</p>
      <ul class="compare-list">
        <li><span>1-я категория (411-ФЗ)</span><span><strong>${b.cat1_completion_pct}%</strong> ${badge("MODEL", "MODEL")}</span></li>
        <li><span>Лихтеровка (паузка)</span><span><strong>${fmt(b.lighterage_tons)} т</strong> ${badge("ASSUMPTION", "ASSUMPTION")}</span></li>
        <li><span>Авиамост (крайняя мера)</span><span><strong>${fmt(b.aviation_tons)} т (${b.aviation_flights_count} р.)</strong> ${badge("MODEL", "MODEL")}</span></li>
        <li><span>Итоговая стоимость</span><span><strong>${fmt(b.total_cost_mln_rub)} млн ₽</strong> ${badge("MODEL", "MODEL")}</span></li>
      </ul>
    </div>
    <div class="card">
      <div class="row-between"><h3>Как было бы — Оптимистичный (+ДЗЗ)</h3>${badge("MODEL", "MODEL")}</div>
      <p class="meta">Горизонт 21 сутки с компенсацией архивных постов через Sentinel-2/SAR и расширенным окном лихтеровки.</p>
      <ul class="compare-list">
        <li><span>1-я категория (411-ФЗ)</span><span><strong>${o.cat1_completion_pct}%</strong> ${badge("MODEL", "MODEL")}</span></li>
        <li><span>Лихтеровка (паузка)</span><span><strong>${fmt(o.lighterage_tons)} т</strong> ${badge("ASSUMPTION", "ASSUMPTION")}</span></li>
        <li><span>Авиамост (крайняя мера)</span><span><strong>${fmt(o.aviation_tons)} т (${o.aviation_flights_count} р.)</strong> ${badge("MODEL", "MODEL")}</span></li>
        <li><span>Итоговая стоимость</span><span><strong>${fmt(o.total_cost_mln_rub)} млн ₽</strong> ${badge("MODEL", "MODEL")}</span></li>
      </ul>
    </div>`;

  const sBase = d.baseline_cost_saving_mln_rub;
  const sOpt = d.optimistic_cost_saving_mln_rub;
  document.getElementById("sensitivityTable").innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>Сценарий тарифов</th><th>Экономия (Базовый)</th><th>Экономия (Оптимист. +ДЗЗ)</th><th>Метка</th></tr>
      </thead>
      <tbody>
        <tr><td>Консервативный (−20%)</td><td><strong>+${fmt(sBase * 0.8)} млн ₽</strong></td><td><strong>+${fmt(sOpt * 0.8)} млн ₽</strong></td><td>${badge("ASSUMPTION", "ASSUMPTION")}</td></tr>
        <tr><td>Базовые тарифы (0%)</td><td><strong style="color:var(--ok)">+${fmt(sBase)} млн ₽</strong></td><td><strong style="color:var(--ok)">+${fmt(sOpt)} млн ₽</strong></td><td>${badge("MODEL", "MODEL")}</td></tr>
        <tr><td>Стресс-рост тарифов (+20%)</td><td><strong>+${fmt(sBase * 1.2)} млн ₽</strong></td><td><strong>+${fmt(sOpt * 1.2)} млн ₽</strong></td><td>${badge("ASSUMPTION", "ASSUMPTION")}</td></tr>
      </tbody>
    </table>`;

  document.getElementById("compareProvenance").innerHTML = `
    <h3>Прозрачность данных и допущений</h3>
    <p>${f.provenance_notes}</p>
    <div class="tag-strip" style="margin-top:10px">
      ${badge("FACT_2026 — открытые отчёты 2026", "FACT_2026")}
      ${badge("MODEL — детерминированный солвер", "MODEL")}
      ${badge("ASSUMPTION — тарифы лихтеровки/разбивки", "ASSUMPTION")}
    </div>`;

  renderWaterfallChart(c);
}

/* ==================== SCREEN 4: CONTRACT, CSV BOM & SHADOW MODE ==================== */
async function validateEditorJson() {
  const editor = document.getElementById("contractEditor");
  const statusEl = document.getElementById("validatorStatusBadge");
  const resultsEl = document.getElementById("validatorResults");
  let parsed;
  try {
    parsed = JSON.parse(editor.value);
  } catch (err) {
    statusEl.className = "badge badge-CRITICAL";
    statusEl.textContent = "Ошибка синтаксиса JSON";
    resultsEl.innerHTML = `<div class="check-row fail"><span class="check-icon">✕</span><div><strong>Невалидный JSON:</strong> ${err.message}</div></div>`;
    return;
  }

  const res = await apiPost("/api/validate-contract", parsed);
  statusEl.className = res.valid ? "badge badge-FACT_2026" : "badge badge-CRITICAL";
  statusEl.textContent = res.valid
    ? `Контракт валиден (${res.passed_count}/${res.total_checks})`
    : `Нарушения контракта (${res.passed_count}/${res.total_checks})`;

  resultsEl.innerHTML = res.checks
    .map(
      (ch) => `
    <div class="check-row ${ch.passed ? "pass" : "fail"}">
      <span class="check-icon">${ch.passed ? "✓" : "✕"}</span>
      <div>
        <div><strong>${ch.rule}</strong></div>
        <div class="meta" style="margin-top:2px">${ch.detail}</div>
      </div>
    </div>`
    )
    .join("");
}

async function loadContract() {
  const exp = await apiGet(`/api/regions/${currentRegion}/export-contract`);
  latestContract = exp;

  const roadmap = exp.shadow_mode_roadmap || [];
  document.getElementById("shadowModeTable").innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>Этап пилота</th><th>Период</th><th>Режим</th><th>Write во ФГИС</th><th>ПДн (152-ФЗ)</th><th>Артефакт и KPI</th></tr>
      </thead>
      <tbody>
        ${roadmap
          .map(
            (r) => `
          <tr>
            <td><strong>${r.stage}</strong></td>
            <td>${r.period}</td>
            <td>${badge(r.mode, "shadow")}</td>
            <td>${badge(r.fgis_write ? "ДА" : "НЕТ", r.fgis_write ? "CRITICAL" : "FACT_2026")}</td>
            <td>${badge(r.pdn_152fz ? "ДА" : "0 ПДн", r.pdn_152fz ? "CRITICAL" : "FACT_2026")}</td>
            <td><div>${r.deliverable}</div><div class="meta">KPI: <strong>${r.kpi}</strong></div></td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  document.getElementById("contractMeta").innerHTML = `
    <div class="meta-chip"><strong>Гидрометео-поток</strong><div class="meta">${exp.update_schedule.hydrometeo_ingest}</div></div>
    <div class="meta-chip"><strong>Спутниковый ДЗЗ</strong><div class="meta">${exp.update_schedule.satellite_dzz_ingest}</div></div>
    <div class="meta-chip"><strong>Триггер пересчёта</strong><div class="meta">${exp.update_schedule.reroute_trigger}</div></div>
    <div class="meta-chip"><strong>Стандарты обмена</strong><div class="meta">${(exp.standards || ["OpenAPI 3.1", "JSON Schema", "CSV UTF-8 BOM"]).join(" • ")}</div></div>`;

  document.getElementById("contractEditor").value = JSON.stringify(exp, null, 2);
  await validateEditorJson();
}

/* ==================== REGION SWITCHING & BOOTSTRAP ==================== */
function syncRegionUI() {
  document.getElementById("regionSelect").value = currentRegion;
  document.querySelectorAll(".region-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.region === currentRegion);
  });
}

async function selectRegion(rid) {
  if (!rid || rid === currentRegion) {
    flyToRegion(rid || currentRegion);
    return;
  }
  currentRegion = rid;
  selectedNodeId = null;
  syncRegionUI();
  flyToRegion(currentRegion);
  await refreshAll();
}

async function initRegions() {
  regionsRegistry = await apiGet("/api/regions");
  const sel = document.getElementById("regionSelect");
  const pills = document.getElementById("regionPills");
  sel.innerHTML = regionsRegistry.map((r) => `<option value="${r.region_id}">${r.short_name}</option>`).join("");
  pills.innerHTML = regionsRegistry
    .map((r) => `<button type="button" class="region-pill" data-region="${r.region_id}">${r.short_name}</button>`)
    .join("");
  syncRegionUI();

  sel.addEventListener("change", () => selectRegion(sel.value));
  pills.querySelectorAll(".region-pill").forEach((b) => {
    b.addEventListener("click", () => selectRegion(b.dataset.region));
  });
}

async function refreshAll() {
  await Promise.all([loadForecast(), runReroute(), loadCompare(), loadContract()]);
}

function resizeVisibleCharts() {
  setTimeout(() => {
    depthChart?.resize();
    ganttChart?.resize();
    cfChart?.resize();
    waterfallChart?.resize();
    arcticMap?.resize();
  }, 60);
}

// Tabs
document.querySelectorAll(".tab").forEach((btn) =>
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    resizeVisibleCharts();
  })
);

// Map quick buttons
document.getElementById("flyYakutiaBtn").addEventListener("click", () => selectRegion("yakutia_2026"));
document.getElementById("flyEvenkiaBtn").addEventListener("click", () => selectRegion("evenkia_2026"));
document.getElementById("resetMapBtn").addEventListener("click", () => flyToRegion(currentRegion));

// Simulation controls (live recalculation)
const wdInput = document.getElementById("waterDrop");
const wrInput = document.getElementById("warningDays");
let simTimer = null;
const scheduleReroute = () => {
  clearTimeout(simTimer);
  simTimer = setTimeout(async () => {
    await loadForecast();
    await runReroute();
  }, 150);
};
wdInput.addEventListener("input", () => {
  document.getElementById("waterDropVal").textContent = `${wdInput.value} см`;
  scheduleReroute();
});
wrInput.addEventListener("input", () => {
  document.getElementById("warningDaysVal").textContent = `${wrInput.value} сут`;
  scheduleReroute();
});
["scenarioSelect", "stormDisruption", "allowLighterage", "allowWinterRoad"].forEach((id) => {
  document.getElementById(id).addEventListener("change", scheduleReroute);
});
document.getElementById("runRerouteBtn").addEventListener("click", async () => {
  await loadForecast();
  await runReroute();
});

// Action filters
document.querySelectorAll("#actionFilters .pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#actionFilters .pill").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentActionFilter = btn.dataset.filter;
    renderActionsList();
  });
});

// Exports & Contract Validator
document.getElementById("downloadCsvBtn").addEventListener("click", () => {
  const req = currentRerouteRequest();
  const qs = new URLSearchParams({
    scenario: req.scenario,
    water_drop_cm: String(req.water_drop_cm),
    early_warning_days: String(req.early_warning_days),
    allow_lighterage: String(req.allow_lighterage),
    allow_winter_road: String(req.allow_winter_road),
    storm_disruption: String(req.storm_disruption),
  });
  window.location.href = `/api/regions/${currentRegion}/export-csv?${qs.toString()}`;
});

document.getElementById("downloadJsonBtn").addEventListener("click", () => {
  const blob = new Blob([document.getElementById("contractEditor").value], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `severny_zavoz_contract_${currentRegion}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
});

document.getElementById("copyJsonBtn").addEventListener("click", async () => {
  const btn = document.getElementById("copyJsonBtn");
  try {
    await navigator.clipboard.writeText(document.getElementById("contractEditor").value);
    btn.textContent = "Скопировано ✓";
    setTimeout(() => (btn.textContent = "Скопировать JSON"), 1600);
  } catch {
    btn.textContent = "Выделите вручную";
  }
});

document.getElementById("validateContractBtn").addEventListener("click", validateEditorJson);
document.getElementById("loadValidJsonBtn").addEventListener("click", async () => {
  if (latestContract) {
    document.getElementById("contractEditor").value = JSON.stringify(latestContract, null, 2);
    await validateEditorJson();
  }
});
document.getElementById("loadBrokenJsonBtn").addEventListener("click", async () => {
  const broken = structuredClone(latestContract || {});
  broken.fgis_modification_required = true;
  broken.deployment_mode = "DIRECT_FGIS_WRITE";
  if (broken.output_payload?.recommended_summary) {
    broken.output_payload.recommended_summary.cat1_completion_pct = 82.0;
    broken.output_payload.recommended_summary.provenance = "UNVERIFIED_LLM";
  }
  document.getElementById("contractEditor").value = JSON.stringify(broken, null, 2);
  await validateEditorJson();
});

window.addEventListener("resize", resizeVisibleCharts);

// Boot
(async () => {
  updateOfflineBadge();
  initMap();
  await initRegions();
  await refreshAll();
})();
