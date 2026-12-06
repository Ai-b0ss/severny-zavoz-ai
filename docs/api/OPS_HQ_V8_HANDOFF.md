# OPS HQ v8 — Backend handoff (Sprint 4B: Оперативный штаб + Геоинформационный центр)

Ветка: `artem-backend` (от `origin/main` `cd27db2`). Источник истины для frontend Sprint 4 — этот документ,
[`CONTRACT.md`](../../CONTRACT.md) (§6), [`openapi.json`](openapi.json) и сгенерированные типы
[`ops_hq_v8.types.ts`](ops_hq_v8.types.ts).

> **Отклонение от ТЗ:** хранилище штаба — **PostgreSQL** (требование владельца проекта), а не SQLite из исходной спецификации.
> Legacy-эндпоинты без БД продолжают работать; новые доменные endpoints без `OPS_DATABASE_URL` честно отвечают `503 storage_unavailable`.

---

## 1. Установка, окружение, БД, миграции, артефакты, capabilities

### Переменные окружения

| Переменная | По умолчанию | Назначение |
| :--- | :--- | :--- |
| `OPS_DATABASE_URL` | — (не задана → `503 storage_unavailable` на `/api/ops/*`, `/api/alerts`, `/api/jobs`, `/api/recommendations`, `/hitl/*`) | DSN PostgreSQL ≥ 14, например `postgresql://ops:ops@127.0.0.1:5432/severny_ops` |
| `OFFLINE_MODE` | `1` в demo | Никаких внешних API/CDN/LLM/скачиваний в runtime |
| `OPS_TRAINING_ENABLED` | `0` | `1` + установленный `lightgbm` → capability `model_training` доступна |
| `OPS_JOB_WORKERS` | `2` | Потоки фоновых job |
| `OPS_RUNTIME_DIR` | `<repo>/runtime` | `ml_staging/{job}`, `ml_archive/{version}` (в `.gitignore`) |
| `OPS_TEST_DATABASE_URL` | — | Готовая тестовая БД для pytest; иначе `tests/conftest.py` поднимает временный кластер (`initdb`/`pg_ctl`) |

### Запуск

```bash
# Docker (PostgreSQL 16 + API, офлайн)
docker compose -f docker-compose.offline.yml up --build
```

```bash
# Локально: свой PostgreSQL
createdb severny_ops
export OPS_DATABASE_URL=postgresql://$USER@127.0.0.1:5432/severny_ops OFFLINE_MODE=1
.venv/bin/python -m uvicorn backend.main:app --port 8000
```

Зависимости: `psycopg[binary]>=3.2,<4`, `psycopg-pool>=3.2,<4` (`backend/requirements.txt`).

### Схема и миграции

Миграции идемпотентны и применяются при старте (FastAPI lifespan) и лениво при первом обращении к доменному API
(`backend/ops/db.py`, таблица `schema_migrations`). Таблицы: `forecasts`, `plans` (immutable, `plan_sha256`),
`jobs`, `model_versions`, `alerts`, `alert_observations`, `alert_history`, `recommendations`, `hitl_quotes`,
`hitl_commits`, `decisions`, `audit_events`. После рестарта job в `queued/running` помечаются
`failed` с `error_code=interrupted_by_restart`.

### Артефакты

- `data/ops_materialized_2026.json` — офлайн-предрасчёт дневных состояний сезона 2026 (status quo и ML v3 rolling LP)
  для snapshot/timeline/compare-timeline: `python scripts/build_ops_materialized.py` (`--check` — сверка SHA).
- `ml/artifacts/*` — активная модель; регистрируется в `model_versions` как `v3-<sha8 bundle>`.
- `docs/api/openapi.json` — генерируется из живого приложения; `docs/api/ops_hq_v8.types.ts` —
  `python scripts/gen_ops_ts_types.py` (`--check`).

### Capabilities

| Capability | Где видно | Значение в demo |
| :--- | :--- | :--- |
| `forecast_inference` | `GET /api/ml/models` → `inference` | доступна (локальные артефакты) |
| `model_training` | `GET /api/ml/models` → `training.available`, `reason_ru` | **недоступна** (`OPS_TRAINING_ENABLED=0`); `POST /api/jobs` → `503 training_unavailable` |
| Меры плана | `objective_result.capabilities` в плане | `lighterage`, `winter_road`, `aviation`, `partial_load`, `deferred` — да; **`reallocate_vessel` — нет** (LP не моделирует переброску судов, `allow_reallocation` не влияет на расчёт) |
| Доступность флота | `metric_metadata.fleet_availability_pct` | `coverage=no_data` (нет источника) |
| Фактические рейсы | `/logistics` | нет: только расчётные (`provenance=MODEL`), фактические поля `null` |

Shadow Mode не изменён: `fgis_write_back=false`, LATCH (`quote` → `commit` по `plan_sha256`), red gate
(`confirm_red_override` + причина), идемпотентность по `idempotency_key`. Оператор demo не аутентифицирован
(`actor` по умолчанию `demo-operator`).

---

## 2. Endpoints, перечисления, ошибки, null/coverage, пагинация, polling

### Новые endpoints

| Метод и путь | Назначение | Параметры |
| :--- | :--- | :--- |
| `GET /api/ops/snapshot` | Срез штаба на дату: KPI + metric_metadata, серии план/факт/прогноз, разрезы, сегменты, алерты, рекомендации | `as_of_date` (обяз.), `region_id`, `river`, `node_id` |
| `GET /api/ops/timeline` | Дневная лента на весь 2026 (365 дн): риск, алерты, coverage | `from`, `to`, `region_id`, `river` |
| `GET /api/ops/forecasts/{forecast_id}` | Сохранённый прогноз (квантили, issue date, версия модели) | — |
| `GET /api/ops/plans/{plan_id}` | Immutable план (запрос, summary, actions, objective_result, sha256) | — |
| `GET /api/ops/plans/{plan_id}/comparison` | «До / После» по узлу × категории, `TransportLoadItem[]` | `baseline_plan_id` |
| `GET /api/ops/audit` | Единый журнал (job, алерты, планы, HITL, решения) | `region_id`, `event_type`, `as_of_date`, `from`, `to`, `related_id`, `cursor`, `limit` |
| `GET /api/alerts` | Реестр алертов на дату | `as_of_date`, `region_id`, `river`, `severity`, `status`, `type`, `active_only`, `cursor`, `limit` |
| `GET /api/alerts/{alert_id}` | Алерт + история статусов | `as_of_date` |
| `PATCH /api/alerts/{alert_id}` | Переход lifecycle | `AlertPatchRequest` |
| `POST /api/jobs` | Запуск `forecast_inference` / `optimization` / `model_training` | Тело `{kind, region_id, as_of_date, parameters, idempotency_key}` (для обучения без региона/даты); `202` + `Location`; повтор с тем же `idempotency_key` → `200` |
| `GET /api/jobs` | Список job | `kind`, `status`, `region_id`, `cursor`, `limit` |
| `GET /api/jobs/{job_id}` | Статус job (polling) | — |
| `GET /api/ml/models` | Реестр версий + capabilities | — |
| `GET /api/ml/models/{version}` | Версия модели (метрики с определениями) | — |
| `GET /api/recommendations` | Рекомендации планов | `as_of_date`, `region_id`, `river`, `plan_id`, `status`, `cursor`, `limit` |
| `GET /api/recommendations/{id}` | Рекомендация | — |
| `POST /api/recommendations/{id}/decision` | Принять (через LATCH) / отклонить с причиной | `RecommendationDecisionRequest` |
| `GET /api/regions/{id}/reference` | Справочник: сегменты, узлы, посты, флот (вместимости, профили) | — |
| `GET /api/regions/{id}/observations` | Наблюдения по посту/участку | `variable` (обяз.: `depth_cm` → `segment_id`; `water_level_cm` → `station_id` вида `post:…`; `discharge_m3s` → `station_id`), `as_of_date`, `purpose=operational\|evaluation`, `from`, `to` |
| `GET /api/regions/{id}/logistics` | Отгрузки из плана, расчётные рейсы, НП, склады | `as_of_date` (обяз.), `river`, `plan_id` |
| `GET /api/regions/{id}/compare-2026/timeline` | Дневная ретроспектива: status quo / ML v3 / факт | `from`, `to`, `scenario=status_quo_2026\|baseline_scenario\|both` |

### Расширенные legacy endpoints (обратно совместимы: без новых полей ответ бит-в-бит прежний)

- `POST /api/regions/{id}/reroute` — новые необязательные поля `objective`, `max_budget_increase_pct`,
  `baseline_plan_id`, `allow_aviation`, `allow_partial_load`, `allow_reallocation`. При их наличии план считается
  через `solve_objective_plan`, сохраняется в БД (если доступна) и получает `plan_id`, `objective_result`,
  `forecast_issue_date`, `recommendation_ids`.
- `POST /api/regions/{id}/hitl/quote` — `as_of_date`, `objective`, бюджет, разрешения мер, `plan_id`,
  `recommendation_id`. С `plan_id` котируется именно сохранённый план.
- `POST /api/regions/{id}/hitl/commit` — хранится в PostgreSQL; если котировка привязана к рекомендации, в той же
  транзакции рекомендация становится `accepted`, в ответе `decision_id`, `recommendation_id`, `alert_ids`.
- `GET /api/regions/{id}/hitl/journal` — читает из БД (≤ 200 записей на регион).
- `POST /api/regions/{id}/pareto` — `portfolio_mode=legacy_scenarios` (по умолчанию, прежний портфель) |
  `objectives` (4 плана по целям, `strategy_id=objective_<objective>`, рекомендуемый — `balanced`).

### Перечисления

| Тип | Значения |
| :--- | :--- |
| `Objective` | `max_delivery`, `min_cost`, `min_risk`, `balanced` |
| `AlertType` | `forecast`, `logistics`, `technical` |
| `AlertStatus` | `detected` → `reviewed` → `decision_made` → `resolved` (только вперёд, по одному шагу) |
| `RiskLevel` | `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`, `UNKNOWN` |
| `JobKind` / `JobStatus` | `forecast_inference`, `optimization`, `model_training` / `queued`, `running`, `succeeded`, `failed` |
| `RecommendationStatus` | `proposed`, `accepted`, `rejected` |
| `FleetType` | `RIVER_STANDARD`, `LIGHTERAGE_BARGE`, `WINTER_ROAD`, `AVIATION_AN26` |
| `DisplayProfile` | `dryCargo`, `tanker`, `pusherBarge`, `barge`, `truck`, `an26` |
| `Coverage` | `available`, `partial`, `no_data` |
| `ModelVersion.status` | `active`, `candidate`, `failed`, `archived` |
| `comparison.status` / `comparison_basis` | `available`, `comparison_unavailable` / `saved_plan`, `computed_status_quo` |
| `budget.status` / `budget.basis` | `not_requested`, `applied`, `budget_basis_unavailable` / `saved_plan`, `computed_legacy_baseline` |

### Ошибки

Единый формат: `{"detail": "<текст на русском>", "error_code": "<код>"}`. Валидация Pydantic — стандартный `422` FastAPI.

| HTTP | `error_code` |
| :--- | :--- |
| 400/422 | `invalid_date`, `date_out_of_range`, `as_of_date_required`, `invalid_date_range`, `invalid_range`, `invalid_scope`, `invalid_cursor`, `invalid_limit`, `station_required`, `segment_required`, `invalid_transition`, `decision_basis_required`, `resolution_basis_required`, `decision_ref_not_found`, `evidence_ref_not_found`, `reason_required`, `red_gate_confirmation_required` |
| 404 | `alert_not_found`, `job_not_found`, `plan_not_found`, `forecast_not_found`, `recommendation_not_found`, `model_version_not_found`, `quote_not_found` |
| 409 | `version_conflict`, `idempotency_conflict`, `invalid_state`, `joint_plan_conflict`, `stale_quote`, `plan_sha256_mismatch`, `baseline_incompatible`, `comparison_unavailable`, `training_in_progress`, `future_plan` |
| 503 | `storage_unavailable`, `model_unavailable`, `training_unavailable`, `forecast_unavailable` |

Ошибки job (в `JobDTO.error_code`): `interrupted_by_restart`, `quality_degraded`, `training_failed`,
`validation_failed`, `forecast_unavailable` и др.; провал job дополнительно создаёт `technical` алерт `al-tech-<job_id>`.

### null и coverage

- `null` всегда означает «нет данных», никогда не «0». Причина — в `metric_metadata.<kpi>.reason_ru` /
  `coverage_details` / `reason_ru` объекта.
- Даты симуляции — `YYYY-MM-DD` (2026-01-01…2026-12-31); технические отметки `*_at` — UTC ISO 8601 c `Z`.
- Нет утечки будущего: snapshot/alerts/recommendations на `as_of_date` видят только данные с датой ≤ `as_of_date`
  (проверяется `test_snapshot_no_future_leakage`).

### Пагинация

`{items, next_cursor, limit}`; `limit` по умолчанию 50, максимум 200; следующая страница — `?cursor=<next_cursor>`
(непрозрачная строка). Порядок стабилен.

### Polling job

`POST /api/jobs` → `202` + `Location: /api/jobs/{job_id}`. Опрашивать `GET /api/jobs/{job_id}` не чаще
`poll_after_ms` (1000 мс для инференса/оптимизации, 5000 мс для обучения); при `succeeded`/`failed` поле `null`
и опрос прекращается. `progress_pct` nullable/ступенчатый (по стадиям), не интерполировать.
Результат: `result_ref = {type: "forecast"|"plan"|"model_version", id}` + краткий `result`.

### curl на реальных ID (demo, OFFLINE)

```bash
API=http://127.0.0.1:8000
curl -s "$API/api/ops/snapshot?as_of_date=2026-08-12&region_id=yakutia_2026"
```

```bash
curl -s "$API/api/ops/timeline?from=2026-01-01&to=2026-12-31&region_id=yakutia_2026"
```

```bash
curl -s "$API/api/alerts?as_of_date=2026-08-12&region_id=yakutia_2026&severity=CRITICAL&limit=20"
```

```bash
curl -s "$API/api/alerts/al-fc-yakutia_2026-indigirka_sypnoy-2026-06-01?as_of_date=2026-08-12"
```

```bash
curl -s -X PATCH "$API/api/alerts/al-fc-yakutia_2026-indigirka_sypnoy-2026-06-01" -H 'Content-Type: application/json' \
  -d '{"status":"reviewed","expected_version":1,"reason":"Принято в работу дежурной сменой"}'
```

```bash
curl -s -i -X POST "$API/api/jobs" -H 'Content-Type: application/json' -d '{"kind":"optimization","region_id":"yakutia_2026","as_of_date":"2026-08-12","idempotency_key":"opt-0812-balanced","parameters":{"objective":"balanced","max_budget_increase_pct":15,"early_warning_days":14}}'
```

```bash
curl -s -X POST "$API/api/jobs" -H 'Content-Type: application/json' -d '{"kind":"forecast_inference","region_id":"yakutia_2026","as_of_date":"2026-08-12","idempotency_key":"fc-0812","parameters":{"force_refresh":false}}'
```

```bash
curl -s "$API/api/jobs/<job_id>"
```

```bash
curl -s "$API/api/ops/plans/pl-53233270dc9d23ccb760/comparison"
```

```bash
curl -s "$API/api/recommendations?plan_id=pl-53233270dc9d23ccb760"
```

```bash
curl -s -X POST "$API/api/recommendations/<rc-id>/decision" -H 'Content-Type: application/json' \
  -d '{"decision":"reject","reason":"Нет подтверждения подрядчика","expected_version":1,"idempotency_key":"dec-1"}'
```

```bash
curl -s "$API/api/regions/yakutia_2026/reference"
```

```bash
curl -s "$API/api/regions/yakutia_2026/observations?variable=discharge_m3s&station_id=indigirka_bar&as_of_date=2026-08-12"
```

```bash
curl -s "$API/api/regions/yakutia_2026/observations?variable=depth_cm&segment_id=yana_bar_cut&as_of_date=2026-08-12"
```

```bash
curl -s "$API/api/regions/yakutia_2026/logistics?as_of_date=2026-08-12"
```

```bash
curl -s "$API/api/regions/yakutia_2026/compare-2026/timeline?from=2026-06-01&to=2026-10-15&scenario=both"
```

```bash
curl -s "$API/api/ml/models"
```

```bash
curl -s "$API/api/ops/audit?region_id=yakutia_2026&limit=50"
```

`pl-53233270dc9d23ccb760` — пример ID из smoke-прогона (ID детерминирован от региона, даты, запроса и версий данных;
в новой БД появится после первого `optimization` job с теми же параметрами). Узлы: `yana_bar`, `yana_ust_kuyga`,
`indigirka_sypnoy`; пост `indigirka_bar`; участок `yana_bar_cut`. Пример группы сравнения (`indigirka_sypnoy`):
`AVIATION_AN26` 39 рейсов, `average_load_pct` 98.96; `WINTER_ROAD` 509 рейсов.

---

## 3. Матрица UI → API

| Экран / элемент UI | API | Примечание |
| :--- | :--- | :--- |
| Ползунок даты, карта (риск сегментов) | `GET /api/ops/timeline` (1 раз на год) + `GET /api/ops/snapshot` на выбранную дату | Не пересчитывать solver при движении; вне покрытия — серый/н/д из `coverage` |
| Геометрия | `GET /api/regions/{id}/geo` (legacy) | Сегменты связываются по `segment_id` из `snapshot.segment_states` |
| KPI-карточки | `snapshot.kpis` + `snapshot.metric_metadata` | Единицы, источник, `reason_ru` для null |
| График план/факт/прогноз | `snapshot.series.plan_fact_forecast` + `plan_fact_forecast_meta` | `fact` = null (нет фактов поставок) |
| Разрезы по рекам/узлам/категориям/транспорту | `snapshot.by_river`, `by_node`, `by_category`, `transport_breakdown` | |
| Лента и карточка алерта | `GET /api/alerts`, `GET /api/alerts/{id}` | Тот же `alert_id` на карте и в штабе |
| Кнопки lifecycle | `PATCH /api/alerts/{id}` с `expected_version` | `409 version_conflict` → перечитать; accepted ≠ resolved |
| «Обновить прогноз» | `POST /api/jobs {kind:"forecast_inference"}` → polling | Результат — `GET /api/ops/forecasts/{id}`, `GET /api/regions/{id}/forecast` |
| «Переобучить модель» | `GET /api/ml/models` (`training.available`) → `POST /api/jobs {kind:"model_training"}` | Кнопка disabled + `reason_ru`, если capability=false |
| Наблюдения | `GET /api/regions/{id}/observations` | `quality` и `purpose` подписывать |
| Реестр моделей | `GET /api/ml/models`, `/api/ml/models/{version}` | Метрики с `metric_definitions_ru` |
| Оптимизация (цель, бюджет, меры) | `POST /api/jobs {kind:"optimization"}` либо синхронный `POST /reroute` | capability мер из `objective_result.capabilities`; infeasible не скрывать |
| Альтернативы | `POST /api/regions/{id}/pareto {portfolio_mode:"objectives"}` | legacy-портфель не переименовывать |
| «До / После» | `GET /api/ops/plans/{id}/comparison`, `GET /api/recommendations?plan_id=` | `comparison_unavailable` — показать причину |
| `TransportLoadIcon` | `ComparisonGroup.before/after: TransportLoadItem[]` | Группа + средняя загрузка |
| Принять | `POST /hitl/quote {plan_id, recommendation_id}` → показать `quoted_plan` + hash → `POST /hitl/commit` | Либо `POST /api/recommendations/{id}/decision {decision:"accept"}` (внутри тот же LATCH) |
| Отклонить | `POST /api/recommendations/{id}/decision {decision:"reject", reason}` | Причина обязательна |
| Журнал | `GET /api/ops/audit` | Единый; legacy `hitl/journal` не дублировать |
| Логистика | `GET /api/regions/{id}/reference`, `/logistics` | Рейсы расчётные (`provenance=MODEL`) |
| Ретроспектива | `GET /api/regions/{id}/compare-2026`, `/compare-2026/timeline` | Раздельно: факт / status quo / с корректировками |

После любого решения (alert PATCH, decision, commit) перечитать snapshot, alerts, recommendations и audit.

---

## 4. TypeScript-контракт

Полные типы: [`ops_hq_v8.types.ts`](ops_hq_v8.types.ts) (генерируются из OpenAPI). Ключевые:

```ts
export interface TransportLoadItem {
  fleet_type: "RIVER_STANDARD" | "LIGHTERAGE_BARGE" | "WINTER_ROAD" | "AVIATION_AN26";
  display_profile: "dryCargo" | "tanker" | "pusherBarge" | "barge" | "truck" | "an26" | null;
  capacity_tons: number | null;      // вместимость одной единицы, т
  tons: number;                      // тоннаж группы
  voyages_count: number | null;      // число рейсов (null — нет раскладки)
  average_load_pct: number | null;   // tons / (voyages_count × capacity_tons) × 100
  load_fraction_limit: number | null;
  cost_mln_rub: number;
  departure_dates?: string[];
  arrival_dates?: string[];
  action_ids?: string[];
  per_voyage?: Array<Record<string, unknown>> | null; // отдельные силуэты — только если не null
  provenance?: string;
}

export interface SnapshotKpis {
  plan_completion_pct: number | null;
  cargo_at_risk_tons: number | null;
  critical_alerts_count: number | null;
  settlements_at_risk_count: number | null;
  expected_savings_mln_rub: number | null; // последний сохранённый план на дату vs его база
  fleet_availability_pct: number | null;   // сейчас всегда null (coverage=no_data)
  forecast_completion_pct: number | null;
  accepted_decisions_count: number | null;
}
```

Lifecycle алерта:

```ts
const NEXT: Record<AlertStatus, AlertStatus | null> = {
  detected: "reviewed", reviewed: "decision_made", decision_made: "resolved", resolved: null,
};
// decision_made: decision_ref (decision_id | commit_id | recommendation_id) ИЛИ reason
// resolved: reason + (evidence_ref (forecast/plan/job id) ИЛИ confirm_resolution: true)
```

Polling job:

```ts
async function runJob(body: JobRequest): Promise<JobDTO> {
  const r = await fetch("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw await r.json() as OpsError;            // 503 training_unavailable, 409 idempotency_conflict …
  let job = await r.json() as JobDTO;                     // 202 новый, 200 — повтор того же idempotency_key
  while (job.status === "queued" || job.status === "running") {
    await new Promise(res => setTimeout(res, job.poll_after_ms ?? 1000));
    job = await (await fetch(`/api/jobs/${job.job_id}`)).json();
  }
  return job;                                             // succeeded → job.result_ref; failed → job.error_code
}
```

---

## 5. Цели оптимизации, база бюджета, capabilities

Все цели решаются **лексикографически** поверх того же HiGHS LP (`solver/lp_engine.py::_solve_objective_stages`).
Первый уровень для всех целей — минимум недовоза категории 1 (жизнеобеспечение, 411-ФЗ). Вес категории 1 в
тоннажных метриках = 10, категории 2 = 1. Последний уровень — прежняя обобщённая стоимость (tie-break).

| `objective` | Уровни после «недовоз кат. 1» |
| :--- | :--- |
| `max_delivery` | взвешенный недовоз → взвешенные отложенные/опоздавшие тонны → обобщённая стоимость |
| `min_cost` | транспорт + штраф недовоза → ожидаемый риск, ₽ → обобщённая стоимость |
| `min_risk` | ожидаемый риск + штраф недовоза → транспорт → обобщённая стоимость |
| `balanced` | нормированная сумма трёх метрик (utopia/nadir из трёх якорных решений, веса 1:1:1) → обобщённая стоимость; нормировка в `objective_result.normalization` |
| `null` (legacy) | прежняя обобщённая стоимость, бит-в-бит |

**Бюджет** (`max_budget_increase_pct`): лимит транспортных затрат = база × (1 + pct/100).
База (`objective_result.budget.basis`): `saved_plan` — `baseline_plan_id` (тот же регион и дата, иначе
`409 baseline_incompatible`); иначе `computed_legacy_baseline` — тот же запрос без цели и лимита. В ответе:
`limit/actual_transport_cost_mln_rub`, `within_limit`, `binding`. Недопустимость не скрывается.

**Сравнение «До/После»**: база — `baseline_plan_id` запроса → база рекомендации → status quo на ту же дату и версию
данных (`comparison_basis=computed_status_quo`). Для самого status quo или другой даты — `comparison_unavailable`.
`DEFERRED` и `UNMET_DEMAND` — отдельные дельты, не считаются доставленными; `mass_balance_ok` проверяет баланс масс.

**Capabilities мер**: см. §1. `reallocate_vessel` = false — UI показывает меру недоступной, а не «выключенной».

---

## 6. Результаты проверок и блокеры

См. итоговый отчёт PR. Кратко (локально, PostgreSQL 18, OFFLINE_MODE=1):

- `tests/test_ops_sprint4.py` — все тесты нового слоя (объекты целей, бюджет, авиамост, pareto-режимы, job,
  идемпотентность, lifecycle, пагинация, no-leakage, 365-дневный timeline, LATCH accept/reject, рестарт, training
  capability/публикация/деградация, 503 без БД) — **pass**.
- Полный `pytest` и `verify_pitch_numbers --strict` (220/220) — см. отчёт; падения baseline (есть на `origin/main`
  до изменений): `test_default_reroute_is_bit_for_bit_identical_to_precomputed` (устаревший предрасчёт,
  `failed_trips 36 vs 35`), `test_e2e_extreme::test_edge_case_ui_stress_and_api_resilience`,
  `test_e2e_tactical_hud::test_hud_islands_and_collapsed_inspector[desktop]`, флейк
  `test_hitl_passport_ctrl_k_and_exports`.

Ограничения / блокеры:

1. Нет фактов поставок и доступности флота → `fact`, `fleet_availability_pct` = `null` с причиной.
2. Переобучение в demo выключено (`OPS_TRAINING_ENABLED=0`); при включении требуется `lightgbm` и ~8 мин CPU.
3. Переброска судов в LP не моделируется (capability=false).
4. Аутентификации оператора нет (demo).
5. Frontend не изменялся (по ТЗ). Addendum для frontend-агента — ниже, без изменений.

---

## Приложение. Addendum к frontend-промпту Sprint 4 (без изменений из ТЗ backend)

> Ветка backend в этой реализации — `artem-backend` (в тексте addendum упомянута `feat/ops-hq-backend-v8`).

> Этот блок предназначен для второго агента, работающего по `claude_sprint4_ops_hq_prompt.txt`. Backend-агент не реализует frontend. Добавь этот блок в конец frontend-промпта; он уточняет разделы 2–4 в части интеграции с API и имеет приоритет над прежними fallback-инструкциями.

**Sprint 4 frontend — интеграция с backend Sprint 4B.** Backend реализуется отдельным агентом в ветке `feat/ops-hq-backend-v8`. После появления backend-контрактов прочитай `docs/api/OPS_HQ_V8_HANDOFF.md`, `CONTRACT.md`, `docs/api/openapi.json` и используй фактические DTO. Сохрани все утверждённые визуальные и функциональные требования исходного промпта, особенно Monochrome/Inter/Lucide, Carvex, Ronas IT, 3D/2D, транспортные SVG и 7 обязательных вкладок.

- Frontend-агент изменяет только frontend и его UI-тесты; backend/solver/ml/data не трогать. Не выполнять минимальный backend-адаптер из старого раздела 4 параллельно с backend-агентом. Перед объединением веток проверь Git; не перезаписывай чужие изменения. Backend PR лучше объединить первым, затем подтянуть его в frontend-ветку и провести интеграционные тесты; альтернативно используй отдельную integration-ветку.
- `frontend/src/api/client.ts` расширить типами и функциями из handoff. Не создавать альтернативную математику солвера на клиенте. Пока backend не объединён, можно разрабатывать адаптеры и UI с честными loading/unavailable/empty состояниями; fixtures только в тестах/явном storybook, не в рабочем демо. Не считать frontend полностью готовым без реального backend.
- Карта/обзор: `/api/ops/timeline` на весь 2026 и `/api/ops/snapshot` на выбранную дату/регион/реку. `/geo` сохраняется. `forecast-scrubber` использовать как legacy/предрасчёт, не хардкодить период 01.06–15.10, брать coverage из API. Вне покрытия — серый/н/д. Даты и фильтры едины для двух окон; алерт на карте открывает тот же `alert_id` в штабе. Не пересчитывать solver при движении ползунка.
- Алерты: `/api/alerts` + detail + PATCH с `expected_version`, lifecycle и причинами. Backend — источник истины. Не дублировать алерты собственными ID из ForecastNode, не хранить их статусы только в `localStorage`. Accepted ≠ resolved.
- ML: `/forecast`, `/observations`, `/api/ml/models`, jobs `forecast_inference` и `model_training`. «Обновить прогноз» действительно запускает инференс; «Переобучить модель» — отдельный job, только при доступной capability. Polling `GET /api/jobs/{job_id}`, Border Beam для queued/running (по фактическому статусу), ошибка/результат/время. Прогресс nullable; не имитировать %. Показывать реальные квантили и источник, не строить p90 из воздуха.
- Оптимизация: `objective=max_delivery|min_cost|min_risk|balanced`, `max_budget_increase_pct`, разрешения мер, `as_of_date`, `early_warning_days=14`. Job `optimization` либо совместимый синхронный `/reroute`; альтернативы `/pareto` в новом режиме objectives, не переименовывать legacy портфель. Учитывать capability недоступных мер. Не скрывать infeasible. Не менять самостоятельно вместимость и лимиты. Результат привязан к immutable `plan_id`.
- «До / После»: `/api/ops/plans/{plan_id}/comparison` и `/api/recommendations`; данные для `TransportLoadIcon` брать из `fleet_type`, `display_profile`, `capacity_tons`, `tons`, `voyages_count`, `average_load_pct`. Используй согласованные 6 SVG из спеки, не рендери множество индивидуальных машин из одного числа рейсов: группа + средняя загрузка, а отдельные силуэты только при доступной раскладке. Не показывать fake baseline; при `comparison_unavailable` объяснить причину. `DEFERRED` и `UNMET_DEMAND` отдельно, не считать доставленными.
- Принять через `/hitl/quote` и `/hitl/commit` (показать именно quoted_plan/hash, сохранить red gate), отклонить с причиной через `/api/recommendations/{id}/decision`. После операции обновить snapshot/alerts/recommendations/audit. `/api/ops/audit` — единый журнал; legacy HITL не дублировать. `localStorage` оставить только для настроек интерфейса (например свернутое меню), а не как постоянное хранилище алертов, решений или истории задач.
- Логистика: `/api/regions/{id}/reference` и `/logistics`. Никаких хардкодов вместимости/GPS/складов. Расчётные рейсы и факты подписать явно. Ретроспектива: `/compare-2026` и доступный timeline; разделить факт/status quo/с корректировками.
- Обязательная финальная проверка исходного frontend-промпта выполняется на объединённых ветках с реально работающим backend. Не открывай PR с заявлением о полной функциональности, если P0 backend недоступен. Перечисли все ограничения, не выдавая fallback за реализованную функцию.
