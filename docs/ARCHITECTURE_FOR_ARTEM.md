# Архитектура «Северный завоз AI» — Чемпионский бриф для Артёма (`ml/`, `data/`, `solver/`, `tests/`)

> **Команда #3 «АйТам»** · Авиахакатон 2026 («ИИ-Вызов») · Кейс «Северный завоз» (ГК Т1 / «Иннотех»)  
> **Твоя зона владения (ML + Solver Lead):** `ml/` + `data/` + `solver/` + `tests/` (**35 из 100 баллов** жюри: 15 б. Прогноз + 20 б. Оптимизация + защита ядра на Q&A)

---

## 1. Вся система и твоя роль за 60 секунд

Мы строим **standalone-модуль поддержки принятия решений (Shadow Mode Sidecar)** — работает рядом с контуром планирования **без модификации ФГИС «Северный завоз» / «Гостех»**, обмениваясь открытыми JSON/CSV-контрактами.

- **Заказчики:** **ПАО «ЛОРП»** (Якутия: р. Яна и р. Индигирка, 88 судов аркт. группы, простой `350 000 ₽/судо-сутки`) и **АО «ЕРП»** (Эвенкия: р. Нижняя Тунгуска, 18 судов, простой `250 000 ₽/судо-сутки`).
- **Конечный пользователь:** **главный диспетчер флота**.
- **Главные KPI:** судо-сутки простоя на перекатах, коэффициент полезной загрузки флота, предотвращённые затраты на аварийный авиамост (в **19×–29× дороже** реки) и выполнение **411-ФЗ** (приоритет Cat 1 — ТЭР, продукты, медикаменты — над Cat 2).
- **Универсальность:** один код без регионального хардкода обслуживает **оба региона** из `data/regions_2026.json`.

### Что уже есть в `main` (стартовая база, которую ты можешь смело переписать/побить)
- **Чистые данные (влито `PR #17`):** 3 полных дневных CSV Open-Meteo за `2015-01-01`..`2026-10-15` (**4 306 дней**, `0 NaN`, уже привязаны к главному руслу GloFAS):
  - `data/raw_cache/yana_nizhneyansk_2015_2026.csv` (`river_discharge` max **11 884 м³/с** + темп., осадки, ветер)
  - `data/raw_cache/indigirka_belaya_gora_2015_2026.csv` (`river_discharge` max **17 823 м³/с**)
  - `data/raw_cache/evenkia_tura_2015_2026.csv` (`river_discharge` max **12 882 м³/с**)
- **ML Benchmark (влито `PR #18`):** `ml/train_forecast.py` (`HistGradientBoosting` + CQR `p10/p50/p90`, 28 lag-фич, Rolling-Origin 2020–2024, `test 2026`: **ROC-AUC `0.8525`**, Coverage `91%`, MAE `27.7 см`) → `data/ml_forecast_2026.json` + `ml/artifacts/metrics_report.json`.
  - *Ты абсолютно прав, сомневаясь в голом градиентном бустинге:* деревья плохо экстраполируют экстремальные паводки и аномальные обмеления 2026 года. Рассматривай `PR #18` просто как **нижнюю планку (benchmark)**, которую стоит побить гибридной физико-статистической / Time-Series моделью!
- **Solver Baseline (`solver/optimizer.py`):** детерминированная эвристика, завязанная на `ml/forecast_model.py`, с 3 counterfactuals и 6 инвариантами CI (`10/10 pytest PASS`).

### Общая архитектура (End-to-End Pipeline — выделена твоя зона 35 б.)

![End-to-End Архитектура Северный завоз AI](assets/artem_architecture_pipeline.svg)

---

## 2. Предметная область, физика осадки и тарифы

![Физика осадки 2026 и тарифная лестница](assets/artem_physics_draft_tariffs.svg)

| Параметр | Якутия 2026 (`yakutia_2026`) | Эвенкия 2026 (`evenkia_2026`) |
| :--- | :--- | :--- |
| **Реки / перевозчик** | Яна, Индигирка · **ПАО «ЛОРП»** (88 судов) | Нижняя Тунгуска · **АО «ЕРП»** (18 судов) |
| **План / факт реки 2026** | `199 000 т` / `143 000 т` (**71.9%**, ТЭР Индигирки 61.3%) | `14 500 т` / `11 200 т` (**77.2%**) |
| **Кризис 2026 (`FACT_2026`)** | Шторм 28–29.08 (42 м/с) замыл бар Яны; перекаты Диринг-Аян и Сыпной Яр | Мелководье с конца июля; **57 авиарейсов / 225 т** (`~142.5 млн ₽`), цены +343% |
| **Статус гидропостов** | `LIVE_ALLRIVERS` | `ARCHIVED` (все 9 постов в архиве с мая 2024 → Open-Meteo + ДЗЗ) |
| **«Мёртвый зазор»** | **110–125 сут** (`03.10 → 20.01`) | **145–150 сут** (конец июля → зимник `25.12`) |
| **Тарифы (`₽/т`)** | Река `18k` · Лихт. `27.5k` · Зимник `45k` · Авиа **`340k` (18.9×)** | Река `22k` · Лихт. `34k` · Зимник `52k` · Авиа **`633k` (28.8×)** |

> **Правило честности (Slide 10):** каждое число в системе имеет тег `provenance`: `FACT_2026` (подтверждённые факты), `MODEL` (выход твоей модели/солвера) или `ASSUMPTION` (явное допущение).

---

## 3. Чемпионская архитектура ядра (из аудита 66 репо `docs/GOATWHISTLE_66_DEEP_AUDIT.md`)

Ниже — целевая архитектура, которая бьёт и голый бустинг, и простую эвристику. Все паттерны проверены в `docs/GOATWHISTLE_66_DEEP_AUDIT.md` (архив 66 репо), работают **100% офлайн на CPU без GPU и внешних API**.

![Чемпионская архитектура ML + Solver и план апгрейда](assets/artem_solver_cascade.svg)

### Слой A — Гибридный прогноз + Data Health (`ml/`, 15 б.)

1. **Физика + остатки вместо голого бустинга** *(доноры: `kaifarikman/data-analysis-labs:lab2`, `GoatWhistle/innoglobal`)*:
   - **Базовый тренд (физика):** гидрологическая рейтинг-кривая $H(t) = a \cdot Q(t)^b + c$ (калибруется строго на train `2015–2024`) + сезонная декомпозиция (STL / Фурье-гармоники дня года) + сгонно-нагонная поправка от ветра `wind_max_7` на баре Яны.
   - **ML на остатках:** `Ridge` / `CatBoost` / `HistGradientBoosting` / лёгкий Time-Series ансамбль предсказывает **отклонение от физической кривой** — это радикально улучшает экстраполяцию экстремальных паводков и обмелений 2026 года и легко защищается перед экспертами.
   - **Строгая валидация без утечки:** 5 expanding-window фолдов (`2020..2024`), `val 2025`, `test 2026` (все лаги и rolling строго в прошлое!).
2. **Односторонняя нижняя конформная граница (`p05` = 95% / `p02` = 98% вместо симметричного `p10–p90`) + сгон на баре**
   - **Асимметрия риска (поправка Артёма):** избыток воды безопасен, дефицит сажает судно на мель — поэтому для гейта осадки калибруем **одностороннюю нижнюю границу `p05` (95%) / `p02` (98%)**, а `p50` оставляем для ожидаемого плана.
   - **Суточный шаг vs сгон на баре (поправка Артёма):** на внутренних перекатах (Тура, Сыпной Яр, Диринг-Аян) приливов нет и суточный сток GloFAS корректен; на морском баре Яны (Нижнеянск) добавляем **суточный максимум и направление ветра** (ветровой сгон 50–150 см) + жёсткий **запас под килём (УКЦ 15–30 см)**.
   - Базовый Split-Conformal / ACI (`p10 / p50 / p90`) *(доноры: `GoatWhistle/innoglobal:ml/src/pipetwin/{train,predict}.py`, `GoatWhistle/neftecode:infrastructure/ml/forecast.py`)*:
   - Непараметрическая калибровка конформных полуширин на `val_2025` с физическим клиппингом (`depth >= 60 см` и монотонность `p10 <= p50 <= p90`).
   - Метрики в `ml/artifacts/metrics_report.json`: MAE, RMSE, NSE, Pinball loss, эмпирическое покрытие `p10–p90`, ROC-AUC, Brier Score, ECE (`GoatWhistle/lct-fsp:backend/validation/metrics.py`).
3. **Data-Quality Health Score + детектор залипания + CUSUM** *(доноры: `GoatWhistle/did:backend/src/domain/{sensor_health,change_detection}.py`, `GoatWhistle/scrapeverse`, `GoatWhistle/ostrovok:domain/services/{confidence,conflict_resolver}.py`)*:
   - `SensorHealthMonitor` + `isFlatlined` автоматически помечают архивные 9 гидропостов Эвенкии (`DROPOUT / ARCHIVED`) и переключают узел по иерархии доверия `LIVE_HYDROPOST > SENTINEL_DZZ > OPEN_METEO > ARCHIVED`, отдавая `data_health_score` (0–100%).
   - Двусторонний **CUSUM** на `river_discharge` даёт ранний сигнал начала обмеления за 10–21 день до пробития осадки.

### Слой B — Сертифицируемый оптимизатор TEN/MILP + MandateGuard (`solver/`, 20 б.)

1. **Time-Expanded Network (TEN) / MILP (`scipy.optimize.milp` / HiGHS):**
   - Граф `порт → перекат → узел × временные слоты (декады июня–октября + зимник)`.
   - Переменные $x_{i,m,t}$ — тоннаж (или рейсы) в узел $i$, типом транспорта $m$, в слоте $t$.
   - Целевая функция: минимизация `фрахт + простой судов (demurrage_rate) + M · недовоз_Cat1` ($M \gg \text{авиа}$).
   - **Жёсткие ограничения:**
     1. Баланс спроса Cat 1 и Cat 2 по 411-ФЗ.
     2. **Физика осадки:** $x_{i,m,t} = 0$, если $h_{i,t} < d_m$.
     3. **Реальный недогруз TPC:** для «Сибирского» (3 505 т DWT, TPC ≈ `16.5 т/см`) спад глубины `290 → 220 см` срезает загрузку на `~1 150 т` (~33%).
     4. **Лимит флота:** суммарные судо-сутки не превышают `88` судов (ЛОРП) / `18` судов (ЕРП); включается 5-я мера `REALLOCATE_VESSEL` (переброска судна с глубокого плеча).
     5. **Робастная связка с `p10/p50/p90`:** `baseline` оптимизируется под `p10/p50`, `optimistic` — под `p50/p90` (честный расчёт **Value of Early Warning**).
     6. **Fallback:** если MILP вдруг `infeasible` → безопасный fallback на детерминированное ядро + явный статус отказа.
2. **Fail-Closed `MandateGuard` / `Gate` (`Decimal`) + `rejected_measures[]`** *(доноры: `GoatWhistle/harness:mandate/mcp-guard/src/mandate_guard/checks.py`, `GoatWhistle/neftecode:application/services/refusal.py`, `GoatWhistle/tender:backend/app/domain/rules.py`)*:
   - Проверяет каждый план до выдачи на `Decimal`: осадка, 411-ФЗ, баланс масс, лимит бюджета/флота.
   - Возвращает явный `status` (`FEASIBLE / INFEASIBLE_REFUSAL`) и список `rejected_measures[]` / `breaches[]` — жюри видит доказательный журнал, почему конкретное судно не пустили на перекат.
3. **Точный баланс `allocate_units` (`Decimal`) + `RobustnessCheck` (±20%)** *(доноры: `kaifarikman/Postupashki:attribution.py`, `GoatWhistle/neftecode:application/services/robustness.py`)*:
   - Метод наибольших остатков на `Decimal` убирает дрейф float-округлений (`delivered_tons == total_planned_tons`).
   - Встроенный стресс-тест устойчивости плана к ±20% тарифов, сдвигу зимника и дополнительному обмелению (`robust / fragile`).

### 3 бага в текущем baseline `solver/optimizer.py` (обязательно закрыть!)
1. **Осадка `ACCELERATE_RIVER`:** на `evenkia_ilimpiya_north` (`normal_depth = 195 < 210 см`) сейчас ошибочно назначается `ACCELERATE_RIVER` с `required_draft_cm = 210`. Проверять строго `normal_depth >= river_std["draft_loaded_cm"]`.
2. **Нулевая лихтеровка и нулевые контрфакты Якутии при `water_drop = 0`:** сейчас весь `delivered_fact_tons` (107k / 36k) целиком отдаётся в Cat 1, обнуляя `c1_sf`, а `LIGHTERAGE_BARGE.draft_loaded_cm = 215 см` (Якутия) сразу блокирует лихтеровку при любом `water_drop > 0`. Нужно пропорциональное распределение факта Cat 1/Cat 2 (ТЭР Индигирки 61.3%!) и реальная осадка мелкосидящих лихтеров (`180 см` Якутия / `110 см` Эвенкия).
3. **Эвенкия 57 vs 65 авиарейсов:** `ceil(225 / 3.5) = 65` конфликтует с фактом `57` рейсов в `regions_2026.json` → брать `fact_emergency_aviation_flights: 57` напрямую из конфига.

---

## 4. Замороженный контракт API (`solver/models.py` → `backend/main.py`)

Все 8+ эндпоинтов `backend/main.py` и новый React 19 UI Сёмы (`frontend/static_app/`) опираются на схемы `solver/models.py`. **Правило совместимости:** существующие поля не переименовывать и не удалять; новые поля (`status`, `rejected_measures`, `robustness`, `data_health_score`, `depth_p10_cm/p50/p90`) добавлять **только с default-значениями**.

| Эндпоинт `backend/main.py` | Что вызывает из твоей зоны |
| :--- | :--- |
| `GET /api/regions/{id}/forecast?water_drop_cm=0` | `ml/forecast_model.py :: build_region_forecast()` |
| `POST /api/regions/{id}/reroute` | `build_region_forecast()` → `solver/optimizer.py :: solve_reroute()` |
| `POST /api/regions/{id}/counterfactuals` | `solve_reroute()` по 4 стресс-конфигурациям |
| `GET /api/regions/{id}/compare-2026` | `solver/optimizer.py :: compare_2026_retrospective()` |
| `GET /api/regions/{id}/export-contract` и `/export-csv` | `build_region_forecast()` → `solve_reroute()` |

---

## 5. Тесты и CI-сторожа (`tests/`)

Сейчас CI прогоняет 10 тестов (`tests/test_solver.py` + 6 инвариантов в `tests/test_invariants.py`):
1. `test_invariant_determinism` — побитовая воспроизводимость.
2. `test_invariant_mass_conservation_and_411fz_cat1` — баланс масс и `cat1_completion_pct >= 99%`.
3. `test_invariant_never_assigns_lighterage_below_draft` — даже при `water_drop_cm = 120` ноль лихтеровки ниже осадки.
4. `test_invariant_forecast_to_solver_coupling_and_counterfactuals` — `forecast_coupled == True`, ≥ 3 counterfactuals, `demurrage_saving > 0`.
5. `test_invariant_optimistic_dominates_baseline` — `optimistic` не хуже `baseline`.
6. `test_invariant_csv_bom_and_geojson_endpoints` — валидный UTF-8 BOM CSV и GeoJSON.

**Добавить в `tests/`:**
- **Монотонность:** рост `water_drop_cm` не удешевляет план; рост `early_warning_days` не ухудшает план.
- **Стресс-тест:** `water_drop_cm = 120`, `allow_lighterage = False`, `allow_winter_road = False` → солвер не падает, `MandateGuard` фиксирует отказ/авиацию.
- **Скорость:** `solve_reroute()` + counterfactuals `< 250 мс` на регион.
- **AST-сторож `tests/test_architecture.py`** *(паттерн `GoatWhistle/aios` / `tender`)*: запрещает хардкод `yakutia_2026` / `evenkia_2026` внутри `ml/` и `solver/`.

---

## 6. Быстрый старт и план в 2 волны

```bash
# 1. Подтянуть свежий main (с 3 CSV и benchmark PR #18)
git checkout main && git pull origin main
git checkout -b feat/artem-ml-solver-v3

# 2. Убедиться, что база зелёная
pytest -q --tb=short
python scripts/acceptance_gate.py
```

- **Волна 1 (60–90 мин):**
  1. Починить 3 бага baseline в `solver/optimizer.py` + `data/regions_2026.json` (`ACCELERATE_RIVER`, лихтеровка `180/110 см` + пропорция Cat1/Cat2, `57` рейсов Эвенкии).
  2. Собрать **TEN / MILP (`scipy.optimize.milp`) + `MandateGuard` (`Decimal`) + `rejected_measures[]` + `RobustnessCheck`**.
- **Волна 2 (60–90 мин):**
  3. Заменить/побить `HistGradientBoosting` в `ml/train_forecast.py` **гибридом «физика $Q \to H$ + остатки + Split-Conformal `p10/p50/p90`»** + добавить **`SensorHealthMonitor` + `CUSUM`** в `ml/data_health.py`.
  4. Обновить `data/ml_forecast_2026.json`, `ml/artifacts/metrics_report.json` и `tests/test_invariants.py` + `tests/test_architecture.py` → PR в `main`.
