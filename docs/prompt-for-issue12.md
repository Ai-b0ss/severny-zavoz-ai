# Задание для агента: закрыть issue 12 и довести `feat/artem-ml-v3` до мёржа в `main`

> Это самодостаточное техническое задание. Читай его целиком до начала работы. Все пути — от корня репозитория
> `severny-zavoz-ai`. Номера строк указаны на коммит `62e5eaa` и могут сдвигаться — ищи по имени функции.
> Язык проекта, комментариев, коммитов и документации — **русский**.

---

## 0. Контекст в двух абзацах

Проект — система поддержки решений «Северный завоз»: ML-прогноз глубин на лимитирующих перекатах рек (Яна,
Индигирка в Якутии; Нижняя Тунгуска в Эвенкии) + LP-оптимизатор (HiGHS через SciPy), который решает, чем и когда
везти груз (речной флот, недогруз, лихтеровка/паузки, зимник, авиа), и ретроспектива сезона 2026: «что было бы,
если бы диспетчер пользовался прогнозом» против «статус-кво» (тот же движок, но глубина «как сегодня»).

Issue: https://github.com/Ai-b0ss/severny-zavoz-ai/issues/12 —
«[CP1–CP2] Связка моделей ml/forecast_model.py → solver/optimizer.py + обученная ML-модель (ответ Елизаветы #3)».
Владелец Артём. Ревьюер (владелец репозитория) поставил «Request Changes» с 4 блокерами. **Условие мёржа:
`python scripts/acceptance_gate.py --with-e2e` → `15/15 PASS`**, затем PR в `main`.

### Карта кода
| Путь | Что это |
|---|---|
| `ml/forecast_model.py` | Сервинг прогноза ML v3: `build_region_forecast(region, water_drop_cm, as_of_date)` → контракт с `nodes[].route[].{anchor, rating, days[14], decades[5], season_curve}` |
| `ml/bundle.py` | Функции поверх бандла: `cdf_below`, `calibrated_quantiles`, `apply_persistence_band`, `apply_depth_calibration`, `predict_below_probability_from_quantiles`, `rating_for_date`, `predict_freeze_up_for_river` |
| `ml/rating.py` | Кривые H~Q^b по участкам (`fit_route_ratings`), полосы persistence для b=0, `check_segment_normals_consistent` |
| `ml/train.py` | Полное обучение бандла (долго, ~8–10 мин на `--fast`, дольше с Optuna) |
| `ml/config.py` | Константы (`DEPTH_ANCHOR_MAX_AGE_DAYS=3`, `ANCHOR_CARRY_MAX_AGE_DAYS=45`, `POINTS_DIR`, `BULLETIN_DIR`, …) |
| `ml/rebase_segment_normals.py` | Точечный пересчёт бандла под `normal_depth_cm` участков без переобучения |
| `ml/artifacts/` | `forecast_bundle_v3.joblib` (бандл), `manifest.json` (SHA-256 входных CSV, размер бандла), `metrics_report.json`, `rating_curves.json` |
| `solver/lp_engine.py` | LP: `optimize(region, forecast, decision, …)`, двойственные (`duals`) |
| `solver/optimizer.py` | `solve_reroute`, `_compute_plan_core`, `_ensure_route_forecast`, `_apply_calm_to_route_forecast`, `compare_2026_retrospective` |
| `solver/rolling.py` | Ежедневная симуляция сезона: `_actual_depth` (фактическая глубина прохода), `_status_quo_run`, `get_already_delivered` |
| `solver/explain.py` | Слой объяснений: теневые цены, «цена 1 см», устойчивость ±20 %, контрфактуалы |
| `backend/main.py` | FastAPI: `/api/forecast`, `/api/reroute`, `/api/plan/{region_id}`, `/api/compare-2026`, кэш `_COMPUTE_CACHE` |
| `backend/stress_test.py` | `/api/stress-test` («Сломай наш план») |
| `data/regions_2026.json` | Регионы, узлы, маршруты (участки с `segment_id`, `point_id`, `bulletin_section`, `normal_depth_cm`), флот, тарифы, факты 2026 |
| `data/raw_cache/points/*.csv` | Ряды расхода GloFAS и метео по точкам 1996–2026 — **входные данные рантайма** |
| `data/raw_cache/lena_bulletins/depths_2026.csv` | Бюллетени глубин РЕЧ-22 за 2026 (только Якутия; по Нижней Тунгуске бюллетеней нет) |
| `data/precomputed_2026.json`, `data/forecast_scrubber_2026.json` | Предрасчёт для офлайн-демо; генерируется `scripts/precompute.py` |
| `scripts/acceptance_gate.py` | Приёмочный гейт (15 проверок) |
| `frontend/src` → `frontend/static_app` | React 19 + Vite SPA, собранная статика отдаётся бэкендом |
| `docs/review/` | Ревью ML-сервинга и солвера: `REVIEW_ML_SOLVER_2026-12-05.md` (сводка + статус), `R2_ml_serving.md`, `R4_rolling_explain_api.md` (подробности с цифрами) |
| `tests/` | pytest; регрессии на исправления ревью — `tests/test_review_fixes.py` |

---

## 1. Подготовка окружения

```bash
cd severny-zavoz-ai
git fetch --all
git checkout feat/artem-ml-v3
git pull --ff-only
git log --oneline -3            # верх должен быть 62e5eaa или новее
ls .venv/bin/python || python3.11 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python --version      # 3.11.x; scikit-learn 1.7.2, numpy 2.4.x, scipy 1.17.x
```

Базовая проверка, что всё зелёное **до** твоих изменений (запомни вывод):
```bash
.venv/bin/python -m pytest -q                       # ожидается 140 passed, 3 skipped (E2E скипаются)
.venv/bin/python scripts/acceptance_gate.py         # ожидается 14/14 PASS
.venv/bin/python scripts/acceptance_gate.py --with-e2e   # ожидается 14/15, падает только Playwright E2E
```

Скрипты, импортирующие пакеты проекта (`ml`, `solver`, `backend`), запускай из корня с `PYTHONPATH=.`
или как модуль (`.venv/bin/python -m ml.rebase_segment_normals`).

---

## 2. Текущее состояние (на `62e5eaa`)

### 2.1. Блокеры issue 12
| # | Блокер | Статус |
|---|---|---|
| 1 | Экономика `compare_2026`: Якутия −1,58 млрд ₽, 14 и 21 сут одинаковые; нужна «честная положительная экономика по обоим кошелькам (К1 перевозчик + К2 бюджет)» | **частично** — см. §2.2 |
| 2 | Бандл требует `catboost` | **закрыт**: бандл только на scikit-learn; проверено загрузкой с заблокированными `catboost/lightgbm/xgboost` |
| 3 | Гигиена: удалить `.plans/…`, `artem/…`; не возвращать 8 удалённых доков; по возможности не трекать `data/raw_cache/` | **в основном закрыт**; `data/raw_cache/` оставлен намеренно (§3.5) |
| 4 | Подтянуть `origin/main` | **закрыт на момент `62e5eaa`**; перед PR повторить (§3.7) |
| — | Гейт `--with-e2e` 15/15 | **14/15**: Playwright не установлен (§3.1) |

### 2.2. Экономика ретроспективы против статус-кво (`data/precomputed_2026.json` → `<region>.compare_2026`)
| Регион | Прогон | Стоимость, млн ₽ | Экономия (К1 / К2) | Река + лихтер, т | Зимник, т | Авиа, рейсов | Срывов | Простой, судо-сут |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Якутия | статус-кво | 4 871,90 | — | 156 266 + 11 402 | 31 333 | 0 | 44 | 271,6 |
| Якутия | 14 сут | 4 843,87 | **+28,03** (+15,28 / +12,76) | 157 490 + 13 354 | 28 157 | 0 | 35 | 209,8 |
| Якутия | 21 сут | 4 882,69 | **−10,78** (+15,50 / −26,28) | 156 250 + 14 887 | 27 864 | 0 | 34 | 208,9 |
| Эвенкия | статус-кво | 573,76 | — | 21 971 + 729 | 0 | 0 | 6 | 105,0 |
| Эвенкия | 14 сут | 577,84 | **−4,08** (0 / −4,08) | 21 304 + 1 375 | 21 | 0 | 6 | 105,0 |
| Эвенкия | 21 сут | 679,72 | **−105,96** (0 / −105,96) | 19 200 + 1 511 | 1 875 | 29 | 6 | 105,0 |

Ключевые поля: `compare_2026.deltas.{baseline,optimistic}_cost_saving_mln_rub`,
`carrier_k1_saving_*`, `budget_k2_saving_*`, `compare_2026.status_quo_2026`, `compare_2026.scenario_runs.{baseline,optimistic}`.
«Baseline» = упреждение 14 сут, «optimistic» = 21 сут. Дата переключения на прогноз: Якутия 14.08 / 07.08,
Эвенкия 17.07 / 10.07.

**Почему всё ещё минус.** Ближний `p05` прогноза глубины не откалиброван: на бюллетенях авг–сен 2026 факт ниже
`p05` в **32 %** случаев (норма 5 %), на баре Яны — 40 %. Но при этом в среднем `p05` **ниже** факта на десятки
сантиметров в других местах, поэтому план «перестраховывается»: недогруз, лихтеровка, зимник, в Эвенкии при
21 сут — авиа. 21 сут хуже 14 сут потому, что решение принимается раньше по более дальнему и шире разбросанному
прогнозу. Это не ошибка учёта (ревью R4 это проверило), а качество прогноза.

### 2.3. Что уже исправлено в `62e5eaa` (не переделывать, только не сломать)
Подробности и статус — `docs/review/REVIEW_ML_SOLVER_2026-12-05.md`, раздел 0. Кратко:
- **Якорь прогноза** (`ml/forecast_model.py`, `build_region_forecast`, блок «Якорь (R2 #1)»): последний факт
  бюллетеня того же года не старше `ANCHOR_CARRY_MAX_AGE_DAYS=45` сут переносится на дату выпуска с поправкой
  `fact · (Q(t)/Q(t−k))^b`; без факта — синтетика по откалиброванной кривой, иначе prior
  `h_ref·(Q/Q_ow)^0.4 · synth_bias`, где `synth_bias` — причинная поправка по фактам региона за 30 сут
  (`_synthetic_bias_ratio`). В ответе `anchor.method ∈ {bulletin, bulletin_carried, synthetic_rating,
  synthetic_rating_bias_corrected}`, `anchor.age_days`.
- **Одна опорная глубина на участок**: `data/regions_2026.json` (Яна 295 см, `evenkia_bolshoy_porog` и
  `evenkia_tura_reach` 240 см во всех узлах), `ml/rating.py::check_segment_normals_consistent`, бандл пересчитан
  `ml/rebase_segment_normals.py`.
- `ml/bundle.py::cdf_below` — для совпадающих квантилей берётся наибольший τ.
- Сезонный слой сшит с последней декадой (`SEASON_STITCH_DAYS=30`).
- `solver/optimizer.py::_apply_calm_to_route_forecast` — идемпотентна (`calm_applied`).
- `solver/explain.py` — «цена 1 см» на том же участке во всех узлах, знак не обрезается; ±20 % не переоценивает
  прошлые рейсы (`_already_cost_fleet` в `solver/rolling.py::get_already_delivered`); единицы теневой цены флота;
  скрыта строка «+1 т кат. 1 = 0 ₽».
- `backend/main.py` — `/api/plan` через `_cached_reroute_plan` (прогноз на дату решения); ключ кэша
  `_region_input_key(region)`.
- `tests/test_killer_features.py` — чувствительность к ледоставу требуется только если в номинальном плане есть авиа.

---

## 3. Что нужно сделать

Порядок важен: 3.1 → 3.2 → 3.3 → 3.4 → 3.5 → 3.6 → 3.7. После каждого логического шага — тесты и отдельный коммит
(см. §5). Если шаг меняет прогноз, солвер или данные — `scripts/precompute.py` и сверка экономики (§4.3).

### 3.1. Гейт 15/15: включить браузерные E2E (обязательно, блокирует мёрж)

1. Установить Playwright в `.venv` (скачивает Chromium ~150 МБ — это ожидаемо):
   ```bash
   .venv/bin/pip install "playwright>=1.47,<2"
   .venv/bin/python -m playwright install chromium
   ```
2. Создать `backend/requirements-dev.txt`:
   ```
   -r requirements.txt
   playwright>=1.47,<2
   ```
   Не добавлять playwright в `backend/requirements.txt` — это рантайм для стенда жюри.
3. В `README.md` в раздел про запуск тестов добавить две команды из п. 1 и упоминание `requirements-dev.txt`.
4. Прогнать сами E2E, посмотреть причины падений:
   ```bash
   .venv/bin/python -m pytest tests/test_e2e_browser.py tests/test_e2e_extreme.py tests/test_e2e_killer_features.py -rs -x
   ```
   Тесты поднимают бэкенд и открывают `frontend/static_app`. Если падают из-за UI:
   - чинить в `frontend/src` (TypeScript), затем пересобрать статику:
     `cd frontend && npm ci && npm run build` (проверь в `frontend/package.json`, куда кладёт сборка; гейт ждёт
     `frontend/static_app` без внешних CDN-ссылок);
   - тип контракта прогноза в UI — `frontend/src/api/client.ts` (поле `anchor` сейчас
     `{date, depth_cm, source}`; добавь опциональные `method?: string; age_days?: number | null`);
   - в `frontend/src/components/ForecastV3Details.tsx` подпись якоря можно дополнить давностью
     («перенесён, k сут») — по желанию.
5. **Готово, когда**: `.venv/bin/python scripts/acceptance_gate.py --with-e2e` → `[ACCEPTANCE] 15/15 PASS`.

### 3.2. Фактическая глубина в ретроспективе (быстрое и важное исправление)

**Проблема.** `solver/rolling.py::_actual_depth` (стр. ~80) — «правда», по которой проверяется каждый проход в
симуляции и статус-кво, и плана. Если последний бюллетень старше `max_bulletin_age_days` (3 сут), берётся
синтетика `normal_depth_cm · (Q/Q_ow)^0.4` — та же самая синтетика, что в якоре прогноза была завышена на
100–200 см на барах (медиана синтетика/факт 1,2–1,5). Значит, в дни без свежего бюллетеня симуляция считает
проход возможным там, где реально мелко. Это одинаково смещает обе стороны сравнения, но искажает и срывы, и
простой, и экономику.

**Что сделать.**
1. В `_actual_depth` при отсутствии бюллетеня ≤ 3 сут искать последний бюллетень того же года не старше
   `ANCHOR_CARRY_MAX_AGE_DAYS` (импорт из `ml.config`) и переносить: `fact · (Q(passage)/Q(fact_date))^b`,
   где `b` — `RATING_EXPONENT` (0,4, уже есть в модуле) для участков с `b>0`. Для баров (участки, где выбранная
   кривая в бандле имеет `b=0`: `yana_bar_cut`, проверь `bundle["ratings"][seg]["b"]` после 01.08) — переносить без
   поправки. Расход — из `_point_discharge(point_id)` (уже есть в модуле).
2. Вернуть provenance `"FACT_2026_CARRIED"` для перенесённого значения. **Проверь**, где используется второй
   элемент кортежа (`grep -n "_actual_depth\|actual_depth_source\|FACT_2026" solver/rolling.py`), и поддержи новое
   значение везде (счётчики источников в `compare_2026.actual_depth_source`).
3. Синтетику без факта поправить так же, как в прогнозе: множитель смещения по фактам региона за 30 сут **на дату
   прохода** (можно переиспользовать логику `ml/forecast_model.py::_synthetic_bias_ratio`; вынеси общий хелпер в
   `ml/` и импортируй в обоих местах, не копируй). Это «правда» симуляции, поэтому брать факты ≤ дате прохода — ок.
4. Сохранить поведение, когда в один день несколько записей по секции: сейчас берётся минимум (см. условие с
   `min(depth, latest[1])`) — не ломать.
5. `lru_cache` на `_bulletin_depths` (стр. ~35) не инвалидируется при изменении CSV. Сделай ключ по сигнатуре
   файла (mtime_ns, size), как `ml/forecast_model.py::_file_sig` + `_load_bulletin_depths_cached`.
6. Тест в `tests/test_review_fixes.py`: на дату внутри 36-суточного разрыва секции «Усть-Куйга – Северный»
   (найди разрыв: в `depths_2026.csv` по секции `Яна / Усть-Куйга – Северный` есть пропуск 36 сут) `_actual_depth`
   возвращает `FACT_2026_CARRIED`, а не `ASSUMPTION_GLOFAS`.
7. `scripts/precompute.py`, сверка экономики (§4.3). Ожидаемо изменятся срывы/простой у **обеих** сторон.
   Запиши новые числа.

Эмпирика (проверено на бюллетенях 2026, участки с b>0): ошибка переноса факта без поправки / с поправкой на расход:
k=3 сут 28,4 / 24,6 см; k=7 — 43,6 / 34,2; k=14 — 60,1 / 41,8; k=30 — 81,3 / 58,9. Синтетика без факта — смещение
+41 см, MAE 70 см; с поправкой смещения (сжатие 0,5) — +6 / 55 см.

### 3.3. Блокер 1: калибровка ближнего `p05` (главная содержательная работа)

**Цель.** Покрытие нижних квантилей близко к номиналу (`p05`: доля фактов ниже ≈ 5 %, допустимо 3–10 %) на
бюллетенях авг–сен 2026, **без роста доли опасных пропусков** (факт ниже осадки, а прогноз `p05` выше осадки).
Только после этого экономика имеет шанс стать положительной честно.

**Как сейчас устроено.**
- Квантили расхода: модели `histgbr` по рекам → конформная поправка по реке и горизонту
  (`ml/train.py::_conformal` стр. ~297: остатки OOF 2012–2025 по `rivers × horizons`, квантиль `method="higher"`) →
  `ml/bundle.py::calibrated_quantiles`.
- Глубина = якорь · `exp(b · log(Q(t+h)/Q(t)))`; для b=0 — полоса persistence (`ml/rating.py`, `ml/bundle.py::apply_persistence_band`).
- Поправка глубины `apply_depth_calibration` **выключена** (`bundle["depth_calibration_enabled"]=False`,
  `metadata.depth_calibration = "disabled: failed independent Aug-Sep 2026 validation (T05b)"`).
- Метрики на бюллетенях считает `ml/train.py::_bulletin_records` (стр. ~436) и `_bulletin_test` (стр. ~597) —
  **внимание:** `_bulletin_records` берёт только дни, где якорь — бюллетень не старше 3 сут
  (`DEPTH_ANCHOR_MAX_AGE_DAYS`). После исправления якоря в сервинге это расходится с продом.

**Шаги.**
1. **Инструмент оценки, совпадающий с сервингом.** Напиши `ml/evaluate_serving.py` (запуск
   `python -m ml.evaluate_serving`), который для каждой даты выпуска t из 2026-06-01..2026-10-10 вызывает
   **настоящий** `build_region_forecast(region, as_of_date=t)` для Якутии и для каждого участка с бюллетенем и
   каждого `h ∈ 1..14` сравнивает `days[h-1].depth_p0X_cm` с фактом бюллетеня на `t+h` (если есть). Отчёт:
   - покрытие p01/p02/p05/p10/p50 (доля факта ниже квантиля) по участкам, по горизонтам (1–3, 4–7, 8–14),
     по месяцам, по `anchor.method`;
   - MAE p50; доля опасных пропусков: факт < `draft_std` (290 см, см. флот) при `p05 ≥ draft_std`;
   - pinball loss по квантилям.
   Сохраняй в `ml/artifacts/serving_eval_2026.json`. Это и будет «до» для всех экспериментов.
   Скорость: ~0,05 с тёплый вызов, ~130 дат × 2 региона — ок.
2. **Причинная калибровка по участку и фазе.** Вариант, который стоит попробовать первым:
   - фаза гидрографа на дату t по ряду расхода точки участка (только данные ≤ t): `подъём` если
     `Q(t) > Q(t−3)·1,05`, `спад` если `< 0,95`, иначе `межень`;
   - для каждого (участок или река) × (фаза) × (корзина горизонта 1–3/4–7/8–14) хранить аддитивные поправки к
     квантилям глубины в см, оценённые на **предыдущих** днях сезона (expanding window внутри 2026, только
     пары, у которых и дата выпуска, и дата факта ≤ t). Минимум пар — `DEPTH_CALIBRATION_MIN_PAIRS` (30);
     меньше — откатываться на уровень реки, ещё меньше — без поправки;
   - поправку применять **после** якоря и `exp(b·q)` и **до** `water_drop_cm`; затем
     `_enforce_quantile_order`; глубины ≥ 0;
   - поправка — только расширение вниз нижних квантилей (`p01..p10`) и симметрично `p90` не трогать —
     иначе прогноз станет оптимистичнее.
   Реализуй как функцию в `ml/bundle.py` (например `apply_online_depth_calibration(...)`) и вызывай в
   `build_region_forecast` для `days` (и, если работает, для `decades`). Вероятности `p_below_*` должны считаться
   по **тем же** откалиброванным квантилям — проверь `predict_below_probability_from_quantiles` (она сейчас берёт
   квантили расхода, `b` и якорь — нужно согласовать, иначе глубины и вероятности разойдутся; самый простой
   путь — считать `p_below` через `cdf_below` по откалиброванным квантилям глубины в log-пространстве).
3. **Причинность — проверка обязательна.** Тест: подменить все бюллетени и ряды после даты t (×0,3 − 7 для рядов,
   +111 см для бюллетеней) — ответ `build_region_forecast(as_of_date=t)` должен совпасть побайтно. Пример
   такой проверки описан в `docs/review/R2_ml_serving.md` («Что проверено и корректно»). Оформи как pytest.
4. **Неиспользуемые данные — пробовать, если п. 2 недостаточно:**
   - `data/raw_cache/lena_bulletins/levels_2026.csv` — уровни гидропостов из бюллетеней: изменение уровня за
     1–3 сут — сильный признак фазы и направления изменения глубины;
   - `data/raw_cache/lena_bulletins/bar_wind_forecast_2026.csv` — прогноз ветра на бар Яны (сгон/нагон: шторм
     28–29.08 замыл бар); для `yana_bar_cut` можно расширять нижние квантили при прогнозе сильного ветра;
   - `data/raw_cache/external/swot/*.csv` — высоты воды SWOT, в т.ч. по Нижней Тунгуске (Тура выше/ниже,
     Кислокан) — единственный «факт» для Эвенкии; можно использовать как якорь вместо синтетики, если даты
     причинны (наблюдение ≤ t). Прочитай `data/raw_cache/external/swot/README.md` про единицы и опорную отметку.
   Любой новый источник: только данные ≤ t; провенанс в ответе (`anchor.source`/`method`).
5. **Сравнение.** Таблица «до/после» в `docs/review/REVIEW_ML_SOLVER_2026-12-05.md` (новый раздел) и в
   `docs/limitations.md`: покрытие p05 по участкам, MAE p50, опасные пропуски.
6. **Не подгонять под экономику.** Калибровку выбирай по метрикам прогноза (п. 1), а не по `deltas`.
   Если после неё 21 сут или Эвенкия остаются в минусе — это честный результат; описать причину.

### 3.4. Оставшиеся находки ревью
Источники с доказательствами: `docs/review/R2_ml_serving.md` (ML), `docs/review/R4_rolling_explain_api.md`
(солвер/API). На каждую — регрессионный тест в `tests/test_review_fixes.py`.

**ML #5 [major] — b=0 участки, декады копируют дневную полосу 8–14 сут на все 60 сут.**
- Где: `ml/rating.py` (стр. ~272–279, `"source": "daily_8-14_fallback"`) — если для декадного окна < 30 пар,
  берётся полоса дня 8–14; применение в `ml/forecast_model.py` (цикл по `DECADE_WINDOWS`, ветка `b_val <= 1e-9`).
- Почему плохо: минимум глубины за 10-дневное окно на горизонте до 60 сут описывается разбросом одного дня; бар Яны
  14.08 — декады 1–5 одинаковые (p50 290, p05 270) до 13.10.
- Что сделать: для окон > 14 сут расширять полосу с горизонтом, например
  `offset(window) = offset_8_14 · sqrt(h_mid / 11)` для нижних квантилей (h_mid — середина окна), и сдвигать
  медиану к климатологии изменения глубины; либо использовать prior b=0,4 и модель расхода для декад.
  Обязательно: минимум окна не может быть стохастически больше значения одного дня → `decade.p05 ≤ day14.p05`.
- Тест: для `yana_bar_cut` на 2026-08-14 `decades[k].min_depth_p05_cm` строго убывает или не растёт с k и
  `decades[-1].p05 < decades[0].p05`.

**ML #7 — цензурированные «>N» выбрасываются.**
- Где: `ml/forecast_model.py` ~стр. 206–220 (`_load_bulletin_depths_cached`: `censored == "gt"` исключаются),
  аналогично `ml/rating.py` ~85–93.
- Что сделать: в якоре, если последнее наблюдение по секции — «>N», использовать `max(синтетика_или_перенос, N)`
  с `anchor.method = "bulletin_censored"`. Пример: «Чокурдах – в/п Немков» 25.07–07.09 каждый день «>400», а якорь
  14.08 синтетический 379 см (ниже известной нижней границы).

**ML #9 — ледостав.**
- Где: `ml/forecast_model.py::_aggregate_freeze_up` (~стр. 397–403) и `ml/bundle.py::predict_freeze_up_for_river`
  (~стр. 348+). Для двух рек p50 = `sorted[len//2]` (более поздняя дата), p10 — минимум; один прогноз на все узлы.
  При `ValueError` (дата позже всех исторических дат прокси) молча возвращается p10=p50=p90=`as_of` — солвер
  получает «уже лёд».
- Что сделать: (а) в ответе добавить `freeze_up_by_river: {river: {p10,p50,p90,...}}` и в солвере
  (`solver/lp_engine.py`, где используется `freeze_up_forecast.p10`) брать ледостав реки узла
  (`node["river"]`); общий `freeze_up_forecast` оставить для совместимости = самый ранний p10;
  (б) в ветке `except ValueError` возвращать климатологию с `source="CLIMATOLOGY_FALLBACK"` и флагом, а не `as_of`.

**ML #10 — провенанс.** `seasonal_outlook.source` берётся из модели объёма, а `navigable_days`/`recession_date`
всегда климатология → разделить на `volume_source` и `window_source`. `rating_out` для участков с выбранным prior
показывает `h_ref/q_ref` от подбора — показывать параметры той кривой, что реально использована.
`flood_volume_class` при `as_of < 15.04` использует снег на 15.04 (будущее) → при раннем `as_of` возвращать `null`.

**ML #11 — домен `as_of_date`.** `/api/forecast?as_of_date=2020-08-01` принимается молча (in-sample).
В `build_region_forecast`: `as_of` вне `[YYYY-05-01, YYYY-10-31]` или год < 2026 → `ValueError` с понятным
текстом; `backend/main.py::_build_forecast_or_422` уже превращает `ValueError` в 422 — проверь. Если какой-то
сценарий (скраббер, тесты) использует даты вне окна — вместо ошибки флаг `out_of_domain: true`. Посмотри
`scripts/precompute.py`, какие даты он гоняет.

**ML #12 — схлопнутые квантили на малых h.** На h=1 у `indigirka_bar` p01=p05=p10=158,3 при p50=158,6.
Добавить минимальную аддитивную полосу ошибки измерения глубины (например, ±5 см на p10, ±10 см на p05,
±15 см на p01 при h=1, растущую с h) — **до** расчёта `p_below_*`. Если §3.3 даёт онлайн-калибровку, проверь,
не закрывает ли она это само.

**R4 #8 — лимит лихтеров в разовом плане.** `solver/optimizer.py::_compute_plan_core` вызывает `optimize(...)`
(стр. ~730) без `lighterage_cap_override`. Ретроспектива ведёт сезонный пул (`solver/rolling.py` стр. ~445:
`remaining_lgt = max(0, ctx.lgt_cap − state.lgt_used_tons)`). Нужно: получить из снапшота статус-кво на дату
решения `lgt_used_tons` (расширь `get_already_delivered` или добавь функцию) и передать
`lighterage_cap_override = cap − used`. Ожидаемо: Якутия резерв 19 995 т вместо 28 376, Эвенкия 2 747 вместо 3 485.
Проверь и `lighterage_cap_exceeded` в `_build_diagnostics` — учитывать уже использованное.

**R4 #9 — контрфактуалы.**
- `solver/explain.py` стр. ~491–494, 515, 534–537, 563–566, 580, 596–597: `max(0, …)` обрезает знак. Эвенкия:
  реактивный план за 5 сут дешевле плана за 14 сут на 40,5 млн, а UI пишет «экономит 0,0». Убрать обрезку для
  стоимостей (рейсы/тонны тоже можно со знаком) и переписать тексты так, чтобы отрицательный эффект читался
  честно («раннее решение дороже на X млн ₽»). Проверь модели `CounterfactualItem` в `solver/models.py` — нет ли
  `ge=0` на этих полях; если есть — снять.
- Стр. ~530: реактивный план (`early_warning_days=5`, `as_of_date=None`) берёт прогноз `fc_base`, выпущенный на
  исходную дату. Передавать `forecast=None`, чтобы солвер выпустил прогноз на свою дату решения.
- `backend/stress_test.py`: `savings_vs_baseline_rub` считается против `as_was_2026` (плоский факт, стр. ~231,
  523) — перевести на статус-кво (`compare_2026_retrospective(region)["status_quo_2026"]["total_cost_mln_rub"]`,
  он кэшируется) или переименовать поле и подпись. Проверь фронтенд, где это поле показывается.
- Риск-штраф в LP (`solver/lp_engine.py` ~стр. 488: `fallback = fleet["AVIATION_AN26"]["tariff_rub_per_ton"]`)
  считается по тарифу авиа, хотя в симуляции запасной вариант после срыва — возврат груза в спрос и, как правило,
  зимник. Сделать запасной тариф `min(авиа, зимник)` для кат. 2 и авиа для кат. 1 (скоропорт) — и описать в
  `docs/limitations.md`.

### 3.5. Блокер 3: `data/raw_cache/`
Удалять из git **нельзя**: `points/*.csv` и `lena_bulletins/*.csv` читают `ml/forecast_model.py`
(`POINTS_DIR`, `BULLETIN_DIR` в `ml/config.py`), `solver/forecast_stub.py`, `solver/rolling.py`, `ml/train.py`;
их SHA-256 сверяет гейт по `ml/artifacts/manifest.json` («manifest_csv=33 sha256-OK»). Без них офлайн-демо не
работает. `external/` (~0,5 МБ) — доказательная база, на неё ссылаются доки.

Сделать:
1. Переименовать каталог, чтобы имя не вводило в заблуждение: `git mv data/raw_cache data/inputs`.
2. Обновить все ссылки: `grep -rn "raw_cache" --include="*.py" --include="*.md" --include="*.json" --include="*.ts*" .`
   (исключая `node_modules`): `ml/config.py`, `solver/forecast_stub.py` (стр. 10–11), `solver/rolling.py` (стр. 37),
   `ml/train.py` (стр. ~454, ~1200), `ml/fetch_*.py`, доки, ключи `data_sha256` в `ml/artifacts/manifest.json`
   (ключи вида `raw_cache/points/...` → `inputs/points/...`; хэши не меняются), `scripts/acceptance_gate.py`.
3. Не трекать бинарный мусор, если есть: проверь `git ls-files data/inputs | xargs du -k | sort -rn | head` —
   каталоги `lena_bulletins/pages`, `lena_bulletins/pdf`, `list.html` не должны быть в git (сейчас не трекаются —
   проверь `.gitignore`).
4. Полный прогон тестов и гейта. Если переименование ломает слишком много — оставить имя и только объяснить в
   ответе на issue (§3.7).

### 3.6. Недоделанное ревью: зоны A и B
Делать после 3.1–3.4. Найденное — в `docs/review/REVIEW_ML_SOLVER_2026-12-05.md` в том же формате (severity,
файл:строка, суть, доказательство числами, влияние, исправление), критичные — сразу исправлять.

**A. Обучение ML** — `ml/train.py`, `ml/dataset.py`, `ml/series.py`, `ml/features.py`, `ml/models.py`,
`ml/metrics.py`, `ml/rating.py`, `ml/config.py`:
- утечки будущего в признаках, нормировках, климатологиях, `q_ref`, кривых, конформных поправках, выборе моделей и
  гиперпараметров (не попадает ли 2026 в обучение; данные после t; августовские бюллетени в выборе b);
- CV: expanding window, эмбарго между train/test при горизонте до 60 сут, перекрытие целей;
- конформная калибровка: односторонность, монотонность, поправка на конечную выборку
  (`np.quantile(..., method="higher")` — корректна ли `(n+1)` поправка), формулы pinball/coverage, OOF-guard;
- сезонный слой и ледостав (FDD, окно, дата спада), полоса persistence для b=0;
- off-by-one в датах и горизонтах (h=1 — это завтра?), пропуски, единицы;
- соответствие признаков обучения и сервинга (порядок `feature_names`, горизонт как признак).

**B. Ядро LP** — `solver/lp_engine.py`, `solver/models.py`, `solver/forecast_stub.py`, `data/regions_2026.json`:
- коэффициенты и единицы (т, рейсы, судо-сутки, ₽/т vs ₽/рейс), знаки, двойной учёт затрат;
- недостающие ограничения: зимник только после открытия, авиа-лимиты, кат. 1 до ледостава;
- даты прохода участков (`transit_offset_days`, загрузка, обратный путь), квантиль и осадка (гружёная по доле
  загрузки F, порожняя + УКЦ), поведение за горизонтом 14 сут (advisory), отсутствие прогноза на дату;
- PARTIAL_LOAD (осадка от загрузки, F_MIN, `tariff/f`), судо-циклы по дням, сезонный пул лихтеров;
- округление рейсов вверх и согласованность стоимости с LP; инфизибл-ветки и фолбэки;
- правдоподобие чисел в `data/regions_2026.json` (тарифы, флот, нормы глубин, provenance).
Метод: собрать прогноз `ml.forecast_model.build_region_forecast` и решить задачу на 1–2 датах для обоих регионов
(`solver.optimizer._compute_plan_core(region, RerouteRequest(as_of_date=..., early_warning_days=14,
scenario="baseline"), include_explain=False)`), просмотреть план глазами.

### 3.7. Перед мёржем
1. `git fetch && git merge origin/main` (блокер 4). Конфликты в `data/precomputed_2026.json` и
   `data/forecast_scrubber_2026.json` не разрешать руками — взять любую сторону и перегенерировать
   `scripts/precompute.py`. Не возвращать удалённые из `main` файлы: `docs/ARCHITECTURE_FOR_ARTEM.md`,
   `docs/ARCHITECTURE_MASTER_PLAN.md`, `docs/ARCHITECTURE_SIMPLE.md`, `docs/QA_BATTLE_CARD.md`, `docs/TEAM_TZ.md`,
   `docs/assets/artem_*.svg`, `.plans/`, `artem/`.
2. `.venv/bin/python -m pytest -q` → всё зелёное; `.venv/bin/python scripts/acceptance_gate.py --with-e2e` →
   **15/15 PASS**.
3. Обновить числа во всех доках (§4.3) и раздел 0 в `docs/review/REVIEW_ML_SOLVER_2026-12-05.md`.
4. Открыть PR `feat/artem-ml-v3` → `main`. В описании: ссылка на issue 12, по каждому из 4 блокеров — что сделано
   и где; таблица экономики; что осталось. Ответить в issue 12 комментарием с тем же содержанием.
   **Не мёржить самому** — мёржит владелец после ревью. После мёржа владелец удаляет `wip/artem-ml-v3`.

---

## 4. Как проверять

### 4.1. После каждого изменения кода
```bash
.venv/bin/python -m pytest -q tests/test_review_fixes.py tests/test_ml.py tests/test_solver_v3.py
.venv/bin/python -m pytest -q          # полный прогон ~70 с
```

### 4.2. После изменений, влияющих на прогноз/солвер/данные
```bash
.venv/bin/python scripts/precompute.py              # ~10–15 с
.venv/bin/python scripts/acceptance_gate.py         # проверяет в т.ч. что precompute актуален
```
Если менялись нормы участков в `data/regions_2026.json`:
```bash
.venv/bin/python -m ml.rebase_segment_normals       # идемпотентно; обновляет бандл, rating_curves.json, manifest.json
```
Если менялись данные, хэши которых в манифесте, — пересобрать манифест (см. `ml/train.py`, блок записи
`manifest.json`, стр. ~1195) без переобучения моделей, отдельным маленьким скриптом.

### 4.3. Сверка экономики
```bash
.venv/bin/python - <<'PY'
import json
d=json.load(open('data/precomputed_2026.json'))
for r in ('yakutia_2026','evenkia_2026'):
    c=d[r]['compare_2026']; dl=c['deltas']
    print(r,'14:',dl['baseline_cost_saving_mln_rub'],'21:',dl['optimistic_cost_saving_mln_rub'],
          'K1:',dl['carrier_k1_saving_baseline_mln_rub'],dl['carrier_k1_saving_optimistic_mln_rub'],
          'K2:',dl['budget_k2_saving_baseline_mln_rub'],dl['budget_k2_saving_optimistic_mln_rub'])
    for k in ('status_quo_2026',):
        s=c[k]; print('  SQ',s['total_cost_mln_rub'],s['aviation_flights'],s['failed_trips_loaded'],s['idle_vessel_days'])
    for k,s in c['scenario_runs'].items():
        print(' ',k,s['total_cost_mln_rub'],s['aviation_flights'],s['failed_trips_loaded'],s['idle_vessel_days'])
PY
```
При изменении чисел обновить **все** места (поиск: `git grep -nE "28[,.]0|10[,.]8|4[,.]1 |106[,.]0"` и по
старым значениям):
- `README.md` (абзац «Экономика сравнивается со статус-кво…»);
- `docs/ECONOMICS_2_SCENARIOS.md` (таблица «Расчёт двух сценариев», пункты «Что это значит», «Бюджет пилота»);
- `docs/CORPORATE_ECONOMICS_LORP_ERP.md` (абзац про `saved_vessel_days`);
- `docs/TEAM_QA_CHEATSHEET.md` (строка «База сравнения…»);
- `docs/limitations.md` (пункт «Результат 2026 г.»);
- `docs/review/REVIEW_ML_SOLVER_2026-12-05.md` (раздел 0).
Презентация `deck_v2` сверяется гейтом («Числовая синхронизация MILP») — если гейт падает на этой проверке,
читай `scripts/acceptance_gate.py`, что именно он сравнивает, и обнови презентацию/источник.

### 4.4. Ручная проверка прогноза на «проблемных» датах
```bash
PYTHONPATH=. .venv/bin/python - <<'PY'
import json
from ml.forecast_model import build_region_forecast
R={r['region_id']:r for r in json.load(open('data/regions_2026.json'))['regions']}
for d in ['2026-07-01','2026-07-16','2026-07-17','2026-07-20','2026-08-14','2026-09-10','2026-10-04']:
    fc=build_region_forecast(R['yakutia_2026'],as_of_date=d)
    for n in fc['nodes']:
        for s in n['route']:
            a=s['anchor']; print(d,n['node_id'],s['segment_id'],a['depth_cm'],a['method'],a['age_days'],
                                 'p05 h1/h14',s['days'][0]['depth_p05_cm'],s['days'][-1]['depth_p05_cm'])
PY
```
Смотреть: нет скачков якоря на сотни сантиметров между соседними днями без причины в данных; один участок
в разных узлах — одинаковые числа; `decades[-1]` и `season_curve[0]` стыкуются.

---

## 5. Правила работы

1. **Причинность прежде всего.** Прогноз на дату t использует только данные ≤ t (ряды, бюллетени, калибровки,
   выбор параметров). Любую новую поправку проверять подменой данных после t (§3.3 п. 3).
2. **Обе стороны сравнения — одним движком.** Любое изменение «правды» (`solver/rolling.py::_actual_depth`)
   применяется к статус-кво и к сценариям одинаково.
3. **Не подгонять экономику.** Решения принимать по метрикам прогноза и физике, не по знаку `deltas`.
   Отрицательный результат — показать и объяснить.
4. **Провенанс.** `FACT_2026` / `MODEL` / `ASSUMPTION` — не повышать без источника. Новые допущения помечать
   комментарием `# ASSUMPTION: …` с обоснованием, как сделано в `ml/config.py` и `ml/forecast_model.py`.
5. **Не переобучать бандл без нужды.** Полное обучение (`python -m ml.train`) долгое и меняет все метрики.
   Точечные пересчёты — отдельными идемпотентными скриптами по образцу `ml/rebase_segment_normals.py`
   (docstring: зачем, что меняется, почему пересчёт точный). Если переобучение всё-таки нужно — после него
   обновить `ml/artifacts/metrics_report.json`, числа метрик в доках (поиск `0,0774`, `38,8`, `32,3%`).
6. **Тесты.** На каждую исправленную находку — тест в `tests/test_review_fixes.py`. Существующие тесты не
   ослаблять без причины; если тест кодирует устаревшее допущение данных — менять условие с комментарием «почему»
   (пример — `tests/test_killer_features.py`, чувствительность к ледоставу).
7. **Гигиена (проверяет гейт).** Не добавлять в репозиторий файлы с инструкциями для ИИ-агентов и упоминания
   инструментов/агентов — гейт ищет запрещённые имена и токены (`scripts/acceptance_gate.py`, `TOXIC_FILES`,
   `TOXIC_TOKENS`). Временные скрипты держать вне репозитория. Внешних CDN во фронтенде быть не должно.
8. **Коммиты.** Маленькие, по одному логическому изменению, сообщение на английском в стиле репозитория
   (`fix(ml): …`, `fix(solver): …`, `feat(api): …`, `docs: …`), тело — что и почему, со ссылкой на находку
   (`R2 #5`, `R4 #8`). Ветка — `feat/artem-ml-v3`; `main` не трогать; мёржит владелец.
9. **Числа в доках** — только из `data/precomputed_2026.json` / `ml/artifacts/*.json`, с русским форматом
   (запятая, неразрывные пробелы в тысячах как в существующих таблицах).

---

## 6. Критерии готовности (Definition of Done)

- [ ] `.venv/bin/python scripts/acceptance_gate.py --with-e2e` → `15/15 PASS`.
- [ ] `.venv/bin/python -m pytest -q` — всё зелёное, новые тесты на каждую закрытую находку.
- [ ] `solver/rolling.py::_actual_depth` переносит последний факт бюллетеня с поправкой на расход (§3.2).
- [ ] Отчёт `ml/artifacts/serving_eval_2026.json` и таблица «до/после» калибровки; покрытие `p05` на бюллетенях
      авг–сен 2026 в пределах 3–10 % без роста опасных пропусков — или задокументировано, почему не достигнуто (§3.3).
- [ ] Закрыты ML #5, #7, #9, #10, #11, #12 и R4 #8, #9 (или каждая открытая — с причиной в разделе 0 ревью).
- [ ] Зоны A и B просмотрены, находки записаны, critical/major исправлены.
- [ ] `data/raw_cache` переименован в `data/inputs` (или в issue объяснено, почему оставлен).
- [ ] `origin/main` влит, удалённые в `main` файлы не вернулись, `precompute` актуален.
- [ ] Числа экономики обновлены во всех документах (§4.3), раздел 0 ревью актуален.
- [ ] Открыт PR `feat/artem-ml-v3` → `main` с ответом по каждому блокеру; комментарий в issue 12. Не мёржить.
