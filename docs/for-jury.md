# Навигатор для жюри и технической проверки (100-балльная рубрика)

Быстрый путеводитель по репозиторию `severny-zavoz-ai` для предварительной технической проверки и оценки по 9 критериям кейса.

## Быстрый 100% офлайн-запуск и воспроизведение расчётов

```powershell
# 1. Проверить детерминированный предрасчёт 2026, все автотесты (вкл. AST, 3-й регион и Playwright E2E) и гейт
python scripts/precompute.py --check
pytest -v
python scripts/acceptance_gate.py --with-e2e

# 2. Запустить веб-прототип (FastAPI + React 19 SPA + офлайн-карта MapLibre GL JS)
START_DEMO.cmd
# или вручную: uvicorn backend.main:app --host 127.0.0.1 --port 8000
# Интерфейс откроется на http://127.0.0.1:8000
```

## Карта соответствия критериям оценки

| # | Критерий рубрики | Балл | Ключевые файлы и маршруты для проверки |
| :-: | :--- | :-: | :--- |
| **1** | **Диагностика проблемы («Точка А»)** | 10 | [`docs/evidence.md`](evidence.md) (макроцифры 411-ФЗ, «ловушка средних» 93% vs 60–70%, план завоза, масштаб в 4 измерениях, честная хронология CUSUM/ML по Якутии и Эвенкии 2026), [`pitch/deck_v2.pdf`](../pitch/deck_v2.pdf) / [`pitch/deck_v2_selfcontained.html`](../pitch/deck_v2_selfcontained.html) (Слайд 2) |
| **2** | **Заказчик, стейкхолдеры и KPI** | 10 | [`docs/CORPORATE_ECONOMICS_LORP_ERP.md`](CORPORATE_ECONOMICS_LORP_ERP.md) (якорный заказчик ПАО «ЛОРП», карта стейкхолдеров включая ГК «Росатом» / «Росатом Арктика» `260k+ т, +65%`, поставщиков ТЭР, РЖД, АЛБВВП, рег. координатора; 2 операционных контура; таблица 5 KPI «Было 2026 → Пилот 2027 → Масштаб»; 2 раздельных кошелька в горизонте ≤14 сут: К1 `+13,2 млн ₽` и К2 `+333,3 млн ₽`), [`pitch/deck_v2.pdf`](../pitch/deck_v2.pdf) (Слайд 3) |
| **3** | **Прогнозная модель (walk-forward ML + ДЗЗ)** | 15 | [`ml/train_forecast.py`](../ml/train_forecast.py) (Ridge+HistGBR / LogReg+HistGBC vs бейзлайн на Open-Meteo GloFAS v4 + ERA5 2015–2026, `Train 2015–2024 / Val 2025 / Test 2026`, `MAE_H 28,68` vs `54,24 см`, `NSE 0,8186` [Якутия `0,7591` / Эвенкия `0,4439`], `ROC-AUC 0,9439`, `ECE 0,0306`, split-conformal `p05=97,54%` [`100%`/`92,62%`] и `p02=99,73%`, попарные алерты 2026 `13/27 сут` + вспомогательный CUSUM `15.08`/`22.06` с бэктестом 2015–2025 `81,8%`/`100%`, климатология льда ERA5/Стефан), [`ml/forecast_model.py`](../ml/forecast_model.py), [`ml/artifacts/metrics_walkforward.json`](../ml/artifacts/metrics_walkforward.json), `GET /api/regions/{region_id}/forecast`, `GET /api/regions/{region_id}/sensitivity` (`p50 = 3,7–4,6 мс`), **Экран 1 («Прогноз и ГИС»)** |
| **4** | **Модель корректировки логистики (HiGHS MILP)** | 20 | [`solver/optimizer.py`](../solver/optimizer.py) + [`solver/explain.py`](../solver/explain.py) (агрегированный многомодальный **HiGHS MILP `scipy.optimize.milp`** + детерминированный фолбэк: **гружёный ход — полная осадка (+УКЦ `15 см`) `≤ p50`; ТПС снижает полезную загрузку баржи (увеличивая число рейсов); порожний возврат гарантирован по `p05` (`conformal`)** + баровый сгон, приоритет 411-ФЗ и честная доледоставная `cat1_timely_pre_freeze_pct` `88,9%` Якутия и `91,3%` Эвенкия при горизонте 14 сут, LP-теневые цены `16,48` / `6,24 млн ₽/см`, `rejected_measures[]`, `MandateGuard`, относительные `±20%` шоки тарифов, 4 контрфактуала, HITL-журнал диспетчера), [`solver/models.py`](../solver/models.py), [`tests/`](../tests/), `POST /api/regions/{region_id}/reroute`, `POST /api/regions/{region_id}/counterfactuals`, **Экран 2 («Корректировка 411-ФЗ»)** |
| **5** | **Прототип и ретроспектива 2026** | 15 | [`scripts/precompute.py`](../scripts/precompute.py), [`data/precomputed_2026.json`](../data/precomputed_2026.json), [`frontend/static_app/`](../frontend/static_app/) (React 19 + TS + Vite + SVG + офлайн MapLibre GL JS), [`tests/test_e2e_browser.py`](../tests/test_e2e_browser.py) (Playwright E2E в офлайн-режиме), `GET /api/regions/{region_id}/compare-2026`, **Экран 1–Экран 3 («Ретроспектива 2026»)** (`http://127.0.0.1:8000`) |
| **6** | **Архитектура, данные и открытый контракт** | 10 | [`CONTRACT.md`](../CONTRACT.md), [`docs/architecture.md`](architecture.md), [`docs/integration-contract.md`](integration-contract.md), [`docs/data-flow.html`](data-flow.html), [`docs/api/openapi.json`](api/openapi.json) (0 пустых схем), [`docs/contracts/`](contracts/), [`docs/adr/`](adr/), `GET /api/regions/{region_id}/export-contract`, `GET /api/regions/{region_id}/export-csv` (UTF-8 BOM), `POST /api/validate-contract` (fail-closed), печатный A4 «Паспорт решения 411-ФЗ», **Экран 4 («Контракт и Паспорт»)** |
| **7** | **Пилот 2027, 2 сценария и нацпроекты** | 10 | [`docs/ECONOMICS_2_SCENARIOS.md`](ECONOMICS_2_SCENARIOS.md) (2 кошелька, горизонт ≤14 сут: Осторожный 14 сут и Стресс −20% / TCO `12,0 млн ₽`: К1 ЛОРП `10,56 vs 12,0` [`−1,44` standalone] / К2 Якутия `+266,6 млн ₽` / К2 Эвенкия `+74,5 млн ₽`, единая окупаемость `< 1 сезона` в стресс-год / `2,3 года` по EV при $p = 1/3$, зимники 2027–2028, план No-Go, все 7 нормативных привязок РФ), [`docs/roi-calculator.html`](roi-calculator.html), [`docs/limitations.md`](limitations.md) |
| **8** | **Питч и защита** | 5 | [`pitch/deck_v2.pdf`](../pitch/deck_v2.pdf) (12-страничный 16:9 PDF), [`pitch/deck_v2_selfcontained.html`](../pitch/deck_v2_selfcontained.html) (автономный HTML с реальными 1920×1080 скринами), [`pitch/speaker_script_4m30s.md`](../pitch/speaker_script_4m30s.md) (1 спикер 4:30 + 4 участника на Q&A), [`docs/QA_BUSINESS_15.md`](QA_BUSINESS_15.md), [`docs/TEAM_QA_CHEATSHEET.md`](TEAM_QA_CHEATSHEET.md) |
| **9** | **Дополнительные баллы** | 5 | 2+ региона на едином коде ([`data/regions_2026.json`](../data/regions_2026.json), [`tests/test_unseen_region_and_ast.py`](../tests/test_unseen_region_and_ast.py) — AST 0 хардкода + 3-й невиданный регион + `POST /api/simulate-region`), **реальный ДЗЗ Sentinel-2B L2A STAC** по Эвенкии ([`data/sentinel_evenkia_2026.json`](../data/sentinel_evenkia_2026.json), `47WNM`, −24,78% / −25,91% / `6,10 км²` валовых отмелей при `5,83 км²` нетто, `GET /api/sentinel/{region_id}`), 2D **Forecast→Solver Sensitivity** (`GET /api/regions/{id}/sensitivity`), офлайн-ГИС MapLibre GL JS ([`data/geo/`](../data/geo/), `GET /api/regions/{region_id}/geo`) |

## Полная трассировка и прозрачность
- Матрица соответствия требованиям: [`docs/REQUIREMENT_MATRIX.md`](REQUIREMENT_MATRIX.md)
- Свод уточнений организаторов и экспертов: [`docs/organizer-clarifications.md`](organizer-clarifications.md)
- Ограничения и методологические раскрытия (`ASSUMPTION`): [`docs/limitations.md`](limitations.md)
