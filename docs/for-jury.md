# Навигатор для жюри и технической проверки (100-балльная рубрика)

Быстрый путеводитель по репозиторию `severny-zavoz-ai` для предварительной технической проверки и оценки по 9 критериям кейса.

## Быстрый 100% офлайн-запуск и воспроизведение расчётов

```powershell
# 1. Проверить детерминированный предрасчёт 2026, калибровку ML v3, автотесты и гейт
python scripts/precompute.py --check
python -m ml.evaluate_serving
pytest -q -p no:cacheprovider
python scripts/verify_pitch_numbers.py --strict
python scripts/acceptance_gate.py

# 2. Запустить веб-прототип (FastAPI + React 19 SPA + офлайн 3D-глобус / 2D тактическая спутниковая карта MapLibre GL JS)
START_DEMO.cmd
# или вручную: uvicorn backend.main:app --host 127.0.0.1 --port 8000
# Интерфейс откроется на http://127.0.0.1:8000
```

## Карта соответствия критериям оценки

| # | Критерий рубрики | Балл | Ключевые файлы и маршруты для проверки |
| :-: | :--- | :-: | :--- |
| **1** | **Диагностика проблемы («Точка А»)** | 10 | [`docs/evidence.md`](evidence.md) (макроцифры 411-ФЗ, «ловушка средних» 93% vs 61–72%, план завоза, масштаб в 4 измерениях, реальные бюллетени РЕЧ-22 и хронология 2026), [`pitch/deck_v2.pdf`](../pitch/deck_v2.pdf) / [`pitch/deck_v2_selfcontained.html`](../pitch/deck_v2_selfcontained.html) (Слайд 2) |
| **2** | **Заказчик, стейкхолдеры и KPI** | 10 | [`docs/CORPORATE_ECONOMICS_LORP_ERP.md`](CORPORATE_ECONOMICS_LORP_ERP.md) (якорный заказчик ПАО «ЛОРП», карта стейкхолдеров включая ГК «Росатом» / «Росатом Арктика» `260k+ т, +65%`, поставщиков ТЭР, РЖД, АЛБВВП, рег. координатора; 2 раздельных кошелька в горизонте ≤14 сут против статус-кво: Якутия К1 ЛОРП `+54,09 млн ₽`, К2 `+11,55 млн ₽`; Эвенкия К1 ЕРП `+11,24 млн ₽`, К2 `+29,93 млн ₽`), [`pitch/deck_v2.pdf`](../pitch/deck_v2.pdf) (Слайд 3) |
| **3** | **Прогнозная модель (ML v3 + Лёд + GPR + ДЗЗ)** | 15 | [`ml/train.py`](../ml/train.py), [`ml/bundle.py`](../ml/bundle.py), [`ml/forecast_model.py`](../ml/forecast_model.py), [`ml/evaluate_serving.py`](../ml/evaluate_serving.py) (pure-sklearn квантильный `HistGBR` на 28 створах `1996–2026`, строго `1–14` сут, реальные бюллетени РЕЧ-22, иерархическая причинная калибровка `p01–p10`: `7/7` участков Якутии в 90%-интервале бутстрапа авг.–сен. 2026 `p05 = 7,86%`, `p10 = 12,34%`, `MAE_p50 = 41,83 см`; офлайн РЕЧ-22 `MAE = 38,77 vs 42,99 см`, декадные АЛБВВП `21,28 vs 26,09 см`; CDF `ROC-AUC = 0,9774`, Эвенкия `NSE = 0,7739` / `MAE = 20,10 см`), [`ml/ice_model.py`](../ml/ice_model.py) (вероятностный ледостав `2026 Brier = 0,0213`, `AUC = 0,9979`), [`ml/gpr_benchmark.py`](../ml/gpr_benchmark.py), [`docs/BENCHMARKS_2026.md`](BENCHMARKS_2026.md), `GET /api/regions/{region_id}/forecast` |
| **4** | **Модель корректировки логистики (HiGHS LP + Ньюсвендор)** | 20 | [`solver/lp_engine.py`](../solver/lp_engine.py), [`solver/rolling.py`](../solver/rolling.py), [`solver/optimizer.py`](../solver/optimizer.py), [`solver/explain.py`](../solver/explain.py) (единый **HiGHS LP `scipy.optimize.linprog`**, `p50 = 7,47–11,82 мс`, `PARTIAL_LOAD`, `DEFERRED`, причинный квантиль риска Ньюсвендора $\tau^*$ `0,3218`/`0,2576`, `0` посадок на мель, `0,0 т` недовоза, `100%` Кат. 1 411-ФЗ, доледоставная `90,87%` Якутия / `100,0%` Эвенкия, ветровой сгон на барах и негидрологический стресс-тест, LP-теневые цены, `rejected_measures[]`, `MandateGuard`, относительные `±20%` шоки тарифов, 4 контрфактуала, HITL-журнал диспетчера), `POST /api/regions/{region_id}/reroute`, `POST /api/regions/{region_id}/stress-test` |
| **5** | **Прототип и ретроспектива 2026** | 15 | [`scripts/precompute.py`](../scripts/precompute.py), [`data/precomputed_2026.json`](../data/precomputed_2026.json), [`frontend/static_app/`](../frontend/static_app/) (React 19 + TS + Vite + 3D-глобус Арктики ↔ 2D тактическая спутниковая карта + анимированные суда/Ан-26/зимник + `ForecastV3Details` + `DEFERRED`), `GET /api/regions/{region_id}/compare-2026` (Якутия `+65,64 млн ₽`, Эвенкия `+41,17 млн ₽`, итого `+106,81 млн ₽` против статус-кво) |
| **6** | **Архитектура, данные и открытый контракт** | 10 | [`CONTRACT.md`](../CONTRACT.md), [`docs/architecture.md`](architecture.md), [`docs/integration-contract.md`](integration-contract.md), [`docs/data-flow.html`](data-flow.html), [`docs/api/openapi.json`](api/openapi.json) (`32` маршрута, `0` пустых схем), [`docs/contracts/`](contracts/), [`docs/adr/`](adr/), `GET /api/regions/{region_id}/export-contract`, `GET /api/regions/{region_id}/export-csv` (UTF-8 BOM), `POST /api/validate-contract` (fail-closed), печатный A4 «Паспорт решения 411-ФЗ» |
| **7** | **Пилот 2027, 2 сценария и нацпроекты** | 10 | [`docs/ECONOMICS_2_SCENARIOS.md`](ECONOMICS_2_SCENARIOS.md) (2 кошелька, горизонт ≤14 сут: Осторожный 14 сут `+106,81 млн ₽` и Стресс −20% / TCO `12,0 млн ₽`: К1 ЛОРП `+43,27 vs 12,0` [`+31,27` чистыми, ROI `2,61×`], К2 Якутия `+9,24 млн ₽`, К2 Эвенкия `+23,94 млн ₽`, единая окупаемость `< 1 сезона` в стресс-год / `0,6 года` по EV при $p = 1/3$, зимники 2027–2028, план No-Go, все 7 нормативных привязок РФ), [`docs/roi-calculator.html`](roi-calculator.html), [`docs/limitations.md`](limitations.md) |
| **8** | **Питч и защита** | 5 | [`pitch/deck_v2.pdf`](../pitch/deck_v2.pdf), [`pitch/deck_v2_selfcontained.html`](../pitch/deck_v2_selfcontained.html), [`pitch/speaker_script_4m30s.md`](../pitch/speaker_script_4m30s.md) (1 спикер 4:30 + 4 участника на Q&A), [`docs/QA_BUSINESS_15.md`](QA_BUSINESS_15.md), [`docs/TEAM_QA_CHEATSHEET.md`](TEAM_QA_CHEATSHEET.md) |
| **9** | **Дополнительные баллы** | 5 | 2+ региона на едином коде ([`data/regions_2026.json`](../data/regions_2026.json), [`tests/test_unseen_region_and_ast.py`](../tests/test_unseen_region_and_ast.py) — AST 0 хардкода + 3-й невиданный регион Колыма + `POST /api/simulate-region`), **реальный ДЗЗ Sentinel-2B L2A + Sentinel-1 SAR** ([`data/sentinel_evenkia_2026.json`](../data/sentinel_evenkia_2026.json), [`ml/dzz_assimilation.py`](../ml/dzz_assimilation.py), `47WNM`, −24,78% / −25,91% / `6,10 км²` валовых отмелей при `5,83 км²` нетто), 2D **Forecast→Solver Sensitivity**, ветровой/негидрологический стресс-тест, офлайн 3D-глобус + 2D спутниковая ГИС |

## Полная трассировка и прозрачность
- Воспроизводимые бенчмарки 2026: [`docs/BENCHMARKS_2026.md`](BENCHMARKS_2026.md)
- Матрица соответствия требованиям: [`docs/REQUIREMENT_MATRIX.md`](REQUIREMENT_MATRIX.md)
- Свод уточнений организаторов и экспертов: [`docs/organizer-clarifications.md`](organizer-clarifications.md)
- Ограничения и методологические раскрытия (`ASSUMPTION`): [`docs/limitations.md`](limitations.md)
