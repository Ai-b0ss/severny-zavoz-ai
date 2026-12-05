# Отчёт автоматической приёмки (`ACCEPTANCE_REPORT.md`)

- **Дата (UTC):** `2026-12-05 02:39:57`
- **Git SHA:** `f5cd3a9 (dirty)`
- **Итог:** **15/15 PASS**

| Проверка | Статус | Детали |
| :--- | :---: | :--- |
| Гигиена репозитория (0 токсичных AI-файлов/токенов) | PASS | 0 toxic AI files, 0 toxic token hits |
| Синтаксис и целостность Python-модулей | PASS | 23 Python modules parsed cleanly |
| Обязательные артефакты проекта (19 шт.) | PASS | All present & non-empty |
| Схема data/regions_2026.json и data/geo/*.geojson | PASS | regions=['evenkia_2026', 'yakutia_2026'], geo features=13/13 |
| Офлайн-чистота React 19 SPA frontend/static_app (0 CDN) | PASS | React 19 SPA ready (js=1, css=1, refs=2), 0 external CDN URLs |
| Презентация deck_v2 (HTML/PDF), скрины 1920x1080, QA и sensitivity_grid | PASS | screens=4x(1920x1080), deck_v2 HTML/selfcontained/PDF, QA cheatsheet, sensitivity_grid OK |
| Числовая синхронизация MILP (precomputed ↔ экономика ↔ deck_v2) | PASS | Synced MILP figures (14d baseline: 333.3/13.2/93.1/1.4/57 + -20% stress) in ECONOMICS_2_SCENARIOS.md & pitch/deck_v2.html; 0 stale figures |
| Отсутствие устаревших формулировок (MILP / ДЗЗ / ECharts) в доках и питче | PASS | 0 legacy denials across 29 docs/pitch files |
| Runtime-зависимости (fastapi/pydantic/pytest/httpx/scipy) | PASS | All installed |
| ML-артефакты и реальные метрики (ml/artifacts/) | PASS | artifacts=2 (hydro_forecast_bundle.joblib, metrics_walkforward.json) |
| Инварианты солвера (осадка, лихтеровка, 411-ФЗ, контрфакты) | PASS | river_actions=55 draft-OK, lighterage_hits={'yakutia_2026': 5, 'evenkia_2026': 4}, flights-OK |
| API 404/422, OpenAPI, CSV-контракт и /validate-contract | PASS | 404/422, OpenAPI (0 empty), CSV 12-col sync, validator round-trip & bypasses OK |
| Актуальность data/precomputed_2026.json (precompute --check) | PASS | [OK] data/precomputed_2026.json is up to date. |
| Полный прогон pytest: unit, инварианты, AST и 3-й регион (без PydanticDeprecatedSince20) | PASS | 41 passed in 21.68s |
| Playwright E2E браузерный прогон (tests/test_e2e_browser.py) | PASS | 6 passed in 21.47s |
