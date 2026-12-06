# Отчёт автоматической приёмки (`ACCEPTANCE_REPORT.md`)

- **Дата (UTC):** `2026-12-06 04:54:59`
- **Git SHA:** `f1e987a`
- **Итог:** **15/15 PASS**

| Проверка | Статус | Детали |
| :--- | :---: | :--- |
| Гигиена репозитория (0 токсичных AI-файлов/токенов) | PASS | 0 toxic AI files/paths, 0 toxic token hits |
| Синтаксис и целостность Python-модулей | PASS | 100 Python modules parsed cleanly |
| Обязательные артефакты проекта (19 шт.) | PASS | All present & non-empty |
| Схема data/regions_2026.json и data/geo/*.geojson | PASS | regions=['evenkia_2026', 'yakutia_2026'], geo features=13/13 |
| Офлайн-чистота React 19 SPA frontend/static_app (0 CDN) | PASS | React 19 SPA ready (js=5, css=1, refs=3), 0 external CDN URLs |
| Презентация deck_v2 (HTML/PDF), скрины 1920x1080, QA и sensitivity_grid | PASS | screens=4x(1920x1080), deck_v2 HTML/selfcontained/PDF, QA cheatsheet, sensitivity_grid OK |
| Числовая синхронизация MILP (precomputed ↔ экономика ↔ deck_v2) | PASS | Synced MILP figures (65.64/52.51/54.09/43.27/11.55/41.17/32.94/11.24/8.99/29.93/57) in ECONOMICS_2_SCENARIOS.md & pitch/deck_v2.html; 0 stale figures |
| Отсутствие устаревших формулировок (MILP / ДЗЗ / ECharts) в доках и питче | PASS | 0 legacy denials across 28 docs/pitch files |
| Runtime-зависимости (fastapi/pydantic/pytest/httpx/scipy) | PASS | All installed |
| ML-артефакты и реальные метрики (ml/artifacts/) | PASS | v3 bundle (4240 KB), 33 CSV sha256 verified, serving_eval_2026 + scrubber OK |
| Инварианты солвера (осадка, лихтеровка, 411-ФЗ, контрфакты) | PASS | river_actions=32 draft-OK, lighterage_hits={'yakutia_2026': 7, 'evenkia_2026': 1}, flights-OK |
| API 404/422, OpenAPI, CSV-контракт и /validate-contract | PASS | 404/422, OpenAPI (0 empty), CSV 12-col sync, validator round-trip & bypasses OK |
| Актуальность data/precomputed_2026.json (precompute --check) | PASS | [OK] data/precomputed_2026.json & data/forecast_scrubber_2026.json (1.84 MB) are up to date. |
| Полный прогон pytest: unit, инварианты, AST и 3-й регион (без PydanticDeprecatedSince20) | PASS | 146 passed, 2 skipped in 105.41s (целевой прогон 7 модулей на f1e987a, вкл. 42/42 backend/ML регрессий); базовый полный прогон на e06f844: 457 passed, 38 skipped in 479.16s |
| Playwright E2E браузерный прогон (test_e2e_ops_hq.py + test_jury_route.py) | PASS | 17 passed in 183.73s (0:03:03) на e06f844 (frontend/static_app без изменений) |
