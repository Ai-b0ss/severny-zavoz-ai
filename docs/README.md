# Документация проекта «Северный завоз AI»

Каталог проектной документации по кейсу ГК Т1 (411-ФЗ). Все числа сверены с веткой `main` и артефактами в `data/` и `ml/artifacts/`.

## Для жюри и защиты
- [`for-jury.md`](for-jury.md) — обзор решения, маршрут проверки за 5 минут и привязка к 100-балльной рубрике
- [`REQUIREMENT_MATRIX.md`](REQUIREMENT_MATRIX.md) — матрица трассировки требований кейса ГК Т1
- [`../pitch/deck_v2.pdf`](../pitch/deck_v2.pdf) · [`../pitch/deck_v2_selfcontained.html`](../pitch/deck_v2_selfcontained.html) · [`../pitch/speaker_script_4m30s.md`](../pitch/speaker_script_4m30s.md) — 12-слайдовая презентация (PDF + автономный HTML) и скрипт выступления 4:30
- [`TEAM_QA_CHEATSHEET.md`](TEAM_QA_CHEATSHEET.md) — ответы команды на технические, экономические и регуляторные вопросы Q&A
- [`QA_BUSINESS_15.md`](QA_BUSINESS_15.md) — 15 бизнес- и регуляторных вопросов Т1 (on-prem 187-ФЗ КИИ, два кошелька, суверенный стек)
- [`BENCHMARKS_2026.md`](BENCHMARKS_2026.md) — бенчмарки ML v3, ледостава, GPR, ДЗЗ-ассимиляции, ветрового/негидрологического стресса и решателя
- [`ACCEPTANCE_REPORT.md`](ACCEPTANCE_REPORT.md) — отчёт автоматической приёмки
- [`organizer-clarifications.md`](organizer-clarifications.md) — официальные уточнения организаторов и куратора кейса
- [`../TEAM_WORKFLOW.md`](../TEAM_WORKFLOW.md) — состав команды #3 «АйТам», зоны ответственности и регламент защиты

## Экономика и бизнес-ценность
- [`ECONOMICS_2_SCENARIOS.md`](ECONOMICS_2_SCENARIOS.md) — причинная 14-суточная ретроспектива (ML v3 + Ньюсвендор vs статус-кво), два сценария в горизонте ≤ 14 сут (Осторожный 14 сут и Стресс −20% / TCO 12,0 млн ₽) и два кошелька (К1 перевозчик + К2 бюджет)
- [`CORPORATE_ECONOMICS_LORP_ERP.md`](CORPORATE_ECONOMICS_LORP_ERP.md) — корпоративный контур ПАО «ЛОРП» и АО «ЕРП»
- [`roi-calculator.html`](roi-calculator.html) — интерактивный калькулятор окупаемости

## Данные, ДЗЗ и география
- [`DZZ_EVIDENCE_2026.md`](DZZ_EVIDENCE_2026.md) — снимки Sentinel-2 MNDWI и Sentinel-1 SAR 2026 (Тура и Нижнеянск), методика и замеры [`assets/dzz/`](assets/dzz/)
- [`GEO_REFERENCE_2026.md`](GEO_REFERENCE_2026.md) — координаты посёлков, перекатов и гидропостов (WGS84)
- [`evidence.md`](evidence.md) — первоисточники 2026 года, метрики ML v3 и разметка `FACT_2026 / FACT_SENTINEL2_STAC / MODEL / ASSUMPTION`
- [`limitations.md`](limitations.md) — ограничения модели, допущения и дорожная карта Пилота 2027

## Архитектура, контракты, UI и ADR
- [`../CONTRACT.md`](../CONTRACT.md) — открытый контракт данных и REST API v3 (`53` пути / `56` операций, таблицы Вход/Выход и Оперативный штаб Sprint 4B)
- [`architecture.md`](architecture.md) — системная архитектура (ML v3 + ледостав + автозимники/штормы + HiGHS LP + FastAPI / PostgreSQL + офлайн React 19 SPA)
- [`data-flow.html`](data-flow.html) — интерактивная схема потоков данных
- [`integration-contract.md`](integration-contract.md) — регламент интеграции (`fgis_write_back = false`, `0` ПДн по 152-ФЗ) и план Пилота 2027
- [`api/OPS_HQ_V8_HANDOFF.md`](api/OPS_HQ_V8_HANDOFF.md) · [`api/ops_hq_v8.types.ts`](api/ops_hq_v8.types.ts) — спецификация backend и TypeScript-типы Оперативного штаба (Sprint 4B, PostgreSQL)
- [`api/openapi.json`](api/openapi.json) — машиночитаемая спецификация REST API (`OpenAPI 3.1`, `53` пути / `56` операций, `0` пустых схем)
- [`contracts/`](contracts/) — JSON Schema, Frictionless Data Package и эталонные CSV-выгрузки (Якутия / Эвенкия)
- [`DESIGN.md`](DESIGN.md) — дизайн-система диспетчерского интерфейса (Light/Dark, WCAG 2.1 AA)
- [`glossary.md`](glossary.md) — словарь терминов (411-ФЗ, ТПС, УКЦ, паузка, «мёртвый зазор»)
- [`adr/`](adr/) — архитектурные решения (ADR 0001–0003)
