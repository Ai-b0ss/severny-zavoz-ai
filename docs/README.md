# Документация проекта «Северный завоз AI»

Единый навигатор по подтверждённым материалам проекта (кейс ГК Т1, 411-ФЗ).

## Для жюри и защиты
- [`for-jury.md`](for-jury.md) — краткий обзор решения, маршрут проверки за 5 минут и привязка к 100-балльной рубрике
- [`REQUIREMENT_MATRIX.md`](REQUIREMENT_MATRIX.md) — матрица трассировки требований кейса ГК Т1
- [`../pitch/deck_v2.pdf`](../pitch/deck_v2.pdf) · [`../pitch/deck_v2_selfcontained.html`](../pitch/deck_v2_selfcontained.html) · [`../pitch/speaker_script_4m30s.md`](../pitch/speaker_script_4m30s.md) — финальная 12-слайдовая презентация (PDF + автономный HTML) и скрипт защиты 4:30
- [`TEAM_QA_CHEATSHEET.md`](TEAM_QA_CHEATSHEET.md) — ответы на острые технические, экономические и регуляторные вопросы Q&A
- [`QA_BUSINESS_15.md`](QA_BUSINESS_15.md) — 15 бизнес- и регуляторных вопросов Т1 (on-prem 187-ФЗ КИИ, 2 кошелька, бенчмарки нейросимволического AI 2026, суверенный стек)
- [`BENCHMARKS_2026.md`](BENCHMARKS_2026.md) — воспроизводимые бенчмарки ML v3, вероятностного ледостава, GPR, ДЗЗ-ассимиляции, ветрового/негидрологического стресса и солвера
- [`ACCEPTANCE_REPORT.md`](ACCEPTANCE_REPORT.md) — сводка приёмочных гейтов и проверок
- [`organizer-clarifications.md`](organizer-clarifications.md) — фиксация официальных уточнений организаторов и куратора
- [`../TEAM_WORKFLOW.md`](../TEAM_WORKFLOW.md) — состав команды #3 «АйТам», зоны владения и протокол защиты

## Экономика и бизнес-ценность
- [`ECONOMICS_2_SCENARIOS.md`](ECONOMICS_2_SCENARIOS.md) — причинная 14-суточная ретроспектива (ML v3 + Ньюсвендор vs статус-кво), два сценария в горизонте ≤ 14 сут (Осторожный 14 сут + Стресс −20% / TCO 12,0 млн ₽) и два кошелька (К1 перевозчик + К2 бюджет)
- [`CORPORATE_ECONOMICS_LORP_ERP.md`](CORPORATE_ECONOMICS_LORP_ERP.md) — корпоративный контур ПАО «ЛОРП» и АО «ЕРП»
- [`roi-calculator.html`](roi-calculator.html) — интерактивный калькулятор окупаемости

## Данные, ДЗЗ и география
- [`DZZ_EVIDENCE_2026.md`](DZZ_EVIDENCE_2026.md) — реальные снимки **Sentinel-2 MNDWI** и **Sentinel-1 SAR** 2026 (Тура + Бар Яны), методика и замеры [`assets/dzz/`](assets/dzz/)
- [`GEO_REFERENCE_2026.md`](GEO_REFERENCE_2026.md) — географическая справка по участкам, перекатам и гидропостам
- [`evidence.md`](evidence.md) — реестр источников, метрики ML v3 и разметка `FACT_2026 / FACT_SENTINEL2_STAC / MODEL / ASSUMPTION`
- [`limitations.md`](limitations.md) — честные ограничения модели и дорожная карта Пилота 2027

## Архитектура, контракты, UI и ADR
- [`../CONTRACT.md`](../CONTRACT.md) — полный открытый контракт данных и REST API v3 (`51` путь / `54` операции, таблица Вход/Выход и Оперативный штаб Sprint 4B)
- [`architecture.md`](architecture.md) — системная архитектура (ML v3 + вероятностный лёд + HiGHS LP + FastAPI / PostgreSQL + офлайн React 19 SPA: Геоинформационный центр + Оперативный штаб)
- [`data-flow.html`](data-flow.html) — интерактивная схема потоков данных
- [`integration-contract.md`](integration-contract.md) — контракт интеграции (`fgis_write_back = false`, `0` ПДн по 152-ФЗ)
- [`api/OPS_HQ_V8_HANDOFF.md`](api/OPS_HQ_V8_HANDOFF.md) · [`api/ops_hq_v8.types.ts`](api/ops_hq_v8.types.ts) — спецификация backend и TypeScript-типы Оперативного штаба (Sprint 4B, PostgreSQL)
- [`api/openapi.json`](api/openapi.json) — машиночитаемая спецификация REST API (`OpenAPI 3.1`, `51` путь / `54` операции, `0` пустых схем)
- [`contracts/`](contracts/) — JSON Schema, Frictionless Data Package и эталонные CSV-выгрузки (Якутия / Эвенкия)
- [`DESIGN.md`](DESIGN.md) — дизайн-система арктического диспетчерского интерфейса (Light/Dark, WCAG 2.1 AA)
- [`glossary.md`](glossary.md) — словарь отраслевых терминов (411-ФЗ, ТПС, УКЦ, паузка, «мёртвый зазор»)
- [`adr/`](adr/) — архитектурные решения (ADR 0001–0003)
