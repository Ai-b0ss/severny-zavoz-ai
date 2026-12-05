# Контракт данных и REST API v3

Сервис работает как советчик диспетчера: `fgis_write_back=false`, `pdn_152fz_processed=false`. Машиночитаемая схема находится в `docs/api/openapi.json`. Источники фактов перечислены в [доказательной базе](docs/evidence.md). Значения `MODEL` рассчитаны системой, `ASSUMPTION` заданы для сценария, `FACT_2026` подтверждены источником. Спутниковые измерения Эвенкии имеют отдельную метку `FACT_SENTINEL2_STAC`.

## Входы и выходы

| Поток | Данные | Где хранятся |
| --- | --- | --- |
| Гидрометеоданные | Расход GloFAS v4, погода ERA5, снег и ветер | `data/raw_cache/points/` |
| Путевая обстановка | Фактические глубины, уровни, прогнозы декад и ветра из бюллетеней РЕЧ-22 | `data/raw_cache/lena_bulletins/` |
| ДЗЗ Эвенкии | Изменение площади и ширины воды по Sentinel-2 | `data/sentinel_evenkia_2026.json` |
| Конфигурация региона | Узлы, участки маршрута, спрос, флот, тарифы, даты готовности груза | `data/regions_2026.json` |
| Прогноз | Глубины по квантилям, риск прохода, ледостав, сезонный обзор, источник якоря | `GET /api/regions/{region_id}/forecast` |
| План | Отправления по датам, загрузка, проверка участков, зимник, авиа, недовоз и объяснения | `POST /api/regions/{region_id}/reroute` |

## Прогноз

`GET /api/regions/{region_id}/forecast?water_drop_cm=0&as_of_date=2026-08-14` принимает дату выпуска и сценарный сдвиг уровня. Ответ содержит `as_of_date`, `freeze_up_forecast` (`p10`, `p50`, `p90`, `proxy`, `provenance`) и `nodes[]`.

Узел содержит прежние краткие поля для интерфейса и новые блоки:

- `days[]`: `date`, `h`, `depth_p01_cm`, `depth_p02_cm`, `depth_p05_cm`, `depth_p10_cm`, `depth_p50_cm`, `p_below_std_draft`, `p_below_lgt_draft`, `passable_std_at_p05`, `passable_lgt_at_p05`.
- `decades[]`: `start`, `end`, `h_from`, `h_to`, `min_depth_p50_cm`, `min_depth_p10_cm`, `min_depth_p05_cm`, вероятности ниже осадки и `source`.
- `seasonal_outlook`: дата выпуска 15 апреля, класс половодья, дата спада, число судоходных дней и источник `MODEL` либо `CLIMATOLOGY`.
- `route[]`: упорядоченные участки с `segment_id`, `transit_offset_days`, `anchor` (`date`, `depth_cm`, `source`), кривой `rating`, собственными `days[]`, `decades[]` и `season_curve[]`.
- `metrics`: проверка на реальных глубинах бюллетеня 2026, OOF 2012–2025 и тест 2026 по GloFAS. Числа описаны в [метриках](docs/evidence.md#метрики-прогноза-v3).

Квантили упорядочены `p01 ≤ p02 ≤ p05 ≤ p10 ≤ p50`. `p90` глубины не прогнозируется; старое поле совместимости может быть `null`. Свежий якорь `FACT_2026` берётся из бюллетеня не старше трёх суток. Иначе используется синтетический якорь `ASSUMPTION`.

`GET /api/regions/{region_id}/forecast-scrubber` отдаёт компактный предрасчёт по датам 01.06–15.10.2026 для ползунка времени. Он содержит дневные и декадные показатели узлов без полного `route`.

## План и объяснения

`POST /api/regions/{region_id}/reroute` и `/counterfactuals` принимают `as_of_date`, `water_drop_cm`, `early_warning_days`, `storm_disruption`, `allow_lighterage`, `allow_winter_road`, `scenario`. Если `as_of_date` не задана, дата решения определяется как `disruption_date` минус `early_warning_days`.

Единый `scipy.optimize.linprog(method="highs")` распределяет тонны по датам отправления, узлам, категориям и видам перевозки. На каждом участке проверяется глубина `p05` в день гружёного прохода и порожнего возврата. Недогруз уменьшает осадку, но увеличивает стоимость на тонну; доля загрузки ниже `minimum_load_fraction` запрещена. Ограничения учитывают судоциклы флота, остаток спроса на дату решения, готовность груза, зимник, авиацию и прибытие 1-й категории до `freeze_up_forecast.p10`.

Меры: `ACCELERATE_RIVER`, `PARTIAL_LOAD`, `LIGHTERAGE`, `REALLOCATE_VESSEL`, `WINTER_ROAD`, `AVIATION_LAST_RESORT`, `UNMET_DEMAND`. Каждое речное действие может содержать `departure_date`, `arrival_date`, `load_fraction`, `passage_checks[]` с `segment_id`, датой, `depth_p05_cm` и `required_cm`. В ответе также есть `summary`, `fleet_metrics`, `shadow_prices`, `rejected_measures`, `robustness`, `solver_diagnostics`. Цена сантиметра считается повторным решением при изменении глубины на 1 см; это `MODEL`, не тариф перевозчика.

`GET /api/regions/{region_id}/compare-2026` запускает ежедневную ретроспективу. Запланированный рейс проверяется по глубине на дату прохода, сорванный груз возвращается в остаток спроса. Источник проверки указан в `actual_depth_source`: бюллетени и синтетика GloFAS для пробелов в Якутии, синтетическая глубина GloFAS для Эвенкии.

## Остальные методы

`GET /api/health`, `/api/regions`, `/api/regions/{region_id}/geo`, `/sensitivity`, `/export-contract`, `/export-csv`, `POST /api/simulate-region`, `/api/validate-contract`, `GET /api/sentinel/{region_id}`. Неизвестный регион и некорректные данные возвращают ошибку. JSON и CSV экспортируются для ручной проверки, без записи в государственные системы.
