# Промпт для Antigravity: докачать данные Open-Meteo (12 точек)

> Как пользоваться: открой репозиторий `severny-zavoz-ai` в Antigravity и вставь агенту весь текст ниже, от
> «ЗАДАЧА» до конца. Агент сделает всё сам: обновит ветку, скачает данные, проверит их, закоммитит и запушит.
> Можно запускать на любом компьютере (macOS, Linux, Windows) с интернетом. Лимит Open-Meteo считается по IP,
> поэтому важно запускать **не с того компьютера/сети, где лимит уже исчерпан**.

---

## ЗАДАЧА

Ты работаешь в репозитории проекта «Северный завоз AI» (прогноз глубины северных рек и оптимизация завоза грузов).
Для обучения ML-модели v3 нужны суточные ряды по 28 гидроточкам за 1996-01-01 … 2026-11-30 из бесплатного API
Open-Meteo. 16 точек уже скачаны и лежат в git. **Твоя задача — докачать оставшиеся 12 точек готовым скриптом, проверить
результат, закоммитить и запушить в ветку `feat/artem-ml-v3`.** Код писать/менять не нужно.

Работай без вопросов пользователю: всё необходимое описано здесь. Если что-то пошло не по плану — следуй разделу
«Если что-то пошло не так».

### Что качается (для понимания, менять ничего не нужно)
Скрипт `ml/fetch_open_data.py`, список точек — `data/hydro_points.json`.

| Роль точки | Что запрашивается | Зачем |
|---|---|---|
| `segment` (участок маршрута судов) | GloFAS v4 суточный расход реки (Flood API) + погода ERA5 по дням (`models=era5`): температура, осадки, снегопад, ветер, порывы, направление ветра | цель модели (изменение расхода → глубина) и признаки |
| `basin` (точка бассейна выше по течению) | ERA5 по дням: только температура, осадки, снегопад; ERA5-Land почасовой снег (высота, водный эквивалент) только 10–16 апреля каждого года 1997–2026 | сезонный прогноз от 15 апреля (сколько снега → какое половодье) |

Ответы API кэшируются в `data/raw_cache/points/_raw/` (не коммитится), из них собираются CSV
`data/raw_cache/points/<point_id>.csv` и `data/raw_cache/points/manifest.json` (коммитятся).
Повторный запуск **не перекачивает** уже скачанные куски — поэтому прерывать и перезапускать безопасно.

### Оставшиеся 12 точек
```
evenkia_tura_reach,evenkia_ilimpiya_reach,yana_basin_verkhoyansk,yana_basin_batagay,yana_basin_sartang,yana_basin_adyecha,indigirka_basin_oymyakon,indigirka_basin_ust_nera,indigirka_basin_khonuu,tunguska_basin_yerbogachen,tunguska_basin_uchami,tunguska_basin_upper
```
(2 участка Эвенкии + 10 точек бассейнов.)

---

## Шаг 1. Получить код
Из корня репозитория:
```bash
git fetch origin
git checkout feat/artem-ml-v3
git pull --ff-only origin feat/artem-ml-v3
```
Проверь, что в `data/raw_cache/points/` уже лежат 16 CSV и `manifest.json` (в нём 16 записей в `points`).
Если у тебя есть незакоммиченные изменения в рабочей копии — **не трогай и не удаляй их**: сделай `git stash`, а в конце
работы `git stash pop`.

## Шаг 2. Окружение Python
Нужен Python 3.11+ (подойдёт 3.11–3.13). Из корня репозитория:

macOS / Linux:
```bash
python3 -m venv .venv-fetch
.venv-fetch/bin/python -m pip install --upgrade pip
.venv-fetch/bin/python -m pip install "requests>=2.32,<3" pytest
```
Windows (PowerShell):
```powershell
py -3 -m venv .venv-fetch
.venv-fetch\Scripts\python -m pip install --upgrade pip
.venv-fetch\Scripts\python -m pip install "requests>=2.32,<3" pytest
```
Дальше в командах `PY` = `.venv-fetch/bin/python` (macOS/Linux) или `.venv-fetch\Scripts\python` (Windows).
Папка `.venv-fetch` уже в `.gitignore`, её не коммитить.
В командах ниже подставляй вместо `PY` свой путь к интерпретатору.

Самопроверка скрипта (должно быть `14 passed`):
```bash
PY -m pytest -q tests/test_fetch_open_data.py
```

## Шаг 3. Запуск загрузки
Из корня репозитория (обязательно через `-m`, а не `python ml/fetch_open_data.py`):
```bash
PY -m ml.fetch_open_data --jobs 2 --points evenkia_tura_reach,evenkia_ilimpiya_reach,yana_basin_verkhoyansk,yana_basin_batagay,yana_basin_sartang,yana_basin_adyecha,indigirka_basin_oymyakon,indigirka_basin_ust_nera,indigirka_basin_khonuu,tunguska_basin_yerbogachen,tunguska_basin_uchami,tunguska_basin_upper 2>&1 | tee fetch_open_meteo.log
```
Правила:
- `--jobs` не больше 2 (иначе быстрее упрёшься в лимит). **Не используй `--force`** (он перекачивает всё заново).
- Ожидаемое время: **1–2 часа**. Объём ≈ 4–6 тыс. «вызовов» по счётчику Open-Meteo (лимиты бесплатного API:
  600/мин, 5 000/час, 10 000/сутки на IP; длинные запросы считаются как несколько вызовов).
- Строки `429 quota wait N/150; sleep 65s` — **это нормально** (минутный/часовой лимит): скрипт сам ждёт и продолжает.
  Не прерывай его.
- Строки `Retry 1/3 after ... Read timed out / NameResolutionError` — временные сетевые сбои, скрипт повторит сам.
- Успех каждой точки: строка `[k/12] OK <point_id>: rows=11292, ...`. В конце процесс завершается с кодом 0.

## Шаг 4. Проверка результата
Выполни из корня репозитория (`PY -c` или сохрани во временный файл вне репозитория):
```python
import csv, json
from pathlib import Path
pts = json.load(open("data/hydro_points.json", encoding="utf-8"))["points"]
man = json.load(open("data/raw_cache/points/manifest.json", encoding="utf-8"))["points"]
bad = []
for p in pts:
    pid, role = p["point_id"], p["role"]
    f = Path(f"data/raw_cache/points/{pid}.csv")
    if not f.exists(): bad.append(f"{pid}: нет CSV"); continue
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    if len(rows) != 11292: bad.append(f"{pid}: строк {len(rows)} != 11292")
    if pid not in man or man[pid].get("validation") != "ok": bad.append(f"{pid}: нет/плохая запись manifest")
    if role in ("segment", "basin"):
        t = sum(1 for r in rows if r["temperature_2m_mean_c"] == "")
        if t / len(rows) > 0.05: bad.append(f"{pid}: пропусков температуры {t}")
    if role == "segment":
        q = sum(1 for r in rows if r["date"] >= "1997-01-01" and r["river_discharge_m3s"] == "")
        if q > 0.05 * 10926: bad.append(f"{pid}: пропусков расхода {q}")
        w = sum(1 for r in rows if r["wind_gusts_10m_max_ms"] == "")
        if w / len(rows) > 0.05: bad.append(f"{pid}: пропусков ветра {w}")
    if role == "basin":
        s = sum(1 for r in rows if r["date"][5:] == "04-15" and r["snow_depth_m"] != "")
        if s < 25: bad.append(f"{pid}: снег на 15.04 есть только за {s} лет из 30")
print("ТОЧЕК:", len(pts), "В MANIFEST:", len(man))
print("ВСЁ ОК" if not bad else "ПРОБЛЕМЫ:\n" + "\n".join(bad))
```
Ожидается: `ТОЧЕК: 28 В MANIFEST: 28` и `ВСЁ ОК`.

Затем прогон тестов, чтобы убедиться, что ничего не сломано:
```bash
PY -m pytest -q tests/test_fetch_open_data.py
```

## Шаг 5. Коммит и пуш
Коммить **только** эти пути (остальное не трогай):
```bash
git add data/raw_cache/points/*.csv data/raw_cache/points/manifest.json data/hydro_points.json
git status --short
```
В `git status` в индексе должны быть 12 новых CSV, изменённые `manifest.json` и, возможно, `data/hydro_points.json`
(скрипт дописывает туда координаты «привязки» к руслу для участков Эвенкии — это ожидаемо). Папку `_raw/`, лог
`fetch_open_meteo.log` и `.venv-fetch` **не добавлять**.
```bash
git commit -m "data(ml-v3): fetch remaining 12 Open-Meteo points (Evenkia segments + basins)"
git pull --rebase origin feat/artem-ml-v3
git push origin feat/artem-ml-v3
```
Если при `pull --rebase` конфликт в `manifest.json` или `hydro_points.json`: возьми версию, где есть **все 28 точек**
(объедини записи `points` из обеих сторон, ничего не удаляя), `git add` файл, `git rebase --continue`, затем push.
**Никаких `git push --force`, никаких слияний в `main`, никаких PR.**

## Если что-то пошло не так
- **`СТОП: дневной лимит Open-Meteo исчерпан`** (код выхода 3, в логе `Daily API request limit exceeded`): с этого IP
  сегодня больше скачать нельзя. Варианты: перезапусти ту же команду из Шага 3 из другой сети (мобильный интернет,
  другой компьютер) или после 03:00 МСК (00:00 UTC). Уже скачанное продолжится с места остановки. Если часть точек уже
  готова (строки `OK`) — можно закоммитить и запушить их (Шаг 5), а остальные докачать позже тем же способом.
- **Сетевые ошибки до конца** (`ERROR <point>: Failed to fetch ... after 4 attempts`, но без слова Daily): просто
  перезапусти команду из Шага 3 — готовые точки пропускаются, недокачанные продолжатся.
- **Ошибка валидации** (`ValueError: ... missing fraction ... exceeds`, `No valid ... values`) или проверка Шага 4
  показала проблемы: **не правь код и не подгоняй данные**. Ничего не коммить для этой точки; закоммить и запушь только
  прошедшие точки, а в сообщении коммита и в отчёте пользователю перечисли проблемные точки с текстом ошибки.
- **Ошибка `ModuleNotFoundError: ml`** — команда запущена не из корня репозитория или без `-m`.
- Не меняй `data/hydro_points.json` вручную, не меняй `ml/`, `solver/`, `backend/`, `frontend/`, `tests/`.

## Отчёт пользователю (в конце)
Коротко: сколько точек скачано (из 12), вывод проверки Шага 4, хэш коммита и что он запушен в `feat/artem-ml-v3`,
сколько заняла загрузка, были ли остановки по лимиту, список проблемных точек (если есть).
