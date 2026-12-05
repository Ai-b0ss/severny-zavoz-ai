"""Загрузка и разбор бюллетеней РЕЧ-22 север."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# FACT_2026: официальный список выпусков https://www.albvvp.ru/activity/sudovoditelyam/north-bulletin/.
BASE_URL = "https://www.albvvp.ru"
LIST_URL = f"{BASE_URL}/activity/sudovoditelyam/north-bulletin/"
CACHE_DIR = ROOT / "data/inputs/lena_bulletins"
USER_AGENT = "severny-zavoz-research/1.0"
REQUEST_INTERVAL_SECONDS = 0.7
RETRY_COUNT = 3
QC_DAILY_JUMP_CM = 120

SECTION_ALIASES = {
    "Батагай - у.р. Адыча": "Батагай – у.р. Адыча",
    "у.р. Адыча - Усть-Куйга": "у.р. Адыча – Усть-Куйга",
    "Усть-Куйга - Северный": "Усть-Куйга – Северный",
    "Северный - Нижнеянск": "Северный – Нижнеянск",
    "Нижнеянск - Уэдей": "Нижнеянск – Уэдей",
    "Уэдей - залив Янский": "Уэдей – залив Янский",
    "Крест Майор - Белая Гора": "Крест Майор – Белая Гора",
    "Белая Гора - Чокурдах": "Белая Гора – Чокурдах",
    "Чокурдах - в/п Немков": "Чокурдах – в/п Немков",
    "в/п Немков - Восточно-Сибирское море": "в/п Немков – Восточно-Сибирское море",
    "Верхний Сеймчан - Ороек": "Верхний Сеймчан – Ороек",
    "Ороек - Зырянка": "Ороек – Зырянка",
    "Зырянка - Среднеколымск": "Зырянка – Среднеколымск",
    "Среднеколымск - Колымское": "Среднеколымск – Колымское",
    "Колымское - Черский": "Колымское – Черский",
}
POST_ALIASES = {
    "Прогпоз": "Прогноз",
    "ГJlУБШЫ": "ГЛУБИНЫ",
    "ГJIУБИНЫ": "ГЛУБИНЫ",
    "Внимапие": "Внимание",
    "Адьна": "Адыча",
    "Адьтча": "Адыча",
    "Адь1ча": "Адыча",
    "Алыча": "Адыча",
    "Я11а": "Яна",
    "И11дигирка": "Индигирка",
    "И1Iдигирка": "Индигирка",
    "Индиrирка": "Индигирка",
    "КОль1ма": "Колыма",
    "рска": "река",
    "Север11ый": "Северный",
    "Севернь1й": "Северный",
    "НижнеяIiск": "Нижнеянск",
    "Чокурлах": "Чокурдах",
    "Чокурлм": "Чокурдах",
    "Зьрянка": "Зырянка",
    "Зькрянка": "Зырянка",
    "Зьцэянка": "Зырянка",
    "ьтрянка": "Зырянка",
    "Кольшское": "Колымское",
    "Колыпдское": "Колымское",
    "Колыплское": "Колымское",
    "Кольтмское": "Колымское",
    "0роек": "Ороек",
    "Сьшной Яр": "Сыпной Яр",
    "Кьрбасский": "Кырбасский",
    "Юбилейньй": "Юбилейный",
    "Среднеколь\"ск": "Среднеколымск",
    "Среднеколь1мск": "Среднеколымск",
    "СреднекоjIымск": "Среднеколымск",
    "Коль1мское": "Колымское",
    "Коль\"ское": "Колымское",
    "Балыгь1чан": "Балыгычан",
    "Ороёк": "Ороек",
    "свь1ше": "свыше",
    "свьш1е": "свыше",
    "свьше": "свыше",
    "Белая ГОра": "Белая Гора",
    "Юэдей": "Юэдей",
}
RIVER_POSTS = {
    "Яна": ("Верхоянск", "Батагай", "Сайды", "Усть-Куйга", "Юбилейный", "Нижнеянск", "АВП (Юэдей)"),
    "Индигирка": ("Усть-Нера", "Хонуу", "Белая Гора", "Чокурдах", "АВП (Немков)"),
    "Колыма": ("Усть-Среднекан", "Сеймчан", "Балыгычан", "Коркодон", "Зырянка", "Среднеколымск", "Колымское"),
}
RIVER_SECTIONS = {
    "Яна": list(SECTION_ALIASES)[:6],
    "Индигирка": list(SECTION_ALIASES)[6:10],
    "Колыма": list(SECTION_ALIASES)[10:],
}


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self.current_href: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.current_href = dict(attrs).get("href")

    def handle_data(self, data: str) -> None:
        if self.current_href:
            self.links.append((self.current_href, data.strip()))

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self.current_href = None


def normalize_text(text: str) -> str:
    # FACT_2026: в PDF 14.08 видно «Чокурдах 720», OCR дал «Чокурлах 'l20».
    # https://www.albvvp.ru/activity/sudovoditelyam/download.php?element_id=1851&file_id=1551
    text = re.sub(r"Чокурлах\s+['’]?l20\b", "Чокурдах 720", text, flags=re.I)
    text = re.sub(r"202б\b", "2026", text)
    text = re.sub(r"(?<=\d),(?=20\d{2}\b)", ".", text)
    for wrong, right in POST_ALIASES.items():
        text = re.sub(re.escape(wrong), right, text, flags=re.IGNORECASE)
    text = re.sub(r"(?<!\w)[оoOО](?=\d|[,\.]\d)", "0", text)
    text = re.sub(r"(?<=\d)[оoOО](?=\d)", "0", text)
    # OCR часто подменяет цифры похожими латинскими и кириллическими знаками.
    text = re.sub(
        r"(?<!\w)[0-9Il|Зз]{2,}(?!\w)",
        lambda match: match[0].translate(str.maketrans({"I": "1", "l": "1", "|": "1", "З": "3", "з": "3"})),
        text,
    )
    text = re.sub(r"(?<=\d)\s+[lI|]\s+(?=\d)", " / ", text)
    text = re.sub(r"['’](?=\d)", "", text)
    text = re.sub(r"ГЛУБИНЫ(?=река)", "ГЛУБИНЫ ", text, flags=re.I)
    text = re.sub(r"\bрека(?=[А-Яа-я])", "река ", text, flags=re.IGNORECASE)
    text = re.sub(r"[–—]", "-", text)
    text = re.sub(r"\s*\*\s*", " - ", text)
    text = re.sub(r"порь1вы", "порывы", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def _issue_date(text: str) -> date:
    match = re.search(r"РЕЧ\s*-\s*22\s+север\s+(\d{1,2})\.(\d{2})\.(20\d{2})", normalize_text(text), re.I)
    if not match:
        dates = list(re.finditer(r"\b(\d{1,2})\.(\d{2})\.(20\d{2})\b", normalize_text(text)))
        match = dates[-1] if dates else None
    if not match:
        raise ValueError("В бюллетене нет даты выпуска после РЕЧ-22 север")
    return date(int(match[3]), int(match[2]), int(match[1]))


def _part(text: str, start: str, end: str) -> str:
    match = re.search(start + r"(.*?)" + end, text, re.I | re.S)
    return match[1] if match else ""


def _river_parts(text: str) -> dict[str, str]:
    positions: list[tuple[int, int, str]] = []
    for match in re.finditer(r"\bрека\s+([^\W\d_]+(?:\s+Анюй)?)", text, re.I):
        river = _match_river(match[1])
        if river:
            positions.append((match.start(), match.end(), river))
        else:
            logging.warning("Неизвестная река в заголовке: %s", match[1])
    return {river: text[end:positions[index + 1][0] if index + 1 < len(positions) else len(text)]
            for index, (_, end, river) in enumerate(positions) if river in RIVER_POSTS}


def _match_river(name: str) -> str | None:
    folded = name.lower().translate(str.maketrans({"j": "л", "l": "ы", "1": "ы", "ь": "ы"}))
    candidates = ("Яна", "Индигирка", "Колыма", "Малый Анюй", "Сартанг", "Дулгалаах", "Адыча", "Бытантай")
    distances = [(_edit_distance(folded, candidate.lower()), candidate) for candidate in candidates]
    distance, river = min(distances)
    return river if distance <= 2 else None


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for index, character in enumerate(left, 1):
        current = [index]
        for column, other in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (character != other)))
        previous = current
    return previous[-1]


def parse_levels(text: str) -> list[dict[str, Any]]:
    parts = re.split(r"\bУРОВНИ\b", normalize_text(text), maxsplit=1, flags=re.I)
    block = re.split(r"\bГЛУБИНЫ\b|\bВнимание\b|\bПрогноз\b|\bД-\d+", parts[1], maxsplit=1, flags=re.I)[0] if len(parts) > 1 else ""
    rows: list[dict[str, Any]] = []
    for river, content in _river_parts(block).items():
        for post in RIVER_POSTS[river]:
            if post.startswith("АВП"):
                pattern = re.escape(post).replace(r"\ ", r"\s*") + r"\s*БС,?\s*м\s*(минус\s*)?(-?\d+[,.]\d+)"
                match = re.search(pattern, content, re.I)
                if match:
                    value = float(match[2].replace(",", ".")) * (-1 if match[1] else 1)
                    rows.append({"river": river, "post": post, "level_cm": None, "level_bs_m": value})
            else:
                match = re.search(_section_pattern(post) + r"\s*(-?\d{1,4})\b", content, re.I)
                if match:
                    rows.append({"river": river, "post": post, "level_cm": int(match[1]), "level_bs_m": None})
    return rows


def _section_pattern(name: str) -> str:
    return re.escape(name).replace(r"\ ", r"\s*").replace(r"\-", r"\s*-\s*")


def _sections(text: str, river: str) -> list[tuple[str, str]]:
    found: list[tuple[int, int, str]] = []
    for alias in RIVER_SECTIONS[river]:
        for match in re.finditer(_section_pattern(alias), text, re.I):
            found.append((match.start(), match.end(), SECTION_ALIASES[alias]))
    found.sort()
    return [(name, text[end: found[index + 1][0] if index + 1 < len(found) else len(text)])
            for index, (_, end, name) in enumerate(found)]


def parse_depths(text: str) -> list[dict[str, Any]]:
    clean = normalize_text(text)
    block = re.split(r"\bГЛУБИНЫ\b", clean, maxsplit=1, flags=re.I)
    block = re.split(r"\bВнимание\b|\bВ[\w]{4,12}\s+судовод|\bПрогноз\b|\bД-\d+", block[1], maxsplit=1, flags=re.I)[0] if len(block) > 1 else ""
    rows: list[dict[str, Any]] = []
    found: list[tuple[int, int, str, str]] = []
    for river, aliases in RIVER_SECTIONS.items():
        for alias in aliases:
            for match in re.finditer(_section_pattern(alias), block, re.I):
                found.append((match.start(), match.end(), river, SECTION_ALIASES[alias]))
    found.sort()
    headings = list(re.finditer(r"\bрека\s+([^\W\d_]+(?:\s+Анюй)?)", block, re.I))
    for index, (_, end, river, section) in enumerate(found):
        next_start = found[index + 1][0] if index + 1 < len(found) else len(block)
        next_heading = next((heading.start() for heading in headings if end <= heading.start() < next_start), next_start)
        section_text = block[end:next_heading]
        unknown = re.search(r"\b[А-Яа-яЁё][\w]*(?:\s+[А-Яа-яЁё][\w]*)?\s+-\s*\w+", section_text)
        if unknown:
            logging.warning("Неизвестный участок, запись пропущена: %s (%s)", unknown[0], river)
            section_text = section_text[:unknown.start()]
        for match in re.finditer(r"([А-Яа-яЁё0-9][А-Яа-яЁё0-9\s-]*?)\s+(\d{2,4})\s*/\s*(\d{1,3})(?=\s|$)", section_text):
            shoal = match[1].strip()
            if not shoal:
                continue
            if re.search(r"\w\s+-\s*\w|\w\s*-\s+\w", shoal):
                logging.warning("Неизвестный участок, запись пропущена: %s (%s)", shoal, river)
                continue
            censored = "gt" if re.search(r"\bсвыше\b", shoal, re.I) else ""
            shoal = re.sub(r"\bсвыше\b", "", shoal, flags=re.I).strip()
            # ASSUMPTION: «свыше N» записываем как консервативную нижнюю границу N.
            rows.append({"river": river, "section": section, "shoal": shoal,
                         "depth_cm": int(match[2]), "width_m": int(match[3]), "censored": censored})
    return rows


def parse_decade_forecast(text: str) -> list[dict[str, Any]]:
    clean = normalize_text(text)
    rows: list[dict[str, Any]] = []
    headings = list(re.finditer(r"Прогноз\s+минимальн\w*\s+(уровней\s+воды|глубин)\s+на\s+.*?\s+с\s+(\d{1,2})\.(\d{2})\s*-\s*(\d{1,2})\.(\d{2})", clean, re.I))
    if not headings:
        return []
    issue = _issue_date(text)
    for index, heading in enumerate(headings):
        kind = "level" if "уровней" in heading[1].lower() else "depth"
        start = date(issue.year, int(heading[3]), int(heading[2]))
        end = date(issue.year, int(heading[5]), int(heading[4]))
        content = clean[heading.end(): headings[index + 1].start() if index + 1 < len(headings) else len(clean)]
        content = re.split(r"Прогноз\s+направления|\bД-\d+", content, flags=re.I)[0]
        for river, river_text in _river_parts(content).items():
            if kind == "level":
                names = RIVER_POSTS[river]
                for name in names:
                    match = re.search(_section_pattern(name) + r"\s*(\d{2,4})\b", river_text, re.I)
                    if match:
                        rows.append({"decade_start": start.isoformat(), "decade_end": end.isoformat(),
                                     "river": river, "kind": kind, "post_or_section": name, "value_cm": int(match[1])})
            else:
                for section, section_text in _sections(river_text, river):
                    match = re.match(r"\s*(\d{2,4})\b", section_text)
                    if match:
                        rows.append({"decade_start": start.isoformat(), "decade_end": end.isoformat(),
                                     "river": river, "kind": kind, "post_or_section": section, "value_cm": int(match[1])})
    return rows


def parse_bar_wind(text: str) -> list[dict[str, Any]]:
    clean = normalize_text(text)
    block = clean.split("Прогноз направления скорости по барам", 1)
    if len(block) < 2:
        return []
    issue = _issue_date(text)
    content = re.split(r"\bд\s*-\s*\d+\s*с\b", block[1], maxsplit=1, flags=re.I)[0]
    rows: list[dict[str, Any]] = []
    for bar_match in re.finditer(r"бар\s+р\.?\s*(Яна|Индигирка)", content, re.I):
        next_bar = re.search(r"бар\s+р\.?\s*(?:Яна|Индигирка)", content[bar_match.end():], re.I)
        fragment = content[bar_match.end():bar_match.end() + next_bar.start() if next_bar else len(content)]
        dates = list(re.finditer(r"\b(\d{1,2})\.(\d{2})\b", fragment))
        for index, target in enumerate(dates):
            raw = fragment[target.end():dates[index + 1].start() if index + 1 < len(dates) else len(fragment)].strip(" ,.;")
            speed = re.search(r"(\d{1,2})\s*-\s*(\d{1,2})\s*м/с", raw)
            gust = re.search(r"порыв\w*\s+(\d{1,2})\s*-\s*(\d{1,2})\s*м/с", raw, re.I)
            if not speed:
                continue
            direction = raw[:speed.start()].strip(" ,")
            rows.append({"issue_date": issue.isoformat(), "target_date": date(issue.year, int(target[2]), int(target[1])).isoformat(),
                         "bar": bar_match[1].capitalize(), "direction": direction,
                         "speed_min_ms": int(speed[1]), "speed_max_ms": int(speed[2]),
                         "gust_min_ms": int(gust[1]) if gust else None,
                         "gust_max_ms": int(gust[2]) if gust else None, "raw": raw})
    return rows


def _download(url: str, path: Path, last_request: list[float]) -> bytes:
    if path.exists():
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(RETRY_COUNT):
        time.sleep(max(0.0, REQUEST_INTERVAL_SECONDS - (time.monotonic() - last_request[0])))
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=40) as response:
                data = response.read()
            last_request[0] = time.monotonic()
            path.write_bytes(data)
            return data
        except (urllib.error.URLError, TimeoutError) as error:
            last_request[0] = time.monotonic()
            if attempt == RETRY_COUNT - 1:
                raise RuntimeError(f"Не удалось загрузить {url}: {error}") from error
            time.sleep(2 ** attempt)
    raise AssertionError("Недостижимая ветка")


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _flag_daily_jumps(rows: list[dict[str, Any]], key_field: str, value_field: str) -> None:
    series: dict[tuple[str, str], dict[date, int]] = {}
    for row in rows:
        row["qc_flag"] = ""
        if row[value_field] is not None:
            key = (row["river"], row[key_field])
            day = date.fromisoformat(row["date"])
            value = int(row[value_field])
            series.setdefault(key, {})[day] = min(value, series.get(key, {}).get(day, value))
    flags: dict[tuple[str, str, date], str] = {}
    for key, observations in series.items():
        for day, value in observations.items():
            previous = observations.get(day - timedelta(days=1))
            following = observations.get(day + timedelta(days=1))
            if previous is None or abs(value - previous) <= QC_DAILY_JUMP_CM:
                continue
            if following is None:
                flag = "unconfirmed_jump_gt_120cm"
            elif abs(value - following) > QC_DAILY_JUMP_CM:
                flag = "isolated_jump_gt_120cm"
            else:
                continue
            flags[(*key, day)] = flag
            logging.warning("QC %s: %s %s %s: %s -> %s см", flag, key[0], key[1], day, previous, value)
    for row in rows:
        row["qc_flag"] = flags.get((row["river"], row[key_field], date.fromisoformat(row["date"])), "")


def fetch_and_parse() -> None:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as error:
        if error.name != "pypdf":
            raise
        raise RuntimeError("Для загрузки PDF-бюллетеней установите зависимости из ml/requirements-train.txt") from error

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    last_request = [0.0]
    list_html = _download(LIST_URL, CACHE_DIR / "list.html", last_request).decode("utf-8")
    links = LinkParser()
    links.feed(list_html)
    bulletins: dict[str, tuple[date, str]] = {}
    for href, title in links.links:
        if "detail.php?section=north-bulletin" not in href or "РЕЧ" not in title.upper():
            continue
        match = re.search(r"(\d{1,2})\.(\d{2})(?:\.(20\d{2}))?", title)
        if not match:
            logging.warning("Нет даты у выпуска: %s", title)
            continue
        issued = date(int(match[3] or 2026), int(match[2]), int(match[1]))
        if issued.year == 2026:
            url = urllib.parse.urljoin(BASE_URL, html.unescape(href))
            bulletins[url] = (issued, title)
    indexes: list[dict[str, Any]] = []
    levels: list[dict[str, Any]] = []
    depths: list[dict[str, Any]] = []
    forecasts: list[dict[str, Any]] = []
    winds: list[dict[str, Any]] = []
    for number, (url, (issued, title)) in enumerate(sorted(bulletins.items(), key=lambda item: (item[1][0], item[0])), 1):
        code = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["code"][0]
        try:
            page = _download(url, CACHE_DIR / "pages" / f"{code}.html", last_request).decode("utf-8")
            page_links = LinkParser()
            page_links.feed(page)
            pdf_links = [urllib.parse.urljoin(BASE_URL, html.unescape(href)) for href, _ in page_links.links
                         if "download.php?" in href and "file_id=" in href]
            if not pdf_links:
                raise ValueError("На странице нет ссылки на PDF")
            file_name = f"{code}.pdf"
            data = _download(pdf_links[0], CACHE_DIR / "pdf" / file_name, last_request)
            digest = hashlib.sha256(data).hexdigest()
            indexes.append({"date": issued.isoformat(), "url": pdf_links[0], "sha256": digest, "file": file_name})
            pdf_text = "\n".join(page.extract_text(extraction_mode="layout") or ""
                                 for page in PdfReader(CACHE_DIR / "pdf" / file_name).pages)
            for parser, target, date_key in ((parse_levels, levels, "date"), (parse_depths, depths, "date"),
                                             (parse_decade_forecast, forecasts, "issue_date")):
                for row in parser(pdf_text):
                    target.append({date_key: issued.isoformat(), **row, "source_file": file_name})
            winds.extend(parse_bar_wind(pdf_text))
            if not any(row["date"] == issued.isoformat() for row in depths):
                logging.warning("Нет глубин: %s", title)
        except Exception as error:
            logging.warning("Выпуск не разобран: %s: %s", title, error)
        print(f"[{number}/{len(bulletins)}] {title}", flush=True)
    _flag_daily_jumps(levels, "post", "level_cm")
    _flag_daily_jumps(depths, "section", "depth_cm")
    _write_csv(CACHE_DIR / "index.csv", ["date", "url", "sha256", "file"], indexes)
    _write_csv(CACHE_DIR / "levels_2026.csv", ["date", "river", "post", "level_cm", "level_bs_m", "source_file", "qc_flag"], levels)
    _write_csv(CACHE_DIR / "depths_2026.csv", ["date", "river", "section", "shoal", "depth_cm", "width_m", "source_file", "qc_flag", "censored"], depths)
    _write_csv(CACHE_DIR / "decade_forecast_2026.csv", ["issue_date", "decade_start", "decade_end", "river", "kind", "post_or_section", "value_cm", "source_file"], forecasts)
    _write_csv(CACHE_DIR / "bar_wind_forecast_2026.csv", ["issue_date", "target_date", "bar", "direction", "speed_min_ms", "speed_max_ms", "gust_min_ms", "gust_max_ms", "raw"], winds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    argparse.ArgumentParser(description=__doc__).parse_args()
    fetch_and_parse()
