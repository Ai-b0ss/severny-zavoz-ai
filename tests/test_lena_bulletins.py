import csv
import subprocess
import sys
from pathlib import Path

import pytest

from ml.fetch_lena_bulletins import (
    CACHE_DIR,
    SECTION_ALIASES,
    _flag_daily_jumps,
    _match_river,
    normalize_text,
    parse_bar_wind,
    parse_decade_forecast,
    parse_depths,
    parse_levels,
)

FIXTURES = Path(__file__).parent / "fixtures/lena_bulletins"


def test_text_parser_imports_without_pdf_reader() -> None:
    check = """
import sys
sys.modules['pypdf'] = None
from ml.fetch_lena_bulletins import fetch_and_parse, parse_depths

assert parse_depths('ГЛУБИНЫ река Яна Уэдей - залив Янский прорезь свыше 300 / 50')[0]['depth_cm'] == 300
try:
    fetch_and_parse()
except RuntimeError as error:
    assert 'ml/requirements-train.txt' in str(error)
else:
    raise AssertionError('Ожидалась ошибка о недостающем pypdf')
"""
    subprocess.run([sys.executable, "-c", check], cwd=FIXTURES.parents[2], check=True)


@pytest.mark.parametrize(
    ("day", "expected_levels", "expected_depths", "expected_forecast"),
    [
        (
            "2026-08-25",
            {"Яна": {"Верхоянск": 655, "Батагай": 669, "Сайды": 819, "Усть-Куйга": 691,
                     "Юбилейный": 719, "Нижнеянск": 182},
             "Индигирка": {"Усть-Нера": 350, "Хонуу": 375, "Белая Гора": 962, "Чокурдах": 700}},
            {"Яна": {"Батагай – у.р. Адыча": (190, 30), "у.р. Адыча – Усть-Куйга": (160, 40),
                     "Усть-Куйга – Северный": (310, 50), "Северный – Нижнеянск": (300, 50),
                     "Нижнеянск – Уэдей": (350, 60), "Уэдей – залив Янский": (340, 60)},
             "Индигирка": {"Крест Майор – Белая Гора": (280, 20), "Белая Гора – Чокурдах": (410, 50),
                            "Чокурдах – в/п Немков": (400, 50),
                            "в/п Немков – Восточно-Сибирское море": (245, 50)}},
            {"Яна": {"level": {"Батагай": 530, "Сайды": 710, "Усть-Куйга": 530,
                               "Юбилейный": 510, "Нижнеянск": 100},
                     "depth": {"Батагай – у.р. Адыча": 120, "у.р. Адыча – Усть-Куйга": 130,
                               "Усть-Куйга – Северный": 190, "Северный – Нижнеянск": 190}},
             "Индигирка": {"level": {"Белая Гора": 820},
                            "depth": {"Белая Гора – Чокурдах": 380, "Чокурдах – в/п Немков": 380}}},
        ),
        (
            "2026-09-05",
            {"Яна": {"Верхоянск": 419, "Батагай": 438, "Сайды": 676, "Усть-Куйга": 504,
                     "Юбилейный": 532, "Нижнеянск": 65},
             "Индигирка": {"Усть-Нера": 235, "Хонуу": 242, "Белая Гора": 689, "Чокурдах": 692}},
            {"Яна": {"Батагай – у.р. Адыча": (115, 30), "у.р. Адыча – Усть-Куйга": (105, 40),
                     "Усть-Куйга – Северный": (190, 50), "Северный – Нижнеянск": (190, 40),
                     "Нижнеянск – Уэдей": (290, 60), "Уэдей – залив Янский": (230, 60)},
             "Индигирка": {"Крест Майор – Белая Гора": (160, 20), "Белая Гора – Чокурдах": (350, 50),
                            "Чокурдах – в/п Немков": (400, 50),
                            "в/п Немков – Восточно-Сибирское море": (180, 50)}},
            {"Яна": {"level": {"Батагай": 460, "Сайды": 675, "Усть-Куйга": 515,
                               "Юбилейный": 530, "Нижнеянск": 95},
                     "depth": {"Батагай – у.р. Адыча": 110, "у.р. Адыча – Усть-Куйга": 110,
                               "Усть-Куйга – Северный": 190, "Северный – Нижнеянск": 190}},
             "Индигирка": {"level": {"Белая Гора": 720},
                            "depth": {"Белая Гора – Чокурдах": 290, "Чокурдах – в/п Немков": 250}}},
        ),
    ],
)
def test_yana_and_indigirka_values(
    day: str,
    expected_levels: dict[str, dict[str, int]],
    expected_depths: dict[str, dict[str, tuple[int, int]]],
    expected_forecast: dict[str, dict[str, dict[str, int]]],
) -> None:
    text = (FIXTURES / f"{day}.txt").read_text()
    levels = parse_levels(text)
    depths = parse_depths(text)
    forecast = parse_decade_forecast(text)
    for river, posts in expected_levels.items():
        assert {row["post"]: row["level_cm"] for row in levels
                if row["river"] == river and row["level_cm"] is not None} == posts
    for river, sections in expected_depths.items():
        assert {row["section"]: (row["depth_cm"], row["width_m"]) for row in depths
                if row["river"] == river} == sections
    for river, kinds in expected_forecast.items():
        for kind, values in kinds.items():
            assert {row["post_or_section"]: row["value_cm"] for row in forecast
                    if row["river"] == river and row["kind"] == kind} == values
    avp = {(row["river"], row["post"]): row["level_bs_m"] for row in levels if row["level_bs_m"] is not None}
    assert avp[("Яна", "АВП (Юэдей)")] == (0.52 if day.endswith("08-25") else -0.58)
    assert avp[("Индигирка", "АВП (Немков)")] == (0.70 if day.endswith("08-25") else 0.05)


def test_wind_and_ocr() -> None:
    text = (FIXTURES / "2026-09-05.txt").read_text()
    assert "05.09.2026" in normalize_text(text)
    rows = parse_bar_wind(text)
    assert len(rows) == 4
    assert [(row["bar"], row["target_date"], row["speed_min_ms"], row["speed_max_ms"])
            for row in rows] == [
                ("Яна", "2026-09-06", 3, 8), ("Яна", "2026-09-07", 6, 11),
                ("Индигирка", "2026-09-06", 3, 8), ("Индигирка", "2026-09-07", 3, 8),
            ]
    assert rows[-1]["gust_min_ms"] == 9
    assert rows[-1]["gust_max_ms"] == 14


def test_corrupt_headings_and_river_names() -> None:
    assert normalize_text("Чокурлах 'l20") == "Чокурдах 720"
    text = (
        "РЕЧ-22 север 24.06.2026 УРОВНИ рска Я11а Нижнеянск184 "
        "рска И11дигирка Белая ГОра 1038 ГJlУБШЫ рска Я11а "
        "Батагай - у.р. Адьна Средний Пекарь 250 / 30 "
        "рска И11дигирка Белая ГОра - Чокурдах свь1ше 400 / 50 "
        "В11има11ис судоводители! река Яна На участке Батагай - у.р. Адыча 100 / 20"
    )
    assert len(parse_depths(text)) == 2
    assert parse_depths(text)[0]["depth_cm"] == 250
    assert parse_depths(text)[1]["depth_cm"] == 400
    assert {row["post"]: row["level_cm"] for row in parse_levels(text)} == {
        "Нижнеянск": 184, "Белая Гора": 1038,
    }


def test_ocr_river_switch_on_22_september() -> None:
    rows = parse_depths((FIXTURES / "2026-09-22.txt").read_text())
    assert any(row["river"] == "Колыма" and row["section"] == "Верхний Сеймчан – Ороек"
               and row["shoal"] == "Нижний Сеймчанский" and row["depth_cm"] == 70 for row in rows)
    assert any(row["river"] == "Индигирка" and row["shoal"] == "Сыпной Яр" for row in rows)
    kolyma_shoals = {row["shoal"] for row in rows if row["river"] == "Колыма" and row["shoal"]}
    assert not kolyma_shoals.intersection(row["shoal"] for row in rows if row["river"] == "Индигирка")
    assert all(row["section"] in SECTION_ALIASES.values() for row in rows)


def test_censored_depth_and_isolated_jump() -> None:
    text = "ГЛУБИНЫ река Яна Уэдей - залив Янский прорезь свыше 300 / 50"
    assert parse_depths(text)[0]["censored"] == "gt"
    rows = [
        {"date": f"2026-09-{day:02d}", "river": "Яна", "section": "Уэдей – залив Янский", "depth_cm": value}
        for day, value in ((20, 300), (21, 100), (22, 310))
    ]
    _flag_daily_jumps(rows, "section", "depth_cm")
    assert [row["qc_flag"] for row in rows] == ["", "isolated_jump_gt_120cm", "unconfirmed_jump_gt_120cm"]


def test_unknown_section_is_not_attached_to_previous() -> None:
    text = (
        "ГЛУБИНЫ река Индигирка Белая Гора - Чокурдах Сыпной Яр 180 / 20 "
        "Неизвестный плес - Другая точка Мелкий 90 / 20 "
        "Верхний Сеймчан - Ороек Нижний Сеймчанский 70 / 30"
    )
    rows = parse_depths(text)
    assert [(row["river"], row["shoal"], row["depth_cm"]) for row in rows] == [
        ("Индигирка", "Сыпной Яр", 180), ("Колыма", "Нижний Сеймчанский", 70),
    ]


def test_full_season_has_no_kolyma_shoals_on_indigirka() -> None:
    with (CACHE_DIR / "depths_2026.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    kolyma_shoals = {row["shoal"] for row in rows if row["river"] == "Колыма" and row["shoal"]}
    assert not kolyma_shoals.intersection(row["shoal"] for row in rows if row["river"] == "Индигирка")
    assert all(row["section"] in SECTION_ALIASES.values() for row in rows)
    assert all(row["censored"] in ("", "gt") for row in rows)
    assert any(row["censored"] == "gt" for row in rows)
    assert _match_river("Коjlыма") == "Колыма"
    assert _match_river("Малый Анюй") == "Малый Анюй"
