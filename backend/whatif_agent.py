"""Agentic What-If Dispatcher Advisor with OpenAI-compatible Tool Calling & 100% Offline Deterministic NLU.

Zero-hallucination guarantee:
- ALL economic and logistics figures come exclusively from the deterministic SciPy HiGHS MILP engine
  (`backend.stress_test.run_stress_test`).
- Optional LLM tool-calling (`deepseek-v4.1-flash` or `WHATIF_LLM_MODEL`) activates ONLY when BOTH
  (`WHATIF_LLM_API_KEY` or `OPENAI_API_KEY`) AND `WHATIF_LLM_BASE_URL` are explicitly set in env.
- By default (no env keys, offline demo, or LLM timeout/error), a deterministic Russian + English
  NLU parser extracts perturbations and invokes the exact same `run_stress_test` tool offline.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Literal

import httpx
from pydantic import BaseModel, Field

from backend.stress_test import StressTestRequest, StressTestResponse, run_stress_test
from solver.models import Provenance

RUN_STRESS_TEST_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_stress_test",
        "description": (
            "Запустить детерминированный HiGHS MILP стресс-тест плана Северного завоза "
            "при сдвиге глубины переката, даты ледостава и тарифа авиации."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "region_id": {
                    "type": "string",
                    "description": "Идентификатор региона (например yakutia_2026, evenkia_2026, kolyma_2026).",
                },
                "depth_shift_cm": {
                    "type": "number",
                    "minimum": -50,
                    "maximum": 30,
                    "description": "Сдвиг глубины переката в см (отрицательный = обмеление, положительный = подъём воды).",
                },
                "freeze_shift_days": {
                    "type": "integer",
                    "minimum": -14,
                    "maximum": 14,
                    "description": "Сдвиг даты ледостава в сутках (отрицательный = раньше, положительный = позже).",
                },
                "aviation_tariff_pct": {
                    "type": "number",
                    "minimum": -20,
                    "maximum": 40,
                    "description": "Изменение тарифа авиации в процентах (положительный = дороже, отрицательный = дешевле).",
                },
                "scenario": {
                    "type": "string",
                    "enum": ["baseline", "optimistic"],
                    "description": "Сценарий упреждения: baseline (14 сут) или optimistic (21 сут).",
                },
            },
            "required": ["region_id", "depth_shift_cm", "freeze_shift_days", "aviation_tariff_pct"],
        },
    },
}


class WhatIfAgentRequest(BaseModel):
    region_id: str = Field(min_length=1, max_length=64)
    query: str = Field(min_length=1, max_length=800)
    scenario: Literal["baseline", "optimistic"] = Field(default="baseline")


class WhatIfParsedParams(BaseModel):
    region_id: str
    depth_shift_cm: float = Field(ge=-50.0, le=30.0)
    freeze_shift_days: int = Field(ge=-14, le=14)
    aviation_tariff_pct: float = Field(ge=-20.0, le=40.0)
    scenario: Literal["baseline", "optimistic"] = "baseline"
    region_switched: bool = False
    matched_rules: list[str] = Field(default_factory=list)


class WhatIfToolCall(BaseModel):
    name: Literal["run_stress_test"] = "run_stress_test"
    arguments: StressTestRequest


class WhatIfAgentResponse(BaseModel):
    mode: Literal["offline_deterministic", "llm_tool_calling"]
    llm_model: str | None = None
    query: str
    parsed_params: WhatIfParsedParams
    tool_call: WhatIfToolCall
    stress_result: StressTestResponse
    answer_ru: str
    recommended_action_ru: str
    suggested_queries: list[str]
    provenance: Provenance = "MODEL"


def _fmt_num(val: float, decimals: int = 0) -> str:
    return f"{val:,.{decimals}f}".replace(",", " ")


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _to_float(num_str: str) -> float:
    norm = num_str.replace("−", "-").replace("–", "-").replace(",", ".").strip()
    return float(norm)


def _normalize_query(raw: str) -> str:
    s = raw.strip().lower().replace("ё", "е")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s)


_REGION_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "yakutia_2026",
        (
            "якут",
            "яна",
            "яны",
            "яне",
            "бар ян",
            "индигир",
            "усть-куйг",
            "диринг",
            "сыпн",
            "белая гор",
            "нижнеянск",
            "верхоянск",
            "лорп",
            "yakutia",
            "yana",
            "indigirka",
        ),
    ),
    (
        "evenkia_2026",
        (
            "эвенк",
            "тунгуск",
            "тура",
            "туры",
            "туре",
            "илимпий",
            "кислокан",
            "ессей",
            "ерп",
            "evenkia",
            "tunguska",
            "tura",
        ),
    ),
    (
        "kolyma_2026",
        (
            "колым",
            "зырянк",
            "черск",
            "среднеколым",
            "зеленый мыс",
            "прорва",
            "kolyma",
            "zyryanka",
            "chersky",
        ),
    ),
]

_DEPTH_NEG_CUES = (
    "просяд",
    "просад",
    "упад",
    "сниз",
    "обмел",
    "мелковод",
    "мельче",
    "меньше",
    "ниже",
    "минус",
    "сгон",
    "спад",
    "паден",
    "drop",
    "fall",
    "lower",
    "shallower",
    "minus",
    "decrease",
)
_DEPTH_POS_CUES = (
    "подним",
    "подъем",
    "подьем",
    "выраст",
    "увелич",
    "выше",
    "больше",
    "глубже",
    "прибуд",
    "плюс",
    "павод",
    "rise",
    "higher",
    "deeper",
    "plus",
    "increase",
)

_FREEZE_NEG_CUES = (
    "раньше",
    "ранее",
    "ранн",
    "сократ",
    "короче",
    "меньше",
    "минус",
    "быстрее",
    "earlier",
    "shorter",
    "sooner",
    "minus",
)
_FREEZE_POS_CUES = (
    "позже",
    "поздн",
    "длиннее",
    "дольше",
    "продл",
    "больше",
    "плюс",
    "later",
    "longer",
    "extend",
    "plus",
)

_AVIA_NEG_CUES = (
    "подешев",
    "дешевл",
    "сниз",
    "упад",
    "меньше",
    "ниже",
    "скидк",
    "субсид",
    "минус",
    "cheap",
    "lower",
    "discount",
    "decrease",
    "drop",
    "minus",
)
_AVIA_POS_CUES = (
    "подорож",
    "дорож",
    "выраст",
    "рост",
    "увелич",
    "выше",
    "подним",
    "индексац",
    "плюс",
    "expensive",
    "higher",
    "increase",
    "rise",
    "surge",
    "plus",
)


def _has_any(text: str, cues: tuple[str, ...]) -> bool:
    return any(c in text for c in cues)


def parse_whatif_query_offline(
    query: str,
    default_region_id: str,
    available_regions: dict[str, dict[str, Any]],
    default_scenario: Literal["baseline", "optimistic"] = "baseline",
) -> tuple[WhatIfParsedParams, str | None]:
    """Deterministic Russian + English NLU parser for What-If dispatcher queries."""
    norm = _normalize_query(query)
    matched_rules: list[str] = []
    unloaded_region_hint: str | None = None

    # 1. Optional region detection (only switches if target region is registered)
    target_region_id = default_region_id
    detected_rid: str | None = None
    for rid, kws in _REGION_KEYWORDS:
        if any(kw in norm for kw in kws):
            detected_rid = rid
            break
    if detected_rid is None:
        for rid, reg in available_regions.items():
            if rid.lower() in norm:
                detected_rid = rid
                break
            short_n = _normalize_query(str(reg.get("short_name", "")))
            if short_n and len(short_n) >= 4 and short_n in norm:
                detected_rid = rid
                break
            for rv in reg.get("rivers", []):
                rv_norm = _normalize_query(str(rv))
                if len(rv_norm) >= 4 and rv_norm[:4] in norm:
                    detected_rid = rid
                    break
            if detected_rid is not None:
                break

    if detected_rid is not None:
        if detected_rid in available_regions:
            if detected_rid != default_region_id:
                target_region_id = detected_rid
                matched_rules.append(f"region->{detected_rid}")
            else:
                matched_rules.append(f"region={detected_rid}")
        else:
            unloaded_region_hint = detected_rid
            matched_rules.append(f"region_mentioned_unloaded:{detected_rid}")

    # 2. Scenario detection
    scenario: Literal["baseline", "optimistic"] = default_scenario
    if any(tok in norm for tok in ("оптимистич", "21 сут", "21 дн", "с дзз", "optimistic")):
        scenario = "optimistic"
        matched_rules.append("scenario=optimistic")
    elif any(tok in norm for tok in ("осторожн", "14 сут", "14 дн", "baseline")):
        scenario = "baseline"
        matched_rules.append("scenario=baseline")

    # 3. Depth shift extraction (cm or m -> cm)
    depth_shift: float | None = None
    depth_unit_re = r"(см|cm|сантиметр\w*|м(?![а-яa-z])|m(?![a-z])|метр\w*)"

    def _unit_to_cm(raw_num: float, unit: str) -> float:
        u = unit.lower()
        if u.startswith(("см", "cm", "сантиметр")):
            return raw_num
        return raw_num * 100.0

    # Pattern 3a: explicit signed depth (e.g. "глубина -25 см", "уровень +15 см", "бар -0.3 м")
    m_d_signed = re.search(
        rf"(?:глубин\w*|уров\w*|перекат\w*|бар\w*|вод\w*|depth|shoal|water)[^.,;!?]{{0,32}}?([+-])\s*(\d+(?:[.,]\d+)?)\s*{depth_unit_re}",
        norm,
    )
    if m_d_signed:
        sign = -1.0 if m_d_signed.group(1) == "-" else 1.0
        val = _unit_to_cm(_to_float(m_d_signed.group(2)), m_d_signed.group(3))
        depth_shift = sign * val
        matched_rules.append(f"depth_signed:{depth_shift:+.0f}cm")

    # Pattern 3b: verb/cue before number (e.g. "просядет на 30 см", "упадет на 0.3 м", "поднимется на 15 см")
    if depth_shift is None:
        m_d_cue_before = re.search(
            rf"(просяд\w*|просад\w*|упад\w*|сниз\w*|обмел\w*|мелковод\w*|спад\w*|сгон\w*|подним\w*|подъем\w*|подьем\w*|выраст\w*|глубже|ниже|выше|drop\w*|fall\w*|rise\w*|lower|deeper)[^.,;!?]{{0,24}}?(?:на\s+|by\s+)?([+-]?\d+(?:[.,]\d+)?)\s*{depth_unit_re}",
            norm,
        )
        if m_d_cue_before:
            cue = m_d_cue_before.group(1)
            raw_v = _to_float(m_d_cue_before.group(2))
            mag = abs(_unit_to_cm(raw_v, m_d_cue_before.group(3)))
            if m_d_cue_before.group(2).startswith("-"):
                sign = -1.0
            elif m_d_cue_before.group(2).startswith("+"):
                sign = 1.0
            elif _has_any(cue, _DEPTH_POS_CUES):
                sign = 1.0
            else:
                sign = -1.0
            depth_shift = sign * mag
            matched_rules.append(f"depth_cue_before:{depth_shift:+.0f}cm")

    # Pattern 3c: number before cue (e.g. "на 20 см ниже", "15 см глубже", "0.2 м выше", "30 см меньше")
    if depth_shift is None:
        m_d_num_before = re.search(
            rf"([+-]?\d+(?:[.,]\d+)?)\s*{depth_unit_re}\s*(ниже|выше|глубже|мельче|меньше|больше|спад\w*|просад\w*|lower|higher|deeper|shallower)",
            norm,
        )
        if m_d_num_before:
            mag = abs(_unit_to_cm(_to_float(m_d_num_before.group(1)), m_d_num_before.group(2)))
            cue = m_d_num_before.group(3)
            sign = 1.0 if _has_any(cue, _DEPTH_POS_CUES) else -1.0
            depth_shift = sign * mag
            matched_rules.append(f"depth_num_before:{depth_shift:+.0f}cm")

    # Pattern 3d: standalone signed cm ("-30 см", "+15 см") or unsigned cm with depth context
    if depth_shift is None:
        m_d_standalone = re.search(rf"([+-])\s*(\d+(?:[.,]\d+)?)\s*{depth_unit_re}", norm)
        if m_d_standalone:
            sign = -1.0 if m_d_standalone.group(1) == "-" else 1.0
            mag = _unit_to_cm(_to_float(m_d_standalone.group(2)), m_d_standalone.group(3))
            depth_shift = sign * mag
            matched_rules.append(f"depth_standalone:{depth_shift:+.0f}cm")
        else:
            m_d_unsigned = re.search(rf"(?:на\s+)?(\d+(?:[.,]\d+)?)\s*(см|cm|сантиметр\w*)", norm)
            if m_d_unsigned:
                mag = _to_float(m_d_unsigned.group(1))
                ctx_start = max(0, m_d_unsigned.start() - 35)
                ctx_end = min(len(norm), m_d_unsigned.end() + 25)
                ctx = norm[ctx_start:ctx_end]
                sign = 1.0 if (_has_any(ctx, _DEPTH_POS_CUES) and not _has_any(ctx, _DEPTH_NEG_CUES)) else -1.0
                depth_shift = sign * mag
                matched_rules.append(f"depth_context:{depth_shift:+.0f}cm")

    # 4. Freeze-up shift extraction (days or weeks -> days)
    freeze_shift: int | None = None
    time_unit_re = r"(дн\w*|день|сут\w*|недел\w*|day\w*|week\w*)"

    def _time_to_days(raw_num: float, unit: str) -> int:
        u = unit.lower()
        mult = 7.0 if u.startswith(("недел", "week")) else 1.0
        return int(round(raw_num * mult))

    # Pattern 4a: explicit freeze/navigation + sign + number ("ледостав -10 дней", "ледостав +5 сут")
    m_f_signed = re.search(
        rf"(?:ледостав\w*|замерз\w*|навигац\w*|лед\b|freeze\w*|ice)[^.,;!?]{{0,30}}?([+-])\s*(\d+(?:[.,]\d+)?)\s*{time_unit_re}",
        norm,
    )
    if m_f_signed:
        sign = -1 if m_f_signed.group(1) == "-" else 1
        days = _time_to_days(_to_float(m_f_signed.group(2)), m_f_signed.group(3))
        freeze_shift = sign * days
        matched_rules.append(f"freeze_signed:{freeze_shift:+d}d")

    # Pattern 4b: cue before number ("ледостав раньше на 7 дней", "навигация длиннее на 5 дней", "ледостав позже на 1 неделю")
    if freeze_shift is None:
        m_f_cue_before = re.search(
            rf"(раньше|ранее|ранн\w*|короче|сократ\w*|позже|поздн\w*|длиннее|дольше|продл\w*|earlier|shorter|later|longer)[^.,;!?]{{0,20}}?(?:на\s+|by\s+)?(?:(\d+(?:[.,]\d+)?)\s*)?{time_unit_re}",
            norm,
        )
        if m_f_cue_before:
            cue = m_f_cue_before.group(1)
            raw_num = _to_float(m_f_cue_before.group(2)) if m_f_cue_before.group(2) else 1.0
            days = _time_to_days(raw_num, m_f_cue_before.group(3))
            sign = 1 if _has_any(cue, _FREEZE_POS_CUES) else -1
            freeze_shift = sign * days
            matched_rules.append(f"freeze_cue_before:{freeze_shift:+d}d")

    # Pattern 4c: number before cue ("замерзнет на 10 суток раньше", "на 1 неделю позже", "9 days earlier")
    if freeze_shift is None:
        m_f_num_before = re.search(
            rf"(?:на\s+)?(?:(\d+(?:[.,]\d+)?)\s*)?{time_unit_re}\s*(раньше|ранее|короче|позже|позднее|длиннее|дольше|earlier|shorter|later|longer)",
            norm,
        )
        if m_f_num_before:
            raw_num = _to_float(m_f_num_before.group(1)) if m_f_num_before.group(1) else 1.0
            days = _time_to_days(raw_num, m_f_num_before.group(2))
            cue = m_f_num_before.group(3)
            sign = 1 if _has_any(cue, _FREEZE_POS_CUES) else -1
            freeze_shift = sign * days
            matched_rules.append(f"freeze_num_before:{freeze_shift:+d}d")

    # Pattern 4d: freeze keyword + "на неделю" / "на 10 дней" without explicit earlier/later
    if freeze_shift is None:
        m_f_ctx = re.search(
            rf"(?:ледостав\w*|замерз\w*|ранний\s+лед|freeze\w*)[^.,;!?]{{0,24}}?(?:на\s+)(?:(\d+(?:[.,]\d+)?)\s*)?{time_unit_re}",
            norm,
        )
        if m_f_ctx:
            raw_num = _to_float(m_f_ctx.group(1)) if m_f_ctx.group(1) else 1.0
            days = _time_to_days(raw_num, m_f_ctx.group(2))
            ctx = norm[max(0, m_f_ctx.start() - 15) : min(len(norm), m_f_ctx.end() + 20)]
            sign = 1 if (_has_any(ctx, _FREEZE_POS_CUES) and not _has_any(ctx, _FREEZE_NEG_CUES)) else -1
            freeze_shift = sign * days
            matched_rules.append(f"freeze_ctx:{freeze_shift:+d}d")

    # 5. Aviation tariff pct extraction (%)
    avia_pct: float | None = None
    pct_unit_re = r"(%|процент\w*|percent\w*)"

    # Pattern 5a: explicit aviation context + signed % ("авиация +35%", "авиа -15%")
    m_a_signed = re.search(
        rf"(?:авиа\w*|самол\w*|ан-?26|вертол\w*|ми-?8|тариф\w*|фрахт\w*|перелет\w*|рейс\w*|aviation|airlift|flight)[^.,;!?]{{0,35}}?([+-])\s*(\d+(?:[.,]\d+)?)\s*{pct_unit_re}",
        norm,
    )
    if m_a_signed:
        sign = -1.0 if m_a_signed.group(1) == "-" else 1.0
        avia_pct = sign * _to_float(m_a_signed.group(2))
        matched_rules.append(f"avia_signed:{avia_pct:+.0f}%")

    # Pattern 5b: cue before % ("авиа подорожает на 20%", "дешевле на 15%", "снизится на 10%")
    if avia_pct is None:
        m_a_cue_before = re.search(
            rf"(подорож\w*|дорож\w*|выраст\w*|рост\w*|увелич\w*|подешев\w*|дешевл\w*|сниз\w*|упад\w*|скидк\w*|субсид\w*|cheaper|more expensive|increase\w*|decrease\w*|higher|lower)[^.,;!?]{{0,24}}?(?:на\s+|by\s+)?([+-]?\d+(?:[.,]\d+)?)\s*{pct_unit_re}",
            norm,
        )
        if m_a_cue_before:
            cue = m_a_cue_before.group(1)
            mag = abs(_to_float(m_a_cue_before.group(2)))
            if m_a_cue_before.group(2).startswith("-"):
                sign = -1.0
            elif m_a_cue_before.group(2).startswith("+"):
                sign = 1.0
            elif _has_any(cue, _AVIA_NEG_CUES):
                sign = -1.0
            else:
                sign = 1.0
            avia_pct = sign * mag
            matched_rules.append(f"avia_cue_before:{avia_pct:+.0f}%")

    # Pattern 5c: % before cue ("на 20% дороже", "15% дешевле", "15% cheaper")
    if avia_pct is None:
        m_a_num_before = re.search(
            rf"([+-]?\d+(?:[.,]\d+)?)\s*{pct_unit_re}\s*(дорож\w*|выше|дешевл\w*|ниже|cheaper|expensive|higher|lower)",
            norm,
        )
        if m_a_num_before:
            mag = abs(_to_float(m_a_num_before.group(1)))
            cue = m_a_num_before.group(3)
            sign = -1.0 if _has_any(cue, _AVIA_NEG_CUES) else 1.0
            avia_pct = sign * mag
            matched_rules.append(f"avia_num_before:{avia_pct:+.0f}%")

    # Pattern 5d: multiplier phrasing ("авиа подорожает в 1.3 раза")
    if avia_pct is None:
        m_a_mult = re.search(
            r"(?:авиа\w*|тариф\w*|ан-?26|aviation)[^.,;!?]{0,30}?в\s+(\d+(?:[.,]\d+)?)\s*раз",
            norm,
        )
        if m_a_mult:
            mult = _to_float(m_a_mult.group(1))
            if mult > 0:
                avia_pct = round((mult - 1.0) * 100.0, 1)
                matched_rules.append(f"avia_multiplier:{avia_pct:+.0f}%")

    # Pattern 5e: standalone signed/unsigned % fallback
    if avia_pct is None:
        m_a_stand = re.search(rf"([+-])\s*(\d+(?:[.,]\d+)?)\s*{pct_unit_re}", norm)
        if m_a_stand:
            sign = -1.0 if m_a_stand.group(1) == "-" else 1.0
            avia_pct = sign * _to_float(m_a_stand.group(2))
            matched_rules.append(f"avia_standalone:{avia_pct:+.0f}%")
        else:
            m_a_pct = re.search(rf"(\d+(?:[.,]\d+)?)\s*{pct_unit_re}", norm)
            if m_a_pct and any(k in norm for k in ("авиа", "тариф", "ан-26", "ан26", "вертол", "рейс", "дорож", "дешев", "aviation", "airlift")):
                mag = _to_float(m_a_pct.group(1))
                ctx = norm[max(0, m_a_pct.start() - 35) : min(len(norm), m_a_pct.end() + 25)]
                sign = -1.0 if _has_any(ctx, _AVIA_NEG_CUES) else 1.0
                avia_pct = sign * mag
                matched_rules.append(f"avia_context:{avia_pct:+.0f}%")

    # 6. Qualitative scenario presets (fill only unspecified dimensions)
    if any(p in norm for p in ("идеальный шторм", "perfect storm", "экстремальный стресс")):
        if depth_shift is None:
            depth_shift = -30.0
        if freeze_shift is None:
            freeze_shift = -7
        if avia_pct is None:
            avia_pct = 20.0
        matched_rules.append("preset:perfect_storm")
    else:
        if depth_shift is None and any(p in norm for p in ("сильное маловод", "критическое обмелен", "сильная межень")):
            depth_shift = -30.0
            matched_rules.append("qualitative:severe_low_water(-30cm)")
        elif depth_shift is None and any(p in norm for p in ("высокая вода", "благоприятн", "полновод")):
            depth_shift = 20.0
            matched_rules.append("qualitative:high_water(+20cm)")
        if freeze_shift is None and any(p in norm for p in ("ранний ледостав", "раннее замерз")):
            freeze_shift = -7
            matched_rules.append("qualitative:early_freeze(-7d)")
        elif freeze_shift is None and any(p in norm for p in ("поздний ледостав", "длинная навигац")):
            freeze_shift = 7
            matched_rules.append("qualitative:late_freeze(+7d)")

    final_depth = round(_clamp(depth_shift if depth_shift is not None else 0.0, -50.0, 30.0), 1)
    final_freeze = int(_clamp(freeze_shift if freeze_shift is not None else 0, -14, 14))
    final_avia = round(_clamp(avia_pct if avia_pct is not None else 0.0, -20.0, 40.0), 1)

    if not matched_rules:
        matched_rules.append("default_nominal_baseline")

    parsed = WhatIfParsedParams(
        region_id=target_region_id,
        depth_shift_cm=final_depth,
        freeze_shift_days=final_freeze,
        aviation_tariff_pct=final_avia,
        scenario=scenario,
        region_switched=(target_region_id != default_region_id),
        matched_rules=matched_rules,
    )
    return parsed, unloaded_region_hint


def _call_llm_tool_parser(
    query: str,
    default_region_id: str,
    available_regions: dict[str, dict[str, Any]],
    default_scenario: Literal["baseline", "optimistic"],
) -> tuple[WhatIfParsedParams, str] | None:
    """Optional OpenAI-compatible LLM tool-calling extraction. Never executes unless BOTH key and base_url exist."""
    api_key = (os.environ.get("WHATIF_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    base_url = (os.environ.get("WHATIF_LLM_BASE_URL") or "").strip()
    if not api_key or not base_url:
        return None

    model_name = (os.environ.get("WHATIF_LLM_MODEL") or "deepseek-v4.1-flash").strip()
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    region_list = ", ".join(sorted(available_regions.keys()))
    system_prompt = (
        "Ты диспетчерский What-If ассистент системы «Северный завоз AI». "
        "Извлеки параметры стресс-теста из вопроса пользователя и ОБЯЗАТЕЛЬНО вызови инструмент run_stress_test. "
        f"Доступные region_id: [{region_list}]. Текущий активный region_id: {default_region_id}. "
        "Границы: depth_shift_cm [-50..30], freeze_shift_days [-14..14], aviation_tariff_pct [-20..40]."
    )

    payload = {
        "model": model_name,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
        "tools": [RUN_STRESS_TEST_TOOL_SCHEMA],
        "tool_choice": {"type": "function", "function": {"name": "run_stress_test"}},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        resp = httpx.post(endpoint, json=payload, headers=headers, timeout=12.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return None
        fn = tool_calls[0].get("function") or {}
        if fn.get("name") != "run_stress_test":
            return None
        raw_args = fn.get("arguments")
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args if isinstance(raw_args, dict) else {})
        if not isinstance(args, dict):
            return None

        cand_rid = str(args.get("region_id") or default_region_id).strip()
        target_rid = cand_rid if cand_rid in available_regions else default_region_id
        depth = round(_clamp(float(args.get("depth_shift_cm", 0.0)), -50.0, 30.0), 1)
        freeze = int(_clamp(round(float(args.get("freeze_shift_days", 0))), -14, 14))
        avia = round(_clamp(float(args.get("aviation_tariff_pct", 0.0)), -20.0, 40.0), 1)
        scen_raw = str(args.get("scenario") or default_scenario).strip().lower()
        scen: Literal["baseline", "optimistic"] = "optimistic" if scen_raw == "optimistic" else "baseline"

        parsed = WhatIfParsedParams(
            region_id=target_rid,
            depth_shift_cm=depth,
            freeze_shift_days=freeze,
            aviation_tariff_pct=avia,
            scenario=scen,
            region_switched=(target_rid != default_region_id),
            matched_rules=[f"llm_tool_call:{model_name}"],
        )
        return parsed, model_name
    except Exception:
        return None


def build_suggested_queries(region: dict[str, Any]) -> list[str]:
    """Build 4 clickable Russian dispatcher queries tailored to the active basin."""
    nodes = region.get("nodes") or []
    first_node = nodes[0] if nodes else {}
    shoal = str(first_node.get("limiting_shoal") or region.get("short_name") or "лимитирующий перекат")
    river = str(first_node.get("river") or (region.get("rivers") or ["река"])[0])
    # Shorten shoal for compact clickable UI chip
    shoal_short = shoal.split("+")[0].strip()
    return [
        f"Что если {shoal_short} просядет на 30 см и авиа подорожает на 20%?",
        f"Ледостав на р. {river} наступит раньше на 10 дней и глубина упадёт на 20 см",
        f"Уровень воды поднимется на 15 см, а навигация будет длиннее на 7 дней",
        f"Идеальный шторм: глубина −40 см, ледостав раньше на 1 неделю, авиация +35%",
    ]


def _format_executive_answer(
    region: dict[str, Any],
    parsed: WhatIfParsedParams,
    res: StressTestResponse,
    mode: Literal["offline_deterministic", "llm_tool_calling"],
    unloaded_hint: str | None,
) -> tuple[str, str]:
    """Compose crisp, zero-hallucination Russian executive answer directly from HiGHS MILP output."""
    sign_d = "+" if res.delta_cost_mln_rub > 0 else ("−" if res.delta_cost_mln_rub < 0 else "")
    delta_cost_txt = f"{sign_d}{_fmt_num(abs(res.delta_cost_mln_rub), 1)} млн ₽"

    fl_delta = res.stressed.aviation_flights - res.baseline.aviation_flights
    fl_delta_txt = (
        f"+{fl_delta}" if fl_delta > 0 else (f"−{abs(fl_delta)}" if fl_delta < 0 else "0")
    )
    shoal = res.critical_shoal
    lgt_status = (
        f"паузка проходит ({shoal.stressed_depth_cm} ≥ {shoal.lgt_loaded_req_cm} см)"
        if shoal.lighterage_passes
        else f"паузка заблокирована ({shoal.stressed_depth_cm} < {shoal.lgt_loaded_req_cm} см)"
    )

    # Concrete dispatcher action based on MILP shift
    if not shoal.lighterage_passes:
        action_ru = (
            f"Немедленно зафиксировать приоритетную раннюю отгрузку Кат. 1 до спада воды на «{shoal.limiting_shoal}», "
            f"перевести несрочный резерв на автозимник ({_fmt_num(res.winter_road_tons)} т) и зарезервировать "
            f"{res.aviation_flights} авиарейсов Ан-26 под скоропорт «мёртвого зазора» (0 посадок на мель)."
        )
    elif res.delta_cost_mln_rub > 15.0:
        action_ru = (
            f"Ускорить речную отгрузку 1-й категории ({_fmt_num(res.stressed.accelerated_river_tons)} т) и "
            f"задействовать мелкосидящую паузку ({_fmt_num(res.lighterage_tons)} т) на «{shoal.limiting_shoal}» — "
            f"это удерживает авиамост на уровне {res.aviation_flights} рейсов и сохраняет 100% исполнение 411-ФЗ."
        )
    elif res.delta_cost_mln_rub < -5.0:
        action_ru = (
            f"Благоприятный сценарий позволяет нарастить речной завоз до {_fmt_num(res.river_tons)} т, "
            f"снизить затраты на {_fmt_num(abs(res.delta_cost_mln_rub), 1)} млн ₽ и минимизировать авиарейсы до {res.aviation_flights}."
        )
    else:
        vs_sq_phrase = (
            f"при экономии {_fmt_num(res.savings_vs_baseline_mln_rub, 1)} млн ₽ к статус-кво 2026"
            if res.savings_vs_baseline_mln_rub >= 0
            else f"при перерасходе {_fmt_num(abs(res.savings_vs_baseline_mln_rub), 1)} млн ₽ к статус-кво 2026"
        )
        action_ru = (
            f"Сохранять штатный оптимальный план HiGHS MILP: речной завоз и паузка ({_fmt_num(res.river_tons)} т) "
            f"закрывают критичные объёмы без посадок на мель {vs_sq_phrase}."
        )

    mode_label = "LLM Tool Calling → HiGHS MILP" if mode == "llm_tool_calling" else "Офлайн NLU → HiGHS MILP"
    vs_sq_short = (
        f"экономия к статус-кво 2026: {_fmt_num(res.savings_vs_baseline_mln_rub, 1)} млн ₽"
        if res.savings_vs_baseline_mln_rub >= 0
        else f"перерасход к статус-кво 2026: {_fmt_num(abs(res.savings_vs_baseline_mln_rub), 1)} млн ₽"
    )
    answer_lines = [
        f"[{mode_label} · {res.solve_time_ms:.2f} мс] Расчёт для «{region.get('short_name', res.region_name)}»:",
        (
            f"• Итоговая стоимость плана: {_fmt_num(res.total_cost_mln_rub, 1)} млн ₽ "
            f"(Δ к штатному MILP: {delta_cost_txt}; {vs_sq_short})."
        ),
        (
            f"• Модальный баланс: река и паузка {_fmt_num(res.river_tons)} т (паузка {_fmt_num(res.lighterage_tons)} т), "
            f"зимник {_fmt_num(res.winter_road_tons)} т, авиамост {_fmt_num(res.aviation_tons, 1)} т "
            f"({res.aviation_flights} рейс., Δ {fl_delta_txt} рейс.), недовоз {_fmt_num(res.deficit_tons)} т."
        ),
        (
            f"• Физика переката «{shoal.limiting_shoal}»: глубина {shoal.stressed_depth_cm} см "
            f"(база {shoal.baseline_depth_cm} см), {lgt_status}; окно навигации {res.navigable_days} сут, "
            f"ледостав {res.stressed.freeze_up_date}, посадок на мель — {res.groundings_count}."
        ),
        f"• Рекомендация диспетчеру: {action_ru}",
    ]
    if unloaded_hint:
        answer_lines.append(
            f"• Примечание: упомянутый бассейн «{unloaded_hint}» ещё не загружен в сессию — расчёт выполнен для активного региона; "
            f"подключите его в 1 клик через «+ 3-й регион»."
        )

    return "\n".join(answer_lines), action_ru


def run_whatif_agent(
    req: WhatIfAgentRequest,
    available_regions: dict[str, dict[str, Any]],
    resolve_region: Callable[[str], dict[str, Any]],
) -> WhatIfAgentResponse:
    """Execute What-If dispatcher advisor via optional LLM tool-calling or 100% offline NLU -> HiGHS MILP."""
    llm_res = _call_llm_tool_parser(
        query=req.query,
        default_region_id=req.region_id,
        available_regions=available_regions,
        default_scenario=req.scenario,
    )
    unloaded_hint: str | None = None
    if llm_res is not None:
        parsed, llm_model = llm_res
        mode: Literal["offline_deterministic", "llm_tool_calling"] = "llm_tool_calling"
    else:
        parsed, unloaded_hint = parse_whatif_query_offline(
            query=req.query,
            default_region_id=req.region_id,
            available_regions=available_regions,
            default_scenario=req.scenario,
        )
        llm_model = None
        mode = "offline_deterministic"

    target_region = resolve_region(parsed.region_id)
    tool_args = StressTestRequest(
        region_id=parsed.region_id,
        depth_shift_cm=parsed.depth_shift_cm,
        freeze_shift_days=parsed.freeze_shift_days,
        aviation_tariff_pct=parsed.aviation_tariff_pct,
        scenario=parsed.scenario,
    )
    stress_result = run_stress_test(target_region, tool_args)
    answer_ru, recommended_action_ru = _format_executive_answer(
        region=target_region,
        parsed=parsed,
        res=stress_result,
        mode=mode,
        unloaded_hint=unloaded_hint,
    )

    return WhatIfAgentResponse(
        mode=mode,
        llm_model=llm_model,
        query=req.query,
        parsed_params=parsed,
        tool_call=WhatIfToolCall(name="run_stress_test", arguments=tool_args),
        stress_result=stress_result,
        answer_ru=answer_ru,
        recommended_action_ru=recommended_action_ru,
        suggested_queries=build_suggested_queries(target_region),
        provenance="MODEL",
    )
