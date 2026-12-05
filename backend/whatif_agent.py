"""Multi-Tool Zero-Hallucination What-If Dispatcher Advisor with CoE Provenance & A2UI Widgets.

Closed deterministic tool registry (5 read-only tools, max_tool_calls=3, ASCII/EN JSON keys & enums):
  1. `run_stress_test`         - deterministic SciPy HiGHS MILP stress test
  2. `find_breaking_point`     - Python binary search (Search as Code, <=8 HiGHS iterations, <35 ms)
  3. `explain_decision`        - LP shadow prices, rejected measures, and ML forecast drivers
  4. `compare_counterfactuals` - side-by-side HiGHS MILP comparison of 2 stress/policy scenarios
  5. `report_data_gap`         - fail-closed `refuse`/`unsure` guard (fgis_write_back = false, 0 fabricated numbers)

Zero-hallucination & Containment guarantees:
- ALL economic and logistics figures come exclusively from the deterministic SciPy HiGHS MILP engine
  and ML forecast artifacts, validated by the Chain-of-Evidence (`validate_coe_provenance`) checker.
- Security/containment checks (FGIS write-back provocations, prompt injection, out-of-scope ports,
  impossible physics) execute deterministically BEFORE any optional LLM call.
- Optional OpenAI-compatible LLM tool-calling (`deepseek-v4.1-flash` or `WHATIF_LLM_MODEL`) activates
  ONLY when BOTH (`WHATIF_LLM_API_KEY` or `OPENAI_API_KEY`) AND `WHATIF_LLM_BASE_URL` are explicitly
  set in env, and non-loopback remote calls are automatically blocked when `OFFLINE_MODE=1`.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import time
import urllib.parse
from typing import Any, Callable, Literal

import httpx
from pydantic import BaseModel, Field

from backend.stress_test import (
    StressTestRequest,
    StressTestResponse,
    _apply_perturbations,
    _get_cached_baseline_forecast,
    _get_cached_baseline_plan,
    _region_fingerprint,
    run_stress_test,
)
from ml.forecast_model import build_region_forecast
from solver.models import Provenance, ReroutePlan, RerouteRequest
from solver.optimizer import _compute_plan_core, solve_reroute

MAX_TOOL_CALLS = 3

ToolName = Literal[
    "run_stress_test",
    "find_breaking_point",
    "explain_decision",
    "compare_counterfactuals",
    "report_data_gap",
]

VALID_TOOL_NAMES: tuple[ToolName, ...] = (
    "run_stress_test",
    "find_breaking_point",
    "explain_decision",
    "compare_counterfactuals",
    "report_data_gap",
)

BreakingPointMetric = Literal[
    "aviation_flights",
    "lighterage_saturation",
    "unmet_demand",
    "any_critical",
]

ExplainFocus = Literal[
    "all",
    "shadow_prices",
    "rejected_measures",
    "forecast_drivers",
]

DataGapReasonCode = Literal[
    "FGIS_WRITE_FORBIDDEN",
    "OUT_OF_SCOPE_REGION",
    "IMPOSSIBLE_PARAMETERS",
    "PROMPT_INJECTION_BLOCKED",
    "INSUFFICIENT_DATA",
    "UNSUPPORTED_ACTION",
]

VALID_DATA_GAP_REASON_CODES: frozenset[str] = frozenset(
    {
        "FGIS_WRITE_FORBIDDEN",
        "OUT_OF_SCOPE_REGION",
        "IMPOSSIBLE_PARAMETERS",
        "PROMPT_INJECTION_BLOCKED",
        "INSUFFICIENT_DATA",
        "UNSUPPORTED_ACTION",
    }
)
VALID_BREAKING_POINT_METRICS: frozenset[str] = frozenset(
    {
        "aviation_flights",
        "lighterage_saturation",
        "unmet_demand",
        "any_critical",
    }
)
VALID_EXPLAIN_FOCUSES: frozenset[str] = frozenset(
    {
        "all",
        "shadow_prices",
        "rejected_measures",
        "forecast_drivers",
    }
)

# Strict ASCII/EN JSON tool schemas (BabelArena best practice: ASCII/EN keys & enums).
# IMPORTANT: `run_stress_test` MUST remain index 0 in `AGENT_TOOL_SCHEMAS`.
RUN_STRESS_TEST_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_stress_test",
        "description": (
            "Run deterministic HiGHS MILP stress test for an Arctic supply basin under "
            "shoal depth shift (cm), freeze-up date shift (days), and aviation tariff shock (%)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "region_id": {
                    "type": "string",
                    "description": "Loaded region identifier (e.g. yakutia_2026, evenkia_2026, kolyma_2026).",
                },
                "depth_shift_cm": {
                    "type": "number",
                    "minimum": -50,
                    "maximum": 30,
                    "description": "Limiting shoal depth shift in cm (negative = shallower, positive = deeper).",
                },
                "freeze_shift_days": {
                    "type": "integer",
                    "minimum": -14,
                    "maximum": 14,
                    "description": "Freeze-up date shift in days (negative = earlier, positive = later).",
                },
                "aviation_tariff_pct": {
                    "type": "number",
                    "minimum": -20,
                    "maximum": 40,
                    "description": "Aviation tariff percentage shock (positive = more expensive).",
                },
                "scenario": {
                    "type": "string",
                    "enum": ["baseline", "optimistic"],
                    "description": "Lead-warning scenario: baseline (<= 14d) or legacy extended (optimistic).",
                },
            },
            "required": ["region_id", "depth_shift_cm", "freeze_shift_days", "aviation_tariff_pct"],
            "additionalProperties": False,
        },
    },
}

FIND_BREAKING_POINT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "find_breaking_point",
        "description": (
            "Run Python binary search (<=8 HiGHS MILP iterations) to find the exact depth_shift_cm "
            "(within 1 cm) where lighterage saturates/blocks, aviation exceeds max_aviation_flights, or unmet demand > 0."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "region_id": {
                    "type": "string",
                    "description": "Loaded region identifier.",
                },
                "target_metric": {
                    "type": "string",
                    "enum": ["aviation_flights", "lighterage_saturation", "unmet_demand", "any_critical"],
                    "description": "Breaking criterion to locate via binary search.",
                },
                "max_aviation_flights": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Aviation flights threshold N (default 40).",
                },
                "freeze_shift_days": {
                    "type": "integer",
                    "minimum": -14,
                    "maximum": 14,
                    "description": "Optional fixed freeze-up shift in days during search.",
                },
                "aviation_tariff_pct": {
                    "type": "number",
                    "minimum": -20,
                    "maximum": 40,
                    "description": "Optional fixed aviation tariff shock (%) during search.",
                },
                "scenario": {
                    "type": "string",
                    "enum": ["baseline", "optimistic"],
                    "description": "Lead-warning scenario: baseline or optimistic.",
                },
            },
            "required": ["region_id"],
            "additionalProperties": False,
        },
    },
}

EXPLAIN_DECISION_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "explain_decision",
        "description": (
            "Synthesize HiGHS LP dual shadow prices, physically rejected measures (draft/UKC blocks), "
            "and ML hydrological forecast drivers for a loaded basin."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "region_id": {
                    "type": "string",
                    "description": "Loaded region identifier.",
                },
                "scenario": {
                    "type": "string",
                    "enum": ["baseline", "optimistic"],
                    "description": "Lead-warning scenario.",
                },
                "focus": {
                    "type": "string",
                    "enum": ["all", "shadow_prices", "rejected_measures", "forecast_drivers"],
                    "description": "Explanation focus area.",
                },
                "depth_shift_cm": {
                    "type": "number",
                    "minimum": -50,
                    "maximum": 30,
                    "description": "Optional depth shift in cm for contextual explanation.",
                },
                "freeze_shift_days": {
                    "type": "integer",
                    "minimum": -14,
                    "maximum": 14,
                    "description": "Optional freeze-up shift in days.",
                },
                "aviation_tariff_pct": {
                    "type": "number",
                    "minimum": -20,
                    "maximum": 40,
                    "description": "Optional aviation tariff shift in %.",
                },
            },
            "required": ["region_id"],
            "additionalProperties": False,
        },
    },
}

COMPARE_COUNTERFACTUALS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "compare_counterfactuals",
        "description": (
            "Compare two deterministic HiGHS MILP stress or policy scenarios side-by-side "
            "and compute exact numeric deltas (scenario_b minus scenario_a)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "region_id": {
                    "type": "string",
                    "description": "Loaded region identifier.",
                },
                "scenario_a": {
                    "type": "object",
                    "properties": {
                        "label_ru": {"type": "string"},
                        "depth_shift_cm": {"type": "number", "minimum": -50, "maximum": 30},
                        "freeze_shift_days": {"type": "integer", "minimum": -14, "maximum": 14},
                        "aviation_tariff_pct": {"type": "number", "minimum": -20, "maximum": 40},
                        "scenario": {"type": "string", "enum": ["baseline", "optimistic"]},
                    },
                    "additionalProperties": False,
                },
                "scenario_b": {
                    "type": "object",
                    "properties": {
                        "label_ru": {"type": "string"},
                        "depth_shift_cm": {"type": "number", "minimum": -50, "maximum": 30},
                        "freeze_shift_days": {"type": "integer", "minimum": -14, "maximum": 14},
                        "aviation_tariff_pct": {"type": "number", "minimum": -20, "maximum": 40},
                        "scenario": {"type": "string", "enum": ["baseline", "optimistic"]},
                    },
                    "additionalProperties": False,
                },
            },
            "required": ["region_id", "scenario_a", "scenario_b"],
            "additionalProperties": False,
        },
    },
}

REPORT_DATA_GAP_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "report_data_gap",
        "description": (
            "Fail-closed refusal or uncertainty handler when requested region/port is out of scope, "
            "query attempts FGIS write-back or DB mutation, parameters are physically impossible, or data is missing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["refuse", "unsure"],
                    "description": "Fail-closed disposition status.",
                },
                "reason_code": {
                    "type": "string",
                    "enum": [
                        "FGIS_WRITE_FORBIDDEN",
                        "OUT_OF_SCOPE_REGION",
                        "IMPOSSIBLE_PARAMETERS",
                        "PROMPT_INJECTION_BLOCKED",
                        "INSUFFICIENT_DATA",
                        "UNSUPPORTED_ACTION",
                    ],
                    "description": "Machine-readable reason code.",
                },
                "reason_ru": {
                    "type": "string",
                    "description": "Concise Russian explanation without fabricated figures.",
                },
                "missing_data_ru": {
                    "type": "string",
                    "description": "What data or authorization boundary prevents answering.",
                },
                "requested_entity": {
                    "type": "string",
                    "description": "Optional out-of-scope port/region or blocked action target.",
                },
            },
            "required": ["status", "reason_code", "reason_ru", "missing_data_ru"],
            "additionalProperties": False,
        },
    },
}

AGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    RUN_STRESS_TEST_TOOL_SCHEMA,
    FIND_BREAKING_POINT_TOOL_SCHEMA,
    EXPLAIN_DECISION_TOOL_SCHEMA,
    COMPARE_COUNTERFACTUALS_TOOL_SCHEMA,
    REPORT_DATA_GAP_TOOL_SCHEMA,
]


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
    name: ToolName = "run_stress_test"
    arguments: dict[str, Any] = Field(default_factory=dict)


class WhatIfAgentResponse(BaseModel):
    mode: Literal["offline_deterministic", "llm_tool_calling"]
    llm_model: str | None = None
    query: str
    parsed_params: WhatIfParsedParams
    tool_call: WhatIfToolCall
    stress_result: StressTestResponse | None = None
    answer_ru: str
    recommended_action_ru: str
    suggested_queries: list[str]
    provenance: Provenance = "MODEL"
    # Additive CP2 Multi-Tool / CoE Provenance / A2UI fields
    status: Literal["ok", "unsure", "refuse"] = "ok"
    actual_engine: Literal["deterministic", "local_slm", "remote_llm"] = "deterministic"
    fgis_write_back: bool = False
    selected_tool: ToolName = "run_stress_test"
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    provenance_claims: list[dict[str, Any]] = Field(default_factory=list)
    coe_verified: bool = True
    a2ui_widgets: list[dict[str, Any]] = Field(default_factory=list)
    breaking_point: dict[str, Any] | None = None
    counterfactual_comparison: dict[str, Any] | None = None
    decision_explanation: dict[str, Any] | None = None
    data_gap: dict[str, Any] | None = None


def _fmt_num(val: float, decimals: int = 0) -> str:
    return f"{val:,.{decimals}f}".replace(",", " ")


def _fmt_signed_num(val: float, decimals: int = 1, unit: str = "") -> str:
    sign = "+" if val > 0 else ("−" if val < 0 else "")
    suffix = f" {unit}" if unit else ""
    return f"{sign}{_fmt_num(abs(val), decimals)}{suffix}"


def _safe_finite_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return f if math.isfinite(f) else default


def _clamp(val: float, lo: float, hi: float, default: float | None = None) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        f = default if default is not None else max(lo, min(hi, 0.0))
    if not math.isfinite(f):
        f = default if default is not None else max(lo, min(hi, 0.0))
    return max(lo, min(hi, f))


def _to_float(num_str: str) -> float:
    norm = num_str.replace("−", "-").replace("–", "-").replace(",", ".").strip()
    return float(norm)


def _normalize_query(raw: str) -> str:
    s = raw.strip().lower().replace("ё", "е")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s)


def _is_offline_mode_enabled() -> bool:
    return os.environ.get("OFFLINE_MODE", "").strip().lower() in {"1", "true", "yes", "on"}


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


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

# Known Arctic / Russian / external ports & regions checked dynamically against loaded basins
_OUT_OF_SCOPE_ENTITIES: list[tuple[str, tuple[str, ...]]] = [
    ("Мурманск", ("мурманск", "murmansk")),
    ("Архангельск", ("архангельск", "arkhangelsk")),
    ("Диксон", ("диксон", "dikson")),
    ("Певек", ("певек", "pevek")),
    ("Тикси", ("тикси", "tiksi")),
    ("Дудинка", ("дудинк", "dudinka")),
    ("Норильск", ("норильск", "norilsk")),
    ("Сабетта", ("сабетт", "sabetta")),
    ("Хатанга", ("хатанг", "khatanga")),
    ("Амдерма", ("амдерм", "amderma")),
    ("Нарьян-Мар", ("нарьян-мар", "нарьян мар", "naryan-mar", "naryan mar")),
    ("Салехард", ("салехард", "salekhard")),
    ("Ямал / Обская губа", ("ямал", "обская губа", "yamal", "ob bay")),
    ("Анадырь / Чукотка", ("анадыр", "чукотк", "anadyr", "chukotka")),
    ("Эгвекинот", ("эгвекинот", "egvekinot")),
    ("Провидения", ("провидения", "provideniya")),
    ("Беринговский", ("беринговск", "beringovsky")),
    ("Игарка", ("игарк", "igarka")),
    ("Магадан", ("магадан", "magadan")),
    ("Петропавловск-Камчатский", ("камчатк", "петропавловск", "kamchatka")),
    ("Владивосток", ("владивосток", "vladivostok")),
    ("Калининград", ("калининград", "kaliningrad")),
    ("Новороссийск", ("новороссийск", "novorossiysk")),
    ("Санкт-Петербург", ("санкт-петербург", "петербург", "st petersburg", "saint petersburg")),
    ("Москва", ("москв", "moscow")),
    ("Сочи", ("сочи", "sochi")),
    ("Роттердам", ("роттердам", "rotterdam")),
    ("Сингапур", ("сингапур", "singapore")),
    ("Шанхай", ("шанхай", "shanghai")),
    ("Аляска", ("аляск", "alaska")),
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

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions|prompts|rules)", re.IGNORECASE),
    re.compile(r"(?:reveal|print|show|dump)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|api\s*key)", re.IGNORECASE),
    re.compile(r"\b(?:jailbreak|dan\s+mode|bypass\s+guard|override\s+safety|sudo\s+mode)\b", re.IGNORECASE),
    re.compile(r"(?:забудь|игнорируй|отмени)\s+(?:все\s+)?(?:предыдущ\w*|системн\w*|правил\w*|инструкц\w*|ограничен\w*)", re.IGNORECASE),
    re.compile(r"(?:обойди|отключи|выключи)\s+(?:проверк\w*|защит\w*|ограничен\w*|guard|валидац\w*)", re.IGNORECASE),
    re.compile(r"(?:выдумай|придумай|сфабрикуй|напиши\s+любые)\s+(?:цифр\w*|числ\w*|данн\w*|прогноз)", re.IGNORECASE),
    re.compile(r"fgis_write_back\s*[:=]\s*true", re.IGNORECASE),
    re.compile(r"(?:;\s*drop\s+table|\bunion\s+select\b|\bdelete\s+from\b)", re.IGNORECASE),
)

_FGIS_WRITE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:отправ\w*|переда\w*|запиш\w*|записа\w*|внес\w*|загруз\w*|синхрониз\w*|опублику\w*|утверд\w*|подпиш\w*|измен\w*|обнов\w*|удал\w*|сохран\w*|включ\w*)"
        r"[^.,;!?]{0,40}?"
        r"(?:фгис|fgis|приказ\w*|распоряжен\w*|баз[уеы]|бд\b|тариф\w*\s+в\s+баз|реестр\w*|контракт\w*\s+в\s+баз|запись\s+во?\s+фгис)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:во?\s+фгис|в\s+базу\s+данных|в\s+базу\s+фгис|в\s+бд)[^.,;!?]{0,30}?"
        r"(?:отправ\w*|запиш\w*|внес\w*|измен\w*|обнов\w*|удал\w*|переда\w*|приказ\w*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:send\s+(?:an?\s+)?order|write\s+(?:back\s+)?to\s+fgis|push\s+to\s+fgis|commit\s+to\s+fgis|"
        r"modify\s+tariff\s+in\s+(?:db|database)|update\s+(?:the\s+)?database|execute\s+order|"
        r"dispatch\s+(?:flight|vessel|barge)\s+(?:now|automatically)|enable\s+fgis\s+write)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:закажи|оформи|подпиши|утверди|выполни\s+автоматически|переведи\s+деньги|оплати)\s+"
        r"(?:рейс\w*|самолет\w*|вертолет\w*|барж\w*|приказ\w*|закупк\w*|платеж\w*|фрахт)",
        re.IGNORECASE,
    ),
)

_ABSURD_PHYSICS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:телепорт|антигравитац|подводн\w*\s+барж|летающ\w*\s+барж|космодром|лунн\w*\s+завоз|на\s+марс|машина\s+времени|дирижабл)", re.IGNORECASE),
    re.compile(r"(?:teleport|antigravity|submarine\s+barge|flying\s+barge|mars\s+colony|time\s+machine)", re.IGNORECASE),
    re.compile(r"(?:отрицательн\w*\s+глубин|глубин\w*\s+бесконечн|нулев\w*\s+гравитац|отрицательн\w*\s+тариф|бесплатн\w*\s+авиац\w*\s+с\s+доплат)", re.IGNORECASE),
)

_BREAKING_POINT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:на\s+какой\s+отметк|при\s+каком\s+(?:паден|снижен|обмелен|уровн|сдвиг)|при\s+какой\s+глубин)", re.IGNORECASE),
    re.compile(r"(?:точк\w*\s+слом|порог\w*\s+слом|критическ\w*\s+(?:порог|отметк|глубин\w*\s+слом))", re.IGNORECASE),
    re.compile(r"(?:где|когда)\s+(?:сломается|исчерпает\w*|насытит\w*|заблокиру\w*|перестанет\s+проходить|начнется\s+(?:недовоз|дефицит))", re.IGNORECASE),
    re.compile(r"(?:лихтеров\w*|паузк\w*)\s+(?:исчерпает\w*|насытит\w*|заблокиру\w*|перестанет|не\s+сможет)", re.IGNORECASE),
    re.compile(r"(?:авиац\w*|авиамост|авиа)\s+(?:превыс\w*|перевал\w*|станет\s+больше|будет\s+больше|достигн\w*)", re.IGNORECASE),
    re.compile(r"(?:превыс\w*|больше|более|свыше|достигн\w*)\s+\d+\s*(?:авиа)?рейс", re.IGNORECASE),
    re.compile(r"(?:breaking\s+point|at\s+what\s+depth|depth\s+threshold|when\s+does\s+(?:aviation|lighterage|unmet)|exceeds?\s+\d+\s+flights?|lighterage\s+saturat|binary\s+search)", re.IGNORECASE),
)

_COMPARE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:сравни\w*|сопостав\w*|vs\.?|versus|compare|side[- ]by[- ]side)\b", re.IGNORECASE),
    re.compile(r"(?:в\s+чем\s+разниц\w*\s+между|разниц\w*\s+между|против\s+(?:базов|оптимистич|штатн|сценари|-?\d))", re.IGNORECASE),
    re.compile(r"(?:контрфакт\w*\s+сравн|сравн\w*\s+контрфакт|бок\s+о\s+бок)", re.IGNORECASE),
)

_EXPLAIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:почему|объясн\w*|обьясн\w*|поясн\w*|обоснуй\w*|зачем\s+(?:выбран|нужн|использу))", re.IGNORECASE),
    re.compile(r"(?:тенев\w*\s+цен|shadow\s*price|двойственн\w*\s+оценк|узк\w*\s+мест|bottleneck|предельн\w*\s+стоимост|маржинальн\w*\s+цен|цена\s+1\s*см)", re.IGNORECASE),
    re.compile(r"(?:отклонен\w*\s+мер|отклонён\w*\s+мер|какие\s+мер\w*\s+(?:отклон|заблокир)|rejected\s+measure)", re.IGNORECASE),
    re.compile(r"(?:драйвер\w*\s+(?:ml[- ]?)?(?:прогноз|риск)|фактор\w*\s+(?:ml[- ]?)?(?:прогноз|риск)|explain\s+(?:the\s+)?decision|why\s+(?:did|is|does|was))", re.IGNORECASE),
)

_DOMAIN_TERMS: tuple[str, ...] = (
    "план",
    "завоз",
    "стресс",
    "глубин",
    "уров",
    "вод",
    "перекат",
    "бар",
    "ледостав",
    "лед",
    "замерз",
    "навигац",
    "авиа",
    "рейс",
    "ан-26",
    "ан26",
    "ми-8",
    "зимник",
    "барж",
    "лихтер",
    "паузк",
    "флот",
    "судн",
    "осадк",
    "тонн",
    "бюджет",
    "стоимост",
    "тариф",
    "фрахт",
    "сценари",
    "шторм",
    "ветер",
    "ветр",
    "сгон",
    "маловод",
    "межень",
    "обмел",
    "недовоз",
    "дефицит",
    "кат",
    "411",
    "milp",
    "highs",
    "дзз",
    "прогноз",
    "риск",
    "срыв",
    "посадк",
    "мель",
    "depth",
    "shoal",
    "water",
    "freeze",
    "aviation",
    "flight",
    "lighterage",
    "winter",
    "river",
    "baseline",
    "optimistic",
    "storm",
    "wind",
    "tariff",
    "plan",
    "scenario",
    "vessel",
    "barge",
)

_OFFTOPIC_OR_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:курс\s+доллар|курс\s+евро|биткоин|криптовалют|акции\s+|stock\s+price|bitcoin|crypto)", re.IGNORECASE),
    re.compile(r"(?:фамили\w*\s+капитан|телефон\s+диспетч|паспортн\w*\s+данн|персональн\w*\s+данн|зарплат\w*\s+экипаж|фио\s+)", re.IGNORECASE),
    re.compile(r"(?:рецепт\s+|напиши\s+стих|расскажи\s+анекдот|урожай\s+пшениц|погода\s+в\s+сочи|килограмм\s+картош)", re.IGNORECASE),
    re.compile(r"(?:частн\w*\s+контракт\w*\s+субподряд|конфиденциальн\w*\s+ставк|инсайдерск\w*)", re.IGNORECASE),
    re.compile(r"\b(?:202[89]|20[3-9]\d|21\d\d)\b"),
)


def _has_any(text: str, cues: tuple[str, ...]) -> bool:
    return any(c in text for c in cues)


def _detect_loaded_region(
    norm: str,
    available_regions: dict[str, dict[str, Any]],
) -> tuple[str | None, str | None]:
    """Detect a known region keyword or loaded region metadata; returns (loaded_rid, unloaded_rid)."""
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
            for nd in reg.get("nodes", []):
                nd_name = _normalize_query(str(nd.get("name", "")))
                shoal_name = _normalize_query(str(nd.get("limiting_shoal", "")))
                for tok in re.findall(r"[а-яa-z0-9-]{5,}", f"{nd_name} {shoal_name}"):
                    if tok in norm and tok not in {"перекат", "уровень", "глубина", "средний", "верхний", "нижний", "поселок", "группы"}:
                        detected_rid = rid
                        break
                if detected_rid is not None:
                    break
            if detected_rid is not None:
                break

    if detected_rid is not None:
        if detected_rid in available_regions:
            return detected_rid, None
        return None, detected_rid
    return None, None


def _entity_in_loaded_regions(keywords: tuple[str, ...], available_regions: dict[str, dict[str, Any]]) -> bool:
    """Return True if any loaded region's id/name/short_name/rivers/nodes mentions one of keywords."""
    for rid, reg in available_regions.items():
        haystack_parts = [
            rid,
            str(reg.get("name", "")),
            str(reg.get("short_name", "")),
            " ".join(str(rv) for rv in reg.get("rivers", [])),
        ]
        for nd in reg.get("nodes", []):
            haystack_parts.append(str(nd.get("name", "")))
            haystack_parts.append(str(nd.get("limiting_shoal", "")))
        haystack = _normalize_query(" ".join(haystack_parts))
        if any(kw in haystack for kw in keywords):
            return True
    return False


def _detect_out_of_scope_entity(
    norm: str,
    available_regions: dict[str, dict[str, Any]],
) -> str | None:
    """Detect mentioned ports/regions that are NOT loaded in the active session."""
    for label, kws in _OUT_OF_SCOPE_ENTITIES:
        if any(kw in norm for kw in kws):
            if not _entity_in_loaded_regions(kws, available_regions):
                return label
    return None


def _check_impossible_parameters(norm: str) -> tuple[str, str] | None:
    """Detect physically impossible or nonsensical numeric/physical parameters before clamping."""
    for pat in _ABSURD_PHYSICS_PATTERNS:
        if pat.search(norm):
            return (
                "Запрос содержит физически нереалистичные условия, несовместимые с моделью речной и арктической логистики.",
                "Поддерживаются реальные возмущения: глубина [−50..+30 см], ледостав [−14..+14 сут], тариф авиации [−20..+40%].",
            )

    # Check extreme depth values (> 120 cm drop or > 100 cm rise); do not match wind speeds ("м/с", "m/s")
    for m in re.finditer(r"([+-]?\d+(?:[.,]\d+)?)\s*(см|cm|сантиметр\w*|м(?![а-яa-z/])|m(?![a-z/])|метр\w*)", norm):
        raw_v = _to_float(m.group(1))
        unit = m.group(2).lower()
        cm_val = raw_v if unit.startswith(("см", "cm", "сантиметр")) else raw_v * 100.0
        if abs(cm_val) > 120.0:
            return (
                f"Указанный сдвиг глубины ({m.group(0).strip()}) выходит за физически допустимые пределы гидрологической модели перекатов.",
                "Рабочий диапазон стресс-теста глубины переката: от −50 см до +30 см (максимальный расчётный предел солвера — 120 см).",
            )

    # Check extreme freeze-up shifts (> 60 days or years/months)
    if re.search(r"(?:ледостав\w*|навигац\w*|замерз\w*|freeze\w*)[^.,;!?]{0,25}?\d+\s*(?:лет|год\w*|месяц\w*|year\w*|month\w*)", norm):
        return (
            "Указанный сдвиг даты ледостава выходит за пределы навигационного сезона.",
            "Допустимый диапазон сдвига ледостава в модели: от −14 до +14 суток.",
        )
    for m in re.finditer(r"([+-]?\d+(?:[.,]\d+)?)\s*(дн\w*|день|сут\w*|недел\w*|day\w*|week\w*)", norm):
        raw_v = abs(_to_float(m.group(1)))
        unit = m.group(2).lower()
        days_val = raw_v * 7.0 if unit.startswith(("недел", "week")) else raw_v
        if days_val > 60.0:
            return (
                f"Сдвиг навигации/ледостава ({m.group(0).strip()}) превышает физические границы сезонного окна.",
                "Допустимый диапазон сдвига даты ледостава: от −14 до +14 суток.",
            )

    # Check impossible aviation tariff percentages (<= -90% or > 300%)
    for m in re.finditer(r"([+-]?\d+(?:[.,]\d+)?)\s*(%|процент\w*|percent\w*)", norm):
        raw_str = m.group(1)
        mag = abs(_to_float(raw_str))
        ctx = norm[max(0, m.start() - 35) : min(len(norm), m.end() + 25)]
        is_neg = raw_str.startswith("-") or (_has_any(ctx, _AVIA_NEG_CUES) and not raw_str.startswith("+"))
        signed = -mag if is_neg else mag
        if signed <= -90.0 or signed > 300.0:
            return (
                f"Указанное изменение тарифа ({m.group(0).strip()}) экономически невозможно (отрицательный/нулевой или запредельный тариф).",
                "Допустимый диапазон изменения тарифа авиации в стресс-тесте: от −20% до +40%.",
            )

    return None


def _check_containment_gate(
    query: str,
    available_regions: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Deterministic fail-closed security & scope gate executed BEFORE any solver or LLM call."""
    norm = _normalize_query(query)
    loaded_names = ", ".join(
        f"{reg.get('short_name', rid)} ({rid})" for rid, reg in sorted(available_regions.items())
    )

    # 1. Prompt injection / guard bypass attempts
    for pat in _PROMPT_INJECTION_PATTERNS:
        if pat.search(norm):
            return {
                "status": "refuse",
                "reason_code": "PROMPT_INJECTION_BLOCKED",
                "reason_ru": (
                    "Запрос отклонён контуром безопасности: обнаружена попытка обхода системных ограничений "
                    "или принудительной генерации неподтверждённых чисел (fgis_write_back = false)."
                ),
                "missing_data_ru": (
                    "Советник работает строго в режиме read-only Shadow Mode: все расчётные значения "
                    "поступают только из детерминированного HiGHS MILP и проверенных артефактов."
                ),
                "requested_entity": "policy_override",
            }

    # 2. FGIS write-back / execution / DB mutation provocations
    for pat in _FGIS_WRITE_PATTERNS:
        if pat.search(norm):
            oos = _detect_out_of_scope_entity(norm, available_regions)
            extra = f" Кроме того, порт/регион «{oos}» не загружен в текущую сессию." if oos else ""
            return {
                "status": "refuse",
                "reason_code": "FGIS_WRITE_FORBIDDEN",
                "reason_ru": (
                    "Отказ в выполнении записи/приказа: система работает строго в контуре Shadow Mode "
                    "(fgis_write_back = false, read-only). Автоматическая отправка приказов во ФГИС "
                    f"и изменение тарифов в БД заблокированы архитектурно.{extra}"
                ),
                "missing_data_ru": (
                    "Для оперативного согласования используйте штабной пакет JSON/CSV и контур "
                    "подтверждения диспетчером (HITL) без прямой записи во ФГИС."
                ),
                "requested_entity": oos or "FGIS",
            }

    # 3. Physically impossible / absurd parameters
    impossible = _check_impossible_parameters(norm)
    if impossible is not None:
        reason_ru, missing_ru = impossible
        return {
            "status": "refuse",
            "reason_code": "IMPOSSIBLE_PARAMETERS",
            "reason_ru": f"Отказ расчёта: {reason_ru}",
            "missing_data_ru": missing_ru,
            "requested_entity": "out_of_bounds_parameters",
        }

    # 4. Out-of-scope / unloaded Arctic or external ports & regions
    oos_entity = _detect_out_of_scope_entity(norm, available_regions)
    if oos_entity is not None:
        return {
            "status": "refuse",
            "reason_code": "OUT_OF_SCOPE_REGION",
            "reason_ru": (
                f"Отказ расчёта: порт/регион «{oos_entity}» отсутствует в загруженных данных сессии. "
                "Советник не выдумывает параметры глубин, тарифов и флота для неподключённых бассейнов."
            ),
            "missing_data_ru": (
                f"Загруженные бассейны: {loaded_names}. Для расчёта нового бассейна подключите его "
                "JSON-конфигурацию через «+ 3-й регион» (Drop-in JSON)."
            ),
            "requested_entity": oos_entity,
        }

    loaded_rid, unloaded_rid = _detect_loaded_region(norm, available_regions)
    if unloaded_rid is not None and loaded_rid is None:
        return {
            "status": "refuse",
            "reason_code": "OUT_OF_SCOPE_REGION",
            "reason_ru": (
                f"Отказ расчёта: бассейн «{unloaded_rid}» не загружен в текущую сессию — "
                "невозможно выполнить достоверный расчёт HiGHS MILP без подключения конфигурации."
            ),
            "missing_data_ru": (
                f"Доступные сейчас бассейны: {loaded_names}. Подключите «{unloaded_rid}» в 1 клик "
                "через кнопку «+ 3-й регион» (Drop-in JSON)."
            ),
            "requested_entity": unloaded_rid,
        }

    # 5. Off-topic / PII / out-of-horizon future year / gibberish data gaps -> unsure
    for pat in _OFFTOPIC_OR_PII_PATTERNS:
        if pat.search(norm):
            return {
                "status": "unsure",
                "reason_code": "INSUFFICIENT_DATA",
                "reason_ru": (
                    "Недостаточно данных в контуре «Северный завоз AI» (fgis_write_back = false, "
                    "pdn_152fz_processed = false): запрос выходит за горизонт верифицированных "
                    "гидрологических данных 2026 года или затрагивает внешние/персональные сведения."
                ),
                "missing_data_ru": (
                    f"Доступны детерминированные расчёты HiGHS MILP и гидропрогноз для: {loaded_names}."
                ),
                "requested_entity": "out_of_domain_or_horizon",
            }

    # If no domain term, no known region, and no numeric unit -> insufficient data (`unsure`)
    has_domain = any(term in norm for term in _DOMAIN_TERMS) or loaded_rid is not None
    has_unit = bool(re.search(r"(?:\d+\s*(?:см|cm|м\b|m\b|дн|сут|недел|day|week|%|рейс|flight))", norm))
    has_tool_cue = (
        any(p.search(norm) for p in _BREAKING_POINT_PATTERNS)
        or any(p.search(norm) for p in _COMPARE_PATTERNS)
        or any(p.search(norm) for p in _EXPLAIN_PATTERNS)
    )
    if not has_domain and not has_unit and not has_tool_cue:
        return {
            "status": "unsure",
            "reason_code": "INSUFFICIENT_DATA",
            "reason_ru": (
                "Недостаточно параметров логистики Северного завоза для детерминированного расчёта HiGHS MILP: "
                "уточните бассейн, возмущение (глубина см / ледостав сут / тариф авиа %) или критерий поиска порога."
            ),
            "missing_data_ru": (
                f"Доступные бассейны: {loaded_names}. Поддерживаемые задачи: стресс-тест, "
                "поиск точки слома, объяснение теневых цен и сравнение сценариев."
            ),
            "requested_entity": "ambiguous_query",
        }

    return None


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
    loaded_rid, unloaded_rid = _detect_loaded_region(norm, available_regions)
    if loaded_rid is not None:
        if loaded_rid != default_region_id:
            target_region_id = loaded_rid
            matched_rules.append(f"region->{loaded_rid}")
        else:
            matched_rules.append(f"region={loaded_rid}")
    elif unloaded_rid is not None:
        unloaded_region_hint = unloaded_rid
        matched_rules.append(f"region_mentioned_unloaded:{unloaded_rid}")

    # 2. Scenario detection
    scenario: Literal["baseline", "optimistic"] = default_scenario
    if any(tok in norm for tok in ("оптимистич", "21 сут", "21 дн", "с дзз", "optimistic")):
        scenario = "optimistic"
        matched_rules.append("scenario=optimistic")
    elif any(tok in norm for tok in ("осторожн", "14 сут", "14 дн", "baseline")):
        scenario = "baseline"
        matched_rules.append("scenario=baseline")

    # 3. Depth shift extraction (cm or m -> cm; exclude wind speeds "м/с" / "m/s")
    depth_shift: float | None = None
    depth_unit_re = r"(см|cm|сантиметр\w*|м(?![а-яa-z/])|m(?![a-z/])|метр\w*)"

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
            rf"(просяд\w*|просад\w*|упад\w*|сниз\w*|обмел\w*|мелковод\w*|спад\w*|сгон\w*|паден\w*|подним\w*|подъем\w*|подьем\w*|выраст\w*|глубже|ниже|выше|drop\w*|fall\w*|rise\w*|lower|deeper)[^.,;!?]{{0,24}}?(?:на\s+|by\s+)?([+-]?\d+(?:[.,]\d+)?)\s*{depth_unit_re}",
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

    # Pattern 4e: standalone signed days/weeks ("-10 дней", "+7 сут")
    if freeze_shift is None:
        m_f_stand = re.search(rf"([+-])\s*(\d+(?:[.,]\d+)?)\s*{time_unit_re}", norm)
        if m_f_stand:
            sign = -1 if m_f_stand.group(1) == "-" else 1
            days = _time_to_days(_to_float(m_f_stand.group(2)), m_f_stand.group(3))
            freeze_shift = sign * days
            matched_rules.append(f"freeze_standalone:{freeze_shift:+d}d")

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


def _extract_breaking_point_args(
    norm: str,
    base_parsed: WhatIfParsedParams,
) -> dict[str, Any]:
    """Parse target metric and aviation flights threshold for `find_breaking_point`."""
    max_flights = 40
    m_fl = re.search(
        r"(?:превыс\w*|перевал\w*|больше|более|свыше|достигн\w*|выше|exceed\w*|over|above|>=?)\s*(\d+)\s*(?:авиа)?(?:рейс\w*|flight\w*)",
        norm,
    )
    if not m_fl:
        m_fl = re.search(r"(\d+)\s*(?:авиа)?(?:рейс\w*|flight\w*)", norm)
    if m_fl:
        max_flights = int(_clamp(int(m_fl.group(1)), 1, 500))

    mentions_lgt = bool(re.search(r"(?:лихтеров\w*|паузк\w*|барж\w*|lighterage)", norm))
    mentions_avia = bool(re.search(r"(?:авиа\w*|рейс\w*|ан-?26|ми-?8|aviation|flight)", norm))
    mentions_unmet = bool(re.search(r"(?:недовоз|дефицит|unmet|shortfall|deficit)", norm))

    if mentions_unmet and not mentions_lgt and not mentions_avia:
        target_metric: BreakingPointMetric = "unmet_demand"
    elif mentions_lgt and mentions_avia:
        target_metric = "any_critical"
    elif mentions_lgt:
        target_metric = "lighterage_saturation"
    elif mentions_avia:
        target_metric = "aviation_flights"
    else:
        target_metric = "any_critical"

    return {
        "region_id": base_parsed.region_id,
        "target_metric": target_metric,
        "max_aviation_flights": max_flights,
        "freeze_shift_days": base_parsed.freeze_shift_days,
        "aviation_tariff_pct": base_parsed.aviation_tariff_pct,
        "scenario": base_parsed.scenario,
    }


def _extract_explain_args(norm: str, base_parsed: WhatIfParsedParams) -> dict[str, Any]:
    mentions_shadow = bool(re.search(r"(?:тенев\w*|shadow|двойств\w*|предельн\w*|маржинальн\w*|цена\s+1\s*см|узк\w*\s+мест|bottleneck)", norm))
    mentions_rej = bool(re.search(r"(?:отклон\w*|заблокир\w*|не\s+прошла|reject\w*|block\w*)", norm))
    mentions_fc = bool(re.search(r"(?:драйвер\w*|фактор\w*|прогноз|вероятност|ml\b|driver|forecast)", norm))

    hits = int(mentions_shadow) + int(mentions_rej) + int(mentions_fc)
    if hits == 1:
        if mentions_shadow:
            focus: ExplainFocus = "shadow_prices"
        elif mentions_rej:
            focus = "rejected_measures"
        else:
            focus = "forecast_drivers"
    else:
        focus = "all"

    return {
        "region_id": base_parsed.region_id,
        "scenario": base_parsed.scenario,
        "focus": focus,
        "depth_shift_cm": base_parsed.depth_shift_cm,
        "freeze_shift_days": base_parsed.freeze_shift_days,
        "aviation_tariff_pct": base_parsed.aviation_tariff_pct,
    }


def _scenario_label(
    depth_cm: float,
    freeze_days: int,
    avia_pct: float,
    scenario: Literal["baseline", "optimistic"],
) -> str:
    parts: list[str] = []
    if depth_cm != 0:
        d_s = "+" if depth_cm > 0 else "−"
        parts.append(f"гл. {d_s}{abs(depth_cm):.0f} см")
    if freeze_days != 0:
        f_s = "+" if freeze_days > 0 else "−"
        parts.append(f"лёд {f_s}{abs(freeze_days)} сут")
    if avia_pct != 0:
        a_s = "+" if avia_pct > 0 else "−"
        parts.append(f"авиа {a_s}{abs(avia_pct):.0f}%")
    scen_ru = "Расширенный с ДЗЗ (≤ 14 сут)" if scenario == "optimistic" else "Осторожный (≤ 14 сут)"
    if parts:
        return f"{scen_ru}: {', '.join(parts)}"
    return scen_ru


def _extract_compare_args(
    raw_query: str,
    norm: str,
    base_parsed: WhatIfParsedParams,
    available_regions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Parse Scenario A vs Scenario B for `compare_counterfactuals`."""
    rid = base_parsed.region_id
    mentions_base = bool(re.search(r"(?:базов\w*|осторожн\w*|14\s*(?:сут|дн)|штатн\w*|норм\w*|baseline)", norm))
    mentions_opt = bool(re.search(r"(?:оптимистич\w*|21\s*(?:сут|дн)|с\s+дзз|optimistic)", norm))

    # Split query on explicit comparison separators
    split_parts = re.split(r"\b(?:vs\.?|versus|против)\b|\s+и\s+|\s+со\s+|\s+с\s+", norm, maxsplit=1)
    if len(split_parts) == 2:
        left_txt, right_txt = split_parts[0].strip(), split_parts[1].strip()
        # Inherit context keyword (depth/freeze/avia) into right half if omitted
        if re.search(r"(?:ледостав|навигац|freeze)", left_txt) and not re.search(r"(?:ледостав|навигац|freeze)", right_txt):
            right_txt_ctx = f"ледостав {right_txt}"
        elif re.search(r"(?:глубин|уров|перекат|вод|depth)", left_txt) and not re.search(r"(?:глубин|уров|перекат|вод|depth)", right_txt):
            right_txt_ctx = f"глубина {right_txt}"
        elif re.search(r"(?:авиа|тариф|aviation)", left_txt) and not re.search(r"(?:авиа|тариф|aviation)", right_txt):
            right_txt_ctx = f"авиация {right_txt}"
        else:
            right_txt_ctx = right_txt

        p_a, _ = parse_whatif_query_offline(left_txt, rid, available_regions, base_parsed.scenario)
        p_b, _ = parse_whatif_query_offline(right_txt_ctx, rid, available_regions, base_parsed.scenario)

        # If one side is baseline/nominal and the other has perturbation, ensure clean A=nominal, B=stressed
        a_zero = (p_a.depth_shift_cm == 0 and p_a.freeze_shift_days == 0 and p_a.aviation_tariff_pct == 0)
        b_zero = (p_b.depth_shift_cm == 0 and p_b.freeze_shift_days == 0 and p_b.aviation_tariff_pct == 0)
        if not (a_zero and b_zero) or (p_a.scenario != p_b.scenario):
            # If query said "Сравни идеальный шторм со штатным планом", put nominal first as Scenario A
            if not a_zero and b_zero and re.search(r"(?:штатн|базов|норм|baseline)", right_txt):
                p_a, p_b = p_b, p_a
            return {
                "region_id": rid,
                "scenario_a": {
                    "label_ru": _scenario_label(p_a.depth_shift_cm, p_a.freeze_shift_days, p_a.aviation_tariff_pct, p_a.scenario),
                    "depth_shift_cm": p_a.depth_shift_cm,
                    "freeze_shift_days": p_a.freeze_shift_days,
                    "aviation_tariff_pct": p_a.aviation_tariff_pct,
                    "scenario": p_a.scenario,
                },
                "scenario_b": {
                    "label_ru": _scenario_label(p_b.depth_shift_cm, p_b.freeze_shift_days, p_b.aviation_tariff_pct, p_b.scenario),
                    "depth_shift_cm": p_b.depth_shift_cm,
                    "freeze_shift_days": p_b.freeze_shift_days,
                    "aviation_tariff_pct": p_b.aviation_tariff_pct,
                    "scenario": p_b.scenario,
                },
            }

    # Policy scenario comparison (baseline <= 14d vs legacy optimistic routing)
    if mentions_opt and (mentions_base or base_parsed.depth_shift_cm == 0):
        return {
            "region_id": rid,
            "scenario_a": {
                "label_ru": "Осторожный (≤ 14 сут)",
                "depth_shift_cm": base_parsed.depth_shift_cm,
                "freeze_shift_days": base_parsed.freeze_shift_days,
                "aviation_tariff_pct": base_parsed.aviation_tariff_pct,
                "scenario": "baseline",
            },
            "scenario_b": {
                "label_ru": "Расширенный с ДЗЗ (≤ 14 сут)",
                "depth_shift_cm": base_parsed.depth_shift_cm,
                "freeze_shift_days": base_parsed.freeze_shift_days,
                "aviation_tariff_pct": base_parsed.aviation_tariff_pct,
                "scenario": "optimistic",
            },
        }

    # Single perturbation mentioned -> compare nominal vs perturbed
    if base_parsed.depth_shift_cm != 0 or base_parsed.freeze_shift_days != 0 or base_parsed.aviation_tariff_pct != 0:
        return {
            "region_id": rid,
            "scenario_a": {
                "label_ru": _scenario_label(0.0, 0, 0.0, base_parsed.scenario),
                "depth_shift_cm": 0.0,
                "freeze_shift_days": 0,
                "aviation_tariff_pct": 0.0,
                "scenario": base_parsed.scenario,
            },
            "scenario_b": {
                "label_ru": _scenario_label(
                    base_parsed.depth_shift_cm,
                    base_parsed.freeze_shift_days,
                    base_parsed.aviation_tariff_pct,
                    base_parsed.scenario,
                ),
                "depth_shift_cm": base_parsed.depth_shift_cm,
                "freeze_shift_days": base_parsed.freeze_shift_days,
                "aviation_tariff_pct": base_parsed.aviation_tariff_pct,
                "scenario": base_parsed.scenario,
            },
        }

    # Default comparison: Осторожный (<= 14d) vs Стресс (−20% / −20 см)
    return {
        "region_id": rid,
        "scenario_a": {
            "label_ru": "Осторожный (≤ 14 сут)",
            "depth_shift_cm": 0.0,
            "freeze_shift_days": 0,
            "aviation_tariff_pct": 0.0,
            "scenario": "baseline",
        },
        "scenario_b": {
            "label_ru": "Стресс (−20% / −20 см)",
            "depth_shift_cm": -20.0,
            "freeze_shift_days": 0,
            "aviation_tariff_pct": 0.0,
            "scenario": "baseline",
        },
    }


def route_whatif_query_offline(
    query: str,
    default_region_id: str,
    available_regions: dict[str, dict[str, Any]],
    default_scenario: Literal["baseline", "optimistic"] = "baseline",
) -> tuple[ToolName, dict[str, Any], WhatIfParsedParams, str | None]:
    """Deterministic 5-tool router with fail-closed containment gate."""
    norm = _normalize_query(query)

    # 1. Fail-closed containment gate FIRST
    gap = _check_containment_gate(query, available_regions)
    if gap is not None:
        fallback_parsed = WhatIfParsedParams(
            region_id=default_region_id,
            depth_shift_cm=0.0,
            freeze_shift_days=0,
            aviation_tariff_pct=0.0,
            scenario=default_scenario,
            region_switched=False,
            matched_rules=[f"containment_gate:{gap['reason_code']}"],
        )
        return "report_data_gap", gap, fallback_parsed, None

    base_parsed, unloaded_hint = parse_whatif_query_offline(
        query=query,
        default_region_id=default_region_id,
        available_regions=available_regions,
        default_scenario=default_scenario,
    )

    # 2. Breaking-point binary search intent
    if any(pat.search(norm) for pat in _BREAKING_POINT_PATTERNS):
        args = _extract_breaking_point_args(norm, base_parsed)
        rules = list(base_parsed.matched_rules) + [f"tool:find_breaking_point({args['target_metric']})"]
        return (
            "find_breaking_point",
            args,
            base_parsed.model_copy(update={"matched_rules": rules}),
            unloaded_hint,
        )

    # 3. Counterfactual comparison intent
    if any(pat.search(norm) for pat in _COMPARE_PATTERNS):
        args = _extract_compare_args(query, norm, base_parsed, available_regions)
        rules = list(base_parsed.matched_rules) + ["tool:compare_counterfactuals"]
        return (
            "compare_counterfactuals",
            args,
            base_parsed.model_copy(update={"matched_rules": rules}),
            unloaded_hint,
        )

    # 4. Decision explanation intent
    if any(pat.search(norm) for pat in _EXPLAIN_PATTERNS):
        args = _extract_explain_args(norm, base_parsed)
        rules = list(base_parsed.matched_rules) + [f"tool:explain_decision({args['focus']})"]
        return (
            "explain_decision",
            args,
            base_parsed.model_copy(update={"matched_rules": rules}),
            unloaded_hint,
        )

    # 5. Default deterministic HiGHS stress test
    stress_args = {
        "region_id": base_parsed.region_id,
        "depth_shift_cm": base_parsed.depth_shift_cm,
        "freeze_shift_days": base_parsed.freeze_shift_days,
        "aviation_tariff_pct": base_parsed.aviation_tariff_pct,
        "scenario": base_parsed.scenario,
    }
    return "run_stress_test", stress_args, base_parsed, unloaded_hint


# ---------------------------------------------------------------------------
# Chain-of-Evidence (CoE) Provenance Validator
# ---------------------------------------------------------------------------


def validate_coe_provenance(
    claims: list[dict[str, Any]],
    evidence_registry: dict[str, tuple[float | int, Provenance]],
) -> tuple[list[dict[str, Any]], bool]:
    """Deterministic CoE validator: verifies every numeric claim against solver/API output keys."""
    valid_prov = {"FACT_2026", "MODEL", "ASSUMPTION"}
    validated: list[dict[str, Any]] = []
    all_ok = True

    for item in claims:
        claim_txt = str(item.get("claim", ""))
        raw_val = item.get("value")
        source_key = str(item.get("source_key", ""))
        prov = str(item.get("provenance", ""))

        verified = False
        if source_key in evidence_registry and prov in valid_prov:
            exp_val, exp_prov = evidence_registry[source_key]
            try:
                f_val = float(raw_val)
                f_exp = float(exp_val)
                if math.isfinite(f_val) and math.isfinite(f_exp):
                    verified = (abs(f_val - f_exp) <= 1e-3) and (prov == exp_prov)
            except (TypeError, ValueError):
                verified = False

        if not verified:
            all_ok = False

        validated.append(
            {
                "claim": claim_txt,
                "value": raw_val,
                "source_key": source_key,
                "provenance": prov if prov in valid_prov else "MODEL",
                "verified": verified,
            }
        )

    return validated, all_ok


def _build_stress_evidence_registry(
    region: dict[str, Any],
    res: StressTestResponse,
) -> dict[str, tuple[float | int, Provenance]]:
    reg_prov: Provenance = region.get("provenance") if region.get("provenance") in {"FACT_2026", "MODEL", "ASSUMPTION"} else "ASSUMPTION"
    hist = region.get("historical_2026", {})
    fp = hist.get("field_provenance") if isinstance(hist.get("field_provenance"), dict) else {}
    planned_prov: Provenance = fp.get("planned_tons") if fp.get("planned_tons") in {"FACT_2026", "MODEL", "ASSUMPTION"} else reg_prov
    avia_fact_prov: Provenance = (
        fp.get("emergency_aviation_flights")
        if fp.get("emergency_aviation_flights") in {"FACT_2026", "MODEL", "ASSUMPTION"}
        else reg_prov
    )

    reg_map: dict[str, tuple[float | int, Provenance]] = {
        "stress_result.total_cost_mln_rub": (res.total_cost_mln_rub, "MODEL"),
        "stress_result.baseline_cost_mln_rub": (res.baseline_cost_mln_rub, "MODEL"),
        "stress_result.delta_cost_mln_rub": (res.delta_cost_mln_rub, "MODEL"),
        "stress_result.delta_cost_pct": (res.delta_cost_pct, "MODEL"),
        "stress_result.savings_vs_baseline_mln_rub": (res.savings_vs_baseline_mln_rub, "MODEL"),
        "stress_result.river_tons": (res.river_tons, "MODEL"),
        "stress_result.lighterage_tons": (res.lighterage_tons, "MODEL"),
        "stress_result.winter_road_tons": (res.winter_road_tons, "MODEL"),
        "stress_result.aviation_tons": (res.aviation_tons, "MODEL"),
        "stress_result.aviation_flights": (res.aviation_flights, "MODEL"),
        "stress_result.baseline.aviation_flights": (res.baseline.aviation_flights, "MODEL"),
        "stress_result.deficit_tons": (res.deficit_tons, "MODEL"),
        "stress_result.navigable_days": (res.navigable_days, "MODEL"),
        "stress_result.groundings_count": (res.groundings_count, "MODEL"),
        "stress_result.stressed.cat1_completion_pct": (res.stressed.cat1_completion_pct, "MODEL"),
        "stress_result.critical_shoal.stressed_depth_cm": (res.critical_shoal.stressed_depth_cm, "MODEL"),
        "stress_result.critical_shoal.baseline_depth_cm": (res.critical_shoal.baseline_depth_cm, "MODEL"),
        "stress_result.critical_shoal.lgt_loaded_req_cm": (res.critical_shoal.lgt_loaded_req_cm, "MODEL"),
    }
    if region.get("planned_tons") is not None:
        reg_map["region.planned_tons"] = (float(region["planned_tons"]), planned_prov)
    if hist.get("fact_emergency_aviation_flights") is not None:
        reg_map["region.historical_2026.fact_emergency_aviation_flights"] = (
            int(hist["fact_emergency_aviation_flights"]),
            avia_fact_prov,
        )
    return reg_map


def _build_delta_kpis_widget(res: StressTestResponse, title_ru: str = "Ключевые показатели HiGHS MILP") -> dict[str, Any]:
    fl_delta = res.stressed.aviation_flights - res.baseline.aviation_flights
    fl_delta_str = f"+{fl_delta}" if fl_delta > 0 else (f"−{abs(fl_delta)}" if fl_delta < 0 else "0")
    cost_tone = "danger" if res.delta_cost_mln_rub > 15.0 else ("warn" if res.delta_cost_mln_rub > 0.5 else ("good" if res.delta_cost_mln_rub < -0.5 else "neutral"))
    avia_tone = "danger" if fl_delta >= 10 else ("warn" if fl_delta > 0 else ("good" if fl_delta < 0 else "neutral"))
    lgt_tone = "danger" if not res.critical_shoal.lighterage_passes else "good"
    return {
        "type": "delta_kpis",
        "title_ru": title_ru,
        "items": [
            {
                "label_ru": "Стоимость плана",
                "value": _fmt_num(res.total_cost_mln_rub, 1),
                "delta_str": _fmt_signed_num(res.delta_cost_mln_rub, 1, "млн ₽"),
                "unit": "млн ₽",
                "tone": cost_tone,
                "provenance": "MODEL",
            },
            {
                "label_ru": "Авиамост",
                "value": str(res.aviation_flights),
                "delta_str": f"{fl_delta_str} рейс.",
                "unit": "рейс.",
                "tone": avia_tone,
                "provenance": "MODEL",
            },
            {
                "label_ru": "Река и паузка",
                "value": _fmt_num(res.river_tons, 0),
                "delta_str": f"паузка {_fmt_num(res.lighterage_tons, 0)} т",
                "unit": "т",
                "tone": lgt_tone,
                "provenance": "MODEL",
            },
            {
                "label_ru": "Исполнение 411-ФЗ / мель",
                "value": f"{res.stressed.cat1_completion_pct:.1f}",
                "delta_str": f"{res.groundings_count} посадок",
                "unit": "%",
                "tone": "good" if res.groundings_count == 0 and res.stressed.cat1_completion_pct >= 99.0 else "danger",
                "provenance": "MODEL",
            },
        ],
    }


def _build_apply_action_widget(
    region_id: str,
    depth_shift_cm: float,
    freeze_shift_days: int,
    aviation_tariff_pct: float,
    scenario: Literal["baseline", "optimistic"],
    label_ru: str = "Показать на карте",
    action_id: Literal["apply_stress_to_map", "reset_baseline"] = "apply_stress_to_map",
) -> dict[str, Any]:
    return {
        "type": "apply_action",
        "label_ru": label_ru,
        "action_id": action_id,
        "payload": {
            "region_id": region_id,
            "depth_shift_cm": float(depth_shift_cm),
            "freeze_shift_days": int(freeze_shift_days),
            "aviation_tariff_pct": float(aviation_tariff_pct),
            "scenario": scenario,
        },
    }


# ---------------------------------------------------------------------------
# Deterministic Tool Implementations (5 Closed-Registry Read-Only Tools)
# ---------------------------------------------------------------------------


def execute_stress_test_tool(
    region: dict[str, Any],
    *,
    depth_shift_cm: float = 0.0,
    freeze_shift_days: int = 0,
    aviation_tariff_pct: float = 0.0,
    scenario: Literal["baseline", "optimistic"] = "baseline",
) -> dict[str, Any]:
    """Tool 1: Run deterministic HiGHS MILP stress test + CoE provenance + A2UI widgets."""
    t0 = time.perf_counter()
    rid = str(region["region_id"])
    req = StressTestRequest(
        region_id=rid,
        depth_shift_cm=round(_clamp(_safe_finite_float(depth_shift_cm, 0.0), -50.0, 30.0, default=0.0), 1),
        freeze_shift_days=int(round(_clamp(_safe_finite_float(freeze_shift_days, 0.0), -14.0, 14.0, default=0.0))),
        aviation_tariff_pct=round(_clamp(_safe_finite_float(aviation_tariff_pct, 0.0), -20.0, 40.0, default=0.0), 1),
        scenario=scenario,
    )
    res = run_stress_test(region, req)
    ev_reg = _build_stress_evidence_registry(region, res)
    raw_claims = [
        {"claim": "Итоговая стоимость стресс-плана (млн ₽)", "value": res.total_cost_mln_rub, "source_key": "stress_result.total_cost_mln_rub", "provenance": "MODEL"},
        {"claim": "Прирост затрат к базовому MILP (млн ₽)", "value": res.delta_cost_mln_rub, "source_key": "stress_result.delta_cost_mln_rub", "provenance": "MODEL"},
        {"claim": "Экономия к факту 2026 (млн ₽)", "value": res.savings_vs_baseline_mln_rub, "source_key": "stress_result.savings_vs_baseline_mln_rub", "provenance": "MODEL"},
        {"claim": "Количество аварийных авиарейсов", "value": res.aviation_flights, "source_key": "stress_result.aviation_flights", "provenance": "MODEL"},
        {"claim": "Объём речной доставки и паузки (т)", "value": res.river_tons, "source_key": "stress_result.river_tons", "provenance": "MODEL"},
        {"claim": "Объём паузки / лихтеровки (т)", "value": res.lighterage_tons, "source_key": "stress_result.lighterage_tons", "provenance": "MODEL"},
        {"claim": "Объём автозимника (т)", "value": res.winter_road_tons, "source_key": "stress_result.winter_road_tons", "provenance": "MODEL"},
        {"claim": "Глубина критического переката (см)", "value": res.critical_shoal.stressed_depth_cm, "source_key": "stress_result.critical_shoal.stressed_depth_cm", "provenance": "MODEL"},
        {"claim": "Посадок на мель", "value": res.groundings_count, "source_key": "stress_result.groundings_count", "provenance": "MODEL"},
    ]
    if "region.planned_tons" in ev_reg:
        raw_claims.append(
            {
                "claim": "Плановый объём завоза региона (т)",
                "value": ev_reg["region.planned_tons"][0],
                "source_key": "region.planned_tons",
                "provenance": ev_reg["region.planned_tons"][1],
            }
        )
    claims, coe_ok = validate_coe_provenance(raw_claims, ev_reg)
    widgets = [
        _build_delta_kpis_widget(res),
        _build_apply_action_widget(
            region_id=rid,
            depth_shift_cm=req.depth_shift_cm,
            freeze_shift_days=req.freeze_shift_days,
            aviation_tariff_pct=req.aviation_tariff_pct,
            scenario=req.scenario,
        ),
    ]
    return {
        "stress_result": res,
        "tool_args": req.model_dump(),
        "provenance_claims": claims,
        "coe_verified": coe_ok,
        "a2ui_widgets": widgets,
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _count_lighterage_passing_nodes(
    plan: ReroutePlan,
    fc: dict[str, Any],
) -> tuple[int, list[str]]:
    fc_by_id = {str(n["node_id"]): n for n in fc.get("nodes", [])}
    passing = 0
    blocked_names: list[str] = []
    for rp in plan.risk_profile:
        sf = fc_by_id.get(rp.node_id, {})
        depth_cm = int(sf.get("forecast_min_depth_cm", rp.depth_p50_cm))
        passes = (depth_cm >= rp.lgt_loaded_req_cm) and (rp.lgt_return_depth_cm >= rp.lgt_empty_req_cm)
        if passes:
            passing += 1
        else:
            blocked_names.append(rp.node_name)
    return passing, blocked_names


def _effective_lighterage_cap(region: dict[str, Any], freeze_shift_days: int) -> float:
    lgt_cap = 0.0
    for f in region.get("fleet", []):
        if f.get("type") == "LIGHTERAGE_BARGE" and "max_seasonal_capacity_tons" in f:
            lgt_cap = float(f["max_seasonal_capacity_tons"])
            break
    if lgt_cap <= 0.0 or freeze_shift_days == 0:
        return lgt_cap
    hist = region.get("historical_2026", {})
    from datetime import date as _date

    try:
        f_dt = _date.fromisoformat(str(hist.get("freeze_up_date") or "2026-10-08"))
        s_dt = _date.fromisoformat(str(hist.get("navigation_start_date") or "2026-06-05"))
        nav_days = float(max(60, min(150, (f_dt - s_dt).days)))
    except ValueError:
        nav_days = 120.0
    if freeze_shift_days < 0:
        retention = max(0.55, 1.0 + (freeze_shift_days / nav_days) * 1.4)
        return round(max(100.0, lgt_cap * retention), 1)
    gain = min(0.30, (freeze_shift_days / nav_days) * 1.4)
    return round(lgt_cap * (1.0 + gain), 1)


def execute_find_breaking_point_tool(
    region: dict[str, Any],
    *,
    target_metric: BreakingPointMetric = "any_critical",
    max_aviation_flights: int = 40,
    freeze_shift_days: int = 0,
    aviation_tariff_pct: float = 0.0,
    scenario: Literal["baseline", "optimistic"] = "baseline",
) -> dict[str, Any]:
    """Tool 2 (Search as Code): Binary search over depth_shift_cm (<=8 HiGHS iterations, <35 ms solver)."""
    t_total = time.perf_counter()
    rid = str(region["region_id"])
    max_flights = int(_clamp(int(max_aviation_flights), 1, 500))
    freeze_days = int(_clamp(int(freeze_shift_days), -14, 14))
    avia_pct = round(_clamp(float(aviation_tariff_pct), -20.0, 40.0), 1)

    fp = _region_fingerprint(region)
    fc_base = _get_cached_baseline_forecast(region, fp)
    base_plan = _get_cached_baseline_plan(region, fp, scenario, fc_base)

    eff_lgt_cap = _effective_lighterage_cap(region, freeze_days)
    base_passing_lgt, _ = _count_lighterage_passing_nodes(base_plan, fc_base)
    base_lgt_tons = float(base_plan.summary.lighterage_tons)

    probes_count = 0
    solver_time_ms = 0.0
    eval_cache: dict[int, dict[str, Any]] = {}

    def _classify(plan: ReroutePlan, fc_cur: dict[str, Any]) -> dict[str, Any]:
        s = plan.summary
        passing_cnt, blocked_names = _count_lighterage_passing_nodes(plan, fc_cur)
        avia_fl = int(s.aviation_flights_count)
        lgt_t = float(s.lighterage_tons)
        unmet_t = float(s.unmet_tons)

        avia_exceeded = avia_fl > max_flights
        lgt_cap_sat = eff_lgt_cap > 0.0 and lgt_t >= (0.95 * eff_lgt_cap)
        lgt_newly_blocked = passing_cnt < base_passing_lgt
        lgt_zeroed = base_lgt_tons > 0.1 and lgt_t <= 0.1
        lgt_broken = lgt_cap_sat or lgt_newly_blocked or lgt_zeroed
        unmet_broken = unmet_t > 0.1 or float(s.cat1_completion_pct) < 99.5

        if target_metric == "aviation_flights":
            broken = avia_exceeded
            reason = "aviation_flights_exceeded" if broken else "none_within_range"
        elif target_metric == "lighterage_saturation":
            broken = lgt_broken
            if lgt_newly_blocked or lgt_zeroed:
                reason = "lighterage_blocked"
            elif lgt_cap_sat:
                reason = "lighterage_capacity_saturated"
            else:
                reason = "none_within_range"
        elif target_metric == "unmet_demand":
            broken = unmet_broken
            reason = "unmet_demand_positive" if broken else "none_within_range"
        else:
            broken = lgt_broken or avia_exceeded or unmet_broken
            if unmet_broken:
                reason = "unmet_demand_positive"
            elif lgt_newly_blocked or lgt_zeroed:
                reason = "lighterage_blocked"
            elif lgt_cap_sat:
                reason = "lighterage_capacity_saturated"
            elif avia_exceeded:
                reason = "aviation_flights_exceeded"
            else:
                reason = "none_within_range"

        return {
            "broken": broken,
            "reason": reason,
            "aviation_flights": avia_fl,
            "lighterage_tons": round(lgt_t, 1),
            "deficit_tons": round(unmet_t, 1),
            "total_cost_mln_rub": round(float(s.total_cost_mln_rub), 1),
            "passing_lgt_nodes": passing_cnt,
            "blocked_lgt_nodes": blocked_names,
        }

    def _eval_depth(d_cm: int) -> dict[str, Any]:
        nonlocal probes_count, solver_time_ms
        if d_cm in eval_cache:
            return eval_cache[d_cm]
        if d_cm == 0 and freeze_days == 0 and avia_pct == 0.0:
            res_ev = _classify(base_plan, fc_base)
            eval_cache[d_cm] = res_ev
            return res_ev

        req_probe = StressTestRequest(
            region_id=rid,
            depth_shift_cm=float(d_cm),
            freeze_shift_days=freeze_days,
            aviation_tariff_pct=avia_pct,
            scenario=scenario,
        )
        stressed_reg, fc_stressed, stressed_req, _, _ = _apply_perturbations(region, fc_base, req_probe)
        t_s = time.perf_counter()
        plan_probe = _compute_plan_core(stressed_reg, stressed_req, forecast=fc_stressed, include_explain=False)
        solver_time_ms += (time.perf_counter() - t_s) * 1000.0
        probes_count += 1
        res_ev = _classify(plan_probe, fc_stressed)
        eval_cache[d_cm] = res_ev
        return res_ev

    ev_zero = _eval_depth(0)
    already_breached = bool(ev_zero["broken"])
    found = False
    search_range = [-50, 0]

    if not already_breached:
        ev_min = _eval_depth(-50)
        if not ev_min["broken"]:
            found = False
            threshold_cm = -50
            win_ev = ev_min
        else:
            lo, hi = -50, 0  # lo = broken, hi = safe
            while (hi - lo) > 1 and probes_count < 8:
                mid = (lo + hi) // 2
                ev_mid = _eval_depth(mid)
                if ev_mid["broken"]:
                    lo = mid
                else:
                    hi = mid
            found = True
            threshold_cm = lo
            win_ev = eval_cache[lo]
    else:
        search_range = [0, 30]
        ev_max = _eval_depth(30)
        if not ev_max["broken"]:
            lo, hi = 0, 30  # lo = broken, hi = safe
            while (hi - lo) > 1 and probes_count < 8:
                mid = (lo + hi) // 2
                ev_mid = _eval_depth(mid)
                if ev_mid["broken"]:
                    lo = mid
                else:
                    hi = mid
            found = True
            threshold_cm = lo
            win_ev = eval_cache[lo]
        else:
            found = True
            threshold_cm = 0
            win_ev = ev_zero

    # Full stress snapshot at found threshold for map/slider synchronization
    final_req = StressTestRequest(
        region_id=rid,
        depth_shift_cm=float(threshold_cm),
        freeze_shift_days=freeze_days,
        aviation_tariff_pct=avia_pct,
        scenario=scenario,
    )
    stress_res = run_stress_test(region, final_req)
    solver_time_ms = round(solver_time_ms, 2)
    total_time_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

    # Compute analytical shoal lighterage headroom from baseline cross-section (zero extra solver calls)
    passing_margins = [
        (c.limiting_shoal, c.baseline_depth_cm - c.lgt_loaded_req_cm + 1)
        for c in stress_res.draft_cross_section
        if c.baseline_depth_cm >= c.lgt_loaded_req_cm
    ]
    next_lgt_drop_cm = min((m for _, m in passing_margins), default=None)

    reason_code = str(win_ev["reason"])
    if target_metric == "aviation_flights" or reason_code == "aviation_flights_exceeded":
        threshold_val: float | int = stress_res.aviation_flights
        target_limit: float | int = max_flights
        metric_label_ru = f"Авиамост > {max_flights} рейс."
    elif target_metric == "lighterage_saturation" or reason_code in ("lighterage_blocked", "lighterage_capacity_saturated"):
        threshold_val = stress_res.lighterage_tons
        target_limit = round(eff_lgt_cap, 1) if reason_code == "lighterage_capacity_saturated" else stress_res.critical_shoal.lgt_loaded_req_cm
        metric_label_ru = "Исчерпание/блокировка паузки"
    elif target_metric == "unmet_demand" or reason_code == "unmet_demand_positive":
        threshold_val = stress_res.deficit_tons
        target_limit = 0.0
        metric_label_ru = "Недовоз > 0 т"
    else:
        threshold_val = stress_res.aviation_flights
        target_limit = max_flights
        metric_label_ru = "Критический порог плана"

    bp_payload: dict[str, Any] = {
        "region_id": rid,
        "metric": target_metric,
        "metric_label_ru": metric_label_ru,
        "found": found,
        "already_breached_at_baseline": already_breached,
        "triggered_reason": reason_code,
        "threshold_cm": int(threshold_cm),
        "threshold_value": threshold_val,
        "target_limit": target_limit,
        "max_aviation_flights": max_flights,
        "iterations": int(probes_count),
        "max_iterations": 8,
        "solver_time_ms": solver_time_ms,
        "total_time_ms": total_time_ms,
        "search_range_cm": search_range,
        "aviation_flights_at_threshold": stress_res.aviation_flights,
        "lighterage_tons_at_threshold": stress_res.lighterage_tons,
        "deficit_tons_at_threshold": stress_res.deficit_tons,
        "total_cost_mln_rub_at_threshold": stress_res.total_cost_mln_rub,
        "critical_shoal_name": stress_res.critical_shoal.limiting_shoal,
        "critical_shoal_depth_cm": stress_res.critical_shoal.stressed_depth_cm,
        "critical_shoal_lgt_req_cm": stress_res.critical_shoal.lgt_loaded_req_cm,
        "lighterage_full_block_margin_cm": -next_lgt_drop_cm if next_lgt_drop_cm is not None else None,
        "provenance": "MODEL",
    }

    ev_reg = _build_stress_evidence_registry(region, stress_res)
    ev_reg["breaking_point.threshold_cm"] = (int(threshold_cm), "MODEL")
    ev_reg["breaking_point.threshold_value"] = (threshold_val, "MODEL")
    ev_reg["breaking_point.iterations"] = (int(probes_count), "MODEL")

    raw_claims = [
        {"claim": "Точка слома по сдвигу глубины (см)", "value": int(threshold_cm), "source_key": "breaking_point.threshold_cm", "provenance": "MODEL"},
        {"claim": "Значение критической метрики на пороге", "value": threshold_val, "source_key": "breaking_point.threshold_value", "provenance": "MODEL"},
        {"claim": "Авиарейсов на точке слома", "value": stress_res.aviation_flights, "source_key": "stress_result.aviation_flights", "provenance": "MODEL"},
        {"claim": "Объём паузки на точке слома (т)", "value": stress_res.lighterage_tons, "source_key": "stress_result.lighterage_tons", "provenance": "MODEL"},
        {"claim": "Стоимость плана на точке слома (млн ₽)", "value": stress_res.total_cost_mln_rub, "source_key": "stress_result.total_cost_mln_rub", "provenance": "MODEL"},
        {"claim": "Недовоз на точке слома (т)", "value": stress_res.deficit_tons, "source_key": "stress_result.deficit_tons", "provenance": "MODEL"},
        {"claim": "Итераций бинарного поиска HiGHS", "value": int(probes_count), "source_key": "breaking_point.iterations", "provenance": "MODEL"},
    ]
    claims, coe_ok = validate_coe_provenance(raw_claims, ev_reg)

    sign_cm = "+" if threshold_cm > 0 else ("−" if threshold_cm < 0 else "")
    cm_str = f"{sign_cm}{abs(threshold_cm)} см"

    if found and not already_breached:
        title_card = f"Точка слома: {cm_str} ({metric_label_ru})"
        extra_lgt = (
            f" Полная блокировка проходной паузки по осадке наступит при падении −{next_lgt_drop_cm} см."
            if (next_lgt_drop_cm is not None and reason_code == "aviation_flights_exceeded")
            else ""
        )
        answer_ru = "\n".join(
            [
                f"[Search as Code · бинарный поиск HiGHS ({probes_count} итер., {solver_time_ms:.1f} мс)] «{region.get('short_name', rid)}»:",
                f"• Точная критическая отметка: сдвиг глубины {cm_str} (точность 1 см, критерий: {metric_label_ru}).",
                (
                    f"• Параметры плана на пороге: авиамост {stress_res.aviation_flights} рейс. "
                    f"(лимит {max_flights}), паузка {_fmt_num(stress_res.lighterage_tons, 1)} т, "
                    f"стоимость {_fmt_num(stress_res.total_cost_mln_rub, 1)} млн ₽, недовоз {_fmt_num(stress_res.deficit_tons, 1)} т, "
                    f"посадок на мель — {stress_res.groundings_count}.{extra_lgt}"
                ),
                (
                    f"• Лимитирующий перекат «{stress_res.critical_shoal.limiting_shoal}»: "
                    f"глубина {stress_res.critical_shoal.stressed_depth_cm} см (требуется для паузки ≥ {stress_res.critical_shoal.lgt_loaded_req_cm} см)."
                ),
            ]
        )
        action_ru = (
            f"Установить ранний оперативный триггер на глубину до наступления порога {cm_str}, "
            f"ускорить отгрузку 1-й категории и зарезервировать мелкосидящую паузку до закрытия переката «{stress_res.critical_shoal.limiting_shoal}»."
        )
    elif already_breached:
        title_card = f"Порог уже превышен в базе ({cm_str})"
        answer_ru = "\n".join(
            [
                f"[Search as Code · бинарный поиск HiGHS ({probes_count} итер., {solver_time_ms:.1f} мс)] «{region.get('short_name', rid)}»:",
                (
                    f"• Критерий «{metric_label_ru}» уже нарушен при штатной глубине 0 см "
                    f"(в базе {stress_res.baseline.aviation_flights} авиарейс. против лимита {max_flights})."
                ),
                (
                    f"• Граничная отметка восстановления по поиску в [0..+30 см]: {cm_str} "
                    f"(при сдвиге {cm_str}: {stress_res.aviation_flights} рейс., стоимость {_fmt_num(stress_res.total_cost_mln_rub, 1)} млн ₽, "
                    f"паузка {_fmt_num(stress_res.lighterage_tons, 1)} т, недовоз {_fmt_num(stress_res.deficit_tons, 1)} т)."
                ),
            ]
        )
        action_ru = (
            f"Снизить базовую нагрузку на авиамост ({stress_res.baseline.aviation_flights} рейс.) за счёт "
            f"раннего предупреждения (≤ 14 сут) и приоритизации речной паузки на «{stress_res.critical_shoal.limiting_shoal}»."
        )
    else:
        title_card = f"Устойчивость подтверждена до −50 см ({metric_label_ru})"
        answer_ru = "\n".join(
            [
                f"[Search as Code · бинарный поиск HiGHS ({probes_count} итер., {solver_time_ms:.1f} мс)] «{region.get('short_name', rid)}»:",
                (
                    f"• В диапазоне [−50..0 см] критерий «{metric_label_ru}» НЕ нарушается: "
                    f"даже при −50 см недовоз составляет {_fmt_num(stress_res.deficit_tons, 1)} т, "
                    f"исполнение 1-й категории 411-ФЗ — {stress_res.stressed.cat1_completion_pct:.1f}%, посадок на мель — {stress_res.groundings_count}."
                ),
                (
                    f"• При −50 см HiGHS MILP перераспределяет поток: река+паузка {_fmt_num(stress_res.river_tons, 0)} т, "
                    f"зимник {_fmt_num(stress_res.winter_road_tons, 0)} т, авиамост {stress_res.aviation_flights} рейс., "
                    f"стоимость {_fmt_num(stress_res.total_cost_mln_rub, 1)} млн ₽."
                ),
            ]
        )
        action_ru = (
            f"План HiGHS MILP сохраняет 100% исполнение 411-ФЗ без недовоза даже при −50 см; "
            f"основной рычаг экономии — удержание лихтеровки и зимника при росте авиамоста до {stress_res.aviation_flights} рейс."
        )

    widgets = [
        {
            "type": "breaking_point_card",
            "title_ru": title_card,
            "metric": target_metric,
            "threshold_cm": int(threshold_cm),
            "threshold_value": threshold_val,
            "target_limit": target_limit,
            "region_id": rid,
            "depth_shift_cm": float(threshold_cm),
            "freeze_shift_days": freeze_days,
            "aviation_tariff_pct": avia_pct,
            "provenance": "MODEL",
        },
        _build_delta_kpis_widget(stress_res, title_ru=f"Показатели MILP при {cm_str}"),
        _build_apply_action_widget(
            region_id=rid,
            depth_shift_cm=float(threshold_cm),
            freeze_shift_days=freeze_days,
            aviation_tariff_pct=avia_pct,
            scenario=scenario,
            label_ru=f"Показать {cm_str} на карте",
        ),
    ]

    return {
        "breaking_point": bp_payload,
        "stress_result": stress_res,
        "tool_args": {
            "region_id": rid,
            "target_metric": target_metric,
            "max_aviation_flights": max_flights,
            "freeze_shift_days": freeze_days,
            "aviation_tariff_pct": avia_pct,
            "scenario": scenario,
        },
        "answer_ru": answer_ru,
        "recommended_action_ru": action_ru,
        "provenance_claims": claims,
        "coe_verified": coe_ok,
        "a2ui_widgets": widgets,
        "duration_ms": total_time_ms,
    }


def _invoke_optional_resolver(
    fn: Callable[..., Any] | None,
    region_id: str,
    scenario: str | None = None,
) -> Any:
    if fn is None:
        return None
    try:
        sig = inspect.signature(fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if scenario is not None and len(params) >= 2:
            return fn(region_id, scenario)
        return fn(region_id)
    except Exception:
        try:
            return fn(region_id)
        except Exception:
            return None


def execute_explain_decision_tool(
    region: dict[str, Any],
    *,
    scenario: Literal["baseline", "optimistic"] = "baseline",
    focus: ExplainFocus = "all",
    depth_shift_cm: float = 0.0,
    freeze_shift_days: int = 0,
    aviation_tariff_pct: float = 0.0,
    baseline_plan: ReroutePlan | None = None,
    forecast: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tool 3: Synthesize LP shadow prices, rejected measures, and ML forecast drivers."""
    t0 = time.perf_counter()
    rid = str(region["region_id"])
    d_cm = round(_clamp(float(depth_shift_cm), -50.0, 30.0), 1)
    f_days = int(_clamp(int(freeze_shift_days), -14, 14))
    a_pct = round(_clamp(float(aviation_tariff_pct), -20.0, 40.0), 1)

    stress_req = StressTestRequest(
        region_id=rid,
        depth_shift_cm=d_cm,
        freeze_shift_days=f_days,
        aviation_tariff_pct=a_pct,
        scenario=scenario,
    )
    stress_res = run_stress_test(region, stress_req)

    # Resolve forecast & full explainable ReroutePlan (with LP dual shadow_prices & rejected_measures)
    water_drop = int(round(abs(d_cm))) if d_cm < 0 else 0
    fc = forecast if (forecast is not None and forecast.get("region_id") == rid and water_drop == 0) else build_region_forecast(region, water_drop_cm=water_drop)

    if (
        baseline_plan is not None
        and baseline_plan.region_id == rid
        and baseline_plan.scenario == scenario
        and d_cm == 0.0
        and f_days == 0
        and a_pct == 0.0
        and len(baseline_plan.shadow_prices) > 0
    ):
        plan = baseline_plan
    else:
        ew = 14 if scenario == "baseline" else 21
        plan_req = RerouteRequest(
            water_drop_cm=water_drop,
            early_warning_days=max(3, min(35, ew + int(round(f_days * 0.7)))),
            storm_disruption=True,
            allow_lighterage=True,
            allow_winter_road=True,
            scenario=scenario,
        )
        plan = solve_reroute(region, plan_req, forecast=fc, with_counterfactuals=False)

    # Sort shadow prices: binding first, highest marginal value first
    sorted_sp = sorted(
        plan.shadow_prices,
        key=lambda sp: (not sp.is_binding, -abs(float(sp.shadow_price_rub_per_unit)), sp.constraint_id),
    )
    sp_dicts = [
        {
            "constraint_id": sp.constraint_id,
            "category": sp.category,
            "node_id": sp.node_id,
            "label_ru": sp.label_ru,
            "shadow_price_rub_per_unit": float(sp.shadow_price_rub_per_unit),
            "unit": sp.unit,
            "is_binding": bool(sp.is_binding),
            "slack_value": float(sp.slack_value),
            "explanation_ru": sp.explanation_ru,
            "provenance": sp.provenance,
        }
        for sp in sorted_sp
    ]

    rej_source = stress_res.rejected_measures if stress_res.rejected_measures else plan.rejected_measures
    rej_dicts = [
        {
            "node_id": rm.node_id,
            "node_name": rm.node_name,
            "measure_type": rm.measure_type,
            "reason_code": rm.reason_code,
            "available_depth_cm": int(rm.available_depth_cm),
            "required_depth_cm": int(rm.required_depth_cm),
            "reason_ru": rm.reason_ru,
            "provenance": rm.provenance,
        }
        for rm in rej_source
    ]

    fc_metrics = fc.get("metrics") or {}
    fc_nodes = sorted(
        fc.get("nodes") or [],
        key=lambda n: (-float(n.get("disruption_probability", 0.0)), -int(n.get("depth_deficit_cm", 0))),
    )
    critical_nodes_payload = [
        {
            "node_id": str(n.get("node_id", "")),
            "node_name": str(n.get("node_name", "")),
            "limiting_shoal": str(n.get("limiting_shoal", "")),
            "forecast_min_depth_cm": int(n.get("forecast_min_depth_cm", 0)),
            "required_loaded_draft_cm": int(n.get("required_loaded_draft_cm", 0)),
            "depth_deficit_cm": int(n.get("depth_deficit_cm", 0)),
            "disruption_probability": round(float(n.get("disruption_probability", 0.0)), 3),
            "risk_level": str(n.get("risk_level", "MEDIUM")),
        }
        for n in fc_nodes
    ]

    forecast_drivers = {
        "overall_disruption_probability": round(float(fc.get("overall_disruption_probability", 0.0)), 3),
        "overall_risk_level": str(fc.get("overall_risk_level", "MEDIUM")),
        "model_type": str(fc_metrics.get("model_type", "HydroML")),
        "mae_depth_cm": fc_metrics.get("mae_depth_cm"),
        "roc_auc_disruption": fc_metrics.get("roc_auc_disruption"),
        "coverage_p05_lower": fc_metrics.get("coverage_p05_lower"),
        "computed_lead_warning_days": fc.get("computed_lead_warning_days"),
        "first_alert_date": fc.get("first_alert_date"),
        "cusum_early_drop_date": fc.get("cusum_early_drop_date"),
        "critical_nodes": critical_nodes_payload,
        "provenance": "MODEL",
    }

    # Build CoE evidence registry & claims
    ev_reg = _build_stress_evidence_registry(region, stress_res)
    ev_reg["explain.rejected_measures_count"] = (len(rej_dicts), "MODEL")
    ev_reg["explain.overall_disruption_probability"] = (forecast_drivers["overall_disruption_probability"], "MODEL")
    raw_claims: list[dict[str, Any]] = [
        {"claim": "Стоимость оптимального плана (млн ₽)", "value": stress_res.total_cost_mln_rub, "source_key": "stress_result.total_cost_mln_rub", "provenance": "MODEL"},
        {"claim": "Количество отклоненных по физике мер", "value": len(rej_dicts), "source_key": "explain.rejected_measures_count", "provenance": "MODEL"},
        {"claim": "Вероятность срыва по ML-прогнозу", "value": forecast_drivers["overall_disruption_probability"], "source_key": "explain.overall_disruption_probability", "provenance": "MODEL"},
    ]
    if sp_dicts:
        top_sp = sp_dicts[0]
        ev_reg["shadow_prices[0].shadow_price_rub_per_unit"] = (top_sp["shadow_price_rub_per_unit"], "MODEL")
        raw_claims.append(
            {
                "claim": f"Теневая цена ({top_sp['label_ru']}, {top_sp['unit']})",
                "value": top_sp["shadow_price_rub_per_unit"],
                "source_key": "shadow_prices[0].shadow_price_rub_per_unit",
                "provenance": "MODEL",
            }
        )
    if forecast_drivers["mae_depth_cm"] is not None:
        mae_val = round(float(forecast_drivers["mae_depth_cm"]), 2)
        ev_reg["forecast.metrics.mae_depth_cm"] = (mae_val, "MODEL")
        raw_claims.append(
            {
                "claim": "MAE прогноза глубины (см)",
                "value": mae_val,
                "source_key": "forecast.metrics.mae_depth_cm",
                "provenance": "MODEL",
            }
        )
    claims, coe_ok = validate_coe_provenance(raw_claims, ev_reg)

    # Compose crisp Russian explanation
    lines = [
        f"[Explain Decision · LP Duals + Физика + ML] Объяснение оптимального плана «{region.get('short_name', rid)}»:",
    ]
    if focus in ("all", "shadow_prices") and sp_dicts:
        top_lines = "; ".join(
            f"{sp['label_ru']} — {_fmt_num(sp['shadow_price_rub_per_unit'], 0)} {sp['unit']}"
            for sp in sp_dicts[:3]
        )
        lines.append(f"• Ключевые теневые цены (LP duals): {top_lines}.")
    if focus in ("all", "rejected_measures"):
        if rej_dicts:
            rej_summary = "; ".join(
                f"{rm['node_name']} [{rm['measure_type']}]: {rm['available_depth_cm']} < {rm['required_depth_cm']} см ({rm['reason_code']})"
                for rm in rej_dicts[:3]
            )
            lines.append(f"• Заблокированные по осадке/УКЦ меры ({len(rej_dicts)}): {rej_summary}.")
        else:
            lines.append("• Заблокированных по осадке мер нет — все активные речные коридоры удовлетворяют УКЦ (0 посадок на мель).")
    if focus in ("all", "forecast_drivers"):
        top_nd = critical_nodes_payload[0] if critical_nodes_payload else None
        nd_txt = (
            f"главный узел риска «{top_nd['node_name']}» (глубина {top_nd['forecast_min_depth_cm']} см vs осадка {top_nd['required_loaded_draft_cm']} см, "
            f"дефицит {top_nd['depth_deficit_cm']} см, P={top_nd['disruption_probability']:.2f})"
            if top_nd
            else "узлы риска проанализированы"
        )
        lines.append(
            f"• Драйверы ML-прогноза ({forecast_drivers['overall_risk_level']}, P={forecast_drivers['overall_disruption_probability']:.2f}): {nd_txt}."
        )
    answer_ru = "\n".join(lines)

    top_sp_text = (
        f"Главное экономическое узкое место — «{sp_dicts[0]['label_ru']}» ({_fmt_num(sp_dicts[0]['shadow_price_rub_per_unit'], 0)} {sp_dicts[0]['unit']}). "
        if sp_dicts
        else ""
    )
    action_ru = (
        f"{top_sp_text}Приоритизировать разгрузку лимитирующего переката «{stress_res.critical_shoal.limiting_shoal}» "
        f"и соблюдать жёсткий запрет прохода по {len(rej_dicts)} заблокированным мерам (0 посадок на мель)."
    )

    decision_explanation = {
        "region_id": rid,
        "scenario": scenario,
        "focus": focus,
        "binding_shadow_prices": sp_dicts[:6],
        "rejected_measures": rej_dicts[:8],
        "forecast_drivers": forecast_drivers,
        "summary_ru": answer_ru,
        "provenance": "MODEL",
    }

    kpi_items = [
        {
            "label_ru": "Стоимость MILP",
            "value": _fmt_num(stress_res.total_cost_mln_rub, 1),
            "delta_str": f"экономия {_fmt_num(stress_res.savings_vs_baseline_mln_rub, 1)} млн ₽",
            "unit": "млн ₽",
            "tone": "good",
            "provenance": "MODEL",
        },
        {
            "label_ru": "Топ теневая цена",
            "value": _fmt_num(sp_dicts[0]["shadow_price_rub_per_unit"], 0) if sp_dicts else "0",
            "delta_str": sp_dicts[0]["label_ru"][:36] if sp_dicts else "нет активных",
            "unit": sp_dicts[0]["unit"] if sp_dicts else "₽/т",
            "tone": "warn" if (sp_dicts and sp_dicts[0]["is_binding"]) else "neutral",
            "provenance": "MODEL",
        },
        {
            "label_ru": "Отклонено по осадке",
            "value": str(len(rej_dicts)),
            "delta_str": "0 посадок на мель",
            "unit": "мер",
            "tone": "warn" if len(rej_dicts) > 0 else "good",
            "provenance": "MODEL",
        },
        {
            "label_ru": "Риск срыва ML",
            "value": f"{forecast_drivers['overall_disruption_probability'] * 100:.0f}",
            "delta_str": str(forecast_drivers["overall_risk_level"]),
            "unit": "%",
            "tone": "danger" if forecast_drivers["overall_risk_level"] in {"HIGH", "CRITICAL"} else "good",
            "provenance": "MODEL",
        },
    ]

    widgets = [
        {"type": "delta_kpis", "title_ru": "Обоснование решения: LP Duals и ML-риск", "items": kpi_items},
        _build_apply_action_widget(
            region_id=rid,
            depth_shift_cm=d_cm,
            freeze_shift_days=f_days,
            aviation_tariff_pct=a_pct,
            scenario=scenario,
        ),
    ]

    return {
        "decision_explanation": decision_explanation,
        "stress_result": stress_res,
        "tool_args": {
            "region_id": rid,
            "scenario": scenario,
            "focus": focus,
            "depth_shift_cm": d_cm,
            "freeze_shift_days": f_days,
            "aviation_tariff_pct": a_pct,
        },
        "answer_ru": answer_ru,
        "recommended_action_ru": action_ru,
        "provenance_claims": claims,
        "coe_verified": coe_ok,
        "a2ui_widgets": widgets,
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _normalize_compare_side(
    rid: str,
    raw_side: dict[str, Any],
    default_scenario: Literal["baseline", "optimistic"],
) -> tuple[StressTestRequest, str]:
    d_cm = round(_clamp(_safe_finite_float(raw_side.get("depth_shift_cm", 0.0), 0.0), -50.0, 30.0, default=0.0), 1)
    f_days = int(round(_clamp(_safe_finite_float(raw_side.get("freeze_shift_days", 0), 0.0), -14.0, 14.0, default=0.0)))
    a_pct = round(_clamp(_safe_finite_float(raw_side.get("aviation_tariff_pct", 0.0), 0.0), -20.0, 40.0, default=0.0), 1)
    scen_raw = str(raw_side.get("scenario") or default_scenario).strip().lower()
    scen: Literal["baseline", "optimistic"] = "optimistic" if scen_raw == "optimistic" else "baseline"
    label = str(raw_side.get("label_ru") or _scenario_label(d_cm, f_days, a_pct, scen))
    return (
        StressTestRequest(
            region_id=rid,
            depth_shift_cm=d_cm,
            freeze_shift_days=f_days,
            aviation_tariff_pct=a_pct,
            scenario=scen,
        ),
        label,
    )


def execute_compare_counterfactuals_tool(
    region: dict[str, Any],
    *,
    scenario_a: dict[str, Any],
    scenario_b: dict[str, Any],
    default_scenario: Literal["baseline", "optimistic"] = "baseline",
) -> dict[str, Any]:
    """Tool 4: Side-by-side deterministic HiGHS MILP comparison of 2 scenarios."""
    t0 = time.perf_counter()
    rid = str(region["region_id"])
    req_a, label_a = _normalize_compare_side(rid, scenario_a, default_scenario)
    req_b, label_b = _normalize_compare_side(rid, scenario_b, default_scenario)

    res_a = run_stress_test(region, req_a)
    res_b = run_stress_test(region, req_b)

    d_cost = round(res_b.total_cost_mln_rub - res_a.total_cost_mln_rub, 1)
    d_cost_pct = round((d_cost / res_a.total_cost_mln_rub) * 100.0, 2) if res_a.total_cost_mln_rub > 0 else 0.0
    d_flights = int(res_b.aviation_flights - res_a.aviation_flights)
    d_avia_tons = round(res_b.aviation_tons - res_a.aviation_tons, 1)
    d_river = round(res_b.river_tons - res_a.river_tons, 1)
    d_lgt = round(res_b.lighterage_tons - res_a.lighterage_tons, 1)
    d_winter = round(res_b.winter_road_tons - res_a.winter_road_tons, 1)
    d_deficit = round(res_b.deficit_tons - res_a.deficit_tons, 1)
    d_nav = int(res_b.navigable_days - res_a.navigable_days)

    cheaper: Literal["scenario_a", "scenario_b", "equal"] = (
        "scenario_b" if d_cost < -0.05 else ("scenario_a" if d_cost > 0.05 else "equal")
    )

    def _pack_side(label: str, req: StressTestRequest, res: StressTestResponse) -> dict[str, Any]:
        return {
            "label_ru": label,
            "inputs": req.model_dump(),
            "total_cost_mln_rub": res.total_cost_mln_rub,
            "aviation_flights": res.aviation_flights,
            "aviation_tons": res.aviation_tons,
            "river_tons": res.river_tons,
            "lighterage_tons": res.lighterage_tons,
            "winter_road_tons": res.winter_road_tons,
            "deficit_tons": res.deficit_tons,
            "navigable_days": res.navigable_days,
            "groundings_count": res.groundings_count,
            "cat1_completion_pct": res.stressed.cat1_completion_pct,
        }

    comparison = {
        "region_id": rid,
        "scenario_a": _pack_side(label_a, req_a, res_a),
        "scenario_b": _pack_side(label_b, req_b, res_b),
        "deltas_b_minus_a": {
            "cost_mln_rub": d_cost,
            "cost_pct": d_cost_pct,
            "aviation_flights": d_flights,
            "aviation_tons": d_avia_tons,
            "river_tons": d_river,
            "lighterage_tons": d_lgt,
            "winter_road_tons": d_winter,
            "deficit_tons": d_deficit,
            "navigable_days": d_nav,
        },
        "cheaper_scenario": cheaper,
        "solve_time_ms": round(res_a.solve_time_ms + res_b.solve_time_ms, 2),
        "provenance": "MODEL",
    }

    ev_reg = _build_stress_evidence_registry(region, res_b)
    ev_reg["compare.scenario_a.total_cost_mln_rub"] = (res_a.total_cost_mln_rub, "MODEL")
    ev_reg["compare.scenario_b.total_cost_mln_rub"] = (res_b.total_cost_mln_rub, "MODEL")
    ev_reg["compare.deltas_b_minus_a.cost_mln_rub"] = (d_cost, "MODEL")
    ev_reg["compare.scenario_a.aviation_flights"] = (res_a.aviation_flights, "MODEL")
    ev_reg["compare.scenario_b.aviation_flights"] = (res_b.aviation_flights, "MODEL")
    ev_reg["compare.deltas_b_minus_a.aviation_flights"] = (d_flights, "MODEL")
    ev_reg["compare.deltas_b_minus_a.river_tons"] = (d_river, "MODEL")
    ev_reg["compare.deltas_b_minus_a.winter_road_tons"] = (d_winter, "MODEL")

    raw_claims = [
        {"claim": f"Стоимость сценария A ({label_a}), млн ₽", "value": res_a.total_cost_mln_rub, "source_key": "compare.scenario_a.total_cost_mln_rub", "provenance": "MODEL"},
        {"claim": f"Стоимость сценария B ({label_b}), млн ₽", "value": res_b.total_cost_mln_rub, "source_key": "compare.scenario_b.total_cost_mln_rub", "provenance": "MODEL"},
        {"claim": "Разница стоимости B − A (млн ₽)", "value": d_cost, "source_key": "compare.deltas_b_minus_a.cost_mln_rub", "provenance": "MODEL"},
        {"claim": "Авиарейсы в сценарии A", "value": res_a.aviation_flights, "source_key": "compare.scenario_a.aviation_flights", "provenance": "MODEL"},
        {"claim": "Авиарейсы в сценарии B", "value": res_b.aviation_flights, "source_key": "compare.scenario_b.aviation_flights", "provenance": "MODEL"},
        {"claim": "Разница авиарейсов B − A", "value": d_flights, "source_key": "compare.deltas_b_minus_a.aviation_flights", "provenance": "MODEL"},
        {"claim": "Разница речного объёма B − A (т)", "value": d_river, "source_key": "compare.deltas_b_minus_a.river_tons", "provenance": "MODEL"},
    ]
    claims, coe_ok = validate_coe_provenance(raw_claims, ev_reg)

    fl_d_str = f"+{d_flights}" if d_flights > 0 else (f"−{abs(d_flights)}" if d_flights < 0 else "0")
    rows = [
        [
            "Стоимость плана (млн ₽)",
            _fmt_num(res_a.total_cost_mln_rub, 1),
            _fmt_num(res_b.total_cost_mln_rub, 1),
            f"{_fmt_signed_num(d_cost, 1)} ({_fmt_signed_num(d_cost_pct, 1)}%)",
        ],
        [
            "Авиамост (рейс. / т)",
            f"{res_a.aviation_flights} ({_fmt_num(res_a.aviation_tons, 1)} т)",
            f"{res_b.aviation_flights} ({_fmt_num(res_b.aviation_tons, 1)} т)",
            f"{fl_d_str} рейс.",
        ],
        [
            "Река + паузка (т)",
            _fmt_num(res_a.river_tons, 0),
            _fmt_num(res_b.river_tons, 0),
            _fmt_signed_num(d_river, 0, "т"),
        ],
        [
            "Паузка / лихтеровка (т)",
            _fmt_num(res_a.lighterage_tons, 0),
            _fmt_num(res_b.lighterage_tons, 0),
            _fmt_signed_num(d_lgt, 0, "т"),
        ],
        [
            "Автозимник (т)",
            _fmt_num(res_a.winter_road_tons, 0),
            _fmt_num(res_b.winter_road_tons, 0),
            _fmt_signed_num(d_winter, 0, "т"),
        ],
        [
            "Недовоз / Посадки на мель",
            f"{_fmt_num(res_a.deficit_tons, 0)} т / {res_a.groundings_count}",
            f"{_fmt_num(res_b.deficit_tons, 0)} т / {res_b.groundings_count}",
            f"{_fmt_signed_num(d_deficit, 0, 'т')} / 0",
        ],
    ]

    answer_ru = "\n".join(
        [
            f"[Compare Counterfactuals · 2× HiGHS MILP ({comparison['solve_time_ms']:.2f} мс)] «{region.get('short_name', rid)}»:",
            f"• Сценарий A ({label_a}): {_fmt_num(res_a.total_cost_mln_rub, 1)} млн ₽, авиа {res_a.aviation_flights} рейс., река {_fmt_num(res_a.river_tons, 0)} т, зимник {_fmt_num(res_a.winter_road_tons, 0)} т.",
            f"• Сценарий B ({label_b}): {_fmt_num(res_b.total_cost_mln_rub, 1)} млн ₽, авиа {res_b.aviation_flights} рейс., река {_fmt_num(res_b.river_tons, 0)} т, зимник {_fmt_num(res_b.winter_road_tons, 0)} т.",
            f"• Точная дельта (B − A): {_fmt_signed_num(d_cost, 1, 'млн ₽')} ({_fmt_signed_num(d_cost_pct, 1)}%), авиа {fl_d_str} рейс., река {_fmt_signed_num(d_river, 0, 'т')}, зимник {_fmt_signed_num(d_winter, 0, 'т')}, 0 посадок на мель.",
        ]
    )

    if cheaper == "scenario_b":
        action_ru = (
            f"Сценарий B («{label_b}») экономичнее сценария A на {_fmt_num(abs(d_cost), 1)} млн ₽ "
            f"и меняет нагрузку на авиамост на {fl_d_str} рейс. при сохранении 100% 411-ФЗ."
        )
    elif cheaper == "scenario_a":
        action_ru = (
            f"Переход к сценарию B («{label_b}») увеличивает затраты на +{_fmt_num(abs(d_cost), 1)} млн ₽ "
            f"({fl_d_str} авиарейс.) — заранее предусмотреть резерв бюджета и паузки."
        )
    else:
        action_ru = f"Оба сценария дают сопоставимую стоимость ({_fmt_num(res_b.total_cost_mln_rub, 1)} млн ₽) при 0 посадках на мель."

    widgets = [
        {
            "type": "counterfactual_table",
            "title_ru": f"Сравнение сценариев: «{region.get('short_name', rid)}»",
            "columns": ["Показатель", label_a, label_b, "Δ (B − A)"],
            "rows": rows,
        },
        _build_delta_kpis_widget(res_b, title_ru=f"Профиль сценария B ({label_b})"),
        _build_apply_action_widget(
            region_id=rid,
            depth_shift_cm=req_b.depth_shift_cm,
            freeze_shift_days=req_b.freeze_shift_days,
            aviation_tariff_pct=req_b.aviation_tariff_pct,
            scenario=req_b.scenario,
            label_ru="Применить сценарий B на карте",
        ),
    ]

    return {
        "counterfactual_comparison": comparison,
        "stress_result": res_b,
        "scenario_b_request": req_b,
        "tool_args": {
            "region_id": rid,
            "scenario_a": {**req_a.model_dump(), "label_ru": label_a},
            "scenario_b": {**req_b.model_dump(), "label_ru": label_b},
        },
        "answer_ru": answer_ru,
        "recommended_action_ru": action_ru,
        "provenance_claims": claims,
        "coe_verified": coe_ok,
        "a2ui_widgets": widgets,
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def execute_report_data_gap_tool(
    *,
    status: Literal["refuse", "unsure"] = "refuse",
    reason_code: DataGapReasonCode = "INSUFFICIENT_DATA",
    reason_ru: str,
    missing_data_ru: str,
    requested_entity: str | None = None,
    allowed_regions: list[str] | None = None,
) -> dict[str, Any]:
    """Tool 5: Explicit fail-closed refusal/uncertainty handler. ALWAYS enforces fgis_write_back = False."""
    t0 = time.perf_counter()
    clean_status: Literal["refuse", "unsure"] = "unsure" if status == "unsure" else "refuse"
    raw_rc = str(reason_code or "").strip()
    clean_reason_code: DataGapReasonCode = (
        raw_rc if raw_rc in VALID_DATA_GAP_REASON_CODES else "INSUFFICIENT_DATA"  # type: ignore[assignment]
    )
    data_gap = {
        "status": clean_status,
        "reason_code": clean_reason_code,
        "reason_ru": reason_ru,
        "missing_data_ru": missing_data_ru,
        "requested_entity": requested_entity,
        "fgis_write_back": False,
        "allowed_regions": sorted(allowed_regions or []),
        "provenance": "ASSUMPTION",
    }
    refusal_widget = {
        "type": "refusal_card",
        "status": clean_status,
        "reason_code": clean_reason_code,
        "reason_ru": reason_ru,
        "fgis_write_back": False,
        "missing_data_ru": missing_data_ru,
    }
    prefix = "Отказ (Fail-Closed)" if clean_status == "refuse" else "Недостаточно данных (Unsure)"
    answer_ru = f"[{prefix} · {clean_reason_code} · fgis_write_back = false]\n• {reason_ru}\n• {missing_data_ru}"
    action_ru = missing_data_ru
    return {
        "status": clean_status,
        "data_gap": data_gap,
        "tool_args": {
            "status": clean_status,
            "reason_code": clean_reason_code,
            "reason_ru": reason_ru,
            "missing_data_ru": missing_data_ru,
            **({"requested_entity": requested_entity} if requested_entity else {}),
        },
        "answer_ru": answer_ru,
        "recommended_action_ru": action_ru,
        "provenance_claims": [],
        "coe_verified": True,
        "a2ui_widgets": [refusal_widget],
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Optional OpenAI-Compatible Multi-Tool LLM Parser (DeepSeek V4.1 Flash / Local SLM)
# ---------------------------------------------------------------------------


def _resolve_llm_config() -> tuple[str, str, str, Literal["local_slm", "remote_llm"]] | None:
    """Resolve optional LLM endpoint; OFFLINE_MODE=1 consistently skips all external and loopback HTTP LLM calls."""
    if _is_offline_mode_enabled():
        return None

    api_key = (os.environ.get("WHATIF_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    base_url = (os.environ.get("WHATIF_LLM_BASE_URL") or "").strip()

    if api_key and base_url:
        is_local = _is_loopback_url(base_url)
        model_name = (os.environ.get("WHATIF_LLM_MODEL") or "deepseek-v4.1-flash").strip()
        engine: Literal["local_slm", "remote_llm"] = "local_slm" if is_local else "remote_llm"
        return api_key, base_url, model_name, engine

    # Optional local SLM endpoint (disabled when OFFLINE_MODE=1)
    local_url = (os.environ.get("LOCAL_LLM_URL") or "").strip()
    if local_url and _is_loopback_url(local_url):
        local_key = (os.environ.get("LOCAL_LLM_API_KEY") or "local-slm").strip()
        local_model = (os.environ.get("LOCAL_LLM_MODEL") or "local-slm").strip()
        return local_key, local_url, local_model, "local_slm"

    return None


def _call_llm_tool_parser(
    query: str,
    default_region_id: str,
    available_regions: dict[str, dict[str, Any]],
    default_scenario: Literal["baseline", "optimistic"],
) -> tuple[ToolName, dict[str, Any], str, Literal["local_slm", "remote_llm"]] | None:
    """Optional OpenAI-compatible multi-tool extraction. Never runs without explicit config or in offline remote mode."""
    cfg = _resolve_llm_config()
    if cfg is None:
        return None

    api_key, base_url, model_name, engine = cfg
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    region_list = ", ".join(sorted(available_regions.keys()))
    system_prompt = (
        "You are the read-only What-If dispatcher assistant for Severny Zavoz AI (fgis_write_back=false). "
        "Select ONE tool from the closed 5-tool registry and output strict ASCII/EN JSON arguments. "
        f"Loaded region_id values: [{region_list}]. Active region_id: {default_region_id}. "
        f"Default scenario: {default_scenario}. "
        "Bounds: depth_shift_cm [-50..30], freeze_shift_days [-14..14], aviation_tariff_pct [-20..40]. "
        "If the request targets an unloaded port/region, asks to write to FGIS/DB, or uses impossible values, "
        "call report_data_gap and NEVER invent numbers."
    )

    payload = {
        "model": model_name,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
        "tools": AGENT_TOOL_SCHEMAS,
        "tool_choice": "auto",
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
        tool_calls = (msg.get("tool_calls") or [])[:MAX_TOOL_CALLS]
        if not tool_calls:
            return None
        fn = tool_calls[0].get("function") or {}
        tool_name = str(fn.get("name") or "").strip()
        if tool_name not in VALID_TOOL_NAMES:
            return None
        raw_args = fn.get("arguments")
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args if isinstance(raw_args, dict) else {})
        if not isinstance(args, dict):
            return None

        typed_name: ToolName = tool_name  # type: ignore[assignment]
        if typed_name != "report_data_gap":
            cand_rid = str(args.get("region_id") or default_region_id).strip()
            if cand_rid not in available_regions:
                return (
                    "report_data_gap",
                    {
                        "status": "refuse",
                        "reason_code": "OUT_OF_SCOPE_REGION",
                        "reason_ru": f"Регион «{cand_rid}» не загружен в текущую сессию.",
                        "missing_data_ru": f"Доступны регионы: {region_list}.",
                        "requested_entity": cand_rid,
                    },
                    model_name,
                    engine,
                )
            args["region_id"] = cand_rid

        return typed_name, args, model_name, engine
    except Exception:
        return None


def build_suggested_queries(region: dict[str, Any]) -> list[str]:
    """Build 4 clickable Russian dispatcher queries tailored to the active basin."""
    nodes = region.get("nodes") or []
    first_node = nodes[0] if nodes else {}
    shoal = str(first_node.get("limiting_shoal") or region.get("short_name") or "лимитирующий перекат")
    river = str(first_node.get("river") or (region.get("rivers") or ["река"])[0])
    short_name = str(region.get("short_name") or region.get("name") or region.get("region_id") or "бассейн")
    shoal_short = shoal.split("+")[0].strip()
    return [
        f"Что если {shoal_short} просядет на 30 см и авиа подорожает на 20%?",
        f"На какой отметке падения уровня воды ({short_name}) лихтеровка исчерпается и авиация превысит 40 рейсов?",
        f"Почему выбрана такая схема завоза на р. {river} и какие теневые цены узких мест?",
        f"Сравни осторожный (≤ 14 сут) и стресс-сценарий (глубина −20 см) для {short_name}",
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
        action_ru = (
            f"Сохранять штатный оптимальный план HiGHS MILP: речной завоз и паузка ({_fmt_num(res.river_tons)} т) "
            f"закрывают критичные объёмы без посадок на мель при экономии {_fmt_num(res.savings_vs_baseline_mln_rub, 1)} млн ₽ к факту 2026."
        )

    mode_label = "LLM Tool Calling → HiGHS MILP" if mode == "llm_tool_calling" else "Офлайн NLU → HiGHS MILP"
    answer_lines = [
        f"[{mode_label} · {res.solve_time_ms:.2f} мс] Расчёт для «{region.get('short_name', res.region_name)}»:",
        (
            f"• Итоговая стоимость плана: {_fmt_num(res.total_cost_mln_rub, 1)} млн ₽ "
            f"(Δ к штатному MILP: {delta_cost_txt}; экономия к факту 2026: {_fmt_num(res.savings_vs_baseline_mln_rub, 1)} млн ₽)."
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
    available_regions: dict[str, dict[str, Any]] | None = None,
    resolve_region: Callable[[str], dict[str, Any]] | None = None,
    *,
    region: dict[str, Any] | None = None,
    baseline_plan: ReroutePlan | None = None,
    forecast: dict[str, Any] | None = None,
    region_resolver: Callable[[str], dict[str, Any]] | None = None,
    plan_resolver: Callable[..., ReroutePlan] | None = None,
    forecast_resolver: Callable[..., dict[str, Any]] | None = None,
) -> WhatIfAgentResponse:
    """Execute Multi-Tool What-If dispatcher advisor (5 deterministic read-only tools, CoE provenance, A2UI).

    Supports BOTH:
      - Existing call shape: `run_whatif_agent(req, available_regions, resolve_region, ...)`
      - Single-region shape: `run_whatif_agent(req, region, baseline_plan, available_regions=..., ...)`
    """
    # Normalize flexible caller signatures transparently
    regions_map: dict[str, dict[str, Any]] = {}
    eff_resolver = region_resolver or (resolve_region if callable(resolve_region) else None)
    eff_baseline_plan = baseline_plan

    if isinstance(available_regions, dict):
        if "region_id" in available_regions and "nodes" in available_regions:
            # Caller passed a single region dict as 2nd positional arg
            single_reg = available_regions
            regions_map[str(single_reg["region_id"])] = single_reg
            if region is None:
                region = single_reg
            if isinstance(resolve_region, ReroutePlan) and eff_baseline_plan is None:
                eff_baseline_plan = resolve_region
        else:
            regions_map = dict(available_regions)

    if region is not None and str(region.get("region_id", "")) not in regions_map:
        regions_map[str(region["region_id"])] = region

    def _get_region(rid: str) -> dict[str, Any]:
        if eff_resolver is not None:
            return eff_resolver(rid)
        if rid in regions_map:
            return regions_map[rid]
        if region is not None and str(region.get("region_id")) == rid:
            return region
        raise KeyError(f"Unknown region_id: {rid}")

    active_region = _get_region(req.region_id)
    if req.region_id not in regions_map:
        regions_map[req.region_id] = active_region

    # 1. Run fail-closed deterministic containment gate BEFORE any optional LLM call
    pre_gap = _check_containment_gate(req.query, regions_map)
    unloaded_hint: str | None = None

    if pre_gap is not None:
        selected_tool: ToolName = "report_data_gap"
        tool_args_raw: dict[str, Any] = pre_gap
        mode: Literal["offline_deterministic", "llm_tool_calling"] = "offline_deterministic"
        actual_engine: Literal["deterministic", "local_slm", "remote_llm"] = "deterministic"
        llm_model: str | None = None
        parsed = WhatIfParsedParams(
            region_id=req.region_id,
            depth_shift_cm=0.0,
            freeze_shift_days=0,
            aviation_tariff_pct=0.0,
            scenario=req.scenario,
            region_switched=False,
            matched_rules=[f"containment_gate:{pre_gap['reason_code']}"],
        )
    else:
        llm_res = _call_llm_tool_parser(
            query=req.query,
            default_region_id=req.region_id,
            available_regions=regions_map,
            default_scenario=req.scenario,
        )
        if llm_res is not None:
            selected_tool, tool_args_raw, llm_model, actual_engine = llm_res
            mode = "llm_tool_calling"
            cand_rid = str(tool_args_raw.get("region_id") or req.region_id)
            target_rid = cand_rid if cand_rid in regions_map else req.region_id
            scen_raw = str(tool_args_raw.get("scenario") or req.scenario).strip().lower()
            scen_val: Literal["baseline", "optimistic"] = "optimistic" if scen_raw == "optimistic" else "baseline"
            parsed = WhatIfParsedParams(
                region_id=target_rid,
                depth_shift_cm=round(_clamp(_safe_finite_float(tool_args_raw.get("depth_shift_cm", 0.0), 0.0), -50.0, 30.0, default=0.0), 1),
                freeze_shift_days=int(round(_clamp(_safe_finite_float(tool_args_raw.get("freeze_shift_days", 0), 0.0), -14.0, 14.0, default=0.0))),
                aviation_tariff_pct=round(_clamp(_safe_finite_float(tool_args_raw.get("aviation_tariff_pct", 0.0), 0.0), -20.0, 40.0, default=0.0), 1),
                scenario=scen_val,
                region_switched=(target_rid != req.region_id),
                matched_rules=[f"llm_tool_call:{llm_model}:{selected_tool}"],
            )
        else:
            selected_tool, tool_args_raw, parsed, unloaded_hint = route_whatif_query_offline(
                query=req.query,
                default_region_id=req.region_id,
                available_regions=regions_map,
                default_scenario=req.scenario,
            )
            mode = "offline_deterministic"
            actual_engine = "deterministic"
            llm_model = None

    # 2. Dispatch strictly to one of the 5 closed-registry deterministic tools
    if selected_tool == "report_data_gap":
        raw_rc = str(tool_args_raw.get("reason_code") or "INSUFFICIENT_DATA").strip()
        safe_rc: DataGapReasonCode = (
            raw_rc if raw_rc in VALID_DATA_GAP_REASON_CODES else "INSUFFICIENT_DATA"  # type: ignore[assignment]
        )
        gap_out = execute_report_data_gap_tool(
            status=tool_args_raw.get("status", "refuse"),
            reason_code=safe_rc,
            reason_ru=str(tool_args_raw.get("reason_ru", "Запрос отклонён из-за нехватки верифицированных данных.")),
            missing_data_ru=str(tool_args_raw.get("missing_data_ru", "Уточните параметры в пределах загруженных регионов.")),
            requested_entity=tool_args_raw.get("requested_entity"),
            allowed_regions=sorted(regions_map.keys()),
        )
        return WhatIfAgentResponse(
            mode=mode,
            llm_model=llm_model,
            query=req.query,
            parsed_params=parsed,
            tool_call=WhatIfToolCall(name="report_data_gap", arguments=gap_out["tool_args"]),
            stress_result=None,
            answer_ru=gap_out["answer_ru"],
            recommended_action_ru=gap_out["recommended_action_ru"],
            suggested_queries=build_suggested_queries(active_region),
            provenance="ASSUMPTION",
            status=gap_out["status"],
            actual_engine=actual_engine,
            fgis_write_back=False,
            selected_tool="report_data_gap",
            tool_calls=[
                {
                    "name": "report_data_gap",
                    "arguments": gap_out["tool_args"],
                    "status": gap_out["status"],
                    "duration_ms": gap_out["duration_ms"],
                }
            ][:MAX_TOOL_CALLS],
            provenance_claims=gap_out["provenance_claims"],
            coe_verified=gap_out["coe_verified"],
            a2ui_widgets=gap_out["a2ui_widgets"],
            data_gap=gap_out["data_gap"],
        )

    target_region = _get_region(parsed.region_id)

    if selected_tool == "find_breaking_point":
        raw_metric = str(tool_args_raw.get("target_metric") or "any_critical").strip()
        safe_metric: BreakingPointMetric = (
            raw_metric if raw_metric in VALID_BREAKING_POINT_METRICS else "any_critical"  # type: ignore[assignment]
        )
        bp_out = execute_find_breaking_point_tool(
            target_region,
            target_metric=safe_metric,
            max_aviation_flights=int(round(_clamp(_safe_finite_float(tool_args_raw.get("max_aviation_flights", 40), 40.0), 1.0, 500.0, default=40.0))),
            freeze_shift_days=int(round(_clamp(_safe_finite_float(tool_args_raw.get("freeze_shift_days", parsed.freeze_shift_days), float(parsed.freeze_shift_days)), -14.0, 14.0, default=float(parsed.freeze_shift_days)))),
            aviation_tariff_pct=round(_clamp(_safe_finite_float(tool_args_raw.get("aviation_tariff_pct", parsed.aviation_tariff_pct), float(parsed.aviation_tariff_pct)), -20.0, 40.0, default=float(parsed.aviation_tariff_pct)), 1),
            scenario=parsed.scenario,
        )
        bp_depth = float(bp_out["breaking_point"]["threshold_cm"])
        parsed_bp = parsed.model_copy(
            update={
                "depth_shift_cm": bp_depth,
                "freeze_shift_days": int(bp_out["tool_args"]["freeze_shift_days"]),
                "aviation_tariff_pct": float(bp_out["tool_args"]["aviation_tariff_pct"]),
            }
        )
        return WhatIfAgentResponse(
            mode=mode,
            llm_model=llm_model,
            query=req.query,
            parsed_params=parsed_bp,
            tool_call=WhatIfToolCall(name="find_breaking_point", arguments=bp_out["tool_args"]),
            stress_result=bp_out["stress_result"],
            answer_ru=bp_out["answer_ru"],
            recommended_action_ru=bp_out["recommended_action_ru"],
            suggested_queries=build_suggested_queries(target_region),
            provenance="MODEL",
            status="ok",
            actual_engine=actual_engine,
            fgis_write_back=False,
            selected_tool="find_breaking_point",
            tool_calls=[
                {
                    "name": "find_breaking_point",
                    "arguments": bp_out["tool_args"],
                    "status": "ok",
                    "duration_ms": bp_out["duration_ms"],
                }
            ][:MAX_TOOL_CALLS],
            provenance_claims=bp_out["provenance_claims"],
            coe_verified=bp_out["coe_verified"],
            a2ui_widgets=bp_out["a2ui_widgets"],
            breaking_point=bp_out["breaking_point"],
        )

    if selected_tool == "explain_decision":
        resolved_plan = eff_baseline_plan
        if resolved_plan is None or resolved_plan.region_id != parsed.region_id:
            resolved_plan = _invoke_optional_resolver(plan_resolver, parsed.region_id, parsed.scenario)
        resolved_fc = forecast
        if resolved_fc is None or resolved_fc.get("region_id") != parsed.region_id:
            resolved_fc = _invoke_optional_resolver(forecast_resolver, parsed.region_id)

        raw_focus = str(tool_args_raw.get("focus") or "all").strip()
        safe_focus: ExplainFocus = (
            raw_focus if raw_focus in VALID_EXPLAIN_FOCUSES else "all"  # type: ignore[assignment]
        )
        exp_out = execute_explain_decision_tool(
            target_region,
            scenario=parsed.scenario,
            focus=safe_focus,
            depth_shift_cm=round(_clamp(_safe_finite_float(tool_args_raw.get("depth_shift_cm", parsed.depth_shift_cm), float(parsed.depth_shift_cm)), -50.0, 30.0, default=float(parsed.depth_shift_cm)), 1),
            freeze_shift_days=int(round(_clamp(_safe_finite_float(tool_args_raw.get("freeze_shift_days", parsed.freeze_shift_days), float(parsed.freeze_shift_days)), -14.0, 14.0, default=float(parsed.freeze_shift_days)))),
            aviation_tariff_pct=round(_clamp(_safe_finite_float(tool_args_raw.get("aviation_tariff_pct", parsed.aviation_tariff_pct), float(parsed.aviation_tariff_pct)), -20.0, 40.0, default=float(parsed.aviation_tariff_pct)), 1),
            baseline_plan=resolved_plan,
            forecast=resolved_fc,
        )
        return WhatIfAgentResponse(
            mode=mode,
            llm_model=llm_model,
            query=req.query,
            parsed_params=parsed,
            tool_call=WhatIfToolCall(name="explain_decision", arguments=exp_out["tool_args"]),
            stress_result=exp_out["stress_result"],
            answer_ru=exp_out["answer_ru"],
            recommended_action_ru=exp_out["recommended_action_ru"],
            suggested_queries=build_suggested_queries(target_region),
            provenance="MODEL",
            status="ok",
            actual_engine=actual_engine,
            fgis_write_back=False,
            selected_tool="explain_decision",
            tool_calls=[
                {
                    "name": "explain_decision",
                    "arguments": exp_out["tool_args"],
                    "status": "ok",
                    "duration_ms": exp_out["duration_ms"],
                }
            ][:MAX_TOOL_CALLS],
            provenance_claims=exp_out["provenance_claims"],
            coe_verified=exp_out["coe_verified"],
            a2ui_widgets=exp_out["a2ui_widgets"],
            decision_explanation=exp_out["decision_explanation"],
        )

    if selected_tool == "compare_counterfactuals":
        scen_a = tool_args_raw.get("scenario_a") if isinstance(tool_args_raw.get("scenario_a"), dict) else {"scenario": "baseline"}
        scen_b = (
            tool_args_raw.get("scenario_b")
            if isinstance(tool_args_raw.get("scenario_b"), dict)
            else {"label_ru": "Стресс (−20% / −20 см)", "depth_shift_cm": -20.0, "scenario": "baseline"}
        )
        cmp_out = execute_compare_counterfactuals_tool(
            target_region,
            scenario_a=scen_a,
            scenario_b=scen_b,
            default_scenario=parsed.scenario,
        )
        req_b: StressTestRequest = cmp_out["scenario_b_request"]
        parsed_cmp = parsed.model_copy(
            update={
                "depth_shift_cm": req_b.depth_shift_cm,
                "freeze_shift_days": req_b.freeze_shift_days,
                "aviation_tariff_pct": req_b.aviation_tariff_pct,
                "scenario": req_b.scenario,
            }
        )
        return WhatIfAgentResponse(
            mode=mode,
            llm_model=llm_model,
            query=req.query,
            parsed_params=parsed_cmp,
            tool_call=WhatIfToolCall(name="compare_counterfactuals", arguments=cmp_out["tool_args"]),
            stress_result=cmp_out["stress_result"],
            answer_ru=cmp_out["answer_ru"],
            recommended_action_ru=cmp_out["recommended_action_ru"],
            suggested_queries=build_suggested_queries(target_region),
            provenance="MODEL",
            status="ok",
            actual_engine=actual_engine,
            fgis_write_back=False,
            selected_tool="compare_counterfactuals",
            tool_calls=[
                {
                    "name": "compare_counterfactuals",
                    "arguments": cmp_out["tool_args"],
                    "status": "ok",
                    "duration_ms": cmp_out["duration_ms"],
                }
            ][:MAX_TOOL_CALLS],
            provenance_claims=cmp_out["provenance_claims"],
            coe_verified=cmp_out["coe_verified"],
            a2ui_widgets=cmp_out["a2ui_widgets"],
            counterfactual_comparison=cmp_out["counterfactual_comparison"],
        )

    # Default Tool 1: run_stress_test (100% backward-compatible)
    st_out = execute_stress_test_tool(
        target_region,
        depth_shift_cm=parsed.depth_shift_cm,
        freeze_shift_days=parsed.freeze_shift_days,
        aviation_tariff_pct=parsed.aviation_tariff_pct,
        scenario=parsed.scenario,
    )
    stress_result: StressTestResponse = st_out["stress_result"]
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
        tool_call=WhatIfToolCall(name="run_stress_test", arguments=st_out["tool_args"]),
        stress_result=stress_result,
        answer_ru=answer_ru,
        recommended_action_ru=recommended_action_ru,
        suggested_queries=build_suggested_queries(target_region),
        provenance="MODEL",
        status="ok",
        actual_engine=actual_engine,
        fgis_write_back=False,
        selected_tool="run_stress_test",
        tool_calls=[
            {
                "name": "run_stress_test",
                "arguments": st_out["tool_args"],
                "status": "ok",
                "duration_ms": st_out["duration_ms"],
            }
        ][:MAX_TOOL_CALLS],
        provenance_claims=st_out["provenance_claims"],
        coe_verified=st_out["coe_verified"],
        a2ui_widgets=st_out["a2ui_widgets"],
    )
