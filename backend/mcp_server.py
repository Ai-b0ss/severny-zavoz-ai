"""Thin Stateless MCP (Model Context Protocol) JSON-RPC 2.0 Read-Only Adapter.

Exposes the exact 5 deterministic dispatcher tools from `backend.whatif_agent` over pure
stateless JSON-RPC 2.0 (`initialize`, `ping`, `tools/list`, `tools/call`) with strict
ASCII/EN JSON Schemas, zero session state, and strict Shadow Mode read-only containment
(`readOnlyHint: true`, `destructiveHint: false`, `fgis_write_back: false`).
"""

from __future__ import annotations

import inspect
import json
import math
from typing import Any, Callable

from backend.whatif_agent import (
    AGENT_TOOL_SCHEMAS,
    VALID_TOOL_NAMES,
    execute_compare_counterfactuals_tool,
    execute_explain_decision_tool,
    execute_find_breaking_point_tool,
    execute_report_data_gap_tool,
    execute_stress_test_tool,
)

MCP_PROTOCOL_VERSION = "2025-03-26"

MCP_SERVER_INFO: dict[str, Any] = {
    "name": "severny-zavoz-ai-mcp",
    "version": "2.5.0",
    "title": "Severny Zavoz AI Read-Only Dispatcher MCP",
    "protocolVersion": MCP_PROTOCOL_VERSION,
    "mode": "stateless_jsonrpc_2.0",
    "capabilities": {
        "tools": {
            "listChanged": False,
        }
    },
    "security_boundaries": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "fgis_write_back": False,
        "pdn_152fz_processed": False,
        "offline_capable": True,
    },
}


def _build_mcp_tools() -> list[dict[str, Any]]:
    """Convert the closed 5-tool OpenAI schema registry into strict MCP `tools/list` descriptors."""
    tools: list[dict[str, Any]] = []
    for item in AGENT_TOOL_SCHEMAS:
        fn = item["function"]
        tools.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "inputSchema": fn["parameters"],
                "annotations": {
                    "readOnlyHint": True,
                    "destructiveHint": False,
                    "idempotentHint": True,
                    "openWorldHint": False,
                    "fgis_write_back": False,
                },
            }
        )
    return tools


MCP_TOOLS: list[dict[str, Any]] = _build_mcp_tools()


def _jsonrpc_ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    }


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": err,
    }


def _resolve_region_ids(region_list_provider: Callable[[], Any]) -> list[str]:
    raw = region_list_provider()
    if isinstance(raw, dict):
        return sorted(str(k) for k in raw.keys())
    if isinstance(raw, (list, tuple, set)):
        out: list[str] = []
        for item in raw:
            if isinstance(item, dict) and "region_id" in item:
                out.append(str(item["region_id"]))
            else:
                out.append(str(item))
        return sorted(out)
    return []


def _call_optional_resolver(
    resolver: Callable[..., Any] | None,
    region_id: str,
    scenario: str | None = None,
) -> Any:
    if resolver is None:
        return None
    try:
        sig = inspect.signature(resolver)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if scenario is not None and len(pos_params) >= 2:
            return resolver(region_id, scenario)
        return resolver(region_id)
    except Exception:
        try:
            return resolver(region_id)
        except Exception:
            return None


def _wrap_tool_result(
    tool_name: str,
    structured: dict[str, Any],
    *,
    is_error: bool = False,
) -> dict[str, Any]:
    payload = dict(structured)
    payload["fgis_write_back"] = False
    payload["read_only"] = True
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False),
            }
        ],
        "structuredContent": payload,
        "isError": is_error,
        "meta": {
            "tool": tool_name,
            "readOnlyHint": True,
            "destructiveHint": False,
            "fgis_write_back": False,
            "provenance": payload.get("provenance", "MODEL"),
        },
    }


def handle_mcp_jsonrpc(
    payload: dict[str, Any],
    *,
    region_resolver: Callable[[str], dict[str, Any]],
    baseline_plan_resolver: Callable[..., Any],
    region_list_provider: Callable[[], Any],
    forecast_resolver: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pure stateless JSON-RPC 2.0 handler for MCP `initialize`, `ping`, `tools/list`, `tools/call`."""
    if not isinstance(payload, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: JSON-RPC payload must be an object")

    req_id = payload.get("id")
    if payload.get("jsonrpc") != "2.0":
        return _jsonrpc_error(req_id, -32600, "Invalid Request: field 'jsonrpc' must be '2.0'")

    method = payload.get("method")
    if not isinstance(method, str) or not method.strip():
        return _jsonrpc_error(req_id, -32600, "Invalid Request: field 'method' must be a non-empty string")

    method = method.strip()
    params = payload.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        return _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object")

    if method == "initialize":
        return _jsonrpc_ok(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": MCP_SERVER_INFO["capabilities"],
                "serverInfo": {
                    "name": MCP_SERVER_INFO["name"],
                    "version": MCP_SERVER_INFO["version"],
                    "title": MCP_SERVER_INFO["title"],
                },
                "instructions": (
                    "Read-only Shadow Mode MCP for Severny Zavoz AI (fgis_write_back=false). "
                    "All numeric outputs come strictly from deterministic SciPy HiGHS MILP and ML artifacts."
                ),
                "security_boundaries": MCP_SERVER_INFO["security_boundaries"],
                "loaded_regions": _resolve_region_ids(region_list_provider),
            },
        )

    if method == "notifications/initialized":
        return _jsonrpc_ok(req_id, {"acknowledged": True, "fgis_write_back": False})

    if method == "ping":
        return _jsonrpc_ok(
            req_id,
            {
                "status": "ok",
                "readOnlyHint": True,
                "fgis_write_back": False,
                "loaded_regions": _resolve_region_ids(region_list_provider),
            },
        )

    if method == "tools/list":
        return _jsonrpc_ok(
            req_id,
            {
                "tools": MCP_TOOLS,
                "readOnlyHint": True,
                "fgis_write_back": False,
            },
        )

    if method == "tools/call":
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or tool_name not in VALID_TOOL_NAMES:
            return _jsonrpc_error(
                req_id,
                -32602,
                f"Invalid params: unknown tool '{tool_name}'. Allowed tools: {', '.join(VALID_TOOL_NAMES)}",
                data={"allowed_tools": list(VALID_TOOL_NAMES), "fgis_write_back": False},
            )

        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be a JSON object")

        loaded_ids = _resolve_region_ids(region_list_provider)

        # Tool 5: report_data_gap does not require a loaded region
        if tool_name == "report_data_gap":
            status_raw = str(args.get("status") or "refuse")
            status_val = "unsure" if status_raw == "unsure" else "refuse"
            reason_code = str(args.get("reason_code") or "INSUFFICIENT_DATA")
            allowed_codes = {
                "FGIS_WRITE_FORBIDDEN",
                "OUT_OF_SCOPE_REGION",
                "IMPOSSIBLE_PARAMETERS",
                "PROMPT_INJECTION_BLOCKED",
                "INSUFFICIENT_DATA",
                "UNSUPPORTED_ACTION",
            }
            if reason_code not in allowed_codes:
                reason_code = "INSUFFICIENT_DATA"
            gap_out = execute_report_data_gap_tool(
                status=status_val,  # type: ignore[arg-type]
                reason_code=reason_code,  # type: ignore[arg-type]
                reason_ru=str(
                    args.get("reason_ru")
                    or "Отказ расчёта: недостаточно верифицированных данных (fgis_write_back = false)."
                ),
                missing_data_ru=str(
                    args.get("missing_data_ru")
                    or f"Доступные загруженные регионы: {', '.join(loaded_ids)}."
                ),
                requested_entity=str(args["requested_entity"]) if args.get("requested_entity") is not None else None,
                allowed_regions=loaded_ids,
            )
            return _jsonrpc_ok(
                req_id,
                _wrap_tool_result(
                    tool_name,
                    {
                        "status": gap_out["status"],
                        "tool": tool_name,
                        "data_gap": gap_out["data_gap"],
                        "answer_ru": gap_out["answer_ru"],
                        "provenance_claims": gap_out["provenance_claims"],
                        "coe_verified": gap_out["coe_verified"],
                        "a2ui_widgets": gap_out["a2ui_widgets"],
                        "provenance": "ASSUMPTION",
                    },
                ),
            )

        # Tools 1..4 require a loaded region_id
        region_id = args.get("region_id")
        if not isinstance(region_id, str) or not region_id.strip():
            return _jsonrpc_error(
                req_id,
                -32602,
                f"Invalid params: tool '{tool_name}' requires non-empty string 'region_id'",
                data={"loaded_regions": loaded_ids},
            )
        region_id = region_id.strip()

        if region_id not in loaded_ids:
            gap_out = execute_report_data_gap_tool(
                status="refuse",
                reason_code="OUT_OF_SCOPE_REGION",
                reason_ru=f"Отказ расчёта: регион «{region_id}» отсутствует среди загруженных бассейнов.",
                missing_data_ru=f"Загруженные регионы: {', '.join(loaded_ids)}.",
                requested_entity=region_id,
                allowed_regions=loaded_ids,
            )
            return _jsonrpc_ok(
                req_id,
                _wrap_tool_result(
                    "report_data_gap",
                    {
                        "status": "refuse",
                        "requested_tool": tool_name,
                        "tool": "report_data_gap",
                        "data_gap": gap_out["data_gap"],
                        "answer_ru": gap_out["answer_ru"],
                        "provenance_claims": [],
                        "coe_verified": True,
                        "a2ui_widgets": gap_out["a2ui_widgets"],
                        "provenance": "ASSUMPTION",
                    },
                ),
            )

        try:
            region = region_resolver(region_id)
        except Exception as exc:
            return _jsonrpc_error(req_id, -32602, f"Unable to resolve region '{region_id}': {exc}")
        if not isinstance(region, dict):
            return _jsonrpc_error(req_id, -32602, f"Unable to resolve region '{region_id}': not found")

        try:
            def _require_finite_float(mapping: dict[str, Any], key: str, default: float = 0.0) -> float:
                raw = mapping.get(key, default)
                if raw is None:
                    return float(default)
                if isinstance(raw, bool):
                    raise TypeError(f"Field '{key}' must be a finite number, not bool")
                val = float(raw)
                if not math.isfinite(val):
                    raise ValueError(f"Field '{key}' must be a finite number (got {raw!r})")
                return val

            def _require_finite_int(mapping: dict[str, Any], key: str, default: int = 0) -> int:
                val = _require_finite_float(mapping, key, float(default))
                return int(round(val))

            def _assert_finite_tree(obj: Any, path: str = "arguments") -> None:
                if isinstance(obj, bool) or obj is None:
                    return
                if isinstance(obj, float):
                    if not math.isfinite(obj):
                        raise ValueError(f"Non-finite float at '{path}': {obj!r}")
                    return
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        _assert_finite_tree(v, f"{path}.{k}")
                elif isinstance(obj, list):
                    for i, v in enumerate(obj):
                        _assert_finite_tree(v, f"{path}[{i}]")

            _assert_finite_tree(args)
            scen_raw = str(args.get("scenario") or "baseline").strip().lower()
            scenario = "optimistic" if scen_raw == "optimistic" else "baseline"

            if tool_name == "run_stress_test":
                st = execute_stress_test_tool(
                    region,
                    depth_shift_cm=_require_finite_float(args, "depth_shift_cm", 0.0),
                    freeze_shift_days=_require_finite_int(args, "freeze_shift_days", 0),
                    aviation_tariff_pct=_require_finite_float(args, "aviation_tariff_pct", 0.0),
                    scenario=scenario,  # type: ignore[arg-type]
                )
                return _jsonrpc_ok(
                    req_id,
                    _wrap_tool_result(
                        tool_name,
                        {
                            "status": "ok",
                            "tool": tool_name,
                            "stress_result": st["stress_result"].model_dump(),
                            "provenance_claims": st["provenance_claims"],
                            "coe_verified": st["coe_verified"],
                            "a2ui_widgets": st["a2ui_widgets"],
                            "provenance": "MODEL",
                        },
                    ),
                )

            if tool_name == "find_breaking_point":
                metric_raw = str(args.get("target_metric") or "any_critical")
                if metric_raw not in {"aviation_flights", "lighterage_saturation", "unmet_demand", "any_critical"}:
                    return _jsonrpc_error(
                        req_id,
                        -32602,
                        f"Invalid params: unsupported target_metric '{metric_raw}'",
                    )
                bp = execute_find_breaking_point_tool(
                    region,
                    target_metric=metric_raw,  # type: ignore[arg-type]
                    max_aviation_flights=_require_finite_int(args, "max_aviation_flights", 40),
                    freeze_shift_days=_require_finite_int(args, "freeze_shift_days", 0),
                    aviation_tariff_pct=_require_finite_float(args, "aviation_tariff_pct", 0.0),
                    scenario=scenario,  # type: ignore[arg-type]
                )
                return _jsonrpc_ok(
                    req_id,
                    _wrap_tool_result(
                        tool_name,
                        {
                            "status": "ok",
                            "tool": tool_name,
                            "breaking_point": bp["breaking_point"],
                            "stress_result": bp["stress_result"].model_dump(),
                            "answer_ru": bp["answer_ru"],
                            "provenance_claims": bp["provenance_claims"],
                            "coe_verified": bp["coe_verified"],
                            "a2ui_widgets": bp["a2ui_widgets"],
                            "provenance": "MODEL",
                        },
                    ),
                )

            if tool_name == "explain_decision":
                focus_raw = str(args.get("focus") or "all")
                if focus_raw not in {"all", "shadow_prices", "rejected_measures", "forecast_drivers"}:
                    return _jsonrpc_error(
                        req_id,
                        -32602,
                        f"Invalid params: unsupported focus '{focus_raw}'",
                    )
                base_plan = _call_optional_resolver(baseline_plan_resolver, region_id, scenario)
                fc = _call_optional_resolver(forecast_resolver, region_id)
                exp = execute_explain_decision_tool(
                    region,
                    scenario=scenario,  # type: ignore[arg-type]
                    focus=focus_raw,  # type: ignore[arg-type]
                    depth_shift_cm=_require_finite_float(args, "depth_shift_cm", 0.0),
                    freeze_shift_days=_require_finite_int(args, "freeze_shift_days", 0),
                    aviation_tariff_pct=_require_finite_float(args, "aviation_tariff_pct", 0.0),
                    baseline_plan=base_plan,
                    forecast=fc,
                )
                return _jsonrpc_ok(
                    req_id,
                    _wrap_tool_result(
                        tool_name,
                        {
                            "status": "ok",
                            "tool": tool_name,
                            "decision_explanation": exp["decision_explanation"],
                            "answer_ru": exp["answer_ru"],
                            "provenance_claims": exp["provenance_claims"],
                            "coe_verified": exp["coe_verified"],
                            "a2ui_widgets": exp["a2ui_widgets"],
                            "provenance": "MODEL",
                        },
                    ),
                )

            if tool_name == "compare_counterfactuals":
                scen_a = args.get("scenario_a")
                scen_b = args.get("scenario_b")
                if not isinstance(scen_a, dict) or not isinstance(scen_b, dict):
                    return _jsonrpc_error(
                        req_id,
                        -32602,
                        "Invalid params: 'compare_counterfactuals' requires object fields 'scenario_a' and 'scenario_b'",
                    )
                for side_name, side_obj in (("scenario_a", scen_a), ("scenario_b", scen_b)):
                    for fld in ("depth_shift_cm", "freeze_shift_days", "aviation_tariff_pct"):
                        if fld in side_obj and side_obj[fld] is not None:
                            _require_finite_float(side_obj, fld, 0.0)
                cmp = execute_compare_counterfactuals_tool(
                    region,
                    scenario_a=scen_a,
                    scenario_b=scen_b,
                    default_scenario=scenario,  # type: ignore[arg-type]
                )
                return _jsonrpc_ok(
                    req_id,
                    _wrap_tool_result(
                        tool_name,
                        {
                            "status": "ok",
                            "tool": tool_name,
                            "counterfactual_comparison": cmp["counterfactual_comparison"],
                            "answer_ru": cmp["answer_ru"],
                            "provenance_claims": cmp["provenance_claims"],
                            "coe_verified": cmp["coe_verified"],
                            "a2ui_widgets": cmp["a2ui_widgets"],
                            "provenance": "MODEL",
                        },
                    ),
                )
        except (TypeError, ValueError, OverflowError) as exc:
            return _jsonrpc_error(req_id, -32602, f"Invalid params for '{tool_name}': {exc}")

    return _jsonrpc_error(req_id, -32601, f"Method not found: '{method}'")
