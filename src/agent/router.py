"""Route user intent and image-type features to tool IDs."""

from __future__ import annotations

from .registry import ALL_TOOL_IDS, TOOL_BY_ID


_FEATURE_TO_TOOLS = {
    "slanted_edge": ["sfr"],
    "colorchecker": ["color", "white_balance"],
    "grid_pattern": ["distortion"],
    "step_chart": ["step_chart"],
    "chessboard": ["calibrate"],
}

_VLM_CONFIDENCE_THRESHOLD = 0.60

_CONFLICT_BLOCK_THRESHOLD = 0.70


def _tools_from_features(features: list[str]) -> list[str]:
    tools: list[str] = []
    for feature in features:
        for tool_id in _FEATURE_TO_TOOLS.get(feature, []):
            if tool_id not in tools:
                tools.append(tool_id)
    return tools


def _is_broad_full_scan(intents: list[str]) -> bool:
    return set(intents) == set(ALL_TOOL_IDS)


def route(intent_result: dict, image_type_result: dict) -> dict:
    """Route final tool list from intent and image-type features.

    Policy:
    - Full scan is narrowed to tools matching detected image features.
    - A high-confidence conflict pauses automatic execution for confirmation.
      The user can explicitly select a tool in advanced settings to override.
    """
    intents = list(intent_result.get("intents", []))
    raw_features = list(image_type_result.get("features", []))
    image_confidence = float(image_type_result.get("confidence", 0.0) or 0.0)
    image_method = image_type_result.get("method", "")
    features = raw_features[:] if image_confidence >= _VLM_CONFIDENCE_THRESHOLD else []
    warnings: list[str] = []
    conflicts: list[dict] = []
    suggested_tools: list[str] = []
    blocked_tools: list[str] = []

    if raw_features and not features:
        warnings.append(
            f"Ignoring detected image features from {image_method or 'image_type'} "
            f"because confidence {image_confidence:.2f} is below the threshold "
            f"{_VLM_CONFIDENCE_THRESHOLD:.2f}."
        )

    # No user intent — use image features only
    if not intents:
        suggested_tools = _tools_from_features(features)
        return {
            "tools": suggested_tools[:],
            "conflicts": conflicts,
            "warnings": warnings,
            "suggested_tools": suggested_tools,
            "blocked_tools": blocked_tools,
        }

    # Full scan — narrow to tools that match detected image features
    if _is_broad_full_scan(intents):
        if features:
            compatible_tools = _tools_from_features(features)
            blocked_tools = [t for t in ALL_TOOL_IDS if t not in compatible_tools]
            if blocked_tools:
                warnings.append(
                    "已根据图片识别结果筛选检测项目；未确认适用的项目不会自动运行。"
                )
            return {
                "tools": compatible_tools,
                "conflicts": conflicts,
                "warnings": warnings,
                "suggested_tools": [],
                "blocked_tools": blocked_tools,
            }
        warnings.append("图片类型未能可靠确认，全面检测已暂停，请手动选择适用项目。")
        return {
            "tools": [],
            "conflicts": conflicts,
            "warnings": warnings,
            "suggested_tools": [],
            "blocked_tools": ALL_TOOL_IDS[:],
        }

    # Specific intents — check compatibility, but keep the explicit request.
    tools: list[str] = []
    feature_set = set(features)
    feature_recommended = _tools_from_features(features)

    for tool_id in intents:
        tool = TOOL_BY_ID.get(tool_id)
        if tool is None:
            warnings.append(f"Unknown tool id ignored: {tool_id}")
            continue

        requires = set(tool.get("requires", []))
        if feature_set and requires and feature_set.isdisjoint(requires):
            conflicts.append({
                "tool": tool_id,
                "requires": sorted(requires),
                "detected_features": sorted(feature_set),
            })

            if image_confidence >= _CONFLICT_BLOCK_THRESHOLD:
                blocked_tools.append(tool_id)
                warnings.append(f"图片识别结果与所请求的{tool['name_cn']}不匹配，已暂停该项目；请更换图片或在高级工具中确认选择。")
                continue
            warnings.append(f"图片可能与所请求的{tool['name_cn']}不匹配，请核对图片和结果。")

        tools.append(tool_id)

    # Add tools recommended by image features
    for tool_id in feature_recommended:
        if tool_id not in tools and tool_id not in suggested_tools:
            suggested_tools.append(tool_id)

    return {
        "tools": tools,
        "conflicts": conflicts,
        "warnings": warnings,
        "suggested_tools": suggested_tools,
        "blocked_tools": blocked_tools,
    }
