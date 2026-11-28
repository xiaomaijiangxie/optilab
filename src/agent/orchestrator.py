"""Sequential orchestrator for running module analyses."""

from __future__ import annotations

import os
import traceback
from typing import Any

from ..core.output_manager import resolve_output_dir
from .registry import TOOL_BY_ID


def run_analysis(image, tools, output_dir=None, extra_images=None, module_params=None) -> dict:
    """Run a list of tools sequentially and collect results."""
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    module_params = module_params or {}
    extra_images = extra_images or []

    base_output_dir = output_dir
    if base_output_dir is None:
        base_output_dir = resolve_output_dir("agent_run", image_path=None, output_dir=None)

    for tool_id in tools:
        tool = TOOL_BY_ID.get(tool_id)
        if tool is None:
            errors[tool_id] = "Unknown tool id"
            continue

        analyze_fn = tool["analyze"]
        per_tool_output = resolve_output_dir(
            tool_id,
            image_path=None,
            output_dir=os.path.join(base_output_dir, tool_id),
        )
        params = dict(module_params.get(tool_id, {}))

        try:
            if tool.get("multi_image", False):
                if not extra_images:
                    result = analyze_fn([], output_dir=per_tool_output, **params)
                    result["message"] = result.get("message") or (
                        f"Tool '{tool_id}' expects a directory with multiple images."
                    )
                else:
                    result = analyze_fn(extra_images, output_dir=per_tool_output, **params)
            else:
                result = analyze_fn(image, output_dir=per_tool_output, **params)
            results[tool_id] = result
        except Exception as exc:
            errors[tool_id] = f"{exc}\n{traceback.format_exc()}"

    return {"results": results, "errors": errors}
