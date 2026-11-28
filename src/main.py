"""Unified Phase 2 CLI entrypoint."""

from __future__ import annotations

import argparse
import ast
import json
import os

from .agent.intent import recognize_intent
from .agent.image_type import detect_image_type
from .agent.orchestrator import run_analysis
from .agent.registry import ALL_TOOL_IDS
from .agent.router import route
from .core.image_io import read_image
from .core.output_manager import resolve_output_dir, write_json
from .report.generator import generate_report


def _split_tools(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _validate_tools(tools: list[str]) -> list[str]:
    unknown = [tool_id for tool_id in tools if tool_id not in ALL_TOOL_IDS]
    if unknown:
        supported = ", ".join(ALL_TOOL_IDS)
        unknown_text = ", ".join(unknown)
        raise ValueError(f"Unknown tool id(s): {unknown_text}. Supported tools: {supported}")
    return tools


def _parse_module_params(raw: str | None) -> dict:
    if not raw:
        return {}

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(
                "--module-params must be valid JSON or a Python dict literal"
            ) from exc

    if not isinstance(parsed, dict):
        raise ValueError("--module-params must decode to a dict")
    return parsed


def _load_images_from_dir(image_dir: str):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = []
    for name in sorted(os.listdir(image_dir)):
        path = os.path.join(image_dir, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in extensions:
            files.append(path)
    return [read_image(path) for path in files]


def main():
    parser = argparse.ArgumentParser(description="Unified analysis CLI")
    parser.add_argument("--image", "-i", default=None, help="Path to a single image")
    parser.add_argument("--image-dir", "-d", default=None, help="Directory of images for multi-image tools")
    parser.add_argument("--prompt", "-p", default="", help="Natural-language request")
    parser.add_argument("--tools", "-t", default=None, help="Comma-separated tool ids")
    parser.add_argument("--output-dir", "-o", default=None, help="Output directory")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM intent path")
    parser.add_argument("--no-torch", action="store_true", help="Disable PyTorch intent fallback")
    parser.add_argument("--no-vlm", action="store_true", help="Disable VLM image-type path")
    parser.add_argument("--module-params", default=None, help="JSON object of per-tool params")
    args = parser.parse_args()

    if not args.image and not args.image_dir:
        parser.error("One of --image or --image-dir is required")

    module_params = _parse_module_params(args.module_params)
    output_dir = resolve_output_dir("agent_run", image_path=args.image or args.image_dir, output_dir=args.output_dir)

    extra_images = []
    image = None
    if args.image:
        image = read_image(args.image)
    if args.image_dir:
        extra_images = _load_images_from_dir(args.image_dir)
        if image is None and extra_images:
            image = extra_images[0]

    if image is None:
        raise ValueError("Could not load any input image")

    explicit_tools = _split_tools(args.tools)
    if explicit_tools:
        tools = _validate_tools(explicit_tools)
        intent_result = {"intents": tools, "confidence": 1.0, "method": "explicit"}
        image_type_result = {"features": [], "confidence": 0.0, "method": "skipped"}
        route_result = {"tools": tools, "conflicts": [], "warnings": []}
    else:
        intent_result = recognize_intent(
            args.prompt,
            use_llm=not args.no_llm,
            use_torch=not args.no_torch,
        )
        image_type_result = detect_image_type(image, use_vlm=not args.no_vlm)
        route_result = route(intent_result, image_type_result)
        tools = _validate_tools(route_result["tools"])

    results = run_analysis(
        image=image,
        tools=tools,
        output_dir=output_dir,
        extra_images=extra_images,
        module_params=module_params,
    )
    report = generate_report(results, user_prompt=args.prompt, use_llm=not args.no_llm)

    summary = {
        "intent": intent_result,
        "image_type": image_type_result,
        "route": route_result,
        "results": results,
    }
    write_json(os.path.join(output_dir, "results.json"), summary)
    with open(os.path.join(output_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Output: {output_dir}")
    print(f"Tools: {tools if tools else '[]'}")
    print(f"Warnings: {route_result.get('warnings', []) if 'route_result' in locals() else []}")
    print("Saved: results.json, report.md")


if __name__ == "__main__":
    main()
