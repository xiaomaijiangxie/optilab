"""Intent recognition for Phase 2 orchestration."""

from __future__ import annotations

import logging
import json
import re

from .config import ask_llm, is_llm_available
from .registry import ALL_TOOL_IDS, TOOLS


_FULL_SCAN_PATTERNS = (
    "all",
    "full scan",
    "full test",
    "comprehensive",
    "全部",
    "全都",
    "全面",
    "全面检测",
    "完整检测",
    "综合分析",
    "综合检测",
    "quanbu",
    "quanmian",
    "zonghe",
    "画质",
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _keyword_in_text(keyword: str, text: str) -> bool:
    """Match English keywords as words to avoid false substring hits (e.g. lab/optilab)."""
    keyword = keyword.lower().strip()
    if not keyword:
        return False
    if any("\u4e00" <= char <= "\u9fff" for char in keyword):
        return keyword in text
    escaped = re.escape(keyword).replace(r"\ ", r"\s+")
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text) is not None


def _keyword_match(user_text: str) -> dict:
    text = _normalize_text(user_text)
    if not text:
        return {"intents": [], "confidence": 0.0, "method": "keyword"}

    if any(token in text for token in _FULL_SCAN_PATTERNS):
        return {"intents": ALL_TOOL_IDS[:], "confidence": 1.0, "method": "keyword"}

    scores: list[tuple[str, int]] = []
    for tool in TOOLS:
        hit_count = 0
        for keyword in tool["keywords"]:
            if _keyword_in_text(keyword, text):
                hit_count += 1
        if hit_count > 0:
            scores.append((tool["id"], hit_count))

    tool_order = {tool_id: index for index, tool_id in enumerate(ALL_TOOL_IDS)}
    scores.sort(key=lambda item: (-item[1], tool_order[item[0]]))
    intents = [tool_id for tool_id, _ in scores]
    confidence = 0.0 if not scores else min(1.0, 0.4 + 0.2 * scores[0][1])
    return {"intents": intents, "confidence": confidence, "method": "keyword"}


def _extract_json_array(text: str) -> list[str]:
    match = re.search(r"\[[\s\S]*\]", text)
    if not match:
        raise ValueError("No JSON array found in LLM response")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, list):
        raise ValueError("LLM response is not a JSON array")
    return [str(item) for item in parsed]


def _llm_match(user_text: str) -> dict:
    tool_lines = []
    for tool in TOOLS:
        keywords = ", ".join(tool["keywords"][:6])
        tool_lines.append(f"- {tool['id']}: {tool['name']} (keywords: {keywords})")

    prompt = "\n".join(
        [
            "You classify a user's imaging-analysis request into tool ids.",
            "Return only a JSON array of tool ids.",
            f"Allowed ids: {ALL_TOOL_IDS}",
            "Use every relevant tool id, or [] if none match.",
            "If the request says 全面、全部、综合、完整、画质分析, or asks to run every test, return ALL allowed ids.",
            "Return ids in the same canonical order as the Allowed ids list.",
            "Available tools:",
            *tool_lines,
            f'User request: "{user_text}"',
        ]
    )
    response_text = ask_llm(
        [
            {"role": "system", "content": "Return only JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=200,
    )
    intents = [tool_id for tool_id in _extract_json_array(response_text) if tool_id in ALL_TOOL_IDS]
    return {"intents": intents, "confidence": 0.9 if intents else 0.2, "method": "llm"}


def recognize_intent(user_text: str, use_llm: bool = True, use_torch: bool = False) -> dict:
    """Recognize tool intents from user text.

    Prefer the configured LLM when available, otherwise fall back to keywords.
    """
    keyword_result = _keyword_match(user_text)
    if keyword_result["intents"] == ALL_TOOL_IDS:
        return keyword_result
    if use_llm and is_llm_available():
        try:
            llm_result = _llm_match(user_text)
            # A full-scan phrase is an explicit high-confidence command. Keep
            # a deterministic guard so a model returning [] cannot silently
            # turn "全面分析" into a no-op.
            keyword_result = _keyword_match(user_text)
            if keyword_result["intents"] == ALL_TOOL_IDS and llm_result["intents"] != ALL_TOOL_IDS:
                return {
                    "intents": ALL_TOOL_IDS[:],
                    "confidence": max(llm_result["confidence"], keyword_result["confidence"]),
                    "method": "llm_full_scan_guard",
                }
            return llm_result
        except Exception as exc:
            logging.getLogger(__name__).warning("LLM intent failed; using local fallback (%s)", type(exc).__name__)
    if use_torch:
        try:
            from .torch_intent import is_torch_intent_available, predict_torch_intent

            if is_torch_intent_available():
                return predict_torch_intent(user_text)
        except Exception:
            pass
    return _keyword_match(user_text)
