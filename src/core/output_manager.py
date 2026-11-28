"""
Unified output/file management helpers.

Standardizes module output directories and JSON serialization so the
standalone CLI scripts do not each reinvent their own file handling.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


_OUTPUT_ROOT = 'output'
_CJK_RE = re.compile(r'[一-鿿]')


def _safe_name(text: str) -> str:
    text = str(text).strip()
    if not text:
        return 'unnamed'

    chars = []
    for ch in text:
        if ch.isalnum() or ch in ('-', '_', '.') or _CJK_RE.match(ch):
            chars.append(ch)
        else:
            chars.append('_')

    name = ''.join(chars)
    name = re.sub(r'_+', '_', name).strip('._')
    return name or 'unnamed'


def make_image_stem(image_path: str | None) -> str:
    if not image_path:
        return 'manual_input'
    return _safe_name(Path(image_path).stem)


def resolve_output_dir(module_name: str, image_path: str | None = None, output_dir: str | None = None) -> str:
    if output_dir:
        path = Path(output_dir)
    else:
        path = Path(_OUTPUT_ROOT) / _safe_name(module_name) / make_image_stem(image_path)
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def write_json(path: str, data: dict) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(to_jsonable(data), indent=2, ensure_ascii=False)
    target.write_text(payload, encoding='utf-8')
    return str(target)
