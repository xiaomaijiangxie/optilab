"""Conservative image target classification for routing."""
from __future__ import annotations
import json
import logging
import re
import numpy as np
from .config import ask_vlm, is_vlm_available

log = logging.getLogger(__name__)
_FEATURE_IDS = ['slanted_edge', 'colorchecker', 'step_chart', 'grid_pattern', 'chessboard']


def _extract_json_object(text: str) -> dict:
    match = re.search(r'\{[\s\S]*\}', text)
    if not match:
        raise ValueError('No JSON object in vision response')
    result = json.loads(match.group(0))
    if not isinstance(result, dict) or not isinstance(result.get('features'), list):
        raise ValueError('Invalid vision response')
    return result


def _mostly_neutral(image: np.ndarray) -> bool:
    """Only reject a color-chart claim when virtually all pixels lack chroma.

    Neutral imagery alone cannot establish that a step chart is present.
    """
    if image.ndim == 2:
        return True
    if image.ndim != 3 or image.shape[2] < 3:
        return False
    pixels = image[::max(1, image.shape[0] // 300), ::max(1, image.shape[1] // 300), :3].astype(np.int16)
    chroma = pixels.max(axis=2) - pixels.min(axis=2)
    return float(np.mean(chroma > 25)) < 0.01


def _vlm_detect(image: np.ndarray) -> dict:
    prompt = '''你是光学测试卡识别助手。仅根据图中清晰可见的结构判断，不要根据用途猜测。
step_chart：多个不同亮度的中性色块按灰度顺序排列，通常形成灰阶条；不能因为灰色就判断为白平衡或彩色卡。
colorchecker：包含明显不同色相的彩色色块阵列；纯灰阶条不是彩色卡。
slanted_edge：清晰的倾斜明暗边缘，也包括综合清晰度/分辨率测试卡中分布在画面各处的黑灰方块或带轻微倾斜边缘的小靶标。综合测试卡可能同时含灰阶、彩色块和斜边，必须逐项检查，不能只关注中央色块。小块彩色装饰不等于完整的4行6列 ColorChecker，零散灰色方块不等于灰阶条。grid_pattern：规则网格；chessboard：交替黑白棋盘格。
只返回 JSON 对象，例如 {"features":["step_chart"],"confidence":0.8}。标签只能使用 slanted_edge、colorchecker、step_chart、grid_pattern、chessboard。无法确定时返回 {"features":[],"confidence":0}。confidence 为0到1的数字。'''
    result = _extract_json_object(ask_vlm(image, prompt, temperature=0.0, max_tokens=300))
    features = list(dict.fromkeys(x for x in result['features'] if isinstance(x, str) and x in _FEATURE_IDS))
    try:
        confidence = float(result.get('confidence', 0))
        if not np.isfinite(confidence):
            raise ValueError('non-finite confidence')
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 0.0
    if 'colorchecker' in features and _mostly_neutral(image):
        features.remove('colorchecker')
        log.info('Suppressed colorchecker classification for nearly neutral image')
    return {'features': features, 'method': 'vlm', 'confidence': confidence if features else 0.0}


def _verified_colorchecker(image: np.ndarray) -> bool:
    # The existing color detector returns geometric fallback grids even when no
    # chart exists, so require both real candidates and strong hue agreement.
    if image.ndim != 3 or image.shape[2] != 3 or _mostly_neutral(image):
        return False
    try:
        from ..auto_roi.color_detection import locate_colorchecker_color
        detection = locate_colorchecker_color(image)
        return (int(detection.get('detected_count', 0)) >= 20
                and int(detection.get('hue_match_count', 0)) >= 17)
    except Exception as exc:
        log.warning('Local color-chart verification failed (%s)', type(exc).__name__)
        return False


def detect_image_type(image: np.ndarray, use_vlm: bool = True) -> dict:
    result = None
    if use_vlm and is_vlm_available():
        try:
            result = _vlm_detect(image)
        except Exception as exc:
            log.warning('VLM detection failed; using local verification (%s)', type(exc).__name__)
    features = list(result['features']) if result else []
    needs_check = not features or 'colorchecker' in features or set(features) == {'step_chart'} or result['confidence'] < 0.6
    color_verified = _verified_colorchecker(image) if needs_check else False
    notes = []
    if 'colorchecker' in features and not color_verified:
        features.remove('colorchecker')
        notes.append('彩色测试卡未通过独立核验，未自动运行色彩和白平衡检测。')
    if color_verified:
        if 'colorchecker' not in features:
            features.append('colorchecker')
        if 'step_chart' in features:
            features.remove('step_chart')
            notes.append('已识别彩色卡，卡内灰色色块不足以确认独立灰阶卡，未自动运行灰阶检测。')
    elif 'slanted_edge' in features and 'step_chart' in features:
        features.remove('step_chart')
        notes.append('综合清晰度卡中的灰阶图案未确认适合灰阶分析，未自动运行灰阶检测。')
    if 'slanted_edge' in features and ('grid_pattern' in features or 'chessboard' in features):
        features.remove('slanted_edge')
        notes.append('网格或棋盘格中的线条不能单独确认适合清晰度分析，未自动运行清晰度检测。')
    if result:
        result['features'] = features
        result['notes'] = notes
        if color_verified and result['confidence'] < 0.6:
            result.update(features=['colorchecker'], method='local_color_verification', confidence=0.75)
        if not features:
            result['confidence'] = 0.0
        return result
    if color_verified:
        return {'features': ['colorchecker'], 'method': 'local_color_verification', 'confidence': 0.75, 'notes': notes}
    return {'features': [], 'method': 'heuristic_stub', 'confidence': 0.0, 'notes': notes}
