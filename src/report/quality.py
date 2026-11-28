"""Conservative, deterministic interpretation of analysis result quality.

The status describes whether the returned evidence supports interpretation; it is
not a pass/fail judgement of the camera. ``scope`` states what was measured.
"""
from __future__ import annotations

import math


def confirmed(value):
    """Accept a true boolean from either the analyzer or its JSON snapshot."""
    if hasattr(value, 'item') and getattr(value, 'shape', None) == ():
        value = value.item()
    return value is True


def _number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _sequence(value):
    if value is None or isinstance(value, (str, bytes, dict)):
        return []
    try:
        return list(value)
    except TypeError:
        return []


def assess(tool_id, result):
    """Return status, scope and reasons for one tool's result.

    ``result`` is the actual analyzer return object (before or after JSON
    conversion). Missing evidence is treated as a limitation, never as a pass.
    """
    scopes = {
        'sfr': '所选斜边区域的空间频率响应。',
        'color': '检测到的 24 色块与内置参考值的比较，受拍摄和检测条件影响。',
        'distortion': '网格图案及拟合模型下的畸变估计。',
        'step_chart': '所检测灰阶的响应与基于假定曝光序号的拟合。',
        'white_balance': '所选中性区域的通道偏差；色温仅为估计。',
        'calibrate': '输入棋盘格图像对应的相机标定结果。',
    }
    scope = scopes.get(tool_id, '未知分析范围。')
    reasons = []
    status = 'usable'

    def limit(reason):
        nonlocal status
        if status != 'invalid':
            status = 'limited'
        reasons.append(reason)

    def invalid(reason):
        nonlocal status
        status = 'invalid'
        reasons.append(reason)

    if tool_id not in scopes:
        return {'status': 'invalid', 'scope': scope, 'reasons': ['未知分析工具。']}
    if not isinstance(result, dict):
        return {'status': 'invalid', 'scope': scope, 'reasons': ['结果格式无效。']}
    if result.get('success') is not True:
        msg = result.get('message')
        return {'status': 'invalid', 'scope': scope,
                'reasons': ['分析未成功' + (f'：{msg}' if msg else '。')]}
    m = result.get('metrics')
    if not isinstance(m, dict) or not m:
        return {'status': 'invalid', 'scope': scope, 'reasons': ['缺少测量指标。']}

    if tool_id == 'sfr':
        n, mtf = _number(m.get('rois_valid')), _number(m.get('mtf50_lum'))
        if n is None or n <= 0 or mtf is None or mtf <= 0:
            invalid('缺少有效斜边或有效 MTF50，不能解释零值。')
        else:
            limit('汇总值取自评分最高的区域，不表示整幅图像的平均清晰度。')
            rois = _sequence(result.get('per_roi'))
            if not rois:
                limit('缺少逐区域曲线，无法核对阈值是否在频率范围内相交。')
            else:
                # The module selects max(edge_contrast * luminance MTF50).
                try:
                    def score(r):
                        vals = _sequence(r.get('mtf50'))
                        return float(r.get('edge_contrast', 0)) * float(vals[3] if len(vals) >= 4 else vals[0])
                    best = max(rois, key=score)
                    freq = _sequence(best.get('freq'))
                    if not freq or mtf >= float(freq[-1]) - 1e-5:
                        limit('MTF50 可能落在曲线频率上限，需查看曲线确认是否真正越过 50%。')
                except (TypeError, ValueError, IndexError, AttributeError):
                    limit('无法核对 MTF50 与频率范围的关系。')
    elif tool_id == 'color':
        de = _number(m.get('delta_e_mean'))
        if de is None or de < 0:
            invalid('缺少有效平均色差。')
        detection = result.get('detection') or {}
        if not isinstance(detection, dict) or not confirmed(detection.get('verified')):
            limit('色卡色相验证未通过或未提供，色块位置及顺序需要核对。')
        clipped = _number(m.get('clipped_patch_count'))
        if clipped and clipped > 0:
            limit(f'{int(clipped)} 个色块存在明显高光通道截断，色差会受到影响。')
        limit('色差以内置 D50 色卡参考值计算；拍摄光源、白平衡和色彩空间会影响比较。')
        labels = _sequence(result.get('patch_labels'))
        if labels and len(labels) != 24:
            invalid('色块数量不完整。')
    elif tool_id == 'distortion':
        if any(_number(m.get(k)) is None for k in ('k1', 'smia_tv_pct', 'reprojection_rms')):
            invalid('畸变拟合指标缺失或不是有限数值。')
        else:
            from ..modules.distortion.distortion_cal import _compute_tv_distortion
            tv = _compute_tv_distortion(float(m['k1']))
            if tv is None or abs(tv * 100 - float(m['smia_tv_pct'])) > 0.05:
                invalid('保存的畸变百分比与径向系数不一致，请用当前版本重新测量。')
        points = _number(m.get('n_points'))
        if points is None or points <= 0:
            invalid('缺少有效网格点。')
        if (_number(m.get('n_vertical_lines')) or 0) <= 0 or (_number(m.get('n_horizontal_lines')) or 0) <= 0:
            limit('水平或垂直网格线证据不足，请检查检测结果。')
        if m.get('grid_method') == 'cell_centers':
            coverage = _number(m.get('grid_coverage_fraction'))
            if coverage is not None:
                limit(f'网格采样点包围区域约占原图 {coverage*100:.1f}%，请检查边缘覆盖与采样图。')
        limit('畸变数值依赖网格检测和单参数拟合，应结合检测图检查。')
    elif tool_id == 'step_chart':
        steps, gamma, r2 = (_number(m.get(k)) for k in ('num_steps', 'gamma', 'gamma_r2'))
        if steps is None or steps <= 0:
            invalid('未得到有效灰阶块。')
        if gamma is None or gamma <= 0 or r2 is None:
            limit('伽马拟合缺失或失败；零值不能作为测量结果。')
        elif r2 < 0.9:
            limit(f'拟合优度 R² 为 {r2:g}，拟合与灰阶数据的吻合有限。')
        if gamma is not None and (gamma <= 0.101 or gamma >= 4.999):
            limit('伽马拟合触及参数边界，数值不宜作为可靠的伽马测量。')
        limit('拟合使用色块序号假定曝光量，动态范围由像素对比度估计，不能直接视作标准测得的传感器动态范围。')
    elif tool_id == 'white_balance':
        errors = _sequence(m.get('wb_errors'))
        if not errors or any(_number(v) is None for v in errors):
            invalid('缺少有效的中性区域白平衡偏差。')
        diag = result.get('diagnostic') or {}
        means = _sequence(diag.get('rgb_means')) if isinstance(diag, dict) else []
        if not means:
            limit('缺少区域平均颜色，无法排查空区域或全黑区域。')
        else:
            bad = 0
            for row in means:
                rgb = [_number(v) for v in _sequence(row)]
                if len(rgb) != 3 or any(v is None or v <= 0 for v in rgb):
                    bad += 1
            if bad == len(means):
                invalid('所有中性区域为空或存在零通道，偏差零值可能是计算回退值。')
            elif bad:
                limit(f'{bad} 个区域为空或存在零通道，对应偏差可能不可靠。')
        if not confirmed(m.get('cct_reliable')):
            limit('相关色温未通过算法可靠性判断，不宜解释其数值。')
        limit('请核对所选区域确为中性灰，算法无法单独证明这一点。')
    elif tool_id == 'calibrate':
        used = _number(m.get('used_images'))
        fx, fy, rms = (_number(m.get(k)) for k in ('fx', 'fy', 'rms_error'))
        if used is None or used < 2 or fx is None or fy is None or fx <= 0 or fy <= 0 or rms is None or rms < 0:
            invalid('标定图像数量或相机参数无效。')
        else:
            if used < 5:
                limit(f'仅使用 {int(used)} 张图像，参数稳定性需要更多不同姿态的图像验证。')
            limit('重投影误差不能单独证明标定准确，还需检查图像姿态覆盖及误差图。')
    return {'status': status, 'scope': scope, 'reasons': reasons}
