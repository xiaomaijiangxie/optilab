"""Render measured evidence locally. Online planning may prioritize follow-up checks."""
from __future__ import annotations

import json
import re
from math import isfinite

from ..agent.config import ask_llm, is_llm_available
from ..agent.registry import TOOL_BY_ID
from .quality import assess, confirmed

FIELDS = {
    "sfr": (("mtf50_lum", "最佳区域亮度 MTF50", "周期/像素"), ("rois_valid", "有效选区数", "")),
    "distortion": (("smia_tv_pct", "网格 TV 畸变", "%"), ("k1", "径向系数", "")),
    "color": (("delta_e_mean", "平均色差 ΔE76", ""), ("delta_e_max", "最大色差 ΔE76", "")),
    "white_balance": (("wb_errors", "各中性灰块的白平衡误差", "%"), ("color_temp_k", "估算色温", "K")),
    "step_chart": (("gamma", "Gamma", ""), ("gamma_r2", "曲线拟合优度", ""), ("num_steps", "灰阶数", "")),
    "calibrate": (("used_images", "参与标定的图像数", ""), ("rms_error", "重投影均方根误差", "像素"), ("fx", "水平焦距", "像素"), ("fy", "垂直焦距", "像素")),
}
CHECKS = {
    "sfr": "查看斜边选区与 MTF 曲线，观察细节对比度随空间频率的变化。",
    "distortion": "查看网格采样图，观察边缘直线的弯曲方向。",
    "color": "对照原色卡核对色块方向、顺序和参考光源。",
    "white_balance": "检查所选灰块是否中性、曝光是否充分，并在同一光源下复测。",
    "step_chart": "核对灰阶顺序、参考曝光级差和曲线拟合图。",
    "calibrate": "用未参与标定的棋盘格照片检验预测角点的位置。",
}
LABELS = {"usable": "测量结果", "limited": "测量结果", "invalid": "未获得有效结果"}
EXPLANATIONS = {
    "sfr": "MTF50 表示对比度降至一半时的空间频率，数值越大通常表示所选斜边越清晰。",
    "distortion": "TV 畸变反映网格的几何变形；负值表示桶形趋势，正值表示枕形趋势。",
    "color": "ΔE76 表示测得色块与参考色块的色差，数值越小表示越接近所用参考值。",
    "white_balance": "白平衡偏差描述中性区域各颜色通道的差异。",
    "step_chart": "拟合优度表示拟合曲线与灰阶数据的吻合程度，越接近 1 通常越吻合。",
    "calibrate": "重投影误差描述检测到的角点与标定模型预测位置的偏差。",
}

def number(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (float, int)) and not isinstance(value, bool) and isfinite(value):
        return f"{value:.5g}"
    if isinstance(value, (list, tuple)) and value and len(value) <= 24:
        parts = [number(v) for v in value]
        if all(parts):
            return "、".join(parts)
    return ""

def generate_report_with_metadata(results: dict, user_prompt: str = "", use_llm: bool = True):
    measurements = results.get("results", {})
    lines = ["# 光学像质测量报告", ""]
    if user_prompt:
        lines.extend(["检测目标：" + user_prompt, ""])
    lines.extend(["## 关键指标", "", "| 指标 | 数值 |", "|---|---|"])
    evidence = {}
    findings_for_conclusion = []
    rows = 0
    for tool, result in measurements.items():
        assessment = assess(tool, result)
        evidence[tool] = assessment
        status = assessment["status"]
        tool_name = TOOL_BY_ID.get(tool, {}).get('name_cn', tool)
        metrics = result.get("metrics") if isinstance(result, dict) else {}
        if status != "invalid":
            for key, title, unit in FIELDS.get(tool, ()):
                if key == "color_temp_k" and not confirmed(metrics.get("cct_reliable")):
                    continue
                if key == "gamma" and not (metrics.get("gamma") and (metrics.get("gamma_r2") or 0) >= 0.9):
                    continue
                value = number(metrics.get(key))
                if value:
                    label = f"{tool_name}：{title}" if len(measurements) > 1 else title
                    lines.append(f"| {label} | {value} {unit} |".replace("  |", " |"))
                    rows += 1
        reasons = assessment["reasons"]
        # Keep concrete data-quality findings; routine scope is explained in
        # the metric description and does not need a second warning.
        if status != "invalid":
            keywords = ("未通过", "不足", "截断", "边界", "失败", "不一致", "R²", "无法")
            reasons = [r for r in reasons if any(k in r for k in keywords)]
        if reasons:
            findings_for_conclusion.append(tool_name + "：" + "；".join(str(r).rstrip('。') for r in reasons[:2]) + "。")
    if not rows:
        lines.append("| 测量结果 | 暂无有效指标 |")
    for tool, error in (results.get("errors") or {}).items():
        findings_for_conclusion.append(f"{TOOL_BY_ID.get(tool, {}).get('name_cn', tool)}：{error}")
    candidates = [tool for tool in evidence if tool in CHECKS]
    method, reason = "template", ""
    if use_llm and candidates and is_llm_available():
        try:
            facts = {}
            allowed_numbers = {0.0, 0.5, 1.0, 50.0, 100.0}
            rounded_derived_numbers = set()
            for tool in candidates:
                result = measurements[tool]
                metrics = result.get("metrics", {})
                values = {}
                if evidence[tool]["status"] != "invalid":
                    for key, title, unit in FIELDS.get(tool, ()):
                        if key == "gamma" and (metrics.get("gamma_r2") or 0) < 0.9:
                            continue
                        if key == "color_temp_k" and not confirmed(metrics.get("cct_reliable")):
                            continue
                        value = number(metrics.get(key))
                        if value:
                            values[title] = {"value": value, "unit": unit}
                            if isinstance(metrics.get(key), (int, float)):
                                allowed_numbers.add(float(metrics[key]))
                important = ("未通过", "不足", "截断", "边界", "失败", "不一致", "R²", "无法")
                findings = [r for r in evidence[tool]["reasons"] if any(k in r for k in important)]
                facts[tool] = {"测量结果": values,
                               "测量状态": "未获得有效结果" if evidence[tool]["status"] == "invalid" else "已获得测量结果",
                               "需要关注的具体问题": findings}
                if evidence[tool]["status"] != "invalid":
                    extra = {}
                    for key, raw in metrics.items():
                        # The current step-chart values use image levels and a
                        # zero-floor heuristic, not a validated contrast or
                        # sensor dynamic-range measurement.
                        if tool == 'step_chart' and key in ('contrast_ratio', 'dynamic_range_db'):
                            continue
                        if key == "gamma" and (metrics.get("gamma_r2") or 0) < 0.9:
                            continue
                        if key == "color_temp_k" and not confirmed(metrics.get("cct_reliable")):
                            continue
                        rendered = number(raw)
                        if rendered:
                            extra[key] = rendered
                            items = raw.tolist() if hasattr(raw, "tolist") else raw
                            for item in items if isinstance(items, (list, tuple)) else [items]:
                                if isinstance(item, (int, float)) and isfinite(item):
                                    allowed_numbers.add(float(item))
                    facts[tool]["其他实测指标"] = extra
                if tool == "sfr" and evidence[tool]["status"] != "invalid":
                    allowed_numbers.add(30.0)  # Definition of MTF30.
                    facts[tool]["汇总方式"] = "各有效选区分别计算；主要 MTF50 取边缘对比度与亮度 MTF50 乘积最高的单个选区，不是各选区平均值。"
                    facts[tool]["概念"] = "MTF50 是对比度下降至一半的频率；这不是能分辨的最细条纹或分辨率极限。"
                    mtf = metrics.get("mtf50_lum")
                    if isinstance(mtf, (int, float)) and isfinite(mtf) and mtf > 0:
                        period = round(1.0 / float(mtf), 2)
                        facts[tool]["MTF50对应的每周期像素数"] = period
                        allowed_numbers.add(period)
                        rounded_derived_numbers.update((float(round(period)), round(period, 1)))
                    region_values = []
                    for region in result.get("per_roi", []):
                        vals = region.get("mtf50")
                        if vals is not None and len(vals) >= 4:
                            value = float(vals[3])
                            if isfinite(value) and value > 0:
                                region_values.append(round(value, 5))
                    if region_values:
                        allowed_numbers.update(region_values)
            response = ask_llm([
                {"role":"system","content":"You write concise Markdown reports."},
                {"role":"user","content":"你是一名光学课程助教，请根据用户目标和实测结果撰写完整的中文 Markdown 报告，控制篇幅，在输出结束前完成最后一句。一般依次使用‘关键指标’‘结论’‘教学解读’三个部分，关键指标用两列表格呈现，并根据本次测试选取有意义的指标；可按实际内容自然组织段落，不必机械套话。结论分析本次结果；教学解读结合实际数据解释指标及现象，让学生能够理解。只引用提供的实测数据，不编造数值、图像细节、器材类型、等级标准或原因；测量失败或数值存在具体问题时简短说明一次。不要写防御性或重复性的总结，不要写‘解读时应把重点放在……而不是……’‘不应据此推断……’‘若要获得可靠结论需要重新测量’或泛泛的复测建议；解释完指标和本次结果即结束。不要推测拟合失败的原因，不要把未提供的动态范围或对比度称为实测值；不要根据数值大小臆测图像表现。避免重复表格中所有数字、空泛结论和无信息量的内容。MTF50 来自评分最高的单个选区。\n" + json.dumps({"用户目标":user_prompt,"结构化检测结果":facts},ensure_ascii=False)}
            ], temperature=0.7, max_tokens=900).strip()
            response = re.sub(r"，(?:没有|未提供|缺少)[^。！？]*(?:基准|标准)", "", response)
            response = re.sub(r"[^。！？\n]*(?:没有出现失败项|没有失败项|无需特别关注)[^。！？\n]*[。！？]", "", response)
            # Remove stock defensive conclusions without removing concrete
            # measurement failures, such as a fit reaching its boundary.
            response = re.sub(r"[^。！？\n]*(?:解读|理解|分析)[^。！？\n]*(?:重点|应着重)[^。！？\n]*(?:而不是|而非)[^。！？\n]*[。！？]", "", response)
            response = re.sub(r"[^。！？\n]*(?:若要|如果要|为了|如需)[^。！？\n]*(?:可靠|可信|准确)[^。！？\n]*(?:重新测量|重新检测|复测)[^。！？\n]*[。！？]", "", response)
            unrelated = {"distortion": ("畸变", "桶形", "枕形"),
                         "color": ("色差", "色卡", "色彩准确性"),
                         "sfr": ("清晰度", "斜边"),
                         "white_balance": ("白平衡",), "calibrate": ("标定",)}
            # Some concepts naturally occur in related analyses: calibration
            # has distortion parameters, and white-balance uses a color card.
            related = {"distortion": {"calibrate"}, "color": {"white_balance"},
                       "white_balance": {"color"}}
            unsupported = any(term in response for tool, terms in unrelated.items()
                              if tool not in candidates and not (related.get(tool, set()) & set(candidates))
                              for term in terms)
            # Permit rounded forms of actual values, but reject invented figures.
            numerals = re.findall(r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?", response)
            invented = any(float(v) not in rounded_derived_numbers and
                           not any(abs(float(v)-x) <= max(0.0001,abs(x)*.005)
                                   for x in allowed_numbers) for v in numerals)
            unverifiable = any(term in response.lower() for term in ("limited", "usable", "invalid", "接近像素极限", "接近极限", "接近奈奎斯特", "最细条纹", "最细可分辨", "分辨率极限", "清晰度上限", "最细能分辨"))
            if "sfr" in candidates and any(term in response for term in ("综合表现", "综合结果", "平均清晰度")):
                unverifiable = True
            if "sfr" in candidates and (re.search(r"(?:全部|均|都).{0,8}(?:参与|用于).{0,6}(?:汇总|平均)", response) or
                    re.search(r"(?:MTF50|频率|数值).{0,12}越小.{0,18}(?:越细|更细|越清晰)", response, re.I) or
                    re.search(r"MTF30[^。！？\n]{0,30}(?:更低|较低)[^。！？\n]{0,8}频率", response, re.I)):
                unverifiable = True
            if not response or len(response)>5000 or unsupported or invented or unverifiable:
                raise ValueError("模型解读包含未提供的数据或无关项目")
            return response.rstrip() + '\n', 'llm', ''
        except Exception as exc:
            reason = f"模型解读暂不可用（{type(exc).__name__}）"
    else:
        reason = "离线模式或在线模型不可用"
    lines.extend(['', '## 结论', ''])
    lines.append(' '.join(findings_for_conclusion) if findings_for_conclusion else
                 ('已获得上述测量结果。' if rows else '当前没有可报告的测量结果。'))
    descriptions = [EXPLANATIONS[tool] for tool in candidates
                    if evidence[tool]["status"] != "invalid" and tool in EXPLANATIONS]
    lines.extend(['', '## 教学解读', '', ' '.join(descriptions) if descriptions else '请检查图片和检测条件后重试。'])
    return "\n".join(lines).strip() + "\n", method, reason

def generate_report(results: dict, user_prompt: str = "", use_llm: bool = True) -> str:
    return generate_report_with_metadata(results, user_prompt, use_llm)[0]

