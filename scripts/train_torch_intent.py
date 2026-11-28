"""Train and save the lightweight PyTorch intent classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.agent.registry import ALL_TOOL_IDS, TOOLS
from src.agent.torch_intent import (
    DEFAULT_THRESHOLD,
    FEATURE_DIM,
    HIDDEN_DIM,
    MODEL_PATH,
    build_model,
    vectorise_text,
)


def _is_chinese(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def build_training_samples() -> list[tuple[str, list[str]]]:
    samples: list[tuple[str, list[str]]] = []
    for tool in TOOLS:
        tool_id = tool["id"]
        for keyword in tool["keywords"]:
            if _is_chinese(keyword):
                templates = (
                    keyword,
                    f"测一下{keyword}",
                    f"帮我看看{keyword}",
                    f"{keyword}怎么样",
                    f"分析{keyword}",
                )
            else:
                templates = (
                    keyword,
                    f"check {keyword}",
                    f"measure {keyword}",
                    f"analyze {keyword}",
                    f"{keyword} please",
                )
            samples.extend((text, [tool_id]) for text in templates)

    representatives = {
        "sfr": ("清晰度", "sharpness"),
        "color": ("色彩", "color accuracy"),
        "distortion": ("畸变", "distortion"),
        "step_chart": ("灰阶", "oecf"),
        "white_balance": ("白平衡", "white balance"),
        "calibrate": ("相机标定", "camera calibration"),
    }
    for left_index, left in enumerate(ALL_TOOL_IDS):
        for right in ALL_TOOL_IDS[left_index + 1 :]:
            samples.append((f"测{representatives[left][0]}和{representatives[right][0]}", [left, right]))
            samples.append((f"{representatives[left][1]} and {representatives[right][1]}", [left, right]))

    full_scan = (
        "全面分析这张图",
        "全部跑一遍",
        "综合检测",
        "完整检测所有指标",
        "帮我分析画质",
        "full scan",
        "run every imaging test",
        "comprehensive image quality analysis",
    )
    samples.extend((text, ALL_TOOL_IDS[:]) for text in full_scan)

    # Conversational forms that are easy to miss with sparse keyword templates.
    samples.extend(
        [
            ("照片糊吗", ["sfr"]),
            ("图像清晰吗", ["sfr"]),
            ("锐不锐利", ["sfr"]),
            ("颜色偏差多少", ["color"]),
            ("颜色准不准", ["color"]),
            ("色彩偏差大吗", ["color"]),
        ]
    )

    negatives = (
        "帮我看看这张图",
        "今天天气真好",
        "hello optilab",
        "这是什么",
        "没有特别要求",
        "保存文件",
        "导出报告",
        "你好",
        "thank you",
        "open the image",
    )
    samples.extend((text, []) for text in negatives)

    deduplicated: dict[str, list[str]] = {}
    for text, labels in samples:
        deduplicated[text.strip().lower()] = labels
    return [(text, labels) for text, labels in deduplicated.items()]


def make_targets(samples):
    index = {tool_id: position for position, tool_id in enumerate(ALL_TOOL_IDS)}
    features = torch.stack([vectorise_text(text) for text, _ in samples])
    targets = torch.zeros((len(samples), len(ALL_TOOL_IDS)), dtype=torch.float32)
    for row, (_, labels) in enumerate(samples):
        for label in labels:
            targets[row, index[label]] = 1.0
    return features, targets


def metrics(logits, targets, threshold):
    predictions = (torch.sigmoid(logits) >= threshold).to(torch.float32)
    tp = float(((predictions == 1) & (targets == 1)).sum())
    fp = float(((predictions == 1) & (targets == 0)).sum())
    fn = float(((predictions == 0) & (targets == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact = float((predictions == targets).all(dim=1).to(torch.float32).mean())
    return {"precision": precision, "recall": recall, "f1": f1, "exact_match": exact}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    samples = build_training_samples()
    random.shuffle(samples)
    features, targets = make_targets(samples)
    split = max(1, int(len(samples) * 0.85))
    train_x, val_x = features[:split], features[split:]
    train_y, val_y = targets[:split], targets[split:]

    model = build_model()
    positives = train_y.sum(dim=0).clamp(min=1.0)
    pos_weight = (len(train_y) - positives) / positives
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=1e-4)

    for epoch in range(args.epochs):
        model.train()
        optimiser.zero_grad()
        loss = criterion(model(train_x), train_y)
        loss.backward()
        optimiser.step()
        if epoch in {0, 29, 59, 119, args.epochs - 1}:
            model.eval()
            with torch.no_grad():
                train_metrics = metrics(model(train_x), train_y, args.threshold)
                val_metrics = metrics(model(val_x), val_y, args.threshold)
            print(epoch + 1, round(float(loss), 6), train_metrics, val_metrics)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "tool_ids": ALL_TOOL_IDS,
            "feature_dim": FEATURE_DIM,
            "hidden_dim": HIDDEN_DIM,
            "threshold": args.threshold,
            "training_samples": len(samples),
            "seed": args.seed,
        },
        args.output,
    )
    model.eval()
    with torch.no_grad():
        result = {
            "train": metrics(model(train_x), train_y, args.threshold),
            "validation": metrics(model(val_x), val_y, args.threshold),
            "samples": len(samples),
            "train_samples": len(train_x),
            "validation_samples": len(val_x),
            "output": str(args.output),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
