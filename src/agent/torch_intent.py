"""PyTorch multi-label intent classifier used as an offline Agent fallback."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re
from typing import Any

from .registry import ALL_TOOL_IDS


FEATURE_DIM = 2048
HIDDEN_DIM = 128
DEFAULT_THRESHOLD = 0.45
MAX_TEXT_LENGTH = 96
_FULL_SCAN_PATTERNS = ("全面", "全部", "综合", "完整", "画质", "full scan", "comprehensive", "every test")
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "torch_intent.pt"


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())[:MAX_TEXT_LENGTH]


def _feature_tokens(text: str) -> list[str]:
    """Create mixed character n-grams and English word features."""
    text = _normalise(text)
    if not text:
        return []
    compact = text.replace(" ", "_")
    tokens = [f"c1:{char}" for char in compact]
    for size in (2, 3):
        tokens.extend(f"c{size}:{compact[index:index + size]}" for index in range(len(compact) - size + 1))
    tokens.extend(f"w:{word}" for word in re.findall(r"[a-z]+(?:\d+(?:\.\d+)?)?|\d+(?:\.\d+)?", text))
    return tokens


def vectorise_text(text: str, *, feature_dim: int = FEATURE_DIM):
    """Return a deterministic L2-normalised hashed feature tensor."""
    import torch

    vector = torch.zeros(feature_dim, dtype=torch.float32)
    for token in _feature_tokens(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest, "little") % feature_dim
        vector[index] += 1.0
    norm = float(torch.linalg.vector_norm(vector))
    if norm:
        vector /= norm
    return vector


def build_model(feature_dim: int = FEATURE_DIM, hidden_dim: int = HIDDEN_DIM, output_dim: int | None = None):
    """Build the small neural classifier without importing torch at module import time."""
    import torch.nn as nn

    output_dim = output_dim or len(ALL_TOOL_IDS)
    return nn.Sequential(
        nn.Linear(feature_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(hidden_dim, output_dim),
    )


class TorchIntentClassifier:
    def __init__(self, checkpoint_path: str | Path = MODEL_PATH) -> None:
        import torch

        self.path = Path(checkpoint_path)
        try:
            checkpoint: dict[str, Any] = torch.load(self.path, map_location="cpu", weights_only=True)
        except TypeError:  # torch < 2.0
            checkpoint = torch.load(self.path, map_location="cpu")
        self.tool_ids = list(checkpoint.get("tool_ids", ALL_TOOL_IDS))
        self.feature_dim = int(checkpoint.get("feature_dim", FEATURE_DIM))
        self.hidden_dim = int(checkpoint.get("hidden_dim", HIDDEN_DIM))
        self.threshold = float(checkpoint.get("threshold", DEFAULT_THRESHOLD))
        self.model = build_model(self.feature_dim, self.hidden_dim, len(self.tool_ids))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict(self, text: str) -> dict[str, Any]:
        import torch

        if not _normalise(text):
            return {
                "intents": [],
                "confidence": 0.0,
                "method": "torch",
                "probabilities": {tool_id: 0.0 for tool_id in self.tool_ids},
            }
        if any(pattern in _normalise(text) for pattern in _FULL_SCAN_PATTERNS):
            return {
                "intents": ALL_TOOL_IDS[:],
                "confidence": 1.0,
                "method": "torch_full_scan_guard",
                "probabilities": {tool_id: 1.0 for tool_id in self.tool_ids},
            }
        features = vectorise_text(text, feature_dim=self.feature_dim).unsqueeze(0)
        with torch.no_grad():
            probabilities = torch.sigmoid(self.model(features))[0]
        probability_map = {
            tool_id: round(float(probabilities[index]), 6)
            for index, tool_id in enumerate(self.tool_ids)
        }
        intents = [
            tool_id
            for tool_id in ALL_TOOL_IDS
            if probability_map.get(tool_id, 0.0) >= self.threshold
        ]
        confidence = max(probability_map.values(), default=0.0)
        if not intents:
            confidence = 1.0 - confidence
        return {
            "intents": intents,
            "confidence": round(confidence, 6),
            "method": "torch",
            "probabilities": probability_map,
        }


def is_torch_intent_available(checkpoint_path: str | Path = MODEL_PATH) -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return Path(checkpoint_path).is_file()


@lru_cache(maxsize=1)
def get_torch_intent_classifier() -> TorchIntentClassifier:
    return TorchIntentClassifier()


def predict_torch_intent(text: str) -> dict[str, Any]:
    return get_torch_intent_classifier().predict(text)
