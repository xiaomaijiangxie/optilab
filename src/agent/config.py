"""Optional LLM/VLM configuration helpers for the agent layer.

LLM (text): DeepSeek first, with backward compatibility for Aliyun MaaS / MiniMax / OpenAI.
VLM (vision): Aliyun MaaS (Qwen) first, falling back to LLM settings.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import ssl
from functools import lru_cache
from typing import Any

import numpy as np
from openai import OpenAI
from PIL import Image

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency at runtime
    def load_dotenv(*args, **kwargs):
        return False


load_dotenv()

log = logging.getLogger(__name__)


def _clean_env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _first_env(*names: str, default: str = "") -> str:
    for name in names:
        value = _clean_env(name)
        if value:
            return value
    return default


@lru_cache(maxsize=1)
def get_agent_settings() -> dict[str, Any]:
    """Read agent-related configuration from environment variables."""
    llm_api_key = _first_env(
        "DEEPSEEK_API_KEY",
        "ALIYUN_COMPAT_API_KEY",
        "ALIYUN_MAAS_API_KEY",
        "MINIMAX_API_KEY",
        "OPENAI_API_KEY",
    )
    llm_base_url = _first_env(
        "DEEPSEEK_BASE_URL",
        "ALIYUN_COMPAT_BASE_URL",
        "ALIYUN_MAAS_BASE_URL",
        "MINIMAX_BASE_URL",
        "OPENAI_BASE_URL",
    )
    llm_model = _first_env(
        "DEEPSEEK_MODEL",
        "ALIYUN_COMPAT_LLM_MODEL",
        "ALIYUN_MAAS_LLM_MODEL",
        "MINIMAX_MODEL",
        "OPENAI_MODEL",
    )

    vlm_api_key = _first_env(
        "ALIYUN_COMPAT_VLM_API_KEY",
        "ALIYUN_MAAS_VLM_API_KEY",
        "VLM_API_KEY",
        default=llm_api_key,
    )
    vlm_base_url = _first_env(
        "ALIYUN_COMPAT_VLM_BASE_URL",
        "ALIYUN_MAAS_VLM_BASE_URL",
        "VLM_BASE_URL",
        default=llm_base_url,
    )
    vlm_model = _first_env(
        "ALIYUN_COMPAT_VLM_MODEL",
        "ALIYUN_MAAS_VLM_MODEL",
        "VLM_MODEL",
    )

    return {
        "llm_api_key": llm_api_key,
        "llm_base_url": llm_base_url,
        "llm_model": llm_model,
        "vlm_api_key": vlm_api_key,
        "vlm_base_url": vlm_base_url,
        "vlm_model": vlm_model,
    }


def is_llm_available() -> bool:
    settings = get_agent_settings()
    return bool(settings["llm_api_key"] and settings["llm_model"])


def is_vlm_available() -> bool:
    settings = get_agent_settings()
    return bool(settings["vlm_api_key"] and settings["vlm_model"])


def _build_client(api_key: str, base_url: str) -> OpenAI:
    kwargs: dict[str, Any] = {"api_key": api_key, "timeout": 20.0, "max_retries": 1}
    if base_url:
        kwargs["base_url"] = base_url
    # httpx honours SSL_CERT_FILE from the parent process. Some managed
    # environments export a certificate path that exists but is unreadable by
    # the current interpreter, causing OpenAI client construction to fail before
    # any request is made. Build an explicit default trust store in that case;
    # a valid user-supplied certificate remains untouched.
    cert_file = os.getenv("SSL_CERT_FILE", "").strip()
    if cert_file:
        try:
            with open(cert_file, "rb"):
                pass
        except OSError:
            try:
                import httpx

                kwargs["http_client"] = httpx.Client(
                    verify=ssl.create_default_context(),
                    trust_env=True,
                )
                log.warning("Ignoring unreadable SSL_CERT_FILE for LLM client: %s", cert_file)
            except Exception as exc:  # pragma: no cover - defensive fallback
                log.warning("Could not build explicit TLS client: %s", exc)
    return OpenAI(**kwargs)


def _flatten_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


def ask_llm(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 512,
    model: str | None = None,
) -> str:
    """Call the configured text model via an OpenAI-compatible API."""
    settings = get_agent_settings()
    if not is_llm_available():
        raise RuntimeError(
            "LLM is not configured. Set DEEPSEEK_API_KEY, "
            "DEEPSEEK_BASE_URL, and DEEPSEEK_MODEL."
        )

    client = _build_client(settings["llm_api_key"], settings["llm_base_url"])
    response = client.chat.completions.create(
        model=model or settings["llm_model"],
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return _flatten_message_content(response.choices[0].message.content).strip()


def image_to_data_url(image: np.ndarray, image_format: str = "JPEG") -> str:
    """Encode an RGB image as a base64 data URL for VLM calls."""
    pil_image = Image.fromarray(image.astype(np.uint8))
    # Limit request size while retaining enough detail for chart classification.
    # Full-resolution pixels are still used by the measurement tools.
    pil_image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    save_options = {"quality": 90} if image_format.upper() == "JPEG" else {}
    pil_image.save(buffer, format=image_format, **save_options)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "image/jpeg" if image_format.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{encoded}"


def ask_vlm(
    image: np.ndarray,
    prompt: str,
    *,
    temperature: float = 0.1,
    max_tokens: int = 512,
    model: str | None = None,
) -> str:
    """Call the configured vision-language model via an OpenAI-compatible API."""
    settings = get_agent_settings()
    if not is_vlm_available():
        raise RuntimeError(
            "VLM is not configured. Set ALIYUN_COMPAT_VLM_MODEL (and optionally "
            "ALIYUN_COMPAT_VLM_API_KEY / ALIYUN_COMPAT_VLM_BASE_URL) for a vision-capable model."
        )

    client = _build_client(settings["vlm_api_key"], settings["vlm_base_url"])
    data_url = image_to_data_url(image)
    response = client.chat.completions.create(
        model=model or settings["vlm_model"],
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return _flatten_message_content(response.choices[0].message.content).strip()
