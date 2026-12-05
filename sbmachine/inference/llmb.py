"""Phase 3b 的 OpenAI 兼容 API 后端。"""
from __future__ import annotations

from pathlib import Path

from sbmachine.common import PROJECT_ROOT, resolve_path
from sbmachine.inference.llma import _generate


STYLE_DEFAULTS = {
    "style_temperature": 0.55,
    "style_top_p": 0.85,
    "style_frequency_penalty": 0.2,
    "cloud_style_output_max_tokens": 131072,
    "style_max_retries": 3,
}


def style_runtime_config(config: dict) -> tuple[dict, dict]:
    """读取 Phase3b 专属采样/验收配置；缺省采用 128k 统一输出上限。"""
    llm_cfg = dict(config.get("llm", {}) if isinstance(config.get("llm"), dict) else {})
    semantic = config.get("semantic", {}) if isinstance(config.get("semantic"), dict) else {}
    effective = {key: semantic.get(key, default) for key, default in STYLE_DEFAULTS.items()}
    if semantic.get("cloud_style_output_max_tokens"):
        effective["cloud_style_output_max_tokens"] = int(semantic["cloud_style_output_max_tokens"])
    elif semantic.get("style_output_max_tokens"):
        effective["cloud_style_output_max_tokens"] = int(semantic["style_output_max_tokens"])
    llm_cfg.update({
        "temperature": float(effective["style_temperature"]),
        "top_p": float(effective["style_top_p"]),
        "frequency_penalty": float(effective["style_frequency_penalty"]),
    })
    return llm_cfg, effective


def load_style_skill(config: dict) -> str:
    """从配置里读取解说风格 skill 文件内容，缺失时返回空串。"""
    skill_path = (config.get("paths", {}) or {}).get("style_skill")
    path = resolve_path(skill_path, base=PROJECT_ROOT)
    if path is None or not Path(path).exists():
        return ""
    return Path(path).read_text(encoding="utf-8").strip()


def generate(
    prompt: str,
    llm_cfg: dict,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    log_ctx: dict | None = None,
    response_format: dict | None = None,
) -> str:
    """向 Phase 3b 的 OpenAI 兼容后端发起一次生成请求。"""
    return _generate("llmb", prompt, llm_cfg, system_prompt=system_prompt, max_tokens=max_tokens,
                     log_ctx=log_ctx, response_format=response_format)
