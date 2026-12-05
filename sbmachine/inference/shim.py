"""共享的 OpenAI 兼容 Chat Completions 客户端（薄兼容入口）。

整洁迁移（计划书 §3.1）后本模块只做两件事：
1. re-export LLM Protocol Core（sbmachine.llm_protocol）的全部共用符号，
   供既有调用方（phase3b、cloud_memory、cloud_cache、llmb_api）零改动继续使用。
2. re-export cloud adapter 的全局状态符号（信号量/在途计数），
   兼容旧测试与调用方的 `llm_shim._scope_semaphore` 等属性访问。

M1 清退：P3 只使用云端调用；本地 vLLM 分流（含测试兼容壳 local_adapter）
已退役并删除，回环端点不再被特殊处理——统一走 cloud_adapter.cloud_generate。
"""
from __future__ import annotations

from sbmachine.inference import adapter as cloud_adapter
from sbmachine.inference.protocol import (  # noqa: F401  - 兼容 re-export
    _ApiChatResult,
    _consume_sse_response,
    _dump_api_log,
    _is_retryable_request_error,
    _load_secrets,
    _post_openai_with_retry,
    _request_error_category,
    _resolve_api_key,
    _resolve_base_url,
    accept_api_response,
    record_validation_reason,
)
from sbmachine.inference.adapter import (  # noqa: F401  - 兼容 re-export
    _in_flight_count,
    _in_flight_end,
    _in_flight_start,
    _scope_semaphore,
    probe_api_connectivity,
)

def _execute_openai_chat(
    messages: list[dict],
    llm_config: dict,
    max_tokens: int | None = None,
    log_ctx: dict | None = None,
    secret_scope: str | None = None,
    response_format: dict | None = None,
) -> str:
    """向 OpenAI 兼容的 Chat 端点发起一次无状态请求（统一入口，M1 后仅云端）。

    response_format 仅在调用方显式传入时才写入 payload（如 {"type": "json_object"}）。
    """
    base_url = _resolve_base_url(secret_scope, llm_config)
    if not base_url:
        raise ValueError("LLM base_url is not configured; set base_url in .env")
    return cloud_adapter.cloud_generate(
        messages, llm_config, max_tokens=max_tokens, log_ctx=log_ctx,
        secret_scope=secret_scope, response_format=response_format,
    )
