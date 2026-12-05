"""OpenAI 兼容 Chat Completions 的共享薄入口。

保留协议层与云端 adapter 的兼容 re-export，并提供统一的无状态请求入口；
所有请求只走云端调用路径。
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
    """向 OpenAI 兼容的 Chat 端点发起一次无状态请求（统一走云端）。

    response_format 仅在调用方显式传入时才写入 payload（如 {"type": "json_object"}）。
    """
    base_url = _resolve_base_url(secret_scope, llm_config)
    if not base_url:
        raise ValueError("LLM base_url is not configured; set base_url in .env")
    return cloud_adapter.cloud_generate(
        messages, llm_config, max_tokens=max_tokens, log_ctx=log_ctx,
        secret_scope=secret_scope, response_format=response_format,
    )
