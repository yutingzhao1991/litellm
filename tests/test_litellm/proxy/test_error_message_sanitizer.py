"""客户端可见错误信息的归一化测试。"""

import pytest

from litellm.proxy._types import ProxyException
from litellm.proxy.error_message_sanitizer import (
    MAX_CLIENT_ERROR_MESSAGE_CHARS,
    sanitize_client_error_message,
)

USER_REPORTED_MESSAGE = (
    "litellm.AuthenticationError: AuthenticationError: OpenAIException - this key is not enabled "
    "(tid: 202612110519485592173949052694). Received Model Group=feelfish/gemini-4-carbon\n"
    "Available Model Group Fallbacks=['feelfish-test/gemini-4-carbon']\n"
    "Error doing the fallback: litellm.BadRequestError: "
    "litellm.ContentPolicyViolationError: ContentPolicyViolationError: OpenAIException - "
    "Your request was blocked by the content safety policy. "
    "(tid: 2026121105194838672786353823615)\n"
    "model=feelfish-test/gemini-4-carbon. content_policy_fallback=None. "
    "fallbacks=[{'feelfish/deepseek-flash': ['feelfish/special/deepseek-flash']}, "
    "{'feelfish/deepseek': ['feelfish/special/deepseek-flash']}].\n\n"
    "Set 'content_policy_fallback' - https://docs.litellm.ai/docs/routing#fallbacks"
)

EXPECTED_SANITIZED_MESSAGE = (
    "litellm.AuthenticationError: OpenAIException - this key is not enabled "
    "(tid: 202612110519485592173949052694).\n"
    "model group: feelfish/gemini-4-carbon\n"
    "fallback candidates: feelfish-test/gemini-4-carbon\n"
    "fallback error: litellm.BadRequestError: litellm.ContentPolicyViolationError: OpenAIException - "
    "Your request was blocked by the content safety policy. "
    "(tid: 2026121105194838672786353823615)"
)


class TestSanitizeClientErrorMessage:
    """should 只保留客户端能理解、能行动的错误事实。"""

    def test_should_drop_router_config_dump_from_reported_error(self):
        assert (
            sanitize_client_error_message(USER_REPORTED_MESSAGE)
            == EXPECTED_SANITIZED_MESSAGE
        )

    def test_should_drop_fallback_config_for_context_window_errors(self):
        message = (
            "litellm.ContextWindowExceededError: ContextWindowExceededError: OpenAIException - "
            "This model's maximum context length is 8192 tokens. Received Model Group=feelfish/x\n"
            "Available Model Group Fallbacks=None\n"
            "model=feelfish/x. context_window_fallbacks=None. fallbacks=[{'feelfish/x': ['feelfish/y']}].\n\n"
            "Set 'context_window_fallback' - https://docs.litellm.ai/docs/routing#fallbacks"
        )

        assert sanitize_client_error_message(message) == (
            "litellm.ContextWindowExceededError: OpenAIException - "
            "This model's maximum context length is 8192 tokens.\n"
            "model group: feelfish/x"
        )

    def test_should_drop_echoed_request_messages(self):
        message = (
            "litellm.BadRequestError: AnthropicException - Failed to parse tool call arguments "
            "for tool 'write_file_content'.\n"
            "Received Messages=[{'role': 'user', 'content': "
            "'请写[第一章]，别用 ] 这种括号，引号是 \\'这样\\''}]"
        )

        assert sanitize_client_error_message(message) == (
            "litellm.BadRequestError: AnthropicException - Failed to parse tool call arguments "
            "for tool 'write_file_content'."
        )

    def test_should_drop_no_fallback_note_and_its_config_list(self):
        message = (
            "litellm.RateLimitError: RateLimitError: OpenAIException - Request rate limited"
            "No fallback model group found for original model_group=feelfish/mimo-v2.6-pro. "
            "Fallbacks=[{'feelfish/deepseek': ['feelfish/special/deepseek-flash']}]"
        )

        assert sanitize_client_error_message(message) == (
            "litellm.RateLimitError: OpenAIException - Request rate limited\n"
            "no fallback configured for model group: feelfish/mimo-v2.6-pro"
        )

    def test_should_label_nested_fallback_chain(self):
        message = (
            "litellm.ServiceUnavailableError: ServiceUnavailableError: OpenAIException - busy. "
            "Received Model Group=feelfish/a\n"
            "Available Model Group Fallbacks=['feelfish/b', 'feelfish/c']\n"
            "Error doing the fallback: litellm.ServiceUnavailableError: "
            "ServiceUnavailableError: OpenAIException - still busy. Received Model Group=feelfish/b\n"
            "Available Model Group Fallbacks=['feelfish/c']\n"
            "Error doing the fallback: litellm.BadRequestError: BadRequestError: OpenAIException - nope\n"
            "model=feelfish/c. content_policy_fallback=None. fallbacks=[{'a': ['b']}]."
        )

        assert sanitize_client_error_message(message) == (
            "litellm.ServiceUnavailableError: OpenAIException - busy.\n"
            "model group: feelfish/a\n"
            "fallback candidates: feelfish/b, feelfish/c\n"
            "fallback error: litellm.ServiceUnavailableError: OpenAIException - still busy.\n"
            "model group: feelfish/b\n"
            "fallback candidates: feelfish/c\n"
            "fallback error: litellm.BadRequestError: OpenAIException - nope"
        )

    def test_should_keep_actionable_messages_untouched(self):
        # 产品文案（含排版）一个字符都不该被改写：只有命中网关噪音才走归一化。
        product_message = "内容被安全策略拦截。\n\n请调整后重试。  \n"
        for message in (
            "Budget has been exceeded! Current cost: 2.5, Max budget: 1.0",
            "No deployments available for selected model, Try again in 5 seconds",
            "litellm.BadRequestError: OpenAIException - InvalidParameter: temperature",
            product_message,
        ):
            assert sanitize_client_error_message(message) == message

    def test_should_drop_doc_hint_glued_behind_router_tail(self):
        # Router 的真实拼接顺序：内容策略分支先把「配置 + 文档链接」拼上，外层再在
        # 同一行末尾追加 ``. Received Model Group=…``。文档链接必须照样删掉。
        message = (
            "litellm.BadRequestError: litellm.ContentPolicyViolationError: "
            "ContentPolicyViolationError: OpenAIException - blocked by safety policy (tid: 2)\n"
            "model=feelfish/x. content_policy_fallback=None. "
            "fallbacks=[{'feelfish/deepseek': ['feelfish/special/deepseek-flash']}].\n\n"
            "Set 'content_policy_fallback' - https://docs.litellm.ai/docs/routing#fallbacks. "
            "Received Model Group=feelfish/x\n"
            "Available Model Group Fallbacks=['feelfish/y']\n"
            "Error doing the fallback: litellm.BadRequestError: OpenAIException - still blocked"
        )

        sanitized = sanitize_client_error_message(message)

        assert "docs.litellm.ai" not in sanitized
        assert "fallbacks=[" not in sanitized
        assert sanitized == (
            "litellm.BadRequestError: litellm.ContentPolicyViolationError: OpenAIException - "
            "blocked by safety policy (tid: 2)\n"
            "model group: feelfish/x\n"
            "fallback candidates: feelfish/y\n"
            "fallback error: litellm.BadRequestError: OpenAIException - still blocked"
        )

    def test_should_keep_marker_like_text_inside_tool_arguments(self):
        # 模型参数里出现同名子串（用户让模型写网关配置、或把报错贴进对话）时，
        # 不能按标记处理，否则会把后面的真实原因一起吞掉。
        for message in (
            "litellm.BadRequestError: AnthropicException - Failed to parse tool call arguments "
            'Arguments: {"config": "Received Messages=[1,2"}, reason: InvalidParameter: temperature',
            "litellm.BadRequestError: AnthropicException - Failed to parse tool call arguments "
            'Arguments: {"config": "fallbacks=[1,2]"}, reason: InvalidParameter: temperature',
        ):
            assert sanitize_client_error_message(message) == message

    def test_should_cap_huge_request_echo(self):
        message = (
            "litellm.BadRequestError: OpenAIException - blocked\nReceived Messages=["
            + "x" * 500_000
            + "]"
        )

        sanitized = sanitize_client_error_message(message)

        assert "x" * 5000 not in sanitized
        assert len(sanitized) <= MAX_CLIENT_ERROR_MESSAGE_CHARS + len(
            " ... [truncated]"
        )

    def test_should_be_idempotent(self):
        once = sanitize_client_error_message(USER_REPORTED_MESSAGE)
        assert sanitize_client_error_message(once) == once

    def test_should_be_idempotent_for_truncated_messages(self):
        message = "x" * 1990 + " " * 20 + "y" * 400

        once = sanitize_client_error_message(message)
        twice = sanitize_client_error_message(once)

        assert once == twice
        assert once.endswith("[truncated]")

    def test_should_truncate_oversized_messages(self):
        message = "x" * (MAX_CLIENT_ERROR_MESSAGE_CHARS + 500)

        sanitized = sanitize_client_error_message(message)

        assert sanitized.startswith("x" * 100)
        assert sanitized.endswith("[truncated]")
        assert len(sanitized) <= MAX_CLIENT_ERROR_MESSAGE_CHARS + len(
            " ... [truncated]"
        )

    @pytest.mark.parametrize("value", [None, ""])
    def test_should_return_empty_string_for_missing_message(self, value):
        assert sanitize_client_error_message(value) == ""


class TestProxyExceptionPayload:
    """ProxyException.to_dict 是唯一发给调用方的出口。"""

    def test_should_sanitize_only_the_wire_payload(self):
        raw_message = USER_REPORTED_MESSAGE
        error = ProxyException(
            message=raw_message,
            type="AuthenticationError",
            param=None,
            code=401,
        )

        assert error.to_dict()["message"] == EXPECTED_SANITIZED_MESSAGE
        # 异常对象保留原文：SpendLogs / 失败日志 / 回调仍能拿到完整诊断。
        assert error.message == raw_message

    def test_should_keep_deployment_availability_phrase_for_status_mapping(self):
        error = ProxyException(
            message="No deployments available for selected model, Try again in 5 seconds",
            type="None",
            param="None",
            code=None,
        )

        assert error.code == "429"
        assert error.to_dict()["message"] == (
            "No deployments available for selected model, Try again in 5 seconds"
        )
