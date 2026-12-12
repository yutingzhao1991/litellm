"""Tests for litellm_core_utils.core_helpers module."""

from litellm.litellm_core_utils.core_helpers import reconstruct_model_name


def test_reconstruct_model_name_prefers_deployment_value():
    """Ensure deployment metadata wins when reconstructing the model name."""

    metadata = {"deployment": "vertex_ai/gemini-1.5-flash"}

    result = reconstruct_model_name(
        model_name="gemini-1.5-flash",
        custom_llm_provider="vertex_ai",
        metadata=metadata,
    )

    assert result == "vertex_ai/gemini-1.5-flash"


def test_reconstruct_model_name_adds_bedrock_prefix_when_missing():
    """Bedrock model names without prefixes should gain the provider prefix."""

    metadata = {}

    result = reconstruct_model_name(
        model_name="us.anthropic.claude-3-sonnet",
        custom_llm_provider="bedrock",
        metadata=metadata,
    )

    assert result == "bedrock/us.anthropic.claude-3-sonnet"


def test_reconstruct_model_name_returns_original_for_other_providers():
    """Non-Bedrock providers should not prepend anything."""

    metadata = {}

    result = reconstruct_model_name(
        model_name="claude-3-sonnet",
        custom_llm_provider="anthropic",
        metadata=metadata,
    )

    assert result == "claude-3-sonnet"


def test_map_finish_reason_maps_glm_safety_labels_to_content_filter():
    """Z.ai/GLM return "sensitive" / "risky" as finish_reason on safety refusals.

    Passing them through breaks ``Choices`` validation while rebuilding streaming
    usage, which used to surface to clients as a generic HTTP 500 on an already
    delivered stream.
    """

    from litellm.litellm_core_utils.core_helpers import map_finish_reason

    assert map_finish_reason("sensitive") == "content_filter"
    assert map_finish_reason("risky") == "content_filter"
    # standard values must be untouched
    assert map_finish_reason("stop") == "stop"
    assert map_finish_reason("content_filter") == "content_filter"


def test_build_complete_streaming_response_swallows_usage_rebuild_errors(monkeypatch):
    """A failing usage rebuild must not fail a stream that already delivered content."""

    import litellm
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    def _boom(**kwargs):
        raise ValueError("1 validation error for Choices")

    monkeypatch.setattr(litellm, "stream_chunk_builder", _boom)

    wrapper = object.__new__(CustomStreamWrapper)
    wrapper.chunks = [{"choices": []}]
    wrapper.messages = []
    wrapper.logging_obj = None

    assert wrapper._build_complete_streaming_response() is None


def test_build_complete_streaming_response_returns_built_response(monkeypatch):
    """The happy path keeps returning the rebuilt response."""

    import litellm
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    sentinel = object()
    monkeypatch.setattr(
        litellm, "stream_chunk_builder", lambda **kwargs: sentinel
    )

    wrapper = object.__new__(CustomStreamWrapper)
    wrapper.chunks = [{"choices": []}]
    wrapper.messages = []
    wrapper.logging_obj = None

    assert wrapper._build_complete_streaming_response() is sentinel


def test_finish_reason_handler_maps_provider_safety_label():
    """The final chunk must never carry a finish_reason outside the LiteLLM vocabulary."""

    from unittest.mock import MagicMock

    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model=None,
        logging_obj=MagicMock(),
        custom_llm_provider=None,
    )
    wrapper.received_finish_reason = "sensitive"

    chunk = wrapper.finish_reason_handler()

    assert chunk.choices[0].finish_reason == "content_filter"
