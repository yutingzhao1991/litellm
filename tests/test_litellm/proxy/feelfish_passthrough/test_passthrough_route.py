"""
Integration tests for the FeelFish pass-through route.

The route is exercised through a real FastAPI app (TestClient) with:

- ``user_api_key_auth`` and ``get_feelfish_deps`` overridden, so no proxy DB or
  global router is needed, and
- an ``httpx.MockTransport`` upstream that records exactly what was forwarded.
"""

import time
from typing import Any, Dict, Iterable, List, Optional

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy._types import ProxyException
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.feelfish_passthrough.route import (
    FeelfishDeps,
    get_feelfish_deps,
    router as feelfish_router,
)
from litellm.proxy.proxy_server import openai_exception_handler

UPSTREAM_API_BASE = "https://upstream.example.com/api/v3/tts/unidirectional"

CHARACTER_RULE = {
    "from": "response_body",
    "path": "usage.text_words",
    "aggregate": "last",
    "unit": "character",
    "unit_price": 0.0005,
    "required": True,
}


class _FakeKeyAuth:
    api_key = "sk-test"
    user_id = "user-1"
    # Hashed token = the `LiteLLM_VerificationToken.token` value (holds key off it).
    token = "sk-test"
    # Budget fields are optional on the real auth object; the pre-flight guard is
    # only active for deployments that declare `passthrough.preauthorize`.
    spend: Optional[float] = None
    max_budget: Optional[float] = None


class _RecordingSpendRecorder:
    """Callable spend recorder (same contract as ``record_feelfish_spend``)."""

    def __init__(self) -> None:
        self.records: List[Any] = []

    async def __call__(self, record: Any) -> None:
        self.records.append(record)


class _FakeRouter:
    def __init__(
        self, deployment: Optional[Dict[str, Any]], merged_model_info: Optional[dict] = None
    ) -> None:
        self._deployment = deployment
        self._merged = merged_model_info or {}

    async def async_get_available_deployment_for_pass_through(
        self, model: str, request_kwargs: Optional[dict] = None
    ) -> Dict[str, Any]:
        if self._deployment is None:
            raise ValueError(f"no deployment for {model}")
        return self._deployment

    def get_deployment_model_info(self, model_id: str, model_name: str) -> dict:
        return self._merged


def _deployment(
    billing: Optional[dict] = None,
    passthrough: Optional[dict] = None,
    merged_billing: Optional[dict] = None,
    **litellm_params_overrides: Any,
) -> Dict[str, Any]:
    litellm_params: Dict[str, Any] = {
        "model": "echo-upstream",
        "custom_llm_provider": "feelfish",
        "api_base": UPSTREAM_API_BASE,
        "api_key": "upstream-secret",
        "auth_style": "header:X-Api-Key",
        "extra_headers": {"X-Api-Resource-Id": "seed-tts-2.0"},
        "use_in_pass_through": True,
    }
    if passthrough is not None:
        litellm_params["passthrough"] = passthrough
    litellm_params.update(litellm_params_overrides)

    model_info: Dict[str, Any] = {"id": "deployment-id-1", "mode": "audio_speech"}
    pricing = billing if billing is not None else {"rules": [CHARACTER_RULE]}
    model_info["response_field_pricing"] = pricing

    return {
        "model_name": "doubao-tts",
        "litellm_params": litellm_params,
        "model_info": model_info,
        "merged_model_info": merged_billing,
    }


def _build_app(
    deployment: Optional[Dict[str, Any]],
    upstream_handler,
    key_auth: Any = None,
    hold_store: Any = None,
) -> tuple:
    recorder = _RecordingSpendRecorder()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream_handler))
    merged = (deployment or {}).get("merged_model_info") or {}
    deps = FeelfishDeps(
        llm_router=_FakeRouter(deployment, merged),
        spend_recorder=recorder,
        http_client=http_client,
        hold_store=hold_store,
    )
    app = FastAPI()
    # Mirror the production error contract for ProxyException.
    app.add_exception_handler(ProxyException, openai_exception_handler)
    app.include_router(feelfish_router)
    app.dependency_overrides[user_api_key_auth] = lambda: key_auth or _FakeKeyAuth()
    app.dependency_overrides[get_feelfish_deps] = lambda: deps
    return TestClient(app, raise_server_exceptions=False), recorder, http_client


def _build_app_custom_recorder(deployment, upstream_handler, hold_store, recorder):
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream_handler))
    merged = (deployment or {}).get("merged_model_info") or {}
    deps = FeelfishDeps(
        llm_router=_FakeRouter(deployment, merged),
        spend_recorder=recorder,
        http_client=http_client,
        hold_store=hold_store,
    )
    app = FastAPI()
    app.add_exception_handler(ProxyException, openai_exception_handler)
    app.include_router(feelfish_router)
    app.dependency_overrides[user_api_key_auth] = lambda: _FakeKeyAuth()
    app.dependency_overrides[get_feelfish_deps] = lambda: deps
    return TestClient(app, raise_server_exceptions=False)


def _wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


async def _async_chunks(chunks: Iterable[bytes]):
    for chunk in chunks:
        yield chunk


# --------------------------------------------------------------------------- #
# forwarding
# --------------------------------------------------------------------------- #


def test_json_request_is_forwarded_verbatim_and_billed():
    captured: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"code": 20000000, "usage": {"text_words": 14}})

    client, recorder, http_client = _build_app(_deployment(), upstream)
    try:
        response = client.post(
            "/feelfish/doubao-tts",
            json={"req_params": {"text": "hello"}, "model": "upstream-owned-model"},
            headers={"X-Client-Trace": "abc"},
        )

        assert response.status_code == 200
        assert response.json()["usage"]["text_words"] == 14
        # non-streaming responses expose the exact cost for the client
        assert response.headers["x-litellm-response-cost"] == "0.007"

        assert len(captured) == 1
        forwarded = captured[0]
        assert str(forwarded.url) == UPSTREAM_API_BASE
        assert forwarded.headers["X-Api-Key"] == "upstream-secret"
        assert forwarded.headers["X-Api-Resource-Id"] == "seed-tts-2.0"
        # the body (including its own `model` field) belongs to the upstream protocol
        assert forwarded.content == response.request.content.replace(
            b"", b""
        ) or b'"model":"upstream-owned-model"' in forwarded.content
        # client credentials / litellm identity never leak upstream
        assert "authorization" not in {k.lower() for k in forwarded.headers}
        assert not any(
            k.lower().startswith("x-litellm-") for k in forwarded.headers
        )
        assert "x-client-trace" not in {k.lower() for k in forwarded.headers}

        assert _wait_for(lambda: len(recorder.records) == 1)
        record = recorder.records[0]
        assert record.model == "doubao-tts"
        assert record.cost == pytest.approx(0.007)
        assert record.stream is False
        assert record.billing is not None
        assert record.billing.to_breakdown()["rules"][0]["value"] == 14
    finally:
        client.close()


def test_subpath_and_query_are_appended_to_api_base():
    captured: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"usage": {"text_words": 1}})

    client, _recorder, _http = _build_app(_deployment(), upstream)
    try:
        response = client.post("/feelfish/doubao-tts/extra/path?lang=zh")
        assert response.status_code == 200
        assert str(captured[0].url) == f"{UPSTREAM_API_BASE}/extra/path?lang=zh"
    finally:
        client.close()


def test_forward_headers_allow_list():
    captured: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"usage": {"text_words": 1}})

    deployment = _deployment(passthrough={"forward_headers": ["X-Trace-Id"]})
    client, _recorder, _http = _build_app(deployment, upstream)
    try:
        client.post(
            "/feelfish/doubao-tts",
            json={},
            headers={"X-Trace-Id": "t-1", "X-Other": "nope"},
        )
        assert captured[0].headers["X-Trace-Id"] == "t-1"
        assert "x-other" not in {k.lower() for k in captured[0].headers}
    finally:
        client.close()


def test_strip_body_fields_removes_configured_keys():
    captured: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"usage": {"text_words": 1}})

    deployment = _deployment(passthrough={"strip_body_fields": ["model"]})
    client, _recorder, _http = _build_app(deployment, upstream)
    try:
        client.post("/feelfish/doubao-tts", json={"model": "upstream-x", "text": "a"})
        assert b"upstream-x" not in captured[0].content
        assert b'"text":"a"' in captured[0].content
    finally:
        client.close()


def test_multipart_request_is_replayed():
    captured: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"usage": {"text_words": 2}})

    client, _recorder, _http = _build_app(_deployment(), upstream)
    try:
        response = client.post(
            "/feelfish/doubao-tts",
            files={"file": ("a.wav", b"RIFFxxxx", "audio/wav")},
            data={"language": "zh"},
        )
        assert response.status_code == 200
        body = captured[0].content
        assert b'name="language"' in body and b"zh" in body
        assert b'name="file"' in body and b"RIFFxxxx" in body
        assert captured[0].headers["content-type"].startswith("multipart/form-data")
    finally:
        client.close()


def test_raw_binary_request_is_forwarded():
    captured: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"usage": {"text_words": 3}})

    client, _recorder, _http = _build_app(_deployment(), upstream)
    try:
        response = client.post(
            "/feelfish/doubao-tts",
            content=b"\x00\x01\x02binary",
            headers={"Content-Type": "application/octet-stream"},
        )
        assert response.status_code == 200
        assert captured[0].content == b"\x00\x01\x02binary"
        assert captured[0].headers["content-type"] == "application/octet-stream"
    finally:
        client.close()


# --------------------------------------------------------------------------- #
# billing
# --------------------------------------------------------------------------- #


def test_streaming_response_is_billed_after_the_stream_ends():
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_async_chunks(
                [
                    b'{"code":0,"data":"aa"}\n',
                    b'{"code":0,"data":"bb"}\n',
                    b'{"code":20000000,"usage":{"text_words":14}}\n',
                ]
            ),
            headers={"content-type": "application/x-ndjson"},
        )

    client, recorder, _http = _build_app(_deployment(), upstream)
    try:
        response = client.post("/feelfish/doubao-tts", json={"req_params": {"text": "hi"}})
        assert response.status_code == 200
        assert '"code":20000000' in response.text
        # chunked responses cannot carry the cost header
        assert "x-litellm-response-cost" not in response.headers

        assert _wait_for(lambda: len(recorder.records) == 1)
        record = recorder.records[0]
        assert record.stream is True
        assert record.cost == pytest.approx(0.007)
        assert record.extra_breakdown["buffer_skipped"] is False
    finally:
        client.close()


def test_binary_stream_is_not_buffered_for_billing():
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_async_chunks([b"\xff\xfbaudio", b"\xff\xfbmore"]),
            headers={"content-type": "audio/mpeg", "x-audio-seconds": "2"},
        )

    billing = {
        "rules": [
            {
                "from": "response_headers",
                "path": "x-audio-seconds",
                "unit_price": 0.01,
                "required": True,
            }
        ]
    }
    client, recorder, _http = _build_app(_deployment(billing=billing), upstream)
    try:
        response = client.post("/feelfish/doubao-tts", json={"stream": True})
        assert response.status_code == 200
        assert _wait_for(lambda: len(recorder.records) == 1)
        record = recorder.records[0]
        assert record.cost == pytest.approx(0.02)
        assert record.extra_breakdown["buffer_skipped"] is True
    finally:
        client.close()


def test_missing_required_field_uses_fallback_rule():
    billing = {
        "rules": [CHARACTER_RULE],
        "fallback": [
            {
                "from": "request_body",
                "path": "text",
                "transform": "characters_no_space",
                "unit_price": 0.0005,
            }
        ],
        "on_missing": "fallback",
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    client, recorder, _http = _build_app(_deployment(billing=billing), upstream)
    try:
        response = client.post("/feelfish/doubao-tts", json={"text": "你好 世界"})
        assert response.status_code == 200
        assert response.headers["x-litellm-response-cost"] == "0.002"
        assert recorder.records[0].billing.fallback_used is True
        assert recorder.records[0].billing.missing_required == ["usage.text_words"]
    finally:
        client.close()


def test_upstream_error_is_passed_through_without_charge():
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limited"})

    client, recorder, _http = _build_app(_deployment(), upstream)
    try:
        response = client.post("/feelfish/doubao-tts", json={})
        assert response.status_code == 429
        assert response.json() == {"error": "rate limited"}
        assert recorder.records == []
    finally:
        client.close()


def test_bill_on_error_charges_the_request_fee():
    billing = {
        "rules": [CHARACTER_RULE],
        "cost_per_request": 0.03,
        "bill_on_error": True,
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    client, recorder, _http = _build_app(_deployment(billing=billing), upstream)
    try:
        response = client.post("/feelfish/doubao-tts", json={})
        assert response.status_code == 500
        assert _wait_for(lambda: len(recorder.records) == 1)
        assert recorder.records[0].cost == pytest.approx(0.03)
    finally:
        client.close()


def test_breakdown_header_is_opt_in():
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"usage": {"text_words": 14}})

    billing = {"rules": [CHARACTER_RULE], "expose_breakdown": True}
    client, _recorder, _http = _build_app(_deployment(billing=billing), upstream)
    try:
        response = client.post("/feelfish/doubao-tts", json={})
        assert response.headers["x-litellm-response-cost"] == "0.007"
        assert "x-litellm-cost-breakdown" in response.headers
    finally:
        client.close()


# --------------------------------------------------------------------------- #
# guards
# --------------------------------------------------------------------------- #


def test_path_traversal_is_rejected_without_calling_upstream():
    calls: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={})

    client, recorder, _http = _build_app(_deployment(), upstream)
    try:
        response = client.post("/feelfish/doubao-tts/../../evil")
        assert response.status_code in (400, 404)
        assert calls == []
        assert recorder.records == []
    finally:
        client.close()


def test_unknown_model_is_rejected():
    def upstream(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("upstream must not be called")

    client, recorder, _http = _build_app(None, upstream)
    try:
        response = client.post("/feelfish/unknown-model", json={})
        assert response.status_code == 400
        assert "not available for pass-through" in response.json()["error"]["message"]
        assert recorder.records == []
    finally:
        client.close()


def test_model_without_pricing_config_is_rejected_fail_closed():
    def upstream(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("upstream must not be called")

    deployment = _deployment()
    deployment["model_info"].pop("response_field_pricing")
    deployment["litellm_params"].pop("response_field_pricing", None)

    client, _recorder, _http = _build_app(deployment, upstream)
    try:
        response = client.post("/feelfish/doubao-tts", json={})
        assert response.status_code == 500
        assert response.json()["error"]["type"] == "feelfish_config_error"
    finally:
        client.close()


def test_bearer_and_query_auth_styles():
    captured: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"usage": {"text_words": 1}})

    client, _recorder, _http = _build_app(_deployment(auth_style="bearer"), upstream)
    try:
        client.post("/feelfish/doubao-tts", json={})
        assert captured[0].headers["authorization"] == "Bearer upstream-secret"
    finally:
        client.close()

    client, _recorder, _http = _build_app(
        _deployment(auth_style="query:access_token"), upstream
    )
    try:
        client.post("/feelfish/doubao-tts", json={})
        assert "access_token=upstream-secret" in str(captured[1].url)
    finally:
        client.close()


# --------------------------------------------------------------------------- #
# pre-flight credit guard
# --------------------------------------------------------------------------- #


def _preauthorized_deployment(**overrides: Any) -> Dict[str, Any]:
    preauthorize: Dict[str, Any] = {
        "max_cost": 2.4,
        "rules": [{"path": "duration", "unit": "second", "unit_price": 0.1}],
    }
    preauthorize.update(overrides)
    return _deployment(passthrough={"preauthorize": preauthorize})


def test_preauthorize_rejects_insufficient_credits_without_calling_upstream():
    def upstream(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("upstream must not be called")

    auth = _FakeKeyAuth()
    auth.spend = 0.19
    auth.max_budget = 0.2

    client, recorder, _http = _build_app(
        _preauthorized_deployment(), upstream, key_auth=auth
    )
    try:
        response = client.post("/feelfish/doubao-tts", json={"duration": 5})
        assert response.status_code == 402
        error = response.json()["error"]
        assert error["type"] == "insufficient_credits"
        # No USD amounts in a user-facing message (the client renders credits).
        assert "USD" not in error["message"]
        assert "Insufficient credits" in error["message"]
        # Nothing was charged and nothing reached the paid upstream.
        assert recorder.records == []
    finally:
        client.close()


def test_preauthorize_allows_affordable_request():
    captured: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"usage": {"text_words": 1}})

    auth = _FakeKeyAuth()
    auth.spend = 0.0
    auth.max_budget = 1.0

    client, _recorder, _http = _build_app(
        _preauthorized_deployment(), upstream, key_auth=auth
    )
    try:
        response = client.post("/feelfish/doubao-tts", json={"duration": 5})
        assert response.status_code == 200
        assert len(captured) == 1
    finally:
        client.close()


def test_preauthorize_never_blocks_task_polling():
    captured: List[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"usage": {"text_words": 1}})

    auth = _FakeKeyAuth()
    auth.spend = 99.0
    auth.max_budget = 1.0

    client, _recorder, _http = _build_app(
        _preauthorized_deployment(), upstream, key_auth=auth
    )
    try:
        # A GET poll reports an already-generated (and already paid) task.
        response = client.get("/feelfish/doubao-tts/tasks/task-1")
        assert response.status_code == 200
        assert len(captured) == 1
    finally:
        client.close()


def _hold_deployment(**hold_overrides: Any) -> Dict[str, Any]:
    hold: Dict[str, Any] = {
        "ttl_seconds": 600,
        "settle_grace_seconds": 0,
        "submit_task_id_path": "id",
        # The route only trusts a 404 from the declared status endpoint.
        "status_subpath_template": "/tasks/{task_id}",
    }
    hold.update(hold_overrides)
    return _deployment(
        passthrough={
            "preauthorize": {
                "max_cost": 2.4,
                "rules": [{"path": "duration", "unit": "second", "unit_price": 0.1}],
                "hold": hold,
            }
        }
    )


def test_concurrent_submits_are_blocked_by_the_hold():
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-1"})
        return httpx.Response(200, json={"usage": {"text_words": 100}})

    client, _recorder, _http = _build_app(
        _hold_deployment(), upstream, hold_store=store
    )
    try:
        first = client.post("/feelfish/doubao-tts", json={"duration": 6})
        assert first.status_code == 200
        # 0.6 reserved against a 1.0 budget → the second submit cannot pass even
        # though `spend` has not moved at all yet.
        second = client.post("/feelfish/doubao-tts", json={"duration": 6})
        assert second.status_code == 402
        assert second.json()["error"]["type"] == "insufficient_credits"

        # The terminal poll settles the hold; room is available again.
        poll = client.get("/feelfish/doubao-tts/tasks/cgt-1")
        assert poll.status_code == 200
        third = client.post("/feelfish/doubao-tts", json={"duration": 6})
        assert third.status_code == 200
    finally:
        client.close()


def test_unavailable_hold_store_fails_closed():
    class _BrokenStore:
        async def reserve(self, **_kwargs: Any) -> Any:
            raise RuntimeError("db down")

    def upstream(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("upstream must not be called")

    client, _recorder, _http = _build_app(
        _hold_deployment(), upstream, hold_store=_BrokenStore()
    )
    try:
        response = client.post("/feelfish/doubao-tts", json={"duration": 6})
        assert response.status_code == 503
        assert response.json()["error"]["type"] == "precharge_unavailable"
    finally:
        client.close()


def test_terminal_poll_status_releases_the_hold():
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-gone"})
        return httpx.Response(404, json={"error": {"message": "task not found"}})

    client, _recorder, _http = _build_app(
        _hold_deployment(), upstream, hold_store=store
    )
    try:
        assert client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        assert client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 402
        # The upstream says the task is gone: it will never report, so the hold
        # must not sit until the TTL.
        assert client.get("/feelfish/doubao-tts/tasks/cgt-gone").status_code == 404
        assert client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
    finally:
        client.close()


def _success_hold_deployment() -> Dict[str, Any]:
    return _hold_deployment(
        success_status_path="status",
        success_status_values=["SUCCEEDED"],
        failure_status_path="status",
        failure_status_values=["FAILED"],
    )


def test_duplicate_terminal_poll_is_charged_once():
    """A retried terminal poll must not bill the same task twice."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-2"})
        return httpx.Response(
            200, json={"status": "SUCCEEDED", "usage": {"text_words": 100}}
        )

    client, recorder, _http = _build_app(
        _success_hold_deployment(), upstream, hold_store=store
    )
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        )
        assert client.get("/feelfish/doubao-tts/tasks/cgt-2").status_code == 200
        # Same terminal state delivered twice (client retry / gateway replay).
        assert client.get("/feelfish/doubao-tts/tasks/cgt-2").status_code == 200

        charged = [record for record in recorder.records if record.cost > 0]
        assert len(charged) == 1
        assert charged[0].cost == pytest.approx(0.05)
        assert charged[0].task_id == "cgt-2"
        assert "tasks/cgt-2" in charged[0].status_subpath
        hold = store.holds()[0]
        assert hold.status == "settled"
        assert hold.charged_usd == pytest.approx(0.05)
    finally:
        client.close()


def test_success_without_usage_charges_the_preauthorized_estimate():
    """A finished task whose response has no usage must not become free."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-3"})
        return httpx.Response(200, json={"status": "SUCCEEDED"})

    client, recorder, _http = _build_app(
        _success_hold_deployment(), upstream, hold_store=store
    )
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        )
        assert client.get("/feelfish/doubao-tts/tasks/cgt-3").status_code == 200

        charged = [record for record in recorder.records if record.cost > 0]
        assert len(charged) == 1
        # duration 6 × 0.1 = the pre-authorized amount the user consented to.
        assert charged[0].cost == pytest.approx(0.6)
        assert store.holds()[0].charged_usd == pytest.approx(0.6)
    finally:
        client.close()


def test_rejected_submit_releases_the_hold():
    """An upstream 4xx means no task exists: the reservation must go back now."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "invalid prompt"}})

    client, _recorder, _http = _build_app(
        _hold_deployment(), upstream, hold_store=store
    )
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 400
        )
        hold = store.holds()[0]
        assert hold.status == "released"
        # Balance is usable again right away (the TTL is not the fallback plan).
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 400
        )
    finally:
        client.close()


def test_a_404_from_a_non_status_path_does_not_release_the_hold():
    """A crafted/probing 404 must not be able to cancel a real reservation."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)
    deployment = _hold_deployment()

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-real"})
        return httpx.Response(404, json={"error": {"message": "not found"}})

    client, _recorder, _http = _build_app(deployment, upstream, hold_store=store)
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        )
        # Matches the poll regex, but it is not the declared status endpoint
        # (`/tasks/{task_id}`): a 404 from here says nothing about the task.
        assert (
            client.get("/feelfish/doubao-tts/probe/tasks/cgt-real").status_code == 404
        )
        assert store.holds()[0].status == "active"
    finally:
        client.close()


def test_a_terminal_poll_after_release_is_still_charged():
    """Releasing on a 404 must not become a way to get a finished task for free."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)
    calls = {"n": 0}

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-late"})
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(404, json={"error": {"message": "not ready"}})
        return httpx.Response(
            200, json={"status": "SUCCEEDED", "usage": {"text_words": 100}}
        )

    client, recorder, _http = _build_app(
        _success_hold_deployment(), upstream, hold_store=store
    )
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        )
        assert client.get("/feelfish/doubao-tts/tasks/cgt-late").status_code == 404
        assert store.holds()[0].status == "released"
        assert client.get("/feelfish/doubao-tts/tasks/cgt-late").status_code == 200

        charged = [record for record in recorder.records if record.cost > 0]
        assert len(charged) == 1
        assert charged[0].cost == pytest.approx(0.05)
        assert store.holds()[0].status == "settled"
    finally:
        client.close()


def test_a_late_terminal_poll_after_the_ttl_is_still_charged():
    """The TTL bounds the reservation, not whether a finished task is billable."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-slow"})
        return httpx.Response(
            200, json={"status": "SUCCEEDED", "usage": {"text_words": 100}}
        )

    client, recorder, _http = _build_app(
        _success_hold_deployment(), upstream, hold_store=store
    )
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        )
        hold_id = store.holds()[0].id
        store.age_hold(hold_id, 10_000)  # past the 600 s TTL
        import asyncio

        assert asyncio.run(store.expire_overdue()) >= 1
        assert store.holds()[0].status == "expired"

        assert client.get("/feelfish/doubao-tts/tasks/cgt-slow").status_code == 200

        charged = [record for record in recorder.records if record.cost > 0]
        assert len(charged) == 1
        assert store.holds()[0].status == "settled"
    finally:
        client.close()


def test_a_billable_submit_is_charged_once_not_per_poll():
    """`cost_per_request` deployments bill the submit; polls must not bill again."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)
    # No usage in the submit response: the fallback chain prices it at
    # `cost_per_request`, so the submit itself becomes billable.
    deployment = _deployment(
        billing={"rules": [CHARACTER_RULE], "cost_per_request": 0.2},
        passthrough={
            "preauthorize": {
                "max_cost": 2.4,
                "rules": [{"path": "duration", "unit": "second", "unit_price": 0.1}],
                "hold": {
                    "ttl_seconds": 600,
                    "settle_grace_seconds": 0,
                    "submit_task_id_path": "id",
                    "status_subpath_template": "/tasks/{task_id}",
                },
            }
        },
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-flat"})
        return httpx.Response(
            200, json={"status": "SUCCEEDED", "usage": {"text_words": 100}}
        )

    client, recorder, _http = _build_app(deployment, upstream, hold_store=store)
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        )
        # The task id must be attached even though the submit itself was billable.
        assert store.holds()[0].task_id == "cgt-flat"
        assert client.get("/feelfish/doubao-tts/tasks/cgt-flat").status_code == 200
        assert client.get("/feelfish/doubao-tts/tasks/cgt-flat").status_code == 200

        charged = [record for record in recorder.records if record.cost > 0]
        assert len(charged) == 1
        assert charged[0].cost == pytest.approx(0.2)
        assert store.holds()[0].status == "settled"
    finally:
        client.close()


def test_a_billable_failed_task_is_not_both_charged_and_released():
    """A response that carries usage *and* a failure marker must stay consistent."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-odd"})
        # Upstream reports failure but still accounts some usage.
        return httpx.Response(
            200, json={"status": "FAILED", "usage": {"text_words": 100}}
        )

    client, recorder, _http = _build_app(
        _success_hold_deployment(), upstream, hold_store=store
    )
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        )
        assert client.get("/feelfish/doubao-tts/tasks/cgt-odd").status_code == 200
        assert client.get("/feelfish/doubao-tts/tasks/cgt-odd").status_code == 200

        charged = [record for record in recorder.records if record.cost > 0]
        # Charged once, and the ledger agrees: "released but charged" would let the
        # replayed poll claim the row again.
        assert len(charged) == 1
        hold = store.holds()[0]
        assert hold.status == "settled"
        assert hold.charged_usd == pytest.approx(0.05)
    finally:
        client.close()


def test_expiry_does_not_touch_a_hold_mid_settlement():
    """A settling row belongs to its claimant; only a stale one becomes uncertain."""
    import asyncio

    from litellm.proxy.feelfish_passthrough.precharge import (
        HoldConfig,
        InMemoryHoldStore,
    )

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)
    decision = asyncio.run(
        store.reserve(
            token="sk-test",
            model="video",
            amount_usd=0.5,
            config=HoldConfig(ttl_seconds=600),
        )
    )
    asyncio.run(store.claim(hold_id=decision.hold_id))
    # Still within its TTL: an in-flight charge must not be expired under it.
    assert asyncio.run(store.expire_overdue()) == 0
    assert store.holds()[0].status == "settling"

    # Past its TTL the outcome was never confirmed: `uncertain`, never retried.
    store.age_hold(decision.hold_id, 10_000)
    assert asyncio.run(store.expire_overdue()) == 1
    assert store.holds()[0].status == "uncertain"


def test_unrecorded_charge_does_not_mark_the_hold_settled():
    """A failed spend write must not leave the ledger claiming a charge."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)

    class _BrokenRecorder:
        def __init__(self) -> None:
            self.calls = 0

        async def __call__(self, record: Any) -> None:
            self.calls += 1
            raise RuntimeError("spend table unavailable")

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-broken"})
        return httpx.Response(
            200, json={"status": "SUCCEEDED", "usage": {"text_words": 100}}
        )

    recorder = _BrokenRecorder()
    client = _build_app_custom_recorder(
        _success_hold_deployment(), upstream, store, recorder
    )
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        )
        assert client.get("/feelfish/doubao-tts/tasks/cgt-broken").status_code == 200

        hold = store.holds()[0]
        assert hold.status == "settling"
        assert hold.charged_usd is None
    finally:
        client.close()


def test_a_billable_rejected_submit_is_not_released_after_being_charged():
    """`bill_on_error` + `cost_per_request`: charge and release cannot both happen."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)
    deployment = _deployment(
        billing={"rules": [CHARACTER_RULE], "cost_per_request": 0.03, "bill_on_error": True},
        passthrough={
            "preauthorize": {
                "max_cost": 2.4,
                "rules": [{"path": "duration", "unit": "second", "unit_price": 0.1}],
                "hold": {
                    "ttl_seconds": 600,
                    "settle_grace_seconds": 0,
                    "submit_task_id_path": "id",
                    "status_subpath_template": "/tasks/{task_id}",
                },
            }
        },
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "rejected"}})

    client, recorder, _http = _build_app(deployment, upstream, hold_store=store)
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 400
        )
        charged = [record for record in recorder.records if record.cost > 0]
        assert len(charged) == 1
        hold = store.holds()[0]
        # Charged and released together would be a ledger that lies.
        assert hold.status == "settled"
        assert hold.charged_usd == pytest.approx(0.03)
    finally:
        client.close()


def test_a_recorded_poll_path_cannot_be_used_to_release_the_hold():
    """Parking a bogus path (200) and then 404-ing it must not cancel the hold."""
    from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore

    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)
    calls = {"n": 0}

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-parked"})
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json={"status": "RUNNING"})
        return httpx.Response(404, json={"error": {"message": "not found"}})

    client, _recorder, _http = _build_app(
        _success_hold_deployment(), upstream, hold_store=store
    )
    try:
        assert (
            client.post("/feelfish/doubao-tts", json={"duration": 6}).status_code == 200
        )
        # Records `/probe/tasks/cgt-parked` as the last polled subpath.
        assert (
            client.get("/feelfish/doubao-tts/probe/tasks/cgt-parked").status_code == 200
        )
        assert (
            client.get("/feelfish/doubao-tts/probe/tasks/cgt-parked").status_code == 404
        )
        hold = store.holds()[0]
        assert hold.status == "active"
        # The bogus path is recorded for diagnostics only; it is never trusted.
        assert hold.status_subpath == "probe/tasks/cgt-parked"
    finally:
        client.close()
