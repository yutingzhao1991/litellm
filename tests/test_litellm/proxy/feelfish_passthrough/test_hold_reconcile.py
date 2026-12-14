"""Server-side hold reconciliation: charge finished tasks whose client vanished."""

from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import pytest

from litellm.proxy.feelfish_passthrough.precharge import InMemoryHoldStore
from litellm.proxy.feelfish_passthrough.reconcile import HoldReconciler

UPSTREAM_API_BASE = "https://upstream.test"
HOLD = {
    "ttl_seconds": 600,
    "settle_grace_seconds": 0,
    "submit_task_id_path": "output.task_id",
    "poll_task_id_regex": "/tasks/(?P<task_id>[^/?#]+)",
    "failure_status_path": "output.task_status",
    "failure_status_values": ["FAILED", "CANCELED"],
    "success_status_path": "output.task_status",
    "success_status_values": ["SUCCEEDED"],
    "status_subpath_template": "/api/v1/tasks/{task_id}",
}
BILLING = {
    "rules": [
        {
            "from": "response_body",
            "path": "usage.duration",
            "unit": "second",
            "unit_price": 0.1,
            "required": True,
        }
    ],
    "on_missing": "fallback",
}


class _RecordingSpendRecorder:
    def __init__(self) -> None:
        self.records: List[Any] = []

    async def __call__(self, record: Any) -> None:
        self.records.append(record)


class _FakeRouter:
    def __init__(self, deployment: Dict[str, Any]) -> None:
        self._deployment = deployment

    async def async_get_available_deployment_for_pass_through(
        self, model: str, request_kwargs: Optional[dict] = None
    ) -> Dict[str, Any]:
        return self._deployment

    def get_deployment_model_info(self, model_id: str, model_name: str) -> dict:
        return {}


def _deployment(hold: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "model_name": "wan3.0-video",
        "litellm_params": {
            "model": "wan3.0-video",
            "custom_llm_provider": "feelfish",
            "api_base": UPSTREAM_API_BASE,
            "api_key": "upstream-secret",
            "auth_style": "bearer",
            "passthrough": {
                "preauthorize": {
                    "max_cost": 2.0,
                    "rules": [
                        {"path": "duration", "unit": "second", "unit_price": 0.1}
                    ],
                    "hold": hold if hold is not None else HOLD,
                }
            },
        },
        "model_info": {"id": "deployment-1", "response_field_pricing": BILLING},
    }


def _store() -> InMemoryHoldStore:
    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=1.0, spend=0.0)
    return store


async def _reserve(store: InMemoryHoldStore, *, task_id: str = "t-1") -> str:
    decision = await store.reserve(
        token="sk-test", model="wan3.0-video", amount_usd=0.5, config=_hold_config()
    )
    assert decision.allowed and decision.hold_id
    await store.attach_task(hold_id=decision.hold_id, task_id=task_id)
    # Older than `reconcile_after_seconds`: the client is presumed gone.
    store.age_hold(decision.hold_id, 300)
    return decision.hold_id


def _hold_config():
    from litellm.proxy.feelfish_passthrough.config import resolve_passthrough_config

    passthrough = resolve_passthrough_config(_deployment())
    return passthrough.preauthorize.hold.to_hold_config()


async def _key_loader(token: str) -> Any:
    return SimpleNamespace(api_key=token, token=token, key_alias="key-1", user_id="u-1")


def _reconciler(store, handler, recorder) -> HoldReconciler:
    return HoldReconciler(
        store=store,
        llm_router=_FakeRouter(_deployment()),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        recorder=recorder,
        key_loader=_key_loader,
    )


@pytest.mark.asyncio
async def test_finished_task_is_charged_and_settled():
    store = _store()
    hold_id = await _reserve(store)
    seen: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        assert request.headers["authorization"] == "Bearer upstream-secret"
        return httpx.Response(
            200,
            json={"output": {"task_status": "SUCCEEDED"}, "usage": {"duration": 5}},
        )

    recorder = _RecordingSpendRecorder()
    summary = await _reconciler(store, handler, recorder).run_once()

    assert seen == [f"{UPSTREAM_API_BASE}/api/v1/tasks/t-1"]
    assert summary.charged == 1
    assert len(recorder.records) == 1
    assert recorder.records[0].cost == pytest.approx(0.5)
    assert recorder.records[0].task_id == "t-1"
    assert recorder.records[0].extra_breakdown == {"reconciled": True}
    hold = store.holds()[0]
    assert hold.id == hold_id
    assert hold.status == "settled"
    assert hold.charged_usd == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_finished_without_usage_charges_the_preauthorized_estimate():
    store = _store()
    await _reserve(store)

    def handler(request: httpx.Request) -> httpx.Response:
        # Success marker, but the provider omitted `usage`: pricing cannot resolve.
        return httpx.Response(
            200, json={"output": {"task_status": "SUCCEEDED"}}
        )

    recorder = _RecordingSpendRecorder()
    summary = await _reconciler(store, handler, recorder).run_once()

    assert summary.charged == 1
    assert recorder.records[0].cost == pytest.approx(0.5)
    assert store.holds()[0].charged_usd == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_failed_task_is_released_without_a_charge():
    store = _store()
    await _reserve(store)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"output": {"task_status": "FAILED", "message": "boom"}}
        )

    recorder = _RecordingSpendRecorder()
    summary = await _reconciler(store, handler, recorder).run_once()

    assert summary.released == 1
    assert recorder.records == []
    assert store.holds()[0].status == "released"


@pytest.mark.asyncio
async def test_unknown_task_is_released_without_a_charge():
    store = _store()
    await _reserve(store)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"code": "NotFound"})

    recorder = _RecordingSpendRecorder()
    summary = await _reconciler(store, handler, recorder).run_once()

    assert summary.released == 1
    assert recorder.records == []
    assert store.holds()[0].status == "released"


@pytest.mark.asyncio
async def test_running_task_is_left_for_the_next_pass():
    store = _store()
    await _reserve(store)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"output": {"task_status": "RUNNING"}}
        )

    recorder = _RecordingSpendRecorder()
    summary = await _reconciler(store, handler, recorder).run_once()

    assert summary.pending == 1
    assert recorder.records == []
    assert store.holds()[0].status == "active"
    assert store.holds()[0].check_count == 1


@pytest.mark.asyncio
async def test_a_claimed_hold_is_not_charged_twice():
    store = _store()
    hold_id = await _reserve(store)
    # The client's terminal poll already claimed (and charged) this task.
    assert await store.claim(hold_id=hold_id) is True

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("a claimed hold must not be checked again")

    recorder = _RecordingSpendRecorder()
    summary = await _reconciler(store, handler, recorder).run_once()

    assert summary.checked == 0
    assert recorder.records == []


@pytest.mark.asyncio
async def test_client_polling_activity_keeps_the_reconciler_away():
    store = _store()
    hold_id = await _reserve(store)
    await store.note_poll(token="sk-test", task_id="t-1")

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("a client that is still polling must not be raced")

    recorder = _RecordingSpendRecorder()
    reconciler = HoldReconciler(
        store=store,
        llm_router=_FakeRouter(_deployment()),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        recorder=recorder,
        key_loader=_key_loader,
    )
    summary = await reconciler.run_once()

    assert summary.checked == 0


@pytest.mark.asyncio
async def test_missing_poll_subpath_falls_back_to_the_declared_template():
    store = _store()
    decision = await store.reserve(
        token="sk-test", model="wan3.0-video", amount_usd=0.5, config=_hold_config()
    )
    # The client died before its first poll: only the submit task id is known.
    await store.attach_task(hold_id=decision.hold_id, task_id="t-9")
    store.age_hold(decision.hold_id, 300)
    assert store.holds()[0].status_subpath is None

    seen: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            200,
            json={"output": {"task_status": "SUCCEEDED"}, "usage": {"duration": 4}},
        )

    recorder = _RecordingSpendRecorder()
    await _reconciler(store, handler, recorder).run_once()

    assert seen == [f"{UPSTREAM_API_BASE}/api/v1/tasks/t-9"]
    assert recorder.records[0].cost == pytest.approx(0.4)


def _hold(**overrides: Any) -> Dict[str, Any]:
    hold = dict(HOLD)
    hold.update(overrides)
    return hold


def _hold_config_from(hold: Dict[str, Any]):
    from litellm.proxy.feelfish_passthrough.config import resolve_passthrough_config

    deployment = _deployment(hold=hold)
    passthrough = resolve_passthrough_config(deployment)
    return passthrough.preauthorize.hold.to_hold_config()


def test_status_subpath_template_requires_a_task_placeholder():
    with pytest.raises(Exception):
        _hold_config_from(_hold(status_subpath_template="/api/v1/tasks"))
    with pytest.raises(Exception):
        _hold_config_from(_hold(status_subpath_template="api/v1/tasks/{task_id}"))


def test_status_subpath_template_renders_the_task_id():
    config = _hold_config_from(_hold(status_subpath_template="/v1/tasks/{task_id}"))
    assert config.render_status_subpath(task_id="abc") == "/v1/tasks/abc"


def test_status_subpath_template_is_required_for_holds():
    """A hold that cannot be looked up later is the free-generation hole."""
    without_template = _hold()
    without_template.pop("status_subpath_template")
    with pytest.raises(Exception):
        _hold_config_from(without_template)


def test_success_marker_needs_values_and_a_path():
    path_only = _hold(success_status_path="output.task_status")
    path_only.pop("success_status_values")
    with pytest.raises(Exception):
        _hold_config_from(path_only)

    values_only = _hold(success_status_values=["SUCCEEDED"])
    values_only.pop("success_status_path")
    with pytest.raises(Exception):
        _hold_config_from(values_only)


@pytest.mark.asyncio
async def test_reconcile_delay_comes_from_the_hold_not_a_global_constant():
    """Each hold carries the silence threshold its model declared."""

    def _never(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("a hold that is not stale enough must not be checked")

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"output": {"task_status": "SUCCEEDED"}, "usage": {"duration": 5}},
        )

    store = _store()
    patient = await store.reserve(
        token="sk-test",
        model="wan3.0-video",
        amount_usd=0.5,
        config=_hold_config_from(_hold(reconcile_after_seconds=300)),
    )
    await store.attach_task(hold_id=patient.hold_id, task_id="t-slow")
    store.age_hold(patient.hold_id, 100)

    reconciler = HoldReconciler(
        store=store,
        llm_router=_FakeRouter(_deployment(hold=_hold(reconcile_after_seconds=300))),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_never)),
        recorder=_RecordingSpendRecorder(),
        key_loader=_key_loader,
    )
    # 300 s declared, only 100 s of silence: not a candidate yet.
    summary = await reconciler.run_once()
    assert summary.checked == 0

    # A second task on an impatient model (5 s) is picked up right away.
    impatient = await store.reserve(
        token="sk-test",
        model="wan3.0-video",
        amount_usd=0.5,
        config=_hold_config_from(_hold(reconcile_after_seconds=5)),
    )
    await store.attach_task(hold_id=impatient.hold_id, task_id="t-fast")
    store.age_hold(impatient.hold_id, 10)

    recorder = _RecordingSpendRecorder()
    quick = HoldReconciler(
        store=store,
        llm_router=_FakeRouter(_deployment(hold=_hold(reconcile_after_seconds=5))),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
        recorder=recorder,
        key_loader=_key_loader,
    )
    summary = await quick.run_once()

    assert summary.checked == 1
    assert summary.charged == 1
    assert recorder.records[0].task_id == "t-fast"


@pytest.mark.asyncio
async def test_key_lookup_failure_hands_the_hold_back():
    """A failure *before* the spend is handed over is safe to retry."""
    store = _store()
    hold_id = await _reserve(store)

    async def broken_key_loader(token: str) -> Any:
        raise RuntimeError("key row missing")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"output": {"task_status": "SUCCEEDED"}, "usage": {"duration": 5}},
        )

    reconciler = HoldReconciler(
        store=store,
        llm_router=_FakeRouter(_deployment()),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        recorder=_RecordingSpendRecorder(),
        key_loader=broken_key_loader,
    )
    summary = await reconciler.run_once()

    assert summary.failed == 1
    hold = store.holds()[0]
    assert hold.id == hold_id
    # Back to `active`: a later pass (or the client's own terminal poll) can retry.
    assert hold.status == "active"
    assert hold.charged_usd is None


@pytest.mark.asyncio
async def test_recorder_failure_keeps_the_hold_settling():
    """A failure *inside* the spend write may already have charged: never retry."""
    store = _store()
    await _reserve(store)

    class _BrokenRecorder:
        async def __call__(self, record: Any) -> None:
            raise RuntimeError("spend table unavailable")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"output": {"task_status": "SUCCEEDED"}, "usage": {"duration": 5}},
        )

    reconciler = HoldReconciler(
        store=store,
        llm_router=_FakeRouter(_deployment()),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        recorder=_BrokenRecorder(),
        key_loader=_key_loader,
    )
    summary = await reconciler.run_once()

    assert summary.failed == 1
    hold = store.holds()[0]
    # Unknown whether the charge landed: `settling` keeps it counted, visible and
    # out of the reconciler's reach instead of risking a second charge.
    assert hold.status == "settling"
    assert hold.charged_usd is None


@pytest.mark.asyncio
async def test_reconcile_uses_the_declared_template_not_a_recorded_path():
    """A client-supplied poll path must never decide where reconciliation looks."""
    store = _store()
    decision = await store.reserve(
        token="sk-test", model="wan3.0-video", amount_usd=0.5, config=_hold_config()
    )
    await store.attach_task(hold_id=decision.hold_id, task_id="t-7")
    # Some earlier poll recorded a bogus path on the ledger row.
    await store.note_poll(
        token="sk-test", task_id="t-7", status_subpath="/probe/tasks/t-7"
    )
    store.age_hold(decision.hold_id, 300)

    seen: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            200,
            json={"output": {"task_status": "SUCCEEDED"}, "usage": {"duration": 5}},
        )

    recorder = _RecordingSpendRecorder()
    await _reconciler(store, handler, recorder).run_once()

    assert seen == [f"{UPSTREAM_API_BASE}/api/v1/tasks/t-7"]
    assert len(recorder.records) == 1
