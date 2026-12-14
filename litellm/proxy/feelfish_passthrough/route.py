"""
FeelFish pass-through provider route.

``POST /feelfish/{model_name}[/{subpath}]`` forwards the request **verbatim** to
the upstream configured on the deployment (``api_base`` + credential) and bills
the call from the response using ``response_field_pricing``.

Why a dedicated route family instead of ``general_settings.pass_through_endpoints``?

- that path requires a LiteLLM Enterprise license as soon as ``auth: true`` is
  set (virtual-key auth + budgets are exactly what we need), and
- the gateway model name belongs in the path so that the auth chain
  (``get_model_from_request``) and this handler resolve the *same* model
  (no ``x-litellm-model`` header / body ``model`` mismatch, no key-model
  bypass).
"""

import asyncio
import json
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

import httpx
from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from litellm._logging import verbose_proxy_logger
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    HttpPassThroughEndpointHelpers,
)
from litellm.types.llms.custom_http import httpxSpecialProvider

from .billing import BillingContext, BillingResult, evaluate_billing
from .config import BillingConfig, PassthroughConfig
from .deployment import (
    poll_task_id_from_path,
    resolve_auth,
    resolve_billing_config,
    resolve_feelfish_deployment,
    resolve_passthrough_config,
    resolve_upstream_connection,
)
from .preauthorize import (
    PreauthorizeConfig,
    estimate_request_cost,
    evaluate_preauthorize,
)
from .reconcile import HoldReconciler
from .precharge import (
    HOLD_ACTIVE,
    HOLD_EXPIRED,
    HOLD_RELEASED,
    DbHoldStore,
    HoldConfig,
    HoldDecision,
    extract_task_id,
    is_terminal_status,
)
from .spend import (
    PASS_THROUGH_CALL_TYPE,
    SpendRecord,
    SpendRecorder,
    record_feelfish_failure,
    record_feelfish_spend,
)
from .field_path import parse_json_lines
from .upstream import (
    IncomingBody,
    build_upstream_request,
    parse_incoming_body,
    send_upstream_request,
)

router = APIRouter()

FEELFISH_ROUTE_PREFIX = "/feelfish"
ALL_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"]

# Response content types whose body we accumulate for billing.
STREAMING_TEXT_CONTENT_TYPES = (
    "text/event-stream",
    "application/x-ndjson",
    "application/jsonlines",
    "application/json-seq",
)
JSON_CONTENT_TYPES = ("application/json", "application/x-ndjson")
MAX_BREAKDOWN_HEADER_CHARS = 1024
# Only 2xx responses are billable successes; 3xx is a redirect that we pass
# through without following (or charging) it.
UPSTREAM_ERROR_STATUS = 300


@dataclass
class FeelfishDeps:
    """Injected dependencies (overridable in tests via ``dependency_overrides``)."""

    llm_router: Any
    spend_recorder: SpendRecorder
    http_client: httpx.AsyncClient
    # Credit-hold backend. ``None`` = resolve the production one lazily.
    hold_store: Optional[Any] = None


def get_feelfish_deps() -> FeelfishDeps:
    """
    Build the production dependencies.

    ``litellm.proxy.proxy_server`` is imported lazily because it imports this
    package (circular import).
    """
    from litellm.proxy.proxy_server import llm_router

    http_handler = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.PassThroughEndpoint
    )
    return FeelfishDeps(
        llm_router=llm_router,
        spend_recorder=record_feelfish_spend,
        http_client=http_handler.client,
    )


@router.api_route(
    "/feelfish/{model_name}",
    methods=ALL_METHODS,
    tags=["FeelFish Pass-through"],
)
@router.api_route(
    "/feelfish/{model_name}/{subpath:path}",
    methods=ALL_METHODS,
    tags=["FeelFish Pass-through"],
)
async def feelfish_passthrough_route(
    model_name: str,
    request: Request,
    subpath: str = "",
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    deps: FeelfishDeps = Depends(get_feelfish_deps),
) -> Response:
    """Forward one request to the upstream bound to ``model_name``."""
    return await handle_feelfish_request(
        model_name=model_name,
        subpath=subpath,
        request=request,
        user_api_key_dict=user_api_key_dict,
        deps=deps,
    )


async def handle_feelfish_request(
    *,
    model_name: str,
    subpath: str,
    request: Request,
    user_api_key_dict: Any,
    deps: FeelfishDeps,
) -> Response:
    """Route body: resolve -> forward -> bill -> return."""
    call_id = str(uuid.uuid4())
    start_time = datetime.now()

    deployment = await resolve_feelfish_deployment(deps.llm_router, model_name)
    litellm_params: Dict[str, Any] = deployment.get("litellm_params") or {}
    billing_config = resolve_billing_config(deployment, deps.llm_router, model_name)
    passthrough_config = resolve_passthrough_config(deployment, model_name)
    auth = resolve_auth(litellm_params, model_name)
    api_base, api_key = resolve_upstream_connection(deployment, deps.llm_router)

    body = await parse_incoming_body(request, passthrough_config)

    # Build (and validate) the upstream request *before* the pre-call hooks: hooks
    # acquire rate-limit/concurrency slots, so a request that is rejected here must
    # not have incremented anything.
    try:
        upstream_request = build_upstream_request(
            request=request,
            api_base=str(api_base or ""),
            api_key=api_key,
            auth=auth,
            passthrough=passthrough_config,
            extra_headers=litellm_params.get("extra_headers"),
            subpath=subpath,
            body=body,
        )
    except ValueError as exc:
        raise _invalid_request(str(exc), param="path") from exc

    # Credit gate, before the paid upstream is called (and before the pre-call
    # hooks, so a rejected request never takes a rate-limit/concurrency slot):
    # - with ``hold``: reserve the estimated cost (atomic, visible to every other
    #   request) — this is what makes *concurrent* submits safe;
    # - without ``hold``: the cheaper floor check only.
    preauthorize_model = passthrough_config.preauthorize
    hold_config = (
        preauthorize_model.hold.to_hold_config()
        if preauthorize_model is not None and preauthorize_model.hold is not None
        else None
    )
    hold_store: Optional[Any] = None
    hold_decision: Optional[HoldDecision] = None
    if preauthorize_model is not None:
        core_preauthorize = preauthorize_model.to_preauthorize_config()
        if hold_config is not None:
            await ensure_hold_reconciler(deps)
            # Resolved for every method: the poll is where a hold gets settled,
            # so it needs the same store as the submit.
            hold_store = await _resolve_hold_store(deps)
            if hold_store is None and hold_config.require_hold:
                raise ProxyException(
                    message="Credit reservation is temporarily unavailable. Please retry.",
                    type="precharge_unavailable",
                    param=None,
                    code=503,
                )
            # A poll can be POST too (some upstreams require it): a request whose
            # URL carries a task id is never a billable submit.
            is_poll = _poll_task_id(request, hold_config) is not None
            if hold_store is not None and not is_poll and _is_billable_method(
                request.method, core_preauthorize
            ):
                hold_decision = await _reserve_credit_hold(
                    core=core_preauthorize,
                    hold_config=hold_config,
                    store=hold_store,
                    body=body,
                    user_api_key_dict=user_api_key_dict,
                    model_name=model_name,
                )
                if not hold_decision.allowed:
                    if hold_decision.reason == "store_unavailable" and not hold_config.require_hold:
                        # Explicitly configured to keep serving without a ledger.
                        _assert_preauthorized(
                            passthrough_config=passthrough_config,
                            request=request,
                            body=body,
                            user_api_key_dict=user_api_key_dict,
                            model_name=model_name,
                        )
                        hold_decision = None
                    else:
                        raise _hold_rejection(hold_decision)
        else:
            _assert_preauthorized(
                passthrough_config=passthrough_config,
                request=request,
                body=body,
                user_api_key_dict=user_api_key_dict,
                model_name=model_name,
            )

    # Rate limits (RPM/TPM/concurrency) and other pre-call rejection hooks live in
    # the proxy hook pipeline, not in virtual-key auth: without this call,
    # authenticated clients could bypass their limits through /feelfish.
    try:
        await _run_pre_call_hooks(
            model_name=model_name,
            request=request,
            user_api_key_dict=user_api_key_dict,
        )
    except Exception:
        # Deliberately *not* reported as a failure event: we cannot know whether
        # the parallel-request limiter had already incremented its counters (hook
        # order dependent). A spurious decrement would let a caller reduce other
        # in-flight requests' concurrency usage — a fail-open bypass — whereas a
        # leaked slot only over-restricts until it expires. Upstream LiteLLM has
        # the same behaviour for pre-call rejections.
        #
        # The credit hold, however, must be given back: the upstream was never
        # called, so nothing will ever settle it.
        await _release_hold(hold_store, hold_decision)
        raise

    try:
        upstream_response = await send_upstream_request(
            deps.http_client, upstream_request, timeout=passthrough_config.timeout
        )
    except Exception as exc:
        # Only release when the request provably never reached the upstream.
        # Read/protocol errors and timeouts may happen *after* it accepted the
        # task, in which case the charge will land later — releasing here would
        # hand the same credits out twice.
        if _definitely_not_forwarded(exc):
            await _release_hold(hold_store, hold_decision)
        await record_feelfish_failure(
            model=model_name,
            request=request,
            user_api_key_dict=user_api_key_dict,
            request_data={"model": model_name},
            error=exc,
            traceback_str=traceback.format_exc(),
            call_id=call_id,
            start_time=start_time,
        )
        raise ProxyException(
            message=f"Upstream request failed: {exc}",
            type="upstream_error",
            param=None,
            code=502,
        ) from exc

    if _should_stream(body, upstream_response):
        # A streamed response is billed by this very request, so the hold has
        # done its job once the charge is being written: keep it through the
        # grace window and let the real spend take over.
        if hold_store is not None and hold_decision is not None and hold_decision.hold_id:
            try:
                # The cost of this stream is recorded by the stream's own logging
                # path, so closing the hold is all that is left: claim it (so the
                # reconciler leaves this task alone) and settle it without a charge.
                if await hold_store.claim(
                    hold_id=hold_decision.hold_id, from_statuses=(HOLD_ACTIVE,)
                ):
                    await hold_store.complete(
                        hold_id=hold_decision.hold_id,
                        charged_usd=None,
                        grace_seconds=(
                            hold_config.settle_grace_seconds if hold_config else 0
                        ),
                    )
            except Exception as exc:
                verbose_proxy_logger.warning("feelfish: hold settle failed: %s", exc)
        return _streaming_response(
            request=request,
            upstream_response=upstream_response,
            body=body,
            model_name=model_name,
            billing_config=billing_config,
            call_id=call_id,
            start_time=start_time,
            user_api_key_dict=user_api_key_dict,
            deps=deps,
        )

    return await _buffered_response(
        request=request,
        upstream_response=upstream_response,
        body=body,
        model_name=model_name,
        subpath=subpath,
        billing_config=billing_config,
        call_id=call_id,
        start_time=start_time,
        user_api_key_dict=user_api_key_dict,
        deps=deps,
        hold_config=hold_config,
        hold_store=hold_store,
        hold_decision=hold_decision,
    )


# --------------------------------------------------------------------------- #
# Buffered (non-streaming) path
# --------------------------------------------------------------------------- #


async def _buffered_response(
    *,
    request: Request,
    upstream_response: httpx.Response,
    body: IncomingBody,
    model_name: str,
    subpath: str,
    billing_config: BillingConfig,
    call_id: str,
    start_time: datetime,
    user_api_key_dict: Any,
    deps: FeelfishDeps,
    hold_config: Optional[HoldConfig] = None,
    hold_store: Optional[Any] = None,
    hold_decision: Optional[HoldDecision] = None,
) -> Response:
    try:
        content = await upstream_response.aread()
    except BaseException as exc:
        # The streaming response was never consumed: close it so repeated read
        # failures cannot leak connections from the shared client pool, and emit
        # the terminal failure event so rate-limit counters are released.
        await _close_upstream_response(upstream_response)
        await record_feelfish_failure(
            model=model_name,
            request=request,
            user_api_key_dict=user_api_key_dict,
            request_data={"model": model_name},
            error=exc,
            traceback_str=traceback.format_exc(),
            call_id=call_id,
            start_time=start_time,
        )
        raise

    is_error = upstream_response.status_code >= UPSTREAM_ERROR_STATUS
    response_payload = _parse_json_content(content, upstream_response)

    billing: Optional[BillingResult] = None
    if not is_error or billing_config.bill_on_error:
        billing = _compute_billing(
            billing_config,
            body=body,
            response=upstream_response,
            response_body=response_payload,
            # `from: response_text` rules must work on buffered responses too
            # (single-line JSON, NDJSON bodies the upstream did not stream, ...).
            response_text=_decode_text_content(content, upstream_response),
        )
        charge = await _plan_charge(
            request=request,
            hold_config=hold_config,
            hold_store=hold_store,
            hold_decision=hold_decision,
            user_api_key_dict=user_api_key_dict,
            billing=billing,
            payload=response_payload,
        )
        # Whether this response owned the charge, regardless of how recording went:
        # a failed spend write may still have landed, and releasing the hold then
        # would contradict the ledger (and could let a replay charge again).
        charged_this_response = charge.hold_id is not None
        if charge.skip_spend:
            # A duplicated terminal poll, a retried status request, or the
            # reconciler already wrote this task's cost. Charging again would
            # double-bill one upstream generation.
            verbose_proxy_logger.info(
                "feelfish: task %s already charged; skipping duplicate terminal poll",
                charge.task_id,
            )
        else:
            recorded = await _record_spend(
                deps.spend_recorder,
                request=request,
                model_name=model_name,
                billing=billing,
                billing_config=billing_config,
                body=body,
                response=upstream_response,
                stream=False,
                call_id=call_id,
                start_time=start_time,
                user_api_key_dict=user_api_key_dict,
                cost=charge.cost,
                task_id=charge.task_id,
                status_subpath=subpath if charge.task_id else "",
            )
            if not recorded:
                # The charge may not have landed. Do not tell the ledger "settled":
                # leaving it in `settling` keeps it counted and out of reach of both
                # a replay and the reconciler (no double charge, no fake settle).
                verbose_proxy_logger.error(
                    "feelfish: charge for task %s was not recorded; hold %s stays settling",
                    charge.task_id,
                    charge.hold_id,
                )
                charge = ChargePlan(cost=charge.cost, task_id=charge.task_id)
        # Attach the upstream task id *before* closing the hold: a submit response
        # that is billable (`cost_per_request` / request-body rules) closes the
        # hold in the same call, and losing the task id there would let the
        # terminal poll bill the same generation a second time.
        await _sync_hold_ledger(
            request=request,
            model_name=model_name,
            hold_config=hold_config,
            hold_store=hold_store,
            hold_decision=hold_decision,
            user_api_key_dict=user_api_key_dict,
            payload=response_payload,
            upstream_status=upstream_response.status_code,
            status_subpath=subpath,
            charged=charged_this_response,
        )
        await _complete_charge(
            charge, hold_config=hold_config, hold_store=hold_store
        )
    else:
        await _report_upstream_error(
            request=request,
            response=upstream_response,
            model_name=model_name,
            user_api_key_dict=user_api_key_dict,
            call_id=call_id,
            start_time=start_time,
        )
        # Error responses never have a task id to attach, but a 404 / terminal
        # failure marker still has to release the reservation.
        await _sync_hold_ledger(
            request=request,
            model_name=model_name,
            hold_config=hold_config,
            hold_store=hold_store,
            hold_decision=hold_decision,
            user_api_key_dict=user_api_key_dict,
            payload=response_payload,
            upstream_status=upstream_response.status_code,
            status_subpath=subpath,
            charged=False,
        )
    await _close_upstream_response(upstream_response)

    headers = _build_response_headers(
        upstream_response=upstream_response,
        call_id=call_id,
        billing=billing,
        billing_config=billing_config,
    )
    return Response(
        content=content,
        status_code=upstream_response.status_code,
        headers=headers,
    )


# --------------------------------------------------------------------------- #
# Streaming path
# --------------------------------------------------------------------------- #


def _streaming_response(
    *,
    request: Request,
    upstream_response: httpx.Response,
    body: IncomingBody,
    model_name: str,
    billing_config: BillingConfig,
    call_id: str,
    start_time: datetime,
    user_api_key_dict: Any,
    deps: FeelfishDeps,
) -> StreamingResponse:
    buffer = _BillingBuffer(
        limit=(
            billing_config.buffer_stream_bytes
            if _is_textual(upstream_response)
            else 0
        )
    )
    headers = _build_response_headers(
        upstream_response=upstream_response,
        call_id=call_id,
        billing=None,  # cost is only known once the stream ends
        billing_config=billing_config,
    )

    return StreamingResponse(
        _stream_and_bill(
            buffer=buffer,
            request=request,
            upstream_response=upstream_response,
            body=body,
            model_name=model_name,
            billing_config=billing_config,
            call_id=call_id,
            start_time=start_time,
            user_api_key_dict=user_api_key_dict,
            deps=deps,
        ),
        status_code=upstream_response.status_code,
        headers=headers,
    )


async def _stream_and_bill(
    *,
    buffer: "_BillingBuffer",
    request: Request,
    upstream_response: httpx.Response,
    body: IncomingBody,
    model_name: str,
    billing_config: BillingConfig,
    call_id: str,
    start_time: datetime,
    user_api_key_dict: Any,
    deps: FeelfishDeps,
) -> AsyncIterator[bytes]:
    completed = False
    client_disconnected = False
    stream_failed = False
    is_error = upstream_response.status_code >= UPSTREAM_ERROR_STATUS
    try:
        async for chunk in upstream_response.aiter_bytes():
            buffer.add(chunk)
            yield chunk
        completed = True
    except GeneratorExit:
        # Starlette closing the generator (client went away while we were idle).
        client_disconnected = True
        raise
    except asyncio.CancelledError:
        # The response task itself was cancelled (client disconnected while we
        # were awaiting the next upstream chunk). Same billing consequence as
        # GeneratorExit, but it is a BaseException and needs explicit handling.
        client_disconnected = True
        raise
    except Exception:
        stream_failed = True
        raise
    finally:
        should_bill = billing_config.bill_on_error or (
            not is_error and (completed or client_disconnected)
        )
        if not should_bill:
            # Exactly one terminal event per request: an unbilled upstream error is
            # reported as a failure so callbacks (rate limits, alerts) still see it.
            await _report_upstream_error(
                request=request,
                response=upstream_response,
                model_name=model_name,
                user_api_key_dict=user_api_key_dict,
                call_id=call_id,
                start_time=start_time,
            )
        if should_bill:
            buffered_text = buffer.text()
            billing = _compute_billing(
                billing_config,
                body=body,
                response=upstream_response,
                response_body=_parse_streamed_response_body(buffered_text, upstream_response),
                response_text=buffered_text,
                incomplete_response=buffer.truncated,
            )
            _schedule_spend_recording(
                deps.spend_recorder,
                _build_spend_record(
                    request=request,
                    model_name=model_name,
                    billing=billing,
                    billing_config=billing_config,
                    body=body,
                    response=upstream_response,
                    stream=True,
                    call_id=call_id,
                    start_time=start_time,
                    user_api_key_dict=user_api_key_dict,
                    extra_breakdown={
                        "buffer_truncated": buffer.truncated,
                        "buffer_skipped": buffer.limit <= 0,
                        "client_disconnected": client_disconnected,
                        "stream_failed": stream_failed,
                    },
                ),
            )
        await _close_upstream_response(upstream_response)


async def _close_upstream_response(response: httpx.Response) -> None:
    """
    Close a streaming upstream response; cleanup must never mask billing.

    ``shield`` matters when the caller is being cancelled (client disconnect):
    without it the close would be cancelled again immediately and the upstream
    connection would leak from the shared client pool.
    """
    try:
        await asyncio.shield(asyncio.ensure_future(response.aclose()))
    except BaseException:  # pragma: no cover - cleanup only
        verbose_proxy_logger.debug(
            "feelfish: closing the upstream stream failed", exc_info=True
        )


async def _report_upstream_error(
    *,
    request: Request,
    response: httpx.Response,
    model_name: str,
    user_api_key_dict: Any,
    call_id: str,
    start_time: datetime,
) -> None:
    """
    Tell the proxy hook pipeline that this request failed upstream.

    Rate-limit and alerting callbacks release their state from either a success or
    a failure event, so an error response that is not billed still needs one.
    """
    error = httpx.HTTPStatusError(
        f"Upstream returned HTTP {response.status_code}",
        request=response.request,
        response=response,
    )
    await record_feelfish_failure(
        model=model_name,
        request=request,
        user_api_key_dict=user_api_key_dict,
        request_data={"model": model_name},
        error=error,
        traceback_str="",
        call_id=call_id,
        start_time=start_time,
    )


async def _run_pre_call_hooks(
    *,
    model_name: str,
    request: Request,
    user_api_key_dict: Any,
) -> None:
    """
    Run the proxy's pre-call hook pipeline (rate limits, guardrails, budget hooks).

    The upstream body is intentionally left untouched: hooks may enrich their own
    metadata, but the body belongs to the upstream protocol. ``proxy_server`` is
    imported lazily because it imports this package.
    """
    from litellm.proxy.proxy_server import general_settings, proxy_logging_obj

    if proxy_logging_obj is None:  # pragma: no cover - only in bare test setups
        return
    metadata: Dict[str, Any] = {}
    if general_settings is not None:
        # The parallel-request limiter reads the global limit from request metadata.
        metadata["global_max_parallel_requests"] = general_settings.get(
            "global_max_parallel_requests", None
        )
    await proxy_logging_obj.pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        data={"model": model_name, "metadata": metadata},
        call_type=PASS_THROUGH_CALL_TYPE,
    )


# --------------------------------------------------------------------------- #
# Billing helpers
# --------------------------------------------------------------------------- #


def _compute_billing(
    billing_config: BillingConfig,
    *,
    body: IncomingBody,
    response: httpx.Response,
    response_body: Optional[Any],
    response_text: Optional[str],
    incomplete_response: bool = False,
) -> BillingResult:
    """
    Evaluate the pricing rules.

    For streamed JSON (NDJSON/SSE) the caller passes the parsed events as
    ``response_body`` (a list) in addition to the raw text, so one rule set works
    for both streamed and buffered transports.
    """
    context = BillingContext(
        request_body=body.billing_body,
        response_body=response_body,
        response_text=response_text,
        response_headers=dict(response.headers),
    )
    result = evaluate_billing(
        billing_config, context, incomplete_response=incomplete_response
    )
    if result.has_missing_required:
        verbose_proxy_logger.warning(
            "feelfish_billing_missing_field model_response_status=%s missing=%s fallback_used=%s",
            response.status_code,
            result.missing_required,
            result.fallback_used,
        )
    return result


async def _record_spend(
    recorder: SpendRecorder,
    *,
    request: Request,
    model_name: str,
    billing: BillingResult,
    billing_config: BillingConfig,
    body: IncomingBody,
    response: httpx.Response,
    stream: bool,
    call_id: str,
    start_time: datetime,
    user_api_key_dict: Any,
    extra_breakdown: Optional[Dict[str, Any]] = None,
    cost: Optional[float] = None,
    task_id: Optional[str] = None,
    status_subpath: str = "",
) -> bool:
    """
    Write the cost for a buffered request.

    Awaited on purpose: the client must not be able to start the next request
    before the previous cost is accounted for. A recording failure is logged
    instead of failing the response — the upstream work is already done, and
    returning an error would only invite a retry that bills the upstream twice.
    """
    record = _build_spend_record(
        request=request,
        model_name=model_name,
        billing=billing,
        billing_config=billing_config,
        body=body,
        response=response,
        stream=stream,
        call_id=call_id,
        start_time=start_time,
        user_api_key_dict=user_api_key_dict,
        extra_breakdown=extra_breakdown,
        cost=cost,
        task_id=task_id,
        status_subpath=status_subpath,
    )
    try:
        await recorder(record)
    except Exception as exc:
        verbose_proxy_logger.error(
            "feelfish: failed to record spend for %s: %s", model_name, exc
        )
        return False
    return True


def _schedule_spend_recording(recorder: SpendRecorder, record: SpendRecord) -> None:
    """
    Record the cost of a finished/aborted stream.

    Detached from the response task on purpose: the client disconnecting cancels
    that task, and the cost must still be written.
    """
    task = asyncio.create_task(recorder(record))

    def _log_failure(finished: "asyncio.Task[None]") -> None:
        if finished.cancelled():
            return
        error = finished.exception()
        if error is not None:
            verbose_proxy_logger.error(
                "feelfish: failed to record spend for %s: %s", record.model, error
            )

    task.add_done_callback(_log_failure)


def _build_spend_record(
    *,
    request: Request,
    model_name: str,
    billing: BillingResult,
    billing_config: BillingConfig,
    body: IncomingBody,
    response: httpx.Response,
    stream: bool,
    call_id: str,
    start_time: datetime,
    user_api_key_dict: Any,
    extra_breakdown: Optional[Dict[str, Any]] = None,
    cost: Optional[float] = None,
    task_id: Optional[str] = None,
    status_subpath: str = "",
) -> SpendRecord:
    return SpendRecord(
        model=model_name,
        cost=billing.cost if cost is None else cost,
        billing=billing,
        request=request,
        user_api_key_dict=user_api_key_dict,
        request_body=_spend_request_body(body),
        response_status=response.status_code,
        stream=stream,
        call_id=call_id,
        start_time=start_time,
        end_time=datetime.now(),
        extra_breakdown=extra_breakdown or {},
        task_id=task_id,
        status_subpath=status_subpath,
    )


def _spend_request_body(body: IncomingBody) -> Dict[str, Any]:
    """Metadata-only view of the request body (never forwarded upstream)."""
    if isinstance(body.billing_body, dict):
        return dict(body.billing_body)
    return {}


def _parse_streamed_response_body(
    text: Optional[str], response: httpx.Response
) -> Optional[Any]:
    """
    Parse an accumulated stream according to the *actual* response format.

    The client may ask for `stream: true` while the upstream still answers with a
    single (possibly pretty-printed) `application/json` document; parsing that
    line-by-line would find no events and silently bill 0. Genuine NDJSON/SSE
    responses are parsed per line instead.
    """
    if not text:
        return None
    if _content_type_matches(response, STREAMING_TEXT_CONTENT_TYPES):
        return parse_json_lines(text) or None

    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(stripped)
        except ValueError:
            pass
    return parse_json_lines(text) or None


def _decode_text_content(
    content: Optional[bytes], response: httpx.Response
) -> Optional[str]:
    """Decode a textual response body for `from: response_text` billing rules."""
    if not content or not _is_textual(response):
        return None
    return content.decode("utf-8", errors="replace")


def _is_json_content_type(response: httpx.Response) -> bool:
    """True for JSON media types, including structured suffixes (`+json`)."""
    return "json" in (response.headers.get("content-type") or "").lower()


def _parse_json_content(
    content: Optional[bytes], response: httpx.Response
) -> Optional[Any]:
    if content is None or not content:
        return None
    if not _is_json_content_type(response):
        return None
    try:
        return json.loads(content)
    except (ValueError, UnicodeDecodeError):
        return None


def _build_response_headers(
    *,
    upstream_response: httpx.Response,
    call_id: str,
    billing: Optional[BillingResult],
    billing_config: BillingConfig,
) -> Dict[str, str]:
    custom_headers: Dict[str, str] = {}
    if billing is not None:
        custom_headers["x-litellm-response-cost"] = f"{billing.cost}"
        if billing_config.expose_breakdown:
            # HTTP header values must stay latin-1 encodable
            breakdown = json.dumps(billing.to_breakdown())
            custom_headers["x-litellm-cost-breakdown"] = breakdown[
                :MAX_BREAKDOWN_HEADER_CHARS
            ]

    headers = HttpPassThroughEndpointHelpers.get_response_headers(
        headers=upstream_response.headers,
        litellm_call_id=call_id,
        custom_headers=custom_headers,
    )
    # httpx transparently decodes compressed bodies and we re-serialize JSON, so
    # the upstream content-length is no longer guaranteed to match.
    headers.pop("content-length", None)
    return headers


# --------------------------------------------------------------------------- #
# Stream/buffer helpers
# --------------------------------------------------------------------------- #


@dataclass
class _BillingBuffer:
    """
    Bounded billing buffer for streamed responses.

    Keeps both the **head** and the **tail** of the stream (~half of ``limit``
    each): upstream usage is normally cumulative and reported in the *last*
    event, so keeping only the head would bill an early, smaller value. Memory
    stays bounded and ``truncated`` records that the middle was dropped.
    """

    limit: int
    _head: List[bytes] = field(default_factory=list)
    _tail: List[bytes] = field(default_factory=list)
    _head_size: int = 0
    _tail_size: int = 0
    truncated: bool = False

    @property
    def head_limit(self) -> int:
        return self.limit // 2

    @property
    def tail_limit(self) -> int:
        return self.limit - self.head_limit

    def add(self, chunk: bytes) -> None:
        if self.limit <= 0 or not chunk:
            return

        if self._head_size < self.head_limit:
            remaining = self.head_limit - self._head_size
            piece = chunk[:remaining]
            self._head.append(piece)
            self._head_size += len(piece)
            chunk = chunk[remaining:]
            if not chunk:
                return

        self._tail.append(chunk)
        self._tail_size += len(chunk)
        while self._tail_size > self.tail_limit and self._tail:
            # Only now are bytes actually dropped: the retained window is no
            # longer contiguous with the start of the stream.
            self.truncated = True
            overflow = self._tail_size - self.tail_limit
            first = self._tail[0]
            if len(first) <= overflow:
                self._tail.pop(0)
                self._tail_size -= len(first)
            else:
                self._tail[0] = first[overflow:]
                self._tail_size -= overflow

    def text(self) -> Optional[str]:
        if not self._head and not self._tail:
            return None

        head = b"".join(self._head)
        tail = b"".join(self._tail)

        if not self.truncated:
            # Contiguous: no separator, or a JSON event straddling the head/tail
            # boundary would be split into two unparseable lines.
            return (head + tail).decode("utf-8", errors="replace")

        # Bytes were dropped: keep only complete lines from the retained window so
        # every surfaced event parses.
        if b"\n" in head:
            head = head[: head.rfind(b"\n") + 1]
        else:
            head = b""
        if b"\n" in tail:
            tail = tail[tail.find(b"\n") + 1 :]
        else:
            tail = b""
        return (head + tail).decode("utf-8", errors="replace")


def _should_stream(body: IncomingBody, response: httpx.Response) -> bool:
    if isinstance(body.json_body, dict) and body.json_body.get("stream") is True:
        return True
    return any(
        content_type in (response.headers.get("content-type") or "").lower()
        for content_type in STREAMING_TEXT_CONTENT_TYPES
    )


def _is_textual(response: httpx.Response) -> bool:
    content_type = (response.headers.get("content-type") or "").lower()
    return (
        content_type.startswith("text/")
        or _is_json_content_type(response)
        or any(
            candidate in content_type for candidate in STREAMING_TEXT_CONTENT_TYPES
        )
    )


def _content_type_matches(response: httpx.Response, candidates: Sequence[str]) -> bool:
    content_type = (response.headers.get("content-type") or "").lower()
    return any(candidate in content_type for candidate in candidates)


# --------------------------------------------------------------------------- #
# Pre-deduction (credit holds)
# --------------------------------------------------------------------------- #

_HOLD_STORE: Optional[Any] = None
_HOLD_STORE_LOCK = asyncio.Lock()


_RECONCILER: Optional[HoldReconciler] = None
_RECONCILER_LOCK = asyncio.Lock()


async def ensure_hold_reconciler(deps: FeelfishDeps) -> Optional[HoldReconciler]:
    """
    Start the background reconciler once (idempotent).

    Started from the request path on purpose: it needs the proxy's event loop and
    database, which are both ready by then, and holds only exist because some
    request created one. A deployment that never receives a hold-enabled request
    has nothing to reconcile.
    """
    global _RECONCILER
    if _RECONCILER is not None:
        return _RECONCILER
    async with _RECONCILER_LOCK:
        if _RECONCILER is not None:
            return _RECONCILER
        store = await _resolve_hold_store(deps)
        if store is None:
            return None
        _RECONCILER = HoldReconciler(
            store=store,
            llm_router=deps.llm_router,
            http_client=deps.http_client,
        )
        _RECONCILER.start()
        verbose_proxy_logger.info("feelfish: hold reconciler started")
        return _RECONCILER


def get_hold_reconciler() -> Optional[HoldReconciler]:
    """The running reconciler (tests/ops); ``None`` before the first request."""
    return _RECONCILER


async def _resolve_hold_store(deps: FeelfishDeps) -> Optional[Any]:
    """
    The hold backend: injected (tests) or the production DB store.

    There is deliberately **no** in-memory fallback here: with several workers a
    process-local ledger would be a different ledger per worker, i.e. no
    protection at all — while looking like protection. No store means the caller
    decides (``require_hold`` → 503, otherwise the floor check).
    """
    if deps.hold_store is not None:
        return deps.hold_store
    global _HOLD_STORE
    if _HOLD_STORE is not None:
        return _HOLD_STORE
    async with _HOLD_STORE_LOCK:
        if _HOLD_STORE is not None:
            return _HOLD_STORE
        prisma_client = None
        try:
            from litellm.proxy.proxy_server import prisma_client as _pc

            prisma_client = _pc
        except Exception:
            prisma_client = None
        if prisma_client is None:
            verbose_proxy_logger.warning(
                "feelfish: credit hold unavailable: proxy has no prisma client "
                "(deployments with require_hold will reject with 503)"
            )
            return None
        _HOLD_STORE = DbHoldStore(prisma_client)
        return _HOLD_STORE


def _is_billable_method(method: str, config: PreauthorizeConfig) -> bool:
    return (method or "").strip().upper() in {item.upper() for item in config.methods}


async def _reserve_credit_hold(
    *,
    core: PreauthorizeConfig,
    hold_config: HoldConfig,
    store: Optional[Any],
    body: IncomingBody,
    user_api_key_dict: Any,
    model_name: str,
) -> HoldDecision:
    estimate, source, _rules = estimate_request_cost(core, body.json_body)
    token = getattr(user_api_key_dict, "token", None)
    if not isinstance(token, str) or not token.strip():
        # Master key / non-DB caller: there is no key budget to reserve against.
        # Log it: a *regular* request with no virtual key is the single most
        # confusing failure mode ("I have credits but it says insufficient"),
        # and without this line it looks identical to a genuine budget shortfall.
        verbose_proxy_logger.warning(
            "feelfish: credit hold skipped model=%s: request has no virtual key "
            "token (master key or anonymous caller) — per-key budget is NOT checked",
            model_name,
        )
        return HoldDecision(
            allowed=True,
            hold_id=None,
            required_cost=estimate,
            remaining=None,
            reason="no_key",
        )
    if store is None:
        return HoldDecision(
            allowed=False,
            hold_id=None,
            required_cost=estimate,
            remaining=None,
            reason="store_unavailable",
        )
    try:
        decision = await store.reserve(
            token=token,
            model=model_name,
            amount_usd=estimate,
            config=hold_config,
            overdraft_allowance=core.overdraft_allowance,
        )
    except Exception as exc:  # DB down / table missing / lock timeout
        verbose_proxy_logger.warning(
            "feelfish: credit hold failed model=%s error=%s", model_name, exc
        )
        return HoldDecision(
            allowed=False,
            hold_id=None,
            required_cost=estimate,
            remaining=None,
            reason="store_unavailable",
        )
    if not decision.allowed:
        # Rejections are rare and are exactly what an operator needs when a
        # customer reports "my balance is fine but it says insufficient": log
        # the numbers behind the decision (no key material, no user identity).
        verbose_proxy_logger.warning(
            "feelfish: credit hold rejected model=%s reason=%s required=%.6f "
            "remaining=%s overdraft_allowance=%.6f source=%s",
            model_name,
            decision.reason,
            decision.required_cost,
            decision.remaining,
            core.overdraft_allowance,
            source,
        )
        return decision
    verbose_proxy_logger.debug(
        "feelfish: hold reserved model=%s amount=%.6f remaining=%s source=%s",
        model_name,
        decision.required_cost,
        decision.remaining,
        source,
    )
    return decision


def _hold_rejection(decision: HoldDecision) -> ProxyException:
    if decision.reason == "store_unavailable":
        return ProxyException(
            message="Credit reservation is temporarily unavailable. Please retry.",
            type="precharge_unavailable",
            param=None,
            code=503,
        )
    return ProxyException(
        message=(
            "Insufficient credits for this request: the estimated cost exceeds "
            "the remaining balance."
        ),
        type="insufficient_credits",
        param=None,
        code=402,
    )


async def _release_hold(store: Optional[Any], decision: Optional[HoldDecision]) -> None:
    """Give the reservation back: the upstream provably never accepted the task."""
    if store is None or decision is None or not decision.hold_id:
        return
    try:
        await store.abandon(hold_id=decision.hold_id)
    except Exception as exc:  # releasing must never mask the original failure
        verbose_proxy_logger.warning("feelfish: hold release failed: %s", exc)


def _poll_task_id(request: Request, config: HoldConfig) -> Optional[str]:
    return poll_task_id_from_path(request.url.path, config)


def _definitely_not_forwarded(exc: BaseException) -> bool:
    """
    True only for failures that happen before a connection/request exists.

    A read timeout or a protocol error means the request may well have been
    processed by the upstream (which is exactly what the client calls an
    "ambiguous submit") — releasing the hold then would let the same credits be
    spent twice while the real charge is still on its way.
    """
    return isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.PoolTimeout,
            httpx.UnsupportedProtocol,
            httpx.InvalidURL,
        ),
    )


@dataclass
class ChargePlan:
    """
    How one response should be billed against the hold ledger.

    Asynchronous providers charge on the terminal status poll, and the ledger row
    is what makes that charge happen exactly once (a duplicated terminal poll, a
    gateway retry, and the reconciliation worker all race on it).
    """

    #: Final cost to record (``None`` when nothing is billable).
    cost: Optional[float] = None
    #: Upstream task id, when this response belongs to one.
    task_id: Optional[str] = None
    #: The hold this response claimed: the charge must be closed against it.
    hold_id: Optional[str] = None
    #: A ledger row governs this response, but the charge already happened.
    skip_spend: bool = False


async def _plan_charge(
    *,
    request: Request,
    hold_config: Optional[HoldConfig],
    hold_store: Optional[Any],
    hold_decision: Optional[HoldDecision],
    user_api_key_dict: Any,
    billing: BillingResult,
    payload: Any,
) -> ChargePlan:
    """
    Decide whether this response may be charged, and claim the hold when it may.

    Without a hold ledger this is a pure pass-through (``cost`` only). With one:

    - a finished task whose response carries no usage is charged at the
      pre-authorized amount — that is the number the user consented to, and the
      alternative is silently giving a finished generation away;
    - the claim must succeed before the cost is recorded, so a second observer of
      the same task cannot bill it twice.
    """
    cost = billing.cost
    if hold_config is None or hold_store is None:
        return ChargePlan(cost=cost)

    token = getattr(user_api_key_dict, "token", None)
    if not isinstance(token, str) or not token.strip():
        return ChargePlan(cost=cost)

    task_id = _poll_task_id(request, hold_config) if hold_decision is None else None
    hold_id = hold_decision.hold_id if hold_decision is not None else None
    hold = None
    if hold_id is None and task_id:
        succeeded_without_usage = is_terminal_status(
            payload, hold_config.success_status_path, hold_config.success_status_values
        )
        if cost <= 0 and not succeeded_without_usage:
            # An ordinary "still running" poll: nothing to charge, nothing to look up.
            return ChargePlan(cost=cost, task_id=task_id)
        hold = await _find_hold(hold_store, token=token, task_id=task_id)
        if hold is None:
            # No ledger row (pre-hold deployment, or purged after its TTL): keep the
            # historical behaviour and bill the response normally.
            return ChargePlan(cost=cost, task_id=task_id)
        hold_id = hold.id
        if cost <= 0 and succeeded_without_usage and hold.amount_usd > 0:
            cost = hold.amount_usd
            verbose_proxy_logger.warning(
                "feelfish: task %s finished without usage; charging the pre-authorized "
                "estimate %.6f (billing_missing=%s)",
                task_id,
                cost,
                billing.missing_required,
            )

    if cost <= 0 or hold_id is None:
        return ChargePlan(cost=cost, task_id=task_id)

    # `released` and `expired` are accepted too: an early 4xx/404 releases the
    # reservation, and the TTL only bounds how long it *reserves* balance — a
    # terminal response that later proves the task exists must still be billed.
    claimed = await hold_store.claim(
        hold_id=hold_id,
        from_statuses=(HOLD_ACTIVE, HOLD_RELEASED, HOLD_EXPIRED),
    )
    if not claimed:
        return ChargePlan(cost=cost, task_id=task_id, skip_spend=True)
    return ChargePlan(cost=cost, task_id=task_id, hold_id=hold_id)


async def _complete_charge(
    charge: ChargePlan,
    *,
    hold_config: Optional[HoldConfig],
    hold_store: Optional[Any],
) -> None:
    """Close the claimed hold after the cost was written."""
    if charge.hold_id is None or hold_store is None:
        return
    try:
        await hold_store.complete(
            hold_id=charge.hold_id,
            charged_usd=charge.cost,
            grace_seconds=hold_config.settle_grace_seconds if hold_config else 0,
        )
    except Exception as exc:
        # The charge is already recorded. The row stays in `settling`, so it keeps
        # counting until `expires_at` and nobody re-claims it — deliberately: a
        # second write would bill the same task twice. Loud because it means the
        # ledger and the charge disagree.
        verbose_proxy_logger.error(
            "feelfish: hold %s settled charge could not be closed (row stays settling): %s",
            charge.hold_id,
            exc,
        )


async def _sync_hold_ledger(
    *,
    request: Request,
    model_name: str,
    hold_config: Optional[HoldConfig],
    hold_store: Optional[Any],
    hold_decision: Optional[HoldDecision],
    user_api_key_dict: Any,
    payload: Any,
    upstream_status: int,
    status_subpath: str,
    charged: bool,
) -> None:
    """
    Keep the reservation ledger in sync with what this response means.

    - submit: attach the upstream task id (the poll's only correlation key);
    - poll: record liveness (the reconciler uses it) and release on a terminal
      failure / 404 / 410;
    - anything else: leave the hold; it expires by TTL.
    """
    if hold_config is None or hold_store is None:
        return

    if hold_decision is not None:
        await _attach_submit_hold(
            model_name=model_name,
            hold_config=hold_config,
            hold_store=hold_store,
            hold_decision=hold_decision,
            payload=payload,
            upstream_status=upstream_status,
            charged=charged,
        )
        return

    token = getattr(user_api_key_dict, "token", None)
    if not isinstance(token, str) or not token.strip():
        return
    task_id = _poll_task_id(request, hold_config)
    if not task_id:
        return

    if charged:
        # This very response was just billed. A response that both carries usage
        # and a terminal failure marker must not be released afterwards: the
        # ledger would say "released but charged", and the next replay of the
        # same poll could claim it again.
        return
    if upstream_status in set(hold_config.terminal_http_statuses) or is_terminal_status(
        payload, hold_config.failure_status_path, hold_config.failure_status_values
    ):
        await _abandon_verified_task_hold(
            hold_store,
            hold_config=hold_config,
            token=token,
            task_id=task_id,
            status_subpath=status_subpath,
        )
        return

    try:
        await hold_store.note_poll(
            token=token, task_id=task_id, status_subpath=status_subpath
        )
    except Exception as exc:  # liveness only; never mask the response
        verbose_proxy_logger.debug("feelfish: hold poll heartbeat failed: %s", exc)


async def _attach_submit_hold(
    *,
    model_name: str,
    hold_config: HoldConfig,
    hold_store: Any,
    hold_decision: HoldDecision,
    payload: Any,
    upstream_status: int,
    charged: bool,
) -> None:
    if upstream_status >= 500:
        # The upstream may have accepted the task and failed afterwards: keep the
        # money reserved until the TTL rather than release it.
        verbose_proxy_logger.warning(
            "feelfish: submit answered %s model=%s; hold kept until TTL",
            upstream_status,
            model_name,
        )
        return
    if upstream_status >= 300:
        # 3xx/4xx: the upstream did not accept the task. Unless this very response
        # was already billed (`bill_on_error` + `cost_per_request`), give the
        # reservation back — releasing a charged hold would leave the ledger saying
        # "released but charged".
        if not charged:
            await _release_hold(hold_store, hold_decision)
        return
    if not hold_decision.hold_id:
        return
    task_id = extract_task_id(payload, hold_config.submit_task_id_path)
    if not task_id:
        # The task may exist upstream: keeping the hold is the safe side
        # (it expires by itself). Releasing here would reopen the hole.
        verbose_proxy_logger.warning(
            "feelfish: no task id in submit response model=%s; hold kept until TTL",
            model_name,
        )
        return
    for attempt in range(2):
        try:
            # No status subpath here: the submit path is not the status path. The
            # first poll records the real one (or the deployment's template is used).
            await hold_store.attach_task(
                hold_id=hold_decision.hold_id,
                task_id=task_id,
            )
            return
        except Exception as exc:
            if attempt == 1:
                # The task exists upstream and cannot be correlated: reconciliation
                # can still use the deployment's status template, so log loudly and
                # let the TTL be the safety net.
                verbose_proxy_logger.error(
                    "feelfish: hold attach failed twice (task=%s): %s", task_id, exc
                )
            else:
                await asyncio.sleep(0.05)


async def _abandon_verified_task_hold(
    hold_store: Any,
    *,
    hold_config: HoldConfig,
    token: str,
    task_id: str,
    status_subpath: str,
) -> None:
    """
    Release a hold only when *this* response really is the task's status endpoint.

    A 404 from some other path (a mistyped poll URL, a probe) says nothing about
    the task, and releasing on it would hand out a free generation: the terminal
    poll could no longer claim the (already released) hold. Only the status
    subpath the deployment **declares** counts — a path recorded by an earlier
    poll is client-controlled and therefore never trusted here.
    """
    hold = await _find_hold(hold_store, token=token, task_id=task_id)
    if hold is None:
        return
    # Only the declared status path may release a hold. The recorded
    # `status_subpath` is written by *any* poll that carries the task id, so a
    # client could park a bogus path there and then 404 it.
    expected = hold_config.render_status_subpath(task_id=task_id)
    normalized = _normalize_subpath(status_subpath)
    if expected is None or _normalize_subpath(expected) != normalized:
        verbose_proxy_logger.warning(
            "feelfish: ignoring terminal marker for task %s from a non-status path "
            "(%s != %s); hold kept",
            task_id,
            status_subpath,
            expected,
        )
        return
    try:
        await hold_store.abandon(hold_id=hold.id)
    except Exception as exc:
        verbose_proxy_logger.warning("feelfish: hold release failed: %s", exc)


def _normalize_subpath(value: str) -> str:
    return (value or "").strip().strip("/")


async def _find_hold(hold_store: Any, *, token: str, task_id: str) -> Optional[Any]:
    try:
        return await hold_store.find(token=token, task_id=task_id)
    except Exception as exc:
        verbose_proxy_logger.warning("feelfish: hold lookup failed: %s", exc)
        return None


def _origin_value(user_api_key_dict: Any, name: str) -> Optional[float]:
    """Read a numeric field from the auth object without trusting its type."""
    value = getattr(user_api_key_dict, name, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _assert_preauthorized(
    *,
    passthrough_config: PassthroughConfig,
    request: Request,
    body: IncomingBody,
    user_api_key_dict: Any,
    model_name: str,
) -> None:
    """
    Reject a request whose estimated cost exceeds the key's remaining budget.

    Only deployments that declare ``passthrough.preauthorize`` are checked, and
    only the configured billable methods (``POST`` by default) — polling a task
    must never be blocked, because the task has already been generated (and paid
    for) upstream by then.
    """
    config = passthrough_config.preauthorize
    if config is None:
        return

    decision = evaluate_preauthorize(
        config.to_preauthorize_config(),
        method=request.method,
        request_body=body.json_body,
        spend=_origin_value(user_api_key_dict, "spend"),
        max_budget=_origin_value(user_api_key_dict, "max_budget"),
    )
    if decision.allowed:
        verbose_proxy_logger.debug(
            "feelfish: preauthorize allowed model=%s cost=%.6f remaining=%s source=%s",
            model_name,
            decision.required_cost,
            decision.remaining,
            decision.source,
        )
        return

    verbose_proxy_logger.warning(
        "feelfish: preauthorize rejected model=%s required=%.6f remaining=%.6f source=%s",
        model_name,
        decision.required_cost,
        decision.remaining or 0.0,
        decision.source,
    )
    # The message is shown to end users (it lands in failure details), and the
    # product never exposes USD — only credits. Amounts stay in the warning log;
    # the client renders its own localized copy for this type.
    raise ProxyException(
        message=(
            "Insufficient credits for this request: the estimated cost exceeds "
            "the remaining balance."
        ),
        type="insufficient_credits",
        param=None,
        code=402,
    )


def _invalid_request(message: str, param: Optional[str]) -> ProxyException:
    return ProxyException(
        message=message, type="invalid_request_error", param=param, code=400
    )


__all__ = [
    "FeelfishDeps",
    "feelfish_passthrough_route",
    "get_feelfish_deps",
    "handle_feelfish_request",
    "router",
]
