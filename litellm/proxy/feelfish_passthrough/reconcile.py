"""
Server-side settlement of credit holds (``reconcile.py``).

Why this exists
---------------

Asynchronous media providers (video) bill on the **terminal status poll**, and
that poll is issued by the *client*. If the client goes away — app closed, crash,
network loss, user cancellation, poll timeout — the upstream task still runs and
still costs money, but the gateway would never see the response that carries the
usage. The reservation left behind then simply expires after its TTL and nobody
is charged (``precharge.py`` explains the ledger itself).

This worker closes that hole without asking the client for anything:

1. take holds whose polling client has been silent for a while (``pending``);
2. ask the upstream about the task (same credential, same status subpath the
   client would have used — or the deployment's ``status_subpath_template`` when
   the client never got to its first poll);
3. on success: price the response with the same ``response_field_pricing`` engine
   as the request path, charge it through the same ``SpendRecorder``, and settle
   the hold. When the terminal response carries no usage, charge the
   **pre-authorized amount** (what the user consented to) instead of silently
   giving the task away;
4. on terminal failure / 404 / 410: release the hold, nothing to charge;
5. otherwise leave it alone and back off (bounded ``max_checks``).

Charging exactly once
---------------------

The client's terminal poll and this worker can both see the same finished task.
``HoldStore.claim`` is the single arbiter: only the caller that flips
``active``/``settling`` → ``settling`` may record the spend. A duplicated
terminal poll therefore cannot charge twice either.

Everything here is best-effort: a reconciliation failure must never take the
gateway down, and a hold that cannot be checked simply stays reserved until its
TTL.
"""

import asyncio
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import httpx

from litellm._logging import verbose_proxy_logger

from .billing import BillingContext, BillingResult, evaluate_billing
from .config import PassthroughConfig
from .deployment import (
    resolve_auth,
    resolve_billing_config,
    resolve_feelfish_deployment,
    resolve_passthrough_config,
    resolve_upstream_connection,
)
from .precharge import (
    HOLD_ACTIVE,
    HoldConfig,
    HoldRecord,
    HoldStore,
    is_terminal_status,
)
from .spend import SpendRecord, SpendRecorder, record_feelfish_spend
from .upstream import build_status_request, build_target_url

#: How often the worker wakes up. One upstream status call per stale hold per
#: tick at most, so the interval is also the reconciliation latency.
DEFAULT_INTERVAL_SECONDS = 60
#: A hold is only touched after its client has been silent this long (the client
#: polls every 15 s; 90 s means a healthy run is never raced). Deployments may
#: override it per model with `hold.reconcile_after_seconds`.
DEFAULT_STALE_AFTER_SECONDS = 90
#: Floor used when asking the store for candidates; per-hold overrides are applied
#: afterwards, so this only has to be below any sane declared value.
MIN_STALE_SECONDS = 15
#: Give up checking a hold after this many attempts (it stays reserved until TTL
#: and is logged; a task that never reports is not worth an infinite poll).
DEFAULT_MAX_CHECKS = 20
#: Holds handled per tick. Bounded so one slow upstream cannot stall the loop.
DEFAULT_BATCH_SIZE = 20
STATUS_REQUEST_TIMEOUT_SECONDS = 30
MAX_STATUS_BODY_BYTES = 2 * 1024 * 1024
#: How often a settled charge is retried when writing the terminal ledger row
#: fails. The spend itself is already recorded; the retry only closes the hold.
COMPLETE_RETRIES = 3


class ChargeUncertain(Exception):
    """
    The spend write raised *after* it was handed to the recorder.

    `record_feelfish_spend` writes the spend row inside the logging pipeline and
    then runs synchronous callbacks; an exception there does not tell us whether
    the charge landed. Retrying it could bill the task twice, so the hold is left
    in `settling` (visible, counted until the TTL) instead of being retried.
    """


@dataclass
class ReconcileSummary:
    """One pass over the hold ledger, for logs and tests."""

    checked: int = 0
    charged: int = 0
    charged_usd: float = 0.0
    released: int = 0
    pending: int = 0
    failed: int = 0
    skipped: int = 0

    def as_log_fields(self) -> Dict[str, Any]:
        return {
            "checked": self.checked,
            "charged": self.charged,
            "charged_usd": round(self.charged_usd, 6),
            "released": self.released,
            "pending": self.pending,
            "failed": self.failed,
            "skipped": self.skipped,
        }


@dataclass
class _CheckResult:
    """What one upstream status call told us."""

    finished: bool
    failed: bool
    payload: Optional[Any] = None
    status_code: Optional[int] = None
    detail: str = ""


class HoldReconciler:
    """
    Settle holds whose polling client disappeared.

    ``llm_router`` / ``http_client`` are injected so tests never need a gateway;
    ``recorder`` defaults to the production spend path (same one the request path
    uses, so reconciled charges land in exactly the same tables).
    """

    def __init__(
        self,
        *,
        store: HoldStore,
        llm_router: Any,
        http_client: httpx.AsyncClient,
        recorder: SpendRecorder = record_feelfish_spend,
        key_loader: Optional[Callable[[str], Any]] = None,
        interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
        stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
        max_checks: int = DEFAULT_MAX_CHECKS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        self._store = store
        self._llm_router = llm_router
        self._http_client = http_client
        self._recorder = recorder
        self._key_loader = key_loader
        self._interval_seconds = interval_seconds
        self._stale_after_seconds = stale_after_seconds
        self._max_checks = max_checks
        self._batch_size = batch_size
        self._sleep = sleep
        self._task: Optional[asyncio.Task] = None

    # -- lifecycle ---------------------------------------------------------- #

    def start(self) -> None:
        """Run the loop in the background (idempotent)."""
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._run_forever())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # pragma: no cover - shutdown must not raise
            verbose_proxy_logger.debug("feelfish: reconciler shutdown: %s", exc)

    async def _run_forever(self) -> None:  # pragma: no cover - timing loop
        while True:
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # never let one bad pass kill the loop
                verbose_proxy_logger.warning(
                    "feelfish: hold reconciliation pass failed: %s", exc
                )
            await self._sleep(self._interval_seconds)

    # -- one pass ----------------------------------------------------------- #

    async def run_once(self) -> ReconcileSummary:
        # `pending` filters by the *smallest* meaningful silence; each hold's own
        # `reconcile_after_seconds` is then applied once its deployment config is
        # known (see `_reconcile_one`), so per-model tuning actually takes effect.
        stale_before = time.time() - min(self._stale_after_seconds, MIN_STALE_SECONDS)
        await self._best_effort(self._store.expire_overdue)
        holds = await self._store.pending(
            stale_before=stale_before,
            limit=self._batch_size,
            max_checks=self._max_checks,
        )
        summary = ReconcileSummary()
        for hold in holds:
            summary.checked += 1
            try:
                await self._reconcile_one(hold, summary)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # one bad task must not stop the pass
                summary.failed += 1
                verbose_proxy_logger.warning(
                    "feelfish: hold reconciliation failed hold=%s model=%s task=%s: %s",
                    hold.id,
                    hold.model,
                    hold.task_id,
                    exc,
                )
                await self._best_effort(lambda: self._store.touch(hold_id=hold.id))
        if summary.checked:
            verbose_proxy_logger.info(
                "feelfish: hold reconciliation %s", summary.as_log_fields()
            )
        return summary

    async def _reconcile_one(self, hold: HoldRecord, summary: ReconcileSummary) -> None:
        deployment = await resolve_feelfish_deployment(self._llm_router, hold.model)
        passthrough = resolve_passthrough_config(deployment, hold.model)
        hold_config = _hold_config_of(passthrough)
        if hold_config is None or not hold.task_id:
            summary.skipped += 1
            await self._best_effort(lambda: self._store.touch(hold_id=hold.id))
            verbose_proxy_logger.warning(
                "feelfish: hold %s (model=%s) cannot be reconciled (hold config=%s task=%s)",
                hold.id,
                hold.model,
                hold_config is not None,
                bool(hold.task_id),
            )
            return
        if not _is_silent_long_enough(hold, hold_config, now=time.time()):
            # The client is still polling on its own schedule; touching the row
            # would push it out of the next window for no reason.
            summary.skipped += 1
            return

        litellm_params: Dict[str, Any] = deployment.get("litellm_params") or {}
        api_base, api_key = resolve_upstream_connection(deployment, self._llm_router)
        status_subpath = hold_config.render_status_subpath(
            task_id=hold.task_id
        ) or hold.status_subpath
        if not status_subpath or not api_key:
            summary.skipped += 1
            await self._best_effort(lambda: self._store.touch(hold_id=hold.id))
            verbose_proxy_logger.warning(
                "feelfish: hold %s (model=%s) has no status subpath to check "
                "(subpath=%s api_key=%s)",
                hold.id,
                hold.model,
                bool(status_subpath),
                bool(api_key),
            )
            return
        try:
            status_url = build_target_url(str(api_base or ""), status_subpath)
        except ValueError as exc:
            summary.skipped += 1
            await self._best_effort(lambda: self._store.touch(hold_id=hold.id))
            verbose_proxy_logger.warning(
                "feelfish: hold %s status subpath is unusable: %s", hold.id, exc
            )
            return

        verbose_proxy_logger.debug(
            "feelfish: reconciling hold=%s task=%s status_url=%s",
            hold.id,
            hold.task_id,
            status_url,
        )
        check = await self._check_status(
            hold=hold,
            hold_config=hold_config,
            status_url=status_url,
            api_key=str(api_key),
            auth=resolve_auth(litellm_params, hold.model),
            extra_headers=litellm_params.get("extra_headers"),
        )
        if check.failed:
            summary.released += 1
            await self._store.abandon(hold_id=hold.id)
            verbose_proxy_logger.info(
                "feelfish: hold %s released (task failed upstream: %s)",
                hold.id,
                check.detail,
            )
            return
        if not check.finished:
            summary.pending += 1
            await self._best_effort(lambda: self._store.touch(hold_id=hold.id))
            return

        billing_config = resolve_billing_config(deployment, self._llm_router, hold.model)
        billing = evaluate_billing(
            billing_config, BillingContext(response_body=check.payload)
        )
        cost = billing.cost
        if cost <= 0:
            # The task finished but the response carried no usage. Charge what was
            # pre-authorized (that is the number the user consented to) instead of
            # turning a finished task into a free one.
            cost = hold.amount_usd
            verbose_proxy_logger.warning(
                "feelfish: reconciled task finished without usage; charging the "
                "pre-authorized estimate hold=%s model=%s estimate=%.6f billing_missing=%s",
                hold.id,
                hold.model,
                cost,
                billing.missing_required,
            )
        if not await self._store.claim(
            hold_id=hold.id, from_statuses=(HOLD_ACTIVE,)
        ):
            # Somebody else (the client's terminal poll, or another worker) owns
            # this charge already.
            summary.skipped += 1
            return

        try:
            call_id = await self._charge(
                hold=hold,
                cost=cost,
                billing=billing,
                status_url=status_url,
                status_subpath=status_subpath,
                status_code=check.status_code,
            )
        except ChargeUncertain as exc:
            # The spend may already be written: keep `settling` (nobody re-claims
            # it, the row stays counted until the TTL) and make the mismatch loud
            # enough to reconcile by hand.
            verbose_proxy_logger.error(
                "feelfish: reconciled charge for hold=%s task=%s is uncertain, "
                "left in settling: %s",
                hold.id,
                hold.task_id,
                exc,
            )
            summary.failed += 1
            return
        except Exception:
            # Failed before the spend was handed over: hand the hold back so a later
            # pass — or the client's own terminal poll — can still charge it.
            await self._best_effort(lambda: self._store.release_claim(hold_id=hold.id))
            raise
        summary.charged += 1
        summary.charged_usd += cost
        await self._complete(
            hold_id=hold.id,
            cost=cost,
            grace_seconds=hold_config.settle_grace_seconds,
            spend_request_id=call_id,
        )
        verbose_proxy_logger.info(
            "feelfish: reconciled charge hold=%s model=%s task=%s usd=%.6f",
            hold.id,
            hold.model,
            hold.task_id,
            cost,
        )

    # -- upstream status ---------------------------------------------------- #

    async def _check_status(
        self,
        *,
        hold: HoldRecord,
        hold_config: HoldConfig,
        status_url: str,
        api_key: str,
        auth: Any,
        extra_headers: Optional[Dict[str, Any]],
    ) -> _CheckResult:
        request = build_status_request(
            url=status_url, api_key=api_key, auth=auth, extra_headers=extra_headers
        )
        try:
            response = await self._http_client.send(
                request.build(
                    self._http_client, timeout=STATUS_REQUEST_TIMEOUT_SECONDS
                ),
                stream=True,
                follow_redirects=False,
            )
        except httpx.HTTPError as exc:
            return _CheckResult(
                finished=False, failed=False, detail=f"transport: {exc}"
            )

        try:
            status_code = response.status_code
            if status_code in set(hold_config.terminal_http_statuses):
                return _CheckResult(
                    finished=False,
                    failed=True,
                    status_code=status_code,
                    detail=f"HTTP {status_code}",
                )
            if status_code >= 400:
                # 401/403 mean our credential or URL is wrong; 5xx means the
                # provider is having a bad minute. None of those say anything
                # about the task, so retry later.
                return _CheckResult(
                    finished=False,
                    failed=False,
                    status_code=status_code,
                    detail=f"HTTP {status_code}",
                )
            body = await _read_body_bounded(response)
        finally:
            await _close_quietly(response)

        payload = _parse_json(body)
        if payload is None:
            return _CheckResult(
                finished=False,
                failed=False,
                status_code=status_code,
                detail="non-JSON status body",
            )
        if is_terminal_status(
            payload, hold_config.failure_status_path, hold_config.failure_status_values
        ):
            return _CheckResult(
                finished=False,
                failed=True,
                payload=payload,
                status_code=status_code,
                detail="terminal failure status",
            )
        if is_terminal_status(
            payload, hold_config.success_status_path, hold_config.success_status_values
        ):
            return _CheckResult(
                finished=True, failed=False, payload=payload, status_code=status_code
            )
        return _CheckResult(
            finished=False, failed=False, payload=payload, status_code=status_code
        )

    # -- charging ----------------------------------------------------------- #

    async def _charge(
        self,
        *,
        hold: HoldRecord,
        cost: float,
        billing: BillingResult,
        status_url: str,
        status_subpath: str,
        status_code: Optional[int],
    ) -> str:
        """
        Record one reconciled charge through the normal spend pipeline.

        The request object is a stand-in: the spend pipeline only reads its URL,
        method and headers (to attribute the charge), and this request was issued
        by the gateway, not by a client.
        """
        # Key lookup is side-effect free: a failure here cannot have written a
        # charge, so the caller may safely hand the hold back.
        user_api_key_dict = await self._load_key(hold.token)
        call_id = str(uuid.uuid4())
        now = datetime.now()
        record = SpendRecord(
            model=hold.model,
            cost=cost,
            billing=billing,
            # `proxy_server_request` must stay empty: there is no client request
            # behind a reconciled charge, and the upstream body is never logged.
            request=SimpleNamespace(url=status_url, method="GET", headers={}),
            user_api_key_dict=user_api_key_dict,
            request_body={},
            response_status=status_code or 200,
            stream=False,
            call_id=call_id,
            start_time=now,
            end_time=now,
            extra_breakdown={"reconciled": True},
            task_id=hold.task_id,
            status_subpath=status_subpath,
        )
        try:
            await self._recorder(record)
        except Exception as exc:
            # From here on the charge may or may not be in the database.
            raise ChargeUncertain(str(exc)) from exc
        return call_id

    async def _complete(
        self,
        *,
        hold_id: str,
        cost: float,
        grace_seconds: int,
        spend_request_id: str,
    ) -> None:
        """
        Close the ledger row after the charge was written.

        Retried: leaving the row in ``settling`` would let the next pass charge the
        same task again, while the charge itself already landed.
        """
        last_error: Optional[Exception] = None
        for attempt in range(COMPLETE_RETRIES):
            try:
                await self._store.complete(
                    hold_id=hold_id,
                    charged_usd=cost,
                    grace_seconds=grace_seconds,
                    spend_request_id=spend_request_id,
                )
                return
            except Exception as exc:  # pragma: no cover - DB hiccup
                last_error = exc
                await asyncio.sleep(0.2 * (attempt + 1))
        verbose_proxy_logger.error(
            "feelfish: settled hold %s could not be closed after charge %s: %s",
            hold_id,
            spend_request_id,
            last_error,
        )

    async def _load_key(self, token: str) -> Any:
        loader = self._key_loader
        if loader is None:
            loader = _load_key_from_proxy
        return await loader(token)

    async def _best_effort(self, action: Callable[[], Any]) -> None:
        try:
            await action()
        except Exception as exc:  # pragma: no cover - bookkeeping only
            verbose_proxy_logger.debug("feelfish: hold bookkeeping failed: %s", exc)


def _is_silent_long_enough(
    hold: HoldRecord, hold_config: HoldConfig, *, now: float
) -> bool:
    """Whether the polling client has been quiet for this model's threshold."""
    last_seen = hold.last_activity_at or hold.created_at
    return last_seen <= now - hold_config.reconcile_after_seconds


def _hold_config_of(passthrough: PassthroughConfig) -> Optional[HoldConfig]:
    preauthorize = passthrough.preauthorize
    if preauthorize is None or preauthorize.hold is None:
        return None
    return preauthorize.hold.to_hold_config()


async def _read_body_bounded(response: httpx.Response) -> bytes:
    chunks: List[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > MAX_STATUS_BODY_BYTES:
            break
        chunks.append(chunk)
    return b"".join(chunks)


async def _close_quietly(response: httpx.Response) -> None:
    try:
        await response.aclose()
    except Exception:  # pragma: no cover - closing is best effort
        pass


def _parse_json(body: bytes) -> Optional[Any]:
    if not body:
        return None
    try:
        import orjson

        return orjson.loads(body)
    except Exception:
        return None


async def _load_key_from_proxy(token: str) -> Any:
    """
    Production key lookup: the same object the auth path hands to the spend
    pipeline. Imported lazily because ``proxy_server`` imports this package.
    """
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        raise RuntimeError(
            "no database connected; cannot attribute a reconciled charge"
        )

    from litellm.proxy.auth.auth_checks import get_key_object

    key_object = await get_key_object(
        hashed_token=token,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )
    if not getattr(key_object, "api_key", None):
        # The spend pipeline reads `api_key` for the hash it attributes to.
        key_object.api_key = token
    return key_object


__all__ = [
    "ChargeUncertain",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_INTERVAL_SECONDS",
    "DEFAULT_MAX_CHECKS",
    "DEFAULT_STALE_AFTER_SECONDS",
    "HoldReconciler",
    "ReconcileSummary",
]
