"""
Server-side credit holds — "pre-deduction" for expensive pass-through models.

Why holds
---------

The balance check alone cannot stop concurrent overspend: two submits can both
read ``spend`` before either charge lands (and spend itself is written in
batches, ~1 minute), so N in-flight requests can each pass and the platform pays
upstream N times while only one of them was affordable.

A hold fixes that: before forwarding a billable submit, the gateway **reserves**
the estimated cost against the key. The reservation is visible to every other
request (the balance query subtracts active holds), so concurrent submits are
serialized by arithmetic instead of by client goodwill. The reservation is then
settled when the task reports back: the real charge happens through the normal
``response_field_pricing`` path, and the hold stops counting shortly after (the
grace window covers the ~1 minute spend-write lag). A hold that is never settled
expires by TTL.

Storage
-------

Holds live in a dedicated Postgres table (created idempotently at first use, no
Prisma migration needed — the gateway's DB user is the same one that applies
schema updates). The reserve path runs in a transaction that locks the key row
(``SELECT ... FOR UPDATE``), so the read-check-write is atomic across workers.

Everything here is best-effort *except* the reserve decision: a reservation that
cannot be persisted must not silently degrade into "no protection" when the
deployment asks for holds (``require_hold``), otherwise the guarantee disappears
exactly when the database is stressed.
"""

import asyncio
import logging
import math
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

HOLD_TABLE = "LiteLLM_FeelfishHold"
_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HoldConfig:
    """``passthrough.preauthorize.hold`` — pre-deduction settings for one model."""

    # How long a reservation may stay active without ever being settled. Video
    # jobs normally report back in minutes; 2 hours is a safety net, not a plan.
    ttl_seconds: int = 7200
    # After a successful settle the hold keeps counting for this long, covering
    # the delay before the real spend reaches the database.
    settle_grace_seconds: int = 120
    # Where the submit response carries the upstream task id (authoritative
    # correlation key for settling).
    submit_task_id_path: str = "output.task_id"
    # Which part of the poll URL carries the same task id.
    poll_task_id_regex: str = r"/tasks/(?P<task_id>[^/?#]+)"
    # Optional terminal-failure marker, so a failed job releases its hold
    # immediately instead of waiting for the TTL.
    failure_status_path: Optional[str] = None
    failure_status_values: Tuple[str, ...] = ()
    # Terminal HTTP statuses of a poll that mean "this task will never report
    # again" (e.g. 404 after the upstream expired the task). They release the
    # hold immediately instead of waiting for the TTL.
    terminal_http_statuses: Tuple[int, ...] = (404, 410)
    # When holds cannot be persisted (DB down / table missing), refuse the
    # request instead of pretending it is protected.
    require_hold: bool = True


@dataclass(frozen=True)
class HoldDecision:
    allowed: bool
    # ``None`` when the key has no budget (nothing to reserve) or on rejection.
    hold_id: Optional[str]
    required_cost: float
    # ``max_budget - spend - active holds``; ``None`` when unlimited.
    remaining: Optional[float]
    # ``no_budget_limit`` / ``insufficient_credits`` / ``store_unavailable``.
    reason: Optional[str] = None


class HoldStore(Protocol):
    """The reservation backend. Implementations must be safe under concurrency."""

    async def reserve(
        self,
        *,
        token: str,
        model: str,
        amount_usd: float,
        config: HoldConfig,
        overdraft_allowance: float = 0.0,
    ) -> HoldDecision: ...

    async def attach_task(self, *, hold_id: str, task_id: str) -> None: ...

    async def release(self, *, hold_id: str) -> None: ...

    async def settle(
        self, *, token: str, task_id: str, grace_seconds: int
    ) -> None: ...

    async def settle_hold(self, *, hold_id: str, grace_seconds: int) -> None: ...


class InMemoryHoldStore:
    """
    Process-local store: tests, and a **single-process** fallback.

    It is deliberately not used as a silent fallback in production: with several
    uvicorn workers each process would keep its own ledger, which is exactly the
    concurrency hole holds exist to close.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._balances: Dict[str, Tuple[Optional[float], float]] = {}
        self._holds: Dict[str, Dict[str, Any]] = {}

    def seed_balance(
        self, token: str, *, max_budget: Optional[float], spend: float
    ) -> None:
        self._balances[token] = (max_budget, spend)

    def _held(self, token: str) -> float:
        now = time.time()
        total = 0.0
        for hold in self._holds.values():
            # `settled` still counts during its grace window (the real spend has
            # not necessarily reached the database yet); `released` never does.
            if hold["token"] != token or hold["status"] not in ("active", "settled"):
                continue
            if hold["expires_at"] <= now:
                continue
            released_at = hold.get("released_at")
            if released_at is not None and released_at <= now:
                continue
            total += hold["amount_usd"]
        return total

    async def reserve(
        self,
        *,
        token: str,
        model: str,
        amount_usd: float,
        config: HoldConfig,
        overdraft_allowance: float = 0.0,
    ) -> HoldDecision:
        async with self._lock:
            if token not in self._balances:
                # Unknown account: never treat it as "unlimited". The production
                # path is the DB store; this store only exists for tests and for
                # a single-process deployment that seeded its accounts.
                return HoldDecision(
                    allowed=False,
                    hold_id=None,
                    required_cost=amount_usd,
                    remaining=None,
                    reason="store_unavailable",
                )
            max_budget, spend = self._balances[token]
            if max_budget is None:
                # FeelFish credits always live on the key's max_budget. A hold
                # enabled for an unlimited key protects nothing: say so loudly.
                _logger.warning(
                    "feelfish: hold configured but key has no max_budget (model=%s); "
                    "concurrency is NOT protected for this key",
                    model,
                )
                return HoldDecision(
                    allowed=True,
                    hold_id=None,
                    required_cost=amount_usd,
                    remaining=None,
                    reason="no_budget_limit",
                )
            remaining = max_budget - spend - self._held(token)
            if remaining + overdraft_allowance < amount_usd:
                return HoldDecision(
                    allowed=False,
                    hold_id=None,
                    required_cost=amount_usd,
                    remaining=remaining,
                    reason="insufficient_credits",
                )
            hold_id = str(uuid.uuid4())
            self._holds[hold_id] = {
                "token": token,
                "model": model,
                "amount_usd": amount_usd,
                "status": "active",
                "expires_at": time.time() + config.ttl_seconds,
                "released_at": None,
                "task_id": None,
            }
            return HoldDecision(
                allowed=True,
                hold_id=hold_id,
                required_cost=amount_usd,
                remaining=remaining,
            )

    async def attach_task(self, *, hold_id: str, task_id: str) -> None:
        async with self._lock:
            hold = self._holds.get(hold_id)
            if hold is not None:
                hold["task_id"] = task_id

    async def release(self, *, hold_id: str) -> None:
        async with self._lock:
            hold = self._holds.get(hold_id)
            if hold is not None and hold["status"] == "active":
                hold["status"] = "released"
                hold["released_at"] = time.time()

    async def settle_hold(self, *, hold_id: str, grace_seconds: int) -> None:
        async with self._lock:
            hold = self._holds.get(hold_id)
            if hold is not None and hold["status"] == "active":
                hold["status"] = "settled"
                hold["released_at"] = time.time() + grace_seconds

    async def settle(self, *, token: str, task_id: str, grace_seconds: int) -> None:
        async with self._lock:
            for hold in self._holds.values():
                if (
                    hold["token"] == token
                    and hold.get("task_id") == task_id
                    and hold["status"] == "active"
                ):
                    hold["status"] = "settled"
                    hold["released_at"] = time.time() + grace_seconds


class DbHoldStore:
    """Postgres-backed holds (atomic across workers)."""

    def __init__(self, prisma_client: Any) -> None:
        self._prisma = prisma_client
        self._schema_ready = False
        self._schema_lock = asyncio.Lock()

    # -- schema ------------------------------------------------------------- #

    async def _ensure_schema(self) -> None:
        if self._schema_ready:
            return
        async with self._schema_lock:
            if self._schema_ready:
                return
            db = self._prisma.db
            # One statement: concurrent workers can both run it safely. The
            # unique constraint is inline on purpose — Postgres treats NULLs as
            # distinct, so a hold without a task id does not collide, and there
            # is no second DDL statement to race on.
            try:
                await db.execute_raw(
                    f'CREATE TABLE IF NOT EXISTS "{HOLD_TABLE}" ('
                    '"id" TEXT PRIMARY KEY, '
                    '"token" TEXT NOT NULL, '
                    '"model" TEXT NOT NULL, '
                    '"task_id" TEXT, '
                    '"amount_usd" DOUBLE PRECISION NOT NULL, '
                    '"status" TEXT NOT NULL, '
                    '"created_at" TIMESTAMPTZ NOT NULL DEFAULT now(), '
                    '"expires_at" TIMESTAMPTZ NOT NULL, '
                    '"released_at" TIMESTAMPTZ, '
                    'UNIQUE ("token", "task_id")'
                    ")"
                )
            except Exception as exc:
                # `CREATE TABLE IF NOT EXISTS` is not concurrency-safe in
                # Postgres (two workers can race on the type/catalog unique
                # index). If the table is there now, the race was harmless.
                if not await self._table_exists():
                    raise
                _logger.debug("feelfish: hold table created by another worker: %s", exc)
            try:
                await db.execute_raw(
                    f'CREATE INDEX IF NOT EXISTS "idx_feelfish_hold_token" '
                    f'ON "{HOLD_TABLE}" ("token", "status")'
                )
            except Exception as exc:  # concurrent create: harmless, the index exists
                _logger.debug("feelfish: hold index creation skipped: %s", exc)
            self._schema_ready = True

    async def _table_exists(self) -> bool:
        try:
            rows = await self._prisma.db.query_raw(
                "SELECT to_regclass($1) AS \"name\"", f'"{HOLD_TABLE}"'
            )
        except Exception:
            return False
        return bool(rows and rows[0].get("name"))

    async def _purge_expired(self) -> None:
        """Best-effort cleanup: old rows are never read again, so just drop them."""
        try:
            await self._prisma.db.execute_raw(
                f'DELETE FROM "{HOLD_TABLE}" WHERE "expires_at" < now() - interval \'7 days\''
            )
        except Exception:
            pass

    # -- reserve ------------------------------------------------------------ #

    async def reserve(
        self,
        *,
        token: str,
        model: str,
        amount_usd: float,
        config: HoldConfig,
        overdraft_allowance: float = 0.0,
    ) -> HoldDecision:
        await self._ensure_schema()
        hold_id = str(uuid.uuid4())
        async with self._prisma.db.tx() as tx:
            rows = await tx.query_raw(
                'SELECT "max_budget", "spend" FROM "LiteLLM_VerificationToken" '
                'WHERE "token" = $1 FOR UPDATE',
                token,
            )
            if not rows:
                # No virtual-key row for this token: master key / JWT / internal
                # caller. There is no per-key budget to reserve against, and
                # blocking it would break admin and smoke traffic.
                return HoldDecision(
                    allowed=True,
                    hold_id=None,
                    required_cost=amount_usd,
                    remaining=None,
                    reason="no_key",
                )
            row = rows[0]
            max_budget = _optional_float(row.get("max_budget"))
            spend = _optional_float(row.get("spend")) or 0.0
            if max_budget is None:
                # FeelFish credits always live on the key's max_budget. A hold
                # enabled for an unlimited key protects nothing: say so loudly.
                _logger.warning(
                    "feelfish: hold configured but key has no max_budget (model=%s); "
                    "concurrency is NOT protected for this key",
                    model,
                )
                return HoldDecision(
                    allowed=True,
                    hold_id=None,
                    required_cost=amount_usd,
                    remaining=None,
                    reason="no_budget_limit",
                )
            held_rows = await tx.query_raw(
                f'SELECT COALESCE(SUM("amount_usd"), 0) AS "held" FROM "{HOLD_TABLE}" '
                "WHERE \"token\" = $1 AND \"status\" IN ('active', 'settled') "
                'AND "expires_at" > now() '
                'AND ("released_at" IS NULL OR "released_at" > now())',
                token,
            )
            held = _optional_float(held_rows[0].get("held")) if held_rows else 0.0
            remaining = max_budget - spend - (held or 0.0)
            if remaining + overdraft_allowance < amount_usd:
                return HoldDecision(
                    allowed=False,
                    hold_id=None,
                    required_cost=amount_usd,
                    remaining=remaining,
                    reason="insufficient_credits",
                )
            await tx.execute_raw(
                f'INSERT INTO "{HOLD_TABLE}" '
                '("id", "token", "model", "amount_usd", "status", "expires_at") '
                "VALUES ($1, $2, $3, $4, 'active', now() + make_interval(secs => $5))",
                hold_id,
                token,
                model,
                amount_usd,
                float(config.ttl_seconds),
            )
        if uuid.uuid4().int % 100 == 0:
            await self._purge_expired()
        return HoldDecision(
            allowed=True,
            hold_id=hold_id,
            required_cost=amount_usd,
            remaining=remaining,
        )

    async def attach_task(self, *, hold_id: str, task_id: str) -> None:
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET "task_id" = $2 '
            'WHERE "id" = $1 AND "status" = \'active\'',
            hold_id,
            task_id,
        )

    async def release(self, *, hold_id: str) -> None:
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET "status" = \'released\', "released_at" = now() '
            'WHERE "id" = $1 AND "status" = \'active\'',
            hold_id,
        )

    async def settle_hold(self, *, hold_id: str, grace_seconds: int) -> None:
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET "status" = \'settled\', '
            '"released_at" = now() + make_interval(secs => $2) '
            'WHERE "id" = $1 AND "status" = \'active\'',
            hold_id,
            float(grace_seconds),
        )

    async def settle(self, *, token: str, task_id: str, grace_seconds: int) -> None:
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET "status" = \'settled\', '
            '"released_at" = now() + make_interval(secs => $3) '
            'WHERE "token" = $1 AND "task_id" = $2 AND "status" = \'active\'',
            token,
            task_id,
            float(grace_seconds),
        )


def _optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def extract_task_id(payload: Any, path: str) -> Optional[str]:
    """Read a task id from a submit response using the configured dot path."""
    from .field_path import lookup

    value = lookup(payload, path)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return str(int(value)) if float(value).is_integer() else str(value)
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return None


__all__ = [
    "DbHoldStore",
    "HOLD_TABLE",
    "HoldConfig",
    "HoldDecision",
    "HoldStore",
    "InMemoryHoldStore",
    "extract_task_id",
]
