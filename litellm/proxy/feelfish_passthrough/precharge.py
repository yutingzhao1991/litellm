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
serialized by arithmetic instead of by client goodwill.

A hold is also the **charge ledger** for one asynchronous task. Asynchronous
providers bill on the terminal status poll, which is issued by the *client* — if
that client disappears (app closed, crash, network loss, cancellation) nobody
would ever report the cost. Two things therefore live on the hold row:

- ``status_subpath`` + ``last_activity_at``: which path the client polled (for
  diagnostics only — reconciliation always uses the deployment's declared
  template) and when we last heard from it (see ``reconcile.py``);
- ``claim``: exactly one caller may turn a hold into a charge. The client's
  terminal poll and the reconciler race on this, and a duplicated terminal poll
  can no longer charge twice.

Lifecycle::

    active ──claim──> settling ──complete──> settled   (charged_usd = cost)
       │                  │
       │                  └──complete(0)──> settled   (terminal failure, nothing to charge)
       ├──abandon────────> released                   (4xx/3xx: upstream never accepted)
       └──TTL────────────> expired                    (no terminal report ever came)

Only ``active`` / ``settling`` / ``settled`` count against the key's balance, and
only until ``expires_at`` / ``released_at`` pass. ``released`` and ``expired``
never count.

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
from typing import Any, Dict, Iterable, List, Optional, Protocol, Tuple

HOLD_TABLE = "LiteLLM_FeelfishHold"
_logger = logging.getLogger(__name__)

HOLD_ACTIVE = "active"
HOLD_SETTLING = "settling"
HOLD_SETTLED = "settled"
HOLD_RELEASED = "released"
HOLD_EXPIRED = "expired"
#: A charge was attempted but its outcome is unknown (spend write raised, or the
#: worker died between claim and completion). It is never retried — retrying could
#: bill twice — and it stops counting when the TTL passes, like any other row.
HOLD_UNCERTAIN = "uncertain"

#: Statuses that still occupy the key's balance (subject to the time bounds).
COUNTED_STATUSES: Tuple[str, ...] = (HOLD_ACTIVE, HOLD_SETTLING, HOLD_SETTLED)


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
    # Optional success marker: it lets the reconciler tell "still running" from
    # "finished, but the response carried no usage" (the latter is charged at the
    # pre-authorized amount instead of silently becoming free).
    success_status_path: Optional[str] = None
    success_status_values: Tuple[str, ...] = ()
    # Terminal HTTP statuses of a poll that mean "this task will never report
    # again" (e.g. 404 after the upstream expired the task). They release the
    # hold immediately instead of waiting for the TTL.
    terminal_http_statuses: Tuple[int, ...] = (404, 410)
    # When holds cannot be persisted (DB down / table missing), refuse the
    # request instead of pretending it is protected.
    require_hold: bool = True
    # Upstream status subpath, rendered with ``{task_id}`` (e.g.
    # ``/api/v1/tasks/{task_id}``) and joined with the deployment ``api_base``.
    # Required when a hold is declared (see ``config.PreauthorizeHoldConfig``):
    # it is the only address reconciliation can trust.
    status_subpath_template: Optional[str] = None
    # A hold is reconciled once the client has been silent for this long. Keep it
    # above the in-client poll interval so a healthy run is never interfered with.
    reconcile_after_seconds: int = 90

    def render_status_subpath(self, *, task_id: str) -> Optional[str]:
        """The upstream status subpath declared for this model, if any."""
        if not self.status_subpath_template:
            return None
        rendered = self.status_subpath_template.replace("{task_id}", task_id).strip()
        return rendered or None


@dataclass(frozen=True)
class HoldRecord:
    """One reservation row (timestamps are epoch seconds for store portability)."""

    id: str
    token: str
    model: str
    amount_usd: float
    status: str
    created_at: float
    expires_at: float
    released_at: Optional[float] = None
    task_id: Optional[str] = None
    status_subpath: Optional[str] = None
    last_activity_at: Optional[float] = None
    check_count: int = 0
    charged_usd: Optional[float] = None
    #: Silence this hold requires before reconciliation (copied from the deployment
    #: at reserve time, so per-model tuning needs no config lookup per pass).
    reconcile_after_seconds: int = 90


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

    async def attach_task(
        self, *, hold_id: str, task_id: str, status_subpath: Optional[str] = None
    ) -> None: ...

    async def note_poll(
        self, *, token: str, task_id: str, status_subpath: Optional[str] = None
    ) -> None: ...

    async def find(self, *, token: str, task_id: str) -> Optional[HoldRecord]: ...

    async def claim(
        self, *, hold_id: str, from_statuses: Iterable[str] = (HOLD_ACTIVE,)
    ) -> bool: ...

    async def complete(
        self,
        *,
        hold_id: str,
        charged_usd: Optional[float],
        grace_seconds: int,
        spend_request_id: Optional[str] = None,
        result_url: Optional[str] = None,
    ) -> None: ...

    async def abandon(self, *, hold_id: str) -> None: ...

    async def release_claim(self, *, hold_id: str) -> None: ...

    async def expire_overdue(self) -> int: ...

    async def touch(self, *, hold_id: str) -> None: ...

    async def pending(self, *, limit: int, max_checks: int) -> List[HoldRecord]: ...


def _now() -> float:
    return time.time()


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

    def set_spend(self, token: str, spend: float) -> None:
        """Test helper: pretend the real spend reached the database."""
        max_budget, _ = self._balances.get(token, (None, 0.0))
        self._balances[token] = (max_budget, spend)

    def _held(self, token: str) -> float:
        now = _now()
        total = 0.0
        for hold in self._holds.values():
            if hold["token"] != token or hold["status"] not in COUNTED_STATUSES:
                continue
            if hold["expires_at"] <= now:
                continue
            released_at = hold.get("released_at")
            if released_at is not None and released_at <= now:
                continue
            total += hold["amount_usd"]
        return total

    def holds(self) -> List[HoldRecord]:
        """Test helper: every hold, oldest first."""
        return [
            _record_from_mapping(hold)
            for hold in sorted(self._holds.values(), key=lambda item: item["created_at"])
        ]

    def age_hold(self, hold_id: str, seconds: float) -> None:
        """Test helper: pretend the hold (and its client's last poll) is older."""
        hold = self._holds.get(hold_id)
        if hold is None:
            return
        hold["created_at"] = hold["created_at"] - seconds
        hold["expires_at"] = hold["expires_at"] - seconds
        if hold.get("last_activity_at") is not None:
            hold["last_activity_at"] = hold["last_activity_at"] - seconds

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
            created_at = _now()
            self._holds[hold_id] = {
                "id": hold_id,
                "token": token,
                "model": model,
                "amount_usd": amount_usd,
                "status": HOLD_ACTIVE,
                "created_at": created_at,
                "expires_at": created_at + config.ttl_seconds,
                "released_at": None,
                "task_id": None,
                "status_subpath": None,
                "last_activity_at": created_at,
                "check_count": 0,
                "charged_usd": None,
                "reconcile_after_seconds": int(config.reconcile_after_seconds),
            }
            return HoldDecision(
                allowed=True,
                hold_id=hold_id,
                required_cost=amount_usd,
                remaining=remaining,
            )

    async def attach_task(
        self, *, hold_id: str, task_id: str, status_subpath: Optional[str] = None
    ) -> None:
        async with self._lock:
            hold = self._holds.get(hold_id)
            if hold is None:
                return
            hold["task_id"] = task_id
            if status_subpath:
                hold["status_subpath"] = status_subpath
            hold["last_activity_at"] = _now()

    async def note_poll(
        self, *, token: str, task_id: str, status_subpath: Optional[str] = None
    ) -> None:
        async with self._lock:
            for hold in self._holds.values():
                if hold["token"] != token or hold.get("task_id") != task_id:
                    continue
                if hold["status"] not in (HOLD_ACTIVE, HOLD_SETTLING):
                    continue
                if status_subpath and not hold.get("status_subpath"):
                    hold["status_subpath"] = status_subpath
                hold["last_activity_at"] = _now()

    async def find(self, *, token: str, task_id: str) -> Optional[HoldRecord]:
        async with self._lock:
            for hold in self._holds.values():
                if hold["token"] == token and hold.get("task_id") == task_id:
                    return _record_from_mapping(hold)
            return None

    async def claim(
        self, *, hold_id: str, from_statuses: Iterable[str] = (HOLD_ACTIVE,)
    ) -> bool:
        allowed = tuple(from_statuses)
        async with self._lock:
            hold = self._holds.get(hold_id)
            if hold is None or hold["status"] not in allowed:
                return False
            hold["status"] = HOLD_SETTLING
            hold["last_activity_at"] = _now()
            return True

    async def complete(
        self,
        *,
        hold_id: str,
        charged_usd: Optional[float],
        grace_seconds: int,
        spend_request_id: Optional[str] = None,
        result_url: Optional[str] = None,
    ) -> None:
        async with self._lock:
            hold = self._holds.get(hold_id)
            if hold is None or hold["status"] not in (HOLD_ACTIVE, HOLD_SETTLING):
                return
            now = _now()
            hold["status"] = HOLD_SETTLED
            hold["charged_usd"] = charged_usd
            hold["released_at"] = now + grace_seconds
            hold["last_activity_at"] = now
            if spend_request_id:
                hold["spend_request_id"] = spend_request_id
            if result_url:
                hold["result_url"] = result_url

    async def abandon(self, *, hold_id: str) -> None:
        # Only `active`: a `settling` row belongs to the caller that claimed it, and
        # releasing it here would let a second observer free the row mid-charge.
        async with self._lock:
            hold = self._holds.get(hold_id)
            if hold is None or hold["status"] != HOLD_ACTIVE:
                return
            now = _now()
            hold["status"] = HOLD_RELEASED
            hold["released_at"] = now
            hold["last_activity_at"] = now

    async def release_claim(self, *, hold_id: str) -> None:
        """Undo a claim whose charge could not be written (settling → active)."""
        async with self._lock:
            hold = self._holds.get(hold_id)
            if hold is None or hold["status"] != HOLD_SETTLING:
                return
            hold["status"] = HOLD_ACTIVE
            hold["last_activity_at"] = _now()

    async def expire_overdue(self) -> int:
        """Close rows whose TTL passed (audit only; they stop counting by time)."""
        now = _now()
        closed = 0
        async with self._lock:
            for hold in self._holds.values():
                if hold["expires_at"] > now:
                    continue
                if hold["status"] == HOLD_ACTIVE:
                    hold["status"] = HOLD_EXPIRED
                    hold["released_at"] = now
                    closed += 1
                elif hold["status"] == HOLD_SETTLING:
                    # Claimed, never completed: the charge outcome is unknown.
                    hold["status"] = HOLD_UNCERTAIN
                    hold["released_at"] = now
                    closed += 1
        return closed

    async def touch(self, *, hold_id: str) -> None:
        async with self._lock:
            hold = self._holds.get(hold_id)
            if hold is not None:
                hold["check_count"] = int(hold.get("check_count") or 0) + 1
                hold["last_activity_at"] = _now()

    async def pending(self, *, limit: int, max_checks: int) -> List[HoldRecord]:
        async with self._lock:
            now = _now()
            stale = [
                hold
                for hold in self._holds.values()
                if hold["status"] == HOLD_ACTIVE
                and hold.get("task_id")
                and hold["expires_at"] > now
                and (hold.get("last_activity_at") or hold["created_at"])
                <= now - int(hold.get("reconcile_after_seconds") or 90)
                and int(hold.get("check_count") or 0) < max_checks
            ]
            stale.sort(key=lambda item: item.get("last_activity_at") or item["created_at"])
            return [_record_from_mapping(hold) for hold in stale[:limit]]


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
                    '"status_subpath" TEXT, '
                    '"last_activity_at" TIMESTAMPTZ NOT NULL DEFAULT now(), '
                    '"check_count" INTEGER NOT NULL DEFAULT 0, '
                    '"charged_usd" DOUBLE PRECISION, '
                    '"charged_at" TIMESTAMPTZ, '
                    '"spend_request_id" TEXT, '
                    '"result_url" TEXT, '
                    '"reconcile_after_seconds" INTEGER NOT NULL DEFAULT 90, '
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
            # Columns added after the first deployments: reconciliation needs to
            # remember where the task can be asked about, and which charge landed.
            for column, ddl in _ADDED_COLUMNS:
                try:
                    await db.execute_raw(
                        f'ALTER TABLE "{HOLD_TABLE}" ADD COLUMN IF NOT EXISTS {ddl}'
                    )
                except Exception as exc:  # concurrent ALTER: harmless
                    _logger.debug(
                        "feelfish: hold column %s already present: %s", column, exc
                    )
            try:
                await db.execute_raw(
                    f'CREATE INDEX IF NOT EXISTS "idx_feelfish_hold_token" '
                    f'ON "{HOLD_TABLE}" ("token", "status")'
                )
                await db.execute_raw(
                    f'CREATE INDEX IF NOT EXISTS "idx_feelfish_hold_pending" '
                    f'ON "{HOLD_TABLE}" ("status", "last_activity_at")'
                )
            except Exception as exc:  # concurrent create: harmless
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
                'WHERE "token" = $1 AND "status" = ANY($2::text[]) '
                'AND "expires_at" > now() '
                'AND ("released_at" IS NULL OR "released_at" > now())',
                token,
                list(COUNTED_STATUSES),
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
                '("id", "token", "model", "amount_usd", "status", "expires_at", '
                '"reconcile_after_seconds") '
                "VALUES ($1, $2, $3, $4, 'active', now() + make_interval(secs => $5), $6)",
                hold_id,
                token,
                model,
                amount_usd,
                float(config.ttl_seconds),
                int(config.reconcile_after_seconds),
            )
        if uuid.uuid4().int % 100 == 0:
            await self._purge_expired()
        return HoldDecision(
            allowed=True,
            hold_id=hold_id,
            required_cost=amount_usd,
            remaining=remaining,
        )

    async def attach_task(
        self, *, hold_id: str, task_id: str, status_subpath: Optional[str] = None
    ) -> None:
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET "task_id" = $2, '
            '"status_subpath" = COALESCE("status_subpath", $3), '
            '"last_activity_at" = now() '
            'WHERE "id" = $1 AND "status" IN (\'active\', \'settling\')',
            hold_id,
            task_id,
            status_subpath,
        )

    async def note_poll(
        self, *, token: str, task_id: str, status_subpath: Optional[str] = None
    ) -> None:
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET '
            '"status_subpath" = COALESCE("status_subpath", $3), '
            '"last_activity_at" = now() '
            'WHERE "token" = $1 AND "task_id" = $2 '
            'AND "status" IN (\'active\', \'settling\')',
            token,
            task_id,
            status_subpath,
        )

    async def find(self, *, token: str, task_id: str) -> Optional[HoldRecord]:
        rows = await self._prisma.db.query_raw(
            f'SELECT * FROM "{HOLD_TABLE}" WHERE "token" = $1 AND "task_id" = $2 '
            "ORDER BY \"created_at\" DESC LIMIT 1",
            token,
            task_id,
        )
        if not rows:
            return None
        return _record_from_mapping(rows[0])

    async def claim(
        self, *, hold_id: str, from_statuses: Iterable[str] = (HOLD_ACTIVE,)
    ) -> bool:
        rows = await self._prisma.db.query_raw(
            f'UPDATE "{HOLD_TABLE}" SET "status" = \'settling\', '
            '"last_activity_at" = now() '
            # No `expires_at` filter on purpose: the TTL bounds how long a hold
            # *reserves* balance, not whether a task that finished later may be
            # charged. A terminal poll after the TTL must still settle.
            'WHERE "id" = $1 AND "status" = ANY($2::text[]) '
            'RETURNING "id"',
            hold_id,
            list(from_statuses),
        )
        return bool(rows)

    async def complete(
        self,
        *,
        hold_id: str,
        charged_usd: Optional[float],
        grace_seconds: int,
        spend_request_id: Optional[str] = None,
        result_url: Optional[str] = None,
    ) -> None:
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET "status" = \'settled\', '
            '"charged_usd" = $2, '
            '"charged_at" = CASE WHEN $2 > 0 THEN now() ELSE "charged_at" END, '
            '"released_at" = now() + make_interval(secs => $3), '
            '"spend_request_id" = COALESCE($4, "spend_request_id"), '
            '"result_url" = COALESCE($5, "result_url"), '
            '"last_activity_at" = now() '
            'WHERE "id" = $1 AND "status" IN (\'active\', \'settling\')',
            hold_id,
            charged_usd,
            float(grace_seconds),
            spend_request_id,
            result_url,
        )

    async def abandon(self, *, hold_id: str) -> None:
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET "status" = \'released\', "released_at" = now(), '
            '"last_activity_at" = now() '
            'WHERE "id" = $1 AND "status" = \'active\'',
            hold_id,
        )

    async def release_claim(self, *, hold_id: str) -> None:
        """Undo a claim whose charge could not be written (settling → active)."""
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET "status" = \'active\', "last_activity_at" = now() '
            'WHERE "id" = $1 AND "status" = \'settling\'',
            hold_id,
        )

    async def expire_overdue(self) -> int:
        """
        Mark holds past their TTL as expired.

        TTL already excludes them from the balance arithmetic, so this is audit
        bookkeeping: without it the table keeps rows that look "active forever"
        and any status-based monitoring is wrong.
        """
        rows = await self._prisma.db.query_raw(
            f'UPDATE "{HOLD_TABLE}" SET '
            '"status" = CASE WHEN "status" = \'settling\' THEN \'uncertain\' ELSE \'expired\' END, '
            '"released_at" = now() '
            # `settling` past its TTL means the charge outcome was never confirmed
            # (worker crash / spend write raised): `uncertain`, never retried.
            'WHERE "status" IN (\'active\', \'settling\') AND "expires_at" <= now() '
            'RETURNING "id"'
        )
        return len(rows or [])

    async def touch(self, *, hold_id: str) -> None:
        await self._prisma.db.execute_raw(
            f'UPDATE "{HOLD_TABLE}" SET "check_count" = "check_count" + 1, '
            '"last_activity_at" = now() WHERE "id" = $1',
            hold_id,
        )

    async def pending(
        self, *, limit: int, max_checks: int
    ) -> List[HoldRecord]:
        await self._ensure_schema()
        rows = await self._prisma.db.query_raw(
            f'SELECT * FROM "{HOLD_TABLE}" '
            'WHERE "status" = \'active\' '
            'AND "task_id" IS NOT NULL '
            'AND "expires_at" > now() '
            # Per-row threshold: the model's own `reconcile_after_seconds`, so a
            # stricter model is never queued behind a more patient one.
            'AND "last_activity_at" <= now() - make_interval(secs => "reconcile_after_seconds") '
            'AND "check_count" < $1 '
            'ORDER BY "last_activity_at" LIMIT $2',
            int(max_checks),
            int(limit),
        )
        return [_record_from_mapping(row) for row in rows or []]


#: Columns added after the table first shipped (idempotent, additive only).
_ADDED_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("status_subpath", '"status_subpath" TEXT'),
    ("last_activity_at", '"last_activity_at" TIMESTAMPTZ NOT NULL DEFAULT now()'),
    ("check_count", '"check_count" INTEGER NOT NULL DEFAULT 0'),
    ("charged_usd", '"charged_usd" DOUBLE PRECISION'),
    ("charged_at", '"charged_at" TIMESTAMPTZ'),
    ("spend_request_id", '"spend_request_id" TEXT'),
    ("result_url", '"result_url" TEXT'),
    (
        "reconcile_after_seconds",
        '"reconcile_after_seconds" INTEGER NOT NULL DEFAULT 90',
    ),
)


def _record_from_mapping(row: Dict[str, Any]) -> HoldRecord:
    return HoldRecord(
        id=str(row.get("id")),
        token=str(row.get("token")),
        model=str(row.get("model") or ""),
        amount_usd=float(row.get("amount_usd") or 0.0),
        status=str(row.get("status") or ""),
        created_at=_epoch(row.get("created_at")),
        expires_at=_epoch(row.get("expires_at")),
        released_at=_optional_epoch(row.get("released_at")),
        task_id=row.get("task_id"),
        status_subpath=row.get("status_subpath"),
        last_activity_at=_optional_epoch(row.get("last_activity_at")),
        check_count=int(row.get("check_count") or 0),
        charged_usd=_optional_float(row.get("charged_usd")),
        reconcile_after_seconds=int(row.get("reconcile_after_seconds") or 90),
    )


def _epoch(value: Any) -> float:
    optional = _optional_epoch(value)
    return optional if optional is not None else 0.0


def _optional_epoch(value: Any) -> Optional[float]:
    if value is None:
        return None
    timestamp = getattr(value, "timestamp", None)
    if callable(timestamp):
        try:
            return float(timestamp())
        except Exception:
            return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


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


def is_terminal_status(
    payload: Any, path: Optional[str], values: Tuple[str, ...]
) -> bool:
    """
    Whether ``payload`` carries one of the configured terminal status markers.

    Used for both directions: a *failure* marker releases the hold immediately,
    a *success* marker tells reconciliation "finished" (and lets the charge fall
    back to the pre-authorized amount when the response has no usage).
    """
    if not path or not values:
        return False
    from .field_path import lookup

    value = lookup(payload, path)
    if value is None:
        return False
    text = str(value).strip().lower()
    return text in {item.strip().lower() for item in values}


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
    "COUNTED_STATUSES",
    "DbHoldStore",
    "HOLD_ACTIVE",
    "HOLD_EXPIRED",
    "HOLD_RELEASED",
    "HOLD_SETTLED",
    "HOLD_SETTLING",
    "HOLD_TABLE",
    "HOLD_UNCERTAIN",
    "HoldConfig",
    "HoldDecision",
    "HoldRecord",
    "HoldStore",
    "InMemoryHoldStore",
    "extract_task_id",
]
