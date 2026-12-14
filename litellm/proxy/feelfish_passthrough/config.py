"""
Configuration models for the FeelFish pass-through provider.

Two independent configuration blocks:

- ``PassthroughConfig`` / ``UpstreamAuth`` live on the deployment
  (``litellm_params``) and describe *how* to talk to the upstream.
- ``BillingConfig`` describes *how to price* a response and may be declared
  either on the deployment (``model_info`` / ``litellm_params``) or in the
  model cost map served through ``LITELLM_MODEL_COST_MAP_URL``.

Billing config resolution is intentionally "whole block wins": if the
deployment declares ``response_field_pricing``, the cost map entry for the same
model is ignored entirely (LiteLLM's own ``_update_dictionary`` only does a
shallow merge, which would silently mix rule lists).
"""

import math
import re
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

import litellm
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .preauthorize import PreauthorizeConfig, PreauthorizeRule
from .precharge import HoldConfig

RESPONSE_FIELD_PRICING_KEY = "response_field_pricing"

DEFAULT_STREAM_BILLING_BUFFER_BYTES = 262144


class FieldSource(str, Enum):
    """Where a billing rule reads its value from."""

    RESPONSE_BODY = "response_body"
    RESPONSE_TEXT = "response_text"
    RESPONSE_HEADERS = "response_headers"
    REQUEST_BODY = "request_body"


class Aggregate(str, Enum):
    """How to collapse multiple values (wildcards / NDJSON lines)."""

    FIRST = "first"
    LAST = "last"
    SUM = "sum"
    MIN = "min"
    MAX = "max"
    COUNT = "count"


class Transform(str, Enum):
    """Value normalization applied after aggregation."""

    NONE = "none"
    CHARACTERS = "characters"
    CHARACTERS_NO_SPACE = "characters_no_space"
    BYTES = "bytes"
    MS_TO_SECONDS = "ms_to_seconds"
    COUNT_ITEMS = "count_items"
    TRUTHY = "truthy"


class MissingPolicy(str, Enum):
    """What to do when a required rule has no value."""

    FALLBACK = "fallback"
    ZERO = "zero"


class AuthStyle(str, Enum):
    """How the upstream credential is injected."""

    BEARER = "bearer"
    HEADER = "header"
    QUERY = "query"
    BASIC = "basic"
    NONE = "none"


class BillingRule(BaseModel):
    """One ``field x unit_price`` term of a response-field pricing config."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    from_: FieldSource = Field(default=FieldSource.RESPONSE_BODY, alias="from")
    path: str
    aggregate: Aggregate = Aggregate.FIRST
    transform: Transform = Transform.NONE
    scale: float = 1.0
    unit: Optional[str] = None
    unit_price: float = 0.0
    required: bool = False
    # Conditional pricing (resolution tiers, quality tiers, ...): the rule only
    # applies when the *request* field matches. Non-matching rules contribute 0
    # and are marked ``skipped`` — they must not trigger the required/fallback
    # chain, because "this tier was not requested" is not "pricing broke".
    when_from: FieldSource = FieldSource.REQUEST_BODY
    when_path: Optional[str] = None
    when_values: List[str] = Field(default_factory=list)
    when_regex: Optional[str] = None
    # What to do when the ``when`` field is absent: ``skip`` (default; the base
    # rule or another tier is authoritative) or ``fallback`` (treat the estimate
    # as unresolved so the fallback chain prices it — the safe choice for
    # exhaustive tier lists such as 480P/720P/1080P).
    when_missing: str = "skip"

    @field_validator("path")
    @classmethod
    def _path_not_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("billing rule 'path' must be a non-empty string")
        return value.strip()

    @field_validator("when_path")
    @classmethod
    def _when_path_not_empty(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not value.strip():
            raise ValueError("when_path must be a non-empty string")
        return value.strip()

    @field_validator("when_regex")
    @classmethod
    def _valid_when_regex(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"when_regex is not a valid regular expression: {exc}") from exc
        return value

    @field_validator("when_missing")
    @classmethod
    def _when_missing_policy(cls, value: str) -> str:
        if value not in ("skip", "fallback"):
            raise ValueError("when_missing must be 'skip' or 'fallback'")
        return value

    @model_validator(mode="after")
    def _when_needs_a_predicate(self) -> "BillingRule":
        if self.when_path and not self.when_values and not self.when_regex:
            raise ValueError("a billing rule with when_path needs when_values or when_regex")
        return self

    @field_validator("scale", "unit_price")
    @classmethod
    def _non_negative(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        if value < 0:
            raise ValueError("must be >= 0")
        return value


class BillingConfig(BaseModel):
    """Response-field pricing for one model."""

    model_config = ConfigDict(extra="forbid")

    rules: List[BillingRule] = Field(min_length=1)
    fallback: List[BillingRule] = Field(default_factory=list)
    on_missing: MissingPolicy = MissingPolicy.FALLBACK
    multiplier: float = 1.0
    min_cost: float = 0.0
    cost_per_request: float = 0.0
    bill_on_error: bool = False
    expose_breakdown: bool = False
    buffer_stream_bytes: int = DEFAULT_STREAM_BILLING_BUFFER_BYTES

    @field_validator("multiplier", "min_cost", "cost_per_request")
    @classmethod
    def _non_negative(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        if value < 0:
            raise ValueError("must be >= 0")
        return value

    @field_validator("buffer_stream_bytes")
    @classmethod
    def _positive_buffer(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("buffer_stream_bytes must be > 0")
        return value


class PreauthorizeRuleConfig(BaseModel):
    """
    One ``request field x unit_price`` term of the pre-flight estimate.

    Mirrors :class:`preauthorize.PreauthorizeRule`, but with validation so a
    broken deployment config is rejected at resolution time instead of silently
    discounting every request to 0.
    """

    model_config = ConfigDict(extra="forbid")

    path: str
    unit_price: float
    scale: float = 1.0
    unit: Optional[str] = None
    required: bool = True
    when_from: FieldSource = FieldSource.REQUEST_BODY
    when_path: Optional[str] = None
    when_values: List[str] = Field(default_factory=list)
    when_regex: Optional[str] = None
    # What to do when the ``when`` field is absent: ``skip`` (default; the base
    # rule or another tier is authoritative) or ``fallback`` (treat the estimate
    # as unresolved so the fallback chain prices it — the safe choice for
    # exhaustive tier lists such as 480P/720P/1080P).
    when_missing: str = "skip"

    @field_validator("path", "when_path")
    @classmethod
    def _non_empty_string(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not value.strip():
            raise ValueError("path must be a non-empty string")
        return value.strip()

    @field_validator("unit_price", "scale")
    @classmethod
    def _non_negative(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        if value < 0:
            raise ValueError("must be >= 0")
        return value

    @field_validator("when_regex")
    @classmethod
    def _valid_regex(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"when_regex is not a valid regular expression: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _conditional_rule_needs_a_predicate(self) -> "PreauthorizeRuleConfig":
        # A conditional rule without a predicate would be silently dropped
        # (contributing 0 to every estimate) — reject it at config time instead.
        if self.when_path and not self.when_values and not self.when_regex:
            raise ValueError("a rule with when_path needs when_values or when_regex")
        return self


class PreauthorizeHoldConfig(BaseModel):
    """
    Server-side pre-deduction for one model.

    Present = reserve the estimated cost before forwarding and settle it when the
    task reports back. Absent = only the (cheaper, weaker) floor check runs.
    """

    model_config = ConfigDict(extra="forbid")

    ttl_seconds: int = 7200
    settle_grace_seconds: int = 120
    submit_task_id_path: str = "output.task_id"
    poll_task_id_regex: str = r"/tasks/(?P<task_id>[^/?#]+)"
    failure_status_path: Optional[str] = None
    failure_status_values: List[str] = Field(default_factory=list)
    # Success marker: tells the reconciler that a finished task is finished even
    # when the response carries no usage (that case is charged at the
    # pre-authorized amount instead of becoming free).
    success_status_path: Optional[str] = None
    success_status_values: List[str] = Field(default_factory=list)
    terminal_http_statuses: List[int] = Field(default_factory=lambda: [404, 410])
    # Upstream status subpath with ``{task_id}``; lets reconciliation ask about a
    # task even when the client died before its first poll.
    status_subpath_template: Optional[str] = None
    # Silence (seconds) after which a hold is considered abandoned by its client.
    reconcile_after_seconds: int = 90
    # Refuse the request when the reservation cannot be persisted: silently
    # skipping the hold would reopen the exact hole it exists to close.
    require_hold: bool = True

    @field_validator("ttl_seconds")
    @classmethod
    def _positive_ttl(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("ttl_seconds must be > 0")
        return value

    @field_validator("settle_grace_seconds")
    @classmethod
    def _non_negative_grace(cls, value: int) -> int:
        if value < 0:
            raise ValueError("settle_grace_seconds must be >= 0")
        return value

    @field_validator("terminal_http_statuses")
    @classmethod
    def _http_statuses(cls, value: List[int]) -> List[int]:
        for status in value:
            if status < 100 or status > 599:
                raise ValueError("terminal_http_statuses must be valid HTTP statuses")
        return value

    @field_validator("submit_task_id_path")
    @classmethod
    def _non_empty_task_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("submit_task_id_path must be a non-empty string")
        return value.strip()

    @field_validator("poll_task_id_regex")
    @classmethod
    def _valid_poll_regex(cls, value: str) -> str:
        try:
            compiled = re.compile(value)
        except re.error as exc:
            raise ValueError(f"poll_task_id_regex is not valid: {exc}") from exc
        if "task_id" not in compiled.groupindex:
            raise ValueError("poll_task_id_regex must capture a named group `task_id`")
        return value

    @field_validator("reconcile_after_seconds")
    @classmethod
    def _positive_reconcile_delay(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("reconcile_after_seconds must be > 0")
        return value

    @field_validator("status_subpath_template")
    @classmethod
    def _subpath_template(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        template = value.strip()
        if not template.startswith("/"):
            raise ValueError("status_subpath_template must start with '/'")
        if "{task_id}" not in template:
            raise ValueError("status_subpath_template must contain {task_id}")
        return template

    @model_validator(mode="after")
    def _failure_values_need_a_path(self) -> "PreauthorizeHoldConfig":
        # Required on purpose: it is the only way to reconcile a task whose client
        # died before its first poll, and a hold that cannot be reconciled is
        # exactly the "generate for free" hole this feature exists to close.
        if not self.status_subpath_template:
            raise ValueError(
                "status_subpath_template is required when hold is enabled "
                '(e.g. "/api/v1/tasks/{task_id}")'
            )
        if self.failure_status_path and not self.failure_status_values:
            raise ValueError("failure_status_path needs failure_status_values")
        if self.failure_status_values and not self.failure_status_path:
            raise ValueError("failure_status_values needs failure_status_path")
        if self.success_status_path and not self.success_status_values:
            raise ValueError("success_status_path needs success_status_values")
        if self.success_status_values and not self.success_status_path:
            raise ValueError("success_status_values needs success_status_path")
        return self

    def to_hold_config(self) -> HoldConfig:
        return HoldConfig(
            ttl_seconds=self.ttl_seconds,
            settle_grace_seconds=self.settle_grace_seconds,
            submit_task_id_path=self.submit_task_id_path,
            poll_task_id_regex=self.poll_task_id_regex,
            failure_status_path=self.failure_status_path,
            failure_status_values=tuple(self.failure_status_values),
            success_status_path=self.success_status_path,
            success_status_values=tuple(self.success_status_values),
            terminal_http_statuses=tuple(self.terminal_http_statuses),
            require_hold=self.require_hold,
            status_subpath_template=self.status_subpath_template,
            reconcile_after_seconds=self.reconcile_after_seconds,
        )


class PreauthorizeConfigModel(BaseModel):
    """
    ``passthrough.preauthorize``: refuse a request whose estimated cost the key
    cannot afford.

    ``max_cost`` is the declared worst-case price of one request for the model
    (the spec ceiling). It doubles as the fallback estimate whenever a required
    request field cannot be resolved — that direction is deliberate: an unknown
    request must be treated as the most expensive one, never as free.
    """

    model_config = ConfigDict(extra="forbid")

    max_cost: float
    rules: List[PreauthorizeRuleConfig] = Field(default_factory=list)
    overdraft_allowance: float = 0.0
    methods: List[str] = Field(default_factory=lambda: ["POST"])
    unmatched_tier: Literal["base", "max_cost"] = "base"
    # Omitted = floor check only (no reservation).
    hold: Optional[PreauthorizeHoldConfig] = None

    @field_validator("max_cost")
    @classmethod
    def _positive_max_cost(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("max_cost must be a finite number > 0")
        return value

    @field_validator("overdraft_allowance")
    @classmethod
    def _non_negative_allowance(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("overdraft_allowance must be a finite number >= 0")
        return value

    @field_validator("methods")
    @classmethod
    def _methods(cls, value: List[str]) -> List[str]:
        methods = [(item or "").strip().upper() for item in value]
        if not methods or any(not item for item in methods):
            raise ValueError("methods must contain at least one HTTP method")
        return methods

    def to_preauthorize_config(self) -> PreauthorizeConfig:
        return PreauthorizeConfig(
            max_cost=self.max_cost,
            overdraft_allowance=self.overdraft_allowance,
            methods=tuple(self.methods),
            unmatched_tier=self.unmatched_tier,
            hold=self.hold.to_hold_config() if self.hold is not None else None,
            rules=tuple(
                PreauthorizeRule(
                    path=rule.path,
                    unit_price=rule.unit_price,
                    scale=rule.scale,
                    unit=rule.unit or "",
                    required=rule.required,
                    when_path=rule.when_path,
                    when_values=tuple(rule.when_values),
                    when_regex=rule.when_regex,
                )
                for rule in self.rules
            ),
        )


class PassthroughConfig(BaseModel):
    """How the incoming request is forwarded to the upstream."""

    model_config = ConfigDict(extra="forbid")

    strip_body_fields: List[str] = Field(default_factory=list)
    forward_headers: List[str] = Field(default_factory=list)
    timeout: Optional[float] = None
    # Optional balance floor check for expensive (non-token-priced) deployments.
    # Absent = current behaviour (no pre-flight check).
    preauthorize: Optional[PreauthorizeConfigModel] = None


class UpstreamAuth(BaseModel):
    """Parsed ``auth_style`` deployment setting."""

    model_config = ConfigDict(extra="forbid")

    style: AuthStyle = AuthStyle.BEARER
    name: Optional[str] = None

    @classmethod
    def parse(cls, raw: Optional[str]) -> "UpstreamAuth":
        value = (raw or "").strip()
        if not value:
            return cls()
        lowered = value.lower()
        if lowered in (AuthStyle.BEARER.value, AuthStyle.BASIC.value, AuthStyle.NONE.value):
            return cls(style=AuthStyle(lowered))
        if lowered.startswith("header:"):
            name = value.split(":", 1)[1].strip()
            if not name:
                raise ValueError("auth_style 'header:' requires a header name")
            return cls(style=AuthStyle.HEADER, name=name)
        if lowered.startswith("query:"):
            name = value.split(":", 1)[1].strip()
            if not name:
                raise ValueError("auth_style 'query:' requires a query parameter name")
            return cls(style=AuthStyle.QUERY, name=name)
        raise ValueError(
            "auth_style must be one of: bearer, basic, none, header:<Name>, query:<Name>"
        )


def parse_billing_config(raw: Any) -> BillingConfig:
    """
    Validate a raw ``response_field_pricing`` block.

    Raises:
        ValueError: when the block is missing or invalid. Callers translate this
            into a startup failure or a per-request fail-closed error.
    """
    if raw is None:
        raise ValueError(f"{RESPONSE_FIELD_PRICING_KEY} is not configured")
    try:
        return BillingConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"invalid {RESPONSE_FIELD_PRICING_KEY}: {exc}") from exc


def resolve_field_pricing(deployment: Dict[str, Any]) -> Any:
    """
    Return the raw ``response_field_pricing`` block for a deployment.

    Precedence: ``model_info`` > ``litellm_params``. The cost map entry is
    merged into the deployment model info by the caller (router lookup), so it
    is already part of ``model_info`` when present.
    """
    for container_key in ("model_info", "litellm_params"):
        container = deployment.get(container_key) or {}
        raw = container.get(RESPONSE_FIELD_PRICING_KEY)
        if raw is not None:
            return raw
    return None


def resolve_passthrough_config(deployment: Dict[str, Any]) -> PassthroughConfig:
    """Parse the deployment ``passthrough`` block (all fields optional)."""
    litellm_params = deployment.get("litellm_params") or {}
    raw = litellm_params.get("passthrough") or {}
    try:
        return PassthroughConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"invalid passthrough config: {exc}") from exc


def cost_map_field_pricing(model: Optional[str]) -> Any:
    """
    Read ``response_field_pricing`` from the model cost map.

    ``get_model_info`` returns the whitelisted ``ModelInfoBase`` built from the
    cost map entry, which now carries this key (see ``_get_model_info_helper``).
    """
    if not model:
        return None
    try:
        model_info = litellm.get_model_info(model=model)
    except Exception:
        return None
    if not isinstance(model_info, dict):
        return None
    return model_info.get(RESPONSE_FIELD_PRICING_KEY)
