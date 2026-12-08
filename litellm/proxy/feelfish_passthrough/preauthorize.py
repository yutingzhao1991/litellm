"""
Pre-flight budget guard for billable pass-through calls.

Why this module exists
----------------------

LiteLLM enforces a virtual key's ``max_budget`` by comparing the *already spent*
amount with the budget. That check cannot know what the current request will
cost, so one expensive request can push ``spend`` past ``max_budget`` by its full
price. For chat completions the overshoot is pennies (output tokens are bounded);
for video generation a single request is dollars, and a batch of them is real
money the platform has already paid upstream.

The files this guard protects are **asynchronous**: the submit response carries
only a task id, and the billable response arrives minutes later on a poll. So a
"check before forwarding" alone is enough only if no second billable request can
be submitted while the first one is still in flight — the client serializes those
(see the desktop Host media service), and this guard enforces the balance floor.

Estimation is deliberately **request-parameter driven** (duration, resolution,
...) so a user who asks for a cheaper/smaller video is not blocked by the
worst-case price of the most expensive one. Every rule is data, not a vendor
branch: the same additive ``field × unit_price`` engine used for response pricing
is evaluated against the request body here.

Safety rules:

- An unresolved **required** rule means the estimate is unreliable → fall back to
  ``max_cost`` (the declared worst case), never to 0.
- An estimate above ``max_cost`` is a config bug: use the *estimate* (more
  conservative), never silently lower it.
- No usable estimate at all → ``max_cost``.
- ``max_cost`` is therefore the hard ceiling: the request is allowed only when
  ``remaining + overdraft_allowance >= cost``.

The module is stdlib-only on purpose: the pure decision logic is unit tested
without the proxy, httpx or the database.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .field_path import lookup


@dataclass(frozen=True)
class PreauthorizeRule:
    """One ``request field × unit_price`` term of the pre-flight estimate."""

    path: str
    unit_price: float
    scale: float = 1.0
    unit: str = ""
    # A required rule that cannot be resolved makes the whole estimate fall back
    # to ``max_cost`` (the request cannot be proven cheap).
    required: bool = True
    # Conditional tier: the rule only contributes when the request field at
    # ``when_path`` matches. Used for resolution tiers (720p base + 1080p
    # surcharge) without inventing a vendor-specific branch.
    when_path: Optional[str] = None
    when_values: Tuple[str, ...] = ()
    when_regex: Optional[str] = None


@dataclass(frozen=True)
class PreauthorizeConfig:
    """Deployment-level ``passthrough.preauthorize`` block (already validated)."""

    max_cost: float
    rules: Tuple[PreauthorizeRule, ...] = ()
    overdraft_allowance: float = 0.0
    # Only these HTTP methods are billable submits. Polls are usually GET and
    # must never be blocked (they are how the already-paid task reports itself).
    methods: Tuple[str, ...] = ("POST",)


@dataclass(frozen=True)
class PreauthorizeRuleResult:
    rule: PreauthorizeRule
    value: Optional[float]
    matched: bool
    skipped: bool
    cost: float

    def to_breakdown(self) -> Dict[str, Any]:
        return {
            "path": self.rule.path,
            "value": self.value,
            "unit": self.rule.unit,
            "unit_price": self.rule.unit_price,
            "scale": self.rule.scale,
            "matched": self.matched,
            "skipped": self.skipped,
            "cost": self.cost,
        }


@dataclass(frozen=True)
class PreauthorizeDecision:
    allowed: bool
    # Cost the caller must be able to afford. Not the price charged here — the
    # real charge still comes from the response (``response_field_pricing``).
    required_cost: float
    # ``None`` when the key has no budget configured (unlimited).
    remaining: Optional[float]
    # ``rules`` / ``max_cost`` / ``skipped``.
    source: str
    # ``method_not_billable`` / ``no_budget_limit`` / ``insufficient_credits``.
    reason: Optional[str] = None
    rules: Tuple[PreauthorizeRuleResult, ...] = field(default_factory=tuple)

    def to_breakdown(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "required_cost": self.required_cost,
            "remaining": self.remaining,
            "source": self.source,
            "reason": self.reason,
            "rules": [result.to_breakdown() for result in self.rules],
        }


def _as_finite_number(value: Any) -> Optional[float]:
    """Accept numbers and numeric strings; reject bools, NaN, infinities."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(number):
        return None
    return number


def _matches_when(rule: PreauthorizeRule, request_body: Any) -> bool:
    """Conditional rule: ``True`` when the tier predicate matches (or has none)."""
    if not rule.when_path:
        return True
    raw = lookup(request_body, rule.when_path)
    if raw is None:
        # Cannot determine the tier: skip the conditional term. The base rule
        # (unconditional) still contributes; upstream defaults to the base tier
        # when the field is absent, so this is not an under-estimate.
        return False
    values = raw if isinstance(raw, list) else [raw]
    for value in values:
        text = str(value).strip()
        if rule.when_values and text.lower() in {
            candidate.strip().lower() for candidate in rule.when_values
        }:
            return True
        if rule.when_regex:
            try:
                if re.fullmatch(rule.when_regex, text) is not None:
                    return True
            except re.error:
                # A bad regex is a config error; fail closed for this rule so it
                # does not silently discount the estimate.
                return False
    return False


def estimate_request_cost(
    config: PreauthorizeConfig, request_body: Any
) -> Tuple[float, str, Tuple[PreauthorizeRuleResult, ...]]:
    """
    Estimate what one request may cost from its **own parameters**.

    Returns ``(cost, source, breakdown)`` where ``source`` is ``rules`` when the
    parameters resolved, ``max_cost`` when they did not (or produced nothing).
    """
    results: List[PreauthorizeRuleResult] = []
    total = 0.0
    resolved_any = False
    unresolved_required = False

    for rule in config.rules:
        if not _matches_when(rule, request_body):
            results.append(
                PreauthorizeRuleResult(
                    rule=rule, value=None, matched=False, skipped=True, cost=0.0
                )
            )
            continue
        raw = lookup(request_body, rule.path)
        value = _as_finite_number(raw)
        if value is None or value <= 0:
            if rule.required:
                unresolved_required = True
            results.append(
                PreauthorizeRuleResult(
                    rule=rule, value=None, matched=False, skipped=False, cost=0.0
                )
            )
            continue
        cost = value * rule.unit_price * rule.scale
        total += cost
        resolved_any = True
        results.append(
            PreauthorizeRuleResult(
                rule=rule, value=value, matched=True, skipped=False, cost=cost
            )
        )

    if unresolved_required or not resolved_any or total <= 0:
        return config.max_cost, "max_cost", tuple(results)
    # Never lower an estimate that exceeds the configured ceiling: ``max_cost``
    # exists to catch config drift, not to cap the guard.
    return total, "rules", tuple(results)


def evaluate_preauthorize(
    config: Optional[PreauthorizeConfig],
    *,
    method: str,
    request_body: Any,
    spend: Optional[float] = None,
    max_budget: Optional[float] = None,
) -> PreauthorizeDecision:
    """
    Decide whether one request may be forwarded to the (paid) upstream.

    ``allowed`` is ``False`` only when the key has a finite budget and the
    remaining budget (plus the configured allowance) cannot cover the estimate.
    """
    if config is None:
        return PreauthorizeDecision(
            allowed=True, required_cost=0.0, remaining=None, source="skipped",
            reason="not_configured",
        )

    normalized_method = (method or "").strip().upper()
    if normalized_method not in {item.upper() for item in config.methods}:
        return PreauthorizeDecision(
            allowed=True, required_cost=0.0, remaining=None, source="skipped",
            reason="method_not_billable",
        )

    required_cost, source, results = estimate_request_cost(config, request_body)

    if max_budget is None:
        return PreauthorizeDecision(
            allowed=True,
            required_cost=required_cost,
            remaining=None,
            source=source,
            reason="no_budget_limit",
            rules=results,
        )

    spend_value = _as_finite_number(spend) or 0.0
    budget_value = _as_finite_number(max_budget) or 0.0
    remaining = budget_value - spend_value
    allowed = remaining + config.overdraft_allowance >= required_cost
    return PreauthorizeDecision(
        allowed=allowed,
        required_cost=required_cost,
        remaining=remaining,
        source=source,
        reason=None if allowed else "insufficient_credits",
        rules=results,
    )


__all__ = [
    "PreauthorizeConfig",
    "PreauthorizeDecision",
    "PreauthorizeRule",
    "PreauthorizeRuleResult",
    "estimate_request_cost",
    "evaluate_preauthorize",
]
