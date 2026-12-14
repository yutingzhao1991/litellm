"""
Unit tests for the FeelFish pre-flight budget guard.

Pure functions only: no proxy, no httpx, no database.
"""

import time

import pytest

from litellm.proxy.feelfish_passthrough.config import PreauthorizeConfigModel
from litellm.proxy.feelfish_passthrough.preauthorize import (
    PreauthorizeConfig,
    PreauthorizeRule,
    estimate_request_cost,
    evaluate_preauthorize,
)
from litellm.proxy.feelfish_passthrough.precharge import (
    HoldConfig,
    InMemoryHoldStore,
    extract_task_id,
)


def _config(**overrides):
    payload = {
        "max_cost": 2.4,
        "rules": [
            {"path": "duration", "unit": "second", "unit_price": 0.1, "required": True}
        ],
    }
    payload.update(overrides)
    return PreauthorizeConfigModel.model_validate(payload).to_preauthorize_config()


# --------------------------------------------------------------------------- #
# estimation from request parameters
# --------------------------------------------------------------------------- #


def test_estimate_uses_request_duration():
    cost, source, rules = estimate_request_cost(_config(), {"duration": 6})
    assert source == "rules"
    assert cost == pytest.approx(0.6)
    assert rules[0].value == 6
    assert rules[0].matched is True


def test_resolution_tier_is_an_additive_conditional_rule():
    config = _config(
        rules=[
            {"path": "duration", "unit_price": 0.1, "required": True},
            {
                "path": "duration",
                "unit_price": 0.05,
                "when_path": "resolution",
                "when_values": ["1080p"],
            },
        ]
    )
    low, _source, _rules = estimate_request_cost(config, {"duration": 4, "resolution": "720p"})
    high, _source2, _rules2 = estimate_request_cost(
        config, {"duration": 4, "resolution": "1080p"}
    )
    assert low == pytest.approx(0.4)
    assert high == pytest.approx(0.6)


def test_regex_tier_matches_wildcard_sizes():
    config = _config(
        rules=[
            {"path": "duration", "unit_price": 0.1, "required": True},
            {
                "path": "duration",
                "unit_price": 0.05,
                "when_path": "size",
                "when_regex": r"(?i)^\d+\*1080$",
            },
        ]
    )
    cost, _source, _rules = estimate_request_cost(config, {"duration": 2, "size": "1920*1080"})
    assert cost == pytest.approx(0.3)


def test_unmatched_tier_can_fail_closed_to_max_cost():
    # The tier list is exhaustive (720p/1080p): a value we did not enumerate
    # (portrait size, a new tier) must not be priced at the cheaper tier.
    config = _config(
        unmatched_tier="max_cost",
        rules=[
            {
                "path": "duration",
                "unit_price": 0.1,
                "required": True,
                "when_path": "resolution",
                "when_values": ["720p"],
            },
            {
                "path": "duration",
                "unit_price": 0.15,
                "required": True,
                "when_path": "resolution",
                "when_values": ["1080p"],
            },
        ],
    )
    cost, source, _rules = estimate_request_cost(
        config, {"duration": 2, "resolution": "1080p"}
    )
    assert source == "rules"
    assert cost == pytest.approx(0.3)
    unknown, unknown_source, _unused = estimate_request_cost(
        config, {"duration": 2, "resolution": "1080p-portrait"}
    )
    assert unknown_source == "max_cost"
    assert unknown == pytest.approx(2.4)


def test_unmatched_tier_defaults_to_base_tier():
    config = _config(
        rules=[
            {"path": "duration", "unit_price": 0.1, "required": True},
            {
                "path": "duration",
                "unit_price": 0.05,
                "when_path": "resolution",
                "when_values": ["1080p"],
            },
        ]
    )
    cost, source, _rules = estimate_request_cost(
        config, {"duration": 2, "resolution": "1080p-portrait"}
    )
    assert source == "rules"
    assert cost == pytest.approx(0.2)


def test_missing_tier_field_keeps_base_rule_only():
    config = _config(
        rules=[
            {"path": "duration", "unit_price": 0.1, "required": True},
            {
                "path": "duration",
                "unit_price": 0.05,
                "when_path": "resolution",
                "when_values": ["1080p"],
            },
        ]
    )
    cost, _source, _rules = estimate_request_cost(config, {"duration": 5})
    assert cost == pytest.approx(0.5)


def test_unresolvable_required_field_falls_back_to_max_cost():
    cost, source, rules = estimate_request_cost(_config(), {})
    assert source == "max_cost"
    assert cost == pytest.approx(2.4)
    assert rules[0].matched is False


def test_auto_duration_negative_value_falls_back_to_max_cost():
    # Seedance accepts -1 ("let the model decide"), which is not a usable
    # quantity: treat it as unknown, never as free.
    cost, source, _rules = estimate_request_cost(_config(), {"duration": -1})
    assert source == "max_cost"
    assert cost == pytest.approx(2.4)


def test_numeric_strings_are_accepted():
    cost, source, _rules = estimate_request_cost(_config(), {"duration": "5"})
    assert source == "rules"
    assert cost == pytest.approx(0.5)


def test_estimate_above_ceiling_is_not_silently_capped():
    cost, source, _rules = estimate_request_cost(_config(), {"duration": 1000})
    assert source == "rules"
    assert cost == pytest.approx(100.0)


# --------------------------------------------------------------------------- #
# decision
# --------------------------------------------------------------------------- #


def test_allows_when_remaining_covers_the_estimate():
    decision = evaluate_preauthorize(
        _config(), method="POST", request_body={"duration": 5}, spend=0.1, max_budget=1.0
    )
    assert decision.allowed is True
    assert decision.required_cost == pytest.approx(0.5)
    assert decision.remaining == pytest.approx(0.9)


def test_rejects_when_remaining_is_below_the_estimate():
    decision = evaluate_preauthorize(
        _config(), method="POST", request_body={"duration": 5}, spend=0.9, max_budget=1.0
    )
    assert decision.allowed is False
    assert decision.reason == "insufficient_credits"
    assert decision.remaining == pytest.approx(0.1)


def test_overdraft_allowance_can_let_a_request_through():
    # cost 0.5, remaining 0.1 → the allowance has to be >= 0.4.
    config = _config(overdraft_allowance=0.5)
    decision = evaluate_preauthorize(
        config, method="POST", request_body={"duration": 5}, spend=0.9, max_budget=1.0
    )
    assert decision.allowed is True


def test_no_budget_limit_means_unlimited():
    decision = evaluate_preauthorize(
        _config(), method="POST", request_body={"duration": 5}, spend=99.0, max_budget=None
    )
    assert decision.allowed is True
    assert decision.reason == "no_budget_limit"


def test_polling_methods_are_never_blocked():
    decision = evaluate_preauthorize(
        _config(), method="GET", request_body=None, spend=5.0, max_budget=1.0
    )
    assert decision.allowed is True
    assert decision.reason == "method_not_billable"


def test_missing_config_skips_the_check():
    decision = evaluate_preauthorize(
        None, method="POST", request_body={}, spend=5.0, max_budget=1.0
    )
    assert decision.allowed is True
    assert decision.reason == "not_configured"


def test_non_billable_rule_with_no_rules_uses_max_cost():
    cost, source, _rules = estimate_request_cost(_config(rules=[]), {"duration": 5})
    assert source == "max_cost"
    assert cost == pytest.approx(2.4)


# --------------------------------------------------------------------------- #
# config validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "payload",
    [
        {"max_cost": 0},
        {"max_cost": -1},
        {"max_cost": 1, "overdraft_allowance": -0.1},
        {"max_cost": 1, "methods": []},
        {"max_cost": 1, "rules": [{"path": " ", "unit_price": 1}]},
        {"max_cost": 1, "rules": [{"path": "duration", "unit_price": -1}]},
        {
            "max_cost": 1,
            "rules": [{"path": "duration", "unit_price": 1, "when_regex": "([" }],
        },
        {"max_cost": 1, "unknown_field": True},
        {"max_cost": 1, "unmatched_tier": "whatever"},
    ],
)
def test_invalid_config_is_rejected(payload):
    with pytest.raises(Exception):
        PreauthorizeConfigModel.model_validate(payload)


def test_config_converter_keeps_rule_shape():
    config: PreauthorizeConfig = _config()
    assert isinstance(config.rules[0], PreauthorizeRule)
    assert config.methods == ("POST",)


# --------------------------------------------------------------------------- #
# credit holds (pre-deduction)
# --------------------------------------------------------------------------- #


def _hold_store(max_budget=1.0, spend=0.0):
    store = InMemoryHoldStore()
    store.seed_balance("sk-test", max_budget=max_budget, spend=spend)
    return store


HOLD = HoldConfig(ttl_seconds=600, settle_grace_seconds=0, submit_task_id_path="id")


@pytest.mark.asyncio
async def test_hold_reserves_against_the_same_balance():
    store = _hold_store()
    first = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    assert first.allowed is True and first.hold_id
    # Concurrent submit: the first hold is already visible to the second check.
    second = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    assert second.allowed is False
    assert second.reason == "insufficient_credits"
    assert second.remaining == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_settle_releases_after_grace_and_makes_room_again():
    store = _hold_store()
    first = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    await store.attach_task(hold_id=first.hold_id, task_id="cgt-1")
    assert await store.claim(hold_id=first.hold_id) is True
    await store.complete(
        hold_id=first.hold_id, charged_usd=0.6, grace_seconds=0
    )
    again = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    assert again.allowed is True


@pytest.mark.asyncio
async def test_grace_keeps_the_hold_counted():
    store = _hold_store()
    first = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    await store.attach_task(hold_id=first.hold_id, task_id="cgt-2")
    assert await store.claim(hold_id=first.hold_id) is True
    await store.complete(
        hold_id=first.hold_id, charged_usd=0.6, grace_seconds=300
    )
    blocked = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    assert blocked.allowed is False


@pytest.mark.asyncio
async def test_abandoned_hold_frees_the_reservation():
    store = _hold_store()
    first = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    await store.abandon(hold_id=first.hold_id)
    again = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    assert again.allowed is True


@pytest.mark.asyncio
async def test_only_one_caller_can_claim_a_hold():
    store = _hold_store()
    first = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    await store.attach_task(hold_id=first.hold_id, task_id="cgt-3")
    # The client's terminal poll and the reconciler race on the same task: the
    # claim is the single arbiter, so the second observer cannot charge again.
    assert await store.claim(hold_id=first.hold_id) is True
    assert await store.claim(hold_id=first.hold_id) is False


@pytest.mark.asyncio
async def test_pending_skips_holds_whose_client_is_still_polling():
    store = _hold_store()
    first = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    await store.attach_task(hold_id=first.hold_id, task_id="cgt-4")
    # The hold is fresh: not a reconciliation candidate yet.
    assert await store.pending(limit=10, max_checks=10) == []
    store.age_hold(first.hold_id, 300)
    stale = await store.pending(limit=10, max_checks=10)
    assert [hold.task_id for hold in stale] == ["cgt-4"]


@pytest.mark.asyncio
async def test_hold_never_blocks_an_unlimited_key():
    store = _hold_store(max_budget=None)
    decision = await store.reserve(
        token="sk-test", model="video", amount_usd=999.0, config=HOLD
    )
    assert decision.allowed is True
    assert decision.reason == "no_budget_limit"


@pytest.mark.asyncio
async def test_expired_hold_stops_counting(monkeypatch):
    import litellm.proxy.feelfish_passthrough.precharge as precharge

    store = _hold_store()
    await store.reserve(token="sk-test", model="video", amount_usd=0.6, config=HOLD)
    later = precharge.time.time() + 3600
    monkeypatch.setattr(precharge.time, "time", lambda: later)
    again = await store.reserve(
        token="sk-test", model="video", amount_usd=0.6, config=HOLD
    )
    assert again.allowed is True


def test_extract_task_id_reads_strings_and_numbers():
    assert extract_task_id({"output": {"task_id": "task-1"}}, "output.task_id") == "task-1"
    assert extract_task_id({"id": 123}, "id") == "123"
    assert extract_task_id({"id": 1.5}, "id") == "1.5"
    assert extract_task_id({}, "output.task_id") is None
    assert extract_task_id({"id": "   "}, "id") is None
    assert extract_task_id({"id": {"nested": 1}}, "id") is None


@pytest.mark.asyncio
async def test_unknown_account_is_never_treated_as_unlimited():
    store = InMemoryHoldStore()
    decision = await store.reserve(
        token="never-seeded", model="video", amount_usd=1.0, config=HOLD
    )
    assert decision.allowed is False
    assert decision.reason == "store_unavailable"
