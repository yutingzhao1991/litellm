"""
Unit tests for the FeelFish pre-flight budget guard.

Pure functions only: no proxy, no httpx, no database.
"""

import pytest

from litellm.proxy.feelfish_passthrough.config import PreauthorizeConfigModel
from litellm.proxy.feelfish_passthrough.preauthorize import (
    PreauthorizeConfig,
    PreauthorizeRule,
    estimate_request_cost,
    evaluate_preauthorize,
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
