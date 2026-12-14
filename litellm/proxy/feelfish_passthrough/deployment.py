"""
Deployment resolution for the FeelFish pass-through provider.

One place that turns a model name from the URL path into everything the request
path and the reconciliation worker both need:

- the deployment (``litellm_params`` / ``model_info``),
- the billing config (``response_field_pricing``, deployment block first, cost map
  as the fallback),
- the passthrough config (credential forwarding, timeouts, pre-authorization),
- the upstream connection (``api_base`` + credential) and its auth style.

Keeping this here (instead of inside ``route.py``) is what lets
``reconcile.py`` settle a hold without importing the HTTP handler.
"""

import re
from typing import Any, Dict, Optional, Tuple

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import ProxyException

from .config import (
    RESPONSE_FIELD_PRICING_KEY,
    BillingConfig,
    PassthroughConfig,
    UpstreamAuth,
    cost_map_field_pricing,
    parse_billing_config,
    resolve_field_pricing,
    resolve_passthrough_config as config_passthrough_config,
)
from .precharge import HoldConfig
from .spend import FEELFISH_PROVIDER


async def resolve_feelfish_deployment(
    llm_router: Any, model_name: str
) -> Dict[str, Any]:
    """The deployment bound to ``model_name``, or a ProxyException (400/500)."""
    if not model_name:
        raise _invalid_request("A feelfish model name is required in the path", "model")
    if llm_router is None:
        raise ProxyException(
            message="LLM router is not configured on this proxy",
            type="feelfish_config_error",
            param=None,
            code=500,
        )
    try:
        deployment = await llm_router.async_get_available_deployment_for_pass_through(
            model=model_name, request_kwargs={}
        )
    except Exception as exc:
        raise _invalid_request(
            f"Model '{model_name}' is not available for pass-through: {exc}", "model"
        ) from exc

    if not deployment:
        raise _invalid_request(
            f"Model '{model_name}' is not configured for pass-through", "model"
        )

    litellm_params: Dict[str, Any] = deployment.get("litellm_params") or {}
    if litellm_params.get("custom_llm_provider") != FEELFISH_PROVIDER:
        raise _invalid_request(
            f"Model '{model_name}' is not a {FEELFISH_PROVIDER} pass-through model",
            "model",
        )
    return deployment


def resolve_billing_config(
    deployment: Dict[str, Any], llm_router: Any, model_name: str
) -> BillingConfig:
    raw = resolve_field_pricing(deployment)
    if raw is None:
        raw = merged_model_info(deployment, llm_router).get(RESPONSE_FIELD_PRICING_KEY)
    if raw is None:
        raw = cost_map_field_pricing((deployment.get("litellm_params") or {}).get("model"))
    try:
        return parse_billing_config(raw)
    except ValueError as exc:
        raise ProxyException(
            message=f"Model '{model_name}' has invalid response_field_pricing: {exc}",
            type="feelfish_config_error",
            param=None,
            code=500,
        ) from exc


def resolve_passthrough_config(
    deployment: Dict[str, Any], model_name: str
) -> PassthroughConfig:
    try:
        return config_passthrough_config(deployment)
    except ValueError as exc:
        raise ProxyException(
            message=f"Model '{model_name}' has invalid passthrough config: {exc}",
            type="feelfish_config_error",
            param=None,
            code=500,
        ) from exc


def resolve_auth(litellm_params: Dict[str, Any], model_name: str) -> UpstreamAuth:
    try:
        return UpstreamAuth.parse(litellm_params.get("auth_style"))
    except ValueError as exc:
        raise ProxyException(
            message=f"Model '{model_name}' has invalid auth_style: {exc}",
            type="feelfish_config_error",
            param=None,
            code=500,
        ) from exc


def resolve_upstream_connection(
    deployment: Dict[str, Any], llm_router: Any
) -> Tuple[Optional[str], Optional[str]]:
    """
    Resolve the upstream ``api_base`` and credential for a deployment.

    Besides a literal ``api_key``/``api_base``, deployments may reference a named
    credential (``litellm_credential_name``); the router resolves those, so ask it
    before giving up.
    """
    litellm_params: Dict[str, Any] = deployment.get("litellm_params") or {}
    api_base = litellm_params.get("api_base")
    api_key = resolve_api_key(litellm_params)

    if api_base and api_key:
        return str(api_base), api_key

    model_id = (deployment.get("model_info") or {}).get("id")
    if llm_router is None or not model_id:
        return (str(api_base) if api_base else None), api_key

    # `get_deployment_credentials_with_provider` also resolves
    # `litellm_credential_name`; plain `get_deployment_credentials` does not.
    resolver = getattr(
        llm_router, "get_deployment_credentials_with_provider", None
    ) or getattr(llm_router, "get_deployment_credentials", None)
    credentials: Dict[str, Any] = {}
    if resolver is not None:
        try:
            credentials = resolver(model_id=model_id) or {}
        except Exception as exc:  # pragma: no cover - lookup is best effort
            verbose_proxy_logger.debug("feelfish: credential lookup failed: %s", exc)
            credentials = {}

    resolved_api_base = api_base or credentials.get("api_base")
    resolved_api_key = api_key or credentials.get("api_key")
    if isinstance(resolved_api_key, str) and resolved_api_key.startswith("os.environ/"):
        resolved_api_key = resolve_api_key({"api_key": resolved_api_key})

    credential_name = litellm_params.get("litellm_credential_name")
    if credential_name and not resolved_api_key:
        # Fail closed: an unauthenticated request upstream would be a silent
        # misconfiguration (and usually an upstream 401).
        raise ProxyException(
            message=(
                f"Credential '{credential_name}' could not be resolved for this "
                "feelfish deployment"
            ),
            type="feelfish_config_error",
            param=None,
            code=500,
        )

    return (
        str(resolved_api_base) if resolved_api_base else None,
        str(resolved_api_key) if resolved_api_key else None,
    )


def resolve_api_key(litellm_params: Dict[str, Any]) -> Optional[str]:
    raw = litellm_params.get("api_key")
    if raw is None:
        return None
    value = str(raw)
    if value.startswith("os.environ/"):
        from litellm.secret_managers.main import get_secret_str

        return get_secret_str(value.replace("os.environ/", "", 1))
    return value


def merged_model_info(deployment: Dict[str, Any], llm_router: Any) -> Dict[str, Any]:
    """
    Deployment model info merged with the model cost map entry.

    Deployment values win (the engine treats ``response_field_pricing`` as a
    whole-block override); the cost map only fills gaps.
    """
    model_info = dict(deployment.get("model_info") or {})
    litellm_params: Dict[str, Any] = deployment.get("litellm_params") or {}
    model_id = model_info.get("id")
    model_name = litellm_params.get("model")
    if llm_router is not None and model_id and model_name:
        try:
            merged = llm_router.get_deployment_model_info(
                model_id=model_id, model_name=model_name
            )
        except Exception as exc:  # pragma: no cover - router lookup is best effort
            verbose_proxy_logger.debug("feelfish: model info merge failed: %s", exc)
            merged = None
        if merged:
            return {
                **merged,
                **{key: value for key, value in model_info.items() if value is not None},
            }
    return model_info


def poll_task_id_from_path(path: str, hold_config: HoldConfig) -> Optional[str]:
    """
    The upstream task id carried by a status-poll path, if this path is a poll.

    The deployment declares the shape (``poll_task_id_regex``), so "is this a
    poll?" is answered in exactly one place: the request path, the billing lock,
    and the auth budget exemption all agree.
    """
    try:
        match = re.search(hold_config.poll_task_id_regex, path or "")
    except re.error:
        return None
    if match is None:
        return None
    value = match.groupdict().get("task_id")
    return value.strip() if isinstance(value, str) and value.strip() else None


async def is_feelfish_poll_request(request: Any, model: Optional[str], llm_router: Any) -> bool:
    """
    Whether this request is a status poll of an already-submitted media task.

    Such a request costs nothing by itself (the charge lands on the *terminal*
    response of the task that upstream already ran), so the auth layer must not
    reject it for an exhausted key budget: doing so would lose both the artifact
    the user paid for upstream and the charge we owe ourselves.
    """
    path = str(getattr(getattr(request, "url", None), "path", "") or "")
    if not path.startswith("/feelfish/") or not model or llm_router is None:
        return False
    try:
        deployment = await resolve_feelfish_deployment(llm_router, model)
        passthrough = resolve_passthrough_config(deployment, model)
    except Exception:
        return False
    hold = getattr(passthrough.preauthorize, "hold", None)
    if hold is None:
        return False
    return poll_task_id_from_path(path, hold.to_hold_config()) is not None


def _invalid_request(message: str, param: Optional[str]) -> ProxyException:
    return ProxyException(
        message=message, type="invalid_request_error", param=param, code=400
    )


__all__ = [
    "is_feelfish_poll_request",
    "merged_model_info",
    "poll_task_id_from_path",
    "resolve_api_key",
    "resolve_auth",
    "resolve_billing_config",
    "resolve_feelfish_deployment",
    "resolve_passthrough_config",
    "resolve_upstream_connection",
]
