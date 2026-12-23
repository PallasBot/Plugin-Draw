"""Small per-draw route metadata; never retain gateway credentials or media."""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import ImageApiBackend

draw_route_observation: ContextVar[dict[str, str | bool] | None] = ContextVar("draw_route_observation", default=None)


def safe_label(value: object, backend: ImageApiBackend) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or (backend.api_key and backend.api_key in value) or "://" in value or "?" in value:
        return None
    return value if len(value) <= 128 else None


def record_draw_attempt(backend: ImageApiBackend, model: str) -> None:
    route = draw_route_observation.get()
    if route is None:
        return
    current = {
        key: value
        for key, raw in (
            ("gateway", backend.label),
            ("provider", backend.provider_id),
            ("model", model),
        )
        if (value := safe_label(raw, backend)) is not None
    }
    if "route_fallback" not in route:
        route.update({f"requested_{key}": value for key, value in current.items()})
        route["route_fallback"] = False
    elif route.get("requested_gateway") != current.get("gateway"):
        route["route_fallback"] = True
    for key in ("gateway", "provider", "model"):
        route.pop(f"last_{key}", None)
    route.update({f"last_{key}": value for key, value in current.items()})


def record_draw_processed(model: object, backend: ImageApiBackend | None) -> None:
    route = draw_route_observation.get()
    if route is None:
        return
    for key in ("gateway", "provider", "model"):
        value = route.get(f"last_{key}")
        if isinstance(value, str):
            route[f"processed_{key}"] = value
        else:
            route.pop(f"processed_{key}", None)
    # Top-level response model is evidence of the model the upstream reported,
    # not a guarantee of its private underlying implementation.
    route.pop("response_model", None)
    if backend is not None and (reported := safe_label(model, backend)) is not None:
        route["response_model"] = reported


def record_draw_delivered() -> None:
    route = draw_route_observation.get()
    if route is None:
        return
    for key in ("gateway", "provider", "model"):
        value = route.get(f"processed_{key}")
        if isinstance(value, str):
            route[f"delivered_{key}"] = value
