from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from dubcore.models import (
    ComponentPromotion,
    DeliveryLabel,
    LanguageCode,
    PromotionCapability,
    RequestedRenderRoute,
    ResolvedRenderRoute,
    RoutePromotion,
)

LEGACY_ROUTE_ALIASES: dict[str, ResolvedRenderRoute] = {
    "two_stage": "expressive_vc",
    "direct": "direct_chatterbox",
}

STABLE_ROUTES: frozenset[ResolvedRenderRoute] = frozenset(
    {"expressive_vc", "direct_chatterbox", "two_stage", "direct", "demo"}
)

EXPERIMENTAL_ROUTES: frozenset[ResolvedRenderRoute] = frozenset(
    {"direct_moss_local", "direct_moss_8b"}
)


def normalize_route(route: RequestedRenderRoute) -> ResolvedRenderRoute:
    if route == "auto":
        raise ValueError("auto must be resolved against the promotion registry")
    return LEGACY_ROUTE_ALIASES.get(route, route)  # type: ignore[return-value]


class RouteRegistry:
    """Resolve render routes without promoting experimental adapters implicitly."""

    def __init__(
        self,
        promotions: Iterable[RoutePromotion] = (),
        *,
        fallback: ResolvedRenderRoute = "expressive_vc",
    ) -> None:
        self.fallback = fallback
        self._promotions = [item for item in promotions if item.active]

    def resolve(
        self,
        requested: RequestedRenderRoute,
        source_language: LanguageCode,
        target_language: LanguageCode,
        delivery_label: DeliveryLabel,
    ) -> ResolvedRenderRoute:
        if requested != "auto":
            return normalize_route(requested)
        matches = [
            item
            for item in self._promotions
            if item.source_language == source_language
            and item.target_language == target_language
            and item.delivery_label in {delivery_label, "*"}
        ]
        if not matches:
            return self.fallback
        matches.sort(
            key=lambda item: (item.delivery_label == delivery_label, item.created_at),
            reverse=True,
        )
        return matches[0].route


class ComponentRegistry:
    """Resolve independently benchmarked component candidates for a promotion cell."""

    def __init__(self, promotions: Iterable[ComponentPromotion] = ()) -> None:
        self._promotions = [item for item in promotions if item.active]

    def resolve(
        self,
        capability: PromotionCapability,
        fallback_component_id: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        delivery_label: DeliveryLabel | Literal["*"] = "*",
    ) -> str:
        matches = [
            item
            for item in self._promotions
            if item.capability == capability
            and item.source_language == source_language
            and item.target_language == target_language
            and item.delivery_label in {delivery_label, "*"}
        ]
        if not matches:
            return fallback_component_id
        matches.sort(
            key=lambda item: (item.delivery_label == delivery_label, item.created_at),
            reverse=True,
        )
        return matches[0].component_id
