"""Transient provider-native compaction item for the archive/continuation call.

A Responses endpoint that compacts a request returns an opaque compaction item
that stands in for everything it compacted. Kohaku only uses that item once: to
ask the same provider route to summarize the compacted context without
replaying the raw transcript. It is never persisted and never replayed on a
later turn.

The item is tagged with the route that produced it, the same (provider
identity, wire model) pair the provider uses for reasoning replay. A leaf that
receives an item for another provider or model rejects it instead of sending
opaque data it cannot decrypt.

This module must not import kohaku.providers.base: base imports it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

ProviderCompactionScope = Literal["prior_context", "current_request"]

COMPACTION_ITEM_TYPES = frozenset({
    "compaction",
    "compaction_summary",
    "context_compaction",
})


@dataclass(frozen=True, slots=True)
class NativeCompaction:
    """The latest compaction output item of one response, tagged with its route.

    scope says which model input the item replaces: prior_context for a provider
    that compacts before attaching the current request delta, current_request for
    in-request compaction. owner lets a pooling wrapper bind the item to the
    credential slot that produced it.
    """

    provider: str
    model: str
    items: tuple[dict[str, Any], ...] = field(repr=False)
    scope: ProviderCompactionScope = "current_request"
    owner: str | None = None

    def matches(self, *, provider: str, model: str, owner: str | None = None) -> bool:
        """True when the item was produced by exactly this route (and owner, if bound)."""
        return (
            bool(self.items)
            and bool(self.provider)
            and self.provider == provider
            and self.model == model
            and self.owner == owner
        )

    def input_items(self) -> list[dict[str, Any]]:
        """Isolated Responses input items for the archive request."""
        return [deepcopy(item) for item in self.items]

    def with_owner(self, owner: str | None) -> NativeCompaction:
        return replace(self, owner=owner)


def extract_native_compaction(
    output_items: Iterable[object],
    *,
    provider: str,
    model: str,
    scope: ProviderCompactionScope = "current_request",
) -> NativeCompaction | None:
    """Return the latest compaction output item as a tagged transient value."""
    latest: dict[str, Any] | None = None
    for raw in output_items:
        if isinstance(raw, Mapping):
            item = cast(Mapping[str, Any], raw)
            if item.get("type") in COMPACTION_ITEM_TYPES:
                latest = dict(item)
    if latest is None or not provider or not model:
        return None
    return NativeCompaction(
        provider=provider,
        model=model,
        items=(deepcopy(latest),),
        scope=scope,
    )
