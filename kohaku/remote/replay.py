"""Immutable mobile operation replay cache (M12).

The cache is keyed only by ``(installation_id, gateway_generation, request_id)``.
Access tokens, socket epochs and serialized submits never become operation
identity. A cache miss after an uncertain send is ``outcome_unknown`` with zero
new effects.
"""

from __future__ import annotations

import asyncio
import json
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from kohaku.remote.protocol import (
    MutationDecision,
    MutationEnvelope,
    MutationMode,
    MutationOutcome,
    OperationKey,
)

Authorize = Callable[[], Awaitable[bool]]
Effect = Callable[[MutationEnvelope], Awaitable[dict[str, Any]]]
# Entry count and TTL bound retention; also bound the response retained per entry.
MAX_REPLAY_RESULT_BYTES = 262_144


class ReplayError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReplayRecord:
    key: OperationKey
    principal: str
    action: str
    digest: str
    result: dict[str, Any]
    effect_count: int
    created_at: float
    expires_at: float


class OperationReplayCache:
    def __init__(
        self,
        *,
        max_entries: int = 512,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_entries < 1 or max_entries > 8192:
            raise ReplayError("max_entries is outside the accepted bound")
        if ttl_seconds <= 0 or ttl_seconds > 3600:
            raise ReplayError("ttl_seconds is outside the accepted bound")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self._lock = asyncio.Lock()
        self._records: dict[OperationKey, ReplayRecord] = {}
        self._key_locks: dict[OperationKey, asyncio.Lock] = {}
        self._key_lock_refs: dict[OperationKey, int] = {}

    async def execute(
        self,
        envelope: MutationEnvelope,
        *,
        current_generation: int,
        current_epoch: int,
        authorize: Authorize,
        effect: Effect,
    ) -> MutationOutcome:
        if not await authorize():
            return _denied(envelope, 403)
        key = OperationKey(
            installation_id=envelope.installation_id,
            generation=envelope.gateway_generation,
            request_id=envelope.request_id,
        )
        if envelope.gateway_generation != current_generation:
            return _denied(envelope, 409)
        if envelope.mode is MutationMode.SUBMIT and envelope.epoch != current_epoch:
            return _denied(envelope, 409)

        async with self._lock:
            self._expire_locked()
            record = self._records.get(key)
            if record is not None:
                return self._join(envelope, record)
            if envelope.mode is MutationMode.REPLAY_ONLY:
                return MutationOutcome(
                    decision=MutationDecision.OUTCOME_UNKNOWN,
                    request_id=envelope.request_id,
                    effect_count=0,
                    http_status=409,
                )
            key_lock = self._key_locks.setdefault(key, asyncio.Lock())
            self._key_lock_refs[key] = self._key_lock_refs.get(key, 0) + 1

        try:
            async with key_lock:
                async with self._lock:
                    self._expire_locked()
                    record = self._records.get(key)
                    if record is not None:
                        return self._join(envelope, record)
                    if len(self._records) >= self.max_entries:
                        self._evict_locked()
                        if len(self._records) >= self.max_entries:
                            return MutationOutcome(
                                decision=MutationDecision.OUTCOME_UNKNOWN,
                                request_id=envelope.request_id,
                                effect_count=0,
                                http_status=409,
                            )
                try:
                    result = await effect(envelope)
                    if len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > MAX_REPLAY_RESULT_BYTES:
                        # The effect has already run. Retain a bounded delivery error so
                        # retries cannot run it again or report a misleading success.
                        result = {
                            "status_code": 502,
                            "error": "response_too_large",
                            "detail": "Mutation response exceeds the replay cache limit.",
                            "details": {"max_bytes": MAX_REPLAY_RESULT_BYTES},
                        }
                    result = deepcopy(result)
                except Exception:
                    now = self.clock()
                    uncertain = ReplayRecord(
                        key=key,
                        principal=envelope.principal,
                        action=envelope.action,
                        digest=envelope.digest,
                        result={"error": "uncertain"},
                        effect_count=0,
                        created_at=now,
                        expires_at=now + max(self.ttl_seconds, 3600.0),
                    )
                    async with self._lock:
                        self._evict_locked()
                        self._records[key] = uncertain
                    raise
                now = self.clock()
                record = ReplayRecord(
                    key=key,
                    principal=envelope.principal,
                    action=envelope.action,
                    digest=envelope.digest,
                    result=result,
                    effect_count=1,
                    created_at=now,
                    expires_at=now + self.ttl_seconds,
                )
                async with self._lock:
                    self._evict_locked()
                    self._records[key] = record
                if not await authorize():
                    # The effect is durable but this delivery is no longer authorized.
                    return _denied(envelope, 403)
                return MutationOutcome(
                    decision=MutationDecision.APPLIED,
                    request_id=envelope.request_id,
                    effect_id=envelope.request_id,
                    effect_count=1,
                    http_status=200,
                    effect_response=deepcopy(record.result),
                )
        finally:
            async with self._lock:
                remaining = self._key_lock_refs.get(key, 1) - 1
                if remaining <= 0:
                    self._key_lock_refs.pop(key, None)
                    if not key_lock.locked():
                        self._key_locks.pop(key, None)
                else:
                    self._key_lock_refs[key] = remaining

    def _join(self, envelope: MutationEnvelope, record: ReplayRecord) -> MutationOutcome:
        if (
            record.principal != envelope.principal
            or record.action != envelope.action
            or record.digest != envelope.digest
        ):
            return _denied(envelope, 409)
        if record.effect_count == 0:
            return MutationOutcome(
                decision=MutationDecision.OUTCOME_UNKNOWN,
                request_id=envelope.request_id,
                effect_count=0,
                http_status=409,
            )
        return MutationOutcome(
            decision=MutationDecision.REPLAYED,
            request_id=envelope.request_id,
            effect_id=envelope.request_id,
            effect_count=1,
            http_status=200,
            effect_response=deepcopy(record.result),
        )

    def _expire_locked(self) -> None:
        now = self.clock()
        for key, record in list(self._records.items()):
            if now >= record.expires_at:
                self._records.pop(key, None)

    def _evict_locked(self) -> None:
        completed = [
            key for key, record in self._records.items() if record.effect_count > 0
        ]
        if not completed:
            return
        while len(self._records) >= self.max_entries and completed:
            oldest = min(completed, key=lambda key: self._records[key].created_at)
            self._records.pop(oldest, None)
            completed.remove(oldest)


def _denied(envelope: MutationEnvelope, status: int) -> MutationOutcome:
    return MutationOutcome(
        decision=MutationDecision.DENIED,
        request_id=envelope.request_id,
        effect_count=0,
        http_status=status,
    )
