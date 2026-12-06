"""Session-scoped reads and control for managed shell processes."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, TypeGuard

from kohaku.agent.tools.exec_session import (
    MAX_OUTPUT_CHARS,
    ExecSessionManager,
    ProcessOutputSnapshot,
    ProcessSnapshot,
)

if TYPE_CHECKING:
    from kohaku.process_completion import ProcessCompletionRuntime, ProcessRecord


def is_process_id(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{12}", value) is not None


class SessionProcesses:
    def __init__(self, manager: ExecSessionManager) -> None:
        self.manager = manager
        self.completions: ProcessCompletionRuntime | None = None

    async def list(self, key: str) -> list[ProcessSnapshot]:
        # Read live state first. The journal commits before the manager drops a process.
        live = {item.process_id: item for item in await self.manager.list_settled_snapshots(key)}
        for item in await self.manager.list_snapshots(key):
            live[item.process_id] = item
        if self.completions is not None:
            for record in await self.completions.alist_for_session(key):
                if record.state != "waiting" and record.reason != "returned_to_foreground":
                    live[record.id] = record.snapshot()
        return sorted(live.values(), key=lambda item: (item.started_at_ms, item.process_id), reverse=True)

    async def _retained(self, key: str, process_id: str) -> ProcessRecord | None:
        if self.completions is None:
            return None
        try:
            record = await asyncio.to_thread(self.completions.get, process_id)
        except ValueError:
            return None
        return record if record.session_key == key and record.state != "waiting" else None

    async def output(self, key: str, process_id: str, max_chars: int) -> ProcessOutputSnapshot | None:
        output = await self.manager.peek_output(key, process_id, max_chars=max_chars)
        if output is not None:
            return output
        record = await self._retained(key, process_id)
        if record is None:
            return None
        limit = max(0, min(max_chars, MAX_OUTPUT_CHARS))
        return ProcessOutputSnapshot(
            process_id=process_id,
            output=record.output[-limit:] if limit else "",
            truncated=record.output_truncated or len(record.output) > limit,
            state=record.snapshot().state,
        )

    async def terminate(self, key: str, process_id: str) -> ProcessSnapshot | None:
        snapshot = await self.manager.terminate_owned(key, process_id)
        if snapshot is not None and snapshot.notify_on_exit:
            record = await self._retained(key, process_id)
            if record is not None:
                return record.snapshot()
        return snapshot
