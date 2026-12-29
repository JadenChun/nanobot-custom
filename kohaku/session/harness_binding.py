"""Persistent identity and public projection of a direct chat harness."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypedDict, cast

ChatHarness = Literal["native", "claude_sdk", "antigravity_acp"]
EXTERNAL_HARNESSES: frozenset[str] = frozenset({"claude_sdk", "antigravity_acp"})

HARNESS_BINDING_KEY = "harness_binding"
EXTERNAL_ACTIVE_RUN_KEY = "_external_active_run"
EXTERNAL_RECOVERY_KEY = "_external_recovery"
EXTERNAL_RESUME_KEY = "external_resume"
EXTERNAL_LAST_SLOT_KEY = "_external_last_slot"


def is_external_harness(harness: object) -> bool:
    """Return True when ``harness`` names a supported external execution engine."""
    return isinstance(harness, str) and harness in EXTERNAL_HARNESSES


class ExternalResumeEntry(TypedDict):
    """Lightweight resume pointer for dynamic turn-level external harness runs."""

    session_id: str
    last_event_id: str
    workspace: str


def _parse_resume_entry(raw_entry: object) -> ExternalResumeEntry | None:
    if not isinstance(raw_entry, Mapping):
        return None
    entry = cast(Mapping[object, object], raw_entry)
    session_id = entry.get("session_id")
    last_event_id = entry.get("last_event_id")
    workspace = entry.get("workspace")
    if (
        not isinstance(session_id, str)
        or not session_id
        or not isinstance(last_event_id, str)
        or not last_event_id
        or not isinstance(workspace, str)
    ):
        return None
    return {
        "session_id": session_id,
        "last_event_id": last_event_id,
        "workspace": workspace,
    }


def read_external_resume(metadata: object, harness: str) -> ExternalResumeEntry | None:
    """Parse the saved resume pointer for ``harness`` from session metadata."""
    if not isinstance(metadata, Mapping):
        return None
    raw_map = cast(Mapping[object, object], metadata).get(EXTERNAL_RESUME_KEY)
    if not isinstance(raw_map, Mapping):
        return None
    return _parse_resume_entry(cast(Mapping[object, object], raw_map).get(harness))


def updated_external_resume(
    metadata: object,
    harness: str,
    entry: ExternalResumeEntry,
) -> dict[str, ExternalResumeEntry]:
    """Return a copy of the ``external_resume`` map with ``harness`` updated."""
    result: dict[str, ExternalResumeEntry] = {}
    if isinstance(metadata, Mapping):
        raw_map = cast(Mapping[object, object], metadata).get(EXTERNAL_RESUME_KEY)
        if isinstance(raw_map, Mapping):
            for key, value in cast(Mapping[object, object], raw_map).items():
                if isinstance(key, str):
                    parsed = _parse_resume_entry(value)
                    if parsed is not None:
                        result[key] = parsed
    result[harness] = entry
    return result


class HarnessBindingPayload(TypedDict):
    backend: Literal["native", "external"]
    harness: str | None
    external_session_id: str | None
    locked_workspace: str | None
    runtime_generation: int


@dataclass(frozen=True, slots=True)
class SessionHarnessBinding:
    backend: Literal["native", "external"]
    harness: str | None
    external_session_id: str | None
    locked_workspace: str | None
    runtime_generation: int

    def payload(self) -> HarnessBindingPayload:
        return {
            "backend": self.backend,
            "harness": self.harness,
            "external_session_id": self.external_session_id,
            "locked_workspace": self.locked_workspace,
            "runtime_generation": self.runtime_generation,
        }


def external_binding(metadata: object) -> SessionHarnessBinding | None:
    if not isinstance(metadata, Mapping):
        return None
    raw = cast(Mapping[object, object], metadata).get(HARNESS_BINDING_KEY)
    if not isinstance(raw, dict):
        return None
    binding = cast(dict[object, object], raw)
    if binding.get("backend") != "external":
        return None
    harness_name = binding.get("harness")
    session_id = binding.get("external_session_id")
    workspace = binding.get("locked_workspace")
    generation = binding.get("runtime_generation")
    if (
        not is_external_harness(harness_name)
        or (session_id is not None and not isinstance(session_id, str))
        or (workspace is not None and not isinstance(workspace, str))
        or type(generation) is not int or generation < 0
    ):
        raise ValueError("The external harness session binding is invalid.")
    return SessionHarnessBinding(
        "external", cast(str, harness_name), session_id, workspace, generation,
    )


def validate_harness_update(
    metadata: Mapping[str, object], updates: Mapping[str, object], removals: tuple[str, ...],
) -> None:
    """Keep the harness identity and its admitted folder fixed across writes."""
    current = external_binding(metadata)
    if current is None:
        return
    updated = external_binding(updates) if HARNESS_BINDING_KEY in updates else current
    if (
        HARNESS_BINDING_KEY in removals or updated is None
        or updated.runtime_generation < current.runtime_generation
        or current.locked_workspace not in (None, updated.locked_workspace)
    ):
        raise ValueError("The external harness session binding is immutable.")
    if current.locked_workspace is not None and "workspace_scope" in removals:
        raise ValueError("The external harness working folder is locked.")
    if current.locked_workspace is not None and "workspace_scope" in updates:
        raw = updates["workspace_scope"]
        if (
            not isinstance(raw, dict)
            or cast(dict[object, object], raw).get("project_path") != current.locked_workspace
        ):
            raise ValueError("The external harness working folder is locked.")
