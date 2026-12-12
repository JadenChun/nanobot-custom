"""Persistence helpers for generated media and session artifacts."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import mimetypes
import re
import stat
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, TypedDict, cast

from kohaku.attachments._media import atomic_write_bytes, generation
from kohaku.attachments.store import AttachmentStore
from kohaku.config.paths import get_media_dir
from kohaku.utils.helpers import detect_image_mime, ensure_dir

_DATA_IMAGE_RE = re.compile(r"^data:(image/[A-Za-z0-9.+-]+);base64,(.*)$", re.DOTALL)
_MIME_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}

class ArtifactError(ValueError):
    """Raised when an artifact cannot be safely decoded or stored."""


def decode_image_data_url(data_url: str) -> tuple[bytes, str]:
    """Decode a base64 image data URL and return ``(bytes, mime)``."""
    match = _DATA_IMAGE_RE.match(data_url.strip())
    if match is None:
        raise ArtifactError("expected a base64 image data URL")

    declared_mime, encoded = match.groups()
    try:
        raw = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise ArtifactError("invalid base64 image payload") from exc

    detected_mime = detect_image_mime(raw)
    if detected_mime is None:
        raise ArtifactError("unsupported or unrecognized image data")
    if declared_mime != detected_mime:
        declared_mime = detected_mime
    return raw, declared_mime


def _safe_relative_dir(save_dir: str) -> Path:
    normalized = save_dir.replace("\\", "/").strip("/")
    if not normalized:
        raise ArtifactError("save_dir must not be empty")
    rel = PurePosixPath(normalized)
    if rel.is_absolute() or any(part in {"", ".", ".."} for part in rel.parts):
        raise ArtifactError("save_dir must be a safe relative path")
    return Path(*rel.parts)


def _artifact_root(save_dir: str, media_root: Path | None = None) -> Path:
    root_base = (media_root if media_root is not None else get_media_dir()).resolve()
    root = (root_base / _safe_relative_dir(save_dir)).resolve()
    try:
        root.relative_to(root_base)
    except ValueError as exc:
        raise ArtifactError("artifact directory escapes media root") from exc
    return root


def store_generated_image_artifact(
    data_url: str,
    *,
    prompt: str,
    model: str,
    source_images: list[str] | None = None,
    save_dir: str = "generated",
    provider: str = "openrouter",
    created_at: datetime | None = None,
    media_root: Path | None = None,
) -> dict[str, Any]:
    """Persist a generated image and sidecar metadata under the media root."""
    raw, mime = decode_image_data_url(data_url)
    ext = _MIME_EXTENSIONS.get(mime)
    if ext is None:
        raise ArtifactError(f"unsupported image MIME type: {mime}")

    now = created_at or datetime.now().astimezone()
    day_dir = ensure_dir(_artifact_root(save_dir, media_root) / now.strftime("%Y-%m-%d"))
    artifact_id = f"img_{uuid.uuid4().hex[:12]}"
    image_path = day_dir / f"{artifact_id}{ext}"
    metadata_path = day_dir / f"{artifact_id}.json"

    metadata: dict[str, Any] = {
        "id": artifact_id,
        "kind": "image",
        "name": image_path.name,
        "path": str(image_path),
        "mime": mime,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "prompt": prompt,
        "model": model,
        "provider": provider,
        "source_images": list(source_images or []),
        "created_at": now.isoformat(),
    }
    base = (media_root if media_root is not None else get_media_dir()).resolve()
    store = AttachmentStore(base / "attachments", media_root=base)
    store.custody.declare("generated", _artifact_root(save_dir, base))
    with store.custody.fence(create=True) as gate:
        store.custody.pin(gate, publication_id=artifact_id, path=image_path, sha256=metadata["sha256"])
        atomic_write_bytes(image_path, raw)
        atomic_write_bytes(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2).encode())
    return metadata


MAX_SESSION_ARTIFACT_BYTES = 4 * 1024 * 1024


class StoredSessionArtifact(TypedDict):
    id: str
    kind: Literal["plan", "document"]
    title: str
    path: str
    mime: str
    created_at: str
    publication_id: str


def session_artifact_id(path: str) -> str:
    """Return the stable artifact ID for a path."""
    canonical = path.replace("\\", "/").strip()
    return f"art_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"


def session_artifact_path_allowed(
    path: Path,
    *,
    media_root: Path,
    session_key: str | None,
    allow_session_dir: bool = False,
) -> bool:
    """Check ownership when a path points into managed session storage."""
    resolved = path.resolve(strict=False)
    root = media_root.resolve() / "session-artifacts"
    if not resolved.is_relative_to(root):
        return True
    if not session_key:
        return False
    from kohaku.session.manager import SessionManager

    session_dir = root / SessionManager.storage_key(session_key)
    if allow_session_dir and resolved == session_dir:
        return True
    return resolved.parent == session_dir


def _validate_artifact_name(name: str) -> None:
    if (
        not name or name.startswith(".") or name != name.strip() or name.endswith(".")
        or len(name.encode("utf-8")) > 200
        or any(ord(char) < 32 or char in '/\\:<>|"?!*#%' for char in name)
    ):
        raise ArtifactError("Use a file name without path separators or special characters.")


def _artifact_file_generation(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ArtifactError("The artifact path must point to a regular file.")
    return generation(info)


def store_session_artifact(
    *,
    session_key: str,
    kind: Literal["plan", "document"],
    title: str,
    content: str,
    filename: str | None = None,
    name: str | None = None,
    slug: str | None = None,
    artifact_id: str | None = None,
    mime: str = "text/markdown",
    media_root: Path | None = None,
) -> StoredSessionArtifact:
    """Write a session-owned file and pin its generation until history owns it."""
    from kohaku.session.manager import SessionManager

    if kind not in {"plan", "document"}:
        raise ArtifactError("Only plans and documents can contain text.")
    names = (filename, name, slug)
    if sum(value is not None for value in (*names, artifact_id)) > 1:
        raise ArtifactError("Specify one file name, slug, or artifact ID.")
    storage_key = SessionManager.storage_key(session_key)
    if not storage_key or len(storage_key) > 255:
        raise ArtifactError("Invalid session key.")
    selected = next((value for value in names if value is not None), uuid.uuid4().hex)
    _validate_artifact_name(selected)
    if artifact_id is not None and not re.fullmatch(r"art_[0-9a-f]{16}", artifact_id):
        raise ArtifactError("Invalid session artifact ID.")

    base = (media_root if media_root is not None else get_media_dir()).resolve()
    root = base / "session-artifacts"
    session_dir = root / storage_key
    if session_dir.resolve() != session_dir:
        raise ArtifactError("Invalid session artifact directory.")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)

    raw = content.encode("utf-8")
    if len(raw) > MAX_SESSION_ARTIFACT_BYTES:
        raise ArtifactError(
            f"Session artifact content exceeds {MAX_SESSION_ARTIFACT_BYTES // (1024 * 1024)} MiB limit."
        )
    sha256 = hashlib.sha256(raw).hexdigest()
    publication_id = f"session_artifact_{uuid.uuid4().hex}"
    store = AttachmentStore(base / "attachments", media_root=base)
    store.custody.declare("session-artifacts", root)
    with store.custody.fence(create=True) as gate:
        if artifact_id is not None:
            variants = session_dir.iterdir() if session_dir.is_dir() else ()
            match = next((item for item in variants if session_artifact_id(str(item)) == artifact_id), None)
            if match is None or not match.is_file():
                raise ArtifactError("Session artifact ID was not found.")
            selected = match.name
        elif not Path(selected).suffix:
            variants = session_dir.iterdir() if session_dir.is_dir() else ()
            matches = [item.name for item in variants if item.stem == selected]
            if len(matches) > 1:
                raise ArtifactError("Specify the full file name.")
            extension = ".md" if mime == "text/markdown" else mimetypes.guess_extension(mime) or ".txt"
            selected = matches[0] if matches else f"{selected}{extension}"
        _validate_artifact_name(selected)
        path = session_dir / selected
        if path.resolve() != path:
            raise ArtifactError("Invalid session artifact path.")
        before = _artifact_file_generation(path)
        previous = [
            str(row["token"]) for row in store.custody.records("pending")
            if row["path"] == str(path) and str(row["publication_id"]).startswith("session_artifact_")
        ]
        token = store.custody.pin(gate, publication_id=publication_id, path=path, sha256=sha256)
        try:
            atomic_write_bytes(path, raw)
        except OSError:
            if _artifact_file_generation(path) == before:
                store.custody.acknowledge(gate, (token,))
            raise
        # Older events still reference this path, but their pins describe replaced bytes.
        store.custody.acknowledge(gate, previous)
        created_at = datetime.now().astimezone().isoformat()
    return {
        "id": session_artifact_id(str(path)),
        "kind": kind,
        "title": title,
        "path": str(path),
        "mime": mime,
        "created_at": created_at,
        "publication_id": publication_id,
    }


def store_generated_file_artifact(
    source_path: Path,
    *,
    kind: str,
    prompt: str,
    model: str,
    provider: str,
    allowed_roots: Sequence[Path],
    save_dir: str = "generated",
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """Copy a trusted local MCP output file into the managed media library."""
    if not allowed_roots:
        raise ArtifactError("no trusted media output roots are configured")
    try:
        source = source_path.expanduser().resolve(strict=True)
    except OSError as exc:
        raise ArtifactError("generated file is unavailable") from exc
    if not source.is_file():
        raise ArtifactError("generated file is not a regular file")
    roots = [root.expanduser().resolve() for root in allowed_roots]
    if not any(source.is_relative_to(root) for root in roots):
        raise ArtifactError("generated file is outside the trusted media output roots")

    mime = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
    extension = source.suffix.lower()
    if not extension:
        extension = mimetypes.guess_extension(mime) or ".bin"
    now = created_at or datetime.now().astimezone()
    subdir = "videos" if kind == "video" else "files"
    day_dir = ensure_dir(_artifact_root(save_dir) / subdir / now.strftime("%Y-%m-%d"))
    artifact_id = f"{'vid' if kind == 'video' else 'file'}_{uuid.uuid4().hex[:12]}"
    target = day_dir / f"{artifact_id}{extension}"
    metadata_path = day_dir / f"{artifact_id}.json"

    base = get_media_dir().resolve()
    store = AttachmentStore(base / "attachments", media_root=base)
    staged = store.stage_path(source, mime=mime, name=source.name, source=provider)
    metadata: dict[str, Any] = {
        "id": artifact_id,
        "kind": kind,
        "name": target.name,
        "path": str(target),
        "mime": mime,
        "bytes": staged.bytes,
        "sha256": staged.sha256,
        "prompt": prompt,
        "model": model,
        "provider": provider,
        "source_images": [],
        "created_at": now.isoformat(),
    }
    store.custody.declare("generated", _artifact_root(save_dir, base))
    with store.custody.fence(create=True) as gate:
        store.custody.pin(gate, publication_id=artifact_id, path=target, sha256=staged.sha256,
                          token=staged.token)
        atomic_write_bytes(target, staged.temp_path.read_bytes())
        atomic_write_bytes(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2).encode())
        store.discard(staged)
    return metadata


def generated_image_tool_result(artifacts: list[dict[str, Any]]) -> str:
    """Return the compact structured result exposed to the LLM."""
    return json.dumps(
        {
            "artifacts": artifacts,
            "next_step": (
                "Use these artifact paths as reference_images for follow-up edits. "
                "Call the message tool with the artifact paths in the media parameter "
                "to deliver the images to the user. To inspect or copy one from a "
                "Sandbox shell, pass its exact path in the exec tool's 'input_files' "
                "list and write only to an authorized workspace folder. Keep raw paths "
                "internal unless the user asks for debug details."
            ),
        },
        ensure_ascii=False,
    )


_MEDIA_ARTIFACT_REF_KEYS = (
    "id",
    "kind",
    "mime",
    "name",
    "path",
    "bytes",
    "sha256",
)


def media_artifact_ref(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Keep durable asset identity without duplicating prompt text in the event."""
    return {
        key: artifact[key]
        for key in _MEDIA_ARTIFACT_REF_KEYS
        if key in artifact
    }


def parse_embedded_text_payload(value: Any) -> Mapping[str, Any] | None:
    """Parse a JSON payload that may be followed by human-readable labels."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 16 * 1024 * 1024:
        return None
    try:
        parsed: Any = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed, _end = json.JSONDecoder().raw_decode(text)
        except json.JSONDecodeError:
            return None
    return cast(Mapping[str, Any], parsed) if isinstance(parsed, Mapping) else None


def candidate_artifact_count(payload: Mapping[str, Any] | None) -> int | None:
    """Read the declared size of a media candidate batch."""
    count = payload.get("candidate_count") if payload is not None else None
    if isinstance(count, int) and not isinstance(count, bool):
        return count if count > 0 else None
    candidates = payload.get("candidates") if payload is not None else None
    if isinstance(candidates, list) and candidates:
        return len(cast(list[object], candidates))
    return None


def select_candidate_artifacts(
    artifacts: Sequence[dict[str, Any] | None],
    payload: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Select trailing candidates, preserving the positions of failed stores."""
    slots = [item for item in artifacts if item is None or item]
    candidate_count = candidate_artifact_count(payload)
    if candidate_count is None or candidate_count > len(slots):
        return [item for item in slots if item is not None]
    raw_candidates = payload.get("candidates") if payload is not None else None
    candidates = cast(list[Any], raw_candidates) if isinstance(raw_candidates, list) else []

    selected: list[dict[str, Any]] = []
    for index, artifact in enumerate(slots[-candidate_count:]):
        if artifact is None:
            continue
        item = dict(artifact)
        candidate = candidates[index] if index < len(candidates) else None
        if isinstance(candidate, Mapping):
            candidate_map = cast(Mapping[str, Any], candidate)
            item.setdefault("candidate", candidate_map.get("candidate") or index + 1)
            candidate_prompt = candidate_map.get("prompt")
            if isinstance(candidate_prompt, str) and candidate_prompt.strip():
                item["prompt"] = candidate_prompt
        else:
            item.setdefault("candidate", index + 1)
        selected.append(item)
    return selected
