"""Exact, bounded, nonrepairing inventory of the declared media-reference formats."""

from __future__ import annotations

import base64
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast
from urllib.parse import parse_qs, urlsplit

from kohaku.attachments._media import (
    MediaCustody,
    MediaReferenceEvidence,
    MediaRetentionError,
    TemporaryMediaCustody,
    directory_fd,
    generation,
    identity,
    object_json,
    read_bytes,
    unique_json,
)

MAX_FILES = 100_000
MAX_BYTES = 512 * 1024 * 1024
MAX_NODES = 1_000_000
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_BREADCRUMB = re.compile(r"\[(?:image|file|video|audio|attachment):\s*([^\]\n]+)\]")
_MARKDOWN = re.compile(r"!\[[^\]\n]*\]\((?:<([^>\n]+)>|([^\s)]+))\)")
_RECOGNIZED = re.compile(r'"(?:attachments|media|media_artifacts|session_artifacts|artifacts|storage_key|source_images|sha256|artifact_manifest)"\s*:')
_EMBEDDED_SHA256 = re.compile(r'"sha256"\s*:\s*"([0-9a-f]{64})"')
_EMBEDDED_API_MEDIA = re.compile(r"/api/media/[^\s\"'<>)]+")
_FREE_TEXT_KEYS = {
    "content",
    "result",
    "text",
    "summary",
    "prior_record",
    "target_record",
    "sidecar_bytes",
    "source_record",
}
_PATH_KEYS = {"path", "storage_key", "media_path", "media_paths", "media", "source_images", "reference_images"}
_MEDIA_RECORD_LISTS = {"attachments", "media_artifacts", "session_artifacts", "artifacts", "media_publications"}
_MEDIA_LISTS = _MEDIA_RECORD_LISTS | {"source_images", "reference_images", "media", "media_paths"}


@dataclass
class InventoryBudget:
    files: set[Path] = field(default_factory=set)
    sizes: dict[Path, int] = field(default_factory=dict)
    bytes: int = 0

    def include(self, paths: list[Path]) -> list[Path]:
        self.files.update(paths)
        if len(self.files) > MAX_FILES:
            raise MediaRetentionError("media evidence file budget exhausted")
        return paths

    def read(self, path: Path) -> bytes:
        self.include([path])
        data = read_bytes(path)
        previous = self.sizes.get(path, 0)
        self.bytes += max(0, len(data) - previous)
        self.sizes[path] = max(previous, len(data))
        if self.bytes > MAX_BYTES:
            raise MediaRetentionError("media evidence byte budget exhausted")
        return data


@dataclass
class References:
    root: Path
    hashes: set[str] = field(default_factory=set)
    paths: set[Path] = field(default_factory=set)
    candidate_paths: set[Path] = field(default_factory=set)
    publications: set[str] = field(default_factory=set)
    artifacts: set[str] = field(default_factory=set)
    nodes: int = 0
    budget: InventoryBudget = field(default_factory=InventoryBudget)

    def read(self, path: Path) -> bytes:
        return self.budget.read(path)

    def files(self, path: Path) -> list[Path]:
        return self.budget.include(walk_files(path))

    def path(
        self,
        value: str,
        *,
        relative: bool = False,
        strict: bool = True,
        candidate: bool = False,
    ) -> None:
        if not value or "\x00" in value:
            if not strict:
                return
            raise MediaRetentionError("invalid media reference path")
        text = value.replace("\\", "/")
        candidate_path = Path(text)
        stem = candidate_path.name.split(".", 1)[0]
        if _HASH.fullmatch(stem):
            self.hashes.add(stem)
        if ".." in candidate_path.parts:
            if not strict:
                return
            raise MediaRetentionError("media reference traversal")
        foreign = re.match(r"^[A-Za-z]:/", text) is not None or text.startswith("//")
        if relative and not candidate_path.is_absolute() and not foreign:
            candidate_path = self.root / candidate_path
        if candidate_path.is_absolute() and candidate_path.is_relative_to(self.root):
            if candidate:
                self.candidate_paths.add(candidate_path)
            else:
                self.paths.add(candidate_path)
        # A Windows absolute path still supplies a canonical hash identity.
        elif foreign and not _HASH.fullmatch(stem):
            if not strict:
                return
            raise MediaRetentionError("unsupported foreign media path")

    def scan_embedded_json_text(self, text: str) -> None:
        """Scan free-form text that starts like JSON at root depth."""
        self._scan_embedded_json_text(text, depth=0)

    def _scan_embedded_json_text(self, text: str, *, depth: int) -> None:
        """Extract media references from free-form text that starts like JSON.

        Shell output, truncated file reads, JSONL streams, and concatenated tool
        outputs (e.g., JSON followed by status lines or stderr) frequently start
        with ``{`` or ``[`` and mention common keys like ``"sha256"`` or
        ``"artifacts"`` without being a single valid JSON document. Never fail
        closed on free-form text; instead decode any leading JSON values and
        conservatively retain any recognizable media hashes, URLs, or root paths.
        """
        try:
            embedded = unique_json(text)
        except (ValueError, OSError):
            pass
        else:
            try:
                self.scan(embedded, depth=depth + 1, embedded_text=True)
            except MediaRetentionError:
                pass
            return

        decoder = json.JSONDecoder()
        pos = 0
        length = len(text)
        decoded_any = False
        for _ in range(64):
            while pos < length and text[pos].isspace():
                pos += 1
            if pos >= length or text[pos] not in "{[":
                break
            try:
                obj, end = decoder.raw_decode(text, pos)
            except (ValueError, RecursionError):
                break
            decoded_any = True
            self.scan(obj, depth=depth + 1, embedded_text=True)
            pos = end

        remainder = text[pos:] if decoded_any else text
        if remainder.strip() and _RECOGNIZED.search(remainder):
            for hash_match in _EMBEDDED_SHA256.finditer(remainder):
                self.hashes.add(hash_match.group(1))
            for url_match in _EMBEDDED_API_MEDIA.finditer(remainder):
                self.scan(url_match.group(0), key="url", depth=depth + 1, embedded_text=True)
            root_prefix = re.escape(str(self.root)) + r"/[^\s\"'<>\\]+"
            for path_match in re.finditer(root_prefix, remainder):
                self.path(path_match.group(0), strict=False)

    def scan(
        self,
        value: object,
        *,
        key: str = "",
        depth: int = 0,
        in_media_record: bool = False,
        embedded_text: bool = False,
    ) -> None:
        if key in {"tool_calls", "toolCalls"} or (
            key in {"arguments", "args"} and not in_media_record
        ):
            # Tool invocation arguments are arbitrary model-supplied data, never
            # durable media custody declarations.
            return
        self.nodes += 1
        if self.nodes > MAX_NODES or depth > 80:
            if embedded_text:
                return
            raise MediaRetentionError("media reference traversal budget exhausted")
        media_record_keys = _MEDIA_RECORD_LISTS | {"display_media", "reference_images"}
        if isinstance(value, dict):
            raw_row = cast(dict[object, object], value)
            if any(not isinstance(name, str) for name in raw_row):
                if embedded_text:
                    return
                raise MediaRetentionError("invalid media reference key")
            row = cast(dict[str, object], raw_row)
            next_in_media = in_media_record or key in media_record_keys
            if key == "artifact_manifest" and not embedded_text:
                # The source owner validates manifest membership and full text.
                if set(row) != {"schema_version", "descriptors"} or row.get("schema_version") != 1:
                    raise MediaRetentionError("invalid private artifact manifest")
            if key in _MEDIA_RECORD_LISTS:
                if not embedded_text:
                    if "version" in row and (type(row["version"]) is not int or row["version"] != 1):
                        raise MediaRetentionError("unsupported media record version")
                    if not any(name in row for name in ("path", "storage_key", "sha256", "url")):
                        raise MediaRetentionError("unknown media reference representation")
                if key == "attachments" and "sha256" in row and "mime" in row and not row.get("storage_key"):
                    from kohaku.utils.media_decode import mime_extension

                    sha, mime = row["sha256"], row["mime"]
                    if isinstance(sha, str) and _HASH.fullmatch(sha) and isinstance(mime, str):
                        self.path(str(self.root / "attachments" / sha[:2] / f"{sha}{mime_extension(mime)}"))
                    elif not embedded_text:
                        raise MediaRetentionError("invalid attachment storage identity")
            for name, item in row.items():
                if name in {"tool_calls", "toolCalls"}:
                    continue
                if name in {"arguments", "args"} and not next_in_media:
                    continue
                if name in _MEDIA_LISTS and not isinstance(item, list):
                    if not embedded_text:
                        raise MediaRetentionError("invalid media reference collection")
                    self.scan(
                        item,
                        key=name,
                        depth=depth + 1,
                        in_media_record=next_in_media,
                        embedded_text=True,
                    )
                    continue
                if name in {"id", "artifact_id"} and isinstance(item, str):
                    self.publications.add(item)
                if name == "sha256":
                    if isinstance(item, str) and _HASH.fullmatch(item):
                        self.hashes.add(item)
                    elif not embedded_text:
                        raise MediaRetentionError("invalid media reference hash")
                if key == "display_message" and name in {"images", "media"}:
                    # Retained UIMessage media has object rows, unlike source
                    # and transcript media path lists. Its owner validated it.
                    self.scan(
                        cast(object, item),
                        key="display_media",
                        depth=depth + 1,
                        in_media_record=True,
                        embedded_text=embedded_text,
                    )
                    continue
                self.scan(
                    row[name],
                    key=name,
                    depth=depth + 1,
                    in_media_record=next_in_media,
                    embedded_text=embedded_text,
                )
        elif isinstance(value, (list, tuple)):
            next_in_media = in_media_record or key in media_record_keys
            for item in cast(list[object] | tuple[object, ...], value):
                if key == "reference_images" and isinstance(item, dict):
                    # Image-edit tools also persist references with a role.
                    reference = cast(dict[object, object], item)
                    path, role = reference.get("path"), reference.get("role")
                    if set(reference) != {"path", "role"} or not (
                        isinstance(path, str) and isinstance(role, str) and role
                    ):
                        if not embedded_text:
                            raise MediaRetentionError("invalid image reference")
                        self.scan(
                            cast(object, item),
                            key=key,
                            depth=depth + 1,
                            in_media_record=next_in_media,
                            embedded_text=True,
                        )
                        continue
                    self.scan(
                        path,
                        key="path",
                        depth=depth + 1,
                        in_media_record=True,
                        embedded_text=embedded_text,
                    )
                    continue
                if key in {"media", "media_paths", "source_images", "reference_images"} and not isinstance(item, str):
                    if not embedded_text:
                        raise MediaRetentionError("invalid media path collection")
                if key in _MEDIA_RECORD_LISTS and not isinstance(item, dict):
                    if not embedded_text:
                        raise MediaRetentionError("invalid media record collection")
                self.scan(
                    cast(object, item),
                    key=key,
                    depth=depth + 1,
                    in_media_record=next_in_media,
                    embedded_text=embedded_text,
                )
        elif isinstance(value, str):
            if key in _PATH_KEYS:
                strict_path = not embedded_text and (key != "path" or in_media_record)
                self.path(value, relative=key == "storage_key", strict=strict_path)
            elif key == "url" and value.startswith("/api/media/"):
                url = urlsplit(value)
                parts = url.path.split("/")
                if len(parts) != 5:
                    if embedded_text:
                        return
                    raise MediaRetentionError("invalid signed media reference")
                try:
                    decoded = base64.urlsafe_b64decode(parts[-1] + "=" * (-len(parts[-1]) % 4)).decode()
                except (ValueError, UnicodeError):
                    if embedded_text:
                        return
                    raise MediaRetentionError("invalid signed media reference") from None
                self.path(decoded, relative=True, strict=not embedded_text)
                publications = parse_qs(url.query).get("publication", [])
                if len(publications) > 1:
                    if embedded_text:
                        return
                    raise MediaRetentionError("ambiguous media publication identity")
                if publications:
                    if not re.fullmatch(r"media_[0-9a-f]{32}", publications[0]):
                        if embedded_text:
                            return
                        raise MediaRetentionError("invalid media publication identity")
                    self.publications.add(publications[0])
            if value.startswith("artifact:") and not embedded_text and key not in _FREE_TEXT_KEYS:
                from kohaku.session.artifact import parse_artifact_reference

                self.artifacts.add(parse_artifact_reference(value))
            if key in _FREE_TEXT_KEYS:
                text = value.strip()
                if text.startswith(("{", "[")):
                    self._scan_embedded_json_text(text, depth=depth)
                for match in _BREADCRUMB.finditer(value):
                    self.path(match.group(1).strip(), strict=False)
                for match in _MARKDOWN.finditer(value):
                    target = match.group(1) or match.group(2)
                    if target.startswith("/api/media/"):
                        self.scan(target, key="url", depth=depth + 1, embedded_text=True)
                    elif not target.startswith(("http:", "https:", "data:")):
                        self.path(target, strict=False)
                # A bare media path occupies one line. Shell output can start with a path.
                if "\n" not in text and "\r" not in text and text.startswith(str(self.root) + "/"):
                    self.path(text, strict=False)
        elif key in _MEDIA_LISTS or key in {"storage_key", "sha256"} or (
            key == "path" and in_media_record
        ):
            if not embedded_text:
                raise MediaRetentionError("unsupported media reference value")


def _extract_signed_media_url(
    value: str,
    references: References,
    *,
    strict: bool,
    candidate: bool = False,
) -> None:
    if not value.startswith("/api/media/"):
        return
    url = urlsplit(value)
    parts = url.path.split("/")
    if len(parts) != 5:
        if not strict:
            return
        raise MediaRetentionError("invalid signed media reference")
    try:
        decoded = base64.urlsafe_b64decode(parts[-1] + "=" * (-len(parts[-1]) % 4)).decode()
    except (ValueError, UnicodeError):
        if not strict:
            return
        raise MediaRetentionError("invalid signed media reference") from None
    references.path(decoded, relative=True, strict=strict, candidate=candidate)
    publications = parse_qs(url.query).get("publication", [])
    if len(publications) > 1:
        if not strict:
            return
        raise MediaRetentionError("ambiguous media publication identity")
    if publications:
        if not re.fullmatch(r"media_[0-9a-f]{32}", publications[0]):
            if not strict:
                return
            raise MediaRetentionError("invalid media publication identity")
        references.publications.add(publications[0])


def _extract_media_records(
    raw: object,
    references: References,
    *,
    kind: str,
    strict: bool = True,
) -> None:
    """Strictly validate and extract a declared list of media object records."""
    if not isinstance(raw, list):
        if not strict:
            return
        raise MediaRetentionError("invalid media reference collection")
    for entry in cast(list[object], raw):
        if not isinstance(entry, dict):
            if not strict:
                continue
            raise MediaRetentionError("invalid media record collection")
        row = cast(dict[object, object], entry)
        if any(not isinstance(k, str) for k in row):
            if not strict:
                continue
            raise MediaRetentionError("invalid media reference key")
        item = cast(dict[str, object], row)
        if kind == "session_artifacts":
            for field_name in ("path", "preview_path", "previewPath"):
                if field_name != "path" and field_name not in item:
                    continue
                artifact_path = item.get(field_name)
                if not isinstance(artifact_path, str) or not artifact_path or "\x00" in artifact_path:
                    if strict and (field_name == "path" or artifact_path is not None):
                        raise MediaRetentionError("invalid session artifact path")
                    continue
                if Path(artifact_path).is_relative_to(references.root):
                    references.path(artifact_path, strict=strict)
            publication_id = item.get("publication_id")
            if isinstance(publication_id, str):
                references.publications.add(publication_id)
            continue
        if kind != "display_media" and strict:
            if "version" in item and (type(item["version"]) is not int or item["version"] != 1):
                raise MediaRetentionError("unsupported media record version")
            if not any(name in item for name in ("path", "storage_key", "sha256", "url")):
                raise MediaRetentionError("unknown media reference representation")
        if kind == "attachments" and "sha256" in item and "mime" in item and not item.get("storage_key"):
            from kohaku.utils.media_decode import mime_extension

            sha, mime = item["sha256"], item["mime"]
            if isinstance(sha, str) and _HASH.fullmatch(sha) and isinstance(mime, str):
                references.path(str(references.root / "attachments" / sha[:2] / f"{sha}{mime_extension(mime)}"))
            elif strict:
                raise MediaRetentionError("invalid attachment storage identity")
        for id_key in ("id", "artifact_id"):
            val = item.get(id_key)
            if isinstance(val, str):
                references.publications.add(val)
        if "sha256" in item:
            sha_val = item["sha256"]
            if isinstance(sha_val, str) and _HASH.fullmatch(sha_val):
                references.hashes.add(sha_val)
            elif strict:
                raise MediaRetentionError("invalid media reference hash")
        for path_key in ("path", "storage_key", "media_path"):
            if path_key in item:
                pval = item[path_key]
                if not isinstance(pval, str):
                    if strict:
                        raise MediaRetentionError("unsupported media reference value")
                else:
                    references.path(pval, relative=(path_key == "storage_key"), strict=strict)
        if "url" in item and isinstance(item["url"], str):
            _extract_signed_media_url(item["url"], references, strict=strict)
        if "source_images" in item:
            _extract_media_paths(item["source_images"], references, strict=strict, allow_reference_dicts=False)
        if "reference_images" in item:
            _extract_media_paths(item["reference_images"], references, strict=strict, allow_reference_dicts=True)


def _extract_media_paths(
    raw: object,
    references: References,
    *,
    strict: bool = True,
    allow_reference_dicts: bool = False,
) -> None:
    """Validate and extract a declared list of path strings (or role-bound dicts)."""
    if not isinstance(raw, list):
        if not strict:
            return
        raise MediaRetentionError("invalid media reference collection")
    for item in cast(list[object], raw):
        if allow_reference_dicts and isinstance(item, dict):
            ref = cast(dict[object, object], item)
            path, role = ref.get("path"), ref.get("role")
            if set(ref) != {"path", "role"} or not (isinstance(path, str) and isinstance(role, str) and role):
                if strict:
                    raise MediaRetentionError("invalid image reference")
                continue
            references.path(path, strict=strict)
        elif isinstance(item, str):
            references.path(item, strict=strict)
        elif strict:
            raise MediaRetentionError("invalid media path collection")


def _extract_best_effort_text_media(
    value: object,
    references: References,
    *,
    legacy_artifacts_only: bool = False,
) -> None:
    """Strictly non-raising fallback for legacy free-text media & embedded artifacts JSON.

    Never raises ``MediaRetentionError``, never adds prose strings to
    ``references.artifacts``, and records harvested paths only as
    ``candidate_paths`` so phantom free-text paths cannot break publication.
    """
    if not isinstance(value, str) or not value:
        return
    try:
        if legacy_artifacts_only:
            trimmed = value.strip()
            if not trimmed.startswith(("{", "[")):
                return
            refs = References(references.root)
            refs.scan_embedded_json_text(trimmed)
            references.hashes.update(refs.hashes)
            references.candidate_paths.update(refs.paths)
            references.candidate_paths.update(refs.candidate_paths)
            references.publications.update(refs.publications)
            return
        refs = References(references.root)
        refs.scan(value, key="content", embedded_text=True)
        references.hashes.update(refs.hashes)
        references.candidate_paths.update(refs.paths)
        references.candidate_paths.update(refs.candidate_paths)
        references.publications.update(refs.publications)
    except (MediaRetentionError, ValueError, TypeError, RecursionError, UnicodeError, OSError):
        return


def _extract_content_text_fallback(
    content: object,
    references: References,
    *,
    legacy_artifacts_only: bool = False,
) -> None:
    if isinstance(content, str):
        _extract_best_effort_text_media(
            content, references, legacy_artifacts_only=legacy_artifacts_only,
        )
    elif isinstance(content, list):
        for block in cast(list[object], content):
            if isinstance(block, str):
                _extract_best_effort_text_media(
                    block, references, legacy_artifacts_only=legacy_artifacts_only,
                )
            elif isinstance(block, Mapping):
                bmap = cast(Mapping[str, object], block)
                if bmap.get("type") == "text" and isinstance(bmap.get("text"), str):
                    _extract_best_effort_text_media(
                        bmap["text"], references, legacy_artifacts_only=legacy_artifacts_only,
                    )
                elif isinstance(bmap.get("image_url"), Mapping):
                    url = cast(Mapping[str, object], bmap["image_url"]).get("url")
                    if isinstance(url, str):
                        _extract_signed_media_url(url, references, strict=False, candidate=True)


def extract_canonical_source_references(
    header: Mapping[str, object] | None,
    events: Sequence[Mapping[str, object]],
    *,
    references: References,
    mode: Literal["publication", "gc"],
    has_pending_pins: bool = False,
    bound_artifact_texts: Sequence[bytes | str] = (),
) -> None:
    """Schema-addressed media/custody extractor for canonical JSONL sessions."""
    from kohaku.session.artifact import parse_artifact_reference
    from kohaku.session.pending_followups import parse_pending_followup_records
    from kohaku.session.persistence_metadata import SOURCE_PENDING_FOLLOWUPS_METADATA_KEY

    if header is not None:
        metadata_val = header.get("metadata")
        if isinstance(metadata_val, Mapping):
            metadata = cast(Mapping[str, object], metadata_val)
            if SOURCE_PENDING_FOLLOWUPS_METADATA_KEY in metadata:
                records = parse_pending_followup_records(metadata[SOURCE_PENDING_FOLLOWUPS_METADATA_KEY])
                for record in records:
                    _extract_followup_media(record, references)
            if "artifact_manifest" in metadata and metadata["artifact_manifest"] is not None:
                manifest_val = metadata["artifact_manifest"]
                if not isinstance(manifest_val, Mapping):
                    raise MediaRetentionError("invalid private artifact manifest")
                manifest = cast(Mapping[str, object], manifest_val)
                if set(manifest) != {"schema_version", "descriptors"} or manifest.get("schema_version") != 1:
                    raise MediaRetentionError("invalid private artifact manifest")
                descriptors = manifest.get("descriptors")
                if not isinstance(descriptors, Mapping):
                    raise MediaRetentionError("invalid private artifact manifest")
                for aid, desc_val in cast(Mapping[object, object], descriptors).items():
                    if mode == "gc":
                        if not isinstance(aid, str):
                            raise MediaRetentionError("invalid private artifact manifest")
                        try:
                            references.artifacts.add(parse_artifact_reference(f"artifact:{aid}"))
                        except ValueError as exc:
                            raise MediaRetentionError("invalid private artifact manifest") from exc
                    if isinstance(desc_val, Mapping):
                        dmap = cast(Mapping[str, object], desc_val)
                        if "artifact_id" in dmap and mode == "gc":
                            raw_aid = dmap["artifact_id"]
                            if not isinstance(raw_aid, str):
                                raise MediaRetentionError("invalid private artifact manifest")
                            try:
                                references.artifacts.add(parse_artifact_reference(f"artifact:{raw_aid}"))
                            except ValueError as exc:
                                raise MediaRetentionError("invalid private artifact manifest") from exc
            if mode == "gc" and "context_checkpoint" in metadata and metadata["context_checkpoint"] is not None:
                checkpoint_val = metadata["context_checkpoint"]
                if not isinstance(checkpoint_val, Mapping):
                    raise MediaRetentionError("invalid context checkpoint")
                checkpoint = cast(Mapping[str, object], checkpoint_val)
                if "artifact_references" in checkpoint and checkpoint["artifact_references"] is not None:
                    refs_val = checkpoint["artifact_references"]
                    if not isinstance(refs_val, list):
                        raise MediaRetentionError("invalid context checkpoint artifact references")
                    for ref in cast(list[object], refs_val):
                        if not isinstance(ref, str):
                            raise MediaRetentionError("invalid context checkpoint artifact reference")
                        try:
                            references.artifacts.add(parse_artifact_reference(ref))
                        except ValueError as exc:
                            raise MediaRetentionError("invalid context checkpoint artifact reference") from exc
                if isinstance(checkpoint.get("summary"), str):
                    _extract_best_effort_text_media(checkpoint["summary"], references)
            if "pending_followups" in metadata and metadata["pending_followups"] is not None:
                # Pending followups under non-reserved delta key (if passed directly).
                pf_val = metadata["pending_followups"]
                if isinstance(pf_val, list):
                    for item in cast(list[object], pf_val):
                        _extract_followup_media(item, references)

    for event in events:
        if "attachments" in event:
            _extract_media_records(event["attachments"], references, kind="attachments", strict=True)
        for field_name in ("media_artifacts", "session_artifacts"):
            if field_name in event:
                _extract_media_records(event[field_name], references, kind=field_name, strict=True)
        if "media_publications" in event:
            _extract_media_records(event["media_publications"], references, kind="media_publications", strict=True)
        if "media" in event:
            _extract_media_paths(event["media"], references, strict=True)
        if mode == "gc" and "_artifact_read" in event and event["_artifact_read"] is not None:
            ar = event.get("_artifact_read")
            if not isinstance(ar, Mapping):
                raise MediaRetentionError("invalid private artifact read record")
            aid = cast(Mapping[str, object], ar).get("artifact_id")
            if not isinstance(aid, str):
                raise MediaRetentionError("invalid private artifact read record")
            try:
                references.artifacts.add(parse_artifact_reference(
                    aid if aid.startswith("artifact:") else f"artifact:{aid}"
                ))
            except ValueError as exc:
                raise MediaRetentionError("invalid private artifact read record") from exc
        if mode == "gc":
            if "content" in event:
                _extract_content_text_fallback(event.get("content"), references, legacy_artifacts_only=False)
        elif has_pending_pins and "content" in event:
            _extract_content_text_fallback(event.get("content"), references, legacy_artifacts_only=True)

    if mode == "gc":
        for raw_text in bound_artifact_texts:
            text = raw_text.decode("utf-8", errors="replace") if isinstance(raw_text, bytes) else raw_text
            _extract_best_effort_text_media(text, references, legacy_artifacts_only=False)


def _extract_tool_event_result(
    raw_result: object,
    references: References,
    *,
    mode: Literal["publication", "gc"],
) -> None:
    refs = References(references.root)
    try:
        if isinstance(raw_result, Mapping):
            _extract_declared_media_tree(cast(object, raw_result), refs, strict=False)
            if mode == "gc":
                refs.scan(cast(object, raw_result), embedded_text=True)
        elif isinstance(raw_result, str):
            stripped = raw_result.strip()
            if stripped.startswith(("{", "[")):
                refs.scan_embedded_json_text(stripped)
            if mode == "gc":
                _extract_best_effort_text_media(raw_result, refs)
        elif mode == "gc" and raw_result is not None:
            refs.scan(raw_result, embedded_text=True)
    except (MediaRetentionError, ValueError, TypeError, RecursionError, UnicodeError, OSError):
        pass
    references.hashes.update(refs.hashes)
    references.candidate_paths.update(refs.paths)
    references.candidate_paths.update(refs.candidate_paths)
    references.publications.update(refs.publications)


def extract_webui_transcript_references(
    row: Mapping[str, object],
    *,
    references: References,
    mode: Literal["publication", "gc"],
    has_pending_pins: bool = False,
) -> None:
    """Schema-addressed extractor for WebUI transcript JSONL records."""
    if "attachments" in row:
        _extract_media_records(row["attachments"], references, kind="attachments", strict=True)
    for field_name in ("media_artifacts", "session_artifacts"):
        if field_name in row:
            _extract_media_records(row[field_name], references, kind=field_name, strict=True)
    if "media_publications" in row:
        _extract_media_records(row["media_publications"], references, kind="media_publications", strict=True)
    if "media" in row:
        _extract_media_paths(row["media"], references, strict=True)
    if "media_urls" in row and row["media_urls"] is not None:
        if not isinstance(row["media_urls"], list):
            raise MediaRetentionError("invalid media path collection")
        for url in cast(list[object], row["media_urls"]):
            if isinstance(url, str):
                _extract_signed_media_url(url, references, strict=True)
            elif isinstance(url, Mapping):
                umap = cast(Mapping[object, object], url)
                pub_id = umap.get("id")
                if isinstance(pub_id, str):
                    references.publications.add(pub_id)
                signed_url = umap.get("url")
                if signed_url is not None and not isinstance(signed_url, str):
                    raise MediaRetentionError("unsupported media reference value")
                if isinstance(signed_url, str):
                    _extract_signed_media_url(signed_url, references, strict=True)
                has_record_identity = any(k in umap for k in ("path", "sha256", "storage_key"))
                if has_record_identity:
                    _extract_media_records(cast(object, [umap]), references, kind="media_urls", strict=True)
                if signed_url is None and not has_record_identity:
                    raise MediaRetentionError("unknown media reference representation")
            else:
                raise MediaRetentionError("invalid media path collection")
    if "display_message" in row and row["display_message"] is not None:
        if not isinstance(row["display_message"], Mapping):
            raise MediaRetentionError("invalid display message media record")
        dmsg = cast(Mapping[str, object], row["display_message"])
        for field_name in ("images", "media"):
            if field_name in dmsg:
                _extract_media_records(dmsg[field_name], references, kind="display_media", strict=True)
        if "media_publications" in dmsg:
            _extract_media_records(dmsg["media_publications"], references, kind="media_publications", strict=True)
        for field_name in ("media_artifacts", "session_artifacts"):
            if field_name in dmsg:
                _extract_media_records(dmsg[field_name], references, kind=field_name, strict=True)
        if mode == "gc" and "content" in dmsg:
            _extract_content_text_fallback(dmsg.get("content"), references)
    for key in ("tool_events", "toolEvents"):
        if key in row and isinstance(row[key], list):
            for te in cast(list[object], row[key]):
                if isinstance(te, Mapping):
                    temap = cast(Mapping[str, object], te)
                    for field_name in ("media_artifacts", "session_artifacts"):
                        if field_name in temap:
                            _extract_media_records(temap[field_name], references, kind=field_name, strict=True)
                    if "result" in temap:
                        _extract_tool_event_result(temap.get("result"), references, mode=mode)
    if mode == "gc":
        for text_key in ("content", "text", "summary"):
            if text_key in row:
                _extract_content_text_fallback(row.get(text_key), references)
    elif has_pending_pins:
        for text_key in ("content", "text", "summary"):
            val = row.get(text_key)
            if isinstance(val, str):
                for rec in retained_markdown_media(val):
                    _extract_signed_media_url(rec["url"], references, strict=False, candidate=True)
                if row.get("role") == "tool" or text_key == "content":
                    _extract_content_text_fallback(val, references, legacy_artifacts_only=True)


def extract_webui_thread_references(
    data: Mapping[str, object],
    *,
    references: References,
    mode: Literal["publication", "gc"],
    has_pending_pins: bool = False,
) -> None:
    """Schema-addressed extractor for retained WebUI thread JSON documents."""
    messages = data.get("messages")
    if isinstance(messages, list):
        for msg in cast(list[object], messages):
            if not isinstance(msg, Mapping):
                continue
            mmap = cast(Mapping[str, object], msg)
            for field_name in ("images", "media"):
                if field_name in mmap:
                    raw_val = mmap[field_name]
                    if isinstance(raw_val, list) and all(isinstance(x, dict) for x in cast(list[object], raw_val)):
                        _extract_media_records(cast(object, raw_val), references, kind="display_media", strict=True)
                    else:
                        _extract_media_paths(cast(object, raw_val), references, strict=True)
            for field_name in ("attachments", "media_artifacts", "session_artifacts", "media_publications"):
                if field_name in mmap:
                    _extract_media_records(mmap[field_name], references, kind=field_name, strict=True)
            if "toolEvents" in mmap and isinstance(mmap["toolEvents"], list):
                for te in cast(list[object], mmap["toolEvents"]):
                    if isinstance(te, Mapping):
                        temap = cast(Mapping[str, object], te)
                        for field_name in ("media_artifacts", "session_artifacts"):
                            if field_name in temap:
                                _extract_media_records(
                                    temap[field_name], references, kind=field_name, strict=True,
                                )
                        if "result" in temap:
                            _extract_tool_event_result(temap.get("result"), references, mode=mode)
            if mode == "gc" and "content" in mmap:
                _extract_content_text_fallback(mmap.get("content"), references)
            elif has_pending_pins and isinstance(mmap.get("content"), str):
                for rec in retained_markdown_media(cast(str, mmap["content"])):
                    _extract_signed_media_url(rec["url"], references, strict=False, candidate=True)


def extract_memory_history_references(
    row: Mapping[str, object],
    *,
    references: References,
    mode: Literal["publication", "gc"],
    has_pending_pins: bool = False,
) -> None:
    """Schema-addressed extractor for ``memory/history.jsonl`` rows."""
    if "attachments" in row:
        _extract_media_records(row["attachments"], references, kind="attachments", strict=True)
    if "media_artifacts" in row:
        _extract_media_records(row["media_artifacts"], references, kind="media_artifacts", strict=True)
    if "media_publications" in row:
        _extract_media_records(row["media_publications"], references, kind="media_publications", strict=True)
    if "media" in row:
        _extract_media_paths(row["media"], references, strict=True)
    if mode == "gc":
        if "content" in row:
            _extract_content_text_fallback(row.get("content"), references)
    elif has_pending_pins and isinstance(row.get("content"), str):
        for rec in retained_markdown_media(cast(str, row["content"])):
            _extract_signed_media_url(rec["url"], references, strict=False, candidate=True)


def extract_generated_assets_references(
    data: Mapping[str, object],
    *,
    references: References,
) -> None:
    """Schema-addressed extractor for WebUI ``.generated-assets.json`` indexes."""
    groups = data.get("groups")
    if not isinstance(groups, list):
        raise MediaRetentionError("invalid generated display index")
    for raw in cast(list[object], groups):
        if not isinstance(raw, Mapping) or not isinstance(cast(Mapping[str, object], raw).get("artifacts"), list):
            raise MediaRetentionError("invalid generated display group")
        _extract_media_records(
            cast(Mapping[str, object], raw)["artifacts"],
            references,
            kind="artifacts",
            strict=True,
        )


def _extract_declared_media_tree(
    value: object,
    references: References,
    *,
    depth: int = 0,
    strict: bool = True,
) -> None:
    """Extract declared media keys nested inside validated followup metadata."""
    if depth > 40:
        if not strict:
            return
        raise MediaRetentionError("media reference traversal budget exhausted")
    if isinstance(value, Mapping):
        for name, item in cast(Mapping[object, object], value).items():
            if not isinstance(name, str):
                continue
            if name == "attachments":
                _extract_media_records(item, references, kind="attachments", strict=strict)
            elif name in {"media_artifacts", "artifacts", "session_artifacts"}:
                _extract_media_records(item, references, kind=name, strict=strict)
            elif name == "media_publications":
                _extract_media_records(item, references, kind="media_publications", strict=strict)
            elif name in {"media", "media_paths"} and item is not None:
                _extract_media_paths(item, references, strict=strict)
            elif isinstance(item, (Mapping, list, tuple)):
                _extract_declared_media_tree(cast(object, item), references, depth=depth + 1, strict=strict)
    elif isinstance(value, (list, tuple)):
        for entry in cast(list[object] | tuple[object, ...], value):
            if isinstance(entry, (Mapping, list, tuple)):
                _extract_declared_media_tree(cast(object, entry), references, depth=depth + 1, strict=strict)


def _extract_followup_media(record: object, references: References) -> None:
    if isinstance(record, Mapping):
        rec = cast(Mapping[str, object], record)
        media_val = rec.get("media")
        if media_val is not None:
            _extract_media_paths(media_val, references, strict=True)
        meta = rec.get("metadata")
        if isinstance(meta, Mapping):
            _extract_declared_media_tree(cast(object, meta), references)
        return
    media_attr = getattr(record, "media", None)
    if media_attr:
        _extract_media_paths(list(media_attr), references, strict=True)
    meta_attr = getattr(record, "metadata", None)
    if isinstance(meta_attr, Mapping):
        _extract_declared_media_tree(cast(object, meta_attr), references)


def _is_canonical_source_payload(items: Sequence[Mapping[str, object]]) -> bool:
    if not items:
        return False
    first = items[0]
    if "metadata" in first and isinstance(first.get("metadata"), Mapping) and (
        "format" in first or "revision" in first or "incarnation" in first
    ):
        return True
    return all("_event_id" in item for item in items)


def collect_publication_references(
    value: object,
    *,
    media_root: Path,
    has_pending_pins: bool,
) -> References:
    """Extract only durable media publication/custody references using typed owner schemas."""
    references = References(media_root)
    if value is None:
        return references
    if isinstance(value, list):
        items = cast(list[object], value)
        if not items:
            return references
        if all(isinstance(item, Mapping) for item in items):
            rows_list = [cast(Mapping[str, object], item) for item in items]
            if _is_canonical_source_payload(rows_list):
                first = rows_list[0]
                if "metadata" in first and ("format" in first or "revision" in first):
                    extract_canonical_source_references(
                        first, rows_list[1:], references=references,
                        mode="publication", has_pending_pins=has_pending_pins,
                    )
                else:
                    extract_canonical_source_references(
                        None, rows_list, references=references,
                        mode="publication", has_pending_pins=has_pending_pins,
                    )
                return references
            for row in rows_list:
                extract_webui_transcript_references(
                    row, references=references, mode="publication", has_pending_pins=has_pending_pins,
                )
            return references
    if isinstance(value, Mapping):
        row = cast(Mapping[str, object], value)
        if "groups" in row and "sessionKey" in row and isinstance(row.get("groups"), list):
            extract_generated_assets_references(row, references=references)
            return references
        if "messages" in row and isinstance(row.get("messages"), list):
            extract_webui_thread_references(
                row, references=references, mode="publication", has_pending_pins=has_pending_pins,
            )
            return references
        if "cursor" in row and "timestamp" in row and "content" in row:
            extract_memory_history_references(
                row, references=references, mode="publication", has_pending_pins=has_pending_pins,
            )
            return references
        if "metadata" in row and ("format" in row or "revision" in row):
            extract_canonical_source_references(
                row, (), references=references, mode="publication", has_pending_pins=has_pending_pins,
            )
            return references
        if "artifact_manifest" in row:
            extract_canonical_source_references(
                {"metadata": {"artifact_manifest": row["artifact_manifest"]}},
                (), references=references, mode="publication", has_pending_pins=has_pending_pins,
            )
            return references
        if "pending_followups" in row:
            extract_canonical_source_references(
                {"metadata": {"pending_followups": row["pending_followups"]}},
                (), references=references, mode="publication", has_pending_pins=has_pending_pins,
            )
            return references
        if "_event_id" in row:
            extract_canonical_source_references(
                None, [row], references=references, mode="publication", has_pending_pins=has_pending_pins,
            )
            return references
        extract_webui_transcript_references(
            row, references=references, mode="publication", has_pending_pins=has_pending_pins,
        )
        return references
    references.scan(cast(object, value))
    return references


def retained_markdown_media(text: str) -> list[dict[str, str]]:
    """Keep exact public rewrite identities for the actual display writer."""
    records: list[dict[str, str]] = []
    for match in _MARKDOWN.finditer(text):
        target = match.group(1) or match.group(2)
        if target.startswith("/api/media/"):
            records.append({"url": target})
            if len(records) > 1024:
                raise MediaRetentionError("markdown media publication budget exhausted")
    return records


def rows(data: bytes) -> list[dict[str, object]]:
    if not data:
        return []
    text = data.decode("utf-8")
    if not text or not text.endswith("\n"):
        raise MediaRetentionError("incomplete media evidence JSONL")
    result: list[dict[str, object]] = []
    for line in text.splitlines():
        if not line.strip():
            raise MediaRetentionError("empty media evidence row")
        result.append(object_json(line))
    return result


def walk_files(root: Path) -> list[Path]:
    found: list[Path] = []

    def visit(path: Path, depth: int) -> None:
        if depth > 16:
            raise MediaRetentionError("media evidence directory depth exhausted")
        descriptor = directory_fd(path)
        try:
            names = sorted(os.listdir(descriptor))
            if len(names) + len(found) > MAX_FILES:
                raise MediaRetentionError("media evidence file budget exhausted")
            for name in names:
                info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                child = path / name
                if stat.S_ISDIR(info.st_mode):
                    visit(child, depth + 1)
                elif stat.S_ISREG(info.st_mode):
                    found.append(child)
                else:
                    raise MediaRetentionError("nonregular media evidence or traversal")
        finally:
            os.close(descriptor)

    visit(root, 0)
    return found


def canonical_references(data: bytes, *, expected_key: str | None, workspace_id: str,
                         references: References) -> None:
    from kohaku.session.artifact import bound_artifact_text, published_artifacts
    from kohaku.session.source_store import (
        SourceSnapshot,
        SourceState,
        validate_source_session_bytes,
    )

    header, events = validate_source_session_bytes(data, expected_key=expected_key)
    state = SourceState("retention-inspection", header["key"], header["incarnation"],
                        header["revision"], header["generation"], None, "")
    snapshot = SourceSnapshot(state, header, events, None)
    descriptors = published_artifacts(snapshot, workspace_id=workspace_id)
    known_artifacts = {descriptor.artifact_id for descriptor in descriptors}
    prior_artifacts = set(references.artifacts)
    bound_texts = [
        bound_artifact_text(descriptor, snapshot, workspace_id=workspace_id)
        for descriptor in descriptors
    ]
    extract_canonical_source_references(
        header,
        events,
        references=references,
        mode="gc",
        bound_artifact_texts=bound_texts,
    )
    if references.artifacts - prior_artifacts - known_artifacts:
        raise MediaRetentionError("unbound private artifact reference")


def _memory(path: Path, references: References) -> None:
    # Only the known journal is classified; arbitrary workspace files are not scanned.
    if (path / ".recovery").exists() or (path / ".consolidation.pending.json").exists():
        raise MediaRetentionError("unsupported retained memory recovery evidence")
    for item in path.iterdir():
        if item.name.startswith("HISTORY.md"):
            raise MediaRetentionError("unsupported retained memory backup evidence")
    history = path / "history.jsonl"
    if not history.exists() and not history.is_symlink():
        return
    previous = -1
    for row in rows(references.read(history)):
        if (not {"cursor", "timestamp", "content"} <= set(row)
                or set(row) - {"cursor", "timestamp", "content", "session_key", "source"}
                or type(row["cursor"]) is not int or row["cursor"] <= previous
                or not isinstance(row["timestamp"], str) or not isinstance(row["content"], str)
                or any(not isinstance(row[name], str) for name in ("session_key", "source") if name in row)):
            raise MediaRetentionError("invalid retained memory journal")
        previous = row["cursor"]
        extract_memory_history_references(row, references=references, mode="gc")


def inspect_webui(path: Path, references: References) -> None:
    from kohaku.webui.transcript import (
        validate_retained_transcript_record,
        validate_retained_webui_thread,
    )

    files = references.files(path)
    for item in files:
        relative = item.relative_to(path)
        if relative == Path("..native-process-admissions.json.lock"):
            # NativeAdmissionLedger uses this exact empty FileLock alongside
            # its ledger. Ledger data itself still needs supported evidence.
            if references.read(item):
                raise MediaRetentionError("invalid native admission lock evidence")
        elif item.suffix == ".jsonl":
            for row in rows(references.read(item)):
                validate_retained_transcript_record(row)
                extract_webui_transcript_references(row, references=references, mode="gc")
        elif item.name == "manifest.json" and item.parent.name.endswith(".segments"):
            data = object_json(references.read(item))
            if (set(data) != {"version", "segments", "active"} or type(data["version"]) is not int
                    or data["version"] != 3 or not isinstance(data["segments"], list)):
                raise MediaRetentionError("invalid display segment manifest")
            seen: set[str] = set()
            for raw in cast(list[object], data["segments"]):
                if not isinstance(raw, dict):
                    raise MediaRetentionError("invalid display segment entry")
                row = cast(dict[str, object], raw)
                segment = row.get("id")
                if (set(row) != {"id", "bytes", "turn_count", "user_count"}
                        or not isinstance(segment, str) or not re.fullmatch(r"\d{6}", segment)
                        or segment in seen or any(type(row[name]) is not int or cast(int, row[name]) < 0
                                                 for name in ("bytes", "turn_count", "user_count"))):
                    raise MediaRetentionError("invalid display segment entry")
                seen.add(segment)
                raw_segment = references.read(item.parent / f"{segment}.jsonl")
                if len(raw_segment) != row["bytes"]:
                    raise MediaRetentionError("display segment size mismatch")
            active = data["active"]
            if active is not None:
                stem = item.parent.name.removesuffix(".segments")
                if (not isinstance(active, str) or not re.fullmatch(re.escape(stem) + r"\.active\.[0-9a-f]{16}\.jsonl", active)):
                    raise MediaRetentionError("display manifest active traversal")
                references.read(path / active)
        elif item.name.endswith(".generated-assets.json"):
            data = object_json(references.read(item))
            if (set(data) != {"version", "sessionKey", "signature", "groups"}
                    or type(data["version"]) is not int or data["version"] != 1
                    or not isinstance(data["sessionKey"], str) or not isinstance(data["signature"], list)
                    or not isinstance(data["groups"], list)):
                raise MediaRetentionError("invalid generated display index")
            extract_generated_assets_references(data, references=references)
        elif item.suffix == ".json" and len(relative.parts) == 1:
            data = object_json(references.read(item))
            if item.name in {"sidebar-state.json", "workspace-state.json"}:
                # These known owners store no media; references anywhere still protect bytes.
                if any(key in data for key in _MEDIA_LISTS | {"path", "storage_key"}):
                    raise MediaRetentionError("unsupported media in UI control record")
                references.scan(data)
            elif isinstance(data.get("messages"), list):
                validate_retained_webui_thread(data)
                extract_webui_thread_references(data, references=references, mode="gc")
            else:
                raise MediaRetentionError("unknown retained display record")
        elif relative.parts[0] == "session-index" and item.suffix == ".json":
            data = object_json(references.read(item))
            if data.get("version") != 8:
                raise MediaRetentionError("unsupported session index version")
            references.scan(data)
        elif relative.parts[0].endswith(".index") and item.suffix in {".json", ".tmp"}:
            # Rebuildable byte-offset & prompt-summary index; holds no media custody references.
            continue
        else:
            raise MediaRetentionError("unknown display evidence file")


def inventory(custody: MediaCustody, registry: dict[str, object]) -> MediaReferenceEvidence:
    references = References(custody.root)
    reasons: list[str] = []
    identities: list[tuple[str, tuple[int, int]]] = []
    declarations = cast(list[dict[str, object]], registry["roots"])
    declared_namespaces: dict[Path, set[Path]] = {}
    pending: list[tuple[str, Path]] = []
    temporary: list[TemporaryMediaCustody] = []
    assets: dict[Path, tuple[int, ...]] = {}
    try:
        # All custody records participate in the same aggregate evidence budget.
        for path in references.files(custody.state):
            relative = path.relative_to(custody.state)
            if relative == Path("publication.lock"):
                continue
            if relative == Path("roots.json") or (
                len(relative.parts) == 2 and relative.parts[0] in {"pending", "deletions"}
                and re.fullmatch(r"[0-9a-f]{32}\.json", relative.name)
            ):
                references.read(path)
            else:
                raise MediaRetentionError("unknown media retention state")
        # Existing undeclared standard owners are pre-contract coverage, not
        # evidence of absence. Custom roots must be declared by their owners.
        standard_sessions = custody.root.parent / "sessions"
        if (standard_sessions.exists() or standard_sessions.is_symlink()) and not any(
            row["kind"] == "sessions" and row["sessions_root"] == str(standard_sessions)
            for row in declarations
        ):
            raise MediaRetentionError("undeclared sessions reference root")
        for kind, selected in (("webui", custody.root.parent / "webui"),
                               ("temporary", custody.root.parent / "temporary-chat-cleanup"),
                               ("session-artifacts", custody.root / "session-artifacts")):
            if (selected.exists() or selected.is_symlink()) and not any(
                row["kind"] == kind and row["path"] == str(selected) for row in declarations
            ):
                raise MediaRetentionError(f"undeclared {kind} reference root")
        for declaration in declarations:
            root = Path(cast(str, declaration["path"]))
            descriptor = directory_fd(root)
            try:
                actual = identity(os.fstat(descriptor))
            finally:
                os.close(descriptor)
            if list(actual) != declaration["identity"]:
                raise MediaRetentionError("declared media root identity changed")
            identities.append((str(root), actual))
            kind = declaration["kind"]
            if kind == "unsupported_sessions":
                raise MediaRetentionError("selected custom session backend has unsupported retained media evidence")
            if kind == "session-artifacts":
                for path in references.files(root):
                    relative = path.relative_to(root)
                    if len(relative.parts) != 2 or not re.fullmatch(r"[A-Za-z0-9_-]+", relative.parts[0]):
                        raise MediaRetentionError("invalid session artifact storage path")
                    assets[path] = generation(path.lstat())
            if kind == "sessions":
                from kohaku.session.manager import JsonlSessionStore
                from kohaku.session.session_mode import (
                    SessionModeError,
                    inspect_retained_media_records,
                )

                session_root = Path(cast(str, declaration["sessions_root"]))
                workspace = Path(cast(str, declaration["workspace"]))
                declared_namespaces.setdefault(session_root, set()).add(root)
                descriptor = directory_fd(session_root)
                try:
                    identities.append((str(session_root), identity(os.fstat(descriptor))))
                finally:
                    os.close(descriptor)
                descriptor = directory_fd(workspace)
                try:
                    workspace_identity = identity(os.fstat(descriptor))
                    if list(workspace_identity) != declaration["workspace_identity"]:
                        raise MediaRetentionError("declared workspace identity changed")
                    identities.append((str(workspace), workspace_identity))
                finally:
                    os.close(descriptor)
                if references.read(root / ".workspace").decode().strip() != str(workspace):
                    raise MediaRetentionError("session workspace binding mismatch")
                files = references.files(root)
                mode_files: dict[str, bytes] = {}
                for path in files:
                    relative = path.relative_to(root)
                    if relative.parts[0] == ".session-mode":
                        mode_files[str(relative)] = references.read(path)
                        continue
                    if path.name in {".workspace", ".session-files.lock"}:
                        continue
                    if relative.parts[0] == ".execution-locks" and path.suffix == ".lock":
                        continue
                    if relative.parts[0] in {".session-prefs", ".event-index"} and path.suffix in {".json", ".tmp"}:
                        continue  # Content-free next-turn choices; no media references.
                    if (
                        len(relative.parts) == 2
                        and relative.parts[0] == ".provider-records"
                        and path.suffix in {".jsonl", ".tmp"}
                    ):
                        continue  # Private provider reasoning cache; never media references.
                    if len(relative.parts) == 1 and path.suffix == ".jsonl":
                        expected_key = JsonlSessionStore.session_key_from_path(path)
                        if expected_key is None:
                            raise MediaRetentionError("unknown canonical session filename")
                        data = references.read(path)
                        canonical_references(data, expected_key=expected_key, workspace_id=root.name, references=references)
                    else:
                        raise MediaRetentionError("unsupported canonical owner record")
                try:
                    retained = inspect_retained_media_records(root, workspace, mode_files)
                except SessionModeError as exc:
                    raise MediaRetentionError(str(exc)) from exc
                for format_name, key, data in retained:
                    if format_name == "canonical":
                        canonical_references(data, expected_key=key, workspace_id=root.name, references=references)
                    elif format_name == "legacy":
                        JsonlSessionStore.parse_legacy_bytes(data, expected_key=key)
                        legacy_rows = rows(data)
                        header_row = (
                            legacy_rows[0]
                            if legacy_rows and legacy_rows[0].get("_type") == "metadata"
                            else None
                        )
                        event_rows = legacy_rows[1:] if header_row is not None else legacy_rows
                        extract_canonical_source_references(
                            header_row, event_rows, references=references, mode="gc",
                        )
                        if header_row is not None:
                            header_meta = header_row.get("metadata")
                            if isinstance(header_meta, Mapping):
                                references.scan(cast(object, header_meta))
                    else:
                        references.scan(unique_json(data))
                memory = workspace / "memory"
                if memory.exists() or memory.is_symlink():
                    descriptor = directory_fd(memory)
                    try:
                        identities.append((str(memory), identity(os.fstat(descriptor))))
                    finally:
                        os.close(descriptor)
                    _memory(memory, references)
            elif kind == "memory":
                _memory(root, references)
            elif kind == "webui":
                inspect_webui(root, references)
            elif kind == "temporary":
                for path in references.files(root):
                    if path.name != "retained.json":
                        raise MediaRetentionError("unknown temporary cleanup evidence")
                    data = object_json(references.read(path))
                    if (set(data) != {"version", "chats"} or type(data["version"]) is not int
                            or data["version"] != 1 or not isinstance(data["chats"], dict)):
                        raise MediaRetentionError("unsupported temporary cleanup version")
                    for key, entries in cast(dict[str, object], data["chats"]).items():
                        if not key or not isinstance(entries, list):
                            raise MediaRetentionError("invalid temporary cleanup custody")
                        seen: set[str] = set()
                        for entry_value in cast(list[object], entries):
                            if not isinstance(entry_value, dict):
                                raise MediaRetentionError("invalid temporary cleanup entry")
                            entry = cast(dict[str, object], entry_value)
                            raw_path, tokens, asset_generation = entry.get("path"), entry.get("tokens"), entry.get("generation")
                            if (set(entry) != {"path", "tokens", "generation"} or not isinstance(raw_path, str)
                                    or not Path(raw_path).is_absolute() or ".." in Path(raw_path).parts
                                    or not Path(raw_path).is_relative_to(custody.root) or raw_path in seen
                                    or not isinstance(tokens, list) or not tokens
                                    or any(not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token) for token in cast(list[object], tokens))
                                    or not isinstance(asset_generation, list) or len(cast(list[object], asset_generation)) != 5
                                    or any(type(value) is not int for value in cast(list[object], asset_generation))):
                                raise MediaRetentionError("invalid generation-bound temporary custody")
                            seen.add(raw_path)
                            temporary.append(TemporaryMediaCustody(key, Path(raw_path), tuple(cast(list[str], tokens)), tuple(cast(list[int], asset_generation))))
        for session_root, declared in declared_namespaces.items():
            for path in session_root.iterdir():
                if path.name == ".workspace-migration.lock" or path.name.startswith(".session-writer-") and path.suffix == ".lock":
                    if not stat.S_ISREG(path.lstat().st_mode):
                        raise MediaRetentionError("invalid namespace allocation lock")
                    continue
                if path not in declared:
                    raise MediaRetentionError("undeclared session namespace")
        for row in custody.records("pending"):
            pending.append((cast(str, row["token"]), Path(cast(str, row["path"]))))
            # Pending pins are separate from independent live references, so
            # only an exact owner can consume one without hiding other pins.
        custody.records("deletions")  # Validate intents, but do not pin themselves forever.
        attachments = custody.root / "attachments"
        if attachments.exists() or attachments.is_symlink():
            for path in references.files(attachments):
                if path.suffix == ".json":
                    row = object_json(references.read(path))
                    if (set(row) != {"version", "sha256", "mime", "bytes", "created_at"}
                            or type(row["version"]) is not int or row["version"] != 1
                            or not isinstance(row["sha256"], str) or row["sha256"] != path.stem
                            or not _HASH.fullmatch(row["sha256"]) or not isinstance(row["mime"], str)
                            or type(row["bytes"]) is not int or row["bytes"] < 0
                            or type(row["created_at"]) not in {int, float}):
                        raise MediaRetentionError("invalid attachment sidecar")
                    assets[path] = generation(path.lstat())
                else:
                    if not _HASH.fullmatch(path.stem) or path.parent.name != path.stem[:2]:
                        raise MediaRetentionError("unknown attachment blob representation")
                    assets[path] = generation(path.lstat())
        staging = custody.root / ".staging"
        if staging.exists() or staging.is_symlink():
            for path in references.files(staging):
                if not re.fullmatch(r"[0-9a-f]{32}\.[A-Za-z0-9]+", path.name):
                    raise MediaRetentionError("unknown attachment staging record")
        generated_roots = {Path(cast(str, row["path"])) for row in declarations if row["kind"] == "generated"}
        standard_generated = custody.root / "generated"
        if standard_generated.exists() or standard_generated.is_symlink():
            generated_roots.add(standard_generated)
        for generated in sorted(generated_roots):
            for sidecar in references.files(generated):
                if sidecar.suffix != ".json":
                    assets[sidecar] = generation(sidecar.lstat())
                    continue
                row = object_json(references.read(sidecar))
                required = {"id", "kind", "name", "path", "mime", "bytes", "sha256", "prompt", "model", "provider", "source_images", "created_at"}
                if (set(row) != required or row.get("kind") not in {"image", "video", "file"}
                        or not isinstance(row["path"], str) or Path(row["path"]).with_suffix(".json") != sidecar
                        or type(row["bytes"]) is not int or row["bytes"] < 0
                        or not isinstance(row["sha256"], str) or not _HASH.fullmatch(row["sha256"])
                        or not isinstance(row["source_images"], list)
                        or any(not isinstance(row[name], str) for name in ("id", "name", "mime", "prompt", "model", "provider", "created_at"))):
                    raise MediaRetentionError("invalid generated media sidecar")
                references.scan(cast(list[object], row["source_images"]), key="source_images")
                assets[sidecar] = generation(sidecar.lstat())
        for claim in temporary:
            if claim.path.exists() or claim.path.is_symlink():
                info = claim.path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise MediaRetentionError("invalid temporary media generation")
                assets[claim.path] = generation(info)
    except (OSError, ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        reasons.append(f"{type(exc).__name__}: {exc}")
    return MediaReferenceEvidence(
        frozenset(references.hashes),
        frozenset(references.paths | references.candidate_paths),
        not reasons,
        tuple(reasons),
        tuple(identities),
        cast(int, registry["generation"]),
        tuple(pending),
        tuple(temporary),
        tuple(assets.items()),
    )
