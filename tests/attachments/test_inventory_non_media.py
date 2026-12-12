"""Tests that non-media tool arguments and arbitrary JSON tool outputs never trigger MediaRetentionError."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kohaku.attachments._inventory import References
from kohaku.attachments._media import MediaRetentionError


def test_non_media_tool_arguments_with_empty_or_relative_path_do_not_raise(tmp_path: Path) -> None:
    refs = References(root=tmp_path / "media")
    refs.scan(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "repository_catalog",
                        "arguments": json.dumps(
                            {
                                "action": "list",
                                "label": "",
                                "name": "",
                                "path": "",
                                "purpose": "",
                            }
                        ),
                    },
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "../relative/file.py"}),
                    },
                },
            ],
            "toolCalls": [
                {"name": "repository_catalog", "args": {"action": "list", "path": ""}},
                {"name": "inspect", "args": {"path": None}},
            ],
        }
    )
    assert refs.paths == set()


def test_arbitrary_json_tool_output_does_not_raise_but_still_collects_real_media(
    tmp_path: Path,
) -> None:
    media_root = tmp_path / "media"
    real_hash = "a" * 64
    real_media_path = str(media_root / "attachments" / "aa" / f"{real_hash}.png")
    schema_like_output = json.dumps(
        {
            "properties": {
                "path": {"type": "string", "default": ""},
                "empty_path": {"path": ""},
                "null_path": {"path": None},
                "relative_path": {"path": "../models/file.gguf"},
                "sha256": "not-a-64-hex-hash",
                "artifacts": {"type": "array"},
                "media": "image",
            },
            "actual_saved_image": {"path": real_media_path},
        }
    )
    refs = References(root=media_root)
    refs.scan({"role": "tool", "content": schema_like_output})
    assert Path(real_media_path) in refs.paths
    assert real_hash in refs.hashes


@pytest.mark.parametrize(
    "record",
    [
        {"attachments": [{"path": ""}]},
        {"attachments": [{"path": None}]},
        {"attachments": [{"path": "../escape.png"}]},
        {"display_message": {"media": [{"path": None}]}},
        {"display_message": {"media": [{"path": ""}]}},
    ],
)
def test_corrupted_declared_media_records_still_fail_closed(
    tmp_path: Path,
    record: dict[str, object],
) -> None:
    refs = References(root=tmp_path / "media")
    with pytest.raises(MediaRetentionError):
        refs.scan(record)


def test_json_followed_by_shell_status_text_does_not_raise(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    sha_a = "3b9b8e7bca29d94b89581b7c9c94937dc5708b0ff9ff0767a756918abdab08bf"
    sha_b = "2788ed67c16a9606bf881cafd61a05c3f189f08bcf8257cbdc3e0adaefc3681c"
    manifest = json.dumps(
        {
            "short": {"tokens": 12315, "sha256": sha_a},
            "long": {"tokens": 261470, "sha256": sha_b},
        },
        indent=2,
    )
    shell_output = f"{manifest}\nstart_epoch_s=1796407137.123\nend_epoch_s=1796407138.456\nexit=0\n"
    refs = References(root=media_root)
    refs.scan({"role": "tool", "name": "exec", "content": shell_output})
    assert sha_a in refs.hashes
    assert sha_b in refs.hashes


def test_truncated_or_jsonl_tool_output_with_media_keys_does_not_raise(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    real_hash = "c" * 64
    real_path = str(media_root / "generated" / f"{real_hash}.png")
    truncated = f'{{"artifacts": [{{"path": "{real_path}", "sha256": "{real_hash}"'
    jsonl = (
        json.dumps({"event": "one", "sha256": "d" * 64})
        + "\n"
        + json.dumps({"event": "two", "artifacts": [{"path": "../relative.bin"}]})
    )
    refs = References(root=media_root)
    refs.scan({"role": "tool", "name": "read_file", "content": truncated})
    refs.scan({"role": "tool", "name": "exec", "content": jsonl})
    assert real_hash in refs.hashes
    assert "d" * 64 in refs.hashes
    assert Path(real_path) in refs.paths


def test_free_text_relative_markdown_breadcrumbs_and_artifact_prose_do_not_raise(
    tmp_path: Path,
) -> None:
    refs = References(root=tmp_path / "media")
    refs.scan(
        {
            "role": "tool",
            "name": "read_file",
            "content": (
                "artifact: build log summary\n"
                "See ![architecture](../docs/arch.png) and [file: ../notes.txt]\n"
                "Invalid link ![broken](/api/media/not-valid)\n"
            ),
        }
    )
    assert refs.paths == set()
