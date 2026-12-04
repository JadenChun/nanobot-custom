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
