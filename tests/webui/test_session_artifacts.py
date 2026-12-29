"""Session artifacts projection, caching, HTTP route, and retention safety tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from websockets.datastructures import Headers
from websockets.http11 import Request

from kohaku.attachments._inventory import References, inspect_webui
from kohaku.bus.queue import MessageBus
from kohaku.channels.websocket.runtime import WebSocketConfig
from kohaku.config.loader import get_config_path, set_config_path
from kohaku.config.paths import get_media_dir, get_webui_dir
from kohaku.session.manager import SessionManager
from kohaku.webui.gateway_services import build_gateway_services
from kohaku.webui.session_artifacts import (
    build_session_artifacts_payload,
    collect_session_artifacts,
    load_or_build_session_artifacts_index,
    resolve_session_artifact_path,
    session_artifacts_index_path,
)
from kohaku.webui.transcript import (
    append_transcript_object,
    delete_webui_transcript,
    read_transcript_lines,
    webui_transcript_signature,
)


def _media_event(path: Path, *, name: str = "hero.png", mime: str = "image/png") -> dict[str, object]:
    return {
        "phase": "end",
        "name": "generate_image",
        "call_id": "call-img",
        "arguments": {"prompt": "hero"},
        "result": json.dumps({"ok": True}),
        "error": None,
        "media_artifacts": [
            {
                "id": "img_1",
                "kind": "image",
                "name": name,
                "path": str(path),
                "mime": mime,
            }
        ],
    }


def _explicit_event(
    path: Path,
    *,
    kind: str = "plan",
    title: str = "Auth Migration Plan",
) -> dict[str, object]:
    return {
        "phase": "end",
        "name": "publish_artifact",
        "call_id": "call-plan",
        "arguments": {"title": title},
        "result": json.dumps({"ok": True}),
        "error": None,
        "session_artifacts": [
            {
                "kind": kind,
                "title": title,
                "path": str(path),
                "mime": "text/markdown",
            }
        ],
    }


def test_collect_merges_explicit_media_and_inferred_with_precedence(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    media = tmp_path / "media" / "generated" / "hero.png"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"png")
    pdf = workspace / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    code = workspace / "app.py"
    code.write_text("print(1)\n", encoding="utf-8")
    plan = workspace / "plan.md"
    plan.write_text("# Plan\n", encoding="utf-8")
    deleted_csv = workspace / "temp.csv"

    records = [
        # Created deliverable PDF -> inferred document; created .py -> excluded
        {
            "event": "file_edit",
            "turn_id": "t1",
            "created_at_ms": 1_700_000_001_000,
            "edits": [
                {
                    "path": "report.pdf",
                    "absolute_path": str(pdf),
                    "operation": "create",
                    "status": "done",
                },
                {
                    "path": "app.py",
                    "absolute_path": str(code),
                    "operation": "create",
                    "status": "done",
                },
                {
                    "path": "temp.csv",
                    "absolute_path": str(deleted_csv),
                    "operation": "create",
                    "status": "done",
                },
            ],
        },
        # Subsequent edit to report.pdf bumps updatedAt without duplicating
        {
            "event": "file_edit",
            "turn_id": "t2",
            "created_at_ms": 1_700_000_002_000,
            "edits": [
                {
                    "path": "report.pdf",
                    "absolute_path": str(pdf),
                    "operation": "edit",
                    "status": "done",
                },
                {
                    "path": "temp.csv",
                    "absolute_path": str(deleted_csv),
                    "operation": "delete",
                    "status": "done",
                },
            ],
        },
        # Generated image via media_artifacts
        {
            "event": "message",
            "kind": "progress",
            "turn_id": "t3",
            "created_at_ms": 1_700_000_003_000,
            "tool_events": [_media_event(media)],
        },
        # Explicit plan artifact
        {
            "event": "message",
            "kind": "progress",
            "turn_id": "t4",
            "created_at_ms": 1_700_000_004_000,
            "tool_events": [_explicit_event(plan, kind="plan", title="Auth Migration Plan")],
        },
        # Shell-produced HTML observed in tool output and referenced in reply
        {
            "event": "message",
            "kind": "progress",
            "turn_id": "t5",
            "created_at_ms": 1_700_000_005_000,
            "tool_events": [
                {
                    "phase": "end",
                    "name": "exec",
                    "call_id": "call-sh",
                    "arguments": {"command": "build-report"},
                    "result": f"Wrote {workspace / 'summary.html'}",
                    "error": None,
                }
            ],
        },
        {
            "event": "stream_end",
            "turn_id": "t5",
            "created_at_ms": 1_700_000_005_100,
            "text": "Generated `summary.html` for review.",
        },
    ]

    items = collect_session_artifacts(records)
    titles_and_kinds = [(item["title"], item["kind"], item["source"]) for item in items]
    assert titles_and_kinds == [
        ("summary.html", "document", "inferred"),
        ("Auth Migration Plan", "plan", "explicit"),
        ("hero.png", "media", "media_tool"),
        ("report.pdf", "document", "inferred"),
    ]
    report = next(item for item in items if item["title"] == "report.pdf")
    assert report["createdAt"] == 1_700_000_001_000
    assert report["updatedAt"] == 1_700_000_002_000


def test_cache_persists_under_index_dir_and_passes_media_retention_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prev_config = get_config_path()
    set_config_path(tmp_path / "config.json")
    try:
        session_key = "websocket:artifacts-cache"
        media_dir = get_media_dir()
        img = media_dir / "generated" / "2026-12-06" / "img_cache.png"
        img.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(b"\x89PNG\r\n\x1a\n")

        append_transcript_object(
            session_key,
            {
                "event": "message",
                "kind": "progress",
                "turn_id": "t1",
                "created_at_ms": 1_700_000_001_000,
                "tool_events": [_media_event(img, name="img_cache.png")],
            },
        )
        sig = webui_transcript_signature(session_key)
        calls = 0

        def _load() -> list[dict[str, object]]:
            nonlocal calls
            calls += 1
            return read_transcript_lines(session_key)

        first = load_or_build_session_artifacts_index(session_key, signature=sig, records_loader=_load)
        assert len(first) == 1
        assert calls == 1

        cache_path = session_artifacts_index_path(session_key)
        assert cache_path.is_file()
        assert cache_path.parent.name.endswith(".index")

        # Second call hits cache without reloading transcript.
        second = load_or_build_session_artifacts_index(session_key, signature=sig, records_loader=_load)
        assert second == first
        assert calls == 1

        # Media retention inventory must accept the cached index file without MediaRetentionError.
        refs = References(media_dir)
        inspect_webui(get_webui_dir(), refs)

        # Deleting the transcript cleans up the .index directory including session-artifacts.json.
        delete_webui_transcript(session_key)
        assert not cache_path.exists()
    finally:
        set_config_path(prev_config)


def test_build_payload_filters_paginates_and_drops_deleted_files(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    workspace = tmp_path / "workspace"
    media_root.mkdir()
    workspace.mkdir()

    img = media_root / "generated" / "a.png"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"1234")
    doc = workspace / "docs" / "report.pdf"
    doc.parent.mkdir(parents=True)
    doc.write_bytes(b"123456")
    missing = workspace / "gone.pdf"

    indexed = collect_session_artifacts(
        [
            {
                "event": "file_edit",
                "turn_id": "t1",
                "created_at_ms": 1_000,
                "edits": [
                    {
                        "path": "docs/report.pdf",
                        "absolute_path": str(doc),
                        "operation": "create",
                        "status": "done",
                    },
                    {
                        "path": "gone.pdf",
                        "absolute_path": str(missing),
                        "operation": "create",
                        "status": "done",
                    },
                ],
            },
            {
                "event": "progress",
                "turn_id": "t2",
                "created_at_ms": 2_000,
                "tool_events": [_media_event(img, name="a.png")],
            },
        ]
    )

    payload = build_session_artifacts_payload(
        indexed,
        session_key="websocket:c1",
        media_root=media_root,
        workspace_root=workspace,
        sign_path=lambda p: {"url": f"/signed/{p.name}"},
        cursor=0,
        limit=1,
    )
    assert payload["total"] == 2
    assert payload["counts"] == {"plan": 0, "document": 1, "media": 1}
    assert len(payload["artifacts"]) == 1
    assert payload["artifacts"][0]["url"] == "/signed/a.png"
    assert payload["next"] == "1"

    doc_only = build_session_artifacts_payload(
        indexed,
        session_key="websocket:c1",
        media_root=media_root,
        workspace_root=workspace,
        sign_path=lambda p: {"url": f"/signed/{p.name}"},
        kind="document",
    )
    assert doc_only["total"] == 1
    assert doc_only["counts"] == {"plan": 0, "document": 1, "media": 1}
    assert doc_only["artifacts"][0]["path"] == "docs/report.pdf"
    assert doc_only["artifacts"][0]["url"] is None


def test_resolve_session_artifact_path_matches_exact_and_enforces_media_root(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    media_root.mkdir()
    workspace.mkdir()
    outside.mkdir()

    good_img = media_root / "generated" / "ok.png"
    good_img.parent.mkdir(parents=True)
    good_img.write_bytes(b"ok")
    escaped_img = outside / "secret.png"
    escaped_img.write_bytes(b"secret")

    indexed = collect_session_artifacts(
        [
            {
                "event": "progress",
                "turn_id": "t1",
                "created_at_ms": 1_000,
                "tool_events": [_media_event(good_img, name="ok.png")],
            },
            {
                "event": "progress",
                "turn_id": "t2",
                "created_at_ms": 2_000,
                "tool_events": [_media_event(escaped_img, name="secret.png")],
            },
        ]
    )

    assert resolve_session_artifact_path(
        indexed, str(good_img), workspace_root=workspace, media_root=media_root,
    ) == good_img.resolve()
    assert resolve_session_artifact_path(
        indexed, str(escaped_img), workspace_root=workspace, media_root=media_root,
    ) is None
    assert resolve_session_artifact_path(
        indexed, str(media_root / "generated" / "other.png"), workspace_root=workspace, media_root=media_root,
    ) is None


@pytest.mark.asyncio
async def test_session_artifacts_http_endpoint(tmp_path: Path) -> None:
    prev_config = get_config_path()
    set_config_path(tmp_path / "config.json")
    try:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        pdf = workspace / "brief.pdf"
        pdf.write_bytes(b"%PDF-1.4")

        session_key = "websocket:http-artifacts"
        append_transcript_object(
            session_key,
            {
                "event": "file_edit",
                "turn_id": "t1",
                "created_at_ms": 1_000,
                "edits": [
                    {
                        "path": "brief.pdf",
                        "absolute_path": str(pdf),
                        "operation": "create",
                        "status": "done",
                    }
                ],
            },
        )

        bus = MessageBus()
        sessions = SessionManager(workspace, sessions_root=tmp_path / "sessions")
        services = build_gateway_services(
            config=WebSocketConfig(host="127.0.0.1", port=29998, path="/"),
            bus=bus,
            session_manager=sessions,
            static_dist_path=None,
            workspace_path=workspace,
            default_restrict_to_workspace=True,
            runtime_model_name=None,
            runtime_surface="webui",
            runtime_capabilities_overrides=None,
        )
        token = services.tokens.issue_api_token(60)
        req = Request(
            path="/api/sessions/websocket%3Ahttp-artifacts/artifacts?kind=document",
            headers=Headers([("Authorization", f"Bearer {token}")]),
        )
        response = await services.http._handle_session_artifacts(req, "websocket%3Ahttp-artifacts")
        assert response.status_code == 200
        body = json.loads(response.body.decode("utf-8"))
        assert body["total"] == 1
        assert body["artifacts"][0]["title"] == "brief.pdf"
        assert body["artifacts"][0]["kind"] == "document"

        bad_kind_req = Request(
            path="/api/sessions/websocket%3Ahttp-artifacts/artifacts?kind=bogus",
            headers=Headers([("Authorization", f"Bearer {token}")]),
        )
        bad_resp = await services.http._handle_session_artifacts(bad_kind_req, "websocket%3Ahttp-artifacts")
        assert bad_resp.status_code == 400
    finally:
        set_config_path(prev_config)


@pytest.mark.parametrize("encoding", ["structured", "json", "mapping"])
def test_generated_media_is_browsable_in_artifacts(tmp_path: Path, encoding: str) -> None:
    from kohaku.webui.generated_assets import build_generated_assets_payload

    media = tmp_path / "media"
    media.mkdir()
    image = media / "frame.png"
    video = media / "movie"
    image.write_bytes(b"image")
    video.write_bytes(b"video")
    video.with_suffix(".json").write_text(json.dumps({"mime": "video/mp4"}))
    items = [
        {"path": str(image), "mime": "application/octet-stream"},
        {"path": str(video)},
        {"path": str(media / "missing.png")},
    ]
    event: dict[str, object] = {"phase": "end", "name": "generate", "call_id": "one"}
    if encoding == "structured":
        event["media_artifacts"] = items
    else:
        result = {"artifacts": items}
        event["result"] = json.dumps(result) if encoding == "json" else result
    records = [{"event": "message", "tool_events": [event]}]

    def sign(path: Path) -> dict[str, str]:
        return {"url": "/media/" + path.name}

    assets = build_generated_assets_payload(
        records, session_key="chat", media_root=media, sign_path=sign,
    )
    artifacts = build_session_artifacts_payload(
        collect_session_artifacts(records), session_key="chat", media_root=media,
        sign_path=sign, kind="media",
    )
    expected = {
        (item["path"], item["mime"], item["url"])
        for group in assets["groups"] for item in group["artifacts"]
    }
    assert len(expected) == 2
    assert {
        (item["previewPath"], item["mime"], item["url"]) for item in artifacts["artifacts"]
    } == expected
