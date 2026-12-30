from __future__ import annotations

import json
from pathlib import Path

from kohaku.remote.operations import (
    CONTRACT_PATH,
    load_registry,
    mobile_frame_allowed,
    owner_operation,
)

ROOT = Path(__file__).resolve().parents[2]
MOBILE_CONTRACT = ROOT / "mobile/contracts/operations-v1.json"


def test_contract_copies_are_identical() -> None:
    assert CONTRACT_PATH.read_bytes() == MOBILE_CONTRACT.read_bytes()


def test_registry_matches_m36_inventory() -> None:
    inventory = json.loads((ROOT / "mobile/contracts/desktop-parity.json").read_text())
    expected = {
        row["native"]["operation"]
        for category in inventory["categories"]
        for row in category["rows"]
        if row.get("native")
    }
    registry = load_registry()
    assert set(registry.operations) == expected
    assert len(registry.operations) == 158
    assert all(spec.enabled for spec in registry.operations.values())
    artifacts_op = registry.by_id("sessions.artifacts")
    assert artifacts_op is not None
    assert artifacts_op.path == "/api/sessions/{key}/artifacts"
    delegated_children = registry.by_id("sessions.delegated_children")
    assert delegated_children is not None
    assert delegated_children.scope == "chat.read"
    assert delegated_children.path == "/api/sessions/{key}/delegated-children"


def test_process_reads_and_websocket_control_have_distinct_mobile_scopes() -> None:
    registry = load_registry()
    for path in (
        "/api/sessions/websocket%3Aa/processes",
        "/api/sessions/websocket%3Aa/processes/aaaaaaaaaaaa/output?max_chars=4",
    ):
        spec = registry.match_read(path)
        assert spec is not None and spec.method == "GET" and spec.scope == "chat.read"
    stop = registry.mutations["process.terminate"]
    assert (stop.ws_type, stop.path, stop.method, stop.scope) == ("webui_request", None, None, "owner")
    frame = {"type": "webui_request", "action": stop.action}
    assert mobile_frame_allowed(("owner", "chat.write"), frame)
    for scopes in (("chat.read", "chat.write"), ("owner", "chat.read"), ("chat.read",)):
        assert not mobile_frame_allowed(scopes, frame)


def test_workspace_changes_reads_are_owner_scoped_bounded_operations() -> None:
    registry = load_registry()
    expected = {
        "/api/sessions/websocket%3Aa/workspace-changes?scope=branch": "sessions.workspace_changes",
        "/api/sessions/websocket%3Aa/workspace-changes/diff?scope=branch&path=a.txt": (
            "sessions.workspace_change_diff"
        ),
    }
    for path, operation in expected.items():
        spec = registry.match_read(path)
        assert spec is not None and spec.id == operation
        assert spec.method == "GET" and spec.scope == "owner" and spec.replay == "none"
        assert spec.max_response_bytes and spec.timeout_s == 30


def test_enabled_mutations_match_websocket_source_routes() -> None:
    import ast

    tree = ast.parse((ROOT / "kohaku/webui/ws_http.py").read_text())
    source: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "WEBSOCKET_MUTATION_ROUTES":
            assert isinstance(node.value, ast.Dict)
            for key, value in zip(node.value.keys, node.value.values):
                if isinstance(key, ast.Constant) and isinstance(value, ast.Constant):
                    source[key.value] = value.value
    settings_source: set[str] = set()
    settings_tree = ast.parse((ROOT / "kohaku/webui/settings_routes.py").read_text())
    for node in ast.walk(settings_tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            settings_source.add(node.value)
    registry = load_registry()
    for action, spec in registry.mutations.items():
        if not spec.enabled:
            continue
        if action == "session.delete":
            assert spec.path == "/api/sessions/{key}/delete"
        elif action.startswith("settings.channel.connect."):
            assert spec.path.startswith("/api/settings/channels/{channel}/connect/")
        elif action == "settings.superagent.model_routing.update":
            assert source.get(action) == spec.path, action
        elif action.startswith("settings."):
            assert spec.path in settings_source, action
        else:
            assert source.get(action) == spec.path, action


def test_workspace_operations_are_enabled_and_local_only_actions_stay_excluded() -> None:
    registry = load_registry()
    for operation in (
        "workspace.grant.revoke",
        "workspace.repository.discover",
        "workspace.repository.forget",
        "workspace.repository.remember",
        "workspace.folder.edit",
        "workspace.access.add_folder",
        "workspace.access.allow_once",
        "workspace.access.cancel",
        "workspace.access.continue",
        "workspace.access.resolve",
    ):
        assert owner_operation(registry, operation).enabled
    for operation in (
        "workspace.grant.upsert",
        "workspace.access.prepare_full",
        "workspace.access.mode.set",
        "workspace.directories.roots",
        "workspace.directories.list",
        "workspace.directories.resolve",
    ):
        assert owner_operation(registry, operation).enabled
    for operation in (
        "devices.remote.enable",
        "devices.remote.pairing_start",
        "workspace.pick_folder",
    ):
        assert registry.by_id(operation) is None


def test_read_matching_is_allowlisted_and_rejects_traversal() -> None:
    registry = load_registry()
    assert registry.match_read("/api/sessions") is not None
    assert registry.match_read("/api/sessions/websocket%3Aabc/webui-thread?limit=2") is not None
    delegated = registry.match_read(
        "/api/sessions/websocket%3Aabc/delegated-children?limit=2&before=cursor"
    )
    assert delegated is not None and delegated.id == "sessions.delegated_children"
    assert registry.match_read("/api/media/abc/payload") is not None
    assert registry.match_read("/api/settings") is not None
    assert registry.match_read("/api/unknown") is None
    assert registry.match_read("/mobile/v1/read") is None
    assert registry.match_read("https://evil.example/api/sessions") is None
    assert registry.match_read("/api/../secret") is None
    assert registry.match_read("//evil/api/sessions") is None


def test_every_enabled_operation_has_bounds_and_replay_policy() -> None:
    registry = load_registry()
    for spec in registry.operations.values():
        if not spec.enabled:
            continue
        chat_reads = {
            "sessions.delegated_children",
            "sessions.processes",
            "sessions.process_output",
            "projects.overview.read",
            "projects.detail.read",
        }
        assert spec.scope == ("chat.read" if spec.id in chat_reads else "owner")
        assert spec.timeout_s is not None and spec.timeout_s > 0
        if spec.kind in {"mutation", "attachment"}:
            assert spec.max_request_bytes is not None and spec.max_request_bytes > 0
            assert spec.replay in {"submit", "none"}
        if spec.kind == "read":
            assert spec.max_response_bytes is not None and spec.max_response_bytes > 0


def test_creation_exits_are_owner_scoped_and_bounded() -> None:
    registry = load_registry()
    for action in ("projects.launch.abandon", "projects.worktree.discard", "projects.worktree.remove"):
        spec = owner_operation(registry, action)
        assert spec.enabled and spec.replay == "submit" and spec.max_request_bytes == 65536
        assert spec.path == "/api/" + action.replace(".", "/")
        assert mobile_frame_allowed(("owner", "chat.write"), {"type": "webui_request", "action": action})
        assert not mobile_frame_allowed(("chat.write",), {"type": "webui_request", "action": action})


def test_project_export_is_desktop_only_not_a_detail_template_match() -> None:
    registry = load_registry()
    for path in ("/api/projects/export", "/api/projects/export?project_id=p"):
        assert registry.match_read(path) is None


def test_live_view_frames_are_view_only_and_take_over_needs_write() -> None:
    registry = load_registry()
    for kind in (
        "computer_use_subscribe", "computer_use_unsubscribe",
        "browser_view_subscribe", "browser_view_unsubscribe",
        "browser_view_frames_subscribe", "browser_view_frames_unsubscribe",
    ):
        assert any(spec.enabled for spec in registry.ws_frames[kind]), kind
        frame = (
            {"type": kind, "session": "websocket:a"}
            if kind.startswith("browser_view_frames_")
            else {"type": kind}
        )
        assert mobile_frame_allowed(("owner", "chat.read"), frame), kind
        assert mobile_frame_allowed(("owner", "chat.read", "chat.write"), frame), kind
        for scopes in (("chat.read",), ("owner",), ("owner", "chat.write"), ()):
            assert not mobile_frame_allowed(scopes, frame), (kind, scopes)

    for write_frame in (
        {"type": "browser_take_control", "session": "websocket:a", "held": True},
        {"type": "browser_close", "session": "websocket:a"},
    ):
        assert mobile_frame_allowed(("owner", "chat.write"), write_frame)
        for scopes in (("owner", "chat.read"), ("chat.write",), ("chat.read",)):
            assert not mobile_frame_allowed(scopes, write_frame)


def test_screen_window_stop_is_not_exposed_to_mobile() -> None:
    registry = load_registry()
    for kind in ("computer_use_stop", "computer_use_stop_all"):
        assert kind not in registry.ws_frames
        assert not mobile_frame_allowed(("owner", "chat.read", "chat.write"), {"type": kind})
