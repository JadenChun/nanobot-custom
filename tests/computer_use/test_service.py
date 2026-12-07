"""ComputerUseService unit tests (design §11 "Unit"), driven by FakeCuaAdapter."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from kohaku.computer_use.service import ComputerUseError, ComputerUseService, jpeg_size
from kohaku.config.schema import ComputerUseConfig
from tests.computer_use.fake_adapter import FakeCuaAdapter, FakeWindow, fake_jpeg, outcome

SAFARI_1 = "100:1"
SAFARI_2 = "100:2"
TEXTEDIT = "200:7"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(tmp_path: Path, adapter: FakeCuaAdapter | None = None, **cfg: object):
    adapter = adapter or FakeCuaAdapter([
        FakeWindow(100, 1, "Safari", "Docs"),
        FakeWindow(100, 2, "Safari", "Mail"),
        FakeWindow(200, 7, "TextEdit"),
        FakeWindow(300, 3, "Kohaku"),
        FakeWindow(400, 4, "SecurityAgent"),
    ])
    clock = Clock()
    service = ComputerUseService(
        ComputerUseConfig.model_validate(cfg), adapter,
        audit_path=tmp_path / "audit.jsonl", protected_pids=[999], clock=clock,
    )
    service.wait_poll_s = 0
    return service, adapter, clock


async def expect_code(code: str, coro: object) -> ComputerUseError:
    with pytest.raises(ComputerUseError) as info:
        await coro  # type: ignore[misc]
    assert info.value.code == code
    return info.value


# -- availability ------------------------------------------------------------

async def test_missing_extra_reports_unavailable(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path, FakeCuaAdapter(available=False))
    await expect_code("unavailable", service.list_windows("s1"))


def test_config_defaults_disabled() -> None:
    cfg = ComputerUseConfig()
    assert cfg.enabled is False
    assert cfg.snapshot_max_edge == 1280 and cfg.snapshot_max_bytes == 800_000
    assert "org.kohaku.desktop" in cfg.protected_apps


# -- leases ------------------------------------------------------------------

async def test_window_busy_for_second_session(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    await service.acquire("s1", SAFARI_1)
    err = await expect_code("window_busy", service.acquire("s2", SAFARI_1))
    assert err.held_by == "s1"
    windows = {w["window_id"]: w for w in await service.list_windows("s2")}
    assert windows[SAFARI_1]["held_by"] == "s1"


async def test_parallel_sessions_on_two_windows_of_one_app(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", SAFARI_1)
    await service.acquire("s2", SAFARI_2)
    obs1, obs2 = await asyncio.gather(service.observe("s1", SAFARI_1), service.observe("s2", SAFARI_2))
    r1, r2 = await asyncio.gather(
        service.act("s1", SAFARI_1, "click", target=obs1["elements"][0]["ref"]),
        service.act("s2", SAFARI_2, "click", target=obs2["elements"][1]["ref"]),
    )
    assert r1["outcome"]["effect"] == r2["outcome"]["effect"] == "confirmed"
    sent = {(s, r["window_id"], r.get("element_token")) for s, r in adapter.acts}
    assert ("s1", 1, obs1["snapshot"] + ":0") in sent
    assert ("s2", 2, obs2["snapshot"] + ":1") in sent
    assert sorted(adapter.sessions_started) == ["s1", "s2"]


async def test_not_leased(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    await expect_code("not_leased", service.observe("s1", TEXTEDIT))
    await service.acquire("s2", TEXTEDIT)
    await expect_code("not_leased", service.act("s1", TEXTEDIT, "click", target={"x": 1, "y": 1}))


async def test_release_on_idle(tmp_path: Path) -> None:
    service, _, clock = make(tmp_path, lease_idle_minutes=10)
    await service.acquire("s1", TEXTEDIT)
    clock.now += 9 * 60
    await service.observe("s1", TEXTEDIT)  # use refreshes the lease
    clock.now += 10 * 60 + 1
    await expect_code("not_leased", service.observe("s1", TEXTEDIT))
    await service.acquire("s2", TEXTEDIT)  # free for others now


async def test_release_on_window_close(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    adapter.close_window(200, 7)
    await expect_code("window_id_not_found", service.observe("s1", TEXTEDIT))
    assert service.held_by(TEXTEDIT) is None


async def test_release_on_window_close_seen_by_list_windows(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    adapter.close_window(200, 7)
    await service.list_windows("s2")
    assert service.held_by(TEXTEDIT) is None


async def test_release_on_session_end(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", SAFARI_1)
    await service.acquire("s1", TEXTEDIT)
    await service.end_session("s1")
    assert service.held_by(SAFARI_1) is None and service.held_by(TEXTEDIT) is None
    assert adapter.sessions_ended == ["s1"]
    await service.acquire("s1", SAFARI_1)  # ending is not Stop: no `stopped`


async def test_release_requires_holder(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    await service.acquire("s1", SAFARI_1)
    await expect_code("not_leased", service.release("s2", SAFARI_1))
    await service.release("s1", SAFARI_1)
    assert service.held_by(SAFARI_1) is None


# -- refs ----------------------------------------------------------------------

async def test_stale_ref_after_new_snapshot(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    first = await service.observe("s1", TEXTEDIT)
    old_ref = first["elements"][0]["ref"]
    second = await service.observe("s1", TEXTEDIT)
    assert old_ref not in {e["ref"] for e in second["elements"]}
    await expect_code("stale_ref", service.act("s1", TEXTEDIT, "click", target=old_ref))
    assert adapter.acts == []  # nothing was sent
    new_ref = second["elements"][0]["ref"]
    await service.act("s1", TEXTEDIT, "click", target=new_ref)
    assert adapter.acts[-1][1].get("element_token") == second["snapshot"] + ":0"


async def test_ref_without_snapshot_is_stale(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    await expect_code("stale_ref", service.act("s1", TEXTEDIT, "click", target="@e1"))


async def test_refs_are_per_session(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    obs = await service.observe("s1", TEXTEDIT)
    await service.release("s1", TEXTEDIT)
    await service.acquire("s2", TEXTEDIT)
    await expect_code("stale_ref", service.act("s2", TEXTEDIT, "click", target=obs["elements"][0]["ref"]))


async def test_cua_stale_element_token_maps_to_stale_ref(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    obs = await service.observe("s1", TEXTEDIT)
    adapter.next_outcomes = [outcome("refused", code="stale_element_token", route=None)]
    ref = obs["elements"][0]["ref"]
    await expect_code("stale_ref", service.act("s1", TEXTEDIT, "click", target=ref))
    await expect_code("stale_ref", service.act("s1", TEXTEDIT, "click", target=ref))
    assert len(adapter.acts) == 1


# -- coordinates and images ---------------------------------------------------

async def test_coordinate_scaling_model_image_to_cua(tmp_path: Path) -> None:
    adapter = FakeCuaAdapter([FakeWindow(1, 1, "Preview", cua_size=(2560, 1600), jpeg_size=(1280, 800))])
    service, _, _ = make(tmp_path, adapter)
    await service.acquire("s1", "1:1")
    obs = await service.observe("s1", "1:1")
    assert (obs["image_width"], obs["image_height"]) == (1280, 800)
    await service.act("s1", "1:1", "click", target={"x": 100, "y": 50})
    await service.act("s1", "1:1", "drag", target={"x": 10, "y": 10}, to={"x": 20, "y": 30})
    click, drag = adapter.acts[0][1], adapter.acts[1][1]
    assert (click.get("x"), click.get("y")) == (200, 100)
    assert (drag.get("x"), drag.get("y"), drag.get("to_x"), drag.get("to_y")) == (20, 20, 40, 60)


async def test_coordinates_identity_when_cua_already_reduced(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    await service.observe("s1", TEXTEDIT)
    await service.act("s1", TEXTEDIT, "click", target={"x": 640, "y": 400})
    assert (adapter.acts[0][1].get("x"), adapter.acts[0][1].get("y")) == (640, 400)


async def test_observe_requests_reduced_jpeg_within_budget(tmp_path: Path) -> None:
    adapter = FakeCuaAdapter([FakeWindow(1, 1, "Big", jpeg_pad=900_000)])
    service, _, _ = make(tmp_path, adapter)
    await service.acquire("s1", "1:1")
    obs = await service.observe("s1", "1:1")
    assert obs["image"] is not None and len(obs["image"]) <= 800_000
    assert adapter.captures[0]["max_edge"] == 1280
    assert len(adapter.captures) > 1  # re-captured smaller; never an action


async def test_observe_drops_image_when_never_within_budget(tmp_path: Path) -> None:
    adapter = FakeCuaAdapter([FakeWindow(1, 1, "Huge", jpeg_pad=50_000_000)])
    service, _, _ = make(tmp_path, adapter)
    await service.acquire("s1", "1:1")
    obs = await service.observe("s1", "1:1")
    assert obs["image"] is None and "size budget" in obs.get("note", "")
    assert obs["elements"]


async def test_worker_start_prompts_once_for_missing_macos_grants(tmp_path: Path) -> None:
    adapter = FakeCuaAdapter([FakeWindow(1, 1, "TextEdit")])
    adapter.permission_status["screen_recording"] = False
    service, _, _ = make(tmp_path, adapter)
    await service.acquire("s1", "1:1")
    await service.observe("s1", "1:1")
    # read-only check, then one prompt; later reads never prompt again
    assert adapter.permission_calls[:2] == [False, True]
    assert adapter.permission_calls.count(True) == 1


async def test_no_prompt_when_grants_present_or_not_macos(tmp_path: Path) -> None:
    for platform, granted in (("darwin", True), ("linux", False)):
        adapter = FakeCuaAdapter([FakeWindow(1, 1, "TextEdit")])
        adapter.permission_status["platform"] = platform
        adapter.permission_status["screen_recording"] = granted
        service, _, _ = make(tmp_path, adapter)
        await service.acquire("s1", "1:1")
        await service.observe("s1", "1:1")
        assert True not in adapter.permission_calls


async def test_permission_check_failure_never_blocks_the_tool(tmp_path: Path) -> None:
    adapter = FakeCuaAdapter([FakeWindow(1, 1, "TextEdit")])
    adapter.permission_error = "internal_error"
    adapter.screenshot_error = "px_capture_unavailable"
    service, _, _ = make(tmp_path, adapter)
    await service.acquire("s1", "1:1")
    obs = await service.observe("s1", "1:1")
    assert obs["elements"] and "px_capture_unavailable" in obs.get("note", "")


async def test_permission_hint_names_foreign_owner(tmp_path: Path) -> None:
    adapter = FakeCuaAdapter([FakeWindow(1, 1, "TextEdit")])
    adapter.permission_status.update(screen_recording=False, owner="com.apple.Terminal")
    adapter.screenshot_error = "px_capture_unavailable"
    service, _, _ = make(tmp_path, adapter)
    await service.acquire("s1", "1:1")
    note = (await service.observe("s1", "1:1")).get("note", "")
    assert "not granted to com.apple.Terminal" in note
    assert "not running under the Kohaku desktop app" in note


async def test_cua_permission_error_carries_the_fix(tmp_path: Path) -> None:
    adapter = FakeCuaAdapter([FakeWindow(1, 1, "TextEdit")])
    adapter.permission_status["accessibility"] = False
    service, _, _ = make(tmp_path, adapter)
    await service.acquire("s1", "1:1")
    adapter.observe_error = "accessibility_permission_missing"
    with pytest.raises(ComputerUseError) as info:
        await service.observe("s1", "1:1")
    assert info.value.code == "permission_required"
    assert "Accessibility is not granted to Kohaku" in info.value.message


def test_jpeg_size_parser() -> None:
    assert jpeg_size(fake_jpeg(1280, 720)) == (1280, 720)
    assert jpeg_size(b"\x89PNG....") is None


# -- outcomes -----------------------------------------------------------------

@pytest.mark.parametrize("effect", ["confirmed", "partial", "unverifiable", "suspected_noop", "refused"])
async def test_outcome_passed_through_unchanged(tmp_path: Path, effect: str) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    sent = outcome(effect, code="background_unavailable" if effect == "refused" else None,  # type: ignore[arg-type]
                   escalation={"target": "foreground", "reason": "route_unavailable"})
    adapter.next_outcomes = [sent]
    result = await service.act("s1", TEXTEDIT, "click", target={"x": 1, "y": 1})
    assert result["outcome"] == sent
    assert "verified" not in result["outcome"]


async def test_no_retry_after_unverifiable_or_refused(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    adapter.next_outcomes = [
        outcome("unverifiable"),
        outcome("refused", code="background_unavailable", route=None,
                escalation={"target": "foreground", "reason": "route_unavailable"}),
    ]
    first = await service.act("s1", TEXTEDIT, "type", target={"x": 5, "y": 5}, value="hello")
    second = await service.act("s1", TEXTEDIT, "key", value="Return")
    assert first["outcome"]["effect"] == "unverifiable"
    assert second["outcome"]["code"] == "background_unavailable"
    assert len(adapter.acts) == 2  # exactly one send per call
    assert all(not r["foreground"] for _, r in adapter.acts)  # never escalated by us


async def test_observe_after(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    result = await service.act("s1", TEXTEDIT, "click", target={"x": 1, "y": 1}, observe_after=True)
    assert result["snapshot"] is not None and result["snapshot"]["elements"]


# -- foreground lock ----------------------------------------------------------

async def test_foreground_lock_is_machine_wide(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", SAFARI_1)
    await service.acquire("s2", TEXTEDIT)
    adapter.act_gate = asyncio.Event()
    first = asyncio.create_task(
        service.act("s1", SAFARI_1, "click", target={"x": 1, "y": 1}, foreground=True))
    await adapter.act_entered.wait()
    assert service.lease_states()[SAFARI_1] == "foreground"
    await expect_code("foreground_busy",
                      service.act("s2", TEXTEDIT, "click", target={"x": 1, "y": 1}, foreground=True))
    # background actions from other sessions are not blocked by the lock
    adapter.act_gate.set()
    await service.act("s2", TEXTEDIT, "click", target={"x": 1, "y": 1})
    assert (await first)["outcome"]["effect"] == "confirmed"
    await service.act("s2", TEXTEDIT, "click", target={"x": 1, "y": 1}, foreground=True)
    assert adapter.acts[-1][1]["foreground"] is True


# -- focus pause --------------------------------------------------------------

async def test_focus_pause_returns_user_active(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    service.set_user_active(TEXTEDIT, True)
    assert service.lease_states()[TEXTEDIT] == "paused"
    await expect_code("user_active", service.observe("s1", TEXTEDIT))
    await expect_code("user_active", service.act("s1", TEXTEDIT, "click", target={"x": 1, "y": 1}))
    assert adapter.acts == []
    service.set_user_active(TEXTEDIT, False)
    await service.observe("s1", TEXTEDIT)


# -- Stop ---------------------------------------------------------------------

async def test_stop_cancels_in_flight_ends_session_and_releases(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    adapter.act_gate = asyncio.Event()
    task = asyncio.create_task(service.act("s1", TEXTEDIT, "click", target={"x": 1, "y": 1}))
    await adapter.act_entered.wait()
    await service.stop("s1")
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter.sessions_ended == ["s1"]
    assert service.held_by(TEXTEDIT) is None
    await expect_code("stopped", service.list_windows("s1"))
    await service.list_windows("s1")  # `stopped` is reported once


async def test_stop_all(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", SAFARI_1)
    await service.acquire("s2", TEXTEDIT)
    await service.stop_all()
    assert service.held_by(SAFARI_1) is None and service.held_by(TEXTEDIT) is None
    assert sorted(adapter.sessions_ended) == ["s1", "s2"]
    await expect_code("stopped", service.observe("s1", SAFARI_1))
    await expect_code("stopped", service.observe("s2", TEXTEDIT))


async def test_stop_does_not_affect_other_sessions(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    await service.acquire("s1", SAFARI_1)
    await service.acquire("s2", TEXTEDIT)
    await service.stop("s1")
    await service.observe("s2", TEXTEDIT)


# -- protected targets ---------------------------------------------------------

@pytest.mark.parametrize("key", ["300:3", "400:4"])
async def test_protected_windows_refused_and_hidden(tmp_path: Path, key: str) -> None:
    service, _, _ = make(tmp_path)
    await expect_code("protected_target", service.acquire("s1", key))
    assert key not in {w["window_id"] for w in await service.list_windows("s1")}


async def test_protected_by_gateway_pid(tmp_path: Path) -> None:
    adapter = FakeCuaAdapter([FakeWindow(999, 1, "python3")])
    service, _, _ = make(tmp_path, adapter)
    await expect_code("protected_target", service.acquire("s1", "999:1"))


async def test_protected_list_from_config(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path, protected_apps=["TextEdit"])
    await expect_code("protected_target", service.acquire("s1", TEXTEDIT))
    await expect_code("protected_target", service.open_app("s1", "textedit"))


async def test_open_app_returns_window_ids(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    result = await service.open_app("s1", "com.apple.Notes")
    assert result == {"pid": 4242, "window_ids": ["4242:1"]}


# -- wait_for -----------------------------------------------------------------

async def test_wait_for_text_and_timeout(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    assert (await service.wait_for("s1", TEXTEDIT, text="cancel"))["status"] == "met"
    assert all(c["include_image"] is False for c in adapter.captures)
    timed_out = await service.wait_for("s1", TEXTEDIT, text="nope", timeout_s=0)
    assert timed_out["status"] == "timeout"


async def test_wait_for_ref_gone(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    obs = await service.observe("s1", TEXTEDIT)
    adapter.windows[2].labels = ["Cancel"]  # "OK" disappears
    result = await service.wait_for("s1", TEXTEDIT, ref_gone=obs["elements"][0]["ref"], timeout_s=1)
    assert result["status"] == "met"


# -- audit log ----------------------------------------------------------------

async def test_audit_log_never_records_typed_text(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    await service.acquire("s1", TEXTEDIT)
    await service.act("s1", TEXTEDIT, "type", target={"x": 1, "y": 1}, value="hunter2-password")
    await service.act("s1", TEXTEDIT, "set_value", target={"x": 1, "y": 1}, value="secret-value")
    raw = (tmp_path / "audit.jsonl").read_text()
    assert "hunter2" not in raw and "secret-value" not in raw
    entries = [json.loads(line) for line in raw.splitlines()]
    typed = next(e for e in entries if e["action"] == "type")
    assert set(typed) == {"ts", "session", "window", "action", "route", "effect", "code"}
    assert typed["effect"] == "confirmed" and typed["window"] == TEXTEDIT


async def test_audit_log_can_be_disabled(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path, audit_log=False)
    await service.acquire("s1", TEXTEDIT)
    assert not (tmp_path / "audit.jsonl").exists()
