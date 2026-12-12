"""Live macOS acceptance test for ``computer_use`` (real cua worker, real windows).

Skipped unless ``KOHAKU_CU_LIVE=1`` on macOS with the ``computer-use`` extra importable.
It builds a small AppKit fixture (two windows), launches it in the background with
``open -g``, drives it through the real ``ComputerUseService`` and kills it afterwards.
It never touches any other app's windows except to check ``protected_target``.

Run from a process launched by Kohaku.app so macOS attributes the permissions to it:
    KOHAKU_CU_LIVE=1 python3 -m pytest tests/computer_use/live -v
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

if sys.platform != "darwin" or os.environ.get("KOHAKU_CU_LIVE") != "1":
    pytest.skip("live computer_use test: set KOHAKU_CU_LIVE=1 on macOS", allow_module_level=True)
pytest.importorskip("cua_driver")

from kohaku.computer_use.cua_adapter import CuaDriverAdapter  # noqa: E402
from kohaku.computer_use.service import (  # noqa: E402
    ComputerUseError,
    ComputerUseService,
    ElementRef,
    Observation,
)
from kohaku.config.schema import ComputerUseConfig  # noqa: E402

FIXTURE_SRC = Path(__file__).parent / "fixture" / "main.swift"
FIXTURE_NAME = "KohakuCUFixture"
FIXTURE_BUNDLE_ID = "org.kohaku.cu-fixture"
_INFO_PLIST = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>{FIXTURE_BUNDLE_ID}</string>
<key>CFBundleName</key><string>{FIXTURE_NAME}</string>
<key>CFBundleExecutable</key><string>{FIXTURE_NAME}</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>NSPrincipalClass</key><string>NSApplication</string>
</dict></plist>
"""


# ---------------------------------------------------------------------------
# Host observations (read-only): frontmost app and real cursor position
# ---------------------------------------------------------------------------

class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


def cursor_position() -> tuple[float, float]:
    cg = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cg.CGEventCreate.restype = ctypes.c_void_p
    cg.CGEventCreate.argtypes = [ctypes.c_void_p]
    cg.CGEventGetLocation.restype = _CGPoint
    cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    event = cg.CGEventCreate(None)
    try:
        point = cg.CGEventGetLocation(event)
    finally:
        cf.CFRelease(event)
    return point.x, point.y


async def fixture_is_frontmost(svc: ComputerUseService, pid: int) -> bool:
    """True if a fixture window is the frontmost window (cua z-order; lsappinfo is
    unreliable from a background gateway process)."""
    key = await svc.active_window()
    return key is not None and key.startswith(f"{pid}:")


# ---------------------------------------------------------------------------
# Fixture app
# ---------------------------------------------------------------------------

def _build_fixture(root: Path) -> Path:
    app = root / f"{FIXTURE_NAME}.app"
    macos = app / "Contents" / "MacOS"
    macos.mkdir(parents=True)
    (app / "Contents" / "Info.plist").write_text(_INFO_PLIST)
    env = {**os.environ, "TMPDIR": str(root)}
    subprocess.run(["swiftc", "-O", "-o", str(macos / FIXTURE_NAME), str(FIXTURE_SRC),
                    "-framework", "AppKit"], check=True, env=env, capture_output=True)
    return app


@pytest.fixture(scope="module")
def fixture_app(tmp_path_factory: pytest.TempPathFactory) -> Iterator[int]:
    if shutil.which("swiftc") is None:
        pytest.skip("swiftc not available")
    app = _build_fixture(tmp_path_factory.mktemp("cu-fixture"))
    subprocess.run(["open", "-g", "-n", str(app)], check=True)
    pid = 0
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and not pid:
        found = subprocess.run(["pgrep", "-n", "-f", f"{app}/Contents/MacOS/{FIXTURE_NAME}"],
                               capture_output=True, text=True).stdout.strip()
        pid = int(found) if found else 0
        time.sleep(0.2)
    if not pid:
        pytest.fail("fixture app did not start")
    try:
        yield pid
    finally:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


@pytest.fixture
async def service(tmp_path: Path) -> AsyncIterator[ComputerUseService]:
    config = ComputerUseConfig(enabled=True)
    svc = ComputerUseService(config, CuaDriverAdapter(), audit_path=tmp_path / "audit.jsonl")
    try:
        yield svc
    finally:
        await svc.close()


async def fixture_windows(svc: ComputerUseService, session: str, pid: int) -> dict[str, str]:
    """{'A': key, 'B': key} for the fixture's two windows.

    Identified through accessibility, not ``list_windows`` titles: macOS only shares
    CGWindowList titles with apps that hold Screen Recording, so titles can be empty.
    """
    probe = f"{session}-probe"
    deadline = time.monotonic() + 15
    found: dict[str, str] = {}
    while True:
        windows = [w for w in await svc.list_windows(probe) if w["pid"] == pid]
        for w in windows:
            key = w["window_id"]
            if key in found.values():
                continue
            await svc.acquire(probe, key)
            try:
                obs = await svc.observe(probe, key, include_image=False)
            finally:
                await svc.release(probe, key)
            for name in ("A", "B"):
                if any(f"Input {name}" in (e["label"] or "") for e in obs["elements"]):
                    found[name] = key
        if {"A", "B"} <= found.keys() or time.monotonic() > deadline:
            assert {"A", "B"} <= found.keys(), f"fixture windows not identified: {windows} {found}"
            return found
        await asyncio.sleep(0.3)


def find(obs: Observation, role_part: str, label_part: str) -> ElementRef:
    for el in obs["elements"]:
        text = f"{el['label'] or ''} {el['value'] or ''}"
        if role_part.casefold() in el["role"].casefold() and label_part.casefold() in text.casefold():
            return el
    pytest.fail(f"no {role_part} matching {label_part!r} in {[(e['role'], e['label'], e['value']) for e in obs['elements']]}")


def unique(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:6]}"


async def screen_recording_granted(svc: ComputerUseService) -> bool:
    driver = svc._adapter._require()  # type: ignore[attr-defined]  # live probe only
    result = await driver.call_tool("check_permissions", json.dumps({"prompt": False}))
    data = json.loads(result.structured_json or result.raw_json or "{}")
    return bool(data.get("screen_recording"))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

async def test_s1_permissions_attributed_to_kohaku(service: ComputerUseService, fixture_app: int) -> None:
    session = unique("s1")
    await fixture_windows(service, session, fixture_app)  # starts the worker
    driver = service._adapter._require()  # type: ignore[attr-defined]
    result = await driver.call_tool("check_permissions", json.dumps({"prompt": False}))
    data = json.loads(result.structured_json or result.raw_json or "{}")
    source = data.get("source", {})
    if source.get("responsible_bundle_id") is None:
        pytest.skip("not running inside Kohaku.app's process chain (e.g. sandboxed shell)")
    assert source["responsible_bundle_id"] == "org.kohaku.desktop", source
    assert data.get("accessibility") is True, "grant Accessibility to Kohaku"


async def test_leases_are_exclusive_per_window(service: ComputerUseService, fixture_app: int) -> None:
    a, b = unique("lease-a"), unique("lease-b")
    keys = await fixture_windows(service, a, fixture_app)
    await service.acquire(a, keys["A"])
    with pytest.raises(ComputerUseError) as busy:
        await service.acquire(b, keys["A"])
    assert busy.value.code == "window_busy" and busy.value.held_by == a
    await service.acquire(b, keys["B"])  # a different window of the same app is fine
    assert service.held_by(keys["A"]) == a and service.held_by(keys["B"]) == b
    await service.release(a, keys["A"])
    await service.acquire(b, keys["A"])  # free again after release


async def test_background_set_value_and_click(service: ComputerUseService, fixture_app: int) -> None:
    session = unique("bg")
    keys = await fixture_windows(service, session, fixture_app)
    await service.acquire(session, keys["A"])
    cursor_before = cursor_position()

    obs = await service.observe(session, keys["A"], include_image=await screen_recording_granted(service))
    text = unique("hello kohaku")
    result = await service.act(session, keys["A"], "set_value",
                               target=find(obs, "text", "Input A")["ref"], value=text)
    assert result["outcome"]["effect"] in ("confirmed", "unverifiable"), result["outcome"]

    obs = await service.observe(session, keys["A"], include_image=False)
    button = find(obs, "button", "Increment A")
    before = find(obs, "text", "Count A:")["label"] or find(obs, "text", "Count A:")["value"] or ""
    result = await service.act(session, keys["A"], "click", target=button["ref"])
    assert result["outcome"]["effect"] in ("confirmed", "unverifiable"), result["outcome"]

    obs = await service.observe(session, keys["A"], include_image=False)
    assert find(obs, "text", text)  # the value is really in the field
    after = find(obs, "text", "Count A:")
    assert (after["label"] or after["value"]) != before, "button click had no effect"

    # Background contract: the fixture never became frontmost and the cursor didn't jump.
    assert not await fixture_is_frontmost(service, fixture_app)
    cx, cy = cursor_position()
    print(f"active window {await service.active_window()}; cursor moved "
          f"{abs(cx - cursor_before[0]):.0f},{abs(cy - cursor_before[1]):.0f} px (user may move it)")


async def test_two_sessions_in_parallel(service: ComputerUseService, fixture_app: int) -> None:
    a, b = unique("par-a"), unique("par-b")
    keys = await fixture_windows(service, a, fixture_app)
    await service.acquire(a, keys["A"])
    await service.acquire(b, keys["B"])
    obs_a = await service.observe(a, keys["A"], include_image=False)
    obs_b = await service.observe(b, keys["B"], include_image=False)
    ta, tb = unique("from a"), unique("from b")
    ra, rb = await asyncio.gather(
        service.act(a, keys["A"], "set_value", target=find(obs_a, "text", "Input A")["ref"], value=ta),
        service.act(b, keys["B"], "set_value", target=find(obs_b, "text", "Input B")["ref"], value=tb),
    )
    for r in (ra, rb):
        assert r["outcome"]["effect"] in ("confirmed", "unverifiable"), r["outcome"]
    assert find(await service.observe(a, keys["A"], include_image=False), "text", ta)
    assert find(await service.observe(b, keys["B"], include_image=False), "text", tb)


async def test_stale_ref_after_new_snapshot(service: ComputerUseService, fixture_app: int) -> None:
    session = unique("stale")
    keys = await fixture_windows(service, session, fixture_app)
    await service.acquire(session, keys["A"])
    old = find(await service.observe(session, keys["A"], include_image=False), "button", "Increment A")
    await service.observe(session, keys["A"], include_image=False)
    with pytest.raises(ComputerUseError) as stale:
        await service.act(session, keys["A"], "click", target=old["ref"])
    assert stale.value.code == "stale_ref"


async def test_live_view_capture_keeps_agent_refs_valid(service: ComputerUseService, fixture_app: int) -> None:
    session = unique("live")
    keys = await fixture_windows(service, session, fixture_app)
    await service.acquire(session, keys["A"])
    ref = find(await service.observe(session, keys["A"], include_image=False), "text", "Input A")["ref"]
    try:
        tile = await service.capture_tile(keys["A"], 640)
    except Exception as exc:  # noqa: BLE001  live view logs and skips failures
        tile = None
        print(f"tile capture failed: {exc}")
    if await screen_recording_granted(service):
        assert tile is not None and tile[1][:2] == b"\xff\xd8", "expected a JPEG tile"
    result = await service.act(session, keys["A"], "set_value", target=ref, value=unique("after tile"))
    assert result["outcome"]["effect"] in ("confirmed", "unverifiable"), result["outcome"]


async def test_raw_background_typing_reports_honestly(service: ComputerUseService, fixture_app: int) -> None:
    session = unique("type")
    keys = await fixture_windows(service, session, fixture_app)
    await service.acquire(session, keys["B"])
    obs = await service.observe(session, keys["B"], include_image=False)
    result = await service.act(session, keys["B"], "type",
                               target=find(obs, "text", "Input B")["ref"], value="typed")
    outcome = result["outcome"]
    print(f"raw background typing: {outcome}")
    assert outcome["effect"] in ("confirmed", "unverifiable", "suspected_noop", "partial", "refused")
    if outcome["effect"] == "refused":
        assert outcome["code"], "a refusal must carry a code"
    assert not await fixture_is_frontmost(service, fixture_app)


async def test_stop_releases_and_blocks(service: ComputerUseService, fixture_app: int) -> None:
    session = unique("stop")
    keys = await fixture_windows(service, session, fixture_app)
    await service.acquire(session, keys["A"])
    await service.stop(session)
    assert service.held_by(keys["A"]) is None
    with pytest.raises(ComputerUseError) as stopped:
        await service.observe(session, keys["A"], include_image=False)
    assert stopped.value.code == "stopped"


async def test_protected_target_refused(service: ComputerUseService, fixture_app: int) -> None:
    session = unique("protected")
    windows = await service.list_windows(session)
    kohaku = [w for w in windows if w["app"].casefold() == "kohaku"]
    if not kohaku:
        pytest.skip("no Kohaku window listed")
    with pytest.raises(ComputerUseError) as refused:
        await service.acquire(session, kohaku[0]["window_id"])
    assert refused.value.code == "protected_target"


async def test_audit_log_never_records_text(service: ComputerUseService, fixture_app: int,
                                            tmp_path: Path) -> None:
    session = unique("audit")
    keys = await fixture_windows(service, session, fixture_app)
    await service.acquire(session, keys["B"])
    obs = await service.observe(session, keys["B"], include_image=False)
    secret = unique("do-not-log")
    await service.act(session, keys["B"], "set_value", target=find(obs, "text", "Input B")["ref"],
                      value=secret)
    log = (tmp_path / "audit.jsonl").read_text()
    assert "set_value" in log and secret not in log
