#!/usr/bin/env bash
# Runs `bun run test` and `bun run smoke` of desktop/electron on Linux, against a Linux Python
# environment made from the copied source. Needs a built WebUI in kohaku/web/dist.
#
#   smoke.sh [arm64|x64]
#
# TRAY_HOST=fake runs the smoke test with a StatusNotifierWatcher on the session bus
# (container/fake-tray-host.py). Without it there is no tray host.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
arch=${1:-arm64}
select_arch "$arch"
# Chromium's sandbox needs namespaces that Docker's default seccomp profile refuses.
run_container "smoke-$arch" "$PLATFORM" --security-opt seccomp=unconfined \
  -e TRAY_HOST="${TRAY_HOST:-none}" -- smoke.sh
