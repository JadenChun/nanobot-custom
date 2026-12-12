#!/usr/bin/env bash
# Installs the built RPM and launches it under Xvfb as an unprivileged user. Writes
# setup-screenshot.png and gui-*.log to the output directory.
#
#   gui.sh [arm64|x64]
#
# SANDBOX (test only) selects how Chromium's sandbox gets its namespaces:
#   unconfined (default)  --security-opt seccomp=unconfined
#   default               Docker's own seccomp profile; Chromium cannot start under it
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
arch=${1:-arm64}
select_arch "$arch"
sandbox=${SANDBOX:-unconfined}
options=()
[ "$sandbox" = default ] || options+=(--security-opt seccomp=unconfined)
run_container "gui-$arch" "$PLATFORM" ${options[@]+"${options[@]}"} -- gui.sh
