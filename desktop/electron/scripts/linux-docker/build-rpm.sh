#!/usr/bin/env bash
# Builds the RPM into desktop/electron/release/linux-<arch>/.
#
#   build-rpm.sh arm64
#   build-rpm.sh x64            in an amd64 container (emulated on Apple Silicon)
#   build-rpm.sh x64 --cross    cross-packed from an arm64 container
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
arch=${1:?usage: build-rpm.sh arm64|x64 [--cross]}
select_arch "$arch"
if [ "${2:-}" = --cross ]; then PLATFORM=linux/arm64; fi
run_container "build-$arch" "$PLATFORM" -- build.sh "$arch"
