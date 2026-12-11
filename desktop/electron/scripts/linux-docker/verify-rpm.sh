#!/usr/bin/env bash
# Inspects the built RPM, installs it in a clean container and runs the command line checks.
#
#   verify-rpm.sh arm64|x64
#
# Chromium starts its sandbox before the app reads its arguments, so even --version needs
# namespaces. SANDBOX=default keeps Docker's seccomp profile, where that fails.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
arch=${1:?usage: verify-rpm.sh arm64|x64}
select_arch "$arch"
options=()
[ "${SANDBOX:-unconfined}" = default ] || options+=(--security-opt seccomp=unconfined)
run_container "verify-$arch" "$PLATFORM" ${options[@]+"${options[@]}"} -- verify.sh "$arch"
