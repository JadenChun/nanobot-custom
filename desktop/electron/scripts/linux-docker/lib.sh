# Shared by the host scripts. They need Docker only; the repository is mounted read-only and
# outputs go to desktop/electron/release/linux-<arch>/ (gitignored).
set -euo pipefail

SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPTS/../../../.." && pwd)
INSIDE=/repo/desktop/electron/scripts/linux-docker/container
IMAGE=${KOHAKU_LINUX_IMAGE:-fedora:44}

# arm64 | x64 -> PLATFORM and OUT.
select_arch() {
  case "$1" in
    arm64) PLATFORM=linux/arm64 ;;
    x64) PLATFORM=linux/amd64 ;;
    *) echo "unknown architecture: $1 (arm64 or x64)" >&2; exit 2 ;;
  esac
  OUT="$REPO/desktop/electron/release/linux-$1"
  mkdir -p "$OUT"
}

# run_container <name> <platform> [docker options...] -- <script> [arguments...]
# The container is removed when the script ends, and the script is ended after an hour.
run_container() {
  local name=$1 platform=$2
  shift 2
  local options=()
  while [ "$1" != -- ]; do options+=("$1"); shift; done
  shift
  docker run --rm --init --name "${KOHAKU_CONTAINER_PREFIX:-wp11}-$name" --platform "$platform" --shm-size=1g \
    -v "$REPO:/repo:ro" -v "$OUT:/out" ${options[@]+"${options[@]}"} \
    "$IMAGE" timeout 3600 bash "$INSIDE/$1" "${@:2}"
}
