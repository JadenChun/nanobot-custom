# build.sh <arm64|x64>: the RPM for that architecture, copied to /out.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
target=$1

echo "== toolchain ($(uname -m) container, $target target)"
# libxcrypt-compat: libcrypt.so.1 for the fpm that electron-builder downloads.
install tar bsdtar findutils rpm-build libxcrypt-compat $ELECTRON_LIBS
install_node_and_bun
copy_source desktop

echo "== dependencies"
cd /work/desktop/electron
bun install --frozen-lockfile

echo "== dist:dir"
bun run dist:dir "--$target"
echo "== dist:linux"
bun run dist:linux "--$target"

ls -l release
cp release/*.rpm /out/
cp release/builder-debug.yml /out/
(cd /out && sha256sum ./*.rpm)
