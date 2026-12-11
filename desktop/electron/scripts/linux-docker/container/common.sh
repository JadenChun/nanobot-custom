# Sourced inside the containers.
set -euo pipefail

BUN_VERSION=1.4.2
# What the unpackaged Electron needs to start; the RPM declares its own.
ELECTRON_LIBS="gtk3 nss nspr alsa-lib libXScrnSaver libXtst mesa-libgbm at-spi2-core at-spi2-atk
  atk libdrm libxkbcommon cups-libs glib2"
# A headless desktop session.
SESSION_TOOLS="xorg-x11-server-Xvfb xorg-x11-xauth dbus-daemon dbus-tools procps-ng
  util-linux"

install() { dnf -y -q install --setopt=install_weak_deps=False "$@"; }

install_node_and_bun() {
  install nodejs24 nodejs24-bin nodejs24-npm nodejs24-npm-bin
  npm install --global --no-fund --no-audit "bun@$BUN_VERSION"
  echo "node $(node --version), bun $(bun --version)"
}

# copy_source <path>... : from the read-only repository into /work, without host builds.
# bsdtar unpacks: Fedora's GNU tar fails with "Function not implemented" in an emulated
# amd64 container.
copy_source() {
  mkdir -p /work
  tar -C /repo --exclude=node_modules --exclude=__pycache__ --exclude=desktop/ui/dist \
    --exclude=desktop/electron/dist --exclude=desktop/electron/release \
    -cf - "$@" | bsdtar -C /work --no-same-owner -xf -
}
