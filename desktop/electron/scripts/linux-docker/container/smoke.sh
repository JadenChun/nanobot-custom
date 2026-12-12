# Unit, integration and end-to-end tests of desktop/electron on Linux.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

install tar bsdtar findutils uv python3.12 python3 python3-gobject openbox $ELECTRON_LIBS $SESSION_TOOLS
install_node_and_bun
# No uv.lock: it is gitignored, so a fresh clone has none and `uv sync` resolves in the copy.
copy_source desktop kohaku pyproject.toml hatch_build.py README.md LICENSE \
  THIRD_PARTY_NOTICES.md
[ -f /work/kohaku/web/dist/index.html ] || { echo "kohaku/web/dist is not built" >&2; exit 1; }

useradd --create-home tester
chown -R tester: /work
exec runuser -u tester -- env -i PATH=/usr/local/bin:/usr/bin LANG=C.UTF-8 HOME=/home/tester \
  TRAY_HOST="${TRAY_HOST:-none}" \
  bash "$(dirname "${BASH_SOURCE[0]}")/smoke-tests.sh"
