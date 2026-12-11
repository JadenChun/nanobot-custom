# Runs as the unprivileged user in /work.
set -euo pipefail
cd /work
# The smoke test looks for the interpreter at <repo>/.venv.
# Not --frozen: uv.lock is gitignored, so uv resolves into this copy.
uv sync --no-dev --python /usr/bin/python3.12
.venv/bin/python --version
(cd desktop/ui && bun run build)
cd desktop/electron
bun install --frozen-lockfile
bun run build

export KOHAKU_TEST_PYTHON=/work/.venv/bin/python
status=0
echo "== bun run test"
dbus-run-session -- xvfb-run -a timeout 300 bun run test --reporter=verbose || status=$?
echo "== bun run smoke"
host=:
wm=:
if [ "${TRAY_HOST:-none}" = fake ]; then
  host="/usr/bin/python3 -I $(dirname "${BASH_SOURCE[0]}")/fake-tray-host.py"
else
  wm=openbox # without a tray host the window minimizes, which needs a window manager
fi
# The tray host must be on the same bus as the app, the window manager on the same display.
dbus-run-session -- bash -c '$1 & shift; exec "$@"' _ "$host" \
  xvfb-run -a bash -c '$1 & shift; exec "$@"' _ "$wm" \
  timeout 240 bun run smoke --reporter=verbose || status=$?
exit $status
