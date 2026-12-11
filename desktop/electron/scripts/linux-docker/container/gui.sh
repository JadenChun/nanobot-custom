# gui.sh: installs the RPM and runs gui-session.sh as a normal user
# inside a fresh D-Bus session and X server.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
shopt -s nullglob
rpms=(/out/*-"$(uname -m)".rpm)
[ ${#rpms[@]} -eq 1 ] || { echo "expected one $(uname -m) RPM in /out" >&2; exit 1; }

install "${rpms[0]}"
install $SESSION_TOOLS ImageMagick
ls -l /opt/kohaku-desktop/chrome-sandbox

useradd --create-home tester
base=$(mktemp -d /tmp/gui-XXXXXX)
mkdir -p "$base"/{home,rt,config,data,cache,state,out}
chmod 700 "$base/rt"
chown -R tester: "$base"
chmod 755 "$base"

status=0
runuser -u tester -- env -i PATH=/usr/bin LANG=C.UTF-8 HOME="$base/home" \
  XDG_RUNTIME_DIR="$base/rt" XDG_CONFIG_HOME="$base/config" XDG_DATA_HOME="$base/data" \
  XDG_CACHE_HOME="$base/cache" XDG_STATE_HOME="$base/state" \
  dbus-run-session -- xvfb-run -a -s "-screen 0 1280x900x24" \
  bash "$(dirname "${BASH_SOURCE[0]}")/gui-session.sh" "$base/out" || status=$?

cp "$base"/out/* /out/
echo "== files the app created"
(cd "$base" && find home config data -maxdepth 3 | sed -n "1,40p")
exit $status
