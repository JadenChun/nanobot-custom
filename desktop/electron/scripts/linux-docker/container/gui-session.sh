# gui-session.sh <output directory>: runs inside the X and D-Bus session.
set -uo pipefail
out=$1
app=kohaku-desktop

# The tray-host query the app polls, as seen on the bus.
dbus-monitor --session "interface='org.freedesktop.DBus.Properties'" "type='error'" \
  >"$out/gui-dbus.log" 2>&1 &
monitor=$!

"$app" >"$out/gui-stdout.log" 2>"$out/gui-stderr.log" &
pid=$!
sleep 20

alive=no
kill -0 "$pid" 2>/dev/null && alive=yes
echo "running after 20 s: $alive"
# Processes of the app: its executable and helpers live in /opt.
app_processes() { pgrep -u "$(id -u)" -af "$app|chrome_crashpad" | grep -v -e pgrep -e gui-session; }
echo "== processes"
app_processes | cut -c1-200
echo "== sandbox state (own user namespace and seccomp mode per renderer)"
echo "main: $(readlink /proc/$pid/ns/user)"
for child in $(pgrep -f -- '--type=renderer'); do
  echo "renderer $child: $(readlink /proc/$child/ns/user 2>/dev/null || echo unreadable)" \
    "$(grep -E '^(Seccomp|NoNewPrivs):' /proc/$child/status | tr -s '\t\n' ' ')"
done
echo "== tray host"
gdbus call --session --dest org.kde.StatusNotifierWatcher --object-path /StatusNotifierWatcher \
  --method org.freedesktop.DBus.Properties.Get org.kde.StatusNotifierWatcher \
  IsStatusNotifierHostRegistered 2>&1 | head -2
import -window root "$out/setup-screenshot.png" && echo "screenshot taken"

echo "== SIGTERM to $pid"
kill -TERM "$pid" 2>/dev/null
for _ in $(seq 1 300); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
code=
if kill -0 "$pid" 2>/dev/null; then
  echo "still running after 30 s"
  kill -KILL "$pid"
  code=timeout
else
  wait "$pid"
  code=$?
fi
echo "exit status: $code"
sleep 2
left=$(app_processes || true)
echo "left over: ${left:-none}"
kill "$monitor" 2>/dev/null

echo "tray-host queries seen on the bus: $(grep -c 'string "IsStatusNotifierHostRegistered"' "$out/gui-dbus.log")"
echo "== stdout"; cat "$out/gui-stdout.log"
echo "== stderr"; cat "$out/gui-stderr.log"
[ "$alive" = yes ] && [ "$code" = 0 ] && [ -z "$left" ]
