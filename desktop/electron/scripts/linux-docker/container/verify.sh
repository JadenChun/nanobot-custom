# verify.sh <arm64|x64>: RPM metadata, a clean install and the command line checks.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
case "$1" in arm64) want=aarch64 ;; x64) want=x86_64 ;; esac
name=kohaku-desktop
shopt -s nullglob
rpms=(/out/*-"$want".rpm)
[ ${#rpms[@]} -eq 1 ] || { echo "expected one $want RPM in /out, found ${#rpms[@]}" >&2; exit 1; }
rpm_file=${rpms[0]}
failed=0
check() { # check <description> <command...>
  local what=$1
  shift
  if "$@" >/dev/null 2>&1; then echo "PASS $what"; else echo "FAIL $what"; failed=1; fi
}

echo "== rpm -qpi"
rpm -qpi "$rpm_file"
echo "== rpm -qpR"
requires=$(rpm -qpR "$rpm_file")
echo "$requires"
echo "== rpm -qlp (without locales)"
files=$(rpm -qlp "$rpm_file")
grep -v '/locales/' <<<"$files"
echo "== scriptlets"
rpm -qp --scripts "$rpm_file" | sed -n '1,30p'

check "architecture is $want" test "$(rpm -qp --qf '%{ARCH}' "$rpm_file")" = "$want"
check "no webkit2gtk or libappindicator" bash -c '! grep -Eqi "webkit|appindicator" <<<"$1"' _ "$requires"
check "requires glib2" grep -qx glib2 <<<"$requires"
check "install directory" grep -qx "/opt/$name/$name" <<<"$files"
check "desktop file" grep -qx "/usr/share/applications/$name.desktop" <<<"$files"
check "icon" grep -Eq "^/usr/share/icons/hicolor/[0-9x]+/apps/$name\.png$" <<<"$files"

echo "== dnf install (clean image, no weak dependencies)"
dnf -y install --setopt=install_weak_deps=False "$rpm_file"
echo "== installed"
cat "/usr/share/applications/$name.desktop"
ls -l "/usr/bin/$name" "/opt/$name/chrome-sandbox"
desktop="/usr/share/applications/$name.desktop"
check "StartupWMClass" grep -qx "StartupWMClass=$name" "$desktop"
check "Exec has the ozone hint" grep -Eq "^Exec=.*$name.*--ozone-platform-hint=auto" "$desktop"
# The post-install scriptlet sets the sandbox helper's mode itself.
changed=$(rpm -V "$name" || true)
echo "rpm -V: ${changed:-clean}"
check "rpm -V reports at most the sandbox helper's mode" \
  test -z "$(grep -Ev "^\.M\.{7} +/opt/$name/chrome-sandbox$" <<<"$changed")"
missing=$(find "/opt/$name" -maxdepth 1 -type f \( -name "$name" -o -name '*.so*' \) -exec ldd {} + |
  grep 'not found' || true)
echo "unresolved libraries: ${missing:-none}"
check "every linked library resolves" test -z "$missing"

# runuser. Only now, so that the install above is tested on the bare image.
install util-linux
useradd --create-home tester
cli() { # cli <label> <flag> <expected> [wrapper...]
  local label=$1 flag=$2 expected=$3 home out status=0
  shift 3
  home=$(mktemp -d)
  chown tester: "$home"
  out=$(runuser -u tester -- env -i PATH=/usr/bin HOME="$home" timeout 60 "$@" "$name" "$flag" 2>&1) ||
    status=$?
  echo "[$label] $flag -> exit $status: $out"
  check "$label $flag" test "$status" = 0
  check "$label $flag output" grep -Eqx "$expected" <<<"$out"
  # Reported, not checked: Chromium creates its own directories on Linux.
  echo "[$label] $flag wrote to HOME: $(cd "$home" && find . -mindepth 1 | sort | tr '\n' ' ')"
}

echo "== command line, no DISPLAY and no WAYLAND_DISPLAY"
cli no-display --version 'kohaku-desktop [0-9]+\.[0-9]+\.[0-9]+'
cli no-display --check-install 'kohaku-desktop install metadata available'
echo "== command line under xvfb-run"
install xorg-x11-server-Xvfb xorg-x11-xauth
cli xvfb --version 'kohaku-desktop [0-9]+\.[0-9]+\.[0-9]+' xvfb-run -a
cli xvfb --check-install 'kohaku-desktop install metadata available' xvfb-run -a

exit $failed
