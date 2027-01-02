#!/usr/bin/env bash
# Builds Kohaku.app and installs it on this Mac.
#
#   bun run install:mac [--replace] [target.app]
#
# The target defaults to ~/Applications/Kohaku.app. An existing Kohaku app is replaced only
# with --replace, and is moved aside, never deleted.
#
# KOHAKU_SIGN_IDENTITY names an "Apple Development" certificate (name, team code or hash) to
# sign with, so that macOS keeps permission grants across rebuilds. When unset, the certificate
# of the app being replaced is reused; without one the build is ad hoc signed.
set -euo pipefail

die() {
  echo "install-macos: $*" >&2
  exit 1
}
usage="usage: install-macos.sh [--replace] [target.app]"

certificate_of() { # certificate_of <app>: its signing certificate's name, empty if ad hoc
  codesign -d -r- "$1" 2>/dev/null |
    sed -n 's/.*certificate leaf\[subject\.CN\] = "\([^"]*\)".*/\1/p'
}

plist_value() { # plist_value <app> <key>
  plutil -extract "$2" raw -o - "$1/Contents/Info.plist"
}

replace=no
target=
for argument in "$@"; do
  case $argument in
    --replace) replace=yes ;;
    -*) die "$usage" ;;
    *)
      [ -z "$target" ] || die "$usage"
      target=$argument
      ;;
  esac
done
target=${target:-$HOME/Applications/Kohaku.app}
target=${target%/}
[[ $target == *.app ]] || die "the target must end in .app: $target"
[ "$(uname -s)" = Darwin ] || die "macOS only"
[ "$(uname -m)" = arm64 ] || die "Apple Silicon only (installs release/mac-arm64)"

# Absolute and without symlinked parents, as `ps` reports running programs.
mkdir -p -- "$(dirname -- "$target")"
target="$(cd -- "$(dirname -- "$target")" && pwd -P)/$(basename -- "$target")"

# Run before the build, so as to fail early, and again before anything is moved.
check_target() {
  [ -e "$target" ] || [ -L "$target" ] || return 0
  [ "$replace" = yes ] || die "$target exists; pass --replace to move it aside and install"
  [ -d "$target" ] && [ ! -L "$target" ] || die "$target is not an app bundle"
  local id running
  id=$(plist_value "$target" CFBundleIdentifier 2>/dev/null) || id=unknown
  [ "$id" = org.kohaku.desktop ] || die "$target is not Kohaku (bundle id: $id); not touching it"
  running=$(ps -axww -o comm=)
  if grep -qiF -- "$target/Contents/" <<<"$running"; then
    die "quit the app running from $target first"
  fi
}
check_target

identity=${KOHAKU_SIGN_IDENTITY:-}
if [ -z "$identity" ] && [ -e "$target" ]; then
  identity=$(certificate_of "$target")
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[ -d node_modules ] || bun install --frozen-lockfile
if [ -n "$identity" ]; then
  # electron-builder looks for Apple Development certificates only in "development" builds.
  # Use build/sign-dev.cjs to skip remote timestamping for local dev installs.
  bun run dist:dir -c.mac.type=development "-c.mac.identity=$identity" -c.mac.sign=build/sign-dev.cjs
else
  bun run dist:dir
fi
built=$PWD/release/mac-arm64/Kohaku.app
codesign --verify --deep --strict "$built"
# electron-builder only warns, and skips signing, when it cannot find the certificate.
[ -z "$identity" ] || [ -n "$(certificate_of "$built")" ] ||
  die "the build was not signed with: $identity"

stamp=$(date +%Y%m%d-%H%M%S)
# Neither name ends in .app, so macOS does not take them for a second Kohaku.
staging="$target.installing-$stamp"
backup="$target.backup-$stamp"
for path in "$staging" "$backup"; do
  [ ! -e "$path" ] || die "$path already exists"
done
trap '[ ! -e "$staging" ] || echo "install-macos: left a copy at $staging" >&2' EXIT

ditto "$built" "$staging"
codesign --verify --deep --strict "$staging"
check_target
if [ -e "$target" ]; then
  mv -- "$target" "$backup"
  echo "previous app moved to: $backup"
fi
if ! mv -- "$staging" "$target"; then
  [ ! -e "$backup" ] || mv -- "$backup" "$target"
  die "could not move the new app to $target"
fi

codesign --verify --deep --strict "$target"
echo "installed: $target"
echo "bundle id: $(plist_value "$target" CFBundleIdentifier)"
echo "version:   $(plist_value "$target" CFBundleShortVersionString)"
signer=$(certificate_of "$target")
if [ -n "$signer" ]; then
  echo "signed by: $signer"
else
  echo "The build is ad hoc signed: macOS may ask for the microphone, Accessibility and Screen"
  echo "Recording again. Set KOHAKU_SIGN_IDENTITY to keep grants across rebuilds."
fi
