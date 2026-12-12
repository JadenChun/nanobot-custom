// macOS only.
//
// The executable is `kohaku-desktop`. `mac.executableName` would also rename the bundle to
// kohaku-desktop.app, so only the file and CFBundleExecutable are renamed here. Helper apps are
// found by CFBundleName, which stays.
//
// electron-builder allows every load under App Transport Security (NSAllowsArbitraryLoads and
// localhost exceptions) after it has applied mac.extendInfo, so only a hook can undo that.
// This runs before the fuses are set and the app is signed.
//
// Only local networking stays, for the loopback gateway. Chromium's own network stack is not
// subject to ATS; the key covers anything that loads through Apple's.
const { execFileSync } = require("node:child_process");
const { renameSync } = require("node:fs");
const { join } = require("node:path");

const EXECUTABLE = "kohaku-desktop";

module.exports = async function afterPack({ electronPlatformName, appOutDir, packager }) {
  if (electronPlatformName !== "darwin") return;
  const { productFilename } = packager.appInfo;
  const contents = join(appOutDir, `${productFilename}.app`, "Contents");
  const plist = join(contents, "Info.plist");
  const plutil = (...args) => execFileSync("/usr/bin/plutil", [...args, plist]);
  renameSync(join(contents, "MacOS", productFilename), join(contents, "MacOS", EXECUTABLE));
  plutil("-replace", "CFBundleExecutable", "-string", EXECUTABLE);
  const transport = JSON.stringify({ NSAllowsLocalNetworking: true });
  plutil("-replace", "NSAppTransportSecurity", "-json", transport);
};
