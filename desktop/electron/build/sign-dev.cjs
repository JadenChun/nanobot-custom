// Local development signing hook for scripts/install-macos.sh.
//
// Passes `--timestamp=none` to codesign so signing hundreds of nested Electron
// resources finishes locally in seconds instead of waiting on Apple's timestamp
// server for every file. Distribution / notarized builds do not use this hook.
const { signAsync } = require("@electron/osx-sign");

module.exports = async function signDev(opts) {
  const identity = typeof opts.identity === "string" ? opts.identity : opts.identity?.name;
  const optionsForFile = opts.optionsForFile;
  return signAsync({
    ...opts,
    ...(identity ? { identity } : {}),
    optionsForFile(filePath) {
      const base = typeof optionsForFile === "function" ? optionsForFile(filePath) : {};
      return { ...base, timestamp: "none" };
    },
  });
};
