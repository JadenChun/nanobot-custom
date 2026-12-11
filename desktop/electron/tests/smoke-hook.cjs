// Preloaded into the Electron main process by the smoke test (`electron -r`). It records what the
// app does with the OS and replaces the calls that would reach outside the test: the microphone
// prompts (macOS system, Linux dialog) and the system browser.
const electron = require("electron");

const record = {
  /** What the stubbed macOS reports for the microphone. */
  micStatus: "not-determined",
  micAsks: 0,
  external: [],
  /** The template of the latest tray menu. */
  trayMenu: null,
  /** Linux: the app's latest tray-host answer; null until it has asked. */
  trayHost: null,
  console: [],
};
globalThis.__smoke = record;

// Watches the app's own `gdbus` query (`trayHostAvailable` in src/main/tray.ts), so the test
// expects what the app will do on this session.
if (process.platform === "linux") {
  const childProcess = require("node:child_process");
  const { execFile } = childProcess;
  childProcess.execFile = (file, args, options, callback) => {
    if (file !== "gdbus" || !args.includes("org.kde.StatusNotifierWatcher")) {
      return execFile(file, args, options, callback);
    }
    return execFile(file, args, options, (error, stdout, stderr) => {
      record.trayHost = error === null && stdout.trim() === "(<true>,)";
      callback(error, stdout, stderr);
    });
  };
  const { custom } = require("node:util").promisify;
  childProcess.execFile[custom] = execFile[custom];
}

electron.systemPreferences.getMediaAccessStatus = () => record.micStatus;
electron.systemPreferences.askForMediaAccess = async () => {
  record.micAsks += 1;
  return false;
};
// The Linux prompt, shown on the first chat load. It is the app's only message box.
if (process.platform === "linux") {
  electron.dialog.showMessageBox = async () => {
    record.micAsks += 1;
    return { response: 1 };
  };
}
electron.shell.openExternal = async (url) => void record.external.push(url);

const build = electron.Menu.buildFromTemplate.bind(electron.Menu);
electron.Menu.buildFromTemplate = (template) => {
  if (template.some((item) => item.id === "status")) record.trayMenu = template;
  return build(template);
};

electron.app.on("web-contents-created", (_event, contents) => {
  contents.on("console-message", ({ level, message }) => {
    record.console.push({ level, message, page: contents.getURL().split("#")[0] });
  });
});
