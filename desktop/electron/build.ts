// Bundles the main process and preloads to CommonJS. The setup UI is not copied: the
// shell serves ../ui/dist directly during development.
//
// `--pack <dir|mac|linux> [electron-builder arguments]` also builds ../ui and packages the app
// into release/ (electron-builder.yml).
import { copyFile, rm } from "node:fs/promises";
import { resolve } from "node:path";

const root = import.meta.dir;
await rm(resolve(root, "dist"), { recursive: true, force: true });

// Each entry is built on its own: a sandboxed preload cannot require sibling chunks.
const entries = [
  ["src/main/index.ts", "dist/main"],
  ["src/preload/gateways.ts", "dist/preload"],
  ["src/preload/remote.ts", "dist/preload"],
  ["src/preload/setup.ts", "dist/preload"],
  ["src/preload/chat.ts", "dist/preload"],
] as const;

for (const [entry, outdir] of entries) {
  const result = await Bun.build({
    entrypoints: [resolve(root, entry)],
    outdir: resolve(root, outdir),
    target: "node",
    format: "cjs",
    external: ["electron"],
  });
  if (!result.success) {
    for (const log of result.logs) console.error(log);
    process.exit(1);
  }
}

run(["go", "build", "-trimpath", "-o", resolve(root, "dist/kohaku-tsnet"), "./cmd/desktop"],
  resolve(root, "../../mobile/native-network"));

// What `--check-install` reads in a packaged build, where it must be inside app.asar.
await copyFile(resolve(root, "../backend-compat.json"), resolve(root, "dist/backend-compat.json"));

const [flag, target, ...extra] = process.argv.slice(2);
if (flag !== undefined) await pack(target, extra);

function run(command: string[], cwd: string): void {
  const { exitCode } = Bun.spawnSync(command, { cwd, stdio: ["inherit", "inherit", "inherit"] });
  if (exitCode !== 0) process.exit(exitCode || 1);
}

async function pack(target: string | undefined, extra: string[]): Promise<void> {
  const flags = { dir: "--dir", mac: "--mac", linux: "--linux" };
  if (flag !== "--pack" || !(target === "dir" || target === "mac" || target === "linux")) {
    console.error("usage: bun build.ts [--pack dir|mac|linux [electron-builder arguments]]");
    process.exit(2);
  }
  const web = resolve(root, "../../webui");
  run([process.execPath, "install", "--frozen-lockfile"], web);
  run([process.execPath, "run", "build"], web);
  const ui = resolve(root, "../ui");
  // The setup page has no dependencies, so it needs no install step.
  run([process.execPath, "run", "build"], ui);

  // electron-builder names the Linux /opt directory after the product name, and has no
  // per-platform setting for it. The launcher still reads "Kohaku".
  const linux = target === "linux" || (target === "dir" && process.platform === "linux");
  run(
    [
      resolve(root, "node_modules/.bin/electron-builder"),
      flags[target],
      "--publish",
      "never",
      ...(linux ? ["-c.productName=kohaku-desktop"] : []),
      ...extra,
    ],
    root,
  );
}
