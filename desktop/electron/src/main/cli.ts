// `--version` and `--check-install`.
import { readFileSync } from "node:fs";
import { isInstallManifestValid } from "./install-manifest";

export type CliResult = { exitCode: number; stdout?: string; stderr?: string };

/** `args` excludes the executable and, in development, the app path. */
export function runCliCommand(
  args: readonly string[],
  options: { version: string; manifestPath: string },
): CliResult | null {
  switch (args[0]) {
    case "--version":
      return { exitCode: 0, stdout: `kohaku-desktop ${options.version}` };
    case "--check-install": {
      let valid = false;
      try {
        valid = isInstallManifestValid(readFileSync(options.manifestPath, "utf8"));
      } catch {
        // An unreadable manifest is invalid.
      }
      return valid
        ? { exitCode: 0, stdout: "kohaku-desktop install metadata available" }
        : { exitCode: 1, stderr: "kohaku-desktop install metadata invalid" };
    }
    default:
      return null;
  }
}
