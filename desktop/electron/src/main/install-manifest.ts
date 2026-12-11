// The install manifest check, and where an install keeps its files.
import { join } from "node:path";

const PROTOCOL_VERSION = 1;
const BACKEND_VERSION = "0.3.0";
const REQUIRED_CAPABILITY = "managed-gateway-v1";

export function isInstallManifestValid(source: string): boolean {
  let manifest: unknown;
  try {
    manifest = JSON.parse(source);
  } catch {
    return false;
  }
  if (typeof manifest !== "object" || manifest === null) return false;
  const { protocol_version, backend_versions, required_capabilities } = manifest as Record<
    string,
    unknown
  >;
  return (
    protocol_version === PROTOCOL_VERSION &&
    Array.isArray(backend_versions) &&
    backend_versions.includes(BACKEND_VERSION) &&
    Array.isArray(required_capabilities) &&
    required_capabilities.includes(REQUIRED_CAPABILITY)
  );
}

/**
 * The user data directory's name. Never `kohaku-desktop`, which is the preference directory,
 * or the bundle id, where the earlier shell kept its window state.
 */
export const USER_DATA_NAME = "Kohaku";

/** Pinned under `<appData>`, so that no product name can move it. */
export function userDataDirectory(appData: string): string {
  return join(appData, USER_DATA_NAME);
}

/**
 * The files read at run time. A packaged build has the manifest and the setup UI inside
 * app.asar, where asar integrity covers them, and the tray icon beside it
 * (electron-builder.yml). Development reads the sibling directories.
 */
export function runtimeFiles(options: {
  isPackaged: boolean;
  /** `app.getAppPath()`: app.asar when packaged. */
  appRoot: string;
  resourcesPath: string;
}): { manifestPath: string; setupRoot: string; iconPath: string } {
  const { isPackaged, appRoot, resourcesPath } = options;
  return isPackaged
    ? {
        manifestPath: join(appRoot, "dist", "backend-compat.json"),
        setupRoot: join(appRoot, "ui"),
        iconPath: join(resourcesPath, "icon.png"),
      }
    : {
        manifestPath: join(appRoot, "..", "backend-compat.json"),
        setupRoot: join(appRoot, "..", "ui", "dist"),
        iconPath: join(appRoot, "build", "icon.png"),
      };
}
