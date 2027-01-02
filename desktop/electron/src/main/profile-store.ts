import { readChoiceFile, writeChoiceFile } from "./choice-file";
import type { Roots } from "./preferences";
import type { Profile } from "./remote-client";

export const PROFILE_FILE = "remote-gateways";
export const MAX_PROFILES_BYTES = 128 * 1024;

export interface SafeStorageLike {
  isEncryptionAvailable(): boolean;
  getSelectedStorageBackend?(): string;
  encryptString(plainText: string): Buffer;
  decryptString(encrypted: Buffer): string;
}

export interface ProfileStore {
  checkStorage(): void;
  load(): Profile[];
  save(items: Profile[]): void;
}

export function createProfileStore(options: {
  roots: Roots;
  storage: SafeStorageLike;
  platform?: NodeJS.Platform;
  maxBytes?: number;
}): ProfileStore {
  const { roots, storage, platform = process.platform, maxBytes = MAX_PROFILES_BYTES } = options;
  let cachedRaw: string | null = null;
  let cachedProfiles: Profile[] | null = null;

  function checkStorage(): void {
    if (
      !storage.isEncryptionAvailable() ||
      (platform === "linux" && storage.getSelectedStorageBackend?.() === "basic_text")
    ) {
      throw Error("Unlock the system keychain to save a gateway.");
    }
  }

  function load(): Profile[] {
    const data = readChoiceFile(roots, PROFILE_FILE, maxBytes);
    if (!data) {
      cachedRaw = null;
      cachedProfiles = null;
      return [];
    }
    if (cachedRaw === data && cachedProfiles !== null) {
      return structuredClone(cachedProfiles);
    }
    const parsed: Profile[] = JSON.parse(storage.decryptString(Buffer.from(data, "base64")));
    cachedRaw = data;
    cachedProfiles = structuredClone(parsed);
    return parsed;
  }

  function save(items: Profile[]): void {
    checkStorage();
    const data = storage.encryptString(JSON.stringify(items)).toString("base64");
    if (data.length > maxBytes) throw Error("Remove a saved gateway first.");
    writeChoiceFile(roots, PROFILE_FILE, data);
    if (readChoiceFile(roots, PROFILE_FILE, maxBytes) !== data) {
      throw Error("Could not save gateway credentials.");
    }
    cachedRaw = data;
    cachedProfiles = structuredClone(items);
  }

  return { checkStorage, load, save };
}
