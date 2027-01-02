import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { deleteChoiceFile, writeChoiceFile } from "../src/main/choice-file";
import type { Roots } from "../src/main/preferences";
import { createProfileStore, PROFILE_FILE, type SafeStorageLike } from "../src/main/profile-store";
import type { Profile } from "../src/main/remote-client";

let sandbox: string;
let home: string;

function makeRoots(): Roots {
  return { env: { HOME: home }, platform: "darwin", bundleDirectories: [] };
}

function sampleProfile(id: string, name = "Fedora"): Profile {
  return {
    id,
    origin: `https://${id}.tailnet.ts.net`,
    displayName: name,
    installation: `install-${id}`,
    privateKey: "pem-key",
    stateKey: "state-key",
  };
}

function makeStorage(available = true) {
  let decryptCalls = 0;
  let encryptCalls = 0;
  let failDecrypt = false;
  const storage: SafeStorageLike = {
    isEncryptionAvailable: () => available,
    getSelectedStorageBackend: () => "gnome_libsecret",
    encryptString(plainText: string) {
      encryptCalls += 1;
      return Buffer.from(`enc:${plainText}`, "utf8");
    },
    decryptString(encrypted: Buffer) {
      decryptCalls += 1;
      if (failDecrypt) throw Error("Keychain locked");
      const text = encrypted.toString("utf8");
      if (!text.startsWith("enc:")) throw Error("Bad ciphertext");
      return text.slice(4);
    },
  };
  return {
    storage,
    get decryptCalls() {
      return decryptCalls;
    },
    get encryptCalls() {
      return encryptCalls;
    },
    setFailDecrypt(value: boolean) {
      failDecrypt = value;
    },
  };
}

beforeEach(() => {
  sandbox = realpathSync(mkdtempSync(join(tmpdir(), "kohaku-profile-store-")));
  home = join(sandbox, "home");
  mkdirSync(join(home, "Library", "Application Support", "Kohaku"), { recursive: true });
});

afterEach(() => {
  rmSync(sandbox, { recursive: true, force: true });
});

describe("createProfileStore", () => {
  it("decrypts only once when the on-disk ciphertext is unchanged", () => {
    const roots = makeRoots();
    const fake = makeStorage();
    const first = sampleProfile("box-a", "Box A");
    const raw = fake.storage.encryptString(JSON.stringify([first])).toString("base64");
    writeChoiceFile(roots, PROFILE_FILE, raw);

    const store = createProfileStore({ roots, storage: fake.storage, platform: "darwin" });
    const a = store.load();
    const b = store.load();
    expect(a).toEqual([first]);
    expect(b).toEqual([first]);
    expect(fake.decryptCalls).toBe(1);

    // Mutating returned objects must not corrupt the cache.
    a[0]!.displayName = "Mutated";
    expect(store.load()[0]!.displayName).toBe("Box A");
    expect(fake.decryptCalls).toBe(1);
  });

  it("populates the cache on save without re-decrypting", () => {
    const roots = makeRoots();
    const fake = makeStorage();
    const store = createProfileStore({ roots, storage: fake.storage, platform: "darwin" });
    const items = [sampleProfile("box-a")];

    store.save(items);
    expect(fake.encryptCalls).toBe(1);
    expect(store.load()).toEqual(items);
    expect(fake.decryptCalls).toBe(0);
  });

  it("re-decrypts when the file on disk changes and clears cache when deleted", () => {
    const roots = makeRoots();
    const fake = makeStorage();
    const store = createProfileStore({ roots, storage: fake.storage, platform: "darwin" });
    const first = sampleProfile("box-a");
    const second = sampleProfile("box-b");

    store.save([first]);
    expect(store.load()).toEqual([first]);
    expect(fake.decryptCalls).toBe(0);

    // Simulate external change on disk.
    const externalRaw = fake.storage.encryptString(JSON.stringify([second])).toString("base64");
    writeChoiceFile(roots, PROFILE_FILE, externalRaw);
    expect(store.load()).toEqual([second]);
    expect(fake.decryptCalls).toBe(1);

    // Deleting the file returns empty and resets cache.
    deleteChoiceFile(roots, PROFILE_FILE);
    expect(store.load()).toEqual([]);
  });

  it("does not cache decryption failures so retrying after keychain unlock works", () => {
    const roots = makeRoots();
    const fake = makeStorage();
    const first = sampleProfile("box-a");
    writeChoiceFile(
      roots,
      PROFILE_FILE,
      fake.storage.encryptString(JSON.stringify([first])).toString("base64"),
    );

    const store = createProfileStore({ roots, storage: fake.storage, platform: "darwin" });
    fake.setFailDecrypt(true);
    expect(() => store.load()).toThrow("Keychain locked");
    expect(fake.decryptCalls).toBe(1);

    fake.setFailDecrypt(false);
    expect(store.load()).toEqual([first]);
    expect(fake.decryptCalls).toBe(2);
  });

  it("rejects unavailable encryption or linux basic_text backend", () => {
    const roots = makeRoots();
    const unavailable = makeStorage(false);
    const storeA = createProfileStore({ roots, storage: unavailable.storage, platform: "darwin" });
    expect(() => storeA.checkStorage()).toThrow("Unlock the system keychain");

    const basicText: SafeStorageLike = {
      ...makeStorage(true).storage,
      getSelectedStorageBackend: vi.fn(() => "basic_text"),
    };
    const storeB = createProfileStore({ roots, storage: basicText, platform: "linux" });
    expect(() => storeB.checkStorage()).toThrow("Unlock the system keychain");
  });
});
