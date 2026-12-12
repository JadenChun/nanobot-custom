import "@testing-library/jest-dom/vitest";
import { beforeAll, beforeEach } from "vitest";

import i18n, { initializeI18n, loadAllLocaleResources } from "@/i18n";
import { resetComposerDraftsForTests } from "@/lib/composer-drafts";
import { resetSessionPageCache } from "@/lib/session-page-cache";
import { SESSION_SUMMARY_PREF_STORAGE_KEY } from "@/lib/session-summary-preference";

function createTestStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear() {
      store.clear();
    },
    getItem(key: string) {
      return store.get(String(key)) ?? null;
    },
    key(index: number) {
      return Array.from(store.keys())[index] ?? null;
    },
    removeItem(key: string) {
      store.delete(String(key));
    },
    setItem(key: string, value: string) {
      store.set(String(key), String(value));
    },
  };
}

if (typeof window !== "undefined" && typeof localStorage.setItem !== "function") {
  const storage = createTestStorage();
  Object.defineProperty(window, "localStorage", {
    value: storage,
    configurable: true,
  });
  Object.defineProperty(globalThis, "localStorage", {
    value: storage,
    configurable: true,
    writable: true,
  });
}

// happy-dom doesn't ship with ``crypto.randomUUID``; shim a tiny v4-ish helper.
if (!("randomUUID" in globalThis.crypto)) {
  Object.defineProperty(globalThis.crypto, "randomUUID", {
    value: () =>
      "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
        const r = (Math.random() * 16) | 0;
        const v = c === "x" ? r : (r & 0x3) | 0x8;
        return v.toString(16);
      }),
    configurable: true,
  });
}

beforeAll(async () => {
  await initializeI18n();
  await loadAllLocaleResources();
});

beforeEach(async () => {
  await i18n.changeLanguage("en");
  document.documentElement.lang = "en";
  document.title = "Kohaku";
  localStorage.setItem("nanobot.locale", "en");
  // The Session summary visibility choice persists per device; start each
  // test from the automatic default.
  localStorage.removeItem(SESSION_SUMMARY_PREF_STORAGE_KEY);
  // The renderer page cache is module-level state. Reset it per test so a
  // cached window from one case cannot paint into another.
  resetSessionPageCache();
  resetComposerDraftsForTests();
});
