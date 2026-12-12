/**
 * Device-local choice of what the Changes tab compares (plan D11).
 *
 * "session" is the default: the edits made in this chat. The workspace scopes
 * (uncommitted, branch) are read from git and only offered for git workspaces.
 * The branch scope also remembers the last base the user picked.
 */
import { useSyncExternalStore } from "react";

export type ChangesScope = "session" | "uncommitted" | "branch";

export interface ChangesScopePreference {
  scope: ChangesScope;
  /** Last explicit base for the branch scope; null follows the repository default. */
  base: string | null;
}

export const CHANGES_SCOPE_STORAGE_KEY = "nanobot-webui.changes-scope";

const DEFAULT_PREFERENCE: ChangesScopePreference = { scope: "session", base: null };

export function readChangesScopePreference(): ChangesScopePreference {
  try {
    const raw = window.localStorage.getItem(CHANGES_SCOPE_STORAGE_KEY);
    if (!raw) return DEFAULT_PREFERENCE;
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== "object" || parsed === null) return DEFAULT_PREFERENCE;
    const { scope, base } = parsed as { scope?: unknown; base?: unknown };
    return {
      scope: scope === "uncommitted" || scope === "branch" ? scope : "session",
      base: typeof base === "string" && base.length > 0 && base.length <= 200 ? base : null,
    };
  } catch {
    return DEFAULT_PREFERENCE;
  }
}

let cached: ChangesScopePreference | null = null;
const listeners = new Set<() => void>();

function snapshot(): ChangesScopePreference {
  if (cached === null) cached = readChangesScopePreference();
  return cached;
}

export function writeChangesScopePreference(next: Partial<ChangesScopePreference>): void {
  const current = snapshot();
  const merged: ChangesScopePreference = {
    scope: next.scope ?? current.scope,
    base: next.base === undefined ? current.base : next.base,
  };
  if (merged.scope === current.scope && merged.base === current.base) return;
  cached = merged;
  try {
    window.localStorage.setItem(CHANGES_SCOPE_STORAGE_KEY, JSON.stringify(merged));
  } catch {
    // Browser-only preference; never block the UI.
  }
  for (const listener of listeners) listener();
}

/** Drop the in-memory copy so the next read comes from storage (tests, storage events). */
export function resetChangesScopePreferenceCache(): void {
  cached = null;
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const onStorage = (event: StorageEvent) => {
    if (event.key === CHANGES_SCOPE_STORAGE_KEY || event.key === null) resetChangesScopePreferenceCache();
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

export function useChangesScopePreference(): ChangesScopePreference {
  return useSyncExternalStore(subscribe, snapshot, () => DEFAULT_PREFERENCE);
}

