// Small private files beside preferences.json that each hold one choice: the microphone answer
// (Linux), which the earlier Rust shell also wrote, and the theme.

import {
  closeSync,
  constants,
  fstatSync,
  fsyncSync,
  openSync,
  readSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { dirname } from "node:path";
import { preferencePath, type Roots } from "./preferences";

const NOFOLLOW_NONBLOCK = constants.O_NOFOLLOW | constants.O_NONBLOCK;

function choicePath(roots: Roots, name: string): string | null {
  try {
    return `${dirname(preferencePath(roots))}/${name}`;
  } catch {
    return null;
  }
}

/** The file's text, or null when it is missing, unreadable or longer than `maxBytes`. */
export function readChoiceFile(roots: Roots, name: string, maxBytes: number): string | null {
  const path = choicePath(roots, name);
  if (path === null) return null;
  try {
    const fd = openSync(path, constants.O_RDONLY | NOFOLLOW_NONBLOCK);
    try {
      if (!fstatSync(fd).isFile()) return null;
      // One byte more than allowed is enough to reject anything longer.
      const buffer = Buffer.alloc(maxBytes + 1);
      let length = 0;
      let count = -1;
      while (length < buffer.length && count !== 0) {
        count = readSync(fd, buffer, length, buffer.length - length, null);
        length += count;
      }
      return length > maxBytes ? null : buffer.toString("latin1", 0, length);
    } finally {
      closeSync(fd);
    }
  } catch {
    return null;
  }
}

function syncAndClose(fd: number, write?: string): void {
  try {
    if (write !== undefined) writeFileSync(fd, write);
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
}

/** Replaces the file atomically. A choice that cannot be saved is silently not saved. */
export function writeChoiceFile(roots: Roots, name: string, value: string): void {
  const path = choicePath(roots, name);
  if (path === null) return;
  const temporary = `${path}.tmp`;
  try {
    const fd = openSync(
      temporary,
      constants.O_WRONLY | constants.O_CREAT | constants.O_TRUNC | NOFOLLOW_NONBLOCK,
      0o600,
    );
    try {
      syncAndClose(fd, value);
      renameSync(temporary, path);
    } catch (error) {
      unlinkSync(temporary);
      throw error;
    }
    syncAndClose(openSync(dirname(path), constants.O_RDONLY));
  } catch {
    // Not saved.
  }
}

/** Removes the choice file if it exists. */
export function deleteChoiceFile(roots: Roots, name: string): void {
  const path = choicePath(roots, name);
  if (path === null) return;
  try {
    unlinkSync(path);
    syncAndClose(openSync(dirname(path), constants.O_RDONLY));
  } catch {
    // Missing or already removed.
  }
}
