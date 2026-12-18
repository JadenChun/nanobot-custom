import type { MenuItemConstructorOptions } from "electron";

/** The parts of Electron's `ContextMenuParams` the edit menu reads. */
export type EditMenuParams = {
  isEditable: boolean;
  selectionText: string;
  misspelledWord: string;
  dictionarySuggestions: string[];
  editFlags: {
    canUndo: boolean;
    canRedo: boolean;
    canCut: boolean;
    canCopy: boolean;
    canPaste: boolean;
    canSelectAll: boolean;
  };
};

type ContextMenuContents = {
  on(event: "context-menu", listener: (event: unknown, params: EditMenuParams) => void): unknown;
  replaceMisspelling(text: string): void;
};

const MAX_SUGGESTIONS = 5;

/**
 * Electron shows no menu on right-click, so text fields had no Cut, Copy or Paste there.
 * This is the standard edit menu for a text field, Copy alone for selected page text, and
 * null elsewhere. A page that opens its own menu prevents the DOM event, and Electron then
 * never asks for this one.
 */
export function editContextMenuTemplate(
  params: EditMenuParams,
  replaceMisspelling: (text: string) => void,
): MenuItemConstructorOptions[] | null {
  const flags = params.editFlags;
  if (!params.isEditable) {
    if (!params.selectionText.trim()) return null;
    return [{ role: "copy", enabled: flags.canCopy }];
  }
  const items: MenuItemConstructorOptions[] = [];
  if (params.misspelledWord) {
    const suggestions = params.dictionarySuggestions.slice(0, MAX_SUGGESTIONS);
    for (const suggestion of suggestions) {
      items.push({ label: suggestion, click: () => replaceMisspelling(suggestion) });
    }
    if (suggestions.length === 0) items.push({ label: "No Guesses Found", enabled: false });
    items.push({ type: "separator" });
  }
  items.push(
    { role: "undo", enabled: flags.canUndo },
    { role: "redo", enabled: flags.canRedo },
    { type: "separator" },
    { role: "cut", enabled: flags.canCut },
    { role: "copy", enabled: flags.canCopy },
    { role: "paste", enabled: flags.canPaste },
    { type: "separator" },
    { role: "selectAll", enabled: flags.canSelectAll },
  );
  return items;
}

/** Shows the edit menu on right-click in `contents`, for the setup page and chat alike. */
export function installEditContextMenu(
  contents: ContextMenuContents,
  popup: (template: MenuItemConstructorOptions[]) => void,
): void {
  contents.on("context-menu", (_event, params) => {
    const template = editContextMenuTemplate(params, (text) => contents.replaceMisspelling(text));
    if (template) popup(template);
  });
}
