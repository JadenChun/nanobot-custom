import type { MenuItemConstructorOptions } from "electron";
import { describe, expect, it, vi } from "vitest";
import {
  editContextMenuTemplate,
  type EditMenuParams,
  installEditContextMenu,
} from "../src/main/context-menu";

const allFlags = {
  canUndo: true,
  canRedo: true,
  canCut: true,
  canCopy: true,
  canPaste: true,
  canSelectAll: true,
};

function params(overrides: Partial<EditMenuParams> = {}): EditMenuParams {
  return {
    isEditable: true,
    selectionText: "",
    misspelledWord: "",
    dictionarySuggestions: [],
    editFlags: allFlags,
    ...overrides,
  };
}

const roles = (template: MenuItemConstructorOptions[] | null) =>
  template?.map((item) => item.role ?? item.type ?? item.label);

describe("edit context menu", () => {
  it("offers the standard edit actions in a text field", () => {
    expect(roles(editContextMenuTemplate(params(), vi.fn()))).toEqual([
      "undo",
      "redo",
      "separator",
      "cut",
      "copy",
      "paste",
      "separator",
      "selectAll",
    ]);
  });

  it("disables actions the field cannot do", () => {
    const template = editContextMenuTemplate(
      params({ editFlags: { ...allFlags, canCut: false, canCopy: false, canUndo: false } }),
      vi.fn(),
    );
    const enabled = Object.fromEntries(
      (template ?? []).filter((item) => item.role).map((item) => [item.role, item.enabled]),
    );
    expect(enabled).toMatchObject({ undo: false, cut: false, copy: false, paste: true });
  });

  it("puts spelling suggestions first and replaces the word on click", () => {
    const replace = vi.fn();
    const template = editContextMenuTemplate(
      params({ misspelledWord: "teh", dictionarySuggestions: ["the", "ten"] }),
      replace,
    );
    expect(roles(template)?.slice(0, 3)).toEqual(["the", "ten", "separator"]);
    template?.[1]?.click?.({} as never, undefined, {} as never);
    expect(replace).toHaveBeenCalledWith("ten");
  });

  it("says so when a misspelled word has no suggestions", () => {
    const template = editContextMenuTemplate(params({ misspelledWord: "qzx" }), vi.fn());
    expect(template?.[0]).toMatchObject({ label: "No Guesses Found", enabled: false });
  });

  it("offers Copy for selected page text and nothing for a plain click", () => {
    expect(
      roles(editContextMenuTemplate(params({ isEditable: false, selectionText: "hi" }), vi.fn())),
    ).toEqual(["copy"]);
    expect(editContextMenuTemplate(params({ isEditable: false }), vi.fn())).toBeNull();
    expect(
      editContextMenuTemplate(params({ isEditable: false, selectionText: "  \n" }), vi.fn()),
    ).toBeNull();
  });

  it("pops the menu up from the window's context-menu event", () => {
    let listener: ((event: unknown, p: EditMenuParams) => void) | undefined;
    const replaceMisspelling = vi.fn();
    const popup = vi.fn();
    installEditContextMenu(
      {
        on: (_event, fn) => {
          listener = fn;
        },
        replaceMisspelling,
      },
      popup,
    );
    listener?.({}, params({ isEditable: false }));
    expect(popup).not.toHaveBeenCalled();
    listener?.({}, params({ misspelledWord: "teh", dictionarySuggestions: ["the"] }));
    expect(popup).toHaveBeenCalledTimes(1);
    const template = popup.mock.calls[0]?.[0] as MenuItemConstructorOptions[];
    template[0]?.click?.({} as never, undefined, {} as never);
    expect(replaceMisspelling).toHaveBeenCalledWith("the");
  });
});
