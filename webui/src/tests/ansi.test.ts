import { describe, expect, it } from "vitest";

import { normalizeTerminalOutput, parseAnsiSegments, stripAnsi } from "@/lib/ansi";

const ESC = String.fromCharCode(27);
const BEL = String.fromCharCode(7);
const csi = (body: string) => ESC + "[" + body;
const render = (raw: string) => parseAnsiSegments(normalizeTerminalOutput(raw));
const plain = (raw: string) => render(raw).map((segment) => segment.text).join("");

describe("terminal output rendering", () => {
  it("leaves plain text as one unstyled segment", () => {
    expect(render("hello\nworld")).toEqual([{ text: "hello\nworld", style: undefined }]);
    expect(render("")).toEqual([]);
  });

  it("renders 16-colour, 256-colour and truecolour SGR with attributes and resets", () => {
    const segments = render(
      csi("31m") + "red" + csi("0m") + " plain " + csi("1;38;2;10;20;30m") + "bold" + csi("38;5;196m") + "!",
    );
    expect(segments.map((segment) => segment.text)).toEqual(["red", " plain ", "bold", "!"]);
    expect(segments[0].style?.color).toBe("#cd3131");
    expect(segments[1].style).toBeUndefined();
    expect(segments[2].style).toMatchObject({ color: "rgb(10, 20, 30)", fontWeight: 700 });
    expect(segments[3].style).toMatchObject({ color: "rgb(255, 0, 0)", fontWeight: 700 });
  });

  it("strips unknown sequences: cursor moves, erase, private modes, OSC titles and charset switches", () => {
    const raw = csi("2K") + csi("1A") + csi("?25l") + "keep" + ESC + "]0;window title" + BEL
      + ESC + "(B" + " this" + ESC + "]8;;https://example.test" + ESC + "\\" + "!" + ESC;
    expect(plain(raw)).toBe("keep this!");
    expect(stripAnsi(normalizeTerminalOutput(raw))).toBe("keep this!");
  });

  it("keeps only the last frame of a carriage-return progress line", () => {
    expect(plain("10%\r50%\r100%\ndone")).toBe("100%\ndone");
    expect(plain("line one\r\nline two")).toBe("line one\nline two");
  });

  it("keeps a colour that was set before a rewound progress line", () => {
    const segments = render(csi("32m") + "ok 1\rok 2\n" + "next");
    expect(segments.map((segment) => segment.text).join("")).toBe("ok 2\nnext");
    expect(segments[0].style?.color).toBe("#0dbc79");
  });
});

