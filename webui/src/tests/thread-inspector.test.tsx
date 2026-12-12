import { act, fireEvent, render, screen } from "@testing-library/react";
import { Bot, FileText, Terminal } from "lucide-react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { InspectorTabKey } from "@/components/thread/inspector-tabs";
import { ThreadInspector, type InspectorTab } from "@/components/thread/ThreadInspector";
import { setAppLanguage } from "@/i18n";

function makeTabs(keys: InspectorTabKey[]): InspectorTab[] {
  return keys.map((key) => ({
    key,
    icon: key.startsWith("file:") ? FileText : key.startsWith("process:") ? Terminal : Bot,
    label: key,
    closeLabel: "Close " + key,
    content: <p>{"content of " + key}</p>,
  }));
}

function renderInspector(
  keys: InspectorTabKey[],
  selected: InspectorTabKey | null,
  handlers: { onSelect?: (key: InspectorTabKey) => void; onClose?: (key: InspectorTabKey) => void } = {},
) {
  return render(
    <ThreadInspector
      tabs={makeTabs(keys)}
      selected={selected}
      containerWidth={1400}
      visible
      onSelect={handlers.onSelect ?? (() => {})}
      onClose={handlers.onClose ?? (() => {})}
    />,
  );
}

describe("ThreadInspector tab strip", () => {
  beforeEach(async () => {
    await setAppLanguage("en");
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("keeps each tab addressable by its item key, including file and process tabs", () => {
    const onSelect = vi.fn();
    renderInspector(["changes", "file:/repo/a.py", "file:/repo/b.py", "process:p1"], "file:/repo/a.py", { onSelect });

    const tabs = screen.getAllByRole("tab");
    expect(tabs.map((tab) => tab.textContent)).toEqual(["changes", "file:/repo/a.py", "file:/repo/b.py", "process:p1"]);
    expect(screen.getByRole("tab", { name: "file:/repo/a.py" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "file:/repo/b.py" })).toHaveAttribute("aria-selected", "false");
    expect(screen.getByRole("tabpanel", { name: "file:/repo/a.py" })).toHaveTextContent("content of file:/repo/a.py");

    fireEvent.click(screen.getByRole("tab", { name: "process:p1" }));
    expect(onSelect).toHaveBeenCalledWith("process:p1");
  });

  it("closes the selected tab and moves focus to its right neighbour, else its left one", () => {
    const onClose = vi.fn();
    renderInspector(["changes", "file:/repo/a.py", "file:/repo/b.py"], "file:/repo/a.py", { onClose });

    fireEvent.click(screen.getByRole("button", { name: "Close file:/repo/a.py" }));
    expect(onClose).toHaveBeenCalledWith("file:/repo/a.py");
    expect(screen.getByRole("tab", { name: "file:/repo/b.py" })).toHaveFocus();
  });

  it("falls back to the left neighbour when the last tab closes", () => {
    renderInspector(["changes", "file:/repo/a.py", "file:/repo/b.py"], "file:/repo/b.py");
    fireEvent.click(screen.getByRole("button", { name: "Close file:/repo/b.py" }));
    expect(screen.getByRole("tab", { name: "file:/repo/a.py" })).toHaveFocus();
  });

  it("supports arrow, Home, End and Delete keys on the tab strip", () => {
    const onSelect = vi.fn();
    const onClose = vi.fn();
    renderInspector(["changes", "artifacts", "processes"], "artifacts", { onSelect, onClose });
    const tab = screen.getByRole("tab", { name: "artifacts" });

    fireEvent.keyDown(tab, { key: "ArrowRight" });
    expect(onSelect).toHaveBeenLastCalledWith("processes");
    fireEvent.keyDown(tab, { key: "Home" });
    expect(onSelect).toHaveBeenLastCalledWith("changes");
    fireEvent.keyDown(tab, { key: "End" });
    expect(onSelect).toHaveBeenLastCalledWith("processes");
    fireEvent.keyDown(tab, { key: "Delete" });
    expect(onClose).toHaveBeenCalledWith("artifacts");
  });

  describe("overflow", () => {
    function stubStripMetrics(scrollWidth: number, clientWidth: number) {
      vi.spyOn(HTMLElement.prototype, "scrollWidth", "get").mockReturnValue(scrollWidth);
      vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(clientWidth);
    }

    it("shows no fades and no tab menu while every tab fits", () => {
      stubStripMetrics(300, 300);
      renderInspector(["changes", "artifacts"], "changes");
      expect(screen.queryByTestId("inspector-tabs-fade-end")).not.toBeInTheDocument();
      expect(screen.queryByTestId("inspector-tabs-fade-start")).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Show all tabs" })).not.toBeInTheDocument();
    });

    it("fades the clipped edge and lists every tab in a menu when the strip overflows", async () => {
      stubStripMetrics(1200, 300);
      const onSelect = vi.fn();
      renderInspector(
        ["changes", "file:/repo/a.py", "file:/repo/b.py", "file:/repo/c.py", "process:p1"],
        "changes",
        { onSelect },
      );

      expect(screen.getByTestId("inspector-tabs-fade-end")).toBeInTheDocument();
      expect(screen.queryByTestId("inspector-tabs-fade-start")).not.toBeInTheDocument();

      const trigger = screen.getByRole("button", { name: "Show all tabs" });
      fireEvent.pointerDown(trigger, { button: 0 });
      const target = await screen.findByRole("menuitem", { name: /process:p1/ });
      expect(screen.getAllByRole("menuitem")).toHaveLength(5);

      await act(async () => {
        fireEvent.click(target);
      });
      expect(onSelect).toHaveBeenCalledWith("process:p1");
    });
  });
});
