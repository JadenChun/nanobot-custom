import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { SidebarActivityState } from "@/components/ChatList";
import { Sidebar } from "@/components/Sidebar";
import type { ConnectionStatus } from "@/lib/types";
import { ClientProvider } from "@/providers/ClientProvider";

function renderSidebar(homeActivity: SidebarActivityState) {
  const fakeClient = {
    status: "open" as ConnectionStatus,
    onStatus: () => () => {},
  };

  return render(
    <ClientProvider client={fakeClient as never} token="tok-1">
      <Sidebar
        sessions={[]}
        activeKey={null}
        loading={false}
        newChatActive={false}
        homeActive
        homeActivity={homeActivity}
        onGoHome={vi.fn()}
        onNewChat={vi.fn()}
        onSelect={vi.fn()}
        onRequestDelete={vi.fn()}
        onTogglePin={vi.fn()}
        onRequestRename={vi.fn()}
        onToggleArchive={vi.fn()}
        onToggleGroup={vi.fn()}
        onRequestRenameProject={vi.fn()}
        onNewChatInProject={vi.fn()}
        onOpenSettings={vi.fn()}
        onOpenAutomations={vi.fn()}
        onToggleArchived={vi.fn()}
      />
    </ClientProvider>,
  );
}

describe("Sidebar homeActivity indicator", () => {
  it.each<SidebarActivityState>(["running", "updated", "recovery"])(
    "renders %s activity indicator inside a TooltipProvider without throwing",
    (activity) => {
      renderSidebar(activity);
      const homeRow = screen.getByTestId("sidebar-kohaku-home");
      expect(within(homeRow).getByRole("img")).toBeInTheDocument();
    },
  );
});

it("uses the gateway display name and releases its subscription on unmount", () => {
  const choose = vi.fn();
  const unsubscribe = vi.fn();
  window.kohakuGateway = {
    name: "fedora",
    choose,
    onName(listener) {
      listener("Fedora");
      return unsubscribe;
    },
  };
  try {
    const view = renderSidebar("running");
    const button = screen.getByTestId("sidebar-gateway-button");
    expect(button).toHaveTextContent("Fedora");
    expect(button).toHaveAttribute("aria-haspopup", "dialog");
    button.click();
    expect(choose).toHaveBeenCalledOnce();
    view.unmount();
    expect(unsubscribe).toHaveBeenCalledOnce();
  } finally {
    delete window.kohakuGateway;
  }
});

it("keeps all sidebar tabs on the same fixed icon rail geometry when collapsing", () => {
  const fakeClient = {
    status: "open" as ConnectionStatus,
    onStatus: () => () => {},
  };
  window.kohakuGateway = {
    name: "Mac Studio",
    choose: vi.fn(),
  };
  try {
    const { rerender } = render(
      <ClientProvider client={fakeClient as never} token="tok-1">
        <Sidebar
          sessions={[]}
          activeKey={null}
          loading={false}
          newChatActive={false}
          homeActive
          collapsed={false}
          onGoHome={vi.fn()}
          onOpenProjects={vi.fn()}
          onOpenMedia={vi.fn()}
          onNewChat={vi.fn()}
          onSelect={vi.fn()}
          onRequestDelete={vi.fn()}
          onTogglePin={vi.fn()}
          onRequestRename={vi.fn()}
          onToggleArchive={vi.fn()}
          onToggleGroup={vi.fn()}
          onRequestRenameProject={vi.fn()}
          onNewChatInProject={vi.fn()}
          onOpenSettings={vi.fn()}
          onOpenAutomations={vi.fn()}
          onToggleArchived={vi.fn()}
        />
      </ClientProvider>,
    );

    const checkTabGeometry = () => {
      const buttons = [
        screen.getByTestId("sidebar-gateway-button"),
        screen.getByRole("button", { name: "Kohaku" }),
        screen.getByRole("button", { name: "Projects" }),
        screen.getByRole("button", { name: "Media" }),
        screen.getByRole("button", { name: "Automations" }),
        screen.getByRole("button", { name: "Settings" }),
      ];
      for (const button of buttons) {
        expect(button).toHaveClass("w-full", "justify-start", "px-2.5");
        expect(button).not.toHaveClass("justify-center");
      }
    };

    checkTabGeometry();

    rerender(
      <ClientProvider client={fakeClient as never} token="tok-1">
        <Sidebar
          sessions={[]}
          activeKey={null}
          loading={false}
          newChatActive={false}
          homeActive
          collapsed
          onGoHome={vi.fn()}
          onOpenProjects={vi.fn()}
          onOpenMedia={vi.fn()}
          onNewChat={vi.fn()}
          onSelect={vi.fn()}
          onRequestDelete={vi.fn()}
          onTogglePin={vi.fn()}
          onRequestRename={vi.fn()}
          onToggleArchive={vi.fn()}
          onToggleGroup={vi.fn()}
          onRequestRenameProject={vi.fn()}
          onNewChatInProject={vi.fn()}
          onOpenSettings={vi.fn()}
          onOpenAutomations={vi.fn()}
          onToggleArchived={vi.fn()}
        />
      </ClientProvider>,
    );

    checkTabGeometry();
  } finally {
    delete window.kohakuGateway;
  }
});
