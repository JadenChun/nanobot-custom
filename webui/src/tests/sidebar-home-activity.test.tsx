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
        onOpenApps={vi.fn()}
        onOpenSkills={vi.fn()}
        onOpenAutomations={vi.fn()}
        onOpenSearch={vi.fn()}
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
