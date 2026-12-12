import { useRef } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  SessionArtifactList,
  type SessionArtifactsListProps,
} from "@/components/thread/SessionArtifactList";
import {
  SessionProcessList,
  type SessionProcessControls,
} from "@/components/thread/SessionProcessList";
import { SubagentList, type SessionSubagents } from "@/components/thread/SubagentList";
import type { SessionActivityView } from "@/components/thread/summary/SessionSummarySections";
import { ThreadInspectorDialog } from "@/components/thread/ThreadInspector";
import { Button } from "@/components/ui/button";
import { useMobileBack } from "@/hooks/useMobileBack";

/** List views hosted by this panel; the Changes view has its own tab (SessionChangesPanel). */
export type SessionActivityPanelView = Exclude<SessionActivityView, "changes">;

/** Side-panel body for the Artifacts, Subagents and Processes list tabs. */
export function SessionActivityPanel({
  view,
  artifacts,
  subagents,
  processes,
  visible,
  modal,
  onOpenProcess,
  onClose,
}: {
  view: SessionActivityPanelView;
  artifacts?: Omit<SessionArtifactsListProps, "onViewAll">;
  subagents: SessionSubagents;
  processes?: SessionProcessControls;
  visible: boolean;
  modal: boolean;
  /** Opens one process's terminal tab. */
  onOpenProcess?: (processId: string) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation("common");
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  // Android Back closes the full-screen list, like its close button.
  useMobileBack(() => {
    onClose();
    return true;
  }, modal && visible);
  const hasArtifacts = !!artifacts?.artifacts.length;
  const hasSubagents = !!subagents.entries.length;
  const hasProcesses = !!processes?.processes.length;
  const viewLabels: Record<SessionActivityPanelView, string> = {
    artifacts: t("thread.sessionInfo.artifacts", { defaultValue: "Artifacts" }),
    subagents: t("thread.sessionInfo.subagents"),
    processes: t("thread.sessionInfo.processes"),
  };
  const content = (
    <div className="flex min-h-0 w-full min-w-0 flex-1 flex-col">
      {modal ? (
        <div className="flex items-center justify-between border-b border-border/60 px-4 py-2">
          <Dialog.Title className="text-sm font-medium">{t("thread.sessionInfo.title")}</Dialog.Title>
          <Dialog.Description className="sr-only">{viewLabels[view]}</Dialog.Description>
          <Button
            ref={closeButtonRef}
            type="button"
            variant="ghost"
            size="icon"
            className="size-8"
            aria-label={t("thread.sessionInfo.closeActivity")}
            onClick={onClose}
          >
            <X className="size-4" aria-hidden />
          </Button>
        </div>
      ) : null}
      <div className="scrollbar-thin scrollbar-track-transparent flex-1 overflow-auto overscroll-contain px-4 py-3">
        {view === "artifacts" && hasArtifacts && artifacts ? (
          <SessionArtifactList {...artifacts} />
        ) : view === "subagents" && hasSubagents ? (
          <SubagentList {...subagents} />
        ) : view === "processes" && hasProcesses && processes && visible ? (
          <SessionProcessList controls={processes} onOpenProcess={onOpenProcess} />
        ) : (
          <p className="text-xs text-muted-foreground">{t("thread.sessionInfo.nothingYet")}</p>
        )}
      </div>
    </div>
  );
  if (!modal) return content;
  if (!visible) return null;
  return (
    <ThreadInspectorDialog focusRef={closeButtonRef} onClose={onClose}>
      {content}
    </ThreadInspectorDialog>
  );
}
