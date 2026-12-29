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
import { InspectorTabFrame } from "@/components/thread/InspectorTabFrame";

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
  const hasArtifacts = Boolean(artifacts?.total || artifacts?.artifacts.length);
  const hasSubagents = !!subagents.entries.length;
  const hasProcesses = !!processes?.processes.length;
  const viewLabels: Record<SessionActivityPanelView, string> = {
    artifacts: t("thread.sessionInfo.artifacts", { defaultValue: "Artifacts" }),
    subagents: t("thread.sessionInfo.subagents"),
    processes: t("thread.sessionInfo.processes"),
  };
  return (
    <InspectorTabFrame
      title={viewLabels[view]}
      description={t("thread.sessionInfo.title")}
      closeLabel={t("thread.sessionInfo.closeActivity")}
      modal={modal}
      visible={visible}
      onClose={onClose}
    >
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
    </InspectorTabFrame>
  );
}
