import { BoardNotices } from "@/components/board/Board";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";
import { createPortal } from "react-dom";
import { Bot, FilePen, FileText, Globe, Layers, ListTodo, Loader2, PanelRight, Plus, RotateCcw, Terminal, X } from "lucide-react";
import { useTranslation } from "react-i18next";

import { FilePreviewAvailabilityProvider } from "@/components/FilePreviewAvailabilityContext";
import { FilePreviewPanel } from "@/components/FilePreviewPanel";
import { splitFilePath } from "@/components/FileReferenceChip";
import { ApprovalRequestCard } from "@/components/thread/ApprovalRequestCard";
import {
  DelegatedChildHistoryOverlay,
  delegatedChildHasValidAncestry,
  delegatedChildSummaryIsAuthorized,
  delegatedChildSource,
  findDelegatedChildApprovalPrompt,
} from "@/components/thread/DelegatedChildHistoryOverlay";
import {
  FolderAccessRequestCard,
  type CorrelatedFolderAccessResult,
  type FolderAccessResolveIntent,
} from "@/components/thread/FolderAccessRequestCard";
import { SessionHandleLabel } from "@/components/SessionHandleLabel";
import {
  ComputerUseHeaderButton,
  ComputerUsePip,
  ComputerUseProvider,
} from "@/components/thread/ComputerUseLiveView";
import { BrowserPanel } from "@/components/thread/browser/BrowserPanel";
import { BrowserPreviewPip } from "@/components/thread/browser/BrowserPreviewPip";
import { Button } from "@/components/ui/button";
import { PromptNavigator } from "@/components/thread/PromptNavigator";
import { RecoveryNotice } from "@/components/thread/RecoveryNotice";
import { SessionActivityPanel, type SessionActivityPanelView } from "@/components/thread/SessionActivityPanel";
import { SessionSummaryCard } from "@/components/thread/summary/SessionSummaryCard";
import { SessionSummaryMenu } from "@/components/thread/summary/SessionSummaryMenu";
import { MIN_DOCKED_CHAT_WIDTH, threadColumnLayout } from "@/components/thread/thread-column-layout";
import type { SessionActivityView } from "@/components/thread/summary/SessionSummarySections";
import { summarizeSessionFileChanges, type SessionFileChangeSummary } from "@/components/thread/session-file-changes";
import type { SessionSubagents } from "@/components/thread/SubagentList";
import { cn } from "@/lib/utils";
import { resolveRetainedContextUsage } from "@/lib/context-usage-retention";
import {
  readSessionSummaryPreference,
  writeSessionSummaryPreference,
  type SessionSummaryPreference,
} from "@/lib/session-summary-preference";
import {
  clearComposerDraftsForSession,
  draftNamespaceFor,
  handoffComposerDraft,
  loadComposerDraft,
  NEW_CHAT_DRAFT_KEY,
} from "@/lib/composer-drafts";
import { HomeHistory, type HomeDraft, type HomeClearRequest } from "./HomeHistory";
import { ThreadComposer } from "@/components/thread/ThreadComposer";
import { HarnessControl } from "@/components/thread/HarnessControl";
import type {
  ComposerContextUsage,
  ComposerRoundUsage,
} from "@/components/thread/ComposerUsagePopover";
import type { ModelPresetOption } from "@/components/thread/ModelPresetBadge";
import { ThreadHeader } from "@/components/thread/ThreadHeader";
import { SessionProcessStrip } from "@/components/thread/SessionProcessList";
import { browserViewStatus, useBrowserViews, useDesktopBrowserAvailable } from "@/hooks/useBrowserViews";
import { isActivityTabKey, useInspectorTabs, type InspectorTabKey } from "@/components/thread/inspector-tabs";
import { SessionChangesPanel } from "@/components/thread/changes/SessionChangesPanel";
import { ProcessTerminalPanel } from "@/components/thread/process/ProcessTerminalPanel";
import { InspectorTabFrame } from "@/components/thread/InspectorTabFrame";
import { MIN_INSPECTOR_DOCK_WIDTH, ThreadInspector, type InspectorTab } from "@/components/thread/ThreadInspector";
import { StreamErrorNotice } from "@/components/thread/StreamErrorNotice";
import {
  ThreadViewport,
  type ThreadViewportHandle,
  type ThreadViewportState,
} from "@/components/thread/ThreadViewport";
import { useKohakuStream, type SendAttachment, type SendOptions } from "@/hooks/useKohakuStream";
import { releaseFocusWithin, useExitPresence } from "@/hooks/useExitPresence";
import { useMobileBack } from "@/hooks/useMobileBack";
import { useArtifactBrowser } from "@/hooks/useSessionArtifacts";
import { useSessionHistory, type RevealPromptTarget } from "@/hooks/useSessions";
import { NextTurnSettingsTracker, type NextTurnSettingKind } from "@/lib/next-turn-settings";
import {
  ApiError,
  createProjectOperationId,
  fetchFilePreviewAvailability,
  fetchInstalledCliApps,
  fetchMcpPresets,
  FullAccessSetupError,
  isCanonicalAbsolutePath,
  listSlashCommands,
  parseProjectMutationError,
  prepareWorkspaceFullAccess,
  reconnectProjectAssignment,
  setWorkspaceAccessMode,
  WorkspaceModeConflictError,
} from "@/lib/api";
import type {
  SourceOriginPayload,
  WorkProposalPayload,
} from "@/lib/projects-types";
import { extractWorkProposals } from "@/lib/workProposals";
import {
  CLI_APPS_CHANGED_EVENT,
  installedCliAppsFromPayload,
  isCliAppsPayload,
} from "@/lib/cli-app-events";
import { NewTabPanel } from "./NewTabPanel";
import { desktopBrowserApi, isLocalDesktopShell } from "@/lib/desktop-host";
import { isMobileRuntimeActive, isMobileShell, mobileOwnerCapability } from "@/lib/mobile-runtime";
import {
  MCP_PRESETS_CHANGED_EVENT,
  installedMcpPresetsFromPayload,
  isMcpPresetsPayload,
} from "@/lib/mcp-preset-events";
import { messageDeliveryErrorKind, type CanonicalRunSnapshot, type StreamError } from "@/lib/kohaku-client";
import { inferProviderFromModelName, providerDisplayLabel } from "@/lib/provider-brand";
import { parseRiskyApprovalPrompt } from "@/lib/risky-approval";
import {
  delegatedChildReferences,
  delegatedChildRows,
  hideOffWindowDelegatedChildren,
  mergeDelegatedChildRows,
  parseDelegatedChildSummaryPayload,
  parseDelegatedChildPayload,
  sameSourceOrigin,
} from "@/lib/delegated-child-projection";
import type {
  ApprovalDecisionPayload,
  ChatSummary,
  ChatHarness,
  LiveExternalApproval,
  DelegatedChildReference,
  DelegatedChildPayload,
  DelegatedChildSummaryPayload,
  DelegatedChildStreamFrame,
  FolderAccessRequest,
  RoundUsage,
  SessionArtifact,
  SettingsPayload,
  SlashCommand,
  SkillSummary,
  UIMessage,
  SourceOrigin,
  WorkspaceScopePayload,
  WorkspaceAccessMode,
  WorkspaceOnceReceipt,
  WorkspacesPayload,
} from "@/lib/types";
import { projectWebuiThreadMessages } from "@/lib/thread-display-compat";
import { liveWorkSteps } from "@/lib/goal-plan";
import { LivePlanContext, LiveRunStateContext } from "@/components/thread/live-plan-context";
import { useClient } from "@/providers/ClientProvider";

type MessageShape = Pick<UIMessage, "role" | "kind" | "content" | "isStreaming" | "turnId">;

/**
 * Matches the `@container thread-viewport (max-width: 59rem)` rule that hides
 * the left prompt rail. Below this width the rail is hidden, so the header must
 * offer the prompt navigator instead.
 */
const PROMPT_RAIL_MIN_WIDTH = 944;
const EMPTY_FILE_CHANGES: SessionFileChangeSummary = { files: [], added: 0, deleted: 0 };

interface ChildHistoryInspection {
  parentKey: string;
  child: DelegatedChildReference;
  expectedRoot: SourceOrigin | null;
}

interface ChildApprovalPrompt {
  child: DelegatedChildPayload;
  requestKey: string;
  status: "loading" | "ready" | "unavailable";
  approvalId: string | null;
  summary: string;
  saveExclusionCommand?: string;
}

interface PendingChildApprovalDecision {
  requestKey: string;
  turnId: string;
  admitted: boolean;
}

interface PendingCanonicalHydrate {
  historyLineage: number;
  historyVersion: number;
  runGeneration: number;
  uiBaseline: MessageShape[];
  uiLineage: number | null;
  uiRevision: number;
}

interface PendingHistoryLineageCommit {
  lineage: number;
  messages: UIMessage[];
}

interface PendingCanonicalCommit {
  canonicalSnapshot: CanonicalRunSnapshot;
  completedTurnIds: string[];
  expectedUiRevision: number;
  historyLineage: number;
  historyVersion: number;
  hydrate: PendingCanonicalHydrate;
  messages: UIMessage[];
  previousMessages: UIMessage[];
}

type PendingRecoveryInvalidation =
  | {
      kind: "input";
      chatId: string;
      turnId: string;
      requestId: string;
      revision: number;
    }
  | {
      kind: "focus";
      chatId: string;
      requestId: string;
      revision: number;
    }
  | {
      kind: "replacement";
      chatId: string;
      requestId: string;
      revision: number;
    };

type WorkspaceFocusIdentity = Pick<WorkspaceScopePayload, "project_path" | "access_mode">;

interface PendingRecoveryResolve {
  intent: FolderAccessResolveIntent;
  result: CorrelatedFolderAccessResult | null;
  unconfirmedOnceProjection: CorrelatedFolderAccessResult | null;
  baselineFocus: WorkspaceFocusIdentity | null;
}

function workspaceFocusIdentity(scope: WorkspaceScopePayload | null | undefined): WorkspaceFocusIdentity | null {
  if (!scope || !scope.project_path) return null;
  return { project_path: scope.project_path, access_mode: scope.access_mode };
}

function sameWorkspaceFocus(
  left: WorkspaceFocusIdentity | null,
  right: WorkspaceFocusIdentity | null,
): boolean {
  return left !== null
    && right !== null
    && left.project_path === right.project_path
    && left.access_mode === right.access_mode;
}

function sameDelegatedChildProvenance(
  left: DelegatedChildPayload,
  right: DelegatedChildPayload,
): boolean {
  const leftSource = delegatedChildSource(left);
  const rightSource = delegatedChildSource(right);
  return left.parent_session_key === right.parent_session_key
    && left.parent_store_identity === right.parent_store_identity
    && left.parent_incarnation === right.parent_incarnation
    && left.parent_generation === right.parent_generation
    && left.root_key === right.root_key
    && left.root_store_identity === right.root_store_identity
    && left.root_incarnation === right.root_incarnation
    && left.root_generation === right.root_generation
    && leftSource !== null
    && rightSource !== null
    && sameSourceOrigin(leftSource, rightSource);
}

function sameDelegatedChildSummary(
  left: DelegatedChildSummaryPayload,
  right: DelegatedChildSummaryPayload,
): boolean {
  return JSON.stringify(parseDelegatedChildSummaryPayload(left))
    === JSON.stringify(parseDelegatedChildSummaryPayload(right));
}

function childApprovalCandidateKey(child: DelegatedChildPayload): string {
  return JSON.stringify([
    child.child_id,
    child.pending_approval_id,
    child.blocked_run_id,
    child.state,
    child.run_sequence,
    child.state_sequence,
    child.parent_session_key,
    child.parent_store_identity,
    child.parent_incarnation,
    child.parent_generation,
    child.root_key,
    child.root_store_identity,
    child.root_incarnation,
    child.root_generation,
    child.child_session_key,
    child.child_store_identity,
    child.child_incarnation,
    child.child_generation,
  ]);
}

function sameManagedAccess(
  left: NonNullable<FolderAccessRequest["selected_access"]>,
  right: NonNullable<WorkspaceScopePayload["effective_access"]>,
): boolean {
  return left.policy === "managed"
    && right.policy === "managed"
    && left.source === right.source
    && left.grant_root === right.grant_root
    && left.exists === right.exists
    && left.read === right.read
    && left.write === right.write
    && left.boundary === right.boundary
    && left.commands.requested === right.commands.requested
    && left.commands.available === right.commands.available
    && left.commands.backend === right.commands.backend
    && left.commands.reason === right.commands.reason;
}

function folderResolveProjectionMatches(
  intent: FolderAccessResolveIntent,
  result: CorrelatedFolderAccessResult,
  expectedAccessMode: WorkspaceFocusIdentity["access_mode"],
  expectedCanonicalPath: string | null = intent.canonicalPath,
): boolean {
  if (typeof expectedCanonicalPath !== "string" || !expectedCanonicalPath
    || expectedCanonicalPath.length > 2048 || expectedCanonicalPath.includes("\0")
    || !isCanonicalAbsolutePath(expectedCanonicalPath)) return false;
  const request = result.workspace_access_request;
  const scope = result.workspace_scope;
  const isOnce = intent.duration === "once";
  const commonMatches = request.chat_id === intent.chatId
    && request.access_request_id === intent.accessRequestId
    && request.revision > intent.expectedRevision
    && request.task.turn_id === intent.taskTurnId
    && request.status === "ready"
    && request.can_continue
    && request.selected_path === expectedCanonicalPath
    && request.selected_access !== null
    && (isOnce || scope.project_path === expectedCanonicalPath)
    && scope.access_mode === expectedAccessMode
    && scope.effective_access !== undefined
    && (isOnce || sameManagedAccess(request.selected_access, scope.effective_access))
    && (intent.expectedFileAccess === undefined
      || request.selected_access.write === (intent.expectedFileAccess === "read_write"))
    && (intent.expectedCommands === undefined
      || (request.selected_access.commands.requested === intent.expectedCommands
        || (intent.expectedCommands === false && request.selected_access.commands.requested)))
    && (request.selected_duration == null || request.selected_duration === intent.duration);
  if (!commonMatches) return false;
  if (intent.duration !== "once") return true;
  const permissions = result.workspace_permissions;
  const taskAccess = permissions?.task_access;
  const selectedAccess = request.selected_access;
  const folder = taskAccess?.folders.find((candidate) => candidate.path === expectedCanonicalPath);
  return !!permissions
    && !!taskAccess
    && !!selectedAccess
    && typeof intent.expectedPermissionRevision === "number"
    && intent.expectedFileAccess !== undefined
    && typeof intent.expectedCommands === "boolean"
    && permissions.runtime_id === intent.expectedRuntimeId
    && permissions.revision > intent.expectedPermissionRevision
    && permissions.mode === "restricted"
    && permissions.state === "active"
    && taskAccess.task_turn_id === intent.taskTurnId
    && taskAccess.state === "active"
    && folder?.file_access === intent.expectedFileAccess
    && folder?.commands === intent.expectedCommands
    && request.selected_duration === "once"
    && request.task_access_state === "active"
    && scope.access_mode === "restricted"
    && selectedAccess.source === "task"
    && selectedAccess.grant_root === expectedCanonicalPath
    && selectedAccess.read
    && selectedAccess.write === (intent.expectedFileAccess === "read_write")
    && (selectedAccess.commands.requested === intent.expectedCommands
      || (intent.expectedCommands === false && selectedAccess.commands.requested));
}

function folderResolveResultMatches(
  intent: FolderAccessResolveIntent,
  result: CorrelatedFolderAccessResult,
  expectedAccessMode: WorkspaceFocusIdentity["access_mode"],
): boolean {
  const canonicalPath = intent.duration === "once"
    ? result.once_receipt?.canonical_path ?? null
    : intent.canonicalPath;
  if (!folderResolveProjectionMatches(intent, result, expectedAccessMode, canonicalPath)) return false;
  if (intent.duration !== "once") return true;
  const receipt: WorkspaceOnceReceipt | undefined = result.once_receipt;
  const request = result.workspace_access_request;
  const permissions = result.workspace_permissions;
  return !!receipt
    && !!permissions
    && receipt.duration === "once"
    && receipt.access_request_id === intent.accessRequestId
    && receipt.request_revision === request.revision
    && receipt.task_turn_id === intent.taskTurnId
    && receipt.submitted_path === intent.submittedPath
    && receipt.canonical_path === canonicalPath
    && receipt.runtime_id === intent.expectedRuntimeId
    && receipt.permission_revision === permissions.revision
    && receipt.file_access === intent.expectedFileAccess
    && receipt.commands === intent.expectedCommands;
}

function sameFolderResolveAcknowledgement(
  left: CorrelatedFolderAccessResult,
  right: CorrelatedFolderAccessResult,
): boolean {
  const leftPermissions = left.workspace_permissions;
  const rightPermissions = right.workspace_permissions;
  return left.workspace_access_request.chat_id === right.workspace_access_request.chat_id
    && left.workspace_access_request.access_request_id === right.workspace_access_request.access_request_id
    && left.workspace_access_request.revision === right.workspace_access_request.revision
    && left.workspace_access_request.task.turn_id === right.workspace_access_request.task.turn_id
    && left.workspace_access_request.selected_path === right.workspace_access_request.selected_path
    && left.workspace_scope.project_path === right.workspace_scope.project_path
    && left.workspace_scope.access_mode === right.workspace_scope.access_mode
    && !!left.workspace_access_request.selected_access
    && !!right.workspace_access_request.selected_access
    && !!left.workspace_scope.effective_access
    && !!right.workspace_scope.effective_access
    && sameManagedAccess(left.workspace_access_request.selected_access, right.workspace_access_request.selected_access)
    && sameManagedAccess(left.workspace_scope.effective_access, right.workspace_scope.effective_access)
    && (leftPermissions === undefined
      ? rightPermissions === undefined
      : !!rightPermissions
        && leftPermissions.runtime_id === rightPermissions.runtime_id
        && leftPermissions.revision === rightPermissions.revision
        && leftPermissions.mode === rightPermissions.mode
        && leftPermissions.state === rightPermissions.state
        && leftPermissions.task_access?.task_turn_id === rightPermissions.task_access?.task_turn_id
        && leftPermissions.task_access?.state === rightPermissions.task_access?.state);
}

function requestMatchesResolveAcknowledgement(
  request: FolderAccessRequest,
  result: CorrelatedFolderAccessResult,
): boolean {
  const acknowledged = result.workspace_access_request;
  const effectiveAccess = result.workspace_scope.effective_access;
  return request.chat_id === acknowledged.chat_id
    && request.access_request_id === acknowledged.access_request_id
    && request.revision === acknowledged.revision
    && request.task.turn_id === acknowledged.task.turn_id
    && request.status === "ready"
    && request.can_continue
    && request.selected_path === acknowledged.selected_path
    && request.selected_access !== null
    && (acknowledged.selected_duration == null || request.selected_duration === acknowledged.selected_duration)
    && (acknowledged.selected_duration !== "once"
      || request.task_access_state === "active")
    && effectiveAccess !== undefined
    && sameManagedAccess(request.selected_access, effectiveAccess);
}

function sameFolderResolveIntent(
  left: FolderAccessResolveIntent,
  right: FolderAccessResolveIntent,
): boolean {
  return left.chatId === right.chatId
    && left.accessRequestId === right.accessRequestId
    && left.expectedRevision === right.expectedRevision
    && left.taskTurnId === right.taskTurnId
    && left.duration === right.duration
    && left.expectedRuntimeId === right.expectedRuntimeId
    && left.expectedPermissionRevision === right.expectedPermissionRevision
    && left.expectedFileAccess === right.expectedFileAccess
    && left.expectedCommands === right.expectedCommands
    && left.submittedPath === right.submittedPath
    && left.canonicalPath === right.canonicalPath;
}

function sameMessageShape(a: MessageShape, b: MessageShape): boolean {
  return (
    a.role === b.role
    && (a.kind ?? "") === (b.kind ?? "")
    && a.content === b.content
    && (!a.turnId || !b.turnId || a.turnId === b.turnId)
  );
}

function latestComposerContextUsage(messages: UIMessage[]): ComposerContextUsage | null {
  // Completion metadata may live on an earlier cumulative answer, a notice, or
  // the exact user row. Row placement is not a request-generation receipt.
  let end = messages.length;
  while (end > 0) {
    let start = end - 1;
    while (start > 0 && messages[start].role !== "user") start -= 1;
    const turn = messages.slice(start, end);
    const successes = turn.filter((m) => m.kind === "compaction" && m.compaction?.phase === "succeeded");
    let carrier: UIMessage | undefined;
    for (let i = turn.length - 1; i >= 0; i -= 1) {
      const row = turn[i];
      if (row.contextUsage === undefined) continue;
      const seq = row.contextUsage?.completionTurnSeq;
      if (!row.turnId || typeof seq !== "number" || !Number.isInteger(seq) || seq < 0) return null;
      if (!carrier || (carrier.turnId === row.turnId && seq > carrier.contextUsage!.completionTurnSeq!)) {
        carrier = row;
      }
    }
    if (carrier) {
      const snapshot = carrier.contextUsage!;
      const count = snapshot.contextTokens;
      const window = snapshot.contextWindowTokens;
      if (
        carrier.isStreaming || typeof count !== "number" || !Number.isInteger(count) || count < 0
        || (window !== null && (typeof window !== "number" || !Number.isInteger(window) || window <= 0))
        || successes.some((boundary) => (
          boundary.turnId !== carrier.turnId
          || typeof boundary.turnSeq !== "number" || !Number.isInteger(boundary.turnSeq) || boundary.turnSeq < 0
          || snapshot.completionTurnSeq! <= boundary.turnSeq
        ))
      ) return null;
      return { contextTokens: count, ...(window !== null ? { contextWindowTokens: window } : {}) };
    }
    // Legacy additive usage has no dispatch proof across *any* success in its
    // turn, even if a later canonical rewrite happens to carry it after notice.
    if (successes.length) return null;
    for (let i = turn.length - 1; i >= 0; i -= 1) {
      const row = turn[i];
      const count = row.usage?.context_tokens;
      if (row.role === "assistant" && row.kind !== "trace" && !row.isStreaming
        && typeof count === "number" && Number.isFinite(count) && count >= 0) {
        return {
          contextTokens: count,
          ...(typeof row.contextWindowTokens === "number" ? { contextWindowTokens: row.contextWindowTokens } : {}),
        };
      }
    }
    end = start;
  }
  return null;
}

function recentComposerRoundUsage(messages: UIMessage[]): ComposerRoundUsage[] {
  const recent: ComposerRoundUsage[] = [];
  const seenTurns = new Set<string>();
  for (let index = messages.length - 1; index >= 0 && recent.length < 8; index -= 1) {
    const message = messages[index];
    const turnKey = message.turnId || message.id;
    if (
      message.role !== "assistant"
      || message.kind === "trace"
      || message.isStreaming
      || seenTurns.has(turnKey)
    ) {
      continue;
    }

    seenTurns.add(turnKey);
    const rounds: RoundUsage[] = message.roundUsages ?? [];
    for (let roundIndex = rounds.length - 1; roundIndex >= 0; roundIndex -= 1) {
      const round = rounds[roundIndex];
      const inputTokens = round.prompt_tokens;
      if (
        recent.length >= 8
        || typeof inputTokens !== "number"
        || !Number.isFinite(inputTokens)
        || inputTokens <= 0
      ) {
        continue;
      }
      const outputTokens = round.completion_tokens;
      const cachedTokens = round.cached_tokens;
      const estimatedTokens = round.estimated_tokens;
      const generationMs = round.generation_ms;
      recent.push({
        id: `${turnKey}:${roundIndex}`,
        timestamp: message.completedAt ?? message.createdAt,
        inputTokens,
        ...(typeof outputTokens === "number" && Number.isFinite(outputTokens)
          ? { outputTokens }
          : {}),
        ...(typeof cachedTokens === "number" && Number.isFinite(cachedTokens)
          ? { cachedTokens }
          : {}),
        ...(typeof estimatedTokens === "number" && Number.isFinite(estimatedTokens)
          ? { estimatedTokens }
          : {}),
        ...(typeof generationMs === "number" && Number.isFinite(generationMs)
          ? { generationMs }
          : {}),
      });
    }
  }
  return recent.reverse();
}

function snapshotPreservesMessage(
  current: MessageShape,
  candidate: MessageShape,
  allowCompletedTurnReplacement: boolean,
): boolean {
  if (sameMessageShape(current, candidate)) return true;
  if (
    allowCompletedTurnReplacement
    && current.role === "assistant"
    && candidate.role === current.role
    && (candidate.kind ?? "") === (current.kind ?? "")
    && !!current.turnId
    && candidate.turnId === current.turnId
  ) {
    return true;
  }
  return (
    current.role === "assistant"
    && current.isStreaming === true
    && candidate.role === current.role
    && (candidate.kind ?? "") === (current.kind ?? "")
    && (!current.turnId || !candidate.turnId || candidate.turnId === current.turnId)
    && candidate.content.startsWith(current.content)
  );
}

function durableMessageShape(message: UIMessage): MessageShape | null {
  // A local uncertain input is retained for display, not durable-tail proof.
  if (message.role === "user" && message.deliveryStatus === "unknown") return null;
  if (message.kind === "trace") return null;
  if (message.role !== "user" && message.role !== "assistant") return null;
  if (message.role === "assistant" && !message.content.trim() && !message.media?.length) {
    return null;
  }
  return {
    role: message.role,
    kind: message.kind,
    content: message.content,
    isStreaming: message.isStreaming,
    turnId: message.turnId,
  };
}

function durableMessageShapes(messages: UIMessage[]): MessageShape[] {
  return messages
    .map(durableMessageShape)
    .filter((message): message is MessageShape => message !== null);
}

function preservesMessageShapes(
  expected: MessageShape[],
  candidates: MessageShape[],
  allowCompletedTurnReplacement: boolean,
): boolean {
  let cursor = 0;
  let previousCandidate: MessageShape | null = null;
  for (const message of expected) {
    if (
      allowCompletedTurnReplacement
      && previousCandidate?.role === "assistant"
      && message.role === "assistant"
      && !!message.turnId
      && message.turnId === previousCandidate.turnId
    ) {
      // A delayed websocket delta can briefly create a second bubble after an
      // HTTP completion snapshot. The completed replay is authoritative for
      // that turn, so both local fragments may map to its single assistant row.
      continue;
    }
    let found = false;
    while (cursor < candidates.length) {
      const candidate = candidates[cursor];
      cursor += 1;
      if (snapshotPreservesMessage(message, candidate, allowCompletedTurnReplacement)) {
        found = true;
        previousCandidate = candidate;
        break;
      }
    }
    if (!found) return false;
  }
  return true;
}

function preservesDurableMessages(
  current: UIMessage[],
  snapshot: UIMessage[],
  allowCompletedTurnReplacement = false,
): boolean {
  // Canonical history refreshes can race with live websocket messages after fork/send.
  // Never accept a refreshed snapshot that drops a user/assistant message already shown.
  const expected = durableMessageShapes(current);
  if (expected.length === 0) return true;
  return preservesMessageShapes(
    expected,
    durableMessageShapes(snapshot),
    allowCompletedTurnReplacement,
  );
}

function resetDropsPostRequestDurableTail(
  baseline: MessageShape[],
  current: UIMessage[],
  snapshot: UIMessage[],
): boolean {
  const currentDurable = durableMessageShapes(current);
  let stablePrefixLength = 0;
  while (
    stablePrefixLength < baseline.length
    && stablePrefixLength < currentDurable.length
    && sameMessageShape(baseline[stablePrefixLength], currentDurable[stablePrefixLength])
  ) {
    stablePrefixLength += 1;
  }
  const postRequestTail = currentDurable.slice(stablePrefixLength);
  if (postRequestTail.length === 0) return false;
  return !preservesMessageShapes(
    postRequestTail,
    durableMessageShapes(snapshot),
    true,
  );
}

function isStaleThreadSnapshot(
  current: UIMessage[],
  snapshot: UIMessage[],
  allowCompletedTurnReplacement = false,
): boolean {
  if (current.length === 0) return false;
  if (snapshot.length === 0) return true;
  if (!preservesDurableMessages(current, snapshot, allowCompletedTurnReplacement)) return true;
  if (snapshot.length >= current.length) return false;
  if (allowCompletedTurnReplacement) return false;
  return snapshot.every((message, index) => sameMessageShape(current[index], message));
}

function prependOlderHistoryPrefix(
  current: UIMessage[],
  normalizedHistory: UIMessage[],
): UIMessage[] | null {
  const currentTranscript = current.filter((row) => row.kind !== "delegated_child");
  if (currentTranscript.length === 0 || normalizedHistory.length === 0) return null;
  const firstCurrent = currentTranscript[0];
  const prefixCount = normalizedHistory.findIndex(
    (candidate) => candidate.id === firstCurrent.id,
  );
  if (prefixCount <= 0) return null;
  const overlapCount = normalizedHistory.length - prefixCount;
  if (overlapCount <= 0 || overlapCount > currentTranscript.length) return null;
  for (let index = 0; index < overlapCount; index += 1) {
    const historyRow = normalizedHistory[prefixCount + index];
    const currentRow = currentTranscript[index];
    if (historyRow.id !== currentRow.id && !sameMessageShape(historyRow, currentRow)) {
      return null;
    }
  }
  return [...normalizedHistory.slice(0, prefixCount), ...current];
}

function latestActiveTurnId(messages: UIMessage[], runStartedAt: number | null): string | null {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message.isStreaming && message.turnId) return message.turnId;
  }
  if (runStartedAt === null) return null;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (
      message.role !== "user"
      && message.turnId
      && message.createdAt >= runStartedAt * 1000
    ) return message.turnId;
  }
  return null;
}

function hasInlineDeliveryError(
  messages: UIMessage[],
  error: StreamError | null,
): boolean {
  if (!error?.turnId) return false;
  const kind = messageDeliveryErrorKind(error);
  if (!kind) return false;
  return messages.some((message) => (
    message.role === "user"
    && message.turnId === error.turnId
    && (message.deliveryStatus === "failed" || message.deliveryStatus === "unknown")
    && message.deliveryErrorKind === kind
  ));
}

function preserveUnknownDeliveryStatus(
  current: UIMessage[],
  snapshot: UIMessage[],
): UIMessage[] {
  const uncertainRows = new Map<string, UIMessage>();
  for (const message of current) {
    if (
      message.role === "user"
      && message.turnId
      && message.deliveryStatus === "unknown"
    ) {
      uncertainRows.set(message.turnId, message);
    }
  }
  if (uncertainRows.size === 0) return snapshot;

  const restored = new Set<string>();
  const projected = snapshot.map<UIMessage>((message) => {
    const turnId = message.role === "user" ? message.turnId : undefined;
    if (!turnId || restored.has(turnId)) return message;
    const uncertain = uncertainRows.get(turnId);
    if (!uncertain) return message;
    restored.add(turnId);
    return {
      ...message,
      deliveryStatus: "unknown",
      deliveryErrorKind: uncertain.deliveryErrorKind,
      deliveryStartedAt: uncertain.deliveryStartedAt ?? uncertain.createdAt,
    };
  });
  // A bounded/reset page can omit an UNKNOWN attempt. Retain its local row
  // only for display; canonical execution/source evidence still uses snapshot.
  return [...projected, ...[...uncertainRows].flatMap(([turnId, message]) => (
    restored.has(turnId) ? [] : [message]
  ))];
}

function completedAssistantTurnIds(messages: UIMessage[]): string[] {
  return Array.from(new Set(
    messages
      .filter((message) => message.role === "assistant" && !!message.turnId)
      .map((message) => message.turnId as string),
  ));
}

function canonicalRunSnapshot(
  messages: UIMessage[],
  hasPendingToolCalls: boolean,
  activeTurnId: string | null,
  activitySnapshotAvailable: boolean,
): CanonicalRunSnapshot {
  return {
    observedTurnIds: Array.from(new Set(
      messages
        .filter((message) => message.role === "user" && !!message.turnId)
        .map((message) => message.turnId as string),
    )),
    hasPendingToolCalls,
    activeTurnId,
    activitySnapshotAvailable,
  };
}

type FilePreviewAvailabilityCacheEntry = {
  available?: boolean;
  promise: Promise<boolean>;
  revision: string;
};

interface ThreadShellProps {
  session: ChatSummary | null;
  routeSessionKey?: string | null;
  openingConversation?: boolean;
  sessions?: ChatSummary[];
  title: string;
  onToggleSidebar: () => void;
  onGoHome?: () => void;
  onNewChat?: () => void;
  onCreateChat?: (
    workspaceScope?: WorkspaceScopePayload | null,
    initialMessage?: string,
    modelPreset?: string | null,
    options?: { fullAccess?: boolean; harness?: ChatHarness; reasoningEffort?: string | null },
  ) => Promise<string | null>;
  onForkChat?: (sourceChatId: string, beforeUserIndex: number) => Promise<string | null>;
  onTurnEnd?: () => void;
  theme?: "light" | "dark";
  onToggleTheme?: () => void;
  hideSidebarToggleForHostChrome?: boolean;
  hideSidebarToggle?: boolean;
  hideThemeButton?: boolean;
  hideHeaderTitle?: boolean;
  /** Hide the repeated session identity in the main app header while keeping actions. */
  hideHeaderIdentity?: boolean;
  /** Hide the persistent left prompt rail in the main app transcript. */
  hidePromptRail?: boolean;
  inlineHandle?: boolean;
  hideHeader?: boolean;
  headerActions?: ReactNode;
  headerPortalTarget?: HTMLElement | null;
  headerActive?: boolean;
  composerActive?: boolean;
  composerInputAriaLabel?: string;
  emptyComposerVariant?: "hero" | "thread";
  workspaceScope?: WorkspaceScopePayload | null;
  workspaceDefaultScope?: WorkspaceScopePayload | null;
  workspaceControls?: WorkspacesPayload["controls"] | null;
  workspaces?: WorkspacesPayload | null;
  onRefreshWorkspaces?: () => Promise<void>;
  workspaceScopeDisabled?: boolean;
  workspaceError?: string | null;
  onDismissWorkspaceError?: () => void;
  onWorkspaceScopeChange?: (scope: WorkspaceScopePayload) => void;
  onWorkspaceScopeAcknowledged?: (scope: WorkspaceScopePayload) => void;
  settingsSnapshot?: SettingsPayload | null;
  onOpenModelSettings?: () => void;
  skills?: SkillSummary[];
  homeMode?: boolean;
  homeRevision?: number;
  homeModel?: string | null;
  onRefreshHome?: () => Promise<void>;
  liveWorkStrip?: ReactNode;
  homeWorkRail?: ReactNode;
  onHomeProposals?: (sessionKey: string, proposals: WorkProposalPayload[]) => void;
  emptyDraftKey?: string | null;
  sessionQuestions?: ReactNode;
  linkedAssignmentReconnect?: {
    projectId: string;
    projectName: string;
    assignmentId: string;
    assignmentRevision: number;
    role: string;
    newOrigin: SourceOriginPayload;
  } | null;
  onProjectsMutated?: () => void;
  projectsStale?: boolean;
  projectsMutationsEnabled?: boolean;
}

function toModelBadgeLabel(modelName: string | null): string | null {
  if (!modelName) return null;
  const trimmed = modelName.trim();
  if (!trimmed) return null;
  const leaf = trimmed.split("/").pop() ?? trimmed;
  return leaf || trimmed;
}

interface ModelBadgeInfo {
  label: string | null;
  model: string | null;
  provider: string | null;
  providerLabel: string | null;
  needsSetup: boolean;
}

function modelPresetForBadge(
  settings: SettingsPayload | null,
  scopedPreset: string | null,
): SettingsPayload["model_presets"][number] | null {
  if (!settings) return null;
  if (scopedPreset) {
    return settings.model_presets.find((preset) => preset.name === scopedPreset) ?? null;
  }
  const configured = settings.agent.model_preset || "default";
  return (
    settings.model_presets.find((preset) => preset.name === configured)
    ?? settings.model_presets.find((preset) => preset.active)
    ?? null
  );
}

function toModelBadgeInfo(
  modelName: string | null,
  settings: SettingsPayload | null,
  modelPreset: string | null = null,
): ModelBadgeInfo {
  const scopedPreset = modelPreset?.trim() || null;
  const preset = modelPresetForBadge(settings, scopedPreset);
  const model = scopedPreset
    ? preset?.model || null
    : settings?.agent.model || modelName || null;
  const label = preset
    ? preset.is_default
      ? preset.label?.trim() || "Default"
      : preset.name.trim()
    : scopedPreset || toModelBadgeLabel(model);
  const rawProvider = preset?.provider
    || (!scopedPreset ? settings?.agent.provider : null)
    || null;
  const provider = rawProvider === "auto"
    ? preset?.resolved_provider
      || (!scopedPreset ? settings?.agent.resolved_provider : null)
      || null
    : rawProvider || inferProviderFromModelName(model);
  const providerRow = provider
    ? settings?.providers.find((item) => item.name === provider)
    : null;
  const needsSetup = Boolean(
    settings && (!model || !provider || !providerRow || !providerRow.configured),
  );
  return {
    label,
    model: toModelBadgeLabel(model),
    provider,
    providerLabel: provider ? providerDisplayLabel(settings?.providers ?? [], provider) : null,
    needsSetup,
  };
}

function modelPresetOptionsFromSettings(
  settings: SettingsPayload | null,
): ModelPresetOption[] {
  if (!settings) return [];
  const order = new Map(
    (settings.model_call_order ?? []).map((name, index) => [name.trim(), index]),
  );
  return settings.model_presets
    .filter((preset) =>
      !preset.is_default &&
      preset.name.trim() &&
      (order.size === 0 || order.has(preset.name.trim())),
    )
    .sort((a, b) => (
      (order.get(a.name.trim()) ?? Number.POSITIVE_INFINITY)
      - (order.get(b.name.trim()) ?? Number.POSITIVE_INFINITY)
    ))
    .map((preset) => {
      const name = preset.name.trim();
      const options = preset.reasoning_effort_values?.filter(Boolean) ?? [];
      const configuredDefault = preset.reasoning_effort?.trim() || null;
      const modelDefault = preset.default_reasoning_effort?.trim() || null;
      const effectiveDefault = configuredDefault
        ?? (modelDefault && (options.length === 0 || options.includes(modelDefault)) ? modelDefault : null)
        ?? (preset.effective_reasoning_effort?.trim() || null);
      return {
        name,
        model: preset.model,
        provider: preset.resolved_provider || preset.provider,
        defaultReasoningEffort: effectiveDefault,
        reasoningEffortOptions: options.length > 0 ? options : undefined,
      };
    });
}

function modelReasoningCommand(preset: string, effort: string | null): string {
  return `/model --effort=${effort ?? "default"} ${preset}`;
}

const HERO_GREETING_KEYS = [
  "thread.empty.greetings.workOn",
  "thread.empty.greetings.start",
  "thread.empty.greetings.build",
  "thread.empty.greetings.tackle",
] as const;

function HeroGreeting({ text }: { text: string }) {
  const containerRef = useRef<HTMLDivElement>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);

  useLayoutEffect(() => {
    const container = containerRef.current;
    const heading = headingRef.current;
    if (!container || !heading) return;

    const fitToWidth = () => {
      heading.style.removeProperty("font-size");
      const availableWidth = container.clientWidth;
      if (availableWidth <= 0) return;

      const naturalWidth = heading.scrollWidth;
      const maximumFontSize = Number.parseFloat(window.getComputedStyle(heading).fontSize);
      if (
        naturalWidth <= availableWidth
        || !Number.isFinite(maximumFontSize)
        || maximumFontSize <= 0
      ) {
        return;
      }

      const fittedFontSize = Math.max(
        12,
        Math.floor(maximumFontSize * ((availableWidth - 2) / naturalWidth) * 100) / 100,
      );
      heading.style.fontSize = `${fittedFontSize}px`;
    };

    fitToWidth();

    let lastObservedWidth = container.clientWidth;
    const resizeObserver = typeof ResizeObserver === "undefined"
      ? null
      : new ResizeObserver(([entry]) => {
          const nextWidth = entry?.contentRect.width ?? container.clientWidth;
          if (nextWidth === lastObservedWidth) return;
          lastObservedWidth = nextWidth;
          fitToWidth();
        });
    resizeObserver?.observe(container);
    window.addEventListener("resize", fitToWidth);

    let cancelled = false;
    void document.fonts?.ready.then(() => {
      if (!cancelled) fitToWidth();
    });

    return () => {
      cancelled = true;
      resizeObserver?.disconnect();
      window.removeEventListener("resize", fitToWidth);
    };
  }, [text]);

  return (
    <div ref={containerRef} className="min-w-0 w-full max-w-[44rem]">
      <h1
        ref={headingRef}
        data-testid="hero-greeting"
        className="select-none whitespace-nowrap text-[34px] font-normal leading-[1.08] tracking-normal text-foreground sm:text-[48px] sm:leading-tight"
      >
        {text}
      </h1>
    </div>
  );
}

function randomHeroGreetingKey(): (typeof HERO_GREETING_KEYS)[number] {
  const index = Math.floor(Math.random() * HERO_GREETING_KEYS.length);
  return HERO_GREETING_KEYS[index] ?? HERO_GREETING_KEYS[0];
}

interface PendingFirstMessage {
  content: string;
  images?: SendAttachment[];
  options?: SendOptions;
}

interface InstalledSettingItemsOptions<Payload, Item> {
  getToken: () => string;
  eventName: string;
  fetchPayload: (token: string) => Promise<Payload>;
  isPayload: (value: unknown) => value is Payload;
  selectItems: (payload: Payload) => Item[];
}

function useInstalledSettingItems<Payload, Item>({
  getToken,
  eventName,
  fetchPayload,
  isPayload,
  selectItems,
}: InstalledSettingItemsOptions<Payload, Item>): Item[] {
  const [items, setItems] = useState<Item[]>([]);

  useEffect(() => {
    let cancelled = false;
    let refreshQueued = false;
    let refreshAfterFlight = false;
    let refreshing = false;
    let payloadVersion = 0;
    const refresh = async (): Promise<void> => {
      if (refreshing) return;
      refreshing = true;
      const version = payloadVersion;
      try {
        const payload = await fetchPayload(getToken());
        if (!cancelled && version === payloadVersion) {
          setItems(selectItems(payload));
        }
      } catch {
        // Keep the last successful catalog during transient refresh failures.
      } finally {
        refreshing = false;
        if (refreshAfterFlight && !cancelled) {
          refreshAfterFlight = false;
          void refresh();
        }
      }
    };
    const queueRefresh = () => {
      if (document.visibilityState === "hidden" || refreshQueued) return;
      refreshQueued = true;
      queueMicrotask(() => {
        refreshQueued = false;
        if (!cancelled) void refresh();
      });
    };
    void refresh();

    const refreshOnChanged = (event: Event) => {
      const payload = (event as CustomEvent<unknown>).detail;
      if (isPayload(payload)) {
        payloadVersion += 1;
        setItems(selectItems(payload));
        return;
      }
      if (refreshing) {
        refreshAfterFlight = true;
        return;
      }
      queueRefresh();
    };

    window.addEventListener("focus", queueRefresh);
    document.addEventListener("visibilitychange", queueRefresh);
    window.addEventListener(eventName, refreshOnChanged);
    return () => {
      cancelled = true;
      window.removeEventListener("focus", queueRefresh);
      document.removeEventListener("visibilitychange", queueRefresh);
      window.removeEventListener(eventName, refreshOnChanged);
    };
  }, [eventName, fetchPayload, getToken, isPayload, selectItems]);

  return items;
}

export function ThreadShell({
  session,
  routeSessionKey = null,
  openingConversation = false,
  sessions = [],
  title,
  onToggleSidebar,
  onCreateChat,
  onForkChat,
  onTurnEnd,
  theme = "light",
  onToggleTheme = () => {},
  hideSidebarToggleForHostChrome = false,
  hideSidebarToggle = false,
  hideThemeButton = true,
  hideHeaderTitle = false,
  hideHeaderIdentity = false,
  hidePromptRail = false,
  inlineHandle = false,
  hideHeader = false,
  headerActions,
  headerPortalTarget,
  headerActive = true,
  composerActive = true,
  composerInputAriaLabel,
  emptyComposerVariant = "hero",
  workspaceScope = null,
  workspaceDefaultScope = null,
  workspaceControls = null,
  workspaces = null,
  onRefreshWorkspaces,
  workspaceScopeDisabled = false,
  workspaceError = null,
  onDismissWorkspaceError,
  onWorkspaceScopeChange,
  onWorkspaceScopeAcknowledged,
  settingsSnapshot = null,
  onOpenModelSettings,
  skills = [],
  homeMode = false,
  homeRevision, homeModel, onRefreshHome,
  liveWorkStrip = null,
  homeWorkRail = null,
  onHomeProposals,
  emptyDraftKey = null,
  sessionQuestions = null,
  linkedAssignmentReconnect = null,
  onProjectsMutated,
  projectsStale = false,
  projectsMutationsEnabled = true,
}: ThreadShellProps) {
  const { t } = useTranslation();
  const chatId = session?.chatId ?? null;
  const claudeChat = session?.harnessBinding?.harness === "claude_sdk";
  const workspaceLocked = claudeChat && !!session?.harnessBinding?.locked_workspace;
  // A route can select a read before the sidebar supplies the chat summary.
  // Only the verified/optimistically created session can own a live composer.
  const historyKey = session?.key ?? routeSessionKey;
  const processSessionKey = chatId && historyKey?.startsWith("websocket:") ? historyKey : null;
  const activityParentKey = historyKey ?? processSessionKey;
  // Explicit device-local choice; `null` follows the available space.
  const [sessionSummaryPreference, setSessionSummaryPreference] =
    useState<SessionSummaryPreference>(readSessionSummaryPreference);
  // The card and the right panel both use the deferred delegated inventory.
  const [sessionSummaryShown, setSessionSummaryShown] = useState(false);
  const [sessionMenuOpen, setSessionMenuOpen] = useState(false);
  const [resumePreview, setResumePreview] = useState(false);
  // Every opened item (a file, a process, a summary view) is its own side-panel tab.
  const {
    tabs: openInspectorEntries,
    selected: selectedInspectorKey,
    open: openInspectorTab,
    close: closeInspectorTab,
    select: selectInspectorTab,
    replace: replaceInspectorTab,
  } = useInspectorTabs(activityParentKey);
  const activityTabOpen = openInspectorEntries.some((entry) => isActivityTabKey(entry.key));
  const openInspectorEntriesRef = useRef(openInspectorEntries);
  openInspectorEntriesRef.current = openInspectorEntries;
  const permissionOwnerChatIdRef = useRef(chatId);
  permissionOwnerChatIdRef.current = chatId;
  const currentScopeFocus = workspaceFocusIdentity(workspaceScope);
  const acknowledgedWorkspaceFocusRef = useRef<{
    chatId: string | null;
    focus: WorkspaceFocusIdentity | null;
  }>({ chatId, focus: currentScopeFocus });
  if (acknowledgedWorkspaceFocusRef.current.chatId !== chatId) {
    acknowledgedWorkspaceFocusRef.current = { chatId, focus: currentScopeFocus };
  } else if (!acknowledgedWorkspaceFocusRef.current.focus && currentScopeFocus) {
    // The selected canonical scope may load after the session shell mounts.
    acknowledgedWorkspaceFocusRef.current.focus = currentScopeFocus;
  }
  const mentionSessions = useMemo(
    () => sessions.filter((candidate) => candidate.key !== historyKey),
    [historyKey, sessions],
  );
  const {
    messages: historical,
    loading,
    error: historyError,
    historyAccessDenied,
    sessionIncarnation,
    loadingOlder,
    loadingNewer,
    loadOlder,
    loadNewer,
    hasMoreBefore,
    hasMoreAfter,
    tailActivityPending,
    userMessageOffset,
    hasPendingToolCalls,
    completedTurnIds,
    continuity: historyContinuity,
    lineage: historyLineage,
    activeTurnId: historyActiveTurnId,
    activitySnapshotAvailable: historyActivitySnapshotAvailable,
    stopTarget: historyStopTarget,
    stopTargetSnapshotAvailable: historyStopTargetSnapshotAvailable,
    runState: historyRunState,
    delegatedChildren,
    delegatedChildrenLoading,
    delegatedChildrenError,
    sessionChildInventory,
    workspaceAccessRequest,
    workspaceAccessRequestLoading,
    workspaceAccessRequestError,
    workspacePermissions,
    workspacePermissionsLoading,
    workspacePermissionsError,
    workspaceScope: liveWorkspaceScope,
    nextWorkspaceScope: liveNextWorkspaceScope,
    nextModelPreset: liveNextModelPreset,
    nextReasoningEffort: liveNextReasoningEffort,
    nextTurnRevision: liveNextTurnRevision,
    markWorkspaceAccessRequestStale,
    updateWorkspaceAccessRequest,
    refreshWorkspaceAccessRequest,
    markWorkspacePermissionsStale,
    updateWorkspacePermissions,
    refreshWorkspacePermissions,
    separateControls,
    refreshLiveControls,
    refresh: refreshHistory,
    version: historyVersion,
    forkBoundaryMessageCount,
    turnIndex: sessionTurns,
    promptIndex: sessionPrompts,
    totalTurnCount: sessionTurnTotal,
    totalPromptCount: sessionPromptTotal,
    promptIndexHasMoreBefore,
    loadingPromptIndex,
    loadTurnIndex,
    loadMorePromptIndex,
    revealPrompt,
    pendingReveal,
    clearPendingReveal,
    goToLatest,
    loadTurnAt,
  } = useSessionHistory(historyKey, (sessionSummaryShown || activityTabOpen) && composerActive);
  const viewingHistoricalWindow = historyKey !== null && hasMoreAfter;
  const effectivePromptTotal = Math.max(sessionPromptTotal, sessionTurnTotal);
  const refreshStopState = separateControls ? refreshLiveControls : refreshHistory;
  const nextTurnTrackerRef = useRef(new NextTurnSettingsTracker());
  const [nextTurnScopeOverride, setNextTurnScopeOverride] =
    useState<WorkspaceScopePayload | null>(null);
  const [nextTurnSettingsError, setNextTurnSettingsError] = useState<string | null>(null);
  const [nextTurnPendingKinds, setNextTurnPendingKinds] =
    useState<ReadonlySet<NextTurnSettingKind>>(() => new Set());
  const nextTurnChatIdRef = useRef<string | null>(chatId);
  const nextTurnSettings = nextTurnTrackerRef.current;
  const workspaceNextTurnPending = nextTurnPendingKinds.has("workspace");
  // Prefer the latest local/acknowledged override over the HTTP history snapshot
  // so repeated next-turn folder changes during a running turn react immediately.
  const nextWorkspaceScope = nextTurnScopeOverride ?? liveNextWorkspaceScope;
  const trackNextTurnSetting = useCallback((
    ownerChatId: string,
    kind: NextTurnSettingKind,
    operation: Promise<unknown>,
  ): number => {
    const seq = nextTurnSettings.begin(ownerChatId, kind, operation);
    if (nextTurnChatIdRef.current === ownerChatId) {
      setNextTurnPendingKinds(nextTurnSettings.pendingKinds(ownerChatId));
    }
    const settle = () => {
      if (nextTurnChatIdRef.current !== ownerChatId) return;
      setNextTurnPendingKinds(nextTurnSettings.pendingKinds(ownerChatId));
    };
    void operation.then(settle, settle);
    return seq;
  }, [nextTurnSettings]);
  useEffect(() => {
    if (nextTurnChatIdRef.current === chatId) return;
    nextTurnChatIdRef.current = chatId;
    setNextTurnScopeOverride(null);
    setNextTurnSettingsError(null);
    setNextTurnPendingKinds(chatId ? nextTurnSettings.pendingKinds(chatId) : new Set());
  }, [chatId, nextTurnSettings]);
  useEffect(() => {
    if (!chatId) return;
    nextTurnSettings.bindIncarnation(chatId, sessionIncarnation);
    setNextTurnPendingKinds(nextTurnSettings.pendingKinds(chatId));
  }, [chatId, nextTurnSettings, sessionIncarnation]);
  useEffect(() => {
    if (!liveNextWorkspaceScope) return;
    setNextTurnScopeOverride((current) => (
      current && current.project_path === liveNextWorkspaceScope.project_path
        && current.access_mode === liveNextWorkspaceScope.access_mode
        ? null
        : current
    ));
  }, [liveNextWorkspaceScope]);
  const lastSyncedLiveScopeRef = useRef<{ chatId: string; scope: WorkspaceScopePayload } | null>(null);
  useEffect(() => {
    if (!liveWorkspaceScope || !chatId || !onWorkspaceScopeAcknowledged) return;
    if (
      lastSyncedLiveScopeRef.current?.chatId === chatId
      && lastSyncedLiveScopeRef.current.scope === liveWorkspaceScope
    ) {
      return;
    }
    lastSyncedLiveScopeRef.current = { chatId, scope: liveWorkspaceScope };
    if (
      !workspaceScope
      || workspaceScope.project_path !== liveWorkspaceScope.project_path
      || workspaceScope.access_mode !== liveWorkspaceScope.access_mode
    ) {
      onWorkspaceScopeAcknowledged(liveWorkspaceScope);
    }
  }, [chatId, liveWorkspaceScope, onWorkspaceScopeAcknowledged, workspaceScope]);
  const [appliedHistoryVersion, setAppliedHistoryVersion] = useState(0);
  const pendingRecoveryInvalidationRef = useRef<PendingRecoveryInvalidation | null>(null);
  const pendingRecoveryResolveRef = useRef<PendingRecoveryResolve | null>(null);
  const recoveryRefreshGenerationRef = useRef(0);
  useEffect(() => {
    pendingRecoveryInvalidationRef.current = null;
    pendingRecoveryResolveRef.current = null;
  }, [chatId]);
  const pendingRecoveryInvalidationSettled = useCallback((request: typeof workspaceAccessRequest) => {
    const pending = pendingRecoveryInvalidationRef.current;
    if (!pending) return true;
    if (pending.chatId !== chatId) {
      pendingRecoveryInvalidationRef.current = null;
      return true;
    }
    if (!request) {
      pendingRecoveryInvalidationRef.current = null;
      return true;
    }
    if (
      pending.kind === "replacement"
      && request.chat_id === chatId
      && request.access_request_id !== pending.requestId
    ) {
      pendingRecoveryInvalidationRef.current = null;
      return true;
    }
    if (
      pending.kind === "input"
      && request.task.turn_id === pending.turnId
    ) {
      pendingRecoveryInvalidationRef.current = null;
      return true;
    }
    if (
      request.access_request_id === pending.requestId
      && request.revision > pending.revision
      && request.status !== "pending"
      && request.status !== "ready"
    ) {
      pendingRecoveryInvalidationRef.current = null;
      return true;
    }
    return false;
  }, [chatId]);
  const startRecoveryResolve = useCallback((intent: FolderAccessResolveIntent) => {
    if (
      intent.chatId !== chatId
      || !workspaceAccessRequest
      || workspaceAccessRequest.chat_id !== chatId
      || workspaceAccessRequest.access_request_id !== intent.accessRequestId
      || workspaceAccessRequest.revision !== intent.expectedRevision
      || workspaceAccessRequest.task.turn_id !== intent.taskTurnId
      || (workspaceAccessRequest.status !== "pending" && workspaceAccessRequest.status !== "ready")
      || (intent.duration === "once" && (
        !workspacePermissions
        || workspacePermissions.runtime_id !== intent.expectedRuntimeId
        || workspacePermissions.revision !== intent.expectedPermissionRevision
        || workspacePermissions.mode !== "restricted"
        || workspacePermissions.state !== "active"
      ))
      || pendingRecoveryInvalidationRef.current !== null
    ) {
      pendingRecoveryResolveRef.current = null;
      return;
    }
    const focusRecord = acknowledgedWorkspaceFocusRef.current;
    const baselineFocus = focusRecord.chatId === chatId ? focusRecord.focus : null;
    pendingRecoveryResolveRef.current = { intent, result: null, unconfirmedOnceProjection: null, baselineFocus };
  }, [chatId, workspaceAccessRequest, workspacePermissions]);
  const settleRecoveryResolve = useCallback((
    intent: FolderAccessResolveIntent,
    result: CorrelatedFolderAccessResult | null,
  ): boolean => {
    const pending = pendingRecoveryResolveRef.current;
    if (!pending || !sameFolderResolveIntent(pending.intent, intent)) return false;
    if (!result) {
      pendingRecoveryResolveRef.current = null;
      return false;
    }
    if (
      intent.chatId !== chatId
      || pendingRecoveryInvalidationRef.current !== null
      || !pending.baselineFocus
      || !folderResolveResultMatches(intent, result, pending.baselineFocus.access_mode)
    ) return false;
    const alreadyAcknowledged = pending.result;
    if (pending.unconfirmedOnceProjection
      && !sameFolderResolveAcknowledgement(pending.unconfirmedOnceProjection, result)) {
      pendingRecoveryResolveRef.current = null;
      return false;
    }
    if (
      alreadyAcknowledged
      && !sameFolderResolveAcknowledgement(alreadyAcknowledged, result)
    ) return false;
    if (
      !alreadyAcknowledged
      && !sameWorkspaceFocus(
        acknowledgedWorkspaceFocusRef.current.chatId === chatId
          ? acknowledgedWorkspaceFocusRef.current.focus
          : null,
        pending.baselineFocus,
      )
    ) return false;
    pending.result = result;
    pending.unconfirmedOnceProjection = null;
    acknowledgedWorkspaceFocusRef.current = {
      chatId,
      focus: workspaceFocusIdentity(result.workspace_scope),
    };
    return true;
  }, [chatId]);
  const refreshRecoveryProjection = useCallback(async () => {
    const generation = ++recoveryRefreshGenerationRef.current;
    try {
      const refreshed = await refreshWorkspaceAccessRequest();
      if (generation !== recoveryRefreshGenerationRef.current) return;
      if (!pendingRecoveryInvalidationSettled(refreshed)) {
        markWorkspaceAccessRequestStale();
      }
    } catch {
      // A failed repair read keeps the old card visible with actions disabled.
    }
  }, [markWorkspaceAccessRequestStale, pendingRecoveryInvalidationSettled, refreshWorkspaceAccessRequest]);
  const { client, getToken, ingressLimits, modelName, token, board } = useClient();
  const [reconnectingLink, setReconnectingLink] = useState(false);
  const [reconnectLinkError, setReconnectLinkError] = useState<string | null>(null);
  const reconnectOpRef = useRef<{ signature: string; operationId: string } | null>(null);

  useEffect(() => {
    setReconnectingLink(false);
    setReconnectLinkError(null);
    reconnectOpRef.current = null;
  }, [
    linkedAssignmentReconnect?.assignmentId,
    linkedAssignmentReconnect?.assignmentRevision,
    linkedAssignmentReconnect?.newOrigin.generation,
    linkedAssignmentReconnect?.newOrigin.incarnation,
  ]);

  const handleReconnectLinkedChat = useCallback(async () => {
    if (!linkedAssignmentReconnect || projectsStale || !projectsMutationsEnabled) return;
    const payload = {
      project_id: linkedAssignmentReconnect.projectId,
      assignment_id: linkedAssignmentReconnect.assignmentId,
      expected_revision: linkedAssignmentReconnect.assignmentRevision,
      new_origin: linkedAssignmentReconnect.newOrigin,
    };
    const signature = JSON.stringify(payload);
    const operationId = reconnectOpRef.current?.signature === signature
      ? reconnectOpRef.current.operationId
      : createProjectOperationId("op_reconn");
    reconnectOpRef.current = { signature, operationId };
    setReconnectingLink(true);
    setReconnectLinkError(null);
    try {
      await reconnectProjectAssignment(client, {
        operation_id: operationId,
        ...payload,
      });
      onProjectsMutated?.();
    } catch (err) {
      const parsed = parseProjectMutationError(err);
      setReconnectLinkError(
        parsed?.detail
          ?? (err instanceof Error ? err.message : t("projects.assignments.reconnectFailed", {
            defaultValue: "Could not reconnect chat.",
          })),
      );
    } finally {
      setReconnectingLink(false);
    }
  }, [client, linkedAssignmentReconnect, onProjectsMutated, projectsMutationsEnabled, projectsStale, t]);
  const [claudeAvailable, setClaudeAvailable] = useState(false);
  const [draftHarness, setDraftHarness] = useState<ChatHarness>("native");
  const [externalApprovals, setExternalApprovals] = useState<Record<string, LiveExternalApproval & { childId?: string }>>({});
  const activeHarness = claudeAvailable ? draftHarness : "native";

  useEffect(() => client.onHarnessAvailability?.(setClaudeAvailable), [client]);
  const pickWorkspaceFolder = useCallback(async (): Promise<string | null> => {
    const response = await client.requestMutation<{ path: unknown }>(
      "workspace.pick_folder",
      {},
      300_000,
    );
    return typeof response.path === "string" ? response.path : null;
  }, [client]);
  const [fallbackModelName, setFallbackModelName] = useState<string | null>(null);
  const [booting, setBooting] = useState(false);
  const [slashCommands, setSlashCommands] = useState<SlashCommand[]>([]);
  const cliApps = useInstalledSettingItems({
    getToken,
    eventName: CLI_APPS_CHANGED_EVENT,
    fetchPayload: fetchInstalledCliApps,
    isPayload: isCliAppsPayload,
    selectItems: installedCliAppsFromPayload,
  });
  const mcpPresets = useInstalledSettingItems({
    getToken,
    eventName: MCP_PRESETS_CHANGED_EVENT,
    fetchPayload: fetchMcpPresets,
    isPayload: isMcpPresetsPayload,
    selectItems: installedMcpPresetsFromPayload,
  });
  const settings = settingsSnapshot;
  const [heroGreetingKey, setHeroGreetingKey] = useState(randomHeroGreetingKey);
  const [submittedViewportTurnId, setSubmittedViewportTurnId] = useState<string | null>(null);
  const [childHistoryInspection, setChildHistoryInspection] =
    useState<ChildHistoryInspection | null>(null);
  const [childHistoryError, setChildHistoryError] = useState<string | null>(null);
  const [childApprovalPrompts, setChildApprovalPrompts] = useState<ChildApprovalPrompt[]>([]);
  const [pendingChildApprovalIds, setPendingChildApprovalIds] = useState<Set<string>>(
    () => new Set(),
  );
  const pendingChildApprovalTurnsRef = useRef<Map<string, PendingChildApprovalDecision>>(
    new Map(),
  );
  const previousInspectionActiveRef = useRef(false);
  const previousChildHistoryModalRef = useRef(false);
  const inspectionReturnRef = useRef<{
    parentKey: string;
    viewportState: ThreadViewportState | null;
    trigger: HTMLButtonElement | null;
    wasModal: boolean;
  } | null>(null);
  const [shellWidth, setShellWidth] = useState(0);
  const [chatPaneWidth, setChatPaneWidth] = useState(0);
  const sessionInfoTriggerRef = useRef<HTMLButtonElement>(null);
  // Each open file reloads independently when the agent edits it.
  const [filePreviewRefreshKeys, setFilePreviewRefreshKeys] = useState<Record<string, number>>({});
  const [inspectorCollapsed, setInspectorCollapsed] = useState(false);
  const filePreviewEditKeysRef = useRef<Map<string, Set<string>>>(new Map());
  // Token renewal keeps the same client and draft owner.
  const [draftOwner, setDraftOwner] = useState(() => ({
    client,
    namespace: draftNamespaceFor(token),
  }));
  let draftNamespace = draftOwner.namespace;
  if (draftOwner.client !== client) {
    draftNamespace = draftNamespaceFor(token);
    setDraftOwner({ client, namespace: draftNamespace });
  }
  const [quotedContext, setQuotedContext] = useState<string | null>(null);
  const [referencedArtifacts, setReferencedArtifacts] = useState<SessionArtifact[]>([]);
  const [composerFocusSignal, setComposerFocusSignal] = useState(0);
  const shellRef = useRef<HTMLElement | null>(null);
  const chatPaneRef = useRef<HTMLDivElement | null>(null);
  const composerSurfaceRef = useRef<HTMLDivElement | null>(null);
  const pendingFirstRef = useRef<PendingFirstMessage | null>(null);
  const [pendingFirstTargetChatId, setPendingFirstTargetChatId] = useState<string | null>(null);
  const [pendingFullDraft, setPendingFullDraft] = useState<{
    chatId: string;
    text: string;
  } | null>(null);
  // Sandbox/Full chosen on the new-chat screen. It is only a draft setting:
  // the chat is created, and Full applied to it, when the first message is sent.
  const [draftAccessMode, setDraftAccessMode] = useState<WorkspaceAccessMode>("restricted");
  const [fullSetupError, setFullSetupError] = useState<string | null>(null);
  // Home starts in Sandbox: a choice made on another new-chat screen, or for an
  // earlier Home conversation, never carries into it (or out of it).
  const homeDraft = useRef<HomeDraft | null>(null);
  const [clearRequest, setClearRequest] = useState<HomeClearRequest | null>(null);
  const draftAccessOwner = homeMode ? `home:${historyKey ?? ""}` : "chat";
  const [draftAccessModeOwner, setDraftAccessModeOwner] = useState(draftAccessOwner);
  if (draftAccessModeOwner !== draftAccessOwner) {
    setDraftAccessModeOwner(draftAccessOwner);
    setDraftAccessMode("restricted");
    setFullSetupError(null);
  }
  const viewportRef = useRef<ThreadViewportHandle | null>(null);

  useLayoutEffect(() => {
    const shell = shellRef.current;
    const chatPane = chatPaneRef.current;
    if (!shell) return;
    const measure = () => {
      setShellWidth(shell.clientWidth);
      setChatPaneWidth(chatPane ? chatPane.clientWidth : 0);
    };
    measure();
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", measure);
      return () => window.removeEventListener("resize", measure);
    }
    const observer = new ResizeObserver(measure);
    observer.observe(shell);
    if (chatPane) observer.observe(chatPane);
    return () => observer.disconnect();
  }, []);
  const activeViewportTurnByChatIdRef = useRef<Map<string, string>>(new Map());
  const messageCacheRef = useRef<Map<string, UIMessage[]>>(new Map());
  /** Last chatId we associated with the in-memory thread (for cache-on-switch). */
  const prevChatIdForCacheRef = useRef<string | null>(null);
  /** Skip one message-cache write right after chatId changes (messages may not match yet). */
  const skipLayoutCacheRef = useRef(false);
  const pendingCanonicalHydrateRef = useRef<Map<string, PendingCanonicalHydrate>>(new Map());
  const pendingCanonicalCommitRef = useRef<Map<string, PendingCanonicalCommit>>(new Map());
  const pendingHistoryLineageCommitRef = useRef<Map<string, PendingHistoryLineageCommit>>(
    new Map(),
  );
  const committedHistoryLineageRef = useRef<Map<string, number>>(new Map());
  const sessionKeyByChatIdRef = useRef<Map<string, string>>(new Map());
  const currentUiMessagesRef = useRef<UIMessage[] | null>(null);
  const uiRevisionRef = useRef(0);

  const clearPendingChildApproval = useCallback((approvalId: string): void => {
    pendingChildApprovalTurnsRef.current.delete(approvalId);
    setPendingChildApprovalIds((current) => {
      if (!current.has(approvalId)) return current;
      const next = new Set(current);
      next.delete(approvalId);
      return next;
    });
  }, []);
  const rejectChildApprovalPresentation = useCallback((
    requestKey: string,
    detail: string,
  ): void => {
    setChildApprovalPrompts((current) => current.map((prompt) => (
      prompt.requestKey === requestKey
        ? { ...prompt, status: "unavailable", approvalId: null, summary: detail }
        : prompt
    )));
  }, []);

  const initial = useMemo(() => {
    if (!chatId) return historical;
    return messageCacheRef.current.get(chatId) ?? historical;
  }, [chatId, historical]);
  const handleTurnEnd = useCallback(() => {
    if (chatId) activeViewportTurnByChatIdRef.current.delete(chatId);
    if (workspaceAccessRequest || pendingRecoveryInvalidationRef.current) {
      void refreshRecoveryProjection();
    }
    setSubmittedViewportTurnId(null);
    setFallbackModelName(null);
    onTurnEnd?.();
  }, [
    chatId,
    onTurnEnd,
    pendingRecoveryInvalidationRef,
    refreshRecoveryProjection,
    workspaceAccessRequest,
  ]);
  const {
    messages,
    messagesReady,
    isStreaming,
    queueCompletionTurnId,
    hasOwnedWork,
    stopCanBeSent,
    stopPending,
    stopNotice,
    stopFeedback,
    dismissStopNotice,
    stopTarget,
    runState,
    connectionOpen,
    sessionProcesses,
    hasUnknownMessageSend,
    runStartedAt,
    retryStatus,
    goalState,
    recoveryState,
    continueRecovery,
    dismissRecovery,
    send,
    joinQueuedAttempt,
    consumeQueuedAttempt,
    transcribeAudio,
    stop,
    reconcileTurnComplete,
    setMessages,
    streamError,
    dismissStreamError,
  } = useKohakuStream(
    chatId,
    initial,
    hasPendingToolCalls,
    handleTurnEnd,
    historyKey,
    historyStopTarget,
    refreshStopState,
    historyStopTargetSnapshotAvailable,
    separateControls,
    historyRunState,
    historyAccessDenied ? null : processSessionKey,
  );
  const processControls = processSessionKey && !historyAccessDenied ? {
    ...sessionProcesses,
    canStop: connectionOpen && (!isMobileRuntimeActive() || mobileOwnerCapability()),
  } : undefined;

  useEffect(() => {
    setExternalApprovals({});
    if (!chatId) return;
    return client.onChat(chatId, (event) => {
      if (event.event === "attached") {
        setExternalApprovals({});
      } else if (event.event === "turn_end") {
        setExternalApprovals((current) => {
          const entries = Object.entries(current);
          const children = entries.filter(([, approval]) => approval.childId);
          return children.length === entries.length ? current : Object.fromEntries(children);
        });
      } else if (event.event === "external_approval") {
        setExternalApprovals((current) => {
          const next = { ...current };
          if (event.approval) next[event.approval_id] = { ...event.approval, childId: event.child_id };
          else delete next[event.approval_id];
          return next;
        });
      }
    });
  }, [chatId, client]);

  const admissionRejectedTurn = useMemo(() => {
    if (streamError?.kind !== "turn_rejected" || streamError.detail !== "not_admitted") {
      return null;
    }
    if (!streamError.reason) return null;
    return { turnId: streamError.turnId, reason: streamError.reason };
  }, [streamError]);

  useLayoutEffect(() => {
    if (currentUiMessagesRef.current === messages) return;
    currentUiMessagesRef.current = messages;
    uiRevisionRef.current += 1;
    if (!chatId) return;
    const lineageCommit = pendingHistoryLineageCommitRef.current.get(chatId);
    if (!lineageCommit) return;
    pendingHistoryLineageCommitRef.current.delete(chatId);
    if (lineageCommit.messages === messages) {
      committedHistoryLineageRef.current.set(chatId, lineageCommit.lineage);
    }
  }, [chatId, messages]);

  useEffect(() => {
    // Revoked read access invalidates device-local drafts for this session.
    if (historyAccessDenied && historyKey) {
      clearComposerDraftsForSession(draftNamespace, historyKey);
      for (const { key } of openInspectorEntriesRef.current) {
        if (isActivityTabKey(key)) closeInspectorTab(key);
      }
    }
  }, [closeInspectorTab, draftNamespace, historyAccessDenied, historyKey]);

  useEffect(() => {
    if (chatId && historyKey) sessionKeyByChatIdRef.current.set(chatId, historyKey);
  }, [chatId, historyKey]);

  useEffect(() => {
    // The side-panel tabs reset with their owner key.
    // The composer owns quote save/restore per chat; it resets or restores it.
    setSubmittedViewportTurnId(null);
  }, [historyKey]);

  const handleQuoteSelection = useCallback((text: string) => {
    setQuotedContext(text);
    setComposerFocusSignal((value) => value + 1);
  }, []);

  const handleReferenceArtifact = useCallback((artifact: SessionArtifact) => {
    setReferencedArtifacts((current) => (
      current.some((item) => item.id === artifact.id) ? current : [...current, artifact]
    ));
    setComposerFocusSignal((value) => value + 1);
  }, []);

  const handleRemoveReferencedArtifact = useCallback((artifactId: string) => {
    setReferencedArtifacts((current) => current.filter((item) => item.id !== artifactId));
  }, []);

  const handleClearReferencedArtifacts = useCallback(() => {
    setReferencedArtifacts([]);
  }, []);

  useEffect(() => {
    setReferencedArtifacts([]);
  }, [historyKey]);

  const subscribeDelegatedChildOutput = useCallback(
    (childSessionKey: string, handler: (frame: DelegatedChildStreamFrame) => void) =>
      client.onDelegatedChildStream(childSessionKey, handler),
    [client],
  );

  const displayMessages = useMemo(() => projectWebuiThreadMessages(messages), [messages]);
  const transcriptUserTurnIds = useMemo(() => {
    const turnIds = new Set<string>();
    if (messagesReady) {
      for (const message of displayMessages) {
        if (message.role === "user" && message.turnId) turnIds.add(message.turnId);
      }
    }
    return turnIds;
  }, [displayMessages, messagesReady]);
  const currentDelegatedChildren = useMemo(
    () => delegatedChildRows(displayMessages),
    [displayMessages],
  );
  const currentDelegatedChildReferences = useMemo(
    () => delegatedChildReferences(displayMessages),
    [displayMessages],
  );
  const childHistoryReferences = useMemo(() => {
    if (sessionChildInventory.length === 0) return currentDelegatedChildReferences;
    // Supplemental inventory is for read-only inspection. The rendered/live
    // projection still owns rows, status, approvals, and other controls.
    const displayedIds = new Set(currentDelegatedChildReferences.map((child) => child.child_id));
    return [
      ...currentDelegatedChildReferences,
      ...sessionChildInventory.filter((child) => (
        child.root_key === historyKey && !displayedIds.has(child.child_id)
      )),
    ];
  }, [currentDelegatedChildReferences, historyKey, sessionChildInventory]);
  const childHistoryCanonicalRows = useMemo(() => (
    childHistoryReferences.filter(
      (child): child is DelegatedChildPayload => child.history_kind !== "summary",
    )
  ), [childHistoryReferences]);
  const childApprovalCandidates = useMemo(() => {
    if (!historyKey) return [];
    const expectedRoot = stopTarget?.source ?? historyStopTarget?.source ?? null;
    if (!expectedRoot) return [];
    return currentDelegatedChildren.filter((child) => (
      child.state === "waiting_approval"
      && typeof child.pending_approval_id === "string"
      && child.pending_approval_id.length > 0
      && typeof child.blocked_run_id === "string"
      && child.blocked_run_id.length > 0
      && child.blocked_run_id === child.child_run_id
      && delegatedChildHasValidAncestry(
        child,
        currentDelegatedChildren,
        historyKey,
        expectedRoot,
      )
    ));
  }, [
    currentDelegatedChildren,
    historyKey,
    historyStopTarget?.source,
    stopTarget?.source,
  ]);
  const childApprovalCandidateSignature = JSON.stringify(
    childApprovalCandidates.map(childApprovalCandidateKey),
  );
  const childApprovalCandidatesRef = useRef(childApprovalCandidates);
  childApprovalCandidatesRef.current = childApprovalCandidates;
  useEffect(() => {
    const candidates = childApprovalCandidatesRef.current;
    for (const [approvalId, pending] of pendingChildApprovalTurnsRef.current) {
      const stillCurrent = candidates.some((child) => (
        child.pending_approval_id === approvalId
        && childApprovalCandidateKey(child) === pending.requestKey
      ));
      if (!stillCurrent) clearPendingChildApproval(approvalId);
    }
    setChildApprovalPrompts(candidates.map((child) => ({
      child,
      requestKey: childApprovalCandidateKey(child),
      status: "loading",
      approvalId: null,
      summary: "",
    })));
    if (candidates.length === 0 || !historyKey) return;

    const controller = new AbortController();
    let active = true;
    for (const child of candidates) {
      const requestKey = childApprovalCandidateKey(child);
      void findDelegatedChildApprovalPrompt(
        token,
        child,
        historyKey,
        controller.signal,
      ).then((prompt) => {
        if (!active || controller.signal.aborted) return;
        setChildApprovalPrompts((current) => current.map((entry) => (
          entry.requestKey !== requestKey
            ? entry
            : prompt
              ? {
                  ...entry,
                  status: "ready",
                  approvalId: prompt.approvalId,
                  summary: prompt.summary,
                  saveExclusionCommand: prompt.save_exclusion_command,
                }
              : {
                  ...entry,
                  status: "unavailable",
                  summary: "Approval details could not be verified. Refresh the parent chat before deciding.",
                }
        )));
      }).catch(() => {
        if (!active || controller.signal.aborted) return;
        setChildApprovalPrompts((current) => current.map((entry) => (
          entry.requestKey === requestKey
            ? {
                ...entry,
                status: "unavailable",
                summary: "Approval details could not be verified. Refresh the parent chat before deciding.",
              }
            : entry
        )));
      });
    }
    return () => {
      active = false;
      controller.abort();
    };
  }, [
    childApprovalCandidateSignature,
    clearPendingChildApproval,
    historyVersion,
    historyKey,
    token,
  ]);
  // The meter follows the latest qualified completion observation, not the
  // history window being viewed. While an older page is shown the window cannot
  // see the tail, so keep the last tail-derived value (null if none yet).
  const retainedContextUsageRef = useRef<{
    key: string | null;
    usage: ComposerContextUsage | null;
  }>({ key: null, usage: null });
  const composerContextUsage = useMemo(() => {
    const resolved = resolveRetainedContextUsage(retainedContextUsageRef.current, {
      key: historyKey,
      viewingHistoricalWindow,
      computeFresh: () => latestComposerContextUsage(displayMessages),
    });
    retainedContextUsageRef.current = resolved.retained;
    return resolved.usage;
  }, [displayMessages, historyKey, viewingHistoricalWindow]);
  const composerRoundUsage = useMemo(
    () => recentComposerRoundUsage(displayMessages),
    [displayMessages],
  );
  const currentGoalState = messagesReady ? goalState : undefined;
  // Decision states freeze the interrupted turn and hand the next action to
  // the recovery notice. ``resuming`` remains active; ``recovered`` is only
  // historical metadata and must not suppress a later normal turn.
  const recoveryNeedsDecision = recoveryState?.status === "awaiting_user"
    || recoveryState?.status === "failed";
  const currentRunStartedAt = messagesReady && !recoveryNeedsDecision ? runStartedAt : null;
  const turnActive = messagesReady
    && !recoveryNeedsDecision
    && (isStreaming || currentRunStartedAt !== null);
  // Bumps when a turn finishes so the git-backed Changes scopes and the summary row
  // re-read the workspace the agent just edited.
  const [turnEndRevision, setTurnEndRevision] = useState(0);
  const turnWasActive = useRef(false);
  useEffect(() => {
    if (turnWasActive.current && !turnActive) setTurnEndRevision((revision) => revision + 1);
    turnWasActive.current = turnActive;
  }, [turnActive]);
  useEffect(() => {
    if (!chatId || typeof client.onNextTurnSettings !== "function") return;
    return client.onNextTurnSettings(() => {
      if (nextTurnChatIdRef.current !== chatId) return;
      const latest = client.getNextTurnSettings?.(chatId)?.workspaceScope;
      if (latest) setNextTurnScopeOverride(latest);
    });
  }, [chatId, client]);
  useEffect(() => {
    if (turnActive) return;
    // A confirmed scope equal to the pending choice means admission consumed
    // it; the picker now shows the active folder, not a pending one.
    setNextTurnScopeOverride((current) => (
      current && workspaceScope
        && current.project_path === workspaceScope.project_path
        && current.access_mode === workspaceScope.access_mode
        ? null
        : current
    ));
  }, [turnActive, workspaceScope]);
  const activeChildHistoryInspection = childHistoryInspection?.parentKey === historyKey
    ? childHistoryInspection
    : null;
  // The agent's browser: native view on Desktop with bridge, stream-only elsewhere.
  const { gatewayAvailable: browserGatewayAvailable, views: browserViews } = useBrowserViews();
  const desktopBrowserAvailable = useDesktopBrowserAvailable(browserGatewayAvailable);
  const browserAvailable = isLocalDesktopShell() ? desktopBrowserAvailable : browserGatewayAvailable;
  const browserView = browserAvailable && historyKey
    ? browserViews.find((candidate) => candidate.session_key === historyKey) ?? null
    : null;
  const [minimizedBrowserViews, setMinimizedBrowserViews] = useState<Set<string>>(() => new Set());
  useEffect(() => {
    setMinimizedBrowserViews((prev) => {
      if (prev.size === 0) return prev;
      const liveIds = new Set(browserViews.map((candidate) => candidate.view_id));
      let changed = false;
      const next = new Set<string>();
      for (const id of prev) {
        if (liveIds.has(id)) next.add(id);
        else changed = true;
      }
      return changed ? next : prev;
    });
  }, [browserViews]);
  const availableInspectorEntries = openInspectorEntries.filter(({ key }) => {
    if (key === "browser") return browserView !== null;
    if (key === "subagent") return activeChildHistoryInspection !== null;
    if (key.startsWith("file:")) return Boolean(historyKey);
    return !historyAccessDenied;
  });
  const inspectorTab: InspectorTabKey | null =
    availableInspectorEntries.find(({ key }) => key === selectedInspectorKey)?.key
    ?? availableInspectorEntries[0]?.key
    ?? null;
  const sessionDrawer = Boolean(
    historyKey && (isMobileShell() || (shellWidth > 0 && shellWidth < 640)),
  );
  const processSheet = (inspectorTab === "processes" || inspectorTab?.startsWith("process:") === true)
    && isMobileShell();
  const inspectorDocked = !sessionDrawer && !processSheet && shellWidth >= MIN_INSPECTOR_DOCK_WIDTH;
  const standaloneModal = !inspectorDocked && !sessionDrawer;
  const inspectorVisible = !inspectorCollapsed && (inspectorDocked || composerActive);
  const inspectorOpen = inspectorVisible && inspectorTab !== null;
  // A new page uses Live View unless the user already has a docked panel open.
  const browserSeenRef = useRef<{ key: string | null; ids: Set<string> | null }>({ key: null, ids: null });
  const browserViewId = browserView?.view_id ?? null;
  const [interactiveView, setInteractiveView] = useState<string | null>(null);
  useEffect(() => {
    const seen = browserSeenRef.current;
    if (seen.key !== historyKey) {
      browserSeenRef.current = { key: historyKey, ids: null };
    }
    if (!browserAvailable) return;
    const known = browserSeenRef.current.ids;
    if (known === null) {
      // The first report for this chat only records what already exists.
      browserSeenRef.current.ids = new Set(browserViewId ? [browserViewId] : []);
      return;
    }
    if (browserViewId && !known.has(browserViewId)) {
      known.add(browserViewId);
      if (!inspectorDocked || !inspectorOpen) return;
      openInspectorTab("browser");
    }
  }, [browserAvailable, browserViewId, historyKey, inspectorDocked, inspectorOpen, openInspectorTab]);
  const inspectorModal = inspectorVisible && inspectorTab !== null && !inspectorDocked;
  const childHistoryModal = inspectorModal && inspectorTab === "subagent";
  const delegatedStatusAvailable = connectionOpen && !delegatedChildrenLoading && !delegatedChildrenError;
  const inspectedCurrentChild = activeChildHistoryInspection
    ? childHistoryReferences.find((child) => (
        child.child_id === activeChildHistoryInspection.child.child_id
      )) ?? null
    : null;
  const inspectedExpectedRoot = stopTarget?.source
    ?? historyStopTarget?.source
    ?? activeChildHistoryInspection?.expectedRoot
    ?? null;
  const childHistoryProvenanceComplete = Boolean(activeChildHistoryInspection
    && inspectedCurrentChild
    && !delegatedChildrenLoading
    && !delegatedChildrenError
    && (activeChildHistoryInspection.child.history_kind === "summary"
      ? inspectedCurrentChild.history_kind === "summary"
        && sameDelegatedChildSummary(
          activeChildHistoryInspection.child,
          inspectedCurrentChild,
        )
        && delegatedChildSummaryIsAuthorized(
          inspectedCurrentChild,
          historyKey ?? "",
        )
      : inspectedCurrentChild.history_kind !== "summary"
        && sameDelegatedChildProvenance(
          activeChildHistoryInspection.child,
          inspectedCurrentChild,
        )
        && delegatedChildHasValidAncestry(
          activeChildHistoryInspection.child,
          childHistoryCanonicalRows,
          historyKey ?? "",
          inspectedExpectedRoot,
        )));
  const handleOpenChildHistory = useCallback((
    childValue: DelegatedChildReference,
    trigger: HTMLButtonElement,
  ) => {
    if (!historyKey) {
      setChildHistoryError("Delegated history is only available inside its original parent chat.");
      return;
    }
    const isSummary = childValue.history_kind === "summary";
    const child = isSummary
      ? parseDelegatedChildSummaryPayload(childValue)
      : parseDelegatedChildPayload(childValue);
    const current = child
      ? childHistoryReferences.find((row) => row.child_id === child.child_id)
      : undefined;
    const expectedRoot = isSummary
      ? null
      : stopTarget?.source ?? historyStopTarget?.source ?? null;
    const candidate = isSummary
      ? current?.history_kind === "summary"
        ? parseDelegatedChildSummaryPayload(current)
        : null
      : current?.history_kind !== "summary"
        ? parseDelegatedChildPayload(current)
        : null;
    const authorized = isSummary
      ? child?.history_kind === "summary"
        && candidate?.history_kind === "summary"
        && sameDelegatedChildSummary(child, candidate)
        && delegatedChildSummaryIsAuthorized(candidate, historyKey)
      : child?.history_kind !== "summary"
        && candidate?.history_kind !== "summary"
        && !!child
        && !!candidate
        && sameDelegatedChildProvenance(child, candidate)
        && delegatedChildHasValidAncestry(
          candidate,
          childHistoryCanonicalRows,
          historyKey,
          expectedRoot,
        );
    if (!authorized || !child || !candidate || delegatedChildrenLoading || delegatedChildrenError) {
      setChildHistoryError("This delegated history cannot be verified from complete current parent records. Refresh the parent chat and try again.");
      return;
    }
    const viewportState = viewportRef.current?.captureViewState() ?? null;
    inspectionReturnRef.current = { parentKey: historyKey, viewportState, trigger, wasModal: !inspectorDocked };
    openInspectorTab("subagent");
    setInspectorCollapsed(false);
    setChildHistoryError(null);
    setChildHistoryInspection({
      parentKey: historyKey,
      child: candidate,
      expectedRoot,
    });
  }, [
    childHistoryCanonicalRows,
    childHistoryReferences,
    delegatedChildrenError,
    delegatedChildrenLoading,
    historyKey,
    historyStopTarget?.source,
    inspectorDocked,
    openInspectorTab,
    stopTarget?.source,
  ]);
  const handleCloseChildHistory = useCallback(() => {
    setChildHistoryInspection(null);
    setChildHistoryError(null);
    closeInspectorTab("subagent");
  }, [closeInspectorTab]);
  // The tab can also leave without this component's say-so (LRU eviction, session switch).
  const hasSubagentTab = openInspectorEntries.some(({ key }) => key === "subagent");
  useEffect(() => {
    if (childHistoryInspection && !hasSubagentTab) {
      setChildHistoryInspection(null);
      setChildHistoryError(null);
    }
  }, [childHistoryInspection, hasSubagentTab]);
  useEffect(() => {
    if (childHistoryInspection && childHistoryInspection.parentKey !== historyKey) {
      setChildHistoryInspection(null);
      inspectionReturnRef.current = null;
    }
  }, [childHistoryInspection, historyKey]);
  useLayoutEffect(() => {
    const isActive = activeChildHistoryInspection !== null;
    const returnState = inspectionReturnRef.current;
    const wasModal = previousChildHistoryModalRef.current;
    if (returnState?.parentKey === historyKey) {
      if (childHistoryModal && !wasModal) {
        if (previousInspectionActiveRef.current) {
          returnState.viewportState = viewportRef.current?.captureViewState() ?? null;
        }
        returnState.wasModal = true;
      } else if (isActive && wasModal && !childHistoryModal) {
        viewportRef.current?.restoreViewState(returnState.viewportState);
        returnState.wasModal = false;
      }
    }
    if (previousInspectionActiveRef.current && !isActive) {
      if (returnState?.parentKey === historyKey) {
        if (returnState.wasModal) viewportRef.current?.restoreViewState(returnState.viewportState);
        const focus = document.activeElement;
        if (focus === null || focus === document.body || !focus.isConnected) {
          window.requestAnimationFrame(() => {
            if (document.activeElement !== document.body) return;
            const trigger = returnState.trigger?.isConnected ? returnState.trigger : sessionInfoTriggerRef.current;
            trigger?.focus({ preventScroll: true });
          });
        }
      }
      inspectionReturnRef.current = null;
    }
    previousInspectionActiveRef.current = isActive;
    previousChildHistoryModalRef.current = childHistoryModal;
  }, [activeChildHistoryInspection, childHistoryModal, historyKey]);
  const pendingRootApprovalRef = useRef<{ turnId: string; approvalId: string } | null>(null);
  const [rootApprovalResetSignal, setRootApprovalResetSignal] = useState(0);
  const [dismissedRootApprovalIds, setDismissedRootApprovalIds] = useState<string[]>([]);
  const riskyApproval = useMemo(() => {
    if (claudeChat || turnActive || booting) return null;
    for (let index = displayMessages.length - 1; index >= 0; index -= 1) {
      const message = displayMessages[index];
      if (message.role === "user") return null;
      if (message.role === "assistant" && message.kind !== "trace") {
        const parsed = parseRiskyApprovalPrompt(message.content);
        if (parsed?.approvalId && dismissedRootApprovalIds.includes(parsed.approvalId)) {
          return null;
        }
        return parsed;
      }
    }
    return null;
  }, [booting, claudeChat, dismissedRootApprovalIds, displayMessages, turnActive]);
  // Full view (plan 4.7): the docked side panel takes the whole shell and the chat pane
  // collapses, composer included. The composer stays mounted in the inert chat pane, so its
  // draft and attachments survive. Only the active pane on a docked desktop layout can enter
  // it, and it gives way whenever the composer area holds a decision the agent is waiting on.
  const composerNeedsAttention = Boolean(riskyApproval)
    || (Boolean(chatId) && Object.keys(externalApprovals).some((id) => !dismissedRootApprovalIds.includes(id)))
    || childApprovalPrompts.length > 0
    || (workspaceAccessRequest?.status === "pending" || workspaceAccessRequest?.status === "ready");
  const [fullViewRequested, setFullViewRequested] = useState(false);
  const fullViewAvailable = inspectorOpen
    && inspectorDocked
    && composerActive
    && !composerNeedsAttention
    && !isMobileShell();
  const fullView = fullViewRequested && fullViewAvailable;
  useEffect(() => {
    if (fullViewRequested && !fullViewAvailable) setFullViewRequested(false);
  }, [fullViewAvailable, fullViewRequested]);
  // Escape / Back go through the shared back stack: full view registers after the panel
  // it is showing, so an open lightbox closes first, then full view, then the panel.
  useMobileBack(() => {
    setFullViewRequested(false);
    return true;
  }, fullView);
  const submitRootApprovalDecision = (decision: ApprovalDecisionPayload["decision"]) => {
    const approvalId = riskyApproval?.approvalId;
    if (!chatId || !approvalId) return;
    const turnId = client.sendApprovalDecision(chatId, approvalId, decision, session?.key);
    pendingRootApprovalRef.current = { turnId, approvalId };
  };
  const submitChildApprovalDecision = useCallback((
    prompt: ChildApprovalPrompt,
    decision: ApprovalDecisionPayload["decision"],
  ) => {
    const current = currentDelegatedChildren.find(
      (child) => child.child_id === prompt.child.child_id,
    );
    const expectedRoot = stopTarget?.source ?? historyStopTarget?.source ?? null;
    const rejectGuard = (detail: string) => {
      rejectChildApprovalPresentation(prompt.requestKey, detail);
      void refreshHistory();
    };
    if (
      !chatId
      || !historyKey
      || !messagesReady
      || !delegatedStatusAvailable
      || prompt.status !== "ready"
      || !prompt.approvalId
      || !current
      || childApprovalCandidateKey(current) !== prompt.requestKey
      || current.pending_approval_id !== prompt.approvalId
      || !delegatedChildHasValidAncestry(
        current,
        currentDelegatedChildren,
        historyKey,
        expectedRoot,
      )
      || !current.child_incarnation
      || typeof current.child_generation !== "number"
      || !current.blocked_run_id
    ) {
      rejectGuard("The exact child approval is no longer available. Refresh status before deciding again.");
      return;
    }
    if (pendingChildApprovalIds.has(prompt.approvalId)) return;

    try {
      const turnId = client.sendApprovalDecision(chatId, prompt.approvalId, decision, {
        sessionKey: current.child_session_key,
        sessionIncarnation: current.child_incarnation,
        runId: current.blocked_run_id,
        generation: current.child_generation,
      });
      pendingChildApprovalTurnsRef.current.set(prompt.approvalId, {
        requestKey: prompt.requestKey,
        turnId,
        admitted: false,
      });
      setPendingChildApprovalIds((existing) => new Set(existing).add(prompt.approvalId!));
    } catch {
      rejectGuard("The approval decision could not be sent. Refresh status before deciding again.");
    }
  }, [
    chatId,
    client,
    delegatedStatusAvailable,
    currentDelegatedChildren,
    historyKey,
    historyStopTarget?.source,
    messagesReady,
    pendingChildApprovalIds,
    refreshHistory,
    rejectChildApprovalPresentation,
    stopTarget?.source,
  ]);
  const restoredViewportTurnId = useMemo(
    () => turnActive ? latestActiveTurnId(displayMessages, currentRunStartedAt) : null,
    [currentRunStartedAt, displayMessages, turnActive],
  );
  const rememberedViewportTurnId = chatId
    ? activeViewportTurnByChatIdRef.current.get(chatId) ?? null
    : null;
  const canonicalRunTurnId = chatId && messagesReady && turnActive
    ? (runState === undefined ? client.getRunTurnId(chatId) : runState?.turn_id ?? null)
    : null;
  const viewportTurnId = messagesReady && turnActive
    ? canonicalRunTurnId
      ?? rememberedViewportTurnId
      ?? historyActiveTurnId
      ?? restoredViewportTurnId
    : null;
  const livePlan = useMemo(() => {
    if (currentGoalState?.active || currentGoalState?.plan_turn_id === viewportTurnId) {
      return currentGoalState?.plan ?? null;
    }
    if (!viewportTurnId) return null;
    return liveWorkSteps(displayMessages, viewportTurnId);
  }, [currentGoalState, displayMessages, viewportTurnId]);
  const activeTurnStartedHere =
    viewportTurnId !== null && viewportTurnId === submittedViewportTurnId;
  useEffect(() => {
    if (!chatId || !messagesReady || turnActive) return;
    activeViewportTurnByChatIdRef.current.delete(chatId);
    setSubmittedViewportTurnId((current) =>
      current === rememberedViewportTurnId ? null : current,
    );
  }, [chatId, messagesReady, rememberedViewportTurnId, turnActive]);
  const filePreviewAvailabilityCache = useMemo(
    () => new Map<string, FilePreviewAvailabilityCacheEntry>(),
    [historyKey],
  );
  const filePreviewAvailabilityRevision = `${displayMessages.length}:${turnActive}`;
  const filePreviewAvailabilityRevisionRef = useRef(filePreviewAvailabilityRevision);
  filePreviewAvailabilityRevisionRef.current = filePreviewAvailabilityRevision;
  const resolveFilePreviewAvailability = useCallback((path: string) => {
    if (!historyKey) return Promise.resolve(false);
    const revision = filePreviewAvailabilityRevisionRef.current;
    const cached = filePreviewAvailabilityCache.get(path);
    if (
      cached
      && (cached.available !== false || cached.revision === revision)
    ) {
      return cached.promise;
    }
    const pending = fetchFilePreviewAvailability(getToken(), historyKey, path).catch(
      (error: unknown) => {
        if (error instanceof ApiError) {
          if (error.status === 404 && /API route not found/i.test(error.message)) {
            return true;
          }
          if ([400, 403, 404, 415].includes(error.status)) return false;
        }
        return false;
      },
    );
    const entry: FilePreviewAvailabilityCacheEntry = {
      promise: pending,
      revision,
    };
    filePreviewAvailabilityCache.set(path, entry);
    void pending.then((available) => {
      if (filePreviewAvailabilityCache.get(path) === entry) {
        entry.available = available;
      }
    });
    return pending;
  }, [
    filePreviewAvailabilityCache,
    getToken,
    historyKey,
    turnActive,
  ]);

  const [appliedHistoryMeta, setAppliedHistoryMeta] = useState<{
    chatId: string | null;
    userMessageOffset: number;
    forkBoundaryMessageCount: number | null;
  }>({
    chatId: null,
    userMessageOffset: 0,
    forkBoundaryMessageCount: null,
  });

  // Fetch completion comes before the history effect updates the displayed messages.
  const historyIsPending = historyKey !== null && (
    loading || !messagesReady || historyVersion !== appliedHistoryVersion
  );
  const showingOpeningPage = historyKey !== null && (
    !chatId || (historyIsPending && messagesReady && displayMessages.length === 0)
  );
  const projectedHistorical = useMemo(
    () => projectWebuiThreadMessages(historical),
    [historical],
  );
  const openingMessages = showingOpeningPage ? projectedHistorical : [];
  const historicalWindowMessages = viewingHistoricalWindow ? projectedHistorical : [];
  const displayWithOlderHistory = useMemo(
    () =>
      !viewingHistoricalWindow && messagesReady
        ? (prependOlderHistoryPrefix(displayMessages, projectedHistorical) ?? displayMessages)
        : displayMessages,
    [displayMessages, messagesReady, projectedHistorical, viewingHistoricalWindow],
  );
  const windowMessages = historyAccessDenied
    ? []
    : viewingHistoricalWindow
      ? historicalWindowMessages
      : showingOpeningPage || !messagesReady ? openingMessages : displayWithOlderHistory;
  const viewportMessages = useMemo(() => (
    hideOffWindowDelegatedChildren(windowMessages, { paged: hasMoreBefore || hasMoreAfter })
  ), [hasMoreAfter, hasMoreBefore, windowMessages]);
  const lastSummary = useRef<{
    client: typeof client;
    key: string;
    incarnation: string | null;
    files: ReturnType<typeof summarizeSessionFileChanges>;
    subagents: SessionSubagents["entries"];
  } | null>(null);
  const summaryData = useMemo(() => {
    if (!historyKey || historyAccessDenied) return null;
    const last = lastSummary.current;
    const sameSession = last?.client === client && last.key === historyKey;
    const replaced = sameSession && last.incarnation !== null
      && sessionIncarnation !== null && last.incarnation !== sessionIncarnation;
    const previous = sameSession && !replaced ? last : null;
    if (!sessionSummaryShown && !activityTabOpen) return previous;
    const resetPending = historyContinuity === "reset" && historyVersion !== appliedHistoryVersion;
    const canReadLive = messagesReady && chatId && !replaced && !resetPending;
    const source = canReadLive && !viewingHistoricalWindow ? displayWithOlderHistory : projectedHistorical;
    const files = summarizeSessionFileChanges(source, previous?.files.records);
    const timestamps = new Map((canReadLive ? displayMessages : projectedHistorical).flatMap((message) => (
      message.delegatedChild ? [[message.delegatedChild.child_id, message.createdAt] as const] : []
    )));
    // The canonical transcript can commit before its child inventory arrives.
    // Keep the last displayed rows through that gap and through partial pages.
    const retainedChildren = (loading || delegatedChildrenLoading || hasMoreBefore || viewingHistoricalWindow)
      ? previous?.subagents : undefined;
    const childrenById = new Map(retainedChildren?.map((entry) => [entry.child.child_id, entry]));
    const availableChildren = canReadLive ? [...delegatedChildren, ...childHistoryReferences] : delegatedChildren;
    for (const child of availableChildren) {
      const createdAt = child.created_at === undefined
        ? timestamps.get(child.child_id) ?? childrenById.get(child.child_id)?.createdAt ?? 0
        : child.created_at * 1000;
      childrenById.set(child.child_id, { child, createdAt });
    }
    return {
      client,
      key: historyKey,
      incarnation: sessionIncarnation ?? previous?.incarnation ?? null,
      files,
      subagents: [...childrenById.values()],
    };
  }, [
    activityTabOpen, appliedHistoryVersion, chatId, childHistoryReferences, client, delegatedChildren,
    delegatedChildrenLoading, displayMessages, displayWithOlderHistory, hasMoreBefore,
    historyAccessDenied, historyContinuity, historyKey, historyVersion, loading, messagesReady, projectedHistorical,
    sessionIncarnation, sessionSummaryShown, viewingHistoricalWindow,
  ]);
  useLayoutEffect(() => {
    lastSummary.current = summaryData;
  }, [summaryData]);
  const useDirectHistoryMeta =
    viewingHistoricalWindow
    || showingOpeningPage
    || !messagesReady
    || displayWithOlderHistory !== displayMessages
    || appliedHistoryMeta.chatId !== chatId;
  const viewportUserMessageOffset = useDirectHistoryMeta
    ? userMessageOffset
    : appliedHistoryMeta.userMessageOffset;
  const viewportForkBoundaryMessageCount = useDirectHistoryMeta
    ? forkBoundaryMessageCount
    : appliedHistoryMeta.forkBoundaryMessageCount;
  const conversationLoading = (openingConversation || historyIsPending) && viewportMessages.length === 0;
  const showHeroComposer = viewportMessages.length === 0 && !conversationLoading;
  const composerVariant = showHeroComposer ? emptyComposerVariant : "thread";
  const wasShowingHeroComposerRef = useRef(showHeroComposer);
  const sessionModelPreset = session?.modelPreset?.trim() || (homeMode && !historyKey ? homeModel : null) || null;
  const [localModelPreset, setLocalModelPreset] = useState<string | null>(null);
  const [localReasoning, setLocalReasoning] = useState<{
    chatId: string | null;
    preset: string;
    effort: string | null;
  } | null>(null);
  const [reasoningUpdate, setReasoningUpdate] = useState<{
    chatId: string;
    pending: boolean;
  } | null>(null);
  useEffect(() => {
    setLocalModelPreset(null);
  }, [session?.key, sessionModelPreset]);
  useEffect(() => {
    if (localReasoning && localReasoning.chatId === chatId
      && localReasoning.preset === sessionModelPreset
      && localReasoning.effort === (session?.reasoningEffort ?? null)) {
      setLocalReasoning(null);
    }
  }, [chatId, localReasoning, session?.reasoningEffort, sessionModelPreset]);
  const configuredPresetNames = useMemo(
    () => new Set(settings?.model_presets.map((preset) => preset.name) ?? []),
    [settings],
  );
  const activeModelPreset = (
    (localModelPreset && (!settings || configuredPresetNames.has(localModelPreset))
      ? localModelPreset
      : null)
    || (sessionModelPreset && (!settings || configuredPresetNames.has(sessionModelPreset))
      ? sessionModelPreset
      : null)
    || settings?.agent.model_preset
    || "default"
  );
  const configuredAgentPreset = typeof settings?.agent.model_preset === "string"
    ? settings.agent.model_preset.trim()
    : "";
  const configuredPresetName = localModelPreset?.trim()
    || sessionModelPreset
    || configuredAgentPreset
    || "default";
  const configuredModel = settings?.model_presets.find(
    (candidate) => candidate.name === configuredPresetName,
  )?.model;
  const hasConfiguredModel = typeof configuredModel === "string" && configuredModel.trim().length > 0;
  const handleModelPresetChange = useCallback((name: string, effort?: string | null) => {
    setLocalModelPreset(name);
    setLocalReasoning((current) => {
      if (effort !== undefined) {
        return { chatId, preset: name, effort };
      }
      return current?.chatId === chatId ? null : current;
    });
    setReasoningUpdate((current) => current?.chatId === chatId ? null : current);
    setNextTurnSettingsError(null);
    if (!chatId) return;
    const ownerChatId = chatId;
    const command = effort !== undefined ? modelReasoningCommand(name, effort) : `/model ${name}`;
    const operation = client.sendSystemCommand(ownerChatId, command).then(() => undefined);
    const seq = trackNextTurnSetting(ownerChatId, "model", operation);
    void operation.catch((error: unknown) => {
      if (
        nextTurnChatIdRef.current !== ownerChatId
        || !nextTurnSettings.isCurrent(ownerChatId, "model", seq)
      ) {
        return;
      }
      setLocalModelPreset(null);
      setNextTurnSettingsError(
        error instanceof Error ? error.message : "model_preset_rejected",
      );
    });
  }, [chatId, client, nextTurnSettings, trackNextTurnSetting]);
  const reasoningPreset = modelPresetForBadge(settings, activeModelPreset);
  const reasoningOptions = reasoningPreset?.reasoning_effort_values?.filter(Boolean) ?? [];
  const selectedReasoning = localReasoning?.chatId === chatId && localReasoning.preset === activeModelPreset
    ? localReasoning.effort
    : !localModelPreset ? session?.reasoningEffort ?? null : null;
  const reasoningEffort = selectedReasoning && reasoningOptions.includes(selectedReasoning)
    ? selectedReasoning : null;
  const reasoningPending = reasoningUpdate?.chatId === chatId && reasoningUpdate.pending;
  useEffect(() => {
    // A detached next-turn model/effort choice is what the picker shows after a
    // revisit, while the admitted turn keeps its confirmed pair.
    if (liveNextTurnRevision === null) return;
    if (liveNextModelPreset) setLocalModelPreset(liveNextModelPreset);
    if (liveNextReasoningEffort && liveNextModelPreset) {
      setLocalReasoning({
        chatId,
        preset: liveNextModelPreset,
        effort: liveNextReasoningEffort,
      });
    }
  }, [chatId, liveNextModelPreset, liveNextReasoningEffort, liveNextTurnRevision]);
  const handleReasoningChange = (effort: string | null) => {
    if (effort && !reasoningOptions.includes(effort)) return;
    const selection = { chatId, preset: activeModelPreset, effort };
    const previousReasoning = localReasoning;
    setLocalReasoning(selection);
    if (!chatId) {
      setReasoningUpdate(null);
      return;
    }
    const ownerChatId = chatId;
    const update = { chatId: ownerChatId, pending: true };
    setReasoningUpdate(update);
    const rawOperation = client.sendSystemCommand(
      ownerChatId,
      modelReasoningCommand(activeModelPreset, effort),
    );
    const seq = trackNextTurnSetting(ownerChatId, "reasoning", rawOperation);
    void rawOperation.then(() => {
      if (
        nextTurnChatIdRef.current !== ownerChatId
        || !nextTurnSettings.isCurrent(ownerChatId, "reasoning", seq)
      ) {
        return;
      }
      setLocalReasoning(selection);
      setReasoningUpdate((current) => current === update ? null : current);
    }).catch(() => {
      if (
        nextTurnChatIdRef.current !== ownerChatId
        || !nextTurnSettings.isCurrent(ownerChatId, "reasoning", seq)
      ) {
        return;
      }
      setLocalReasoning(previousReasoning);
      setReasoningUpdate((current) => current === update ? { chatId: ownerChatId, pending: false } : current);
    });
  };
  const modelPresetOptions = useMemo(
    () => modelPresetOptionsFromSettings(settings),
    [settings],
  );
  const availableSlashCommands = useMemo(() => {
    if (!homeMode) return slashCommands;
    const rest = slashCommands.filter(c => c.command !== "/new" && c.command !== "/clear");
    if (homeRevision === undefined) return rest;
    const commands: SlashCommand[] = ["/clear", "/new"].map(command => ({
      command, title: t("homeHistory.clear"), description: t("homeHistory.description"),
      icon: "archive", acceptsArgs: false, lifecycle: "side_channel",
    }));
    return [...commands, ...rest];
  }, [homeMode, homeRevision, slashCommands, t]);
  const modelBadge = useMemo(
    () => toModelBadgeInfo(modelName, settings, activeModelPreset),
    [activeModelPreset, modelName, settings],
  );
  const modelBadgeLabel = modelBadge.needsSetup
    ? t("thread.composer.chooseAI", { defaultValue: "Choose your AI" })
    : modelBadge.label;
  const modelReasoning = !modelBadge.needsSetup && reasoningPreset?.chat_reasoning_effort && reasoningOptions.length
    ? {
      value: reasoningEffort,
      defaultValue: reasoningPreset.effective_reasoning_effort ?? reasoningPreset.reasoning_effort,
      modelDefaultValue: reasoningPreset?.default_reasoning_effort ?? null,
      options: reasoningOptions,
      onChange: handleReasoningChange,
      pending: reasoningPending,
      failed: reasoningUpdate?.chatId === chatId && !reasoningUpdate.pending,
    }
    : undefined;
  useEffect(() => {
    if (showHeroComposer && !wasShowingHeroComposerRef.current) {
      setHeroGreetingKey(randomHeroGreetingKey());
    }
    wasShowingHeroComposerRef.current = showHeroComposer;
  }, [showHeroComposer]);

  useEffect(() => {
    if (!chatId) {
      setFallbackModelName(null);
      return;
    }
    setFallbackModelName(null);
    return client.onChat(chatId, (event) => {
      if (event.event !== "turn_model_updated" || event.fallback !== true) return;
      setFallbackModelName(event.model_name);
    });
  }, [chatId, client]);

  useEffect(() => {
    if (!chatId || !historyKey) return;
    return client.onChat(chatId, (event) => {
      const turnId = "turn_id" in event && typeof event.turn_id === "string"
        ? event.turn_id
        : null;
      if (!turnId) return;
      const pending = [...pendingChildApprovalTurnsRef.current.entries()]
        .find(([, decision]) => decision.turnId === turnId);
      if (!pending) return;
      const [approvalId, decision] = pending;

      if (event.event === "message_accepted" || event.event === "message_admitted") {
        // An outer starts_turn:false acknowledgement confirms admission only.
        // The exact child row remains the authority for the decision outcome.
        pendingChildApprovalTurnsRef.current.set(approvalId, {
          ...decision,
          admitted: true,
        });
        return;
      }
      if (event.event === "error") {
        clearPendingChildApproval(approvalId);
        rejectChildApprovalPresentation(
          decision.requestKey,
          "The approval decision was refused. Refresh the parent chat before deciding again.",
        );
        void refreshHistory();
        return;
      }
      if (event.event === "turn_end") {
        clearPendingChildApproval(approvalId);
        void refreshHistory();
      }
    });
  }, [
    chatId,
    clearPendingChildApproval,
    client,
    historyKey,
    refreshHistory,
    rejectChildApprovalPresentation,
  ]);

  useEffect(() => {
    if (connectionOpen || pendingChildApprovalTurnsRef.current.size === 0) return;
    for (const [approvalId, decision] of pendingChildApprovalTurnsRef.current) {
      clearPendingChildApproval(approvalId);
      rejectChildApprovalPresentation(
        decision.requestKey,
        "Approval outcome is unknown after disconnect. Refresh status before deciding again.",
      );
    }
  }, [
    clearPendingChildApproval,
    connectionOpen,
    rejectChildApprovalPresentation,
  ]);

  useEffect(() => {
    if (!historyKey || !chatId || loading) return;
    setAppliedHistoryVersion(historyVersion);
    setAppliedHistoryMeta((current) => (
      current.chatId === chatId
      && current.userMessageOffset === userMessageOffset
      && current.forkBoundaryMessageCount === forkBoundaryMessageCount
        ? current
        : { chatId, userMessageOffset, forkBoundaryMessageCount }
    ));
    if (historyAccessDenied) {
      messageCacheRef.current.delete(chatId);
      pendingCanonicalHydrateRef.current.delete(chatId);
      pendingCanonicalCommitRef.current.delete(chatId);
      setMessages([]);
      return;
    }
    // Keep detached historical windows isolated from the live stream owner so
    // an active run at the tail never splices into or overwrites an older page.
    if (viewingHistoricalWindow) return;
    const cached = messageCacheRef.current.get(chatId);
    const pendingCanonicalHydrate = pendingCanonicalHydrateRef.current.get(chatId);
    const hasNewCanonicalHistory = (
      pendingCanonicalHydrate !== undefined
      && historyVersion > pendingCanonicalHydrate.historyVersion
    );
    // When the user switches away and back, keep the local in-memory thread
    // state (including not-yet-persisted messages) instead of replacing it with
    // whatever the history endpoint currently knows about. Once a fresh
    // canonical replay arrives (e.g. after ``session_updated`` refresh), prefer it
    // so rendering converges to the same shape as a manual refresh.
    const historySource = messagesReady ? messages : cached ?? [];
    const normalizedHistory = projectWebuiThreadMessages(historical);
    const keepLiveMessages = (current: UIMessage[]) => projectWebuiThreadMessages(current);
    if (hasNewCanonicalHistory && pendingCanonicalHydrate) {
      // Transcript replay strips streaming metadata and uses persisted ids.
      // Never adopt it while the turn is active: even if no assistant delta
      // arrived locally yet, the next resumed delta must create/continue the
      // live cursor rather than append to an immutable replay row.
      if (
        !historyActivitySnapshotAvailable
        || historyActiveTurnId !== null
        || hasPendingToolCalls
      ) {
        setMessages((current) => keepLiveMessages(current));
        return;
      }
      const authoritativeReset = (
        pendingCanonicalHydrate.uiLineage !== null
        && historyLineage !== pendingCanonicalHydrate.uiLineage
        && (
          historyContinuity === "reset"
          || (
            historyContinuity === "overlap"
            && historyLineage === pendingCanonicalHydrate.historyLineage
          )
        )
      );
      const responseUiRevision = uiRevisionRef.current;
      const resetDropsRenderedTail = (
        authoritativeReset
        && responseUiRevision !== pendingCanonicalHydrate.uiRevision
        && resetDropsPostRequestDurableTail(
          pendingCanonicalHydrate.uiBaseline,
          messages,
          normalizedHistory,
        )
      );
      if (
        authoritativeReset
          ? resetDropsRenderedTail
          : isStaleThreadSnapshot(messages, normalizedHistory, true)
      ) {
        setMessages((current) => keepLiveMessages(current));
        return;
      }
      const canonicalCompletedTurnIds = Array.from(new Set([
        ...completedTurnIds,
        ...completedAssistantTurnIds(normalizedHistory),
      ]));
      const canonicalSnapshot = canonicalRunSnapshot(
        normalizedHistory,
        hasPendingToolCalls,
        historyActiveTurnId,
        historyActivitySnapshotAvailable,
      );
      if (!client.canReconcileCanonicalCompletion(
        chatId,
        pendingCanonicalHydrate.runGeneration,
        canonicalCompletedTurnIds,
        canonicalSnapshot,
      )) {
        setMessages((current) => keepLiveMessages(current));
        return;
      }
      const canonicalMessages = preserveUnknownDeliveryStatus(
        historySource,
        normalizedHistory,
      );
      pendingCanonicalCommitRef.current.set(chatId, {
        canonicalSnapshot,
        completedTurnIds: canonicalCompletedTurnIds,
        expectedUiRevision: responseUiRevision + 1,
        historyLineage,
        historyVersion,
        hydrate: pendingCanonicalHydrate,
        messages: canonicalMessages,
        previousMessages: messages,
      });
      setMessages((current) => {
        if (current !== messages) return current;
        if (
          authoritativeReset
            ? resetDropsRenderedTail
            : isStaleThreadSnapshot(current, normalizedHistory, true)
        ) {
          return keepLiveMessages(current);
        }
        return canonicalMessages;
      });
      return;
    }
    // History no longer includes delegated activity. Compare like with like,
    // and keep the current child rows for the independent hydration to update.
    const transcriptRows = (rows: UIMessage[]) => rows.filter((row) => row.kind !== "delegated_child");
    const cachedTranscriptLength = cached ? transcriptRows(cached).length : 0;
    const isExplicitReveal = pendingReveal?.status === "ready";
    const prependedFromSource = prependOlderHistoryPrefix(historySource, normalizedHistory);
    const canAdoptHistory = (current: UIMessage[]) => (
      isExplicitReveal
      || (
        (cachedTranscriptLength === 0 || normalizedHistory.length > cachedTranscriptLength)
        && !isStaleThreadSnapshot(transcriptRows(current), normalizedHistory)
      )
    );
    const mergeHistory = (current: UIMessage[]) => mergeDelegatedChildRows(
      preserveUnknownDeliveryStatus(current, normalizedHistory),
      delegatedChildReferences(current),
      {
        expectedRootKey: historyKey,
        expectedRoot: historyStopTarget?.source ?? null,
        mode: "hydration",
      },
    ).messages;
    const mergedHistory = prependedFromSource ?? mergeHistory(historySource);
    if (prependedFromSource !== null || canAdoptHistory(messages)) {
      pendingHistoryLineageCommitRef.current.set(chatId, {
        lineage: historyLineage,
        messages: mergedHistory,
      });
    }
    setMessages((current) => {
      const prepended =
        current === historySource
          ? prependedFromSource
          : prependOlderHistoryPrefix(current, normalizedHistory);
      if (prepended !== null) {
        return prepended;
      }
      if (canAdoptHistory(current)) {
        return messagesReady && current !== historySource ? mergeHistory(current) : mergedHistory;
      }
      return cached && !isStaleThreadSnapshot(current, cached) ? cached : keepLiveMessages(current);
    });
  }, [
    loading,
    chatId,
    client,
    completedTurnIds,
    historical,
    historyAccessDenied,
    historyVersion,
    historyContinuity,
    historyLineage,
    messagesReady,
    historyActiveTurnId,
    historyActivitySnapshotAvailable,
    hasPendingToolCalls,
    historyKey,
    viewingHistoricalWindow,
    pendingReveal?.status,
    userMessageOffset,
    forkBoundaryMessageCount,
  ]);

  useEffect(() => {
    if (!chatId || !historyKey || !messagesReady || delegatedChildren.length === 0) return;
    // Late child pages may enrich the current thread, but must never replay its
    // transcript or overwrite a newer live child version.
    setMessages((current) => mergeDelegatedChildRows(current, delegatedChildren, {
      expectedRootKey: historyKey,
      expectedRoot: stopTarget?.source ?? historyStopTarget?.source ?? null,
      mode: "hydration",
      allowLifetimeReplacement: false,
    }).messages);
  }, [chatId, delegatedChildren, historyKey, historyStopTarget?.source, messagesReady, setMessages,
    stopTarget?.source]);

  useLayoutEffect(() => {
    if (!historyKey || !chatId) return;
    const commit = pendingCanonicalCommitRef.current.get(chatId);
    if (!commit) return;
    if (
      commit.historyVersion !== historyVersion
      || commit.historyLineage !== historyLineage
      || commit.messages !== messages
    ) {
      pendingCanonicalCommitRef.current.delete(chatId);
      return;
    }
    if (pendingCanonicalHydrateRef.current.get(chatId) !== commit.hydrate) {
      pendingCanonicalCommitRef.current.delete(chatId);
      return;
    }
    if (uiRevisionRef.current !== commit.expectedUiRevision) {
      pendingCanonicalCommitRef.current.delete(chatId);
      const fallback = messageCacheRef.current.get(chatId) ?? commit.previousMessages;
      messageCacheRef.current.set(chatId, fallback);
      setMessages((current) => current === commit.messages ? fallback : current);
      return;
    }
    if (!client.reconcileCanonicalCompletion(
      chatId,
      commit.hydrate.runGeneration,
      commit.completedTurnIds,
      commit.canonicalSnapshot,
    )) {
      pendingCanonicalCommitRef.current.delete(chatId);
      const fallback = messageCacheRef.current.get(chatId) ?? commit.previousMessages;
      messageCacheRef.current.set(chatId, fallback);
      setMessages((current) => current === commit.messages ? fallback : current);
      return;
    }
    pendingCanonicalHydrateRef.current.delete(chatId);
    pendingCanonicalCommitRef.current.delete(chatId);
    committedHistoryLineageRef.current.set(chatId, historyLineage);
    // Clear the cursor in the same accepted final commit, before effects can
    // start an independent send and make this idle projection stale.
    reconcileTurnComplete();
  }, [chatId, client, historyKey, historyLineage, historyVersion, messages,
    reconcileTurnComplete, setMessages]);

  const refreshCanonicalHistory = useCallback(() => {
    if (!historyKey || !chatId) return;
    pendingCanonicalHydrateRef.current.set(chatId, {
      historyLineage,
      historyVersion,
      runGeneration: client.getRunGeneration(chatId),
      uiBaseline: durableMessageShapes(currentUiMessagesRef.current ?? []),
      uiLineage: committedHistoryLineageRef.current.get(chatId) ?? null,
      uiRevision: uiRevisionRef.current,
    });
    refreshHistory();
  }, [chatId, client, historyKey, historyLineage, historyVersion, refreshHistory]);

  useEffect(() => {
    if (!historyKey || !chatId) return;
    return client.onSessionUpdate((updatedChatId, scope, workspaceScopeUpdate, accessRequestUpdate, permissionsUpdate) => {
      if (updatedChatId !== chatId) return;
      if (permissionsUpdate) updateWorkspacePermissions(permissionsUpdate);
      let pendingResolve = pendingRecoveryResolveRef.current;
      if (pendingResolve?.intent.duration === "once" && permissionsUpdate
        && (permissionsUpdate.runtime_id !== pendingResolve.intent.expectedRuntimeId
          || permissionsUpdate.mode !== "restricted" || permissionsUpdate.state !== "active")) {
        pendingRecoveryResolveRef.current = null;
        pendingResolve = null;
      }
      const eventResult = workspaceScopeUpdate && accessRequestUpdate
        ? {
            workspace_access_request: accessRequestUpdate,
            workspace_scope: workspaceScopeUpdate,
            ...(permissionsUpdate ? { workspace_permissions: permissionsUpdate } : {}),
          }
        : null;
      const incomingRequest = eventResult?.workspace_access_request;
      const focusRecord = acknowledgedWorkspaceFocusRef.current;
      const previousFocus = focusRecord.chatId === chatId ? focusRecord.focus : null;
      const incomingFocus = workspaceFocusIdentity(workspaceScopeUpdate);
      const sameCanonicalFocus = sameWorkspaceFocus(previousFocus, incomingFocus);
      const matchingResolveEvent = !!(
        eventResult
        && incomingRequest
        && pendingResolve
        && pendingResolve.intent.chatId === chatId
        && pendingResolve.baselineFocus
        && pendingRecoveryInvalidationRef.current === null
        && workspaceAccessRequest?.chat_id === chatId
        && workspaceAccessRequest.access_request_id === pendingResolve.intent.accessRequestId
        && workspaceAccessRequest.task.turn_id === pendingResolve.intent.taskTurnId
        && folderResolveProjectionMatches(
          pendingResolve.intent,
          eventResult,
          pendingResolve.baselineFocus.access_mode,
          pendingResolve.intent.duration === "once"
            ? pendingResolve.result?.once_receipt?.canonical_path
              ?? pendingResolve.unconfirmedOnceProjection?.workspace_access_request.selected_path
              ?? eventResult.workspace_access_request.selected_path
            : pendingResolve.intent.canonicalPath,
        )
        && sameWorkspaceFocus(
          previousFocus,
          pendingResolve.result
            ? workspaceFocusIdentity(pendingResolve.result.workspace_scope)
            : pendingResolve.baselineFocus,
        )
        && (
          pendingResolve.result
            ? sameFolderResolveAcknowledgement(pendingResolve.result, eventResult)
            : workspaceAccessRequest.revision === pendingResolve.intent.expectedRevision
              && incomingRequest.revision > workspaceAccessRequest.revision
              && (!pendingResolve.unconfirmedOnceProjection
                || sameFolderResolveAcknowledgement(pendingResolve.unconfirmedOnceProjection, eventResult))
        )
      );
      const requestStillMatchesResolve = !!(
        pendingResolve
        && accessRequestUpdate
        && accessRequestUpdate.chat_id === pendingResolve.intent.chatId
        && accessRequestUpdate.access_request_id === pendingResolve.intent.accessRequestId
        && accessRequestUpdate.task.turn_id === pendingResolve.intent.taskTurnId
        && (
          (
            accessRequestUpdate.revision === pendingResolve.intent.expectedRevision
            && (accessRequestUpdate.status === "pending" || accessRequestUpdate.status === "ready")
          )
          || (
            pendingResolve.result
            && requestMatchesResolveAcknowledgement(accessRequestUpdate, pendingResolve.result)
          )
        )
      );
      if (pendingResolve && accessRequestUpdate && !matchingResolveEvent && !requestStillMatchesResolve) {
        // A replaced or advanced request cannot reuse an old resolve receipt.
        pendingRecoveryResolveRef.current = null;
      }
      if (matchingResolveEvent && eventResult) {
        // This precise newer request + selected scope pair is the user's
        // in-flight resolve acknowledgement, not an unrelated focus change.
        // An event has no Once receipt. Keep the validated HTTP acknowledgement
        // intact so an equal-revision projection cannot turn it back into a
        // stale request while the owning reads are still in flight.
        if (pendingResolve && !pendingResolve.result?.once_receipt) {
          if (pendingResolve.intent.duration === "once") {
            // A projection cannot acknowledge the canonical folder on its own.
            pendingResolve.unconfirmedOnceProjection = eventResult;
          } else {
            pendingResolve.result = eventResult;
          }
        }
      } else if (workspaceScopeUpdate && !sameCanonicalFocus) {
        // Compare the canonical folder and access mode before advancing the
        // baseline. Effective policy/backend changes are capability refreshes.
        pendingRecoveryResolveRef.current = null;
        if (workspaceAccessRequest && !pendingRecoveryInvalidationRef.current) {
          pendingRecoveryInvalidationRef.current = {
            kind: "focus",
            chatId,
            requestId: workspaceAccessRequest.access_request_id,
            revision: workspaceAccessRequest.revision,
          };
        }
      }
      if (workspaceScopeUpdate && !(matchingResolveEvent
        && pendingResolve?.intent.duration === "once" && !pendingResolve.result?.once_receipt)) {
        acknowledgedWorkspaceFocusRef.current = { chatId, focus: incomingFocus };
      }
      const replacedRequest = !!(
        accessRequestUpdate
        && workspaceAccessRequest?.chat_id === chatId
        && accessRequestUpdate.chat_id === chatId
        && accessRequestUpdate.access_request_id !== workspaceAccessRequest.access_request_id
      );
      const existingInvalidation = pendingRecoveryInvalidationRef.current;
      if (
        replacedRequest
        && workspaceAccessRequest
        && (!existingInvalidation || existingInvalidation.kind === "focus")
      ) {
        pendingRecoveryInvalidationRef.current = {
          kind: "replacement",
          chatId: workspaceAccessRequest.chat_id,
          requestId: workspaceAccessRequest.access_request_id,
          revision: workspaceAccessRequest.revision,
        };
      }
      if (accessRequestUpdate) {
        if (matchingResolveEvent) {
          // Once receipts bind this projection already; equal revisions are
          // idempotent and must not invalidate the acknowledgement's reads.
          if (
            workspaceAccessRequest?.access_request_id === accessRequestUpdate.access_request_id
            && accessRequestUpdate.revision > workspaceAccessRequest.revision
            && (
              pendingResolve?.intent.duration !== "once"
              || !!pendingResolve.result?.once_receipt
            )
          ) {
            updateWorkspaceAccessRequest(accessRequestUpdate);
          } else if (
            pendingResolve?.intent.duration === "once"
            && !pendingResolve.result?.once_receipt
          ) {
            // The session event carries the exact projection, but only the
            // HTTP acknowledgement carries the Once receipt. Keep the old
            // card stale and locked until both channels agree.
            markWorkspaceAccessRequestStale();
          }
        } else if (pendingRecoveryInvalidationRef.current?.kind === "replacement") {
          // A different request id must be confirmed by the current history read.
          markWorkspaceAccessRequestStale();
          void refreshRecoveryProjection();
        } else if (workspaceScopeUpdate && sameCanonicalFocus) {
          // Refresh capabilities and the request projection, but never infer
          // that a same-folder policy/backend change is a reviewed selection.
          markWorkspaceAccessRequestStale();
          void refreshRecoveryProjection();
        } else if (
          pendingRecoveryInvalidationRef.current
          && workspaceAccessRequest?.access_request_id === accessRequestUpdate.access_request_id
          && accessRequestUpdate.revision <= workspaceAccessRequest.revision
        ) {
          // An equal/older event cannot settle an invalidation created from a
          // later user or focus action, even if its status is terminal.
          markWorkspaceAccessRequestStale();
          void refreshRecoveryProjection();
        } else if (!pendingRecoveryInvalidationSettled(accessRequestUpdate)) {
          markWorkspaceAccessRequestStale();
          void refreshRecoveryProjection();
        } else {
          if (workspaceAccessRequest?.access_request_id === accessRequestUpdate.access_request_id) {
            if (accessRequestUpdate.revision > workspaceAccessRequest.revision) {
              updateWorkspaceAccessRequest(accessRequestUpdate);
            }
          } else {
            markWorkspaceAccessRequestStale();
            void refreshRecoveryProjection();
          }
        }
      } else if (
        workspaceAccessRequest
        && (scope === "metadata" || workspaceScopeUpdate || scope === "thread")
      ) {
        markWorkspaceAccessRequestStale();
        void refreshRecoveryProjection();
      }
      if (scope === "metadata") return;
      // A turn-end thread refresh can arrive while the viewport is easing the
      // final layout change. User-driven scrolling already disables following,
      // so keep an active programmatic follow alive across canonical hydration.
      refreshCanonicalHistory();
    });
  }, [
    chatId,
    client,
    historyKey,
    markWorkspaceAccessRequestStale,
    pendingRecoveryInvalidationRef,
    pendingRecoveryResolveRef,
    pendingRecoveryInvalidationSettled,
    refreshCanonicalHistory,
    refreshRecoveryProjection,
    updateWorkspaceAccessRequest,
    updateWorkspacePermissions,
    workspaceAccessRequest,
  ]);

  useEffect(() => {
    if (!historyKey || !chatId) return;
    return client.onError((error) => {
      if (
        (error.kind === "connection_closed" || error.kind === "message_too_big")
        && error.chatId === chatId
        && error.turnId
      ) {
        const pending = [...pendingChildApprovalTurnsRef.current.entries()]
          .find(([, decision]) => decision.turnId === error.turnId);
        if (pending) {
          const [approvalId, decision] = pending;
          clearPendingChildApproval(approvalId);
          rejectChildApprovalPresentation(
            decision.requestKey,
            error.kind === "connection_closed"
              ? "Approval outcome is unknown after disconnect. Refresh status before deciding again."
              : "The approval decision was not sent. Refresh status before deciding again.",
          );
          void refreshHistory();
        }
      }
      if (error.kind === "workspace_scope_rejected" && error.chatId === chatId) {
        if (
          pendingRecoveryInvalidationRef.current?.kind === "focus"
          && pendingRecoveryInvalidationRef.current.chatId === chatId
        ) {
          pendingRecoveryInvalidationRef.current = null;
        }
        void refreshRecoveryProjection();
      }
      if (
        (error.kind === "turn_rejected"
          || error.kind === "connection_closed"
          || error.kind === "message_too_big")
        && error.chatId === chatId
        && error.turnId
        && pendingRootApprovalRef.current?.turnId === error.turnId
      ) {
        const failedApprovalId = pendingRootApprovalRef.current.approvalId;
        pendingRootApprovalRef.current = null;
        setRootApprovalResetSignal((count) => count + 1);
        if (
          error.kind === "turn_rejected"
          && (error.reason === "approval_stale"
            || error.reason === "invalid_approval_decision"
            || error.reason === "approval_source_unavailable")
        ) {
          setDismissedRootApprovalIds((prev) =>
            prev.includes(failedApprovalId) ? prev : [...prev, failedApprovalId],
          );
        }
      }
      if (
        error.kind === "turn_rejected"
        && error.chatId === chatId
        && pendingRecoveryInvalidationRef.current?.kind === "input"
        && pendingRecoveryInvalidationRef.current.chatId === chatId
        && pendingRecoveryInvalidationRef.current.turnId === error.turnId
      ) {
        pendingRecoveryInvalidationRef.current = null;
        void refreshRecoveryProjection();
      }
    });
  }, [
    chatId,
    clearPendingChildApproval,
    client,
    historyKey,
    pendingRecoveryInvalidationRef,
    refreshHistory,
    refreshRecoveryProjection,
    rejectChildApprovalPresentation,
  ]);

  const wasPageHiddenRef = useRef(document.visibilityState === "hidden");
  useEffect(() => {
    const refreshOnReturn = (event: Event) => {
      const mobile = isMobileRuntimeActive();
      const tap = event.type === "kohaku-task-open";
      if (tap && (event as CustomEvent<string>).detail !== chatId) return;
      const nativeReturn = mobile && (tap || event.type === "nanobot-native-resume");
      if (document.visibilityState === "hidden") {
        wasPageHiddenRef.current = true;
        return;
      }
      if (!wasPageHiddenRef.current && !nativeReturn) return;
      wasPageHiddenRef.current = false;
      if (!chatId || client.status !== "open") return;
      if (mobile && client.hasUnknownMessageSend(chatId)) client.attach(chatId);
      if (!historyKey || loading) return;
      if (
        !mobile
        && !turnActive
        && !hasPendingToolCalls
        && !client.hasUnsettledRun(chatId)
        && !historyError
      ) {
        return;
      }
      refreshCanonicalHistory();
    };
    document.addEventListener("visibilitychange", refreshOnReturn);
    window.addEventListener("kohaku-task-open", refreshOnReturn);
    window.addEventListener("nanobot-native-resume", refreshOnReturn);
    return () => {
      document.removeEventListener("visibilitychange", refreshOnReturn);
      window.removeEventListener("kohaku-task-open", refreshOnReturn);
      window.removeEventListener("nanobot-native-resume", refreshOnReturn);
    };
  }, [
    chatId,
    client,
    hasPendingToolCalls,
    historyKey,
    historyError,
    loading,
    refreshCanonicalHistory,
    turnActive,
  ]);

  useEffect(() => {
    let refreshOnNextOpen = client.status !== "open";
    return client.onStatus((status) => {
      if (status !== "open") {
        refreshOnNextOpen = true;
        return;
      }
      if (refreshOnNextOpen) refreshCanonicalHistory();
      refreshOnNextOpen = false;
    });
  }, [client, refreshCanonicalHistory]);

  useEffect(() => {
    if (chatId || historyKey) return;
    setMessages(projectWebuiThreadMessages(historical));
  }, [chatId, historical, historyKey, setMessages]);

  useLayoutEffect(() => {
    if (chatId) {
      const prev = prevChatIdForCacheRef.current;
      if (prev && prev !== chatId) {
        messageCacheRef.current.set(prev, displayMessages);
        skipLayoutCacheRef.current = true;
      }
      prevChatIdForCacheRef.current = chatId;
    } else {
      if (prevChatIdForCacheRef.current) {
        messageCacheRef.current.set(
          prevChatIdForCacheRef.current,
          displayMessages,
        );
        skipLayoutCacheRef.current = true;
      }
      prevChatIdForCacheRef.current = null;
    }
  }, [chatId, displayMessages]);

  // Persist thread to in-memory cache after paint so ``useKohakuStream``'s chat switch
  // ``useEffect`` reset has flushed; ``skipLayoutCacheRef`` drops the first run that still
  // sees the *previous* chat's ``messages`` (avoids stale rows leaking across sessions).
  useEffect(() => {
    if (!chatId) {
      return;
    }
    if (skipLayoutCacheRef.current) {
      skipLayoutCacheRef.current = false;
      return;
    }
    if (loading || historyAccessDenied) {
      return;
    }
    messageCacheRef.current.set(chatId, displayMessages);
    if (homeMode && historyKey) {
      onHomeProposals?.(historyKey, extractWorkProposals(displayMessages, historyKey, historyKey));
    }
  }, [chatId, displayMessages, historyAccessDenied, historyKey, homeMode, loading, onHomeProposals]);

  // The landing composer queues the first message while `new_chat` is in flight.
  // Only the chat created for that send may consume it; selecting another chat
  // while creation is pending must not leak the message there.
  useEffect(() => {
    if (!chatId || pendingFirstTargetChatId !== chatId) return;
    const pending = pendingFirstRef.current;
    if (!pending) {
      setPendingFirstTargetChatId(null);
      return;
    }
    pendingFirstRef.current = null;
    setPendingFirstTargetChatId(null);
    const submitted = send(pending.content, pending.images, pending.options);
    if (submitted && !submitted.sideChannel) {
      activeViewportTurnByChatIdRef.current.set(chatId, submitted.turnId);
      setSubmittedViewportTurnId(submitted.turnId);
    }
    setBooting(false);
  }, [chatId, pendingFirstTargetChatId, send]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const commands = await listSlashCommands(getToken());
        if (!cancelled) setSlashCommands(commands);
      } catch {
        if (!cancelled) setSlashCommands([]);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [getToken]);

  const handleWelcomeSend = useCallback(
    async (content: string, images?: SendAttachment[], options?: SendOptions) => {
      if (booting) return false;
      setBooting(true);
      const snapshot = loadComposerDraft({
        namespace: draftNamespace,
        key: emptyDraftKey ?? NEW_CHAT_DRAFT_KEY,
        persist: false,
      });
      pendingFirstRef.current = { content, images, options };
      setPendingFirstTargetChatId(null);
      setFullSetupError(null);
      const startFull = draftAccessMode === "full"
        && (!isMobileRuntimeActive() || mobileOwnerCapability());
      const effectiveHarness = homeMode ? "native" : activeHarness;
      const createOptions = effectiveHarness === "claude_sdk" || reasoningEffort || startFull
        ? {
            ...(effectiveHarness === "claude_sdk" ? { harness: effectiveHarness } : {}),
            ...(reasoningEffort ? { reasoningEffort } : {}),
            ...(startFull ? { fullAccess: true } : {}),
          }
        : undefined;
      let newId: string | null | undefined;
      try {
        newId = await (createOptions
          ? onCreateChat?.(workspaceScope, content, localModelPreset, createOptions)
          : onCreateChat?.(workspaceScope, content, localModelPreset));
      } catch (error) {
        // Full could not be applied. The message stays in the composer so it
        // can be sent again, in Full after a retry or in Sandbox.
        const reason = error instanceof FullAccessSetupError ? error.reason : null;
        const fallback = t("workspace.permissionV2.fullSetupFailed", {
          defaultValue: "Full access could not be turned on. Try again, or start in Sandbox.",
        });
        setFullSetupError(reason
          ? t(`workspace.permissionV2.unavailableReasons.${reason}`, { defaultValue: fallback })
          : fallback);
        newId = null;
      }
      if (!newId) {
        pendingFirstRef.current = null;
        setPendingFirstTargetChatId(null);
        setBooting(false);
        return false;
      }
      setDraftHarness("native");
      setDraftAccessMode("restricted");
      const attachedPreset = typeof client.getAttachedModelPreset === "function"
        ? client.getAttachedModelPreset(newId)
        : undefined;
      const attachedEffort = typeof client.getAttachedReasoningEffort === "function"
        ? client.getAttachedReasoningEffort(newId)
        : undefined;
      const presetAlreadyApplied = !localModelPreset || attachedPreset === localModelPreset;
      const effortAlreadyApplied = !reasoningEffort || attachedEffort === reasoningEffort;
      if (reasoningEffort && !(presetAlreadyApplied && effortAlreadyApplied)) {
        try {
          await client.sendSystemCommand(newId, modelReasoningCommand(activeModelPreset, reasoningEffort));
          setLocalReasoning({ chatId: newId, preset: activeModelPreset, effort: reasoningEffort });
        } catch {
          setReasoningUpdate({ chatId: newId, pending: false });
          handoffComposerDraft(draftNamespace, `websocket:${newId}`, snapshot, content);
          setPendingFullDraft({ chatId: newId, text: content });
          pendingFirstRef.current = null;
          setBooting(false);
          return false;
        }
      } else if (reasoningEffort) {
        setLocalReasoning({ chatId: newId, preset: activeModelPreset, effort: reasoningEffort });
      } else if (localModelPreset && !presetAlreadyApplied) {
        await client.sendSystemCommand(newId, `/model ${localModelPreset}`).catch(() => {});
      }
      setPendingFirstTargetChatId(newId);
      return true;
    },
    [activeHarness, activeModelPreset, booting, client, draftAccessMode, draftNamespace, emptyDraftKey, homeMode, localModelPreset, onCreateChat, reasoningEffort, t, workspaceScope],
  );

  const awaitNextTurnSettings = useCallback(async (): Promise<void> => {
    if (!chatId) return;
    try {
      await nextTurnTrackerRef.current.pending(chatId);
    } catch (error) {
      const reason = error instanceof Error ? error.message : "next_turn_setting_failed";
      setNextTurnSettingsError(reason);
      throw error;
    }
  }, [chatId]);

  const submitWithNextTurnSettings = useCallback((
    chat: string,
    submit: () => ReturnType<typeof send>,
  ): ReturnType<typeof send> | Promise<ReturnType<typeof send>> => {
    const tracker = nextTurnTrackerRef.current;
    if (!tracker.hasPending(chat)) return submit();
    // Order admission behind the latest setting acknowledgement. Stop and
    // Steer never reach this path: they address the admitted turn directly.
    return tracker.pending(chat).then(submit).catch((error: unknown) => {
      const reason = error instanceof Error ? error.message : "next_turn_setting_failed";
      setNextTurnSettingsError(reason);
      // Never admit under the previous folder/model: the draft or queued row
      // stays exactly as it was until the user retries. `null` means "not sent"
      // for both the editor and a queued row.
      return null;
    });
  }, []);

  const handleThreadSend = useCallback(
    (content: string, images?: SendAttachment[], options?: SendOptions) => {
      if (options?.continueActiveTurn) {
        // Steer addresses the admitted turn immediately; it never waits for a
        // next-turn setting acknowledgement.
        if (!canonicalRunTurnId) return null;
        options = { ...options, steerTargetTurnId: canonicalRunTurnId };
      }
      setFallbackModelName(null);
      const submit = () => send(content, images, options);
      const settleSubmitted = (submitted: ReturnType<typeof send>) => {
        if (submitted && viewingHistoricalWindow) {
          void goToLatest();
        }
        if (
          chatId
          && submitted
          && !submitted.sideChannel
          && options?.continueActiveTurn !== true
        ) {
          if (workspaceAccessRequest) {
            pendingRecoveryResolveRef.current = null;
            pendingRecoveryInvalidationRef.current = {
              kind: "input",
              chatId,
              turnId: submitted.turnId,
              requestId: workspaceAccessRequest.access_request_id,
              revision: workspaceAccessRequest.revision,
            };
            markWorkspaceAccessRequestStale();
          }
          activeViewportTurnByChatIdRef.current.set(chatId, submitted.turnId);
          setSubmittedViewportTurnId(submitted.turnId);
        }
        return submitted;
      };
      const isStopCommand = content.trim() === "/stop" && !(images && images.length > 0);
      const waitForNextTurnSettings = (
        Boolean(chatId)
        && options?.continueActiveTurn !== true
        && !isStopCommand
      );
      const outcome = waitForNextTurnSettings && chatId
        ? submitWithNextTurnSettings(chatId, submit)
        : submit();
      if (outcome instanceof Promise) {
        return outcome.then((submitted) => {
          const settled = settleSubmitted(submitted);
          return settled !== null;
        });
      }
      return settleSubmitted(outcome);
    },
    [canonicalRunTurnId, chatId, goToLatest, markWorkspaceAccessRequestStale, pendingRecoveryInvalidationRef,
      pendingRecoveryResolveRef, send, submitWithNextTurnSettings, viewingHistoricalWindow,
      workspaceAccessRequest],
  );

  const retryingMessageRef = useRef<string | null>(null);
  const lastMessage = viewportMessages.at(-1);
  const retryMessage = lastMessage?.role === "user" && lastMessage.retryableText
    && lastMessage.deliveryStatus === "failed" && lastMessage.deliveryErrorKind === "turn_rejected"
    && chatId && connectionOpen && !turnActive && !hasUnknownMessageSend && !historyAccessDenied
    && !viewingHistoricalWindow && !recoveryNeedsDecision && !reasoningPending && !modelBadge.needsSetup
    && workspacePermissions?.state !== "retiring"
    ? lastMessage : null;
  const handleRetryMessage = useCallback(async () => {
    if (!retryMessage || retryingMessageRef.current === retryMessage.id) return;
    retryingMessageRef.current = retryMessage.id;
    const result = handleThreadSend(retryMessage.content);
    const submitted = result instanceof Promise ? await result : result;
    // A second tap can arrive before React removes the original button.
    if (!submitted) {
      if (retryingMessageRef.current === retryMessage.id) retryingMessageRef.current = null;
    } else if (nextTurnChatIdRef.current === chatId) {
      setMessages((rows) => rows.filter((row) => row.id !== retryMessage.id));
    }
  }, [chatId, handleThreadSend, retryMessage, setMessages]);

  const handleAdmissionRejectedPromptRestored = useCallback((turnId: string) => {
    setMessages((prev) => prev.filter(
      (message) => !(message.role === "user" && message.turnId === turnId),
    ));
    dismissStreamError();
  }, [dismissStreamError, setMessages]);

  const handleWorkspaceScopeChange = useCallback((scope: WorkspaceScopePayload) => {
    if (turnActive && chatId) {
      const ownerChatId = chatId;
      // The running turn keeps folder A. Persist B for the next turn through
      // the detached preference owner; do not touch A's recovery card, Stop,
      // Steer target, or the active scope projection.
      setNextTurnScopeOverride(scope);
      setNextTurnSettingsError(null);
      const rawOperation = client.setNextTurnWorkspaceScope(ownerChatId, scope);
      const seq = trackNextTurnSetting(ownerChatId, "workspace", rawOperation);
      void rawOperation
        .then((ack) => {
          if (
            nextTurnChatIdRef.current !== ownerChatId
            || !nextTurnSettings.isCurrent(ownerChatId, "workspace", seq)
          ) {
            return;
          }
          if (ack.next_workspace_scope) {
            setNextTurnScopeOverride(ack.next_workspace_scope);
          }
        })
        .catch((error: unknown) => {
          if (
            nextTurnChatIdRef.current !== ownerChatId
            || !nextTurnSettings.isCurrent(ownerChatId, "workspace", seq)
          ) {
            return;
          }
          const reason = error instanceof Error ? error.message : "workspace_scope_rejected";
          // Restore the confirmed display; the draft and queue are untouched.
          setNextTurnScopeOverride(null);
          setNextTurnSettingsError(reason);
        });
      return;
    }
    if (workspaceAccessRequest && chatId) {
      pendingRecoveryResolveRef.current = null;
      pendingRecoveryInvalidationRef.current = {
        kind: "focus",
        chatId,
        requestId: workspaceAccessRequest.access_request_id,
        revision: workspaceAccessRequest.revision,
      };
      markWorkspaceAccessRequestStale();
    }
    onWorkspaceScopeChange?.(scope);
  }, [chatId, client, markWorkspaceAccessRequestStale, nextTurnSettings, onWorkspaceScopeChange,
    pendingRecoveryInvalidationRef, pendingRecoveryResolveRef, trackNextTurnSetting,
    turnActive, workspaceAccessRequest]);

  const mutateWorkspaceAccessMode = useCallback(async (mode: WorkspaceAccessMode, retryRetirement = false) => {
    const ownerChatId = chatId;
    if (!ownerChatId) throw new Error("session_required");
    // Reuse the live projection when it already describes this chat. The
    // pre-read exists only to obtain the runtime id, revision and source
    // token, and the server re-validates all three before any effect.
    const current = workspacePermissions ?? await refreshWorkspacePermissions();
    if (!workspacePermissions) markWorkspacePermissionsStale();
    if (permissionOwnerChatIdRef.current !== ownerChatId) return;
    if (!current) throw new Error("permission_state_unavailable");
    if (retryRetirement && (current.mode !== "full" || current.state !== "retiring")) {
      updateWorkspacePermissions(current);
      return;
    }
    if (mode === "full" && current.mode !== "full" && (
      current.mode !== "restricted"
      || current.state !== "active"
      || !current.can_enable_full
    )) {
      updateWorkspacePermissions(current);
      throw new Error(current.full_access_unavailable_reason ?? "permission_state_changed");
    }
    try {
      const prepared = mode === "full"
        ? await prepareWorkspaceFullAccess(client, ownerChatId, current.source_token)
        : null;
      if (prepared && permissionOwnerChatIdRef.current !== ownerChatId) return;
      const result = await setWorkspaceAccessMode(client, {
        chat_id: ownerChatId,
        mode,
        expected_runtime_id: current.runtime_id,
        expected_permission_revision: current.revision,
        source_token: current.source_token,
        ...(prepared?.full_confirmation_id
          ? { full_confirmation_id: prepared.full_confirmation_id }
          : {}),
      });
      if (permissionOwnerChatIdRef.current !== ownerChatId) return;
      updateWorkspacePermissions(result.workspace_permissions);
      onWorkspaceScopeAcknowledged?.(result.workspace_scope);
      void refreshWorkspaceAccessRequest().catch(() => null);
    } catch (reason) {
      if (reason instanceof WorkspaceModeConflictError) {
        if (permissionOwnerChatIdRef.current === ownerChatId) {
          updateWorkspacePermissions(reason.conflict.workspace_permissions);
          onWorkspaceScopeAcknowledged?.(reason.conflict.workspace_scope);
          void refreshWorkspaceAccessRequest().catch(() => null);
          return;
        }
      }
      throw reason;
    }
  }, [
    chatId,
    client,
    markWorkspacePermissionsStale,
    onWorkspaceScopeAcknowledged,
    refreshWorkspaceAccessRequest,
    refreshWorkspacePermissions,
    updateWorkspacePermissions,
    workspacePermissions,
  ]);

  const handleWorkspaceAccessModeChange = useCallback((mode: WorkspaceAccessMode) => {
    return mutateWorkspaceAccessMode(mode);
  }, [mutateWorkspaceAccessMode]);

  const retryWorkspaceRestricted = useCallback(() => {
    return mutateWorkspaceAccessMode("restricted", true);
  }, [mutateWorkspaceAccessMode]);

  const handleOpenFilePreview = useCallback((path: string) => {
    if (!historyKey) return;
    openInspectorTab(`file:${path}`);
    setInspectorCollapsed(false);
  }, [historyKey, openInspectorTab]);

  const handleOpenSessionActivity = useCallback((view: SessionActivityView, processId?: string) => {
    const parentKey = view === "processes" ? processSessionKey : historyKey;
    if (!parentKey || historyAccessDenied) return;
    openInspectorTab(view === "processes" && processId ? `process:${processId}` : view);
    setInspectorCollapsed(false);
  }, [historyAccessDenied, historyKey, openInspectorTab, processSessionKey]);

  const handleRevealFileChange = useCallback((path: string) => {
    if (!historyKey || historyAccessDenied) return;
    openInspectorTab("changes", { reveal: { file: path } });
    setInspectorCollapsed(false);
  }, [historyAccessDenied, historyKey, openInspectorTab]);

  // The whole-session rail loads bounded prompt summaries on demand and
  // reveals unloaded prompts by identity without clobbering the current view.
  const handleNeedSessionTurns = useCallback(() => {
    if (!historyKey) return;
    void loadTurnIndex();
  }, [historyKey, loadTurnIndex]);

  const handleLoadMorePrompts = useCallback(() => {
    if (!historyKey) return;
    void loadMorePromptIndex();
  }, [historyKey, loadMorePromptIndex]);

  const handleRevealPrompt = useCallback((target: RevealPromptTarget) => {
    if (!historyKey) return;
    void revealPrompt(target);
  }, [historyKey, revealPrompt]);

  const handleRetryReveal = useCallback(() => {
    if (!historyKey || !pendingReveal) return;
    void revealPrompt({
      promptId: pendingReveal.promptId,
      locator: pendingReveal.locator ?? null,
      cursor: pendingReveal.cursor ?? null,
    });
  }, [historyKey, pendingReveal, revealPrompt]);

  const handleDismissRevealError = useCallback(() => {
    clearPendingReveal();
  }, [clearPendingReveal]);

  const handleGoToLatest = useCallback(() => {
    if (!historyKey) return Promise.resolve(false);
    return goToLatest();
  }, [goToLatest, historyKey]);

  const handleJumpToTurn = useCallback((cursor: string) => {
    if (!historyKey || !cursor) return;
    void loadTurnAt(cursor);
  }, [historyKey, loadTurnAt]);

  const openFilePaths = useMemo(
    () => openInspectorEntries
      .filter(({ key }) => key.startsWith("file:"))
      .map(({ key }) => key.slice("file:".length)),
    [openInspectorEntries],
  );
  useEffect(() => {
    const seen = filePreviewEditKeysRef.current;
    const open = new Set(openFilePaths);
    for (const path of [...seen.keys()]) {
      if (!open.has(path)) seen.delete(path);
    }
    const normalize = (value: string) => value.replace(/\\/g, "/");
    const bumped = new Set<string>();
    for (const path of openFilePaths) {
      const target = normalize(path);
      let editKeys = seen.get(path);
      if (!editKeys) {
        editKeys = new Set();
        seen.set(path, editKeys);
      }
      for (const message of messages) {
        for (const edit of message.fileEdits ?? []) {
          if (edit.status !== "done" || edit.pending) continue;
          const candidate = normalize(edit.absolute_path || edit.path);
          const samePath = candidate === target
            || candidate.endsWith(`/${target}`)
            || target.endsWith(`/${candidate}`);
          const editKey = `${edit.call_id}|${candidate}|${edit.status}`;
          if (!samePath || editKeys.has(editKey)) continue;
          editKeys.add(editKey);
          bumped.add(path);
        }
      }
    }
    setFilePreviewRefreshKeys((current) => {
      const next: Record<string, number> = {};
      for (const path of openFilePaths) next[path] = (current[path] ?? 0) + (bumped.has(path) ? 1 : 0);
      const same = Object.keys(next).length === Object.keys(current).length
        && Object.entries(next).every(([path, value]) => current[path] === value);
      return same ? current : next;
    });
  }, [messages, openFilePaths]);

  const handleCloseBrowserView = useCallback(() => {
    setInteractiveView(null);
    closeInspectorTab("browser");
    if (historyKey && typeof client.closeBrowserView === "function") {
      client.closeBrowserView(historyKey);
    }
  }, [client, closeInspectorTab, historyKey]);

  const handleToggleBrowserInspector = useCallback(() => {
    if (inspectorTab === "browser" && !inspectorCollapsed) {
      closeInspectorTab("browser");
      return;
    }
    if (browserViewId) {
      setMinimizedBrowserViews((prev) => {
        if (!prev.has(browserViewId)) return prev;
        const next = new Set(prev);
        next.delete(browserViewId);
        return next;
      });
    }
    openInspectorTab("browser");
    setInspectorCollapsed(false);
  }, [browserViewId, closeInspectorTab, inspectorCollapsed, inspectorTab, openInspectorTab]);

  const hasSessionProcesses = !!processControls?.processes.length;

  const handleForkFromMessage = useCallback(
    async (beforeUserIndex: number) => {
      if (!chatId || !onForkChat) return;
      const forkedChatId = await onForkChat(chatId, beforeUserIndex);
      if (!forkedChatId) return;
      messageCacheRef.current.delete(forkedChatId);
      pendingCanonicalHydrateRef.current.delete(forkedChatId);
    },
    [chatId, onForkChat],
  );

  const { all: sessionArtifactsState, panel: artifactPanel } = useArtifactBrowser(
    Boolean(historyKey) && !historyAccessDenied,
    token,
    historyKey ?? null,
    turnActive ? "running" : "idle",
    openInspectorEntries.some(entry => entry.key === "artifacts"),
  );
  const hasSessionArtifacts = sessionArtifactsState.total > 0 || sessionArtifactsState.artifacts.length > 0;
  const hasSessionSubagents = Boolean(summaryData?.subagents?.length);
  const hasSessionFiles = Boolean(summaryData?.files?.records.size);
  const handleToggleInspectorPanel = useCallback(() => {
    if (inspectorOpen) {
      setInspectorCollapsed(true);
      return;
    }
    if (inspectorTab !== null) {
      setInspectorCollapsed(false);
      return;
    }
    if (hasSessionProcesses) {
      handleOpenSessionActivity("processes");
      return;
    }
    if (hasSessionArtifacts) {
      handleOpenSessionActivity("artifacts");
      return;
    }
    if (hasSessionSubagents) {
      handleOpenSessionActivity("subagents");
      return;
    }
    if (hasSessionFiles) {
      handleOpenSessionActivity("changes");
      return;
    }
    if (!historyKey) return;
    handleOpenSessionActivity("artifacts");
  }, [
    handleOpenSessionActivity,
    hasSessionArtifacts,
    hasSessionFiles,
    hasSessionProcesses,
    hasSessionSubagents,
    historyKey,
    inspectorOpen,
    inspectorTab,
  ]);
  const awaitingFirstMessage = Boolean(
    pendingFirstRef.current && (booting || (chatId && pendingFirstTargetChatId === chatId)),
  );
  const effectiveChatPaneWidth =
    chatPaneWidth > 0
      ? chatPaneWidth
      : shellWidth > 0
        ? Math.max(0, shellWidth - (inspectorOpen && inspectorDocked ? 440 : 0))
        : 0;
  // The header button is available whenever a session exists, at every width (plan D6): it
  // opens the summary menu. A pane with room for the right rail beside the message column
  // (moving the column left on laptop-sized panes) shows the card, and the button toggles it.
  const columnLayout = threadColumnLayout(
    effectiveChatPaneWidth,
    inspectorOpen && inspectorDocked ? MIN_DOCKED_CHAT_WIDTH : undefined,
    Boolean(homeMode && homeWorkRail),
    !hidePromptRail,
  );
  const sessionSummaryAvailable = Boolean(historyKey);
  const sessionSummaryGutterAvailable = sessionSummaryAvailable
    && !isMobileShell()
    && columnLayout.railFits
    && !inspectorModal;
  // With no explicit choice the card shows wherever it fits.
  const sessionSummaryVisible = sessionSummaryGutterAvailable && (
    sessionSummaryPreference === null || sessionSummaryPreference === "shown"
  );
  const showHomeWorkInSummary = Boolean(homeMode && homeWorkRail && sessionSummaryGutterAvailable);

  const composer = (
    <>
      {recoveryState ? (
        <RecoveryNotice
          state={recoveryState}
          onContinue={continueRecovery}
          onDismiss={dismissRecovery}
        />
      ) : null}
      {streamError && !hasInlineDeliveryError(messages, streamError) ? (
        <StreamErrorNotice
          error={streamError}
          onDismiss={dismissStreamError}
        />
      ) : null}
      {stopFeedback ? (
        <p role="status" className="mx-0 mb-1.5 px-3 py-1.5 text-xs text-muted-foreground sm:mx-4">
          {stopFeedback}
        </p>
      ) : null}
      {stopNotice ? (
        <div role="alert" className="mx-0 mb-1.5 flex flex-wrap items-center gap-2 rounded-control border border-destructive/25 bg-destructive/5 px-3 py-2 text-xs text-destructive sm:mx-4">
          <span className="min-w-0 flex-1">
            {stopNotice === "stale_target"
              ? t("thread.stop.targetChanged", {
                  defaultValue: "The owned-work snapshot changed. Refresh status, then click Stop again.",
                })
              : t("thread.stop.unavailable", {
                  defaultValue: "Stop is unavailable until the current owned-work identity can be verified.",
                })}
          </span>
          <button
            type="button"
            className="shrink-0 rounded px-2 py-1 font-medium underline underline-offset-2"
            onClick={refreshStopState}
          >
            {t("thread.stop.refresh", { defaultValue: "Refresh status" })}
          </button>
          <button
            type="button"
            className="shrink-0 rounded px-2 py-1"
            aria-label={t("thread.stop.dismiss", { defaultValue: "Dismiss Stop status" })}
            onClick={dismissStopNotice}
          >
            ×
          </button>
        </div>
      ) : null}
      {delegatedChildrenError ? (
        <p role="status" className="mx-0 mb-1.5 rounded-control border border-border/60 bg-muted/20 px-3 py-2 text-xs text-muted-foreground sm:mx-4">
          {t("thread.delegatedChild.refreshRequired", {
            defaultValue: "Delegated activity could not be fully verified. Refresh the conversation to update task status.",
          })}
        </p>
      ) : null}
      {childHistoryError ? (
        <p role="alert" className="mx-0 mb-1.5 rounded-control border border-destructive/25 bg-destructive/5 px-3 py-2 text-xs text-destructive sm:mx-4">
          {childHistoryError}
        </p>
      ) : null}
      {session || historyKey ? (
        <>
        {Object.entries(externalApprovals).map(([approvalId, approval]) => {
          if (!chatId || dismissedRootApprovalIds.includes(approvalId)) return null;
          const child = currentDelegatedChildren.find((row) => row.child_id === approval.childId);
          const decide = (decision: ApprovalDecisionPayload["decision"]) => {
            const identity = {
              session_key: approval.session_key,
              session_incarnation: approval.session_incarnation,
              run_id: approval.run_id,
              generation: approval.generation,
              effect_id: approval.effect_id,
            };
            void client.sendLiveApprovalDecision(chatId, {
              approval_id: approvalId, decision, ...identity,
            }).then((turnId) => {
              if (turnId) pendingRootApprovalRef.current = { turnId, approvalId };
            }).catch(() => setRootApprovalResetSignal((count) => count + 1));
          };
          return (
            <ApprovalRequestCard
              key={approvalId}
              summary={child?.task_label ? `${child.task_label} — ${approval.summary}` : approval.summary}
              command={approval.command}
              approvalId={approvalId}
              busy={!connectionOpen}
              resetSignal={rootApprovalResetSignal}
              saveExclusionCommand={approval.save_exclusion_command ?? undefined}
              onApprove={() => decide("approve")}
              onApproveAndSave={() => decide("approve_and_save")}
              onCancel={() => decide("deny")}
            />
          );
        })}
        {riskyApproval ? (
          <ApprovalRequestCard
            summary={riskyApproval.summary}
            approvalId={riskyApproval.approvalId}
            busy={turnActive || booting}
            resetSignal={rootApprovalResetSignal}
            saveExclusionCommand={riskyApproval.save_exclusion_command}
            onApprove={() => submitRootApprovalDecision("approve")}
            onApproveAndSave={() => submitRootApprovalDecision("approve_and_save")}
            onCancel={() => submitRootApprovalDecision("deny")}
          />
        ) : null}
        {childApprovalPrompts.map((prompt) => {
          const taskLabel = prompt.child.task_label?.trim() || prompt.child.profile || "Delegated task";
          const requestLabel = t("thread.delegatedChild.approvalFor", {
            defaultValue: "Approval for {{task}}",
            task: taskLabel,
          });
          const description = prompt.status === "loading"
            ? t("thread.delegatedChild.verifyingApproval", {
                defaultValue: "Verifying this exact child request…",
              })
            : prompt.status === "unavailable"
              ? t("thread.delegatedChild.approvalUnavailable", {
                  defaultValue: "Approval details could not be verified. Refresh the parent chat before deciding.",
                })
              : undefined;
          return (
            <ApprovalRequestCard
              key={`${prompt.child.child_id}:${prompt.approvalId ?? prompt.requestKey}`}
              summary={prompt.summary || taskLabel}
              approvalId={prompt.status === "ready" ? prompt.approvalId : null}
              saveExclusionCommand={prompt.saveExclusionCommand}
              requestLabel={requestLabel}
              contextLabel={t("thread.delegatedChild.approvalTask", {
                defaultValue: "Delegated task: {{task}}",
                task: taskLabel,
              })}
              description={description}
              busy={
                prompt.status !== "ready"
                || pendingChildApprovalIds.has(prompt.approvalId ?? "")
                || !messagesReady
                || !delegatedStatusAvailable
                || !delegatedChildHasValidAncestry(
                  prompt.child,
                  currentDelegatedChildren,
                  historyKey ?? "",
                  stopTarget?.source ?? historyStopTarget?.source ?? null,
                )
              }
              onApprove={() => submitChildApprovalDecision(prompt, "approve")}
              onApproveAndSave={() => submitChildApprovalDecision(prompt, "approve_and_save")}
              onCancel={() => submitChildApprovalDecision(prompt, "deny")}
            />
          );
        })}
        {workspaceAccessRequest ? (
          <FolderAccessRequestCard
            chatId={chatId}
            request={workspaceAccessRequest}
            requestLoading={workspaceAccessRequestLoading}
            requestRefreshFailed={workspaceAccessRequestError}
            busy={
              (turnActive && runState?.state !== "waiting_approval")
              || hasUnknownMessageSend
              || workspaceScopeDisabled
            }
            workspaces={workspaces}
            onUpdateRequest={updateWorkspaceAccessRequest}
            workspacePermissions={workspacePermissions}
            workspacePermissionsLoading={workspacePermissionsLoading}
            workspacePermissionsError={workspacePermissionsError}
            onUpdateWorkspacePermissions={updateWorkspacePermissions}
            onRefreshWorkspacePermissions={refreshWorkspacePermissions}
            onRefreshRequest={refreshWorkspaceAccessRequest}
            onRetryRequestRefresh={async () => {
              await Promise.all([
                refreshWorkspaceAccessRequest(),
                onRefreshWorkspaces?.(),
              ]);
            }}
            onApplyWorkspaceScope={(scope) => onWorkspaceScopeAcknowledged?.(scope)}
            onResolveStarted={startRecoveryResolve}
            onResolveResult={settleRecoveryResolve}
            onRefreshWorkspaces={onRefreshWorkspaces ?? (async () => {})}
            onPickFolder={workspaceControls?.can_pick_folder ? pickWorkspaceFolder : undefined}
          />
        ) : null}
        </>
      ) : (
        <>
        {fullSetupError ? (
          <div className="mx-auto mb-1.5 w-full max-w-[58rem] px-2.5">
            <div
              role="alert"
              className="flex items-start justify-between gap-2 rounded-md border border-destructive/35 bg-destructive/8 px-2.5 py-1.5 text-[11.5px] font-medium text-destructive"
            >
              <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{fullSetupError}</span>
              <button
                type="button"
                aria-label={t("thread.composer.reattachDismiss", { defaultValue: "Dismiss" })}
                onClick={() => setFullSetupError(null)}
                className="grid h-4 w-4 shrink-0 place-items-center rounded text-destructive/80 hover:bg-destructive/15 hover:text-destructive"
              >
                <X className="h-3 w-3" aria-hidden />
              </button>
            </div>
          </div>
        ) : null}
        </>
      )}
      {sessionQuestions}
      {processControls?.processes.length ? (
        <SessionProcessStrip
          processes={processControls.processes}
          onOpenAll={() => handleOpenSessionActivity("processes")}
          onOpenProcess={(processId) => handleOpenSessionActivity("processes", processId)}
        />
      ) : null}
      <ThreadComposer
        aboveInput={homeMode
          ? (showHomeWorkInSummary && sessionSummaryVisible ? null : liveWorkStrip)
          : !session && !historyKey && !openingConversation
          && (!isMobileRuntimeActive() || mobileOwnerCapability()) ? (
          <HarnessControl
            value={activeHarness}
            claudeAvailable={claudeAvailable}
            disabled={booting}
            onChange={setDraftHarness}
          />
        ) : null}
        homeMode={homeMode}
        homeDraft={homeMode ? homeDraft : undefined}
        onClearHome={homeRevision === undefined ? undefined : () => setClearRequest({ revision: homeRevision })}
        onSend={session || historyKey ? handleThreadSend : handleWelcomeSend}
        onJoinQueuedAttempt={session || historyKey ? joinQueuedAttempt : undefined}
        onConsumeQueuedAttempt={session || historyKey ? consumeQueuedAttempt : undefined}
        transcriptUserTurnIds={transcriptUserTurnIds}
        admissionRejectedTurn={session || historyKey ? admissionRejectedTurn : undefined}
        onAdmissionRejectedPromptRestored={
          session || historyKey ? handleAdmissionRejectedPromptRestored : undefined
        }
        disabled={
          session || historyKey
            ? historyAccessDenied
            : (openingConversation || booting)
        }
        newTurnBlocked={session || historyKey ? (!chatId || reasoningPending) : false}
        steerDisabled={session || historyKey
          ? (!connectionOpen || !canonicalRunTurnId
            || (runState === undefined ? claudeChat : !runState?.can_steer))
          : false}
        inputAriaLabel={composerInputAriaLabel}
        isStreaming={turnActive}
        queueCompletionTurnId={session || historyKey ? queueCompletionTurnId : null}
        automaticQueueSendBlocked={hasUnknownMessageSend || !connectionOpen}
        stopAvailable={session || historyKey ? hasOwnedWork : false}
        stopDisabled={
          session || historyKey
            ? (historyAccessDenied || !stopCanBeSent || (delegatedChildrenLoading && !stopTarget))
            : false
        }
        stopPending={session || historyKey ? stopPending : false}
        draftAccessMode={draftAccessMode}
        onDraftAccessModeChange={
          session || historyKey || (isMobileRuntimeActive() && !mobileOwnerCapability())
            ? undefined
            : (mode) => {
                setFullSetupError(null);
                setDraftAccessMode(mode);
              }
        }
        placeholder={
          session || historyKey
            ? (composerVariant === "hero"
              ? t("thread.composer.placeholderHero")
              : t("thread.composer.placeholderThread"))
            : (booting
              ? t("thread.composer.placeholderOpening")
              : t(openingConversation
                ? "thread.composer.placeholderThread"
                : "thread.composer.placeholderHero"))
        }
        modelLabel={modelBadgeLabel}
        modelDetail={modelBadge.model}
        modelPreset={activeModelPreset}
        modelPresets={modelPresetOptions}
        onModelPresetChange={
          session || historyKey
            ? (chatId ? handleModelPresetChange : undefined)
            : handleModelPresetChange
        }
        modelReasoning={
          session || historyKey
            ? (chatId ? modelReasoning : undefined)
            : modelReasoning
        }
        modelProvider={modelBadge.provider}
        modelProviderLabel={modelBadge.providerLabel}
        modelNeedsSetup={modelBadge.needsSetup}
        fallbackModelName={fallbackModelName}
        onModelBadgeClick={modelBadge.needsSetup ? onOpenModelSettings : undefined}
        onManageModels={
          isMobileRuntimeActive() && !mobileOwnerCapability() ? undefined : onOpenModelSettings
        }
        contextUsage={composerContextUsage}
        hasConfiguredModel={hasConfiguredModel}
        recentRoundUsage={composerRoundUsage}
        variant={composerVariant}
        slashCommands={availableSlashCommands}
        cliApps={cliApps}
        mcpPresets={mcpPresets}
        sessions={mentionSessions}
        skills={skills}
        onStop={session || historyKey ? stop : undefined}
        surfaceRef={session || historyKey ? undefined : composerSurfaceRef}
        onTranscribeAudio={transcribeAudio}
        goalState={currentGoalState}
        workspaceScope={workspaceScope}
        workspaceControlsHidden={
          session || historyKey ? !chatId : openingConversation
        }
        workspaceDefaultScope={workspaceDefaultScope}
        workspaceControls={workspaceControls}
        workspaces={workspaces}
        onRefreshWorkspaces={onRefreshWorkspaces}
        workspaceScopeDisabled={workspaceScopeDisabled || hasUnknownMessageSend}
        workspaceLocked={workspaceLocked}
        nextWorkspaceScope={workspaceLocked ? null : nextWorkspaceScope}
        nextTurnSettingsPending={workspaceNextTurnPending}
        nextTurnSettingsError={nextTurnSettingsError}
        onDismissNextTurnSettingsError={() => setNextTurnSettingsError(null)}
        onBeforeNewTurnSend={session || historyKey ? awaitNextTurnSettings : undefined}
        workspaceAccessModeUnknownBlocked={hasUnknownMessageSend}
        workspaceError={workspaceError}
        onDismissWorkspaceError={onDismissWorkspaceError}
        onPickWorkspaceFolder={
          workspaceControls?.can_pick_folder ? pickWorkspaceFolder : undefined
        }
        onWorkspaceScopeChange={handleWorkspaceScopeChange}
        workspacePermissions={session || historyKey ? workspacePermissions : null}
        workspacePermissionsLoading={
          session || historyKey ? (workspacePermissionsLoading || awaitingFirstMessage) : false
        }
        workspacePermissionsError={session || historyKey ? workspacePermissionsError : false}
        persistentWorkspaceChat={Boolean((session || historyKey) && chatId)}
        onWorkspaceAccessModeChange={
          session || historyKey ? handleWorkspaceAccessModeChange : undefined
        }
        onRetryWorkspaceRestricted={
          session || historyKey ? retryWorkspaceRestricted : undefined
        }
        initialDraft={
          (session || historyKey) && pendingFullDraft?.chatId === chatId
            ? pendingFullDraft.text
            : null
        }
        onInitialDraftConsumed={
          session || historyKey
            ? () => {
                clearComposerDraftsForSession(draftNamespace, emptyDraftKey ?? NEW_CHAT_DRAFT_KEY);
                setPendingFullDraft((current) => (
                  current?.chatId === chatId ? null : current
                ));
              }
            : undefined
        }
        pendingQueueKey={session || historyKey ? chatId : null}
        draftKey={session || historyKey ? (historyKey ?? chatId) : emptyDraftKey}
        draftNamespace={draftNamespace}
        draftRevoked={Boolean((session || historyKey) && historyAccessDenied)}
        draftIncarnation={session || historyKey ? sessionIncarnation : null}
        transcriptionProvider={settingsSnapshot?.transcription?.provider}
        ingressLimits={ingressLimits}
        quotedContext={quotedContext}
        sessionArtifacts={sessionArtifactsState.artifacts}
        referencedArtifacts={referencedArtifacts}
        onReferenceArtifact={handleReferenceArtifact}
        focusRequest={composerFocusSignal}
        onQuotedContextChange={setQuotedContext}
        onRemoveReferencedArtifact={handleRemoveReferencedArtifact}
        onClearReferencedArtifacts={handleClearReferencedArtifacts}
      />
    </>
  );

  const emptyState = historyAccessDenied ? (
    <div role="status" className="text-sm text-muted-foreground">
      {t("thread.conversationUnavailable", { defaultValue: "This conversation is unavailable." })}
    </div>
  ) : conversationLoading ? (
    awaitingFirstMessage ? null : (
      <div
        role="status"
        data-testid="conversation-loading-state"
        className="thread-column-insets w-full px-3 text-sm text-muted-foreground sm:pl-[var(--thread-column-start,1rem)] sm:pr-[var(--thread-column-end,1rem)]"
      >
        <div className="mx-auto flex w-full max-w-[46rem] flex-col gap-3 py-2">
          <div className="flex items-center gap-2">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-muted-foreground/70" aria-hidden />
            <span>{t("thread.loadingConversation")}</span>
          </div>
          <div aria-hidden className="animate-pulse space-y-2">
            <div className="ml-auto h-9 w-3/5 rounded-2xl bg-muted/65" />
            <div className="h-14 w-4/5 rounded-xl bg-muted/45" />
            <div className="h-9 w-2/5 rounded-2xl bg-muted/55" />
          </div>
        </div>
      </div>
    )
  ) : (
    <div className="flex w-full flex-col items-center text-center animate-in fade-in-0 slide-in-from-bottom-2 [animation-duration:220ms] motion-reduce:animate-none">
      <HeroGreeting text={t(heroGreetingKey)} />
    </div>
  );
  const canToggleInspector = Boolean(historyKey) || hasSessionProcesses || inspectorTab !== null;
  const generatedAssetsAction = canToggleInspector ? (
    <>
      {historyKey && !historyAccessDenied && desktopBrowserAvailable && desktopBrowserApi()?.open ? (
        <Button
          type="button" variant="ghost" size="icon"
          aria-label={t("thread.newTab.title", "New tab")}
          title={t("thread.newTab.title", "New tab")}
          className="host-no-drag size-8 shrink-0 rounded-full text-muted-foreground hover:text-foreground"
          onClick={() => { openInspectorTab("new"); setInspectorCollapsed(false); }}
        >
          <Plus className="size-4" aria-hidden />
        </Button>
      ) : null}
      {browserView ? (() => {
        const status = browserViewStatus(browserView);
        const dotClass = status === "working"
          ? "bg-emerald-500"
          : status === "paused"
            ? "bg-amber-500"
            : null;
        return (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label={t("thread.browser.open", "Browser")}
            aria-pressed={inspectorOpen && inspectorTab === "browser"}
            onClick={handleToggleBrowserInspector}
            className="host-no-drag relative h-8 w-8 shrink-0 rounded-full text-muted-foreground/85 hover:bg-accent/40 hover:text-foreground"
          >
            <Globe className="h-4 w-4" aria-hidden />
            {dotClass ? (
              <span
                aria-hidden
                data-testid="browser-header-status-dot"
                className={cn("absolute right-1.5 top-1.5 size-1.5 rounded-full", dotClass)}
              />
            ) : null}
          </Button>
        );
      })() : null}
      <Button
        type="button"
        variant="ghost"
        size="icon"
        aria-label={t("thread.inspector.toggle", { defaultValue: "Toggle side panel" })}
        aria-pressed={inspectorOpen}
        onClick={handleToggleInspectorPanel}
        className="host-no-drag h-8 w-8 shrink-0 rounded-full text-muted-foreground/85 hover:bg-accent/40 hover:text-foreground"
      >
        <PanelRight className="h-4 w-4" aria-hidden />
      </Button>
    </>
  ) : undefined;
  const sessionSummaryMenuOpen = sessionMenuOpen && sessionSummaryAvailable
    && !sessionSummaryGutterAvailable && (!sessionDrawer || (composerActive && !inspectorOpen));
  const setSessionSummaryChoice = (shown: boolean) => {
    const value = shown ? "shown" : "hidden";
    writeSessionSummaryPreference(value);
    setSessionSummaryPreference(value);
  };
  useLayoutEffect(() => {
    setSessionSummaryShown(sessionSummaryVisible || sessionSummaryMenuOpen);
  }, [sessionSummaryMenuOpen, sessionSummaryVisible]);
  useLayoutEffect(() => {
    setSessionMenuOpen(false);
    setResumePreview(false);
  }, [historyKey]);

  const showOverview = () => {
    setInspectorCollapsed(true);
    setSessionMenuOpen(true);
  };
  const toggleWorkspace = (open: boolean) => {
    if (!open) {
      setResumePreview(inspectorOpen);
      setInspectorCollapsed(true);
      setSessionMenuOpen(false);
    } else if (resumePreview && inspectorTab) {
      setInspectorCollapsed(false);
    } else {
      showOverview();
    }
  };
  const backFromWorkspace = () => {
    if (inspectorOpen && sessionMenuOpen) showOverview();
    else toggleWorkspace(false);
  };
  // Keep the card mounted while it animates closed. A session switch replaces
  // it outright instead, so it never shows one chat's data under another's key.
  const sessionSummaryPresence = useExitPresence(
    sessionSummaryVisible && historyKey ? historyKey : null,
  );
  const sessionSummaryRendered = sessionSummaryPresence.value !== null
    && sessionSummaryPresence.value === historyKey;
  const sessionSummaryOpen = sessionSummaryPresence.open;
  const sessionSummaryContainerRef = useRef<HTMLDivElement>(null);
  // Slot in the right rail, under the session summary, where the computer-use preview docks.
  const [computerUseDock, setComputerUseDock] = useState<HTMLDivElement | null>(null);
  useLayoutEffect(() => {
    if (sessionSummaryOpen) return;
    const container = sessionSummaryContainerRef.current;
    const inspectionReturn = inspectionReturnRef.current;
    if (inspectionReturn?.trigger && container?.contains(inspectionReturn.trigger)) {
      inspectionReturn.trigger = null;
    }
    if (releaseFocusWithin(container)) {
      sessionInfoTriggerRef.current?.focus({ preventScroll: true });
    }
  }, [sessionSummaryOpen]);
  const sessionSubagents = {
    entries: summaryData?.subagents ?? [],
    statusAvailable: connectionOpen && !delegatedChildrenError,
    onOpenHistory: handleOpenChildHistory,
  };
  const summaryHistoryPartial = hasMoreBefore || viewingHistoricalWindow;
  const sessionSummaryGutterWidth = columnLayout.railWidth;
  // The rail holds the card and the docked computer-use preview. Where the centered column
  // leaves no room for it, it is only kept while the card shows (or animates out); the column
  // moves aside for it, and the preview floats over the chat otherwise.
  const rightRailReserved = sessionSummaryGutterAvailable
    && (sessionSummaryVisible || sessionSummaryRendered);
  // Activate column inset transitions only when the summary / work-status rail toggles
  // open or closed within the same conversation, keeping continuous sidebar/inspector
  // resizes locked to ResizeObserver with zero lag.
  const [columnTransition, setColumnTransition] = useState<"opening" | "closing" | null>(null);
  const prevSummaryLayoutRef = useRef<{ key: string | null; visible: boolean } | null>(null);
  useLayoutEffect(() => {
    const prev = prevSummaryLayoutRef.current;
    prevSummaryLayoutRef.current = { key: historyKey, visible: sessionSummaryVisible };
    if (!prev || prev.key !== historyKey) {
      setColumnTransition(null);
      return;
    }
    if (prev.visible === sessionSummaryVisible) return;
    const next = sessionSummaryVisible ? "opening" : "closing";
    setColumnTransition(next);
    const timer = window.setTimeout(
      () => setColumnTransition((current) => (current === next ? null : current)),
      next === "opening" ? 280 : 220,
    );
    return () => window.clearTimeout(timer);
  }, [historyKey, sessionSummaryVisible]);
  const columnInsetStyle = sessionSummaryVisible
    ? ({
        "--thread-column-start": `${columnLayout.columnStart}px`,
        "--thread-column-end": `${columnLayout.columnEnd}px`,
      } as CSSProperties)
    : undefined;
  // "Jump to turn" on an edit: the turn's prompt when it is in the viewport window,
  // else the turn index entry for its ordinal, else no link at all.
  const loadedTurnIds = useMemo(() => {
    const ids = new Set<string>();
    for (const message of viewportMessages) {
      if (message.role === "user" && message.turnId) ids.add(message.turnId);
    }
    return ids;
  }, [viewportMessages]);
  const changesTabOpen = openInspectorEntries.some(({ key }) => key === "changes");
  const needsTurnIndex = changesTabOpen && !!summaryData?.files.files.some((file) => file.edits.some((edit) => (
    edit.turnOrdinal !== undefined && !(edit.turnId && loadedTurnIds.has(edit.turnId))
  )));
  useEffect(() => {
    if (needsTurnIndex && sessionTurns.length === 0) handleNeedSessionTurns();
  }, [handleNeedSessionTurns, needsTurnIndex, sessionTurns.length]);
  const resolveJumpToTurn = useCallback((edit: { turnId?: string; turnOrdinal?: number }): (() => void) | null => {
    if (!historyKey) return null;
    const leavePanel = () => {
      // A modal panel covers the transcript; step out of it to show the turn.
      if (!inspectorDocked) {
        setInspectorCollapsed(true);
        setSessionMenuOpen(false);
        setResumePreview(true);
      }
    };
    if (edit.turnId) {
      const prompt = viewportMessages.find((message) => message.role === "user" && message.turnId === edit.turnId);
      if (prompt) {
        return () => {
          leavePanel();
          viewportRef.current?.jumpToUserPrompt(prompt.promptId ?? prompt.id);
        };
      }
    }
    if (edit.turnOrdinal !== undefined) {
      const turn = sessionTurns.find((entry) => entry.ordinal === edit.turnOrdinal);
      if (turn) {
        return () => {
          leavePanel();
          handleJumpToTurn(turn.cursor);
        };
      }
    }
    return null;
  }, [handleJumpToTurn, historyKey, inspectorDocked, sessionTurns, viewportMessages]);

  const sessionArtifacts = {
    onFilterChange: artifactPanel.onFilterChange,
    artifacts: sessionArtifactsState.artifacts,
    total: sessionArtifactsState.total,
    counts: sessionArtifactsState.counts,
    hasMore: Boolean(sessionArtifactsState.next),
    loadingMore: sessionArtifactsState.loadingMore,
    onLoadMore: sessionArtifactsState.loadMore,
    onOpenArtifact: (artifact: SessionArtifact) => handleOpenFilePreview(artifact.previewPath),
    onReferenceArtifact: handleReferenceArtifact,
    resolveJumpToTurn: (artifact: SessionArtifact) => resolveJumpToTurn({ turnId: artifact.turnId }),
  };
  const summaryLoading = !historyAccessDenied && !historyError && (conversationLoading || !summaryData);
  const sessionSummarySectionProps = {
    artifacts: sessionArtifacts,
    subagents: sessionSubagents,
    processes: processControls,
    fileChanges: summaryData?.files,
    historyPartial: summaryHistoryPartial,
    loading: summaryLoading,
    onOpenActivity: handleOpenSessionActivity,
    onOpenProcess: (processId: string) => handleOpenSessionActivity("processes", processId),
    onRevealFileChange: handleRevealFileChange,
    workspaceRefreshKey: turnEndRevision,
  };
  const sessionSummaryCard = sessionSummaryRendered && historyKey && sessionSummaryGutterAvailable ? (
    showHomeWorkInSummary ? (
      <SessionSummaryCard
        ariaLabel={t("projects.live.workStatus", { defaultValue: "Work status" })}
        onClose={() => setSessionSummaryChoice(false)}
        className="min-h-0"
      >
        {homeWorkRail}
      </SessionSummaryCard>
    ) : (
      <SessionSummaryCard
        sessionKey={historyKey}
        token={token}
        active={sessionSummaryOpen}
        onClose={() => setSessionSummaryChoice(false)}
        // Shrinks (and scrolls inside) to leave room for a preview docked under it.
        className="min-h-0"
        {...sessionSummarySectionProps}
      />
    )
  ) : null;

  const promptNavigatorAction = historyKey && !sessionDrawer && shellWidth < PROMPT_RAIL_MIN_WIDTH ? (
    <PromptNavigator
      messages={viewportMessages}
      onJumpToPrompt={(promptId) => viewportRef.current?.jumpToUserPrompt(promptId)}
      sessionPrompts={sessionPrompts}
      sessionTurns={sessionTurns}
      totalPromptCount={effectivePromptTotal}
      hasMoreBefore={hasMoreBefore}
      hasMorePromptsBefore={promptIndexHasMoreBefore}
      loadingMorePrompts={loadingPromptIndex}
      onNeedSessionPrompts={handleNeedSessionTurns}
      onLoadMorePrompts={handleLoadMorePrompts}
      onRevealPrompt={handleRevealPrompt}
    />
  ) : undefined;
  const childHistoryOverlay = activeChildHistoryInspection ? (
    // Same file-reference and quote affordances as the parent transcript.
    <FilePreviewAvailabilityProvider
      resolve={historyKey ? resolveFilePreviewAvailability : undefined}
    >
      <DelegatedChildHistoryOverlay
        key={`${activeChildHistoryInspection.child.child_id}:${activeChildHistoryInspection.child.child_session_key}:${activeChildHistoryInspection.child.child_generation}`}
        child={activeChildHistoryInspection.child}
        rootKey={activeChildHistoryInspection.parentKey}
        rootRows={childHistoryCanonicalRows}
        expectedRoot={activeChildHistoryInspection.expectedRoot}
        provenanceComplete={childHistoryProvenanceComplete}
        currentChild={childHistoryProvenanceComplete ? inspectedCurrentChild : null}
        statusAvailable={delegatedStatusAvailable}
        modal={standaloneModal}
        visible={inspectorVisible && inspectorTab === "subagent"}
        active={composerActive && inspectorVisible && inspectorTab === "subagent"}
        token={token}
        onClose={sessionDrawer ? backFromWorkspace : handleCloseChildHistory}
        onOpenFilePreview={historyKey ? handleOpenFilePreview : undefined}
        onQuoteSelection={session ? handleQuoteSelection : undefined}
        subscribeLiveOutput={subscribeDelegatedChildOutput}
      />
    </FilePreviewAvailabilityProvider>
  ) : null;
  const inspectorTabs: InspectorTab[] = [];
  for (const entry of availableInspectorEntries) {
    const { key } = entry;
    const isSelected = inspectorTab === key;
    if (key === "subagent") {
      if (!childHistoryOverlay) continue;
      inspectorTabs.push({
        key,
        icon: Bot,
        label: t("thread.inspector.subagents", "Subagents"),
        closeLabel: t("thread.delegatedChild.closeActivity", "Close subagent activity"),
        content: childHistoryOverlay,
      });
    } else if (key === "new") {
      if (!historyKey) continue;
      const label = t("thread.newTab.title", "New tab");
      const closeLabel = t("thread.newTab.close", "Close new tab");
      const visible = inspectorVisible && isSelected;
      inspectorTabs.push({
        key, label, closeLabel, icon: Plus,
        content: (
          <InspectorTabFrame title={label} closeLabel={closeLabel} modal={standaloneModal}
            visible={visible} onClose={() => closeInspectorTab(key)}>
            <NewTabPanel
              key={historyKey}
              sessionKey={historyKey}
              visible={visible}
              files={sessionArtifacts.artifacts.map((item) => item.previewPath)}
              browserId={browserViewId}
              onSelect={(next) => replaceInspectorTab(key, next)}
              onOpened={(id) => {
                setInteractiveView(id);
                replaceInspectorTab(key, "browser");
              }}
            />
          </InspectorTabFrame>
        ),
      });
    } else if (key === "browser") {
      if (!historyKey || !browserView) continue;
      inspectorTabs.push({
        key,
        icon: Globe,
        label: t("thread.browser.title", "Browser"),
        closeLabel: t("thread.browser.close", "Close browser"),
        content: (
          <BrowserPanel
            key={browserView.view_id}
            sessionKey={historyKey}
            view={browserView}
            nativeAvailable={desktopBrowserAvailable}
            docked={inspectorDocked}
            preview={!desktopBrowserAvailable || interactiveView !== browserView.view_id}
            onPreviewChange={desktopBrowserAvailable
              ? (preview) => setInteractiveView(preview ? null : browserView.view_id)
              : undefined}
            embedded={sessionDrawer}
            visible={inspectorVisible && isSelected}
            onClose={() => closeInspectorTab(key)}
            onCloseBrowser={!inspectorDocked ? handleCloseBrowserView : undefined}
          />
        ),
      });
    } else if (key.startsWith("file:")) {
      if (!historyKey) continue;
      const filePath = key.slice("file:".length);
      const matchesFile = (item: SessionArtifact) => item.previewPath === filePath || item.path === filePath;
      const navigation = artifactPanel.artifacts.some(matchesFile) ? artifactPanel : sessionArtifacts;
      const previewedArtifact = navigation.artifacts.find(matchesFile);
      inspectorTabs.push({
        key,
        icon: FileText,
        label: splitFilePath(filePath).name || filePath,
        closeLabel: t("filePreview.close", { defaultValue: "Close file preview" }),
        content: (
          <FilePreviewPanel
            key={`${historyKey}:${filePath}`}
            sessionKey={historyKey}
            path={filePath}
            token={token}
            transport={client}
            refreshKey={filePreviewRefreshKeys[filePath] ?? 0}
            modal={standaloneModal}
            visible={inspectorVisible && isSelected}
            active={composerActive && inspectorVisible && isSelected}
            onReference={previewedArtifact ? () => {
              handleReferenceArtifact(previewedArtifact);
              if (sessionDrawer) toggleWorkspace(false);
            } : undefined}
            artifactNavigator={previewedArtifact ? {
              artifacts: navigation.artifacts,
              hasMore: navigation.hasMore,
              loadingMore: navigation.loadingMore,
              onLoadMore: navigation.onLoadMore,
              // Stepping through artifacts reuses this tab instead of opening one per file.
              onSelectArtifact: (artifact) => replaceInspectorTab(key, `file:${artifact.previewPath}`),
            } : undefined}
            onClose={sessionDrawer ? backFromWorkspace : () => closeInspectorTab(key)}
          />
        ),
      });
    } else if (key === "changes") {
      const changesLabel = t("thread.sessionInfo.changes");
      inspectorTabs.push({
        key,
        icon: FilePen,
        label: changesLabel,
        closeLabel: t("thread.sessionInfo.closeActivity"),
        content: (
          <InspectorTabFrame
            title={changesLabel}
            closeLabel={t("thread.sessionInfo.closeActivity")}
            modal={standaloneModal}
            visible={inspectorVisible && isSelected}
            onClose={() => closeInspectorTab(key)}
          >
            <SessionChangesPanel
              key={sessionDrawer ? key : entry.openNonce}
              summary={summaryData?.files ?? EMPTY_FILE_CHANGES}
              partial={summaryHistoryPartial}
              reveal={entry.openNonce === entry.revealNonce && entry.reveal?.file ? { file: entry.reveal.file, nonce: entry.revealNonce } : null}
              onOpenFile={handleOpenFilePreview}
              resolveJumpToTurn={resolveJumpToTurn}
              workspaceSource={{
                token,
                sessionKey: processSessionKey,
                active: inspectorVisible && isSelected,
                refreshKey: turnEndRevision,
              }}
            />
          </InspectorTabFrame>
        ),
      });
    } else if (key.startsWith("process:")) {
      const processId = key.slice("process:".length);
      const process = processControls?.processes.find((item) => item.process_id === processId);
      const processLabel = process
        ? (process.summary?.trim() || process.command)
        : t("thread.sessionInfo.process.terminalFallback");
      inspectorTabs.push({
        key,
        icon: Terminal,
        label: processLabel,
        closeLabel: t("thread.sessionInfo.closeActivity"),
        content: (
          <InspectorTabFrame
            title={processLabel}
            closeLabel={t("thread.sessionInfo.closeActivity")}
            modal={standaloneModal}
            visible={inspectorVisible && isSelected}
            onClose={() => closeInspectorTab(key)}
          >
            {processControls ? (
              <ProcessTerminalPanel
                processId={processId}
                process={process}
                controls={processControls}
                active={inspectorVisible && isSelected}
                onBack={inspectorDocked ? undefined : () => handleOpenSessionActivity("processes")}
              />
            ) : null}
          </InspectorTabFrame>
        ),
      });
    } else {
      const view = key as SessionActivityPanelView;
      const viewLabels: Record<SessionActivityPanelView, string> = {
        processes: t("thread.sessionInfo.processes"),
        artifacts: t("thread.sessionInfo.artifacts", { defaultValue: "Artifacts" }),
        subagents: t("thread.sessionInfo.subagents"),
      };
      const icons: Record<SessionActivityPanelView, typeof ListTodo> = {
        processes: Terminal,
        artifacts: Layers,
        subagents: Bot,
      };
      inspectorTabs.push({
        key,
        icon: icons[view] ?? ListTodo,
        label: viewLabels[view],
        closeLabel: t("thread.sessionInfo.closeActivity"),
        content: (
          <SessionActivityPanel
            view={view}
            artifacts={{ ...sessionArtifacts, ...artifactPanel }}
            subagents={sessionSubagents}
            processes={processControls}
            modal={standaloneModal}
            visible={inspectorVisible && isSelected}
            onOpenProcess={(processId) => handleOpenSessionActivity("processes", processId)}
            onClose={() => closeInspectorTab(key)}
          />
        ),
      });
    }
  }

  const closePreview = (key: InspectorTabKey) => {
    if (key === "subagent") handleCloseChildHistory();
    else if (key === "browser" && !sessionDrawer) handleCloseBrowserView();
    else closeInspectorTab(key);
    if (sessionDrawer && inspectorTabs.length === 1) showOverview();
  };
  const drawerShortcuts = sessionDrawer && browserView ? [{
    key: "browser", icon: Globe, label: t("thread.browser.title", "Browser"), onOpen: handleToggleBrowserInspector,
  }] : undefined;

  const sessionInfoAction = historyKey ? (
    <SessionSummaryMenu
      triggerRef={sessionInfoTriggerRef}
      mode={sessionSummaryGutterAvailable ? "card" : "menu"}
      cardVisible={sessionSummaryVisible}
      onToggleCard={() => setSessionSummaryChoice(!sessionSummaryVisible)}
      open={sessionSummaryMenuOpen || (sessionDrawer && inspectorOpen)}
      onOpenChange={sessionDrawer ? toggleWorkspace : setSessionMenuOpen}
      sheet={sessionDrawer}
      chatTitle={title}
      homeWork={homeMode ? homeWorkRail : undefined}
      shortcuts={drawerShortcuts}
      workspace={sessionDrawer ? {
        tabs: inspectorTabs,
        selected: inspectorOpen || (!sessionMenuOpen && resumePreview) ? inspectorTab : null,
        onSelect: key => {
          if (!key) return showOverview();
          selectInspectorTab(key);
          setInspectorCollapsed(false);
        },
        onClose: closePreview,
        onBack: backFromWorkspace,
      } : undefined}
      sections={{ sessionKey: historyKey, token, ...sessionSummarySectionProps }}
    />
  ) : undefined;
  const rightPanelActionsInInspector =
    inspectorOpen && inspectorDocked && headerPortalTarget === undefined;

  const threadHeader = !hideHeader ? (
    <ThreadHeader
      title={title}
      claude={claudeChat}
      handle={hideHeaderIdentity || (hideHeaderTitle && inlineHandle) ? null : session?.handle}
      onToggleSidebar={onToggleSidebar}
      theme={theme}
      onToggleTheme={onToggleTheme}
      hideSidebarToggleForHostChrome={hideSidebarToggleForHostChrome}
      hideSidebarToggle={hideSidebarToggle}
      hideThemeButton={hideThemeButton}
      hideTitle={hideHeaderIdentity || hideHeaderTitle}
      actions={<>{headerActions}
        {homeMode && homeRevision !== undefined && (
          <HomeHistory key={homeRevision} sessionKey={historyKey} revision={homeRevision}
            empty={!displayMessages.some(m => m.role === "user" || m.role === "assistant")}
            onRequestHandled={() => setClearRequest(null)}
            model={activeModelPreset} busy={turnActive || hasOwnedWork || booting}
            draft={homeDraft} request={clearRequest?.revision === homeRevision ? clearRequest : null}
            refresh={onRefreshHome}
            onOpenFilePreview={historyKey ? handleOpenFilePreview : undefined} />
        )}
        <ComputerUseHeaderButton /></>}
      minimal={!session && !conversationLoading}
      promptNavigatorAction={promptNavigatorAction}
      sessionInfoAction={sessionInfoAction}
      generatedAssetsAction={sessionDrawer || rightPanelActionsInInspector ? undefined : generatedAssetsAction}
    />
  ) : null;

  return (
    <ComputerUseProvider sessionKey={historyKey ?? processSessionKey}>
    <section ref={shellRef} className="relative flex min-h-0 min-w-0 flex-1 overflow-hidden">
      <div
        ref={chatPaneRef}
        data-full-view={fullView ? "true" : undefined}
        data-column-transition={columnTransition ?? undefined}
        style={columnInsetStyle}
        className={cn(
          "relative flex min-w-0 flex-col overflow-hidden",
          fullView ? "w-0 flex-none" : "flex-1",
        )}
        {...(fullView ? { inert: "" } : {})}
      >
        {hideHeaderTitle && inlineHandle && session?.handle ? (
          <div
            aria-label={`Session @${session.handle.name}`}
            className="flex h-8 shrink-0 items-center px-3 text-[12px]"
          >
            <span
              className="shrink-0"
            >
              <SessionHandleLabel id={session.handle.id}>
                @{session.handle.name}
              </SessionHandleLabel>
            </span>
          </div>
        ) : null}
        {headerPortalTarget === undefined ? threadHeader : null}
        {!homeMode && linkedAssignmentReconnect ? (
          <div
            data-testid="linked-chat-reconnect-banner"
            className="thread-column-insets w-full px-3 pt-1.5 sm:pl-[var(--thread-column-start,1rem)] sm:pr-[var(--thread-column-end,1rem)]"
          >
            <div className="mx-auto flex w-full max-w-[46rem] flex-wrap items-center justify-between gap-2 rounded-lg border border-border/80 bg-muted/25 px-3 py-2 text-[12px]">
              <div className="min-w-0 flex-1 space-y-0.5">
                <p className="font-medium text-foreground">
                  {linkedAssignmentReconnect.projectName} · {linkedAssignmentReconnect.role}
                </p>
                <p className="text-[12px] text-muted-foreground">
                  {t("projects.assignments.reconnectBanner", {
                    defaultValue: "This chat was reset (/new). Reconnect to resume project tracking.",
                  })}
                </p>
                {reconnectLinkError ? (
                  <p role="alert" className="text-[12px] text-destructive">
                    {reconnectLinkError}
                  </p>
                ) : null}
              </div>
              <button
                type="button"
                disabled={reconnectingLink || projectsStale || !projectsMutationsEnabled}
                onClick={() => void handleReconnectLinkedChat()}
                className="touch-target inline-flex min-h-11 shrink-0 items-center gap-1.5 rounded-md bg-primary px-3 text-[12px] font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50"
              >
                {reconnectingLink ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
                ) : (
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden />
                )}
                <span>
                  {t("projects.assignments.reconnectAction", { defaultValue: "Reconnect this chat" })}
                </span>
              </button>
            </div>
          </div>
        ) : null}
        {board && historyKey && <BoardNotices key={historyKey} session={historyKey} />}
        <div className="relative flex min-h-0 flex-1 overflow-hidden">
          <FilePreviewAvailabilityProvider
            resolve={historyKey ? resolveFilePreviewAvailability : undefined}
          >
            <LivePlanContext.Provider value={viewingHistoricalWindow ? null : livePlan}>
              <LiveRunStateContext.Provider value={viewingHistoricalWindow ? null : runState}>
              <ThreadViewport
                ref={viewportRef}
                messages={viewportMessages}
                obscured={inspectorModal}
                isStreaming={viewingHistoricalWindow ? false : turnActive}
                runStartedAt={viewingHistoricalWindow ? null : currentRunStartedAt}
                retryStatus={viewingHistoricalWindow ? null : retryStatus}
                emptyState={emptyState}
                composer={(
                  <div
                    hidden={!composerActive}
                    className="min-w-0"
                    data-testid={composerActive ? "active-pane-composer" : undefined}
                  >
                    {composer}
                  </div>
                )}
                activeTurnId={viewingHistoricalWindow ? null : viewportTurnId}
                activeTurnStartedHere={viewingHistoricalWindow ? false : activeTurnStartedHere}
                conversationKey={historyKey}
                conversationReady={messagesReady}
                conversationLoading={conversationLoading}
                showScrollToBottomButton={!!session}
                showPromptRail={!hidePromptRail}
                cliApps={cliApps}
                mcpPresets={mcpPresets}
                slashCommands={availableSlashCommands}
                forkBoundaryMessageCount={viewportForkBoundaryMessageCount}
                hasMoreBefore={hasMoreBefore}
                loadingOlder={loadingOlder}
                hasMoreAfter={hasMoreAfter}
                loadingNewer={loadingNewer}
                tailActivityPending={tailActivityPending || (viewingHistoricalWindow && turnActive)}
                userMessageOffset={viewportUserMessageOffset}
                onLoadOlder={loadOlder}
                onLoadNewer={loadNewer}
                onGoToLatest={handleGoToLatest}
                sessionPrompts={sessionPrompts}
                sessionPromptTotal={effectivePromptTotal}
                hasMorePromptsBefore={promptIndexHasMoreBefore}
                loadingMorePrompts={loadingPromptIndex}
                onLoadMorePrompts={handleLoadMorePrompts}
                onRevealPrompt={handleRevealPrompt}
                pendingReveal={pendingReveal}
                onPendingRevealHandled={clearPendingReveal}
                onRetryReveal={handleRetryReveal}
                onDismissRevealError={handleDismissRevealError}
                sessionTurns={sessionTurns}
                sessionTurnTotal={sessionTurnTotal}
                onNeedSessionTurns={handleNeedSessionTurns}
                onJumpToTurn={handleJumpToTurn}
                onOpenFilePreview={historyKey ? handleOpenFilePreview : undefined}
                onRetryMessage={retryMessage ? handleRetryMessage : undefined}
                onForkFromMessage={onForkChat && !claudeChat && !showingOpeningPage ? handleForkFromMessage : undefined}
                onOpenChildHistory={handleOpenChildHistory}
                delegatedStatusAvailable={delegatedStatusAvailable}
                onQuoteSelection={session ? handleQuoteSelection : undefined}
              />
              </LiveRunStateContext.Provider>
            </LivePlanContext.Provider>
          </FilePreviewAvailabilityProvider>
          {composerActive ? (
            <>
              <ComputerUsePip
                dock={rightRailReserved ? computerUseDock : null}
                rightInset={rightRailReserved ? sessionSummaryGutterWidth : 0}
              />
              {historyKey && browserView && !(inspectorOpen && inspectorTab === "browser") && !minimizedBrowserViews.has(browserView.view_id) ? (
                <BrowserPreviewPip
                  sessionKey={historyKey}
                  view={browserView}
                  nativeAvailable={desktopBrowserAvailable}
                  onOpenPanel={() => {
                    setInteractiveView(null);
                    setMinimizedBrowserViews((prev) => {
                      if (!prev.has(browserView.view_id)) return prev;
                      const next = new Set(prev);
                      next.delete(browserView.view_id);
                      return next;
                    });
                    openInspectorTab("browser");
                    setInspectorCollapsed(false);
                  }}
                  onMinimize={() => {
                    setMinimizedBrowserViews((prev) => {
                      if (prev.has(browserView.view_id)) return prev;
                      const next = new Set(prev);
                      next.add(browserView.view_id);
                      return next;
                    });
                  }}
                  onCloseBrowser={handleCloseBrowserView}
                  dock={rightRailReserved ? computerUseDock : null}
                  rightInset={rightRailReserved ? sessionSummaryGutterWidth : 0}
                />
              ) : null}
            </>
          ) : null}
          {rightRailReserved ? (
            <div
              data-testid="thread-right-rail"
              style={{ width: String(sessionSummaryGutterWidth) + "px" }}
              className="pointer-events-none absolute inset-y-0 right-0 z-20 flex flex-col gap-3 py-3 pr-4 pl-2"
            >
              {sessionSummaryCard ? (
                <div
                  ref={sessionSummaryContainerRef}
                  data-testid="session-summary-gutter"
                  aria-hidden={sessionSummaryOpen ? undefined : true}
                  className="flex min-h-0 flex-col"
                >
                  <div
                    data-state={sessionSummaryOpen ? "open" : "closed"}
                    className={cn(
                      "flex min-h-0 w-full flex-col",
                      "data-[state=open]:pointer-events-auto data-[state=open]:animate-in",
                      "data-[state=open]:fade-in-0 data-[state=open]:slide-in-from-right-3",
                      "data-[state=open]:duration-[260ms] data-[state=open]:ease-[cubic-bezier(0.22,1,0.36,1)]",
                      "data-[state=closed]:animate-out data-[state=closed]:fade-out-0",
                      "data-[state=closed]:slide-out-to-right-3 data-[state=closed]:fill-mode-forwards",
                      "data-[state=closed]:duration-200 data-[state=closed]:ease-[cubic-bezier(0.4,0,0.2,1)]",
                    )}
                  >
                    {sessionSummaryCard}
                  </div>
                </div>
              ) : null}
              {/* The computer-use preview docks here, under the summary. */}
              <div
                ref={setComputerUseDock}
                data-testid="computer-use-dock"
                className="shrink-0 empty:hidden"
              />
            </div>
          ) : null}
        </div>
      </div>
      {headerPortalTarget && headerActive
        ? createPortal(threadHeader, headerPortalTarget)
        : null}
      {!sessionDrawer && <ThreadInspector
        tabs={inspectorTabs}
        selected={inspectorTab}
        containerWidth={shellWidth}
        reserveSummary={sessionSummaryAvailable && !isMobileShell() && sessionSummaryPreference !== "hidden"}
        forceSheet={processSheet}
        visible={inspectorVisible}
        headerActions={rightPanelActionsInInspector ? generatedAssetsAction : undefined}
        fullView={fullView}
        onToggleFullView={fullViewAvailable ? () => setFullViewRequested(!fullView) : undefined}
        fullViewTitle={title}
        onSelect={selectInspectorTab}
        onClose={closePreview}
      />}
    </section>
    </ComputerUseProvider>
  );
}
