import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { SessionQuestions } from "@/components/thread/SessionQuestions";
import { createPortal } from "react-dom";
import { clearComposerDraftsForSession } from "@/lib/composer-drafts";
import { Eye, EyeOff, Moon, PanelLeft, ShieldCheck, Sun, X } from "lucide-react";
import { useTranslation } from "react-i18next";
import { channelUiPresentation } from "@/channel-plugins/registry";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { Sidebar } from "@/components/Sidebar";
import { HomeView } from "@/components/home/HomeView";
import { BoardAlarmSync } from "@/components/board/Board";
import { ProjectsView } from "@/components/projects/ProjectsView";
import { collectProjectSessions } from "@/components/projects/project-format";
import type { SidebarActivityState, SidebarDeleteItem } from "@/components/ChatList";
import type { SettingsSectionKey } from "@/components/settings/SettingsView";
import { ThreadShell } from "@/components/thread/ThreadShell";
import { floatingSurfaceElevationClassName } from "@/components/ui/floating-surface";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import { TooltipProvider } from "@/components/ui/tooltip";
import { MobileConnectionNotice } from "@/components/MobileConnectionNotice";
import { useMobileBack } from "@/hooks/useMobileBack";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import { releaseFocusWithin, useExitPresence } from "@/hooks/useExitPresence";

import { useSessions } from "@/hooks/useSessions";
import { useProjectsOverview } from "@/hooks/useProjectsOverview";
import { useDeferredTitleRefresh } from "@/hooks/useDeferredTitleRefresh";
import { useSidebarState } from "@/hooks/useSidebarState";
import { SidebarResizeHandle } from "@/components/SidebarResizeHandle";
import {
  SIDEBAR_DOCK_MEDIA_QUERY,
  SIDEBAR_RAIL_WIDTH,
  SIDEBAR_SHEET_WIDTH,
  readSidebarWidth,
  writeSidebarWidth,
} from "@/lib/sidebar-layout";
import { getMobileRuntime, isMobileRuntimeActive, mobileOwnerCapability } from "@/lib/mobile-runtime";
import { useSkillsCatalog } from "@/hooks/useSkills";
import { useLogoFallback } from "@/hooks/useLogoFallback";
import { usePageVisibility } from "@/hooks/usePageVisibility";
import { useTaskNotifications } from "@/hooks/useTaskNotifications";
import { ThemeProvider, useTheme } from "@/hooks/useTheme";
import { logoFallbackUrls } from "@/lib/provider-brand";
import { cn } from "@/lib/utils";
import {
  BootstrapAuthRequiredError,
  clearSavedSecret,
  consumeUrlBootstrapSecret,
  deriveWsUrl,
  fetchBootstrap,
  loadSavedSecret,
  saveSecret,
} from "@/lib/bootstrap";
import { displayTitle, sortSessions } from "@/lib/chat-groups";
import { deriveTitle } from "@/lib/format";
import { KohakuClient } from "@/lib/kohaku-client";
import { ClientProvider, useClient, useSuperAgentEnabled } from "@/providers/ClientProvider";
import type {
  ApprovalDecisionPayload,
  BootstrapResponse,
  ChatSummary,
  ChatHarness,
  ConnectionStatus,
  RuntimeSurface,
  PairingRequestInfo,
  SessionAutomationJob,
  SettingsPayload,
  WorkspaceScopePayload,
  WorkspacesPayload,
} from "@/lib/types";
import type {
  ApprovalTargetPayload,
  AttentionItemPayload,
  ProjectOverviewPayload,
  SourceOriginPayload,
  WorkProposalPayload,
} from "@/lib/projects-types";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  FullAccessSetupError,
  fetchPairingRequests,
  fetchSettings,
  fetchWorkspaces,
  fetchWebuiThread,
  prepareNewChatFullAccess,
  runPairingAction,
  setWorkspaceAccessMode,
} from "@/lib/api";
import {
  createRuntimeHost,
  isNativeRuntime,
  isSuperAgentEnabled,
  toRuntimeSurface,
} from "@/lib/runtime";
import { projectNameFromPath, scopeWithAccessMode } from "@/lib/workspace";
import { copyTextToClipboard } from "@/lib/clipboard";
import {
  extractWorkProposals,
  loadDismissedWorkProposals,
  saveDismissedWorkProposals,
} from "@/lib/workProposals";
import { sessionMarkdownLink } from "@/lib/session-link";
import {
  createTemporaryChatSession,
  deriveTemporaryChatTitle,
} from "@/lib/temporary-chat";

type BootState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "auth"; failed?: boolean }
  | {
      status: "ready";
      client: KohakuClient;
      token: string;
      tokenExpiresAt: number | null;
      modelName: string | null;
      ingressLimits: BootstrapResponse["limits"] | null;
      runtimeSurface: RuntimeSurface;
      superAgent: boolean;
      board: boolean;
    };

const SIDEBAR_STORAGE_KEY = "nanobot-webui.sidebar";
const SESSION_UPDATES_STORAGE_KEY = "nanobot-webui.sidebar.session-updates.v1";
const LEGACY_COMPLETED_RUNS_STORAGE_KEY = "nanobot-webui.sidebar.completed-runs.v1";
const RESTART_STARTED_KEY = "nanobot-webui.restartStartedAt";
const RESTART_ROUTE_KEY = "nanobot-webui.restartRoute";
const RESTART_ROUTE_TTL_MS = 5 * 60 * 1000;
const HOME_EMPTY_DRAFT_KEY = "\u0000kohaku-home";
const MOBILE_SIDEBAR_WIDTH = `min(${SIDEBAR_SHEET_WIDTH}px, calc(100vw - 0.75rem))`;
const TOKEN_REFRESH_MARGIN_MS = 30_000;
const TOKEN_REFRESH_MIN_DELAY_MS = 5_000;
const PAIRING_POLL_INTERVAL_MS = 5_000;
const PAIRING_IDLE_POLL_INTERVAL_MS = 15_000;
const PAIRING_DISMISS_SNOOZE_MS = 30_000;
type ShellView = "chat" | "projects" | "settings" | "apps" | "automations" | "skills";
type ShellRoute = {
  view: ShellView;
  activeKey: string | null;
  settingsSection: SettingsSectionKey;
  temporary?: boolean;
};
const loadSettingsView = () => import("@/components/settings/SettingsView");
const SettingsView = lazy(async () => {
  const module = await loadSettingsView();
  return { default: module.SettingsView };
});
const SessionSearchDialog = lazy(async () => {
  const module = await import("@/components/SessionSearchDialog");
  return { default: module.SessionSearchDialog };
});
const DeleteConfirm = lazy(async () => {
  const module = await import("@/components/DeleteConfirm");
  return { default: module.DeleteConfirm };
});
const RenameChatDialog = lazy(async () => {
  const module = await import("@/components/RenameChatDialog");
  return { default: module.RenameChatDialog };
});

const toastMotionClassName = cn(
  "duration-200 ease-out",
  "data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:slide-in-from-top-2",
  "data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:slide-out-to-top-2",
  "data-[state=closed]:fill-mode-forwards",
);

function findLinkedProjectChat(
  projects: readonly ProjectOverviewPayload[],
  sessionKey: string | null,
  chatId: string | null,
) {
  if (!sessionKey) return null;
  for (const project of projects) {
    for (const row of collectProjectSessions(project)) {
      if (row.session_key === sessionKey || (chatId !== null && row.chat_id === chatId)) {
        return { project, row };
      }
    }
  }
  return null;
}

function SurfaceLoadingFallback() {
  const { t } = useTranslation();
  return (
    <div
      aria-busy="true"
      className="flex h-full w-full flex-col gap-5 px-5 py-8 sm:px-8 lg:px-12"
    >
      <span className="sr-only">{t("settings.status.loading")}</span>
      <div className="h-4 w-20 animate-pulse rounded bg-muted/70 motion-reduce:animate-none" />
      <div className="h-9 w-48 animate-pulse rounded bg-muted/70 motion-reduce:animate-none" />
      <div className="mt-4 h-12 w-full max-w-3xl animate-pulse rounded-md bg-muted/55 motion-reduce:animate-none" />
      <div className="h-28 w-full max-w-3xl animate-pulse rounded-md bg-muted/40 motion-reduce:animate-none" />
    </div>
  );
}

const SETTINGS_SECTION_KEYS: SettingsSectionKey[] = [
  "overview",
  "appearance",
  "models",
  "image",
  "voice",
  "browser",
  "channels",
  "folders",
  "apps",
  "automations",
  "skills",
  "runtime",
  "advanced",
  "remote_access",
];

function isSettingsSectionKey(value: string | null): value is SettingsSectionKey {
  return SETTINGS_SECTION_KEYS.includes(value as SettingsSectionKey);
}

function defaultShellRoute(): ShellRoute {
  return { view: "chat", activeKey: null, settingsSection: "overview" };
}

function shellViewForSettingsSection(section: SettingsSectionKey): ShellView {
  if (section === "apps" || section === "automations" || section === "skills") return section;
  return "settings";
}

function fallbackRestartHash(hash: string): boolean {
  return !hash || hash === "/" || hash === "/new";
}

function rememberRestartRoute(): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(RESTART_ROUTE_KEY, window.location.hash || "#/new");
  } catch {
    // ignore storage errors
  }
}

function maybeRestoreRestartHash(hash: string): string {
  if (typeof window === "undefined" || !fallbackRestartHash(hash)) return hash;
  try {
    const startedAt = Number(window.localStorage.getItem(RESTART_STARTED_KEY) ?? "0");
    const storedHash = window.localStorage.getItem(RESTART_ROUTE_KEY);
    if (!startedAt || !storedHash || Date.now() - startedAt > RESTART_ROUTE_TTL_MS) {
      window.localStorage.removeItem(RESTART_ROUTE_KEY);
      return hash;
    }
    window.localStorage.removeItem(RESTART_ROUTE_KEY);
    const nextHash = storedHash.startsWith("#") ? storedHash : `#${storedHash}`;
    window.history.replaceState(
      null,
      "",
      `${window.location.pathname}${window.location.search}${nextHash}`,
    );
    return nextHash.slice(1);
  } catch {
    return hash;
  }
}

function readShellRoute(): ShellRoute {
  if (typeof window === "undefined") return defaultShellRoute();
  const currentHash = window.location.hash.startsWith("#")
    ? window.location.hash.slice(1)
    : window.location.hash;
  const hash = maybeRestoreRestartHash(currentHash);
  if (!hash || hash === "/" || hash === "/new" || hash === "/home") return defaultShellRoute();

  const [path, query = ""] = hash.split("?", 2);
  const params = new URLSearchParams(query);
  const rawSettingsSection = params.get("section");
  const settingsSection = isSettingsSectionKey(rawSettingsSection)
    ? rawSettingsSection
    : "overview";
  const activeKey = params.get("chat")?.trim() || null;

  if (path === "/projects") {
    return { view: "projects", activeKey, settingsSection: "overview" };
  }
  if (path === "/settings") {
    return {
      view: shellViewForSettingsSection(settingsSection),
      activeKey,
      settingsSection,
    };
  }
  if (path === "/apps") {
    return { view: "apps", activeKey, settingsSection: "apps" };
  }
  if (path === "/automations") {
    return { view: "automations", activeKey, settingsSection: "automations" };
  }
  if (path === "/skills") {
    return { view: "skills", activeKey, settingsSection: "skills" };
  }
  if (path.startsWith("/temporary/")) {
    const encoded = path.slice("/temporary/".length);
    try {
      const chatId = decodeURIComponent(encoded).trim();
      return chatId
        ? {
            view: "chat",
            activeKey: `websocket:${chatId}`,
            settingsSection: "overview",
            temporary: true,
          }
        : defaultShellRoute();
    } catch {
      return defaultShellRoute();
    }
  }
  if (path.startsWith("/chat/")) {
    const encoded = path.slice("/chat/".length);
    try {
      const key = decodeURIComponent(encoded).trim();
      return key
        ? { view: "chat", activeKey: key, settingsSection: "overview" }
        : defaultShellRoute();
    } catch {
      return defaultShellRoute();
    }
  }
  return defaultShellRoute();
}

function shellRouteHash(route: ShellRoute): string {
  if (route.view === "chat") {
    if (route.temporary && route.activeKey?.startsWith("websocket:")) {
      const chatId = route.activeKey.slice("websocket:".length);
      return `#/temporary/${encodeURIComponent(chatId)}`;
    }
    return route.activeKey
      ? `#/chat/${encodeURIComponent(route.activeKey)}`
      : "#/new";
  }
  const params = new URLSearchParams();
  if (route.activeKey) params.set("chat", route.activeKey);
  if (route.view === "settings" && route.settingsSection !== "overview") {
    params.set("section", route.settingsSection);
  }
  const query = params.toString();
  return `#/${route.view}${query ? `?${query}` : ""}`;
}

function writeShellRoute(route: ShellRoute, replace = false): void {
  if (typeof window === "undefined") return;
  const nextHash = shellRouteHash(route);
  if (window.location.hash === nextHash) return;
  const nextUrl = `${window.location.pathname}${window.location.search}${nextHash}`;
  if (replace) {
    window.history.replaceState(null, "", nextUrl);
    return;
  }
  window.history.pushState(null, "", nextUrl);
}

function bootstrapTokenExpiresAt(expiresInSeconds: number): number {
  return Date.now() + Math.max(0, expiresInSeconds) * 1000;
}

function tokenRefreshDelayMs(expiresAt: number): number {
  const remaining = Math.max(0, expiresAt - Date.now());
  const margin = Math.min(
    TOKEN_REFRESH_MARGIN_MS,
    Math.max(1_000, remaining / 2),
  );
  return Math.max(TOKEN_REFRESH_MIN_DELAY_MS, remaining - margin);
}

function AuthForm({
  failed,
  onSecret,
}: {
  failed: boolean;
  onSecret: (secret: string) => void;
}) {
  const { t } = useTranslation();
  const inputRef = useRef<HTMLInputElement>(null);
  const [value, setValue] = useState("");
  const [passwordVisible, setPasswordVisible] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [validationError, setValidationError] = useState<"required" | "invalid" | null>(
    failed ? "invalid" : null,
  );
  const errorMessage = validationError ? t(`app.auth.${validationError}`) : null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const secret = value.trim();
    if (!secret) {
      setValidationError("required");
      inputRef.current?.focus();
      return;
    }
    setSubmitting(true);
    onSecret(secret);
  };

  return (
    <div className="flex h-full w-full items-center justify-center px-6">
      <form
        onSubmit={handleSubmit}
        className="flex w-full max-w-sm flex-col gap-4"
      >
        <div className="space-y-2">
          <h1 className="text-sm font-medium text-foreground">
            <label htmlFor="webui-access-password">{t("app.auth.label")}</label>
          </h1>
          <div className="relative">
            <Input
              ref={inputRef}
              id="webui-access-password"
              name="webui-access-password"
              type={passwordVisible ? "text" : "password"}
              autoComplete="current-password"
              value={value}
              onChange={(e) => {
                setValue(e.target.value);
                setValidationError(null);
              }}
              disabled={submitting}
              aria-invalid={validationError ? true : undefined}
              aria-describedby={validationError ? "webui-auth-error" : undefined}
              className="pr-10"
              autoFocus
            />
            <Button
              type="button"
              variant="ghost"
              size="icon"
              disabled={submitting}
              aria-label={t(
                passwordVisible ? "app.auth.hidePassword" : "app.auth.showPassword",
              )}
              aria-controls="webui-access-password"
              onClick={() => setPasswordVisible((visible) => !visible)}
              className="absolute right-1 top-1/2 h-8 w-8 -translate-y-1/2 text-muted-foreground hover:text-foreground"
            >
              {passwordVisible ? (
                <EyeOff className="h-4 w-4" strokeWidth={1.75} aria-hidden />
              ) : (
                <Eye className="h-4 w-4" strokeWidth={1.75} aria-hidden />
              )}
            </Button>
          </div>
          {errorMessage ? (
            <p id="webui-auth-error" role="alert" className="text-sm text-destructive">
              {errorMessage}
            </p>
          ) : null}
        </div>
        <Button
          type="submit"
          className="w-full"
          disabled={submitting}
        >
          {t("app.auth.submit")}
        </Button>
      </form>
    </div>
  );
}

function readSidebarOpen(): boolean {
  if (typeof window === "undefined") return true;
  try {
    const raw = window.localStorage.getItem(SIDEBAR_STORAGE_KEY);
    if (raw === null) return true;
    return raw === "1";
  } catch {
    return true;
  }
}

function readSessionUpdateChatIds(): Set<string> {
  if (typeof window === "undefined") return new Set();
  try {
    const raw =
      window.localStorage.getItem(SESSION_UPDATES_STORAGE_KEY)
      ?? window.localStorage.getItem(LEGACY_COMPLETED_RUNS_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return new Set();
    return new Set(parsed.filter((item): item is string => typeof item === "string"));
  } catch {
    return new Set();
  }
}

function writeSessionUpdateChatIds(chatIds: Set<string>): void {
  try {
    window.localStorage.setItem(
      SESSION_UPDATES_STORAGE_KEY,
      JSON.stringify(Array.from(chatIds)),
    );
  } catch {
    // ignore storage errors (private mode, etc.)
  }
}

function normalizeWorkspaceScope(scope: WorkspaceScopePayload): WorkspaceScopePayload {
  const accessMode = scope.access_mode === "restricted" ? "restricted" : "full";
  return {
    ...scope,
    project_name: scope.project_name ?? projectNameFromPath(scope.project_path),
    access_mode: accessMode,
    restrict_to_workspace: accessMode === "restricted",
  };
}

function isBootstrapAuthRequired(error: unknown): boolean {
  if (error instanceof BootstrapAuthRequiredError) return true;
  const msg = error instanceof Error ? error.message : String(error);
  return msg.includes("HTTP 401") || msg.includes("HTTP 403");
}

function HostChrome({
  rightAction,
}: {
  rightAction?: ReactNode;
}) {
  return (
    <header className="host-drag-region pointer-events-none absolute inset-x-0 top-0 z-40 h-11 bg-transparent text-foreground/90">
      {rightAction ? (
        <div className="host-no-drag pointer-events-auto absolute right-3 top-2">
          {rightAction}
        </div>
      ) : null}
    </header>
  );
}

function PairingCodePopup({
  requests,
  total,
  open = true,
  busyCode,
  error,
  onApprove,
  onDismiss,
}: {
  requests: PairingRequestInfo[];
  total: number;
  /** False while the popup animates out with its last requests. */
  open?: boolean;
  busyCode: string | null;
  error: string | null;
  onApprove: (code: string) => void;
  onDismiss: (code: string) => void;
}) {
  const { t } = useTranslation();
  const [value, setValue] = useState("");
  const popupRef = useRef<HTMLDivElement>(null);
  const normalizedCode = normalizePairingCode(value);
  const matchedRequest = useMemo(
    () => requests.find((request) => request.code === normalizedCode) ?? null,
    [normalizedCode, requests],
  );
  const firstRequest = requests[0] ?? null;
  const displayRequest = matchedRequest ?? firstRequest;
  const expires = formatPairingExpiry(firstRequest?.expires_in_seconds);
  const isCompleteCode = normalizedCode.length === 9;
  const showNoMatch = isCompleteCode && !matchedRequest && !busyCode;

  useEffect(() => {
    // A closing popup still shows its last requests; never approve from it.
    if (!open || !matchedRequest || busyCode) return;
    onApprove(matchedRequest.code);
  }, [busyCode, matchedRequest, onApprove, open]);

  useEffect(() => {
    if (!requests.length) setValue("");
  }, [requests.length]);

  useLayoutEffect(() => {
    if (!open) releaseFocusWithin(popupRef.current);
  }, [open]);

  if (!firstRequest) return null;

  return (
    <div
      ref={popupRef}
      role="dialog"
      aria-modal="false"
      aria-live="polite"
      aria-label={t("app.pairing.title", { defaultValue: "Pair a chat user" })}
      aria-hidden={open ? undefined : true}
      data-state={open ? "open" : "closed"}
      className={cn(
        "fixed right-4 top-[calc(0.75rem+env(safe-area-inset-top))] z-[70]",
        "w-[min(calc(100vw-2rem),24rem)] rounded-modal",
        floatingSurfaceElevationClassName,
        "p-4",
        toastMotionClassName,
        "data-[state=closed]:pointer-events-none",
      )}
    >
      <div className="flex items-start gap-3">
        <PairingChannelBadge channel={displayRequest.channel} />
        <div className="min-w-0 flex-1">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <p className="text-[15px] font-semibold tracking-[-0.01em]">
                {t("app.pairing.title", { defaultValue: "Pair a chat user" })}
              </p>
              <p className="mt-1 text-[13px] leading-5 text-muted-foreground">
                {t("app.pairing.description", {
                  defaultValue: "Enter the pairing code shown in the chat.",
                })}
              </p>
            </div>
            <button
              type="button"
              aria-label={t("common.close", { defaultValue: "Close" })}
              onClick={() => onDismiss(firstRequest.code)}
              className="rounded-full p-1 text-muted-foreground transition hover:bg-muted hover:text-foreground"
            >
              <X className="h-4 w-4" aria-hidden />
            </button>
          </div>

          <label className="mt-4 block text-[12.5px] font-medium text-foreground">
            {t("app.pairing.code", { defaultValue: "Pairing code" })}
          </label>
          <PairingCodeSlots
            value={value}
            disabled={Boolean(busyCode)}
            matched={Boolean(matchedRequest)}
            invalid={showNoMatch}
            ariaLabel={t("app.pairing.code", { defaultValue: "Pairing code" })}
            onChange={(next) => setValue(formatPairingCodeInput(next))}
          />

          <div className="mt-3 flex items-center justify-between gap-3 text-[12.5px] text-muted-foreground">
            <span>
              {matchedRequest
                ? t("app.pairing.matched", {
                    defaultValue: "Matched {{channel}}. Connecting...",
                    channel: channelLabel(matchedRequest.channel),
                  })
                : t("app.pairing.expiresInline", {
                    defaultValue: "Code expires {{expires}}.",
                    expires,
                  })}
            </span>
            {total > 1 ? (
              <span className="shrink-0">
                {t("app.pairing.queueCount", {
                  defaultValue: "{{count}} pending",
                  count: total,
                })}
              </span>
            ) : null}
          </div>

          {showNoMatch ? (
            <p className="mt-2 text-[12px] leading-5 text-destructive">
              {t("app.pairing.noMatch", {
                defaultValue: "No pending request matches this code.",
              })}
            </p>
          ) : null}

          {error ? (
            <p className="mt-2 text-[12px] leading-5 text-destructive">{error}</p>
          ) : null}
        </div>
      </div>
    </div>
  );
}

function PairingChannelBadge({ channel }: { channel: string }) {
  const presentation = pairingChannelPresentation(channel);
  const initials = presentation.initials;
  const color = presentation.color;
  const logoUrls = useMemo(
    () => logoFallbackUrls(presentation?.logoUrl),
    [presentation?.logoUrl],
  );
  const { logoUrl, onLogoError, onLogoLoad } = useLogoFallback(logoUrls);

  return (
    <div
      className="mt-0.5 grid h-10 w-10 shrink-0 place-items-center overflow-hidden rounded-2xl border bg-background shadow-sm"
      style={{
        borderColor: `${color}30`,
        boxShadow: `inset 0 0 0 1px ${color}14, 0 1px 2px rgba(15,23,42,0.06)`,
      }}
      aria-hidden
    >
      {logoUrl ? (
        <img
          src={logoUrl}
          alt=""
          decoding="async"
          loading="lazy"
          className="h-6 w-6 object-contain"
          onLoad={onLogoLoad}
          onError={onLogoError}
        />
      ) : presentation ? (
        <span className="text-[11px] font-bold tracking-[-0.02em]" style={{ color }}>
          {initials}
        </span>
      ) : (
        <ShieldCheck className="h-5 w-5" style={{ color }} />
      )}
    </div>
  );
}

function PairingCodeSlots({
  value,
  disabled,
  matched,
  invalid,
  ariaLabel,
  onChange,
}: {
  value: string;
  disabled: boolean;
  matched: boolean;
  invalid: boolean;
  ariaLabel: string;
  onChange: (value: string) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [focused, setFocused] = useState(false);
  const compact = compactPairingCode(value);
  const activeIndex = Math.min(compact.length, 7);
  const slots = Array.from({ length: 8 }, (_, index) => compact[index] ?? "");
  const renderSlot = (char: string, index: number) => {
    const highlighted = focused && index === activeIndex && !matched && !invalid;
    return (
      <div
        key={index}
        className={cn(
          "grid h-10 w-7 place-items-center rounded-xl border",
          "bg-background/80 font-mono text-[16px] font-semibold uppercase",
          "text-foreground shadow-[0_1px_1px_rgba(15,23,42,0.04)] transition",
          matched
            ? "border-emerald-500/45 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
            : invalid
              ? "border-destructive/55 bg-destructive/5 text-destructive"
              : highlighted
                ? "border-foreground/30 bg-background text-foreground"
                : char
                  ? "border-border/80 bg-background text-foreground"
                  : "border-border/55 bg-muted/35 text-muted-foreground",
        )}
      >
        {char || " "}
      </div>
    );
  };

  return (
    <div
      className={cn(
        "relative mt-2 rounded-2xl border border-transparent p-1",
        "transition duration-150",
        focused && !disabled ? "border-ring/20 bg-muted/35" : "bg-transparent",
      )}
      onClick={() => inputRef.current?.focus()}
    >
      <input
        ref={inputRef}
        value={value}
        aria-label={ariaLabel}
        inputMode="text"
        autoCapitalize="characters"
        autoComplete="off"
        autoCorrect="off"
        spellCheck={false}
        maxLength={9}
        disabled={disabled}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        onChange={(event) => onChange(event.target.value)}
        className="absolute inset-0 z-10 h-full w-full cursor-text opacity-0 disabled:cursor-default"
      />
      <div className="pointer-events-none flex items-center gap-1.5">
        {slots.slice(0, 4).map((char, index) => renderSlot(char, index))}
        <div className="mx-0.5 h-px w-2.5 rounded-full bg-muted-foreground/35" />
        {slots.slice(4).map((char, index) => renderSlot(char, index + 4))}
      </div>
    </div>
  );
}

function compactPairingCode(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9]/g, "").slice(0, 8).toUpperCase();
}

function formatPairingCodeInput(raw: string): string {
  const compact = compactPairingCode(raw);
  if (compact.length <= 4) return compact;
  return `${compact.slice(0, 4)}-${compact.slice(4)}`;
}

function normalizePairingCode(raw: string): string {
  return formatPairingCodeInput(raw);
}

function pairingChannelKey(channel: string): string {
  const raw = channel.trim().toLowerCase();
  if (!raw) return "";
  return raw.split(/[.:]/)[0] ?? raw;
}

function channelLabel(channel: string): string {
  return pairingChannelPresentation(channel).label;
}

function pairingChannelPresentation(channel: string) {
  const key = pairingChannelKey(channel);
  const plugin = channelUiPresentation(key);
  return {
    label: plugin?.displayName ?? channel,
    initials: plugin?.initials ?? channel.slice(0, 2).toUpperCase(),
    color: plugin?.color ?? "#10B981",
    logoUrl: plugin?.logoUrl,
  };
}

function formatPairingExpiry(seconds: number | null | undefined): string {
  if (seconds == null) return "soon";
  if (seconds <= 0) return "expired";
  if (seconds < 60) return `${seconds}s`;
  return `${Math.ceil(seconds / 60)} min`;
}

function resolveRuntimeSurface(
  surface: RuntimeSurface | null | undefined,
  fallback: RuntimeSurface,
): RuntimeSurface {
  if (isNativeRuntime(surface)) return "native";
  return surface ? toRuntimeSurface(surface) : fallback;
}

export default function App() {
  const { t } = useTranslation();
  const [state, setState] = useState<BootState>({ status: "loading" });
  const bootstrapSecretRef = useRef("");
  const handleModelNameChange = useCallback((modelName: string | null) => {
    setState((current) =>
      current.status === "ready" && current.modelName !== modelName
        ? { ...current, modelName }
        : current,
    );
  }, []);

  const refreshReadyClient = useCallback(
    async (client: KohakuClient, fallbackSurface: RuntimeSurface) => {
      const boot = await fetchBootstrap("", bootstrapSecretRef.current);
      const url = deriveWsUrl(boot.ws_path, boot.token, boot.ws_url);
      const runtimeSurface = resolveRuntimeSurface(boot.runtime_surface, fallbackSurface);
      const runtimeHost = createRuntimeHost(runtimeSurface, boot.runtime_capabilities);
      const tokenExpiresAt = boot.expires_in
        ? bootstrapTokenExpiresAt(boot.expires_in)
        : null;
      if (runtimeHost.socketFactory) {
        client.updateUrl(url, runtimeHost.socketFactory);
      } else {
        client.updateUrl(url);
      }
      client.updateMaxFrameBytes(boot.limits?.transport.max_frame_bytes);
      setState((current) =>
        current.status === "ready" && current.client === client
          ? {
              ...current,
              token: boot.api_token ?? "",
              tokenExpiresAt,
              modelName: boot.model_name ?? current.modelName,
              ingressLimits: boot.limits ?? current.ingressLimits,
              runtimeSurface,
              board: boot.runtime_capabilities?.board === true,
              superAgent: isSuperAgentEnabled(boot.runtime_capabilities),
            }
          : current,
      );
      return { token: boot.api_token ?? "", url };
    },
    [],
  );

  const bootstrapWithSecret = useCallback(
    (secret: string) => {
      let cancelled = false;
      (async () => {
        setState({ status: "loading" });
        try {
          const boot = await fetchBootstrap("", secret);
          if (cancelled) return;
          if (secret) saveSecret(secret);
          const url = deriveWsUrl(boot.ws_path, boot.token, boot.ws_url);
          const runtimeSurface = resolveRuntimeSurface(boot.runtime_surface, "browser");
          const runtimeHost = createRuntimeHost(runtimeSurface, boot.runtime_capabilities);
          const client = new KohakuClient({
            url,
            maxFrameBytes: boot.limits?.transport.max_frame_bytes,
            socketFactory: runtimeHost.socketFactory,
            onReauth: async () => {
              try {
                const refreshed = await refreshReadyClient(client, runtimeSurface);
                return refreshed.url;
              } catch (e) {
                if (
                  isBootstrapAuthRequired(e) ||
                  (e instanceof Error && /handshake_status_401\b/.test(e.message))
                ) {
                  return null;
                }
                throw e;
              }
            },
          });
          bootstrapSecretRef.current = secret;
          client.connect();
          setState({
            status: "ready",
            client,
            token: boot.api_token ?? "",
            tokenExpiresAt: boot.expires_in
              ? bootstrapTokenExpiresAt(boot.expires_in)
              : null,
            modelName: boot.model_name ?? null,
            ingressLimits: boot.limits ?? null,
            runtimeSurface,
            board: boot.runtime_capabilities?.board === true,
            superAgent: isSuperAgentEnabled(boot.runtime_capabilities),
          });
        } catch (e) {
          if (cancelled) return;
          if (isBootstrapAuthRequired(e)) {
            setState({ status: "auth", failed: !!secret });
          } else {
            setState({
              status: "error",
              message: e instanceof Error ? e.message : String(e),
            });
          }
        }
      })();
      return () => {
        cancelled = true;
      };
    },
    [refreshReadyClient],
  );

  useEffect(() => {
    if (state.status !== "ready" || state.tokenExpiresAt === null) return;
    const client = state.client;
    const timer = window.setTimeout(async () => {
      try {
        await refreshReadyClient(client, state.runtimeSurface);
      } catch (e) {
        if (isBootstrapAuthRequired(e)) {
          setState({ status: "auth", failed: !!bootstrapSecretRef.current });
        }
      }
    }, tokenRefreshDelayMs(state.tokenExpiresAt));
    return () => window.clearTimeout(timer);
  }, [refreshReadyClient, state]);

  useEffect(() => {
    const saved = consumeUrlBootstrapSecret() || loadSavedSecret();
    return bootstrapWithSecret(saved);
  }, [bootstrapWithSecret]);

  if (state.status === "loading") {
    return (
      // The same screen as index.html's (src/theme/boot-splash.css), so taking over from it
      // changes nothing on screen.
      <div className="boot-splash" role="status">
        <img
          className="boot-splash-icon"
          src="/brand/kohaku_icon_192.png"
          alt=""
          width={64}
          height={64}
          draggable={false}
        />
        <p className="boot-splash-row">
          <span className="boot-spinner" aria-hidden="true" />
          <span>{t("app.loading.boot")}</span>
        </p>
      </div>
    );
  }
  if (state.status === "auth") {
    return (
      <AuthForm
        failed={!!state.failed}
        onSecret={(s) => bootstrapWithSecret(s)}
      />
    );
  }
  if (state.status === "error") {
    const mobileActive = isMobileRuntimeActive();
    const mobileLogout = getMobileRuntime()?.transport.logout;
    return (
      <div className="flex h-full w-full items-center justify-center px-4 text-center">
        <div className="flex max-w-md flex-col items-center gap-3">
          <p className="text-lg font-semibold">{t("app.error.title")}</p>
          <p className="text-sm text-muted-foreground">{state.message}</p>
          {!mobileActive ? (
            <p className="text-xs text-muted-foreground">
              {t("app.error.gatewayHint")}
            </p>
          ) : null}
          <div className="mt-1 flex flex-wrap items-center justify-center gap-2">
            <Button
              type="button"
              onClick={() => bootstrapWithSecret(bootstrapSecretRef.current || loadSavedSecret())}
            >
              {t("common.retry", { defaultValue: "Retry" })}
            </Button>
            {mobileActive && mobileLogout ? (
              <Button
                type="button"
                variant="outline"
                onClick={() => void mobileLogout()}
              >
                {t("app.account.unpair", { defaultValue: "Unpair / Switch server" })}
              </Button>
            ) : null}
          </div>
        </div>
      </div>
    );
  }

  const handleLogout = () => {
    if (state.status === "ready") {
      state.client.close();
    }
    clearSavedSecret();
    if (isMobileRuntimeActive()) {
      const mobileLogout = getMobileRuntime()?.transport.logout;
      if (mobileLogout) {
        void mobileLogout();
        return;
      }
    }
    setState({ status: "auth" });
  };

  const handleNativeEngineRestart = async (): Promise<string> => {
    const runtimeHost = createRuntimeHost(state.runtimeSurface);
    if (!runtimeHost.restartEngine) {
      throw new Error("native engine restart is unavailable");
    }
    rememberRestartRoute();
    try {
      window.localStorage.setItem(RESTART_STARTED_KEY, String(Date.now()));
    } catch {
      // ignore storage errors
    }
    try {
      await runtimeHost.restartEngine();
      const refreshed = await refreshReadyClient(state.client, state.runtimeSurface);
      return refreshed.token;
    } finally {
      try {
        window.localStorage.removeItem(RESTART_STARTED_KEY);
        window.localStorage.removeItem(RESTART_ROUTE_KEY);
      } catch {
        // ignore storage errors
      }
    }
  };

  return (
    <ClientProvider
      client={state.client}
      token={state.token}
      modelName={state.modelName}
      ingressLimits={state.ingressLimits}
      superAgent={state.superAgent}
      board={state.board && (!isMobileRuntimeActive() || mobileOwnerCapability())}
    >
      <Shell
        runtimeSurface={state.runtimeSurface}
        onModelNameChange={handleModelNameChange}
        onLogout={handleLogout}
        onNativeEngineRestart={handleNativeEngineRestart}
      />
    </ClientProvider>
  );
}

function Shell({
  runtimeSurface,
  onModelNameChange,
  onLogout,
  onNativeEngineRestart,
}: {
  runtimeSurface: RuntimeSurface;
  onModelNameChange: (modelName: string | null) => void;
  onLogout: () => void;
  onNativeEngineRestart: () => Promise<string>;
}) {
  const { t, i18n } = useTranslation();
  const { client, getToken } = useClient();
  const superAgent = useSuperAgentEnabled();
  const projectsOwnerAllowed = !isMobileRuntimeActive() || mobileOwnerCapability();
  const board = useClient().board === true && projectsOwnerAllowed;
  const canOpenProjects = board || superAgent;
  const boardTitle = board ? t("board.title", { defaultValue: "Board" }) : t("sidebar.projects", { defaultValue: "Projects" });
  const { theme, toggle } = useTheme();
  const {
    sessions,
    loading,
    error: sessionsError,
    refresh,
    createChat,
    forkChat,
    deleteChat,
    getSessionAutomations,
  } = useSessions();
  const {
    state: sidebarState,
    loading: sidebarStateLoading,
    update: updateSidebarState,
  } =
    useSidebarState(sessions, !loading && !sessionsError);
  const initialRouteRef = useRef<ShellRoute | null>(null);
  if (!initialRouteRef.current) initialRouteRef.current = readShellRoute();
  const [activeKey, setActiveKey] = useState<string | null>(
    initialRouteRef.current.activeKey,
  );
  const [view, setView] = useState<ShellView>(initialRouteRef.current.view);
  const [landingMode, setLandingMode] = useState<"home" | "manual">(() => (
    superAgent
    && initialRouteRef.current!.view === "chat"
    && initialRouteRef.current!.activeKey === null
      ? "home"
      : "manual"
  ));
  const [homeDraftWorkspaceScope, setHomeDraftWorkspaceScope] =
    useState<WorkspaceScopePayload | null>(null);
  const homeAllocatingRef = useRef(false);
  const [hasVisitedProjects, setHasVisitedProjects] = useState(
    () => initialRouteRef.current!.view === "projects",
  );
  const [expandedProjectIds, setExpandedProjectIds] = useState<Set<string>>(() => new Set());
  const projectsScrollTopRef = useRef(0);
  const projectsRestoreFocusIdRef = useRef<string | null>(null);
  const [projectsRestoreFocusId, setProjectsRestoreFocusId] = useState<string | null>(null);
  const projectsOriginRouteRef = useRef<ShellRoute | null>(null);
  const [temporarySessions, setTemporarySessions] = useState<Record<string, ChatSummary>>({});
  useTaskNotifications(useCallback((chatId: string) => {
    const key = `websocket:${chatId}`;
    return {
      temporary: !!temporarySessions[key],
      threadTitle: sidebarState.title_overrides[key] || sessions.find((s) => s.key === key)?.title,
    };
  }, [sessions, sidebarState.title_overrides, temporarySessions]));
  const [temporaryChatEnabled, setTemporaryChatEnabled] = useState(false);
  const [settingsInitialSection, setSettingsInitialSection] =
    useState<SettingsSectionKey>(initialRouteRef.current.settingsSection);
  const [hostSidebarOpen, setHostSidebarOpen] =
    useState<boolean>(readSidebarOpen);
  const [hostSidebarWidth, setHostSidebarWidth] = useState<number>(readSidebarWidth);
  const [hostSidebarResizing, setHostSidebarResizing] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const sidebarDocked = useMediaQuery(SIDEBAR_DOCK_MEDIA_QUERY);
  const [sessionSearchOpen, setSessionSearchOpen] = useState(false);
  const topicSessions = sessions;
  const [pendingDelete, setPendingDelete] = useState<{
    items: SidebarDeleteItem[];
    automations?: SessionAutomationJob[];
  } | null>(null);
  const [pendingRename, setPendingRename] = useState<{
    key: string;
    label: string;
  } | null>(null);
  const [pendingProjectRename, setPendingProjectRename] = useState<{
    key: string;
    label: string;
  } | null>(null);
  const restartSawDisconnectRef = useRef(false);
  const [restartToast, setRestartToast] = useState<string | null>(null);
  const [copyToast, setCopyToast] = useState<string | null>(null);
  // Keep conditionally rendered overlays mounted through their exit animation.
  const sessionSearchPresence = useExitPresence(sessionSearchOpen ? true : null);
  const deletePresence = useExitPresence(pendingDelete);
  const renamePresence = useExitPresence(pendingRename);
  const projectRenamePresence = useExitPresence(pendingProjectRename);
  const restartToastPresence = useExitPresence(restartToast);
  const copyToastPresence = useExitPresence(copyToast);
  const copyToastTimerRef = useRef<number | null>(null);
  const [isRestarting, setIsRestarting] = useState(false);
  const [pairingRequests, setPairingRequests] = useState<PairingRequestInfo[]>([]);
  const [pairingBusyCode, setPairingBusyCode] = useState<string | null>(null);
  const [pairingError, setPairingError] = useState<string | null>(null);
  const pairingRefreshRef = useRef<Promise<number> | null>(null);
  const [snoozedPairingCodes, setSnoozedPairingCodes] = useState<Map<string, number>>(
    () => new Map(),
  );
  const [runningChatIds, setRunningChatIds] = useState<Set<string>>(() => new Set());
  const [updatedChatIds, setUpdatedChatIds] = useState<Set<string>>(readSessionUpdateChatIds);
  const [workspaces, setWorkspaces] = useState<WorkspacesPayload | null>(null);
  const workspacesRequestRef = useRef<Promise<void> | null>(null);
  const skillCatalog = useSkillsCatalog(getToken);
  const skills = skillCatalog.skills;
  const pageVisible = usePageVisibility();
  const [settingsSnapshot, setSettingsSnapshot] = useState<SettingsPayload | null>(null);
  const settingsReadVersionRef = useRef(0);
  const applySettingsSnapshot = useCallback((payload: SettingsPayload) => {
    // A mutation result supersedes any catalog read already in flight.
    settingsReadVersionRef.current += 1;
    setSettingsSnapshot(payload);
  }, []);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);
  const [draftWorkspaceScope, setDraftWorkspaceScope] =
    useState<WorkspaceScopePayload | null>(null);
  const [workspaceOverrides, setWorkspaceOverrides] =
    useState<Record<string, WorkspaceScopePayload>>({});
  const runningChatIdsRef = useRef<Set<string>>(new Set());
  const activeChatIdRef = useRef<string | null>(null);
  const pendingCreatedSessionKeyRef = useRef<string | null>(null);
  const temporarySessionsRef = useRef<Record<string, ChatSummary>>({});
  const effectiveRuntimeSurface =
    settingsSnapshot?.surface ?? settingsSnapshot?.runtime_surface ?? runtimeSurface;
  const desktopTitleBar = document.querySelector<HTMLElement>(
    ".desktop-window-controls #desktop-title-bar",
  );
  const showHostChrome = !desktopTitleBar
    && !isMobileRuntimeActive() && isNativeRuntime(effectiveRuntimeSurface);
  const showMainSidebar = view !== "settings";
  const activeTemporarySession = activeKey ? temporarySessions[activeKey] ?? null : null;
  const temporaryChatId = activeTemporarySession?.chatId ?? null;
  const temporaryChatActive = view === "chat" && temporaryChatId !== null;
  const temporaryChatRequested = temporaryChatActive || temporaryChatEnabled;
  const temporarySessionList = useMemo(
    () => Object.values(temporarySessions).sort((a, b) => (
      Date.parse(b.createdAt ?? "") - Date.parse(a.createdAt ?? "")
    )),
    [temporarySessions],
  );
  const temporaryChatIds = useMemo(
    () => temporarySessionList.map((session) => session.chatId),
    [temporarySessionList],
  );

  const navigate = useCallback(
    (route: ShellRoute, options?: { replace?: boolean }) => {
      setActiveKey(route.activeKey);
      setView(route.view);
      setSettingsInitialSection(route.settingsSection);
      writeShellRoute(route, options?.replace);
    },
    [],
  );

  useEffect(() => {
    if (view === "projects" && !canOpenProjects) {
      navigate({ view: "chat", activeKey, settingsSection: "overview" }, { replace: true });
    }
  }, [activeKey, navigate, canOpenProjects, view]);

  useEffect(() => {
    if (view === "projects" && canOpenProjects) {
      setHasVisitedProjects(true);
      if (projectsRestoreFocusIdRef.current) {
        setProjectsRestoreFocusId(projectsRestoreFocusIdRef.current);
      }
    }
  }, [canOpenProjects, view]);

  useEffect(() => {
    const applyRoute = () => {
      const route = readShellRoute();
      setActiveKey(route.activeKey);
      setView(route.view);
      setSettingsInitialSection(route.settingsSection);
      setWorkspaceError(null);
      if (route.view === "chat" && !route.activeKey) {
        setDraftWorkspaceScope(null);
        setLandingMode("home");
      } else if (route.view === "chat" && route.activeKey) {
        setLandingMode(route.activeKey === sidebarState.home_session_key ? "home" : "manual");
      }
    };
    window.addEventListener("hashchange", applyRoute);
    window.addEventListener("popstate", applyRoute);
    return () => {
      window.removeEventListener("hashchange", applyRoute);
      window.removeEventListener("popstate", applyRoute);
    };
  }, [sidebarState.home_session_key]);

  useEffect(() => {
    temporarySessionsRef.current = temporarySessions;
  }, [temporarySessions]);

  useEffect(() => {
    if (view === "chat" && !activeKey) return;
    setTemporaryChatEnabled(false);
  }, [activeKey, view]);

  useEffect(() => () => {
    for (const session of Object.values(temporarySessionsRef.current)) {
      client.discardTemporaryChat(session.chatId);
    }
  }, [client]);

  useEffect(() => {
    let cancelled = false;
    const load = () => {
      const version = ++settingsReadVersionRef.current;
      fetchSettings(getToken())
        .then((payload) => {
          if (!cancelled && settingsReadVersionRef.current === version) {
            setSettingsSnapshot(payload);
          }
        })
        .catch(() => {
          // Keep the last known catalog usable during a transient refresh failure.
        });
    };
    load();
    // Another client changed app-level settings: reload the shared projection
    // so the composer's model presets and the settings surface stay in sync.
    const unsubscribe = client.onSettingsUpdated(load);
    const unsubscribeModel = client.onRuntimeModelUpdate((modelName) => {
      onModelNameChange(modelName);
      load();
    });
    return () => {
      cancelled = true;
      unsubscribe();
      unsubscribeModel();
    };
  }, [client, getToken, onModelNameChange]);

  useEffect(() => {
    try {
      window.localStorage.setItem(
        SIDEBAR_STORAGE_KEY,
        hostSidebarOpen ? "1" : "0",
      );
    } catch {
      // ignore storage errors (private mode, etc.)
    }
  }, [hostSidebarOpen]);

  useEffect(() => {
    writeSessionUpdateChatIds(updatedChatIds);
  }, [updatedChatIds]);

  const refreshPairingRequests = useCallback((): Promise<number> => {
    if (pairingRefreshRef.current) return pairingRefreshRef.current;

    const request = (async () => {
      try {
        const payload = await fetchPairingRequests(getToken());
        const requests = Array.isArray(payload.requests) ? payload.requests : [];
        setPairingRequests(requests);
        setSnoozedPairingCodes((current) => {
          if (current.size === 0) return current;
          const activeCodes = new Set(requests.map((request) => request.code));
          const now = Date.now();
          const next = new Map(
            Array.from(current).filter(
              ([code, snoozedUntil]) => activeCodes.has(code) && snoozedUntil > now,
            ),
          );
          return next.size === current.size ? current : next;
        });
        return requests.length;
      } catch {
        // Pairing is an opportunistic WebUI affordance. The slash command path
        // remains available if this polling request fails.
        return 0;
      }
    })();
    const clearRequest = () => {
      if (pairingRefreshRef.current === request) pairingRefreshRef.current = null;
    };
    pairingRefreshRef.current = request;
    void request.then(clearRequest, clearRequest);
    return request;
  }, [getToken]);

  useEffect(() => {
    if (!pageVisible) return undefined;
    if (isMobileRuntimeActive() && !mobileOwnerCapability()) return undefined;

    let disposed = false;
    let timer: number | null = null;
    const poll = async () => {
      const requestCount = await refreshPairingRequests();
      if (disposed) return;
      timer = window.setTimeout(
        () => void poll(),
        requestCount > 0 ? PAIRING_POLL_INTERVAL_MS : PAIRING_IDLE_POLL_INTERVAL_MS,
      );
    };
    void poll();
    return () => {
      disposed = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [pageVisible, refreshPairingRequests]);

  const activeSession = useMemo<ChatSummary | null>(() => {
    if (!activeKey) return null;
    if (temporarySessions[activeKey]) return temporarySessions[activeKey];
    return sessions.find((s) => s.key === activeKey) ?? null;
  }, [sessions, activeKey, temporarySessions]);
  const runningChatIdList = useMemo(() => Array.from(runningChatIds), [runningChatIds]);
  const updatedChatIdList = useMemo(() => Array.from(updatedChatIds), [updatedChatIds]);
  const recoveryChatIdList = useMemo(
    () => sessions
      .filter((session) => (
        session.recoveryState?.status === "awaiting_user"
        || session.recoveryState?.status === "failed"
      ))
      .map((session) => session.chatId),
    [sessions],
  );
  const activePaneSession = activeSession;
  const activeChatId = activePaneSession?.chatId ?? null;
  const homeSessionKey = superAgent ? sidebarState.home_session_key ?? null : null;
  const isHome = superAgent
    && view === "chat"
    && !temporaryChatRequested
    && (
      (activeKey === null && landingMode === "home")
      || (homeSessionKey !== null && activeKey === homeSessionKey)
    );
  const [homeProposalState, setHomeProposalState] = useState<{
    sessionKey: string; proposals: WorkProposalPayload[];
  } | null>(null);
  const [dismissedHomeProposals, setDismissedHomeProposals] = useState<ReadonlySet<string>>(() =>
    loadDismissedWorkProposals(),
  );
  const onHomeProposals = useCallback((sessionKey: string, proposals: WorkProposalPayload[]) => {
    if (sessionKey !== homeSessionKey) return;
    setHomeProposalState(current => (
      current?.sessionKey === sessionKey && JSON.stringify(current.proposals) === JSON.stringify(proposals)
        ? current : { sessionKey, proposals }
    ));
  }, [homeSessionKey]);
  const onDismissProposal = useCallback((proposalId: string) => {
    if (!homeSessionKey) return;
    setDismissedHomeProposals(current => {
      const next = new Set([...current, `${homeSessionKey}\0${proposalId}`]);
      saveDismissedWorkProposals(next);
      return next;
    });
  }, [homeSessionKey]);
  const transcriptProposals = useMemo(() => (
    homeProposalState?.sessionKey === homeSessionKey
      ? homeProposalState.proposals.filter(p => !dismissedHomeProposals.has(`${homeSessionKey}\0${p.proposal_id}`))
      : []
  ), [dismissedHomeProposals, homeProposalState, homeSessionKey]);
  useEffect(() => {
    if (!superAgent || view !== "projects" || !homeSessionKey || !projectsOwnerAllowed) return;
    const controller = new AbortController();
    let version = 0;
    const readHome = async () => {
      const readVersion = ++version;
      try {
        const thread = await fetchWebuiThread(getToken(), homeSessionKey, {
          limit: 40, direction: "latest", signal: controller.signal,
        });
        if (controller.signal.aborted || readVersion !== version) return;
        if (thread?.sessionKey === homeSessionKey && Array.isArray(thread.messages)) {
          onHomeProposals(homeSessionKey, extractWorkProposals(thread.messages, thread.sessionKey, homeSessionKey));
        }
      } catch {
        // An unavailable Home read cannot create or replay a dispatch intent.
      }
    };
    const onReturn = () => { if (document.visibilityState !== "hidden") void readHome(); };
    void readHome();
    window.addEventListener("focus", onReturn);
    window.addEventListener("nanobot-native-resume", onReturn);
    document.addEventListener("visibilitychange", onReturn);
    return () => {
      controller.abort();
      window.removeEventListener("focus", onReturn);
      window.removeEventListener("nanobot-native-resume", onReturn);
      document.removeEventListener("visibilitychange", onReturn);
    };
  }, [getToken, homeSessionKey, onHomeProposals, projectsOwnerAllowed, superAgent, view]);
  const projectsOverview = useProjectsOverview({
    expandedIds: view === "projects" ? expandedProjectIds : undefined,
    enabled: superAgent
      && (view === "projects" || isHome || (view === "chat" && activeKey !== null && !temporaryChatActive)),
    polling: (overview) => (
      view === "projects" || isHome
      || findLinkedProjectChat(overview?.projects ?? [], activeKey, activeChatId) !== null
        ? "timed" : "invalidation"
    ),
  });
  const pendingProposals = projectsOverview.overview?.work_proposals;
  const homeProposals = pendingProposals
    ? [...pendingProposals, ...transcriptProposals.filter(p => p.mode === "confirm_decision")]
    : transcriptProposals.filter(p => !p.managed);
  const [focusDecisionJump, setFocusDecisionJump] = useState<{
    projectId: string;
    decisionEntryId: string;
  } | null>(null);

  useEffect(() => {
    if (
      view !== "chat"
      || landingMode !== "home"
      || activeKey !== null
      || temporaryChatEnabled
      || sidebarStateLoading
      || homeAllocatingRef.current
      || !homeSessionKey
    ) return;
    if (loading || sessions.some((session) => session.key === homeSessionKey)) {
      navigate({
        view: "chat",
        activeKey: homeSessionKey,
        settingsSection: "overview",
      }, { replace: true });
    }
  }, [
    activeKey,
    homeSessionKey,
    landingMode,
    loading,
    navigate,
    sessions,
    sidebarStateLoading,
    temporaryChatEnabled,
    view,
  ]);
  useEffect(() => {
    activeChatIdRef.current = activeChatId;
    if (!activeChatId) return;
    setUpdatedChatIds((current) => {
      if (!current.has(activeChatId)) return current;
      const next = new Set(current);
      next.delete(activeChatId);
      return next;
    });
  }, [activeChatId]);
  const activeWorkspaceScope = useMemo<WorkspaceScopePayload | null>(() => {
    if (temporaryChatRequested) {
      return workspaces?.default_scope
        ? normalizeWorkspaceScope(scopeWithAccessMode(workspaces.default_scope, "restricted"))
        : null;
    }
    if (isHome) {
      if (activeChatId) {
        const raw = workspaceOverrides[activeChatId]
          ?? activePaneSession?.workspaceScope
          ?? workspaces?.default_scope
          ?? null;
        return raw ? normalizeWorkspaceScope(scopeWithAccessMode(raw, "restricted")) : null;
      }
      const raw = homeDraftWorkspaceScope
        ?? (workspaces?.default_scope
          ? scopeWithAccessMode(workspaces.default_scope, "restricted")
          : null);
      return raw ? normalizeWorkspaceScope(scopeWithAccessMode(raw, "restricted")) : null;
    }
    if (activeChatId && workspaceOverrides[activeChatId]) {
      return workspaceOverrides[activeChatId];
    }
    if (activePaneSession?.workspaceScope) {
      return activePaneSession.workspaceScope;
    }
    return draftWorkspaceScope ?? workspaces?.default_scope ?? null;
  }, [
    activeChatId,
    activePaneSession?.workspaceScope,
    draftWorkspaceScope,
    homeDraftWorkspaceScope,
    isHome,
    temporaryChatRequested,
    workspaceOverrides,
    workspaces?.default_scope,
  ]);
  const refreshWorkspaces = useCallback((): Promise<void> => {
    if (workspacesRequestRef.current) return workspacesRequestRef.current;
    const request = (async () => {
      try {
        const payload = await fetchWorkspaces(getToken());
        setWorkspaces(payload);
      } catch {
        setWorkspaces(null);
      } finally {
        workspacesRequestRef.current = null;
      }
    })();
    workspacesRequestRef.current = request;
    return request;
  }, [getToken]);

  const pickWorkspaceFolder = useCallback(async (): Promise<string | null> => {
    if (!workspaces?.controls.can_pick_folder) return null;
    const response = await client.requestMutation<{ path?: unknown }>(
      "workspace.pick_folder",
      {},
      300_000,
    );
    return typeof response.path === "string" ? response.path : null;
  }, [client, workspaces?.controls.can_pick_folder]);

  useEffect(() => {
    void refreshWorkspaces();
  }, [refreshWorkspaces]);

  useEffect(() => {
    if (loading) return;
    const knownChatIds = new Set(sessions.map((session) => session.chatId));
    setUpdatedChatIds((current) => {
      const next = new Set(
        Array.from(current).filter((chatId) => knownChatIds.has(chatId)),
      );
      return next.size === current.size ? current : next;
    });
    setWorkspaceOverrides((current) => {
      const entries = Object.entries(current).filter(([chatId]) => knownChatIds.has(chatId));
      return entries.length === Object.keys(current).length ? current : Object.fromEntries(entries);
    });
  }, [loading, sessions]);


  useEffect(() => {
    if (loading) return;
    const pendingCreatedKey = pendingCreatedSessionKeyRef.current;
    if (pendingCreatedKey && sessions.some((session) => session.key === pendingCreatedKey)) {
      pendingCreatedSessionKeyRef.current = null;
    }
    if (!activeKey) return;
    const currentRoute = readShellRoute();
    if (currentRoute.temporary) {
      if (temporarySessions[activeKey]) return;
      navigate(defaultShellRoute(), { replace: true });
      return;
    }
    if (sessions.some((session) => session.key === activeKey)) return;
    // WebKit can commit the route before useSessions' optimistic insert.
    // Keep that just-created destination valid until the session list catches up.
    if (pendingCreatedKey === activeKey) return;
    // A list request that failed cannot prove that a saved chat was deleted.
    if (sessionsError) return;
    if (activeKey === homeSessionKey) {
      setLandingMode("home");
    }
    navigate(
      currentRoute.view === "chat"
        ? defaultShellRoute()
        : {
            ...currentRoute,
            activeKey: null,
          },
      { replace: true },
    );
  }, [activeKey, homeSessionKey, loading, navigate, sessions, sessionsError, temporarySessions]);

  useEffect(() => {
    return client.onSessionUpdate((chatId, scope, workspaceScope) => {
      if (scope === "metadata") void refreshWorkspaces();
      if (scope === "thread") {
        setUpdatedChatIds((current) => {
          const next = new Set(current);
          if (activeChatIdRef.current === chatId) {
            next.delete(chatId);
          } else {
            next.add(chatId);
          }
          return next.size === current.size && next.has(chatId) === current.has(chatId)
            ? current
            : next;
        });
      }
      if (!workspaceScope) return;
      const next = normalizeWorkspaceScope(workspaceScope);
      setWorkspaceOverrides((current) => ({
        ...current,
        [chatId]: next,
      }));
      if (activeChatIdRef.current === chatId) {
        setDraftWorkspaceScope(next);
        setWorkspaceError(null);
      }
      void refreshWorkspaces();
    });
  }, [client, refreshWorkspaces]);

  useEffect(() => {
    return client.onError((error) => {
      if (error.kind !== "workspace_scope_rejected") return;
      if (error.chatId && error.chatId !== activeChatIdRef.current) return;
      setWorkspaceError(error.reason === "harness_workspace_locked"
        ? t("thread.harness.workspaceLocked", { defaultValue: "Claude Code locked this working folder." })
        : t("errors.workspaceScopeRejected.body"));
      void refreshWorkspaces();
    });
  }, [client, refreshWorkspaces, t]);

  useEffect(() => {
    if (loading) return;
    const activeRunIds = sessions
      .filter((session) => typeof session.runStartedAt === "number")
      .map((session) => session.chatId);
    if (activeRunIds.length === 0) return;

    for (const chatId of activeRunIds) {
      client.attach(chatId);
    }
    setRunningChatIds((current) => {
      let changed = false;
      const next = new Set(current);
      for (const chatId of activeRunIds) {
        if (!next.has(chatId)) changed = true;
        next.add(chatId);
      }
      if (!changed) return current;
      runningChatIdsRef.current = next;
      return next;
    });
    setUpdatedChatIds((current) => {
      let changed = false;
      const next = new Set(current);
      for (const chatId of activeRunIds) {
        if (next.delete(chatId)) changed = true;
      }
      return changed ? next : current;
    });
  }, [client, loading, sessions]);

  const closeHostSidebar = useCallback(() => {
    setHostSidebarOpen(false);
  }, []);

  const openHostSidebar = useCallback(() => {
    setHostSidebarOpen(true);
  }, []);

  const closeMobileSidebar = useCallback(() => {
    setMobileSidebarOpen(false);
  }, []);

  useMobileBack(useCallback(() => {
    if (pendingDelete) {
      setPendingDelete(null);
      return true;
    }
    if (pendingRename) {
      setPendingRename(null);
      return true;
    }
    if (pendingProjectRename) {
      setPendingProjectRename(null);
      return true;
    }
    if (sessionSearchOpen) {
      setSessionSearchOpen(false);
      return true;
    }
    if (mobileSidebarOpen) {
      setMobileSidebarOpen(false);
      return true;
    }
    if (view !== "chat") {
      if (view === "projects" && projectsOriginRouteRef.current) {
        navigate(projectsOriginRouteRef.current, { replace: true });
        return true;
      }
      navigate({ view: "chat", activeKey, settingsSection: "overview" }, { replace: true });
      return true;
    }
    return false;
  }, [activeKey, mobileSidebarOpen, navigate, pendingDelete, pendingProjectRename, pendingRename, sessionSearchOpen, view]));

  const toggleSidebar = useCallback(() => {
    if (sidebarDocked) {
      setHostSidebarOpen((v) => !v);
    } else {
      setMobileSidebarOpen((v) => !v);
    }
  }, [sidebarDocked]);

  const applyWorkspaceScope = useCallback(
    (scope: WorkspaceScopePayload) => {
      const next = normalizeWorkspaceScope(scope);
      setWorkspaceError(null);
      if (activeChatId) {
        if (temporaryChatActive) {
          setTemporarySessions((current) => {
            if (!activeKey || !current[activeKey]) return current;
            return {
              ...current,
              [activeKey]: { ...current[activeKey], workspaceScope: next },
            };
          });
        } else {
          const effective = isHome
            ? normalizeWorkspaceScope(scopeWithAccessMode(next, "restricted"))
            : next;
          // The server owns the session scope. Reflect the selection and apply
          // it as an explicit control mutation before the next message.
          setWorkspaceOverrides((current) => ({ ...current, [activeChatId]: effective }));
          client.setWorkspaceScope(activeChatId, effective);
        }
        return;
      }
      if (isHome) {
        setHomeDraftWorkspaceScope(
          normalizeWorkspaceScope(scopeWithAccessMode(next, "restricted")),
        );
        return;
      }
      setDraftWorkspaceScope(next);
    },
    [activeChatId, activeKey, client, isHome, temporaryChatActive],
  );

  const acknowledgeWorkspaceScope = useCallback((chatId: string, scope: WorkspaceScopePayload) => {
    const next = normalizeWorkspaceScope(scope);
    setWorkspaceOverrides((current) => ({ ...current, [chatId]: next }));
    if (activeChatIdRef.current === chatId) {
      setDraftWorkspaceScope(next);
      setWorkspaceError(null);
    }
  }, []);

  const onCreateChat = useCallback(async (
    workspaceScope?: WorkspaceScopePayload | null,
    _initialMessage?: string,
    modelPreset?: string | null,
    options?: { fullAccess?: boolean; harness?: ChatHarness; reasoningEffort?: string | null },
  ) => {
    try {
      const scope = workspaceScope ?? activeWorkspaceScope;
      const chatId = await (options?.harness === "claude_sdk"
        ? createChat(scope, modelPreset, options.harness, options?.reasoningEffort)
        : options?.reasoningEffort
          ? createChat(scope, modelPreset, undefined, options.reasoningEffort)
          : createChat(scope, modelPreset));
      const key = `websocket:${chatId}`;
      let acknowledgedScope: WorkspaceScopePayload | null = null;
      if (options?.fullAccess) {
        try {
          const prepared = await prepareNewChatFullAccess(client, getToken(), chatId);
          if (!prepared.workspace_permissions.can_enable_full) {
            throw new FullAccessSetupError(
              prepared.workspace_permissions.full_access_unavailable_reason ?? null,
            );
          }
          const activated = await setWorkspaceAccessMode(client, {
            chat_id: chatId,
            mode: "full",
            expected_runtime_id: prepared.workspace_permissions.runtime_id,
            expected_permission_revision: prepared.workspace_permissions.revision,
            source_token: prepared.workspace_permissions.source_token,
            full_confirmation_id: prepared.full_confirmation_id,
          });
          acknowledgedScope = activated.workspace_scope;
          acknowledgeWorkspaceScope(chatId, activated.workspace_scope);
        } catch (error) {
          // The first message was not sent, so the chat made for it would stay
          // empty. Remove it rather than leave an empty chat in the sidebar.
          void deleteChat(key).catch(() => {});
          throw error;
        }
      }
      pendingCreatedSessionKeyRef.current = key;
      navigate({
        view: "chat",
        activeKey: key,
        settingsSection: "overview",
      });
      setMobileSidebarOpen(false);
      const effectiveScope = acknowledgedScope ?? scope;
      if (effectiveScope) {
        setWorkspaceOverrides((current) => ({
          ...current,
          [chatId]: normalizeWorkspaceScope(effectiveScope),
        }));
      }
      return chatId;
    } catch (e) {
      console.error("Failed to create chat", e);
      if (e instanceof Error && e.message.startsWith("workspace_scope_rejected:")) {
        setHomeDraftWorkspaceScope(null);
        setDraftWorkspaceScope(workspaces?.default_scope
          ? normalizeWorkspaceScope(workspaces.default_scope)
          : null);
        setWorkspaceError(t("errors.workspaceScopeRejected.body"));
      } else if (e instanceof Error && e.message.startsWith("harness_")) {
        setWorkspaceError(e.message === "harness_unavailable"
          ? t("thread.harness.unavailable", { defaultValue: "Claude Code requires the Claude Agent SDK." })
          : t("thread.harness.createFailed", { defaultValue: "Claude Code could not open this chat. Try again." }));
      } else if (options?.fullAccess) {
        // The composer that asked for Full owns this message; reporting it
        // here as well would show the same failure twice.
        throw e instanceof FullAccessSetupError ? e : new FullAccessSetupError(null);
      }
      return null;
    }
  }, [activeWorkspaceScope, acknowledgeWorkspaceScope, client, createChat, deleteChat, getToken, navigate, t, workspaces?.default_scope]);

  const onCreateHomeChat = useCallback(async (
    workspaceScope?: WorkspaceScopePayload | null,
    initialMessage?: string,
    modelPreset?: string | null,
    options?: { fullAccess?: boolean; harness?: ChatHarness; reasoningEffort?: string | null },
  ) => {
    homeAllocatingRef.current = true;
    try {
      const restrictedScope = workspaceScope
        ? normalizeWorkspaceScope(scopeWithAccessMode(workspaceScope, "restricted"))
        : workspaces?.default_scope
          ? normalizeWorkspaceScope(scopeWithAccessMode(workspaces.default_scope, "restricted"))
          : null;
      const chatId = await onCreateChat(
        restrictedScope,
        initialMessage,
        modelPreset,
        options?.reasoningEffort ? { reasoningEffort: options.reasoningEffort } : undefined,
      );
      if (chatId) {
        const key = `websocket:${chatId}`;
        setLandingMode("home");
        setHomeDraftWorkspaceScope(null);
        void updateSidebarState((current) => (
          current.home_session_key ? current : { ...current, home_session_key: key }
        ));
      }
      return chatId;
    } finally {
      homeAllocatingRef.current = false;
    }
  }, [onCreateChat, updateSidebarState, workspaces?.default_scope]);

  const onCreateTemporaryChat = useCallback(
    async (
      workspaceScope?: WorkspaceScopePayload | null,
      initialMessage?: string,
      modelPreset?: string | null,
    ) => {
      try {
        const chatId = await client.newTemporaryChat();
        const session = createTemporaryChatSession(chatId);
        const restrictedScope = workspaceScope
          ? normalizeWorkspaceScope(scopeWithAccessMode(workspaceScope, "restricted"))
          : null;
        const nextSession: ChatSummary = {
          ...session,
          preview: initialMessage ?? "",
          modelPreset: modelPreset ?? null,
          ...(restrictedScope ? { workspaceScope: restrictedScope } : {}),
        };
        setTemporarySessions((current) => ({
          ...current,
          [nextSession.key]: nextSession,
        }));
        setTemporaryChatEnabled(false);
        setWorkspaceError(null);
        setSessionSearchOpen(false);
        navigate({
          view: "chat",
          activeKey: nextSession.key,
          settingsSection: "overview",
          temporary: true,
        });
        setMobileSidebarOpen(false);
        return nextSession.chatId;
      } catch (error) {
        console.error("Failed to create temporary chat", error);
        return null;
      }
    },
    [client, navigate],
  );

  const onForkChat = useCallback(async (
    sourceChatId: string,
    beforeUserIndex: number,
  ) => {
    try {
      const sourceSession = sessions.find((session) => session.chatId === sourceChatId);
      const sourceTitle = sourceSession
        ? displayTitle(sourceSession, sidebarState.title_overrides, t("chat.newChat"))
        : t("chat.newChat");
      const chatId = await forkChat(
        sourceChatId,
        beforeUserIndex,
        t("chat.forkTitle", { title: sourceTitle }),
      );
      navigate({
        view: "chat",
        activeKey: `websocket:${chatId}`,
        settingsSection: "overview",
      });
      setMobileSidebarOpen(false);
      return chatId;
    } catch (e) {
      console.error("Failed to fork chat", e);
      return null;
    }
  }, [forkChat, navigate, sessions, sidebarState.title_overrides, t]);

  const onGoHome = useCallback(() => {
    setLandingMode("home");
    setTemporaryChatEnabled(false);
    setDraftWorkspaceScope(null);
    setWorkspaceError(null);
    setSessionSearchOpen(false);
    setMobileSidebarOpen(false);
    const targetHomeKey = homeSessionKey && (loading || sessions.some((s) => s.key === homeSessionKey))
      ? homeSessionKey
      : null;
    navigate({
      view: "chat",
      activeKey: targetHomeKey,
      settingsSection: "overview",
    });
  }, [homeSessionKey, loading, navigate, sessions]);

  const onNewManualChat = useCallback(() => {
    setLandingMode("manual");
    setTemporaryChatEnabled(false);
    setDraftWorkspaceScope(null);
    setWorkspaceError(null);
    setSessionSearchOpen(false);
    setMobileSidebarOpen(false);
    navigate(defaultShellRoute());
  }, [navigate]);

  const onNewChat = onNewManualChat;

  // Start a fresh Kohaku conversation. The previous one stays available as an
  // ordinary chat; Projects and memory carry the long-lived context forward.
  const onNewHomeConversation = useCallback(() => {
    void updateSidebarState((current) => (
      current.home_session_key ? { ...current, home_session_key: null } : current
    ));
    setLandingMode("home");
    setTemporaryChatEnabled(false);
    setDraftWorkspaceScope(null);
    setWorkspaceError(null);
    setSessionSearchOpen(false);
    setMobileSidebarOpen(false);
    navigate({ view: "chat", activeKey: null, settingsSection: "overview" });
  }, [navigate, updateSidebarState]);

  const onTemporaryChatEnabledChange = useCallback((enabled: boolean) => {
    if (view !== "chat" || activeKey) return;
    setTemporaryChatEnabled(enabled);
    setDraftWorkspaceScope(null);
    setWorkspaceError(null);
  }, [activeKey, view]);

  const onNewChatInProject = useCallback(
    (projectPath: string, projectName: string) => {
      const base = workspaces?.default_scope ?? activeWorkspaceScope;
      const trimmed = projectPath.trim();
      if (!base || !trimmed) {
        onNewManualChat();
        return;
      }
      setLandingMode("manual");
      setTemporaryChatEnabled(false);
      navigate(defaultShellRoute());
      setDraftWorkspaceScope(normalizeWorkspaceScope({
        project_path: trimmed,
        project_name: projectName || projectNameFromPath(trimmed),
        access_mode: base.access_mode,
        restrict_to_workspace: base.access_mode === "restricted",
      }));
      setWorkspaceError(null);
      setMobileSidebarOpen(false);
    },
    [activeWorkspaceScope, navigate, onNewManualChat, workspaces?.default_scope],
  );

  const onSelectChat = useCallback(
    (key: string) => {
      const selectedTemporary = temporarySessionsRef.current[key];
      const selected = selectedTemporary
        ?? sessions.find((session) => session.key === key);
      const selectedChatId = selected?.chatId;
      if (selectedChatId) {
        setUpdatedChatIds((current) => {
          if (!current.has(selectedChatId)) return current;
          const next = new Set(current);
          next.delete(selectedChatId);
          return next;
        });
      }
      if (key === homeSessionKey) {
        setLandingMode("home");
      } else {
        setLandingMode("manual");
      }
      if (!selected && !selectedTemporary) {
        // Keep a newly launched session (e.g. start_fresh from Home) open while
        // the sidebar session list catches up instead of bouncing to an empty chat.
        pendingCreatedSessionKeyRef.current = key;
        void refresh();
      }
      if (selected?.workspaceScope) {
        setDraftWorkspaceScope(normalizeWorkspaceScope(selected.workspaceScope));
      } else {
        setDraftWorkspaceScope(null);
      }
      setWorkspaceError(null);
      navigate({
        view: "chat",
        activeKey: key,
        settingsSection: "overview",
        ...(selectedTemporary ? { temporary: true } : {}),
      });
      setMobileSidebarOpen(false);
    },
    [homeSessionKey, navigate, refresh, sessions],
  );


  const onCloseTemporaryChat = useCallback((key: string) => {
    const session = temporarySessionsRef.current[key];
    if (!session) return;
    const remaining = temporarySessionList.filter((item) => item.key !== key);
    const nextSessions = Object.fromEntries(remaining.map((item) => [item.key, item]));
    temporarySessionsRef.current = nextSessions;
    setTemporarySessions(nextSessions);
    client.discardTemporaryChat(session.chatId);
    if (activeKey === key) {
      if (remaining.length === 0) setDraftWorkspaceScope(null);
      setWorkspaceError(null);
      navigate({
        view: "chat",
        activeKey: remaining[0]?.key ?? null,
        settingsSection: "overview",
        ...(remaining[0] ? { temporary: true } : {}),
      }, { replace: true });
    }
    setMobileSidebarOpen(false);
  }, [activeKey, client, navigate, temporarySessionList]);

  const onTogglePin = useCallback(
    (key: string) => {
      void updateSidebarState((current) => {
        const pinned = new Set(current.pinned_keys);
        if (pinned.has(key)) {
          pinned.delete(key);
        } else {
          pinned.add(key);
        }
        return {
          ...current,
          pinned_keys: Array.from(pinned),
        };
      });
    },
    [updateSidebarState],
  );

  const onRequestRename = useCallback((key: string, label: string) => {
    setPendingRename({ key, label });
  }, []);

  const showCopyToast = useCallback((message: string) => {
    if (copyToastTimerRef.current !== null) {
      window.clearTimeout(copyToastTimerRef.current);
    }
    setCopyToast(message);
    copyToastTimerRef.current = window.setTimeout(() => {
      copyToastTimerRef.current = null;
      setCopyToast(null);
    }, 2_500);
  }, []);

  useEffect(() => () => {
    if (copyToastTimerRef.current !== null) {
      window.clearTimeout(copyToastTimerRef.current);
    }
  }, []);

  const onCopySessionLink = useCallback(
    (key: string, title: string) => {
      // Start the copy synchronously inside the menu-select gesture so Safari
      // and WebViews keep the clipboard permission.
      void copyTextToClipboard(sessionMarkdownLink(key, title)).then((copied) => {
        showCopyToast(
          copied
            ? t("chat.sessionLinkCopied")
            : t("chat.sessionLinkCopyFailed"),
        );
      });
    },
    [showCopyToast, t],
  );

  const onConfirmRename = useCallback(
    (title: string) => {
      if (!pendingRename) return;
      const key = pendingRename.key;
      setPendingRename(null);
      void updateSidebarState((current) => {
        const titleOverrides = { ...current.title_overrides };
        const cleaned = title.trim();
        if (cleaned) {
          titleOverrides[key] = cleaned;
        } else {
          delete titleOverrides[key];
        }
        return {
          ...current,
          title_overrides: titleOverrides,
        };
      });
    },
    [pendingRename, updateSidebarState],
  );

  const onToggleGroup = useCallback(
    (groupId: string) => {
      void updateSidebarState((current) => {
        const collapsedGroups = { ...current.collapsed_groups };
        if (groupId === "workspace:chats" || groupId === "date:all") {
          if (collapsedGroups[groupId] === false) {
            delete collapsedGroups[groupId];
          } else {
            collapsedGroups[groupId] = false;
          }
          return {
            ...current,
            collapsed_groups: collapsedGroups,
          };
        }
        if (collapsedGroups[groupId]) {
          delete collapsedGroups[groupId];
        } else {
          collapsedGroups[groupId] = true;
        }
        return {
          ...current,
          collapsed_groups: collapsedGroups,
        };
      });
    },
    [updateSidebarState],
  );

  const onRequestRenameProject = useCallback((key: string, label: string) => {
    setPendingProjectRename({ key, label });
  }, []);

  const onConfirmProjectRename = useCallback(
    (title: string) => {
      if (!pendingProjectRename) return;
      const key = pendingProjectRename.key;
      setPendingProjectRename(null);
      void updateSidebarState((current) => {
        const projectNameOverrides = { ...current.project_name_overrides };
        const cleaned = title.trim();
        if (cleaned) {
          projectNameOverrides[key] = cleaned;
        } else {
          delete projectNameOverrides[key];
        }
        return {
          ...current,
          project_name_overrides: projectNameOverrides,
        };
      });
    },
    [pendingProjectRename, updateSidebarState],
  );

  const onToggleArchive = useCallback(
    (key: string) => {
      void updateSidebarState((current) => {
        const archived = new Set(current.archived_keys);
        const pinned = current.pinned_keys.filter((item) => item !== key);
        if (archived.has(key)) {
          archived.delete(key);
        } else {
          archived.add(key);
        }
        return {
          ...current,
          pinned_keys: pinned,
          archived_keys: Array.from(archived),
        };
      });
      if (activeKey === key && !sidebarState.archived_keys.includes(key)) {
        const archived = new Set([...sidebarState.archived_keys, key]);
        const next = topicSessions.find((session) => !archived.has(session.key));
        if (next?.key !== homeSessionKey) {
          setLandingMode("manual");
        }
        navigate({
          view: "chat",
          activeKey: next?.key ?? null,
          settingsSection: "overview",
        });
      }
    },
    [activeKey, homeSessionKey, navigate, sidebarState.archived_keys, topicSessions, updateSidebarState],
  );

  const onToggleArchived = useCallback(() => {
    void updateSidebarState((current) => ({
      ...current,
      view: {
        ...current.view,
        show_archived: !current.view.show_archived,
      },
    }));
  }, [updateSidebarState]);

  const onOpenSessionSearch = useCallback(() => {
    setMobileSidebarOpen(false);
    setSessionSearchOpen(true);
  }, []);

  useEffect(() => {
    const handleKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.defaultPrevented) return;
      const commandShiftO =
        (event.metaKey || event.ctrlKey) && event.shiftKey && !event.altKey;
      if (commandShiftO && event.key.toLowerCase() === "o") {
        event.preventDefault();
        onNewChat();
        return;
      }
      const plainCommandK =
        (event.metaKey || event.ctrlKey) && !event.altKey && !event.shiftKey;
      if (!plainCommandK) return;
      if (event.key.toLowerCase() !== "k") return;
      event.preventDefault();
      onOpenSessionSearch();
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onNewChat, onOpenSessionSearch]);

  const onSelectSearchResult = useCallback(
    (key: string) => {
      setSessionSearchOpen(false);
      onSelectChat(key);
    },
    [onSelectChat],
  );

  const onOpenSettings = useCallback((section: SettingsSectionKey = "overview") => {
    setSessionSearchOpen(false);
    navigate({ view: "settings", activeKey, settingsSection: section });
    setMobileSidebarOpen(false);
  }, [activeKey, navigate]);

  const onSettingsIntent = useCallback(() => {
    void loadSettingsView().catch(() => {});
  }, []);

  const onOpenModelSettings = useCallback(() => {
    onOpenSettings("models");
  }, [onOpenSettings]);

  const onOpenApps = useCallback(() => {
    setSessionSearchOpen(false);
    navigate({ view: "apps", activeKey, settingsSection: "apps" });
    setMobileSidebarOpen(false);
  }, [activeKey, navigate]);

  const onOpenAutomations = useCallback(() => {
    setSessionSearchOpen(false);
    navigate({ view: "automations", activeKey, settingsSection: "automations" });
    setMobileSidebarOpen(false);
  }, [activeKey, navigate]);

  const onOpenSkills = useCallback(() => {
    setSessionSearchOpen(false);
    navigate({ view: "skills", activeKey, settingsSection: "skills" });
    setMobileSidebarOpen(false);
  }, [activeKey, navigate]);

  const onOpenProjects = useCallback(() => {
    if (view !== "projects") {
      projectsOriginRouteRef.current = {
        view,
        activeKey,
        settingsSection: settingsInitialSection,
      };
    }
    setSessionSearchOpen(false);
    setMobileSidebarOpen(false);
    navigate({ view: "projects", activeKey, settingsSection: "overview" });
  }, [activeKey, navigate, settingsInitialSection, view]);

  const onBackFromProjects = useCallback(() => {
    setMobileSidebarOpen(false);
    const origin = projectsOriginRouteRef.current;
    if (origin && origin.view !== "projects") {
      navigate(origin);
      return;
    }
    onGoHome();
  }, [navigate, onGoHome]);

  const onOpenChatFromProjects = useCallback((sessionKey: string, focusId?: string) => {
    if (focusId) {
      projectsRestoreFocusIdRef.current = focusId;
    }
    onSelectChat(sessionKey);
  }, [onSelectChat]);

  const onToggleProjectExpanded = useCallback((projectId: string) => {
    setExpandedProjectIds((current) => {
      const next = new Set(current);
      if (next.has(projectId)) next.delete(projectId);
      else next.add(projectId);
      return next;
    });
  }, []);

  const onExpandProject = useCallback((projectId: string) => {
    void projectsOverview.loadProjectDetail(projectId);
  }, [projectsOverview]);

  const onProjectsMutated = useCallback((projectId?: string) => {
    void projectsOverview.refresh({ force: true });
    void refresh();
    if (projectId && (expandedProjectIds.has(projectId) || projectsOverview.detailsByProjectId[projectId])) {
      void projectsOverview.loadProjectDetail(projectId, { force: true });
    }
  }, [expandedProjectIds, projectsOverview, refresh]);

  const onJumpToProjectDecision = useCallback((decisionEntryId: string, projectId: string) => {
    setFocusDecisionJump({ projectId, decisionEntryId });
    setExpandedProjectIds((current) => {
      if (current.has(projectId)) return current;
      const next = new Set(current);
      next.add(projectId);
      return next;
    });
    void projectsOverview.loadProjectDetail(projectId, { force: true });
    onOpenProjects();
  }, [onOpenProjects, projectsOverview]);

  const onStartNewChatFromProject = useCallback((project: ProjectOverviewPayload) => {
    const firstRef = project.workspace_refs[0]?.trim() ?? "";
    if (firstRef) {
      onNewChatInProject(firstRef, project.name);
      return;
    }
    onNewManualChat();
  }, [onNewChatInProject, onNewManualChat]);

  const onApproveRuntimeApprovalFromProjects = useCallback(async (
    target: ApprovalTargetPayload,
    decision: ApprovalDecisionPayload["decision"],
  ) => {
    const controlChatId = target.control_session_key.startsWith("websocket:")
      ? target.control_session_key.slice("websocket:".length)
      : target.control_session_key;
    try {
      if (!controlChatId) throw new Error("Approval has no control chat");
      await client.sendLiveApprovalDecision(controlChatId, {
        approval_id: target.approval_id,
        decision,
        session_key: target.session_key,
        ...(target.session_incarnation ? { session_incarnation: target.session_incarnation } : {}),
        ...(target.run_id ? { run_id: target.run_id } : {}),
        ...(target.turn_id ? { turn_id: target.turn_id } : {}),
        ...(target.effect_id ? { effect_id: target.effect_id } : {}),
        ...(target.generation != null ? { generation: target.generation } : {}),
      });
    } finally {
      void projectsOverview.refresh({ force: true });
    }
  }, [client, projectsOverview]);

  const linkedChatContext = useMemo<{
    workQuestion: AttentionItemPayload | null;
    reconnect: {
      projectId: string;
      projectName: string;
      assignmentId: string;
      assignmentRevision: number;
      role: string;
      newOrigin: SourceOriginPayload;
    } | null;
  }>(() => {
    if (!superAgent || isHome || temporaryChatActive || !activeKey || !projectsOverview.overview) {
      return { workQuestion: null, reconnect: null };
    }
    const linked = findLinkedProjectChat(projectsOverview.overview.projects, activeKey, activeChatId);
    if (!linked) return { workQuestion: null, reconnect: null };
    const { project, row } = linked;
    const openQuestion = row.open_question
      ?? row.attention.open_questions.find(
        (q) => Boolean(q.question_entry_id && typeof q.question_revision === "number"),
      )
      ?? project.attention_items.find(
        (item) =>
          item.kind === "question"
          && item.assignment_id === row.assignment_id
          && Boolean(item.question_entry_id && typeof item.question_revision === "number"),
      )
      ?? null;
    const reconnect = row.can_reconnect === true && row.current_live_origin
      ? {
          projectId: project.id,
          projectName: project.name,
          assignmentId: row.assignment_id,
          assignmentRevision: row.assignment_revision ?? 1,
          role: row.role,
          newOrigin: row.current_live_origin,
        }
      : null;
    return { workQuestion: openQuestion, reconnect };
  }, [activeChatId, activeKey, isHome, projectsOverview.overview, superAgent, temporaryChatActive]);

  const onSettingsSectionChange = useCallback(
    (section: SettingsSectionKey) => {
      navigate({
        view: shellViewForSettingsSection(section),
        activeKey,
        settingsSection: section,
      });
    },
    [activeKey, navigate],
  );

  const onBackToChat = useCallback(() => {
    setMobileSidebarOpen(false);
    const nextKey = (() => {
      if (!activeKey) return null;
      if (topicSessions.some((session) => session.key === activeKey)) return activeKey;
      return topicSessions[0]?.key ?? null;
    })();
    navigate({
      view: "chat",
      activeKey: nextKey,
      settingsSection: "overview",
    });
  }, [activeKey, navigate, topicSessions]);

  const onRestart = useCallback(() => {
    const chatId = activeSession?.chatId ?? client.defaultChatId;
    if (!chatId) return;
    restartSawDisconnectRef.current = false;
    setIsRestarting(true);
    rememberRestartRoute();
    try {
      window.localStorage.setItem(RESTART_STARTED_KEY, String(Date.now()));
    } catch {
      // ignore storage errors
    }
    void client.sendSystemCommand(chatId, "/restart").catch(() => {});
  }, [activeSession?.chatId, client]);

  useEffect(() => {
    return client.onRunStatus((chatId, startedAt) => {
      if (startedAt != null) {
        const nextRunning = new Set(runningChatIdsRef.current);
        nextRunning.add(chatId);
        runningChatIdsRef.current = nextRunning;
        setRunningChatIds(nextRunning);
        setUpdatedChatIds((current) => {
          if (!current.has(chatId)) return current;
          const next = new Set(current);
          next.delete(chatId);
          return next;
        });
        return;
      }

      if (!runningChatIdsRef.current.has(chatId)) return;
      const nextRunning = new Set(runningChatIdsRef.current);
      nextRunning.delete(chatId);
      runningChatIdsRef.current = nextRunning;
      setRunningChatIds(nextRunning);
      if (
        Object.values(temporarySessionsRef.current).some(
          (session) => session.chatId === chatId,
        )
      ) return;
      setUpdatedChatIds((current) => {
        const next = new Set(current);
        if (activeChatIdRef.current === chatId) {
          next.delete(chatId);
        } else {
          next.add(chatId);
        }
        return next;
      });
    });
  }, [client]);

  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>(client.status);

  useEffect(() => {
    return client.onStatus(setConnectionStatus);
  }, [client]);

  useEffect(() => {
    const reviveIfDisconnected = () => {
      if (document.visibilityState !== "visible") return;
      if (client.status === "error" || client.status === "closed") {
        void client.retry();
      }
    };
    const reviveOnOnline = () => {
      if (client.status === "error" || client.status === "closed") {
        void client.retry();
      }
    };
    const reviveOnDesktopGatewayReady = () => {
      // The native controller has confirmed the local gateway is back.
      // Reset the retry budget even if the last socket attempt is still pending.
      if (client.status !== "open") {
        void client.retry();
      }
    };
    document.addEventListener("visibilitychange", reviveIfDisconnected);
    window.addEventListener("pageshow", reviveIfDisconnected);
    window.addEventListener("online", reviveOnOnline);
    window.addEventListener("nanobot-native-resume", reviveOnOnline);
    window.addEventListener("nanobot:desktop-gateway-ready", reviveOnDesktopGatewayReady);
    return () => {
      document.removeEventListener("visibilitychange", reviveIfDisconnected);
      window.removeEventListener("pageshow", reviveIfDisconnected);
      window.removeEventListener("online", reviveOnOnline);
      window.removeEventListener("nanobot-native-resume", reviveOnOnline);
      window.removeEventListener("nanobot:desktop-gateway-ready", reviveOnDesktopGatewayReady);
    };
  }, [client]);

  useEffect(() => {
    let wasOpen = client.status === "open";
    return client.onStatus((status) => {
      if (status === "open") {
        wasOpen = true;
        return;
      }
      if (!wasOpen) return;
      wasOpen = false;
      if (Object.keys(temporarySessionsRef.current).length === 0) return;
      temporarySessionsRef.current = {};
      setTemporarySessions({});
      if (readShellRoute().temporary) {
        navigate(defaultShellRoute(), { replace: true });
      }
    });
  }, [client, navigate]);

  useEffect(() => {
    return client.onStatus((status) => {
      const startedAt = (() => {
        try {
          return Number(window.localStorage.getItem(RESTART_STARTED_KEY) ?? "0");
        } catch {
          return 0;
        }
      })();
      if (!startedAt) return;
      if (status !== "open") {
        restartSawDisconnectRef.current = true;
        return;
      }
      const elapsedMs = Date.now() - startedAt;
      if (!restartSawDisconnectRef.current && elapsedMs < 1500) return;
      try {
        window.localStorage.removeItem(RESTART_STARTED_KEY);
        window.localStorage.removeItem(RESTART_ROUTE_KEY);
      } catch {
        // ignore storage errors
      }
      setIsRestarting(false);
      setRestartToast(t("app.restart.completed", { seconds: (elapsedMs / 1000).toFixed(1) }));
      window.setTimeout(() => setRestartToast(null), 3_500);
    });
  }, [client, t]);

  const onTurnEnd = useDeferredTitleRefresh(
    temporaryChatActive ? null : activePaneSession,
    refresh,
  );

  const onConfirmDelete = useCallback(async () => {
    if (!pendingDelete) return;
    const items = pendingDelete.items;
    const deletingKeys = new Set(items.map((item) => item.key));
    const hasAutomations = (pendingDelete.automations?.length ?? 0) > 0;
    const deletingActive = activeKey !== null && deletingKeys.has(activeKey);
    const currentIndex = topicSessions.findIndex((s) => s.key === activeKey);
    const fallbackKey = deletingActive
      ? (
          topicSessions.slice(currentIndex + 1).find((session) => (
            !deletingKeys.has(session.key)
          ))?.key
          ?? topicSessions.slice(0, Math.max(0, currentIndex)).reverse().find((session) => (
            !deletingKeys.has(session.key)
          ))?.key
          ?? null
        )
      : activeKey;
    try {
      for (let index = 0; index < items.length; index += 1) {
        const item = items[index];
        const result = await deleteChat(
          item.key,
          hasAutomations ? { deleteAutomations: true } : undefined,
        );
        if (result.blocked_by_automations) {
          setPendingDelete({
            items: items.slice(index),
            automations: result.automations ?? [],
          });
          return;
        }
      }
      for (const item of items) {
        clearComposerDraftsForSession(null, item.key, { deleted: true });
      }
      const deletedHome = Boolean(homeSessionKey && deletingKeys.has(homeSessionKey));
      if (deletedHome) {
        void updateSidebarState((current) => (
          current.home_session_key === homeSessionKey
            ? { ...current, home_session_key: null }
            : current
        ));
      }
      setPendingDelete(null);
      if (deletingActive) {
        if (deletedHome) {
          setLandingMode("home");
          navigate({
            view: "chat",
            activeKey: null,
            settingsSection: "overview",
          }, { replace: true });
        } else {
          if (fallbackKey !== homeSessionKey) {
            setLandingMode("manual");
          }
          navigate({
            view: "chat",
            activeKey: fallbackKey,
            settingsSection: "overview",
          }, { replace: true });
        }
      }
    } catch (e) {
      console.error("Failed to delete session", e);
    }
  }, [pendingDelete, deleteChat, activeKey, homeSessionKey, navigate, topicSessions, updateSidebarState]);

  const onRequestDeleteMany = useCallback(async (items: SidebarDeleteItem[]) => {
    const uniqueItems = Array.from(new Map(items.map((item) => [item.key, item])).values());
    if (uniqueItems.length === 0) return;
    const automationResults = await Promise.allSettled(
      uniqueItems.map((item) => getSessionAutomations(item.key)),
    );
    const automations = automationResults.flatMap((result) => (
      result.status === "fulfilled" ? result.value : []
    ));
    setPendingDelete({ items: uniqueItems, automations });
  }, [getSessionAutomations]);

  const onRequestDelete = useCallback((key: string, label: string) => {
    void onRequestDeleteMany([{ key, label }]);
  }, [onRequestDeleteMany]);

  const visiblePairingRequests = useMemo(
    () => {
      const now = Date.now();
      return pairingRequests.filter((request) => {
        const snoozedUntil = snoozedPairingCodes.get(request.code);
        return !snoozedUntil || snoozedUntil <= now;
      });
    },
    [pairingRequests, snoozedPairingCodes],
  );
  // Memoized, so the identity only changes when the visible list does.
  const pairingPresence = useExitPresence(
    visiblePairingRequests.length ? visiblePairingRequests : null,
  );

  const onPairingAction = useCallback(
    async (action: "approve" | "deny", code: string) => {
      setPairingBusyCode(code);
      setPairingError(null);
      try {
        const payload = await runPairingAction(client, action, code);
        setPairingRequests(Array.isArray(payload.requests) ? payload.requests : []);
        setSnoozedPairingCodes((current) => {
          if (!current.has(code)) return current;
          const next = new Map(current);
          next.delete(code);
          return next;
        });
      } catch (e) {
        setPairingError((e as Error).message);
        void refreshPairingRequests();
      } finally {
        setPairingBusyCode(null);
      }
    },
    [client, refreshPairingRequests],
  );

  const onDismissPairingRequest = useCallback((code: string) => {
    setSnoozedPairingCodes((current) => {
      const snoozedUntil = Date.now() + PAIRING_DISMISS_SNOOZE_MS;
      if (current.get(code) === snoozedUntil) return current;
      const next = new Map(current);
      next.set(code, snoozedUntil);
      return next;
    });
  }, []);

  const titleForSession = useCallback((session: ChatSummary) => (
    sidebarState.title_overrides[session.key]
    || session.title
    || deriveTitle(session.preview, t("chat.newChat"))
  ), [sidebarState.title_overrides, t]);

  const automaticSidebarSort = sidebarState.view.sort === "manual"
    ? "updated_desc"
    : sidebarState.view.sort;
  // The Kohaku Home conversation is reached from the Kohaku button, so the
  // Chats list shows only ordinary sessions and Kohaku never appears twice.
  const homeSidebarSession = useMemo(
    () => (homeSessionKey ? sessions.find((session) => session.key === homeSessionKey) ?? null : null),
    [homeSessionKey, sessions],
  );
  const sidebarTopicSessions = useMemo(
    () => sortSessions(
      homeSessionKey ? sessions.filter((session) => session.key !== homeSessionKey) : sessions,
      automaticSidebarSort,
      sidebarState.title_overrides,
      sidebarState.session_order,
    ),
    [
      automaticSidebarSort,
      homeSessionKey,
      sessions,
      sidebarState.session_order,
      sidebarState.title_overrides,
    ],
  );
  const homeActivity: SidebarActivityState = !homeSidebarSession
    ? null
    : runningChatIds.has(homeSidebarSession.chatId)
      ? "running"
      : homeSidebarSession.recoveryState?.status === "awaiting_user"
          || homeSidebarSession.recoveryState?.status === "failed"
        ? "recovery"
        : updatedChatIds.has(homeSidebarSession.chatId) && !isHome
          ? "updated"
          : null;

  const headerTitle = temporaryChatActive
    ? deriveTemporaryChatTitle(activeSession?.preview, t("temporaryChat.title"))
    : activeSession
    ? titleForSession(activeSession)
    : t("app.brand");
  const onSelectSidebarItem = useCallback((key: string) => {
    onSelectChat(key);
  }, [onSelectChat]);

  useEffect(() => {
    if (view === "settings") {
      document.title = t("app.documentTitle.chat", {
        title: t("settings.sidebar.title"),
      });
      return;
    }
    if (view === "apps") {
      document.title = t("app.documentTitle.chat", {
        title: t("settings.nav.apps", { defaultValue: "Apps" }),
      });
      return;
    }
    if (view === "automations") {
      document.title = t("app.documentTitle.chat", {
        title: t("settings.nav.automations", { defaultValue: "Automations" }),
      });
      return;
    }
    if (view === "skills") {
      document.title = t("app.documentTitle.chat", {
        title: t("settings.nav.skills", { defaultValue: "Skills" }),
      });
      return;
    }
    if (view === "projects") {
      document.title = t("app.documentTitle.chat", {
        title: boardTitle,
      });
      return;
    }
    document.title = activeSession && !isHome
      ? t("app.documentTitle.chat", { title: headerTitle })
      : t("app.documentTitle.base");
  }, [activeSession, boardTitle, headerTitle, i18n.resolvedLanguage, isHome, t, view]);

  const sidebarPinnedKeys = sidebarState.pinned_keys.filter(
    (key) => temporarySessions[key] === undefined,
  );
  const sidebarArchivedKeys = sidebarState.archived_keys;

  const sidebarProps = {
    hideBrand: Boolean(desktopTitleBar),
    sessions: sidebarTopicSessions,
    temporarySessions: temporarySessionList,
    activeKey: view === "chat" ? activeKey : null,
    loading,
    newChatActive: view === "chat" && activeKey === null && !isHome,
    onNewChat,
    ...(superAgent
      ? {
          homeActive: isHome,
          homeActivity,
          onNewHomeConversation: homeSidebarSession ? onNewHomeConversation : undefined,
          projectsBadgeCount: projectsOverview.overview?.needs_attention_count ?? 0,
          onGoHome,
          onNewManualChat,
        }
      : {}),
    ...(canOpenProjects ? { projectsActive: view === "projects", projectsLabel: boardTitle, onOpenProjects } : {}),
    onSelect: onSelectSidebarItem,
    onCloseTemporaryChat,
    onRequestDelete,
    onRequestDeleteMany,
    onTogglePin,
    onRequestRename,
    onCopySessionLink,
    onToggleArchive,
    onToggleGroup,
    onRequestRenameProject,
    onNewChatInProject,
    onOpenSettings,
    settingsAvailable: !isMobileRuntimeActive() || mobileOwnerCapability(),
    onOpenApps,
    onOpenAutomations,
    onOpenSkills,
    onSettingsIntent,
    onOpenSearch: onOpenSessionSearch,
    activeUtility: view === "apps" || view === "automations" || view === "skills" ? view : null,
    onToggleArchived,
    pinnedKeys: sidebarPinnedKeys,
    archivedKeys: sidebarArchivedKeys,
    sessionOrder: sidebarState.session_order,
    titleOverrides: sidebarState.title_overrides,
    projectNameOverrides: sidebarState.project_name_overrides,
    collapsedGroups: sidebarState.collapsed_groups,
    runningChatIds: runningChatIdList,
    updatedChatIds: updatedChatIdList,
    recoveryChatIds: recoveryChatIdList,
    viewState: { ...sidebarState.view, sort: automaticSidebarSort },
    showArchived: sidebarState.view.show_archived,
    archivedCount: sidebarArchivedKeys.length,
    defaultWorkspacePath: workspaces?.default_scope.project_path ?? null,
  };
  const hostSidebarFlowWidth = hostSidebarOpen ? hostSidebarWidth : SIDEBAR_RAIL_WIDTH;

  useEffect(() => {
    document.documentElement.classList.toggle("native-host", showHostChrome);
    return () => {
      document.documentElement.classList.remove("native-host");
    };
  }, [showHostChrome]);

  return (
    <ThemeProvider theme={theme}>
      <TooltipProvider>
      {board && <BoardAlarmSync />}
      {desktopTitleBar ? createPortal(
        <div className="flex h-full items-center gap-1 pl-2">
          <img
            src="/brand/kohaku_notification_badge.png"
            alt={t("app.brand")}
            className="size-6 shrink-0 object-contain opacity-80 invert dark:invert-0"
            draggable={false}
          />
          {showMainSidebar && (
            <Button
              type="button"
              variant="ghost"
              size="icon"
              aria-label={t("thread.header.toggleSidebar")}
              aria-expanded={sidebarDocked ? hostSidebarOpen : mobileSidebarOpen}
              title={t("thread.header.toggleSidebar")}
              onClick={toggleSidebar}
              className="host-no-drag size-8 rounded-md text-sidebar-foreground/60 hover:bg-sidebar-foreground/10 hover:text-sidebar-foreground focus-visible:ring-1 focus-visible:ring-offset-0 aria-expanded:text-sidebar-foreground/80"
            >
              <PanelLeft className="size-[17px]" strokeWidth={1.5} aria-hidden />
            </Button>
          )}
        </div>,
        desktopTitleBar,
      ) : null}
      <div
        className={cn(
          "relative h-full w-full overflow-hidden",
          showHostChrome && "host-window-shell",
        )}
      >
        <MobileConnectionNotice
          status={connectionStatus}
          onRetry={() => void client.retry()}
        />
        {showHostChrome ? (
          <HostChrome
            rightAction={
              view === "chat" ? undefined : (
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label={t("thread.header.toggleTheme")}
                  onClick={toggle}
                  className="h-8 w-8 rounded-full text-muted-foreground/85 hover:bg-accent/40 hover:text-foreground"
                >
                  {theme === "dark" ? (
                    <Sun className="h-4 w-4" />
                  ) : (
                    <Moon className="h-4 w-4" />
                  )}
                </Button>
              )
            }
          />
        ) : null}
        <div
          className={cn(
            "relative flex h-full w-full overflow-hidden",
            desktopTitleBar && "bg-sidebar",
          )}
        >
          {/* Host sidebar: in normal flow, so the thread area width stays honest. */}
          {showMainSidebar ? (
            <aside
              data-testid="host-sidebar-flow"
              className={cn(
                "relative z-20 hidden shrink-0 overflow-hidden min-[900px]:block",
                // No easing while dragging, or the edge lags behind the pointer.
                !hostSidebarResizing && "transition-[width] duration-300 ease-out",
              )}
              style={{
                width: hostSidebarFlowWidth,
              }}
            >
              <div
                className={cn(
                  "absolute inset-y-0 left-0 h-full w-full overflow-hidden",
                  showHostChrome
                    ? "host-sidebar-glass"
                    : "bg-sidebar",
                )}
              >
                <Sidebar
                  {...sidebarProps}
                  collapsed={!hostSidebarOpen}
                  hostChromeInset={showHostChrome}
                  onCollapse={desktopTitleBar ? undefined : closeHostSidebar}
                  onExpand={desktopTitleBar ? undefined : openHostSidebar}
                />
                {hostSidebarOpen ? (
                  <SidebarResizeHandle
                    width={hostSidebarWidth}
                    onResize={setHostSidebarWidth}
                    onResizeEnd={(width) => {
                      setHostSidebarWidth(width);
                      writeSidebarWidth(width);
                    }}
                    onDraggingChange={setHostSidebarResizing}
                  />
                ) : null}
              </div>
            </aside>
          ) : null}

          {showMainSidebar ? (
            <Sheet
              open={mobileSidebarOpen}
              onOpenChange={(open) => setMobileSidebarOpen(open)}
            >
              <SheetContent
                side="left"
                showCloseButton={false}
                aria-describedby={undefined}
                className="p-0 min-[900px]:hidden"
                style={{ width: MOBILE_SIDEBAR_WIDTH, maxWidth: MOBILE_SIDEBAR_WIDTH }}
              >
                <SheetTitle className="sr-only">{t("sidebar.navigation")}</SheetTitle>
                <Sidebar
                  {...sidebarProps}
                  onCollapse={closeMobileSidebar}
                  containActionMenus
                />
              </SheetContent>
            </Sheet>
          ) : null}

          {sessionSearchPresence.value ? (
            <ErrorBoundary
              resetKeys={[sessionSearchPresence.value]}
              fallback={() => null}
              onError={() => setSessionSearchOpen(false)}
            >
              <Suspense fallback={null}>
                <SessionSearchDialog
                  open={sessionSearchPresence.open}
                  onOpenChange={setSessionSearchOpen}
                  sessions={topicSessions}
                  activeKey={activeKey}
                  loading={loading}
                  titleOverrides={sidebarState.title_overrides}
                  onSelect={onSelectSearchResult}
                />
              </Suspense>
            </ErrorBoundary>
          ) : null}
        <main
          className={cn(
            "relative flex h-full min-w-0 flex-1 flex-col overflow-hidden bg-background",
            desktopTitleBar && showMainSidebar
              && "border-t border-sidebar-border/70 min-[900px]:rounded-tl-control min-[900px]:border-l",
          )}
        >
            {projectsOwnerAllowed && view === "projects" && (
              <SessionQuestions
                variant="banner"
                transport={client}
                getToken={getToken}
                connected={connectionStatus === "open"}
                sessionKey={null}
                titleFor={key => sidebarState.title_overrides[key]
                  || sessions.find(row => row.key === key)?.title || key}
              />
            )}
            <div className="relative min-h-0 flex-1">
            <div
              className={cn(
                "absolute inset-0 flex flex-col",
                // Replays whenever the chat returns from settings (display:none -> flex).
                "animate-in fade-in-0 duration-200 ease-out motion-reduce:animate-none",
                view !== "chat" && "hidden",
              )}
            >
              <ThreadShell
                session={activeSession}
                routeSessionKey={
                  activeKey && /^websocket:[A-Za-z0-9_:-]{1,64}$/.test(activeKey)
                    && !readShellRoute().temporary ? activeKey : null
                }
                openingConversation={activeKey !== null && activeSession === null}
                sessions={sessions}
                title={headerTitle}
                temporary={temporaryChatRequested}
                temporaryChatIds={temporaryChatIds}
                temporaryChatEnabled={temporaryChatEnabled}
                onTemporaryChatEnabledChange={
                  !activeKey && !isMobileRuntimeActive() ? onTemporaryChatEnabledChange : undefined
                }
                onToggleSidebar={toggleSidebar}
                onNewChat={onNewChat}
                onCreateChat={
                  temporaryChatEnabled
                    ? onCreateTemporaryChat
                    : isHome
                      ? onCreateHomeChat
                      : onCreateChat
                }
                homeMode={isHome}
                onHomeProposals={superAgent ? onHomeProposals : undefined}
                emptyDraftKey={isHome ? HOME_EMPTY_DRAFT_KEY : null}
                liveWorkStrip={isHome ? (
                  <HomeView
                    layout="pill"
                    proposals={homeProposals}
                    onDismissProposal={onDismissProposal}
                    overview={projectsOverview.overview}
                    isStale={projectsOverview.isStale}
                    staleReason={projectsOverview.staleReason}
                    unavailable={projectsOverview.unavailable}
                    accessRevoked={projectsOverview.accessRevoked}
                    transport={projectsOwnerAllowed ? client : null}
                    mutationsEnabled={projectsOwnerAllowed}
                    onOpenProjects={onOpenProjects}
                    onOpenChat={onSelectChat}
                    onRefresh={() => onProjectsMutated()}
                    onQuestionResolved={() => void projectsOverview.refresh({ force: true })}
                    onJumpToDecision={onJumpToProjectDecision}
                  />
                ) : null}
                homeWorkRail={isHome ? (
                  <HomeView
                    layout="rail"
                    proposals={homeProposals}
                    onDismissProposal={onDismissProposal}
                    overview={projectsOverview.overview}
                    isStale={projectsOverview.isStale}
                    staleReason={projectsOverview.staleReason}
                    unavailable={projectsOverview.unavailable}
                    accessRevoked={projectsOverview.accessRevoked}
                    transport={projectsOwnerAllowed ? client : null}
                    mutationsEnabled={projectsOwnerAllowed}
                    onOpenProjects={onOpenProjects}
                    onOpenChat={onSelectChat}
                    onRefresh={() => onProjectsMutated()}
                    onQuestionResolved={() => void projectsOverview.refresh({ force: true })}
                    onJumpToDecision={onJumpToProjectDecision}
                  />
                ) : null}
                linkedWorkQuestion={linkedChatContext.workQuestion}
                sessionQuestions={projectsOwnerAllowed && view === "chat" ? (
                  <SessionQuestions
                    variant="dock"
                    transport={client}
                    getToken={getToken}
                    connected={connectionStatus === "open"}
                    sessionKey={isHome ? null : activeKey ?? ""}
                    titleFor={key => sidebarState.title_overrides[key]
                      || sessions.find(row => row.key === key)?.title || key}
                  />
                ) : null}
                linkedAssignmentReconnect={linkedChatContext.reconnect}
                onProjectsMutated={() => onProjectsMutated()}
                onJumpToProjectDecision={onJumpToProjectDecision}
                projectsStale={projectsOverview.isStale}
                projectsMutationsEnabled={projectsOwnerAllowed}
                onForkChat={temporaryChatActive ? undefined : onForkChat}
                onTurnEnd={onTurnEnd}
                theme={theme}
                onToggleTheme={toggle}
                hideSidebarToggleForHostChrome
                hideSidebarToggle={Boolean(desktopTitleBar)}
                hideHeader={false}
                hideHeaderIdentity={!temporaryChatActive}
                hidePromptRail
                composerInputAriaLabel={activeSession
                  ? t("thread.composer.inputAriaFor", { title: headerTitle })
                  : undefined}
                composerActive={view === "chat"}
                workspaceScope={activeWorkspaceScope}
                workspaceDefaultScope={workspaces?.default_scope ?? null}
                workspaceControls={workspaces?.controls ?? null}
                workspaces={workspaces}
                onRefreshWorkspaces={refreshWorkspaces}
                workspaceError={workspaceError}
                onDismissWorkspaceError={() => setWorkspaceError(null)}
                onWorkspaceScopeChange={applyWorkspaceScope}
                onWorkspaceScopeAcknowledged={(scope) => {
                  if (activeChatId) acknowledgeWorkspaceScope(activeChatId, scope);
                }}
                settingsSnapshot={settingsSnapshot}
                onOpenModelSettings={onOpenModelSettings}
                skills={skills}
              />
            </div>
            {canOpenProjects && hasVisitedProjects ? (
              <div
                className={cn(
                  "absolute inset-0 flex flex-col",
                  view !== "projects" && "hidden",
                )}
              >
                <ProjectsView
                  board={board}
                  showProjects={superAgent}
                  proposals={homeProposals}
                  onDismissProposal={onDismissProposal}
                  overview={projectsOverview.overview}
                  loading={projectsOverview.loading}
                  refreshing={projectsOverview.refreshing}
                  isStale={projectsOverview.isStale}
                  staleReason={projectsOverview.staleReason}
                  unavailable={projectsOverview.unavailable}
                  accessRevoked={projectsOverview.accessRevoked}
                  error={projectsOverview.error}
                  lastUpdatedAt={projectsOverview.lastUpdatedAt}
                  detailsByProjectId={projectsOverview.detailsByProjectId}
                  detailFetchedAtByProjectId={projectsOverview.detailFetchedAtByProjectId}
                  detailLoadingByProjectId={projectsOverview.detailLoadingByProjectId}
                  detailLoadingId={projectsOverview.detailLoadingId}
                  detailErrorsByProjectId={projectsOverview.detailErrorsByProjectId}
                  expandedProjectIds={expandedProjectIds}
                  onToggleProject={onToggleProjectExpanded}
                  onExpandProject={onExpandProject}
                  onRefreshProjectDetail={(projectId) => void projectsOverview.loadProjectDetail(projectId, { force: true })}
                  onRefresh={() => void projectsOverview.refresh({ force: true })}
                  onOpenChat={onOpenChatFromProjects}
                  onBack={onBackFromProjects}
                  onToggleSidebar={toggleSidebar}
                  hideSidebarToggleForHostChrome
                  hideSidebarToggle={Boolean(desktopTitleBar)}
                  hostChromeInset={showHostChrome}
                  initialScrollTop={projectsScrollTopRef.current}
                  onScrollPositionChange={(scrollTop) => {
                    projectsScrollTopRef.current = scrollTop;
                  }}
                  restoreFocusId={projectsRestoreFocusId}
                  onFocusRestored={() => {
                    projectsRestoreFocusIdRef.current = null;
                    setProjectsRestoreFocusId(null);
                  }}
                  active={view === "projects"}
                  transport={projectsOwnerAllowed ? client : null}
                  mutationsEnabled={projectsOwnerAllowed}
                  availableSessions={sessions}
                  onMutated={onProjectsMutated}
                  onStartNewChat={onStartNewChatFromProject}
                  onApproveRuntimeApproval={
                    projectsOwnerAllowed ? onApproveRuntimeApprovalFromProjects : undefined
                  }
                  focusDecisionJump={focusDecisionJump}
                  onClearFocusDecisionJump={() => setFocusDecisionJump(null)}
                />
              </div>
            ) : null}
            {view !== "chat" && view !== "projects" && (
              <div className="absolute inset-0 flex flex-col animate-in fade-in-0 duration-200 ease-out motion-reduce:animate-none">
                <ErrorBoundary
                  resetKeys={[view, settingsInitialSection]}
                  onBack={onBackToChat}
                  backLabel={t("settings.backToChat")}
                >
                  <Suspense fallback={<SurfaceLoadingFallback />}>
                    <SettingsView
                      theme={theme}
                      initialSection={settingsInitialSection}
                      initialSettings={settingsSnapshot}
                      workspaces={workspaces}
                      onRefreshWorkspaces={refreshWorkspaces}
                      onPickWorkspaceFolder={workspaces?.controls.can_pick_folder ? pickWorkspaceFolder : undefined}
                      showSidebar={view === "settings"}
                      onToggleTheme={toggle}
                      onBackToChat={onBackToChat}
                      onModelNameChange={onModelNameChange}
                      onSettingsChange={applySettingsSnapshot}
                      skills={skills}
                      skillsCatalogComplete={skillCatalog.catalog_complete}
                      skillsCatalogNotice={skillCatalog.catalog_notice}
                      skillsCatalogLoading={skillCatalog.loading}
                      skillsCatalogError={skillCatalog.error}
                      onRetrySkillsCatalog={skillCatalog.refresh}
                      onSectionChange={onSettingsSectionChange}
                      onLogout={onLogout}
                      onRestart={onRestart}
                      onNativeEngineRestart={onNativeEngineRestart}
                      isRestarting={isRestarting}
                      hostChromeInset={showHostChrome}
                    />
                  </Suspense>
                </ErrorBoundary>
              </div>
            )}
            </div>
          </main>
        </div>

        {deletePresence.value ? (
          <ErrorBoundary
            resetKeys={[deletePresence.value]}
            fallback={() => null}
            onError={() => setPendingDelete(null)}
          >
            <Suspense fallback={null}>
              <DeleteConfirm
                open={deletePresence.open}
                title={deletePresence.value.items[0]?.label ?? ""}
                count={deletePresence.value.items.length}
                automations={deletePresence.value.automations}
                onCancel={() => setPendingDelete(null)}
                onConfirm={onConfirmDelete}
              />
            </Suspense>
          </ErrorBoundary>
        ) : null}
        {renamePresence.value ? (
          <ErrorBoundary
            resetKeys={[renamePresence.value]}
            fallback={() => null}
            onError={() => setPendingRename(null)}
          >
            <Suspense fallback={null}>
              <RenameChatDialog
                key={renamePresence.value.key}
                open={renamePresence.open}
                title={renamePresence.value.label}
                onCancel={() => setPendingRename(null)}
                onConfirm={onConfirmRename}
              />
            </Suspense>
          </ErrorBoundary>
        ) : null}
        {projectRenamePresence.value ? (
          <ErrorBoundary
            resetKeys={[projectRenamePresence.value]}
            fallback={() => null}
            onError={() => setPendingProjectRename(null)}
          >
            <Suspense fallback={null}>
              <RenameChatDialog
                key={projectRenamePresence.value.key}
                open={projectRenamePresence.open}
                title={projectRenamePresence.value.label}
                dialogTitle={t("chat.renameProjectTitle")}
                description={t("chat.renameProjectDescription")}
                placeholder={t("chat.renameProjectPlaceholder")}
                onCancel={() => setPendingProjectRename(null)}
                onConfirm={onConfirmProjectRename}
              />
            </Suspense>
          </ErrorBoundary>
        ) : null}
        {restartToastPresence.value || copyToastPresence.value ? (
          <div className="fixed left-1/2 top-[calc(0.75rem+env(safe-area-inset-top))] z-50 flex w-[min(32rem,calc(100vw-1rem))] -translate-x-1/2 flex-col items-center gap-2">
            {restartToastPresence.value ? (
              <div
                role="status"
                data-state={restartToastPresence.open ? "open" : "closed"}
                className={cn(
                  floatingSurfaceElevationClassName,
                  toastMotionClassName,
                  "max-w-full rounded-full px-4 py-2 text-sm font-medium",
                )}
              >
                {restartToastPresence.value}
              </div>
            ) : null}
            {copyToastPresence.value ? (
              <div
                role="status"
                data-testid="copy-toast"
                data-state={copyToastPresence.open ? "open" : "closed"}
                className={cn(
                  floatingSurfaceElevationClassName,
                  toastMotionClassName,
                  "max-w-full truncate rounded-full px-4 py-2 text-sm font-medium",
                )}
              >
                {copyToastPresence.value}
              </div>
            ) : null}
          </div>
        ) : null}
        <PairingCodePopup
          requests={pairingPresence.value ?? []}
          total={pairingPresence.value?.length ?? 0}
          open={pairingPresence.open}
          busyCode={pairingBusyCode}
          error={pairingError}
          onApprove={(code) => void onPairingAction("approve", code)}
          onDismiss={onDismissPairingRequest}
        />
      </div>
      </TooltipProvider>
    </ThemeProvider>
  );
}
