import {
  type ReactNode,
  type RefObject,
  useRef,
  useState,
} from "react";
import {
  Archive,
  Brain,
  CalendarClock,
  LayoutDashboard,
  Menu,
  MessageSquarePlus,
  Plus,
  Search,
  Settings,
  SquarePen,
  Blocks,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  ChatList,
  SessionActivityIndicator,
  type SidebarActivityState,
  type SidebarDeleteItem,
} from "@/components/ChatList";
import { ConnectionBadge } from "@/components/ConnectionBadge";
import { SidebarQuotaWidget } from "@/components/SidebarQuotaWidget";
import {
  SIDEBAR_SELECTION_ACTION_ITEM_CLASS,
  SidebarSelectionHighlight,
} from "@/components/SidebarSelectionHighlight";
import { Button } from "@/components/ui/button";
import { TooltipProvider } from "@/components/ui/tooltip";
import type {
  ChatSummary,
  SidebarViewState,
} from "@/lib/types";
import { cn } from "@/lib/utils";

interface SidebarProps {
  sessions: ChatSummary[];
  temporarySessions?: ChatSummary[];
  activeKey: string | null;
  loading: boolean;
  newChatActive: boolean;
  homeActive?: boolean;
  /** Activity of the Kohaku Home conversation, shown on the Kohaku button. */
  homeActivity?: SidebarActivityState;
  /** Starts a fresh Kohaku conversation; the current one moves to Chats. */
  onNewHomeConversation?: () => void;
  projectsActive?: boolean;
  projectsLabel?: string;
  projectsBadgeCount?: number;
  onNewChat: () => void;
  onGoHome?: () => void;
  onNewManualChat?: () => void;
  onOpenProjects?: () => void;
  onSelect: (key: string) => void;
  onCloseTemporaryChat?: (key: string) => void;
  onRequestDelete: (key: string, label: string) => void;
  onRequestDeleteMany?: (items: SidebarDeleteItem[]) => void;
  onTogglePin: (key: string) => void;
  onRequestRename: (key: string, label: string) => void;
  onCopySessionLink?: (key: string, title: string) => void;
  onToggleArchive: (key: string) => void;
  onToggleGroup: (groupId: string) => void;
  onRequestRenameProject: (projectKey: string, label: string) => void;
  onNewChatInProject: (projectPath: string, projectName: string) => void;
  onOpenSettings: () => void;
  onOpenApps: () => void;
  onOpenSkills: () => void;
  onOpenAutomations: () => void;
  /** Server administration is local-only; mobile hides these entry points. */
  settingsAvailable?: boolean;
  onSettingsIntent?: () => void;
  onOpenSearch: () => void;
  activeUtility?: "apps" | "skills" | "automations" | null;
  onToggleArchived: () => void;
  onCollapse?: () => void;
  onExpand?: () => void;
  hideBrand?: boolean;
  containActionMenus?: boolean;
  collapsed?: boolean;
  pinnedKeys?: string[];
  archivedKeys?: string[];
  sessionOrder?: string[];
  titleOverrides?: Record<string, string>;
  projectNameOverrides?: Record<string, string>;
  collapsedGroups?: Record<string, boolean>;
  runningChatIds?: string[];
  updatedChatIds?: string[];
  recoveryChatIds?: string[];
  viewState?: SidebarViewState;
  showArchived?: boolean;
  archivedCount?: number;
  defaultWorkspacePath?: string | null;
  hostChromeInset?: boolean;
}

type NavigatorWithUserAgentData = Navigator & {
  userAgentData?: { platform?: string };
};

function isApplePlatform(): boolean {
  if (typeof navigator === "undefined") return false;
  const platform = navigator.platform || "";
  const userAgentPlatform =
    (navigator as NavigatorWithUserAgentData).userAgentData?.platform || "";
  return /mac|iphone|ipad|ipod/i.test(`${platform} ${userAgentPlatform}`);
}

function newChatShortcutLabel(): string {
  return isApplePlatform() ? "⌘⇧O" : "Ctrl+Shift+O";
}

export function Sidebar(props: SidebarProps) {
  const { t } = useTranslation();
  const [menuPortalContainer, setMenuPortalContainer] =
    useState<HTMLElement | null>(null);
  const collapsed = Boolean(props.collapsed);
  const canExpand = collapsed && Boolean(props.onExpand);
  const showCollapse = !collapsed && Boolean(props.onCollapse);
  const toggleLabel = t("thread.header.toggleSidebar");
  const newChatShortcut = newChatShortcutLabel();
  const activeActionRef = useRef<HTMLButtonElement>(null);
  // Home and Projects exist only when SuperAgent is enabled (App passes onGoHome).
  const homeEnabled = Boolean(props.onGoHome);
  const homeActive = homeEnabled && Boolean(props.homeActive);
  const projectsActive = Boolean(props.projectsActive);
  // With Home enabled, the expanded sidebar offers New chat beside "Chats";
  // the collapsed rail keeps a full-size New chat button.
  const showNewChatAction = !homeEnabled || collapsed;
  const activeActionId = homeActive
    ? "kohaku-home"
    : showNewChatAction && props.newChatActive
      ? "new-chat"
    : projectsActive
      ? "projects"
    : props.activeUtility
      ? `utility:${props.activeUtility}`
      : null;

  return (
    <TooltipProvider delayDuration={650} skipDelayDuration={120}>
      <nav
        ref={props.containActionMenus ? setMenuPortalContainer : undefined}
        aria-label={t("sidebar.navigation")}
        className={cn(
          "flex h-full w-full min-w-0 flex-col text-sidebar-foreground",
          props.hostChromeInset ? "bg-transparent" : "bg-sidebar",
        )}
      >
      {(!props.hideBrand || showCollapse) && (
        <div
          data-testid="sidebar-brand-row"
          className={cn(
            "flex items-start px-3 pb-2.5 pt-3",
            collapsed ? "w-14 justify-start" : "justify-between",
            props.hideBrand && "justify-end",
          )}
        >
          {!props.hideBrand && (
            <button
              data-testid="sidebar-brand-mark"
              type="button"
              aria-label={canExpand ? toggleLabel : undefined}
              aria-hidden={canExpand ? undefined : true}
              title={canExpand ? toggleLabel : undefined}
              onClick={canExpand ? props.onExpand : undefined}
              tabIndex={canExpand ? 0 : -1}
              className={cn(
                "host-no-drag flex h-9 w-9 shrink-0 items-center justify-center overflow-hidden rounded-xl transition-colors",
                props.hostChromeInset && "mt-5",
                canExpand
                  ? "-ml-0.5 hover:bg-sidebar-accent/75"
                  : "pointer-events-none -ml-0.5",
              )}
            >
              <img
                src="/brand/kohaku_icon_192.png"
                alt=""
                className="h-8 w-8 select-none object-contain"
                draggable={false}
              />
            </button>
          )}
          {showCollapse && (
            <Button
              variant="ghost"
              size="icon"
              aria-label={t("sidebar.collapse")}
              onClick={props.onCollapse}
              className="host-no-drag mt-1 h-7 w-7 rounded-lg text-muted-foreground/85 hover:bg-sidebar-accent/75 hover:text-sidebar-foreground"
            >
              <Menu className="h-3.5 w-3.5" />
            </Button>
          )}
        </div>
      )}

      <SidebarSelectionHighlight
        targetRef={activeActionRef}
        activeId={activeActionId}
        scope="actions"
        className={cn(
          "relative space-y-1.5 px-2 pb-2",
          props.hideBrand && !showCollapse && "pt-2",
          collapsed && "flex w-14 flex-col items-center px-0",
        )}
      >
        {props.onGoHome ? (
          <div
            data-testid="sidebar-kohaku-home"
            className={cn(
              "group/home relative",
              collapsed ? "flex justify-center" : "w-full",
            )}
          >
            <SidebarActionButton
              collapsed={collapsed}
              label={t("sidebar.kohakuHome", { defaultValue: "Kohaku" })}
              onClick={props.onGoHome}
              active={homeActive}
              selectionRef={activeActionRef}
              className={!collapsed && props.onNewHomeConversation ? "pr-9" : undefined}
              icon={(
                <span className="relative flex">
                  <img
                    src="/brand/kohaku_icon_192.png"
                    alt=""
                    className="h-4 w-4 shrink-0 rounded-sm object-contain"
                    draggable={false}
                  />
                  {collapsed && props.homeActivity ? (
                    <span
                      data-testid="sidebar-kohaku-activity-dot"
                      className={cn(
                        "absolute -right-1 -top-1 h-2 w-2 rounded-full ring-2 ring-sidebar",
                        props.homeActivity === "running" ? "bg-blue-500" : "bg-[#ff8a3d]",
                      )}
                    />
                  ) : null}
                </span>
              )}
              trailing={!collapsed && props.homeActivity ? (
                <SessionActivityIndicator state={props.homeActivity} />
              ) : undefined}
            />
            {!collapsed && props.onNewHomeConversation ? (
              <button
                type="button"
                data-testid="sidebar-new-kohaku-conversation"
                aria-label={t("sidebar.newKohakuConversation", {
                  defaultValue: "New Kohaku conversation",
                })}
                title={t("sidebar.newKohakuConversationHint", {
                  defaultValue: "Start a new Kohaku conversation. The current one moves to Chats.",
                })}
                onClick={props.onNewHomeConversation}
                className={cn(
                  "touch-target absolute right-1.5 top-1/2 inline-flex h-6 w-6 -translate-y-1/2 items-center justify-center rounded-md",
                  "text-muted-foreground/80 opacity-0 transition-opacity hover:bg-sidebar-accent/75 hover:text-sidebar-foreground",
                  "focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60",
                  "group-hover/home:opacity-100 [@media(hover:none)]:opacity-100",
                )}
              >
                <MessageSquarePlus className="h-3.5 w-3.5" aria-hidden />
              </button>
            ) : null}
          </div>
        ) : null}
        {showNewChatAction ? (
          <SidebarActionButton
            collapsed={collapsed}
            label={homeEnabled
              ? t("sidebar.newManualChat", { defaultValue: "New chat" })
              : t("sidebar.newChat")}
            onClick={props.onNewChat}
            active={props.newChatActive}
            selectionRef={activeActionRef}
            icon={<SquarePen className="h-4 w-4" />}
            shortcut={newChatShortcut}
            ariaKeyShortcuts="Meta+Shift+O Control+Shift+O"
          />
        ) : null}
        {props.onOpenProjects ? (
          <SidebarActionButton
            collapsed={collapsed}
            label={props.projectsLabel ?? t("sidebar.projects", { defaultValue: "Projects" })}
            onClick={props.onOpenProjects}
            active={projectsActive}
            selectionRef={activeActionRef}
            icon={<LayoutDashboard className="h-4 w-4" />}
            badge={
              !collapsed && (props.projectsBadgeCount ?? 0) > 0
                ? String(props.projectsBadgeCount)
                : undefined
            }
          />
        ) : null}
        <SidebarActionButton
          collapsed={collapsed}
          label={t("sidebar.searchAria")}
          onClick={props.onOpenSearch}
          icon={<Search className="h-4 w-4" />}
        />
        {props.settingsAvailable !== false ? (
          <>
            <SidebarActionButton
              collapsed={collapsed}
              label={t("sidebar.apps")}
              onClick={props.onOpenApps}
              onIntent={props.onSettingsIntent}
              active={props.activeUtility === "apps"}
              selectionRef={activeActionRef}
              icon={<Blocks className="h-4 w-4" />}
            />
            <SidebarActionButton
              collapsed={collapsed}
              label={t("sidebar.skills.title")}
              onClick={props.onOpenSkills}
              onIntent={props.onSettingsIntent}
              active={props.activeUtility === "skills"}
              selectionRef={activeActionRef}
              icon={<Brain className="h-4 w-4" />}
            />
            <SidebarActionButton
              collapsed={collapsed}
              label={t("sidebar.automations", { defaultValue: "Automations" })}
              onClick={props.onOpenAutomations}
              onIntent={props.onSettingsIntent}
              active={props.activeUtility === "automations"}
              selectionRef={activeActionRef}
              icon={<CalendarClock className="h-4 w-4" />}
            />
          </>
        ) : null}
        {props.archivedCount ? (
          <SidebarActionButton
            collapsed={collapsed}
            label={props.showArchived ? t("chat.hideArchived") : t("chat.showArchived")}
            onClick={props.onToggleArchived}
            icon={<Archive className="h-4 w-4" />}
          />
        ) : null}
      </SidebarSelectionHighlight>
      <div
        className={cn(
          "flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden transition-opacity duration-200",
          collapsed && "pointer-events-none opacity-0",
        )}
      >
        {!collapsed && homeEnabled ? (
          <div className="flex shrink-0 items-center justify-between px-3 pb-1 pt-2">
            <span className="text-[11.5px] font-medium text-muted-foreground/75">
              {t("sidebar.chatsHeading", { defaultValue: "Chats" })}
            </span>
            <button
              type="button"
              data-testid="sidebar-new-manual-chat"
              aria-label={t("sidebar.newManualChat", { defaultValue: "New chat" })}
              aria-keyshortcuts="Meta+Shift+O Control+Shift+O"
              title={`${t("sidebar.newManualChat", { defaultValue: "New chat" })} (${newChatShortcut})`}
              onClick={props.onNewManualChat ?? props.onNewChat}
              className="touch-target inline-flex h-6 w-6 items-center justify-center rounded-md text-muted-foreground/80 transition-colors hover:bg-sidebar-accent/75 hover:text-sidebar-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden />
            </button>
          </div>
        ) : null}
        {!collapsed && (
          <ChatList
            sessions={props.sessions}
            temporarySessions={props.temporarySessions}
            activeKey={props.activeKey}
            loading={props.loading}
            emptyLabel={t("chat.noSessions")}
            onSelect={props.onSelect}
            onCloseTemporaryChat={props.onCloseTemporaryChat}
            onRequestDelete={props.onRequestDelete}
            onRequestDeleteMany={props.onRequestDeleteMany}
            onTogglePin={props.onTogglePin}
            onRequestRename={props.onRequestRename}
            onCopySessionLink={props.onCopySessionLink}
            onToggleArchive={props.onToggleArchive}
            onToggleGroup={props.onToggleGroup}
            onRequestRenameProject={props.onRequestRenameProject}
            onNewChatInProject={props.onNewChatInProject}
            pinnedKeys={props.pinnedKeys}
            archivedKeys={props.archivedKeys}
            sessionOrder={props.sessionOrder}
            titleOverrides={props.titleOverrides}
            projectNameOverrides={props.projectNameOverrides}
            collapsedGroups={props.collapsedGroups}
            runningChatIds={props.runningChatIds}
            updatedChatIds={props.updatedChatIds}
            recoveryChatIds={props.recoveryChatIds}
            density={props.viewState?.density}
            showPreviews={props.viewState?.show_previews}
            showTimestamps={props.viewState?.show_timestamps}
            sort={props.viewState?.sort}
            showArchived={props.showArchived}
            defaultWorkspacePath={props.defaultWorkspacePath}
            actionMenuPortalContainer={
              props.containActionMenus ? menuPortalContainer : undefined
            }
          />
        )}
      </div>
      <SidebarQuotaWidget
        collapsed={collapsed}
        enabled={props.settingsAvailable !== false}
      />
      <div
        className={cn(
          "flex items-center gap-1 bg-sidebar/55 px-2.5 py-3 text-xs",
          collapsed && "w-14 flex-col px-0",
        )}
      >
        {props.settingsAvailable !== false ? (
          <SidebarActionButton
            collapsed={collapsed}
            label={t("sidebar.settings")}
            onClick={props.onOpenSettings}
            onIntent={props.onSettingsIntent}
            className={collapsed ? undefined : "flex-1"}
            icon={<Settings className="h-4 w-4" />}
          />
        ) : null}
        <ConnectionBadge />
      </div>
      </nav>
    </TooltipProvider>
  );
}

function SidebarActionButton({
  collapsed,
  label,
  icon,
  onClick,
  active = false,
  className,
  shortcut,
  ariaKeyShortcuts,
  onIntent,
  selectionRef,
  badge,
  trailing,
}: {
  collapsed: boolean;
  label: string;
  icon: ReactNode;
  onClick: () => void;
  active?: boolean;
  className?: string;
  shortcut?: string;
  ariaKeyShortcuts?: string;
  onIntent?: () => void;
  selectionRef?: RefObject<HTMLButtonElement>;
  badge?: string;
  trailing?: ReactNode;
}) {
  const title = shortcut ? `${label} (${shortcut})` : collapsed ? label : undefined;

  return (
    <Button
      ref={active ? selectionRef : undefined}
      type="button"
      variant={null}
      aria-label={label}
      aria-current={active ? "page" : undefined}
      aria-keyshortcuts={ariaKeyShortcuts}
      title={title}
      onClick={() => onClick()}
      onFocus={onIntent}
      onPointerEnter={onIntent}
      className={cn(
        "touch-target group h-8 min-w-0 gap-2 overflow-hidden rounded-xl font-medium",
        SIDEBAR_SELECTION_ACTION_ITEM_CLASS,
        collapsed
          ? "w-9 justify-center gap-0 px-0"
          : "w-full justify-start gap-2 px-3 text-[12.5px]",
        active
          ? "text-sidebar-accent-foreground"
          : "text-sidebar-foreground/85 hover:bg-sidebar-foreground/[0.035] hover:text-sidebar-foreground dark:hover:bg-white/[0.05]",
        className,
      )}
    >
      <span
        className={cn(
          "flex shrink-0 items-center justify-center transition-transform duration-300 ease-out",
          collapsed ? "translate-x-0" : "translate-x-0",
        )}
        aria-hidden
      >
        {icon}
      </span>
      <span
        className={cn(
          "min-w-0 overflow-hidden truncate whitespace-nowrap transition-[max-width,opacity,transform] duration-200 ease-out",
          collapsed
            ? "max-w-0 -translate-x-1 opacity-0"
            : "max-w-[12rem] translate-x-0 opacity-100",
        )}
      >
        {label}
      </span>
      {badge && !collapsed ? (
        <span className="ml-auto shrink-0 text-[11px] tabular-nums text-muted-foreground">
          {badge}
        </span>
      ) : null}
      {trailing && !collapsed ? <span className="ml-auto flex shrink-0">{trailing}</span> : null}
    </Button>
  );
}
