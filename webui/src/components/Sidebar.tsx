import {
  type ReactNode,
  type RefObject,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  Server,
  ChevronDown,
  Archive,
  CalendarClock,
  Images,
  LayoutDashboard,
  Menu,
  Plus,
  Settings,
  SquarePen,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  ChatList,
  SessionActivityIndicator,
  type SidebarActivityState,
  type SidebarDeleteItem,
} from "@/components/ChatList";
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

declare global {
  interface Window {
    kohakuGateway?: {
      name: string;
      choose(): void;
      onName?(listener: (name: string) => void): () => void;
    };
  }
}

interface SidebarProps {
  sessions: ChatSummary[];
  activeKey: string | null;
  loading: boolean;
  newChatActive: boolean;
  homeActive?: boolean;
  /** Activity of the Kohaku Home conversation, shown on the Kohaku button. */
  homeActivity?: SidebarActivityState;
  projectsActive?: boolean;
  projectsLabel?: string;
  projectsBadgeCount?: number;
  onNewChat: () => void;
  onGoHome?: () => void;
  onNewManualChat?: () => void;
  onOpenProjects?: () => void;
  onOpenMedia?: () => void;
  onSelect: (key: string) => void;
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
  onOpenAutomations: () => void;
  /** Server administration is local-only; mobile hides these entry points. */
  settingsAvailable?: boolean;
  onSettingsIntent?: () => void;
  activeUtility?: "automations" | "media" | null;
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
  const gateway = typeof window === "undefined" ? undefined : window.kohakuGateway;
  const [gatewayName, setGatewayName] = useState(gateway?.name);
  useEffect(() => gateway?.onName?.(setGatewayName), [gateway]);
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
  // With Home enabled, New chat lives beside "Chats" in the expanded sidebar;
  // don't add another New chat button on the collapsed rail.
  const showNewChatAction = !homeEnabled;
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
            "flex items-start justify-between px-2.5 pb-2.5 pt-3",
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
                  ? "hover:bg-sidebar-accent/75"
                  : "pointer-events-none",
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
              className="host-no-drag mt-1 h-7 w-7 shrink-0 rounded-lg text-muted-foreground/85 hover:bg-sidebar-accent/75 hover:text-sidebar-foreground"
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
          "relative space-y-1.5 px-2.5 pb-2",
          props.hideBrand && !showCollapse && "pt-2",
        )}
      >
        {gateway && (
          <SidebarActionButton
            collapsed={collapsed}
            dataTestId="sidebar-gateway-button"
            label={gatewayName ?? t("sidebar.gateway", { defaultValue: "Choose gateway" })}
            ariaLabel={t("sidebar.gateway", { defaultValue: "Choose gateway" })}
            ariaHasPopup="dialog"
            titleOverride={gatewayName}
            onClick={() => gateway.choose()}
            icon={<Server className="h-4 w-4" />}
            trailing={<ChevronDown className="h-3.5 w-3.5 text-muted-foreground/75" />}
          />
        )}
        {props.onGoHome ? (
          <div
            data-testid="sidebar-kohaku-home"
            className="w-full"
          >
            <SidebarActionButton
              collapsed={collapsed}
              label={t("sidebar.kohakuHome", { defaultValue: "Kohaku" })}
              onClick={props.onGoHome}
              active={homeActive}
              selectionRef={activeActionRef}
              icon={(
                <span className="relative flex">
                  <img
                    src="/brand/kohaku_icon_192.png"
                    alt=""
                    className="h-4 w-4 shrink-0 rounded-sm object-contain"
                    draggable={false}
                  />
                  {props.homeActivity ? (
                    <span
                      data-testid="sidebar-kohaku-activity-dot"
                      className={cn(
                        "absolute -right-1 -top-1 h-2 w-2 rounded-full ring-2 ring-sidebar transition-opacity duration-150 ease-out motion-reduce:transition-none",
                        props.homeActivity === "running" ? "bg-blue-500" : "bg-[#ff8a3d]",
                        collapsed ? "opacity-100" : "pointer-events-none opacity-0",
                      )}
                    />
                  ) : null}
                </span>
              )}
              trailing={props.homeActivity ? (
                <SessionActivityIndicator state={props.homeActivity} />
              ) : undefined}
            />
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
              (props.projectsBadgeCount ?? 0) > 0
                ? String(props.projectsBadgeCount)
                : undefined
            }
          />
        ) : null}
        {props.onOpenMedia ? (
          <SidebarActionButton
            collapsed={collapsed}
            label={t("sidebar.media", { defaultValue: "Media" })}
            onClick={props.onOpenMedia}
            active={props.activeUtility === "media"}
            selectionRef={activeActionRef}
            icon={<Images className="h-4 w-4" />}
          />
        ) : null}
        {props.settingsAvailable !== false ? (
          <SidebarActionButton
            collapsed={collapsed}
            label={t("sidebar.automations", { defaultValue: "Automations" })}
            onClick={props.onOpenAutomations}
            onIntent={props.onSettingsIntent}
            active={props.activeUtility === "automations"}
            selectionRef={activeActionRef}
            icon={<CalendarClock className="h-4 w-4" />}
          />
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
            activeKey={props.activeKey}
            loading={props.loading}
            emptyLabel={t("chat.noSessions")}
            onSelect={props.onSelect}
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
      {props.settingsAvailable !== false ? (
        <div className="flex items-center bg-sidebar/55 px-2.5 py-3 text-xs">
          <SidebarActionButton
            collapsed={collapsed}
            label={t("sidebar.settings")}
            onClick={props.onOpenSettings}
            onIntent={props.onSettingsIntent}
            icon={<Settings className="h-4 w-4" />}
          />
        </div>
      ) : null}
      </nav>
    </TooltipProvider>
  );
}

function SidebarActionButton({
  collapsed,
  label,
  ariaLabel,
  ariaHasPopup,
  titleOverride,
  dataTestId,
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
  ariaLabel?: string;
  ariaHasPopup?: "dialog" | "menu" | "listbox" | "tree" | "grid" | boolean;
  titleOverride?: string;
  dataTestId?: string;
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
  const title =
    titleOverride ?? (shortcut ? `${label} (${shortcut})` : collapsed ? label : undefined);

  return (
    <Button
      ref={active ? selectionRef : undefined}
      type="button"
      variant={null}
      data-testid={dataTestId}
      aria-label={ariaLabel ?? label}
      aria-haspopup={ariaHasPopup}
      aria-current={active ? "page" : undefined}
      aria-keyshortcuts={ariaKeyShortcuts}
      title={title}
      onClick={() => onClick()}
      onFocus={onIntent}
      onPointerEnter={onIntent}
      className={cn(
        "touch-target group flex h-8 w-full min-w-0 items-center justify-start gap-2.5 overflow-hidden rounded-xl px-2.5 text-[12.5px] font-medium",
        SIDEBAR_SELECTION_ACTION_ITEM_CLASS,
        active
          ? "text-sidebar-accent-foreground"
          : "text-sidebar-foreground/85 hover:bg-sidebar-foreground/[0.035] hover:text-sidebar-foreground dark:hover:bg-white/[0.05]",
        className,
      )}
    >
      <span
        className="flex h-4 w-4 shrink-0 items-center justify-center"
        aria-hidden
      >
        {icon}
      </span>
      <span
        aria-hidden={collapsed || undefined}
        className={cn(
          "min-w-0 flex-1 truncate whitespace-nowrap text-left transition-opacity duration-150 ease-out motion-reduce:transition-none",
          collapsed ? "pointer-events-none opacity-0" : "opacity-100",
        )}
      >
        {label}
      </span>
      {badge ? (
        <span
          aria-hidden={collapsed || undefined}
          className={cn(
            "ml-auto shrink-0 text-[11px] tabular-nums text-muted-foreground transition-opacity duration-150 ease-out motion-reduce:transition-none",
            collapsed ? "pointer-events-none opacity-0" : "opacity-100",
          )}
        >
          {badge}
        </span>
      ) : null}
      {trailing ? (
        <span
          aria-hidden={collapsed || undefined}
          className={cn(
            "ml-auto flex shrink-0 transition-opacity duration-150 ease-out motion-reduce:transition-none",
            collapsed ? "pointer-events-none opacity-0" : "opacity-100",
          )}
        >
          {trailing}
        </span>
      ) : null}
    </Button>
  );
}
