import { Fragment, useRef } from "react";
import {
  Blocks,
  Bot,
  Brain,
  Check,
  ChevronDown,
  ChevronLeft,
  Folder,
  Info,
  LogOut,
  MessageCircle,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  type LucideIcon,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  SIDEBAR_SELECTION_ITEM_CLASS,
  SidebarSelectionHighlight,
} from "@/components/SidebarSelectionHighlight";
import {
  canonicalSettingsSection,
  type SettingsNavSectionKey,
  type SettingsSectionKey,
} from "@/components/settings/contracts";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { isMobileRuntimeActive } from "@/lib/mobile-runtime";
import { cn } from "@/lib/utils";

interface SettingsNavItem {
  key: SettingsNavSectionKey;
  icon: LucideIcon;
  labelKey: string;
  fallback: string;
}

interface SettingsNavGroup {
  id: string;
  labelKey: string;
  fallback: string;
  items: SettingsNavItem[];
}

const SETTINGS_NAV_GROUPS: SettingsNavGroup[] = [
  {
    id: "general",
    labelKey: "settings.groups.general",
    fallback: "General",
    items: [
      { key: "general", icon: SlidersHorizontal, labelKey: "settings.nav.general", fallback: "General" },
    ],
  },
  {
    id: "ai",
    labelKey: "settings.sections.ai",
    fallback: "AI",
    items: [
      { key: "models", icon: Bot, labelKey: "settings.nav.models", fallback: "Models" },
      { key: "capabilities", icon: Sparkles, labelKey: "settings.sections.capabilities", fallback: "Capabilities" },
    ],
  },
  {
    id: "extensions",
    labelKey: "settings.groups.extensions",
    fallback: "Extensions",
    items: [
      { key: "apps", icon: Blocks, labelKey: "settings.nav.apps", fallback: "Apps" },
      { key: "skills", icon: Brain, labelKey: "settings.nav.skills", fallback: "Skills" },
      { key: "channels", icon: MessageCircle, labelKey: "settings.nav.channels", fallback: "Channels" },
    ],
  },
  {
    id: "workspace_access",
    labelKey: "settings.groups.workspaceAccess",
    fallback: "Workspace & Access",
    items: [
      { key: "folders", icon: Folder, labelKey: "settings.nav.foldersSafety", fallback: "Folders & Safety" },
      { key: "remote_access", icon: Smartphone, labelKey: "settings.nav.remote_access", fallback: "Remote access" },
      { key: "about", icon: Info, labelKey: "settings.sections.about", fallback: "About" },
    ],
  },
];

const SETTINGS_NAV_ITEMS: SettingsNavItem[] = SETTINGS_NAV_GROUPS.flatMap((group) => group.items);

export function standaloneSectionTitle(section: SettingsSectionKey): string {
  const canonical = canonicalSettingsSection(section);
  if (canonical === "automations") return "Automations";
  return SETTINGS_NAV_ITEMS.find((item) => item.key === canonical)?.fallback ?? "Settings";
}

export function SettingsSidebar({
  activeSection,
  onSelectSection,
  onBackToChat,
  onLogout,
  hostChromeInset,
}: {
  activeSection: SettingsSectionKey;
  onSelectSection: (section: SettingsSectionKey) => void;
  onBackToChat: () => void;
  onLogout?: () => void;
  hostChromeInset?: boolean;
}) {
  const { t } = useTranslation();
  const activeNavItemRef = useRef<HTMLButtonElement>(null);
  const canonicalActive = canonicalSettingsSection(activeSection);
  const activeItem = SETTINGS_NAV_ITEMS.find((item) => item.key === canonicalActive)
    ?? SETTINGS_NAV_ITEMS[0];
  const ActiveIcon = activeItem.icon;
  const activeLabel = t(activeItem.labelKey, {
    defaultValue: activeItem.fallback,
  });

  return (
    <aside
      className={cn(
        "flex w-full shrink-0 flex-col bg-settings-surface px-3 pb-2 lg:w-[17rem] lg:px-3 lg:pb-4",
        hostChromeInset ? "pt-10 lg:pt-10" : "pt-4 lg:pt-4",
      )}
    >
      <button
        type="button"
        onClick={onBackToChat}
        className={cn(
          "touch-target mb-2 inline-flex w-fit items-center gap-1.5 rounded-full px-2.5 py-1.5 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground lg:mb-3",
          hostChromeInset && "-ml-1",
        )}
      >
        <ChevronLeft className="h-3.5 w-3.5" aria-hidden />
        {t("settings.backToChat")}
      </button>
      <div className="mb-3 px-1 lg:mb-4 lg:px-2">
        <h1 className="text-[18px] font-normal tracking-normal text-foreground">
          {t("settings.sidebar.title")}
        </h1>
      </div>

      <nav
        aria-label={t("settings.sidebar.ariaLabel")}
        className="w-full"
      >
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button
              type="button"
              aria-label={`${t("settings.sidebar.title")}: ${activeLabel}`}
              className="touch-target flex h-11 w-full items-center gap-2.5 rounded-control bg-sidebar-accent px-3 text-left text-[13px] font-medium text-foreground transition-colors hover:bg-sidebar-accent/80 lg:hidden"
            >
              <ActiveIcon className="h-4 w-4 shrink-0" strokeWidth={2} aria-hidden />
              <span className="min-w-0 flex-1 truncate">{activeLabel}</span>
              <ChevronDown className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent
            align="start"
            sideOffset={6}
            className="w-[var(--radix-dropdown-menu-trigger-width)] max-w-[calc(100vw-1.5rem)]"
          >
            {SETTINGS_NAV_GROUPS.map((group, groupIndex) => (
              <Fragment key={group.id}>
                {groupIndex > 0 ? <DropdownMenuSeparator /> : null}
                <DropdownMenuLabel className="px-2.5 py-1 text-[11px] font-medium uppercase tracking-[0.06em] text-muted-foreground/70">
                  {t(group.labelKey, { defaultValue: group.fallback })}
                </DropdownMenuLabel>
                {group.items.map(({ key, icon: Icon, labelKey, fallback }) => {
                  const active = key === canonicalActive;
                  return (
                    <DropdownMenuItem
                      key={key}
                      aria-current={active ? "page" : undefined}
                      onSelect={() => onSelectSection(key)}
                      className={cn(
                        "flex h-10 cursor-default items-center gap-2.5 px-2.5 text-[13px] font-medium",
                        active && "bg-sidebar-accent text-foreground focus:bg-sidebar-accent",
                      )}
                    >
                      <Icon className="h-4 w-4 shrink-0" strokeWidth={2} aria-hidden />
                      <span className="min-w-0 flex-1 truncate">
                        {t(labelKey, { defaultValue: fallback })}
                      </span>
                      {active ? <Check className="h-4 w-4 shrink-0" aria-hidden /> : null}
                    </DropdownMenuItem>
                  );
                })}
              </Fragment>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>

        <SidebarSelectionHighlight
          targetRef={activeNavItemRef}
          activeId={canonicalActive}
          scope="settings"
          className="relative hidden lg:block"
        >
          {SETTINGS_NAV_GROUPS.map((group, groupIndex) => (
            <div key={group.id} className={cn("space-y-0.5", groupIndex > 0 && "pt-4")}>
              <div className="px-2.5 pb-1 text-[11px] font-medium uppercase tracking-[0.06em] text-muted-foreground/65">
                {t(group.labelKey, { defaultValue: group.fallback })}
              </div>
              {group.items.map(({ key, icon: Icon, labelKey, fallback }) => {
                const active = key === canonicalActive;
                return (
                  <button
                    ref={active ? activeNavItemRef : undefined}
                    key={key}
                    type="button"
                    aria-current={active ? "page" : undefined}
                    onClick={() => onSelectSection(key)}
                    className={cn(
                      "touch-target flex h-9 w-full items-center gap-2 rounded-xl px-2.5 text-left text-[13px] font-medium",
                      SIDEBAR_SELECTION_ITEM_CLASS,
                      active
                        ? "text-sidebar-accent-foreground"
                        : "text-muted-foreground/78 hover:bg-muted/45 hover:text-foreground",
                    )}
                  >
                    <Icon className="h-4 w-4 shrink-0" strokeWidth={2} aria-hidden />
                    <span className="truncate">
                      {t(labelKey, { defaultValue: fallback })}
                    </span>
                  </button>
                );
              })}
            </div>
          ))}
        </SidebarSelectionHighlight>
      </nav>

      {isMobileRuntimeActive() && onLogout ? (
        <div className="mt-2 block pt-2 lg:mt-auto lg:pt-4">
          <Button
            type="button"
            variant="ghost"
            onClick={onLogout}
            className="h-9 w-full justify-start gap-2 rounded-control px-2.5 text-[13px] font-medium text-muted-foreground hover:bg-destructive/8 hover:text-destructive"
          >
            <LogOut className="h-4 w-4" aria-hidden />
            {t("app.account.unpair", { defaultValue: "Unpair / Switch server" })}
          </Button>
        </div>
      ) : null}
    </aside>
  );
}
