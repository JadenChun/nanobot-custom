import { useClient } from "@/providers/ClientProvider";
import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import {
  Bot,
  ChevronDown,
  ChevronRight,
  Globe2,
  ImageIcon,
  Mic,
  type LucideIcon,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { LanguageSwitcher } from "@/components/LanguageSwitcher";
import { DEFAULT_TRANSCRIPTION_SETTINGS } from "@/components/settings/capabilities/TranscriptionSettings";
import type { SettingsSectionKey } from "@/components/settings/contracts";
import type { AgentSettingsDraft } from "@/components/settings/models/ModelsSettings";
import { settingsProviderConfigured } from "@/components/settings/shared/ModelControls";
import {
  SettingsGroup,
  SettingsRow,
  SettingsSectionTitle,
} from "@/components/settings/shared/SettingsControls";
import {
  DeveloperRuntimeSections,
  RuntimeSystemSections,
  type DeveloperRuntimeSectionsProps,
} from "@/components/settings/system/RuntimeSettings";
import { TokenUsageHeatmap } from "@/components/settings/TokenUsageHeatmap";
import { ToggleButton } from "@/components/settings/ToggleButton";
import { Button } from "@/components/ui/button";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { useLogoFallback } from "@/hooks/useLogoFallback";
import { isLocalDesktopShell } from "@/lib/desktop-host";
import type {
  FileEditDisplayMode,
  LocalActivityMode,
  LocalDensity,
  LocalPreferences,
} from "@/lib/local-preferences";
import { providerBrand, providerDisplayLabel } from "@/lib/provider-brand";
import {
  showTaskNotification,
  requestTaskNotificationPermission,
  taskNotificationsSupported,
} from "@/lib/task-notifications";
import type { SettingsPayload } from "@/lib/types";
import { cn } from "@/lib/utils";

export function AboutSettings({
  settings,
  form,
  requiresRestartPending,
  onRestart,
  isRestarting,
  onSelectSection,
  showBrandLogos,
  developerOpen,
  onToggleDeveloper,
  developerProps,
}: {
  settings: SettingsPayload;
  form?: AgentSettingsDraft;
  requiresRestartPending?: boolean;
  onRestart?: () => void;
  isRestarting?: boolean;
  onSelectSection: (section: SettingsSectionKey) => void;
  showBrandLogos: boolean;
  developerOpen?: boolean;
  onToggleDeveloper?: () => void;
  developerProps?: DeveloperRuntimeSectionsProps;
}) {
  const { t } = useTranslation();
  const tx = (key: string, fallback: string) => t(key, { defaultValue: fallback });

  const activePresetName = settings.agent.model_preset;
  const activePreset =
    activePresetName && activePresetName !== "default"
      ? settings.model_presets.find((preset) => preset.name === activePresetName)?.name ??
        activePresetName
      : null;
  const activeProvider = settings.agent.resolved_provider ?? settings.agent.provider;
  const activeProviderConfigured = settingsProviderConfigured(settings, activeProvider);
  const activeProviderLabel = providerDisplayLabel(settings.providers, activeProvider);
  const activeModelValue = activeProviderConfigured
    ? settings.agent.model
    : tx("settings.values.notConfigured", "Not configured");
  const activeModelCaption = activeProviderConfigured
    ? [activeProvider, activePreset].filter(Boolean).join(" · ")
    : activeProviderLabel || settings.agent.model
      ? [activeProviderLabel, settings.agent.model].filter(Boolean).join(" · ")
      : tx("settings.byok.noConfiguredProviders", "No configured providers");
  const webStatus = settings.web.enable
    ? tx("settings.values.enabled", "Enabled")
    : tx("settings.values.disabled", "Disabled");
  const webSearchProvider =
    settings.web_search.providers.find((provider) => provider.name === settings.web_search.provider) ??
    settings.web_search.providers[0];
  const webSearchProviderLabel = providerDisplayLabel(
    settings.web_search.providers,
    settings.web_search.provider,
  );
  const webSearchCredentialStatus =
    webSearchProvider?.credential === "none"
      ? tx("settings.byok.webSearch.noCredentialRequired", "No key required")
      : webSearchProvider?.credential === "optional_api_key"
        ? settings.web_search.api_key_hint
          ? tx("settings.values.configured", "Configured")
          : tx("settings.byok.webSearch.noCredentialRequired", "No key required")
      : webSearchProvider?.credential === "base_url"
        ? settings.web_search.base_url
          ? tx("settings.values.configured", "Configured")
          : tx("settings.values.notConfigured", "Not configured")
        : settings.web_search.api_key_hint
          ? tx("settings.values.configured", "Configured")
          : tx("settings.values.notConfigured", "Not configured");
  const webCaption = `${webSearchProviderLabel} · ${webSearchCredentialStatus}`;
  const imageStatus = settings.image_generation.enabled
    ? tx("settings.values.enabled", "Enabled")
    : tx("settings.values.disabled", "Disabled");
  const imageCaption = `${providerDisplayLabel(settings.image_generation.providers, settings.image_generation.provider)} · ${
    settings.image_generation.provider_configured
      ? tx("settings.values.configured", "Configured")
      : tx("settings.values.notConfigured", "Not configured")
  }`;
  const transcription = settings.transcription ?? DEFAULT_TRANSCRIPTION_SETTINGS;
  const voiceStatus = transcription.enabled
    ? tx("settings.values.enabled", "Enabled")
    : tx("settings.values.disabled", "Disabled");
  const voiceCaption = `${providerDisplayLabel(transcription.providers, transcription.provider)} · ${
    transcription.provider_configured
      ? tx("settings.values.configured", "Configured")
      : tx("settings.values.notConfigured", "Not configured")
  }`;

  return (
    <div className="space-y-7">
      <section>
        <SettingsSectionTitle>{tx("settings.sections.about", "About")}</SettingsSectionTitle>
        <SettingsGroup>
          <VersionRow currentVersion={settings.version?.current} />
        </SettingsGroup>
      </section>

      <section className="rounded-panel bg-settings-surface px-4 py-4 sm:px-5">
        <TokenUsageHeatmap usage={settings.usage} timeZone={settings.agent.timezone} />
      </section>

      <section>
        <SettingsSectionTitle>{tx("settings.sections.status", "Status")}</SettingsSectionTitle>
        <SettingsGroup>
          <OverviewListRow
            icon={Bot}
            valueLogoProvider={activeProvider}
            title={tx("settings.overview.model", "Current model")}
            value={activeModelValue}
            caption={activeModelCaption}
            showBrandLogos={showBrandLogos}
            onClick={() => onSelectSection("models")}
          />
          <OverviewListRow
            icon={Globe2}
            valueLogoProvider={settings.web_search.provider}
            title={tx("settings.overview.webSearch", "Web search")}
            value={webStatus}
            caption={webCaption}
            showBrandLogos={showBrandLogos}
            onClick={() => onSelectSection("browser")}
          />
          <OverviewListRow
            icon={ImageIcon}
            valueLogoProvider={settings.image_generation.provider}
            title={tx("settings.overview.imageGeneration", "Image generation")}
            value={imageStatus}
            caption={imageCaption}
            showBrandLogos={showBrandLogos}
            onClick={() => onSelectSection("image")}
          />
          <OverviewListRow
            icon={Mic}
            valueLogoProvider={transcription.provider}
            title={tx("settings.overview.voiceInput", "Voice input")}
            value={voiceStatus}
            caption={voiceCaption}
            showBrandLogos={showBrandLogos}
            onClick={() => onSelectSection("voice")}
          />
        </SettingsGroup>
      </section>

      {form ? (
        <RuntimeSystemSections
          form={form}
          settings={settings}
          onRestart={onRestart}
          isRestarting={isRestarting}
          requiresRestartPending={Boolean(requiresRestartPending)}
        />
      ) : null}

      {developerProps && onToggleDeveloper ? (
        <section className="space-y-4">
          <SettingsGroup>
            <button
              type="button"
              aria-expanded={Boolean(developerOpen)}
              onClick={onToggleDeveloper}
              className="flex min-h-[60px] w-full items-center justify-between gap-4 px-4 py-3.5 text-left transition-colors hover:bg-muted/30 sm:px-5"
            >
              <span className="min-w-0">
                <span className="block text-[14px] font-medium leading-5 text-foreground">
                  {tx("settings.developer.title", "Developer")}
                </span>
                <span className="mt-0.5 block text-[12px] leading-5 text-muted-foreground">
                  {tx("settings.developer.description", "OpenAI-compatible API server and Langfuse tracing.")}
                </span>
              </span>
              <ChevronDown
                className={cn(
                  "h-4 w-4 shrink-0 text-muted-foreground transition-transform duration-150",
                  developerOpen && "rotate-180",
                )}
                aria-hidden
              />
            </button>
          </SettingsGroup>
          {developerOpen ? (
            <div className="space-y-7">
              <DeveloperRuntimeSections {...developerProps} />
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  );
}

export const OverviewSettings = AboutSettings;

function VersionRow({ currentVersion }: { currentVersion?: string }) {
  const { t } = useTranslation();
  const tx = (key: string, fallback: string) => t(key, { defaultValue: fallback });

  return (
    <div className="flex min-h-[62px] items-center gap-3 px-4 py-3.5 sm:px-5">
      <div className="min-w-0">
        <div className="text-[14px] font-medium leading-5 text-foreground">
          {tx("settings.about.version", "Version")}
        </div>
        <div className="mt-0.5 text-[12px] leading-5 text-muted-foreground">
          {currentVersion ? `v${currentVersion}` : "Kohaku"}
        </div>
      </div>
    </div>
  );
}

export function GeneralSettings({
  theme,
  onToggleTheme,
  localPrefs,
  onChangeLocalPrefs,
}: {
  theme: "light" | "dark";
  onToggleTheme: () => void;
  localPrefs: LocalPreferences;
  onChangeLocalPrefs: Dispatch<SetStateAction<LocalPreferences>>;
}) {
  const { t } = useTranslation();
  const tx = (key: string, fallback: string) => t(key, { defaultValue: fallback });
  const { client } = useClient();
  const [feedback, setFeedback] = useState("");
  const [sendingTest, setSendingTest] = useState(false);
  const mobile = window.nanobotMobileNotifications;
  const [push, setPush] = useState(Boolean(mobile?.pushActive));
  useEffect(() => {
    const update = () => setPush(Boolean(mobile?.pushActive));
    window.addEventListener("kohaku-push-status", update);
    return () => window.removeEventListener("kohaku-push-status", update);
  }, [mobile]);

  async function sendTestNotification() {
    if (sendingTest) return;
    setSendingTest(true);
    setFeedback("");
    try {
      if (push) {
        const result = await client.requestMutation<{ queued?: boolean }>("mobile.push", { test: true });
        setFeedback(result.queued ? tx("settings.rows.pushQueued", "The gateway queued the test alert.")
          : t("settings.rows.notifierUnavailable"));
        return;
      }
      const sent = await showTaskNotification({
        t,
        sound: localPrefs.notificationSound,
        requestMutation: (action, payload) => client.requestMutation(action, payload),
      });
      setFeedback(t(sent ? "settings.rows.notificationSent" : "settings.rows.notifierUnavailable"));
    } catch {
      setFeedback(t("settings.rows.notifierUnavailable"));
    } finally {
      setSendingTest(false);
    }
  }

  return (
    <div className="space-y-7">
      <section>
        <SettingsSectionTitle>{t("settings.sections.interface")}</SettingsSectionTitle>
        <SettingsGroup>
          <SettingsRow title={t("settings.rows.theme")}>
            <button
              type="button"
              onClick={onToggleTheme}
              className="inline-flex h-8 items-center rounded-full bg-muted p-0.5 text-[12px] font-medium text-muted-foreground"
            >
              <span
                className={cn(
                  "rounded-full px-3 py-1 transition-colors",
                  theme === "light" &&
                    "bg-background text-foreground ring-1 ring-inset ring-border/45",
                )}
              >
                {t("settings.values.light")}
              </span>
              <span
                className={cn(
                  "rounded-full px-3 py-1 transition-colors",
                  theme === "dark" &&
                    "bg-background text-foreground ring-1 ring-inset ring-border/45",
                )}
              >
                {t("settings.values.dark")}
              </span>
            </button>
          </SettingsRow>

          <SettingsRow
            title={tx("settings.rows.textSize", "Text size")}
            description={tx(
              "settings.help.textSize",
              "Enlarges text on this device without zooming the layout. Text also follows your system text size.",
            )}
          >
            <SegmentedControl
              value={localPrefs.textSize}
              ariaLabel={tx("settings.rows.textSize", "Text size")}
              options={[
                { value: "default", label: tx("settings.values.textSizeDefault", "Default") },
                { value: "large", label: tx("settings.values.textSizeLarge", "Large") },
                { value: "larger", label: tx("settings.values.textSizeLarger", "Larger") },
                { value: "largest", label: tx("settings.values.textSizeLargest", "Largest") },
              ]}
              onChange={(textSize) => onChangeLocalPrefs((prev) => ({ ...prev, textSize }))}
            />
          </SettingsRow>

          <SettingsRow title={t("settings.rows.language")}>
            <LanguageSwitcher />
          </SettingsRow>
        </SettingsGroup>
      </section>

      <section>
        <SettingsSectionTitle>{tx("settings.sections.localPreferences", "Local preferences")}</SettingsSectionTitle>
        <SettingsGroup>
          <SettingsRow title={tx("settings.rows.density", "Density")}>
            <SegmentedControl
              value={localPrefs.density}
              options={[
                { value: "comfortable", label: tx("settings.values.comfortable", "Comfortable") },
                { value: "compact", label: tx("settings.values.compact", "Compact") },
              ]}
              onChange={(density) =>
                onChangeLocalPrefs((prev) => ({ ...prev, density: density as LocalDensity }))
              }
            />
          </SettingsRow>
          <SettingsRow
            title={tx("settings.rows.activityMode", "Activity detail")}
            description={tx(
              "settings.help.activityMode",
              "Auto hides the live tool timeline while working (click to expand). Expanded keeps the live tool timeline open while working.",
            )}
          >
            <SegmentedControl
              value={localPrefs.activityMode}
              options={[
                { value: "auto", label: tx("settings.values.auto", "Auto") },
                { value: "expanded", label: tx("settings.values.expanded", "Expanded") },
              ]}
              onChange={(activityMode) =>
                onChangeLocalPrefs((prev) => ({ ...prev, activityMode: activityMode as LocalActivityMode }))
              }
            />
          </SettingsRow>
          <SettingsRow title={tx("settings.rows.fileEditDisplay", "File edit display")}>
            <SegmentedControl
              value={localPrefs.fileEditDisplayMode}
              options={[
                { value: "summary", label: tx("settings.values.summary", "Summary") },
                { value: "diff", label: tx("settings.values.diff", "Diff") },
                { value: "collapsed_diff", label: tx("settings.values.collapsedDiff", "Collapsed diff") },
              ]}
              onChange={(fileEditDisplayMode) =>
                onChangeLocalPrefs((prev) => ({
                  ...prev,
                  fileEditDisplayMode: fileEditDisplayMode as FileEditDisplayMode,
                }))
              }
            />
          </SettingsRow>
          <SettingsRow title={tx("settings.rows.codeWrap", "Code wrapping")}>
            <ToggleButton
              checked={localPrefs.codeWrap}
              onChange={(codeWrap) => onChangeLocalPrefs((prev) => ({ ...prev, codeWrap }))}
              ariaLabel={tx("settings.rows.codeWrap", "Code wrapping")}
              label={localPrefs.codeWrap ? tx("settings.values.on", "On") : tx("settings.values.off", "Off")}
            />
          </SettingsRow>
          <SettingsRow
            title={tx("settings.rows.brandLogos", "Brand logos")}
            description={tx(
              "settings.legal.thirdPartyBrands",
              "Product names, logos, and brands are property of their respective owners. Use is for identification only and does not imply endorsement.",
            )}
          >
            <ToggleButton
              checked={localPrefs.brandLogos}
              onChange={(brandLogos) => onChangeLocalPrefs((prev) => ({ ...prev, brandLogos }))}
              ariaLabel={tx("settings.rows.brandLogos", "Brand logos")}
              label={localPrefs.brandLogos ? tx("settings.values.on", "On") : tx("settings.values.off", "Off")}
            />
          </SettingsRow>
        </SettingsGroup>
      </section>

      <section>
        <SettingsSectionTitle>{tx("settings.sections.notifications", "Notifications")}</SettingsSectionTitle>
        <SettingsGroup>
          <SettingsRow
            title={tx("settings.rows.browserNotifications", "Task notifications")}
            description={tx(
              "settings.help.browserNotifications",
              "Notify when a request finishes while the app is not focused. Off by default.",
            )}
          >
            <ToggleButton
              checked={localPrefs.browserNotifications}
              disabled={!taskNotificationsSupported()}
              onChange={(enabled) => {
                setFeedback("");
                if (!enabled) {
                  onChangeLocalPrefs((prev) => ({ ...prev, browserNotifications: false }));
                  return;
                }
                void (async () => {
                  if (isLocalDesktopShell()) {
                    const probe = await client.requestMutation<{ available: boolean }>("desktop.notify", { checkOnly: true });
                    if (!probe.available) { setFeedback(t("settings.rows.notifierUnavailable")); return; }
                  }
                  const granted = await requestTaskNotificationPermission();
                  if (granted) {
                    onChangeLocalPrefs((prev) => ({ ...prev, browserNotifications: true }));
                  } else setFeedback(t("settings.rows.permissionDenied"));
                })().catch(() => setFeedback(t("settings.rows.notifierUnavailable")));
              }}
              ariaLabel={tx("settings.rows.browserNotifications", "Task notifications")}
              label={localPrefs.browserNotifications
                ? tx("settings.values.on", "On")
                : tx("settings.values.off", "Off")}
            />
          </SettingsRow>
          {localPrefs.browserNotifications && <>
            {mobile?.syncPush && <>
              <SettingsRow title={tx("settings.rows.pushDelivery", "Android delivery")}>
                <span className="text-sm text-muted-foreground">
                  {push ? tx("settings.rows.pushReady", "Push registered") : tx("settings.rows.pushLocal", "Local only")}
                </span>
              </SettingsRow>
              {push && ([
                ["pushCompleted", "Task completed"],
                ["pushFailed", "Task failed"],
                ["pushAttention", "Action required"],
                ["pushOtherDevices", "Tasks from other devices"],
              ] as const).map(([key, label]) => (
                <SettingsRow key={key} title={tx(`settings.rows.${key}`, label)}>
                  <ToggleButton checked={localPrefs[key] !== false}
                    onChange={enabled => onChangeLocalPrefs(prev => ({ ...prev, [key]: enabled }))}
                    ariaLabel={tx(`settings.rows.${key}`, label)}
                    label={t(localPrefs[key] !== false ? "settings.values.on" : "settings.values.off")} />
                </SettingsRow>
              ))}
            </>}
            <SettingsRow title={t("settings.rows.notificationSound")}>
              <ToggleButton checked={localPrefs.notificationSound}
                onChange={(notificationSound) => onChangeLocalPrefs((prev) => ({ ...prev, notificationSound }))}
                ariaLabel={t("settings.rows.notificationSound")}
                label={t(localPrefs.notificationSound ? "settings.values.on" : "settings.values.off")} />
            </SettingsRow>
            <SettingsRow title={t("settings.rows.notificationTest")}>
              <Button type="button" variant="outline" size="sm" disabled={sendingTest} onClick={sendTestNotification}>
                {t("settings.rows.testNotification")}
              </Button>
            </SettingsRow>

          </>}
          {feedback && <p role="status" className="px-4 pb-3 text-sm">{feedback}</p>}
        </SettingsGroup>
      </section>
    </div>
  );
}

export const AppearanceSettings = GeneralSettings;

function OverviewRowIcon({
  icon: Icon,
}: {
  icon: LucideIcon;
}) {
  return (
    <span className="grid h-9 w-9 shrink-0 place-items-center rounded-control bg-muted text-foreground/82 transition-colors group-hover:bg-muted/80 dark:bg-muted/70">
      <Icon className="h-4 w-4" aria-hidden />
    </span>
  );
}

function OverviewValueLogo({
  provider,
  showBrandLogos,
}: {
  provider: string | null | undefined;
  showBrandLogos: boolean;
}) {
  const brand = provider ? providerBrand(provider) : null;
  const { logoUrl, onLogoError, onLogoLoad } = useLogoFallback(brand?.logoUrls);

  if (!provider || !showBrandLogos || !brand) return null;

  if (logoUrl) {
    return (
      <span
        data-testid={`overview-logo-${provider}`}
        className="grid h-5 w-5 shrink-0 place-items-center overflow-hidden rounded-md border border-border/35 bg-background"
        aria-hidden
      >
        <img
          src={logoUrl}
          alt=""
          decoding="async"
          loading="lazy"
          className={cn("h-3.5 w-3.5 object-contain", brand.invertInDarkMode && "dark:invert")}
          onLoad={onLogoLoad}
          onError={onLogoError}
        />
      </span>
    );
  }

  return (
    <span
      data-testid={`overview-logo-fallback-${provider}`}
      className="grid h-5 w-5 shrink-0 place-items-center rounded-md text-[7.5px] font-semibold text-white"
      style={{ backgroundColor: brand.color }}
      aria-hidden
    >
      {brand.initials}
    </span>
  );
}

function OverviewListRow({
  icon: Icon,
  valueLogoProvider,
  title,
  value,
  caption,
  showBrandLogos = false,
  onClick,
}: {
  icon: LucideIcon;
  valueLogoProvider?: string | null;
  title: string;
  value: string;
  caption: string;
  showBrandLogos?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="group flex min-h-[68px] w-full items-center gap-3 px-4 py-3.5 text-left transition-colors hover:bg-muted/30 sm:px-5"
    >
      <OverviewRowIcon icon={Icon} />
      <span className="min-w-0 flex-1">
        <span className="block text-[14px] font-medium leading-5 text-foreground">{title}</span>
        <span className="mt-0.5 block truncate text-[12px] leading-5 text-muted-foreground">{caption}</span>
      </span>
      <span className="ml-auto flex min-w-0 max-w-[48%] items-center gap-2">
        <OverviewValueLogo provider={valueLogoProvider} showBrandLogos={showBrandLogos} />
        <span className="truncate text-right text-[13px] leading-5 text-muted-foreground">
          {value}
        </span>
        <ChevronRight
          className="h-4 w-4 shrink-0 text-muted-foreground/60 transition-transform group-hover:translate-x-0.5"
          aria-hidden
        />
      </span>
    </button>
  );
}
