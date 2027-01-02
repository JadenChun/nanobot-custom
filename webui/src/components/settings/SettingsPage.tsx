import { useLayoutEffect, useRef, useState } from "react";
import { ChevronLeft, Loader2 } from "lucide-react";

import { RemoteAccessSettings } from "@/components/settings/RemoteAccessSettings";
import { isMobileRuntimeActive } from "@/lib/mobile-runtime";
import { useClient, useSuperAgentEnabled } from "@/providers/ClientProvider";
import { SkillsCatalogSettings } from "@/components/settings/SkillsCatalogSettings";
import { ImageGenerationSettings } from "@/components/settings/capabilities/ImageGenerationSettings";
import { AdvancedSettings } from "@/components/settings/capabilities/SecuritySettings";
import { TranscriptionSettings } from "@/components/settings/capabilities/TranscriptionSettings";
import { WebSettings } from "@/components/settings/capabilities/WebSettings";
import {
  canonicalSettingsSection,
  capabilitiesTabForSection,
  modelsTabForSection,
  type CapabilitiesTabKey,
  type ModelsTabKey,
} from "@/components/settings/contracts";
import { ModelRoutingSection } from "@/components/settings/models/ModelRoutingSection";
import { ModelsSettings } from "@/components/settings/models/ModelsSettings";
import { ProviderModelsCatalog } from "@/components/settings/models/ProviderModelsCatalog";
import {
  ProviderOAuthLoginDialog,
  ProvidersSettings,
  providerFormFromRow,
} from "@/components/settings/models/ProviderSettings";
import { AboutSettings, GeneralSettings } from "@/components/settings/overview/OverviewSettings";
import { SettingsSidebar, standaloneSectionTitle } from "@/components/settings/SettingsSidebar";
import {
  KohakuFeatureInstallDialog,
  SettingsGroup,
  SettingsRow,
} from "@/components/settings/shared/SettingsControls";
import { AppsCatalogSettings } from "@/components/settings/system/AppsSettings";
import {
  AutomationDeleteDialog,
  AutomationEditDialog,
  AutomationsSettings,
} from "@/components/settings/system/AutomationsSettings";
import { ChannelsSettings } from "@/components/settings/system/ChannelsSettings";
import { FoldersProjectsManager } from "@/components/settings/folders/FoldersProjectsManager";
import { SegmentedControl } from "@/components/ui/segmented-control";
import type { SettingsController } from "@/components/settings/useSettingsController";
import type { SkillSummary, WorkspacesPayload } from "@/lib/types";
import { cn } from "@/lib/utils";

interface SettingsPageProps {
  controller: SettingsController;
  theme: "light" | "dark";
  showSidebar: boolean;
  onToggleTheme: () => void;
  onBackToChat: () => void;
  skills: SkillSummary[];
  skillsCatalogComplete: boolean;
  skillsCatalogNotice?: string;
  skillsCatalogLoading?: boolean;
  skillsCatalogError?: string | null;
  onRetrySkillsCatalog?: () => void;
  onLogout?: () => void;
  isRestarting: boolean;
  hostChromeInset: boolean;
  workspaces: WorkspacesPayload | null;
  onRefreshWorkspaces: () => Promise<void>;
  onPickWorkspaceFolder?: () => Promise<string | null>;
}

export function SettingsPage({
  controller,
  theme,
  showSidebar,
  onToggleTheme,
  onBackToChat,
  skills,
  skillsCatalogComplete,
  skillsCatalogNotice,
  skillsCatalogLoading,
  skillsCatalogError,
  onRetrySkillsCatalog,
  onLogout,
  isRestarting,
  hostChromeInset,
  workspaces,
  onRefreshWorkspaces,
  onPickWorkspaceFolder,
}: SettingsPageProps) {
  const { client } = useClient();
  const superAgent = useSuperAgentEnabled();
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const {
    activeSection,
    apiService,
    apiServiceAction,
    apiServiceError,
    apiServiceLoading,
    appsKindFilter,
    appsQuery,
    autoFallbackSaving,
    automationAction,
    automationPendingDelete,
    automationPendingEdit,
    automations,
    automationsError,
    automationsFilter,
    automationsLoading,
    automationsQuery,
    automationsSort,
    beginModelPresetCreation,
    cancelModelPresetCreation,
    changeModelCallOrder,
    channelsQuery,
    cliApps,
    cliAppsAction,
    cliAppsError,
    cliAppsFocusName,
    cliAppsLoading,
    cliAppsMessage,
    closeProviderOAuthFlow,
    completeProviderOAuthResponse,
    createCustomProvider,
    customMcpForm,
    developerOpen,
    editingProviderKeys,
    error,
    expandedProvider,
    featureCatalog,
    form,
    handleApiServiceAction,
    handleAutomationAction,
    handleAutomationEdit,
    handleCliAppAction,
    handleImportMcpConfig,
    handleMcpOAuthCancel,
    handleMcpOAuthComplete,
    handleMcpOAuthConnect,
    handleMcpOAuthOpen,
    handleMcpPresetAction,
    handleMcpToolsChange,
    handleMigrateModelConfigurations,
    handleKohakuFeatureAction,
    handleSaveCustomMcp,
    handleToggleProvider,
    handleWebSearchProviderChange,
    hasPendingRestart,
    hostEngineApplying,
    imageGenerationDirty,
    imageGenerationForm,
    imageGenerationSaving,
    installCapabilities,
    loading,
    localPrefs,
    mcpConfigImport,
    mcpError,
    mcpFieldValues,
    mcpMessage,
    mcpOAuthCallbackError,
    mcpOAuthCallbackUrl,
    mcpOAuthCompleting,
    mcpOAuthFlow,
    mcpOAuthPopupBlocked,
    mcpPresetAction,
    mcpPresets,
    mcpPresetsLoading,
    modelCallOrder,
    modelCallOrderSaving,
    modelConfigurationSaving,
    modelDirty,
    modelMigrationSaving,
    modelPresetBeforeCreateRef,
    modelPresetCreating,
    modelPresetEditingName,
    modelPresetNameError,
    nanobotFeatureAction,
    nanobotFeatureConfirm,
    nanobotFeatures,
    nanobotFeaturesError,
    nanobotFeaturesLoading,
    networkSafetyDirty,
    networkSafetyForm,
    networkSafetySaving,
    pendingRestartSections,
    pendingProviderModelToggles,
    providerCatalogRefreshKey,
    providerForms,
    providerOAuthCompleting,
    providerOAuthDialogError,
    providerOAuthFlow,
    providerOAuthResponse,
    providerSaving,
    refreshSettings,
    remoteBrowserAccess,
    removeProvider,
    resetWebSearchDraft,
    restartViaSettingsSurface,
    runProviderOAuth,
    saveImageGenerationSettings,
    saveModelSettings,
    saveNetworkSafetySettings,
    saveProvider,
    saveTranscriptionSettings,
    saveWebSearch,
    saving,
    selectSection,
    setAppsKindFilter,
    setAppsQuery,
    setAutomationPendingDelete,
    setAutomationPendingEdit,
    setAutomationsFilter,
    setAutomationsQuery,
    setAutomationsSort,
    setChannelsQuery,
    setCliAppsError,
    setCliAppsMessage,
    setCustomMcpForm,
    setDeveloperOpen,
    setForm,
    setImageGenerationForm,
    setLocalPrefs,
    setMcpConfigImport,
    setMcpError,
    setMcpFieldValues,
    setMcpMessage,
    setMcpOAuthCallbackError,
    setMcpOAuthCallbackUrl,
    setModelPresetCreating,
    setModelPresetEditingName,
    setModelPresetNameError,
    setKohakuFeatureConfirm,
    setKohakuFeatures,
    setKohakuFeaturesError,
    setNetworkSafetyForm,
    setProviderForms,
    setProviderOAuthDialogError,
    setProviderOAuthResponse,
    setTranscriptionForm,
    setWebSearchForm,
    setWebSearchKeyEditing,
    setWebSearchKeyVisible,
    settings,
    t,
    toggleAutoFallback,
    toggleProviderKeyEditing,
    toggleProviderKeyVisibility,
    token,
    toggleProviderModel,
    transcriptionDirty,
    transcriptionForm,
    transcriptionSaving,
    updateModelRouting,
    visibleProviderKeys,
    webSearchForm,
    webSearchKeyEditing,
    webSearchKeyVisible,
    webSearchSaving,
  } = controller;

  const canonicalSection = canonicalSettingsSection(activeSection);
  const [explicitModelsTab, setExplicitModelsTab] = useState<ModelsTabKey | null>(null);
  const [lastCanonicalSection, setLastCanonicalSection] = useState(canonicalSection);
  if (canonicalSection !== lastCanonicalSection) {
    setLastCanonicalSection(canonicalSection);
    if (canonicalSection !== "models") setExplicitModelsTab(null);
  }
  const hasConfiguredProvider = Boolean(settings?.providers.some((provider) => provider.configured));
  const hasNamedPresets = Boolean(settings?.model_presets.some((preset) => !preset.is_default));
  const needsLegacyMigration = settings?.model_configuration_migratable === true;
  const showModelRoutingTab = Boolean(superAgent && settings?.superagent_model_routing);
  const defaultModelsTab: ModelsTabKey =
    hasConfiguredProvider || hasNamedPresets || needsLegacyMigration ? "presets" : "providers";
  const requestedModelsTab = modelsTabForSection(activeSection) ?? explicitModelsTab;
  const resolvedModelsTab: ModelsTabKey =
    requestedModelsTab === "routing" && !showModelRoutingTab
      ? defaultModelsTab
      : (requestedModelsTab ?? defaultModelsTab);
  const activeCapabilitiesTab: CapabilitiesTabKey = capabilitiesTabForSection(activeSection) ?? "web";

  useLayoutEffect(() => {
    if (scrollContainerRef.current) {
      scrollContainerRef.current.scrollTop = 0;
    }
  }, [canonicalSection, activeCapabilitiesTab, resolvedModelsTab]);

  const renderSection = () => {
    if (!settings) return null;
    switch (canonicalSection) {
      case "general":
        return (
          <GeneralSettings
            theme={theme}
            onToggleTheme={onToggleTheme}
            localPrefs={localPrefs}
            onChangeLocalPrefs={setLocalPrefs}
          />
        );
      case "models":
        return (
          <div className="space-y-6">
            <SegmentedControl
              value={resolvedModelsTab}
              ariaLabel={t("settings.nav.models", { defaultValue: "Models" })}
              options={[
                { value: "presets", label: t("settings.models.tabs.presets", { defaultValue: "Models & presets" }) },
                { value: "providers", label: t("settings.nav.providers", { defaultValue: "Providers" }) },
                ...(showModelRoutingTab
                  ? [{ value: "routing" as const, label: t("settings.modelRouting.title", { defaultValue: "Model routing" }) }]
                  : []),
              ]}
              onChange={(next) => {
                const tab = next as ModelsTabKey;
                setExplicitModelsTab(tab);
                selectSection(
                  tab === "providers"
                    ? "providers"
                    : tab === "routing"
                      ? "model_routing"
                      : "models",
                );
              }}
            />
            {resolvedModelsTab === "presets" ? (
              <ProviderModelsCatalog
                token={token}
                settings={settings}
                modelCallOrder={modelCallOrder}
                providerCatalogRefreshKey={providerCatalogRefreshKey}
                showBrandLogos={localPrefs.brandLogos}
                pendingToggles={pendingProviderModelToggles}
                orderSaving={modelCallOrderSaving || modelConfigurationSaving}
                onToggleProviderModel={toggleProviderModel}
              >
                {(presetLabels) => (
                  <ModelsSettings
                    presetLabels={presetLabels}
                    token={token}
                    form={form}
                    setForm={setForm}
                    editingPresetName={modelPresetEditingName}
                    presetNameError={modelPresetNameError}
                    settings={settings}
                    dirty={modelDirty}
                    creating={modelPresetCreating}
                    creatingSaving={modelConfigurationSaving}
                    callOrder={modelCallOrder}
                    saving={saving}
                    orderSaving={modelCallOrderSaving || modelConfigurationSaving || pendingProviderModelToggles.size > 0}
                    autoFallbackSaving={autoFallbackSaving}
                    migrationSaving={modelMigrationSaving}
                    showBrandLogos={localPrefs.brandLogos}
                    providerSaving={providerSaving}
                    onChangeCallOrder={changeModelCallOrder}
                    onToggleAutoFallback={toggleAutoFallback}
                    onProviderOAuthLogin={(provider) => runProviderOAuth(provider, "login")}
                    onSave={saveModelSettings}
                    onMigrate={handleMigrateModelConfigurations}
                    onBeginCreate={beginModelPresetCreation}
                    onCancelCreate={cancelModelPresetCreation}
                    onClearPresetNameError={() => setModelPresetNameError(null)}
                    onSelectConfiguration={(name) => {
                      setModelPresetCreating(false);
                      setModelPresetEditingName(name);
                      setModelPresetNameError(null);
                      modelPresetBeforeCreateRef.current = null;
                    }}
                  />
                )}
              </ProviderModelsCatalog>
            ) : resolvedModelsTab === "routing" && settings.superagent_model_routing ? (
              <ModelRoutingSection
                routing={settings.superagent_model_routing}
                onSaved={updateModelRouting}
              />
            ) : (
              <ProvidersSettings
                settings={settings}
                nanobotFeatures={nanobotFeatures}
                featureAction={nanobotFeatureAction}
                capabilityError={nanobotFeaturesError}
                expandedProvider={expandedProvider}
                providerForms={providerForms}
                visibleProviderKeys={visibleProviderKeys}
                editingProviderKeys={editingProviderKeys}
                providerSaving={providerSaving}
                showBrandLogos={localPrefs.brandLogos}
                remoteBrowserAccess={remoteBrowserAccess}
                onToggleProvider={handleToggleProvider}
                onToggleProviderKey={toggleProviderKeyVisibility}
                onToggleProviderKeyEditing={toggleProviderKeyEditing}
                onChangeProviderForm={(provider, value) =>
                  setProviderForms((prev) => ({
                    ...prev,
                    [provider]: {
                      ...(prev[provider] ?? providerFormFromRow(
                        settings.providers.find((row) => row.name === provider) ?? {
                          name: provider,
                          label: provider,
                          configured: false,
                        },
                      )),
                      ...value,
                    },
                  }))
                }
                onSaveProvider={saveProvider}
                onCreateCustomProvider={createCustomProvider}
                onRemoveProvider={removeProvider}
                onProviderOAuthLogin={(provider) => runProviderOAuth(provider, "login")}
                onProviderOAuthLogout={(provider) => runProviderOAuth(provider, "logout")}
                onRefreshProviderStatus={refreshSettings}
                imageProviderRestartPending={pendingRestartSections.image || pendingRestartSections.runtime}
                onRestart={restartViaSettingsSurface}
                isRestarting={isRestarting || hostEngineApplying}
              />
            )}
          </div>
        );
      case "capabilities":
        return (
          <div className="space-y-6">
            <SegmentedControl
              value={activeCapabilitiesTab}
              ariaLabel={t("settings.sections.capabilities", { defaultValue: "Capabilities" })}
              options={[
                { value: "web", label: t("settings.nav.browser", { defaultValue: "Web" }) },
                { value: "image", label: t("settings.nav.image", { defaultValue: "Image" }) },
                { value: "voice", label: t("settings.nav.voice", { defaultValue: "Voice" }) },
              ]}
              onChange={(next) => {
                const tab = next as CapabilitiesTabKey;
                selectSection(tab === "web" ? "browser" : tab);
              }}
            />
            {activeCapabilitiesTab === "web" ? (
              <WebSettings
                settings={settings}
                form={webSearchForm}
                keyVisible={webSearchKeyVisible}
                keyEditing={webSearchKeyEditing}
                saving={webSearchSaving}
                onChangeForm={setWebSearchForm}
                onChangeProvider={handleWebSearchProviderChange}
                onToggleKey={() => setWebSearchKeyVisible((visible) => !visible)}
                onToggleKeyEditing={() => {
                  setWebSearchKeyEditing((editing) => !editing);
                  setWebSearchKeyVisible(false);
                  setWebSearchForm((prev) => ({ ...prev, apiKey: "" }));
                }}
                onReset={resetWebSearchDraft}
                onSave={saveWebSearch}
                showBrandLogos={localPrefs.brandLogos}
                onRestart={restartViaSettingsSurface}
                isRestarting={isRestarting || hostEngineApplying}
                requiresRestartPending={pendingRestartSections.browser}
                olostepFeature={featureCatalog.find((feature) => feature.name === "olostep")}
                olostepInstalling={nanobotFeatureAction === "enable:olostep"}
                capabilityError={nanobotFeaturesError}
              />
            ) : activeCapabilitiesTab === "image" ? (
              <ImageGenerationSettings
                token={token}
                settings={settings}
                form={imageGenerationForm}
                dirty={imageGenerationDirty}
                saving={imageGenerationSaving}
                onChangeForm={setImageGenerationForm}
                onSave={saveImageGenerationSettings}
                onOpenProviders={() => {
                  setExplicitModelsTab("providers");
                  selectSection("providers");
                }}
                showBrandLogos={localPrefs.brandLogos}
                onRestart={restartViaSettingsSurface}
                isRestarting={isRestarting || hostEngineApplying}
                requiresRestartPending={pendingRestartSections.image}
              />
            ) : (
              <TranscriptionSettings
                settings={settings}
                form={transcriptionForm}
                dirty={transcriptionDirty}
                saving={transcriptionSaving}
                onChangeForm={setTranscriptionForm}
                onSave={saveTranscriptionSettings}
                onOpenProviders={() => {
                  setExplicitModelsTab("providers");
                  selectSection("providers");
                }}
                showBrandLogos={localPrefs.brandLogos}
                onRestart={restartViaSettingsSurface}
                isRestarting={isRestarting || hostEngineApplying}
                requiresRestartPending={pendingRestartSections.browser}
              />
            )}
          </div>
        );
      case "channels":
        return (
          <ChannelsSettings
            token={token}
            nanobotFeatures={nanobotFeatures}
            loading={nanobotFeaturesLoading}
            query={channelsQuery}
            actionKey={nanobotFeatureAction}
            chatAppsDocsUrl={settings.docs?.chat_apps_url}
            showBrandLogos={localPrefs.brandLogos}
            error={nanobotFeaturesError}
            requiresRestartPending={pendingRestartSections.runtime}
            onQueryChange={setChannelsQuery}
            onAction={handleKohakuFeatureAction}
            onFeaturesUpdate={setKohakuFeatures}
            onDismissStatus={() => {
              setKohakuFeaturesError(null);
            }}
            onRestart={restartViaSettingsSurface}
            isRestarting={isRestarting || hostEngineApplying}
          />
        );
      case "apps":
        return (
          <AppsCatalogSettings
            cliApps={cliApps}
            mcpPresets={mcpPresets}
            cliAppsLoading={cliAppsLoading}
            mcpPresetsLoading={mcpPresetsLoading}
            query={appsQuery}
            filter={appsKindFilter}
            cliActionKey={cliAppsAction}
            mcpActionKey={mcpPresetAction}
            mcpOAuthFlow={mcpOAuthFlow}
            mcpOAuthPopupBlocked={mcpOAuthPopupBlocked}
            mcpOAuthCallbackUrl={mcpOAuthCallbackUrl}
            mcpOAuthCompleting={mcpOAuthCompleting}
            mcpOAuthCallbackError={mcpOAuthCallbackError}
            cliMessage={cliAppsMessage}
            cliError={cliAppsError}
            cliFocusName={cliAppsFocusName}
            mcpMessage={mcpMessage}
            mcpError={mcpError}
            mcpFieldValues={mcpFieldValues}
            customMcpForm={customMcpForm}
            mcpConfigImport={mcpConfigImport}
            showBrandLogos={localPrefs.brandLogos}
            requiresRestartPending={pendingRestartSections.runtime}
            onQueryChange={setAppsQuery}
            onFilterChange={setAppsKindFilter}
            onCliAction={handleCliAppAction}
            onMcpAction={handleMcpPresetAction}
            onMcpOAuthConnect={handleMcpOAuthConnect}
            onMcpOAuthCancel={() => void handleMcpOAuthCancel()}
            onMcpOAuthOpen={handleMcpOAuthOpen}
            onMcpOAuthCallbackUrlChange={(value) => {
              setMcpOAuthCallbackUrl(value);
              setMcpOAuthCallbackError(null);
            }}
            onMcpOAuthComplete={() => void handleMcpOAuthComplete()}
            onDismissStatus={() => {
              setCliAppsMessage(null);
              setCliAppsError(null);
              setMcpMessage(null);
              setMcpError(null);
            }}
            onBackToChat={onBackToChat}
            onMcpFieldChange={(presetName, fieldName, value) => {
              setMcpFieldValues((prev) => ({
                ...prev,
                [presetName]: {
                  ...(prev[presetName] ?? {}),
                  [fieldName]: value,
                },
              }));
            }}
            onCustomMcpFormChange={setCustomMcpForm}
            onMcpConfigImportChange={setMcpConfigImport}
            onSaveCustomMcp={handleSaveCustomMcp}
            onImportMcpConfig={handleImportMcpConfig}
            onMcpToolsChange={handleMcpToolsChange}
            onRestart={restartViaSettingsSurface}
            isRestarting={isRestarting || hostEngineApplying}
          />
        );
      case "automations":
        return (
          <AutomationsSettings
            payload={automations}
            loading={automationsLoading}
            query={automationsQuery}
            filter={automationsFilter}
            sort={automationsSort}
            actionKey={automationAction}
            error={automationsError}
            onQueryChange={setAutomationsQuery}
            onFilterChange={setAutomationsFilter}
            onSortChange={setAutomationsSort}
            onAction={handleAutomationAction}
            onRequestEdit={setAutomationPendingEdit}
            onRequestDelete={setAutomationPendingDelete}
            onBackToChat={onBackToChat}
          />
        );
      case "skills":
        return (
          <SkillsCatalogSettings
            skills={skills}
            catalogComplete={skillsCatalogComplete}
            catalogNotice={skillsCatalogNotice}
            loading={skillsCatalogLoading}
            error={skillsCatalogError}
            onRetry={onRetrySkillsCatalog}
          />
        );
      case "folders":
        return (
          <div className="space-y-8">
            <FoldersProjectsManager
              workspaces={workspaces}
              onRefreshWorkspaces={onRefreshWorkspaces}
              onPickFolder={onPickWorkspaceFolder}
            />
            <AdvancedSettings
              form={networkSafetyForm}
              dirty={networkSafetyDirty}
              saving={networkSafetySaving}
              managedAccess={workspaces?.managed_access === true}
              isNativeHostSurface={(settings.surface ?? settings.runtime_surface) === "native"}
              onChangeForm={setNetworkSafetyForm}
              onSave={saveNetworkSafetySettings}
              onRestart={restartViaSettingsSurface}
              isRestarting={isRestarting || hostEngineApplying}
              requiresRestartPending={pendingRestartSections.runtime}
            />
          </div>
        );
      case "about":
        return (
          <AboutSettings
            settings={settings}
            form={form}
            requiresRestartPending={pendingRestartSections.runtime || hasPendingRestart}
            onRestart={restartViaSettingsSurface}
            isRestarting={isRestarting || hostEngineApplying}
            showBrandLogos={localPrefs.brandLogos}
            onSelectSection={selectSection}
            developerOpen={developerOpen}
            onToggleDeveloper={() => setDeveloperOpen((open) => !open)}
            developerProps={{
              settings,
              apiService,
              apiServiceLoading,
              apiServiceAction,
              apiServiceError,
              langfuseFeature: featureCatalog.find((feature) => feature.name === "langfuse"),
              capabilitiesLoading: nanobotFeaturesLoading,
              capabilityAction: nanobotFeatureAction,
              capabilityError: nanobotFeaturesError,
              onApiServiceAction: handleApiServiceAction,
              onInstallCapability: (name) => void installCapabilities([name]),
            }}
          />
        );
      case "remote_access":
        return (
          <RemoteAccessSettings
            token={token}
            mutate={client}
            localSetupAvailable={!isMobileRuntimeActive()}
          />
        );
      default:
        return null;
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden bg-settings-canvas lg:flex-row">
      {showSidebar ? (
        <SettingsSidebar
          activeSection={activeSection}
          onSelectSection={selectSection}
          onBackToChat={onBackToChat}
          onLogout={onLogout}
          hostChromeInset={hostChromeInset}
        />
      ) : null}

      <ProviderOAuthLoginDialog
        flow={providerOAuthFlow}
        providerLabel={
          providerOAuthFlow
            ? settings?.providers.find((provider) => provider.name === providerOAuthFlow.provider)
              ?.label ?? providerOAuthFlow.provider
            : ""
        }
        authorizationResponse={providerOAuthResponse}
        completing={providerOAuthCompleting}
        error={providerOAuthDialogError}
        remoteBrowserAccess={remoteBrowserAccess}
        onAuthorizationResponseChange={(value) => {
          setProviderOAuthResponse(value);
          setProviderOAuthDialogError(null);
        }}
        onOpenAuthorization={() => {
          if (!providerOAuthFlow) return;
          const opened = window.open(
            providerOAuthFlow.authorization_url,
            "_blank",
            "noopener,noreferrer",
          );
          if (opened) opened.opener = null;
        }}
        onComplete={() => void completeProviderOAuthResponse()}
        onClose={closeProviderOAuthFlow}
      />

      <KohakuFeatureInstallDialog
        feature={nanobotFeatureConfirm}
        installing={nanobotFeatureAction === `enable:${nanobotFeatureConfirm?.name ?? ""}`}
        onOpenChange={(open) => {
          if (!open) setKohakuFeatureConfirm(null);
        }}
        onConfirm={(feature) => handleKohakuFeatureAction("enable", feature.name, true)}
      />

      <AutomationDeleteDialog
        job={automationPendingDelete}
        deleting={automationAction === `delete:${automationPendingDelete?.id ?? ""}`}
        onOpenChange={(open) => {
          if (!open) setAutomationPendingDelete(null);
        }}
        onConfirm={(job) => handleAutomationAction("delete", job)}
      />

      <AutomationEditDialog
        job={automationPendingEdit}
        modelPresets={automations?.model_presets}
        saving={automationAction === `update:${automationPendingEdit?.id ?? ""}`}
        onOpenChange={(open) => {
          if (!open) setAutomationPendingEdit(null);
        }}
        onSave={handleAutomationEdit}
      />

      <div
        ref={scrollContainerRef}
        className="min-w-0 flex-1 overflow-y-auto bg-settings-canvas [scrollbar-gutter:stable]"
      >
        <div
          key={canonicalSection}
          data-testid="settings-section-transition"
          data-settings-section={canonicalSection}
          className={cn(
            "mx-auto w-full animate-in fade-in-0 px-4 py-6 duration-150 ease-out",
            "motion-reduce:animate-none sm:px-8 sm:py-8 lg:py-12",
            canonicalSection === "channels" ? "max-w-[1240px] xl:px-10" : "max-w-[920px]",
            canonicalSection === "channels" && "flex min-h-full flex-col xl:h-full xl:min-h-0",
            hostChromeInset && "pt-[4.25rem] sm:pt-[4.25rem] lg:pt-[4.75rem]",
          )}
        >
          {!showSidebar ? (
            <div className="mb-7">
              <button
                type="button"
                onClick={onBackToChat}
                className="touch-target mb-4 inline-flex items-center gap-1.5 rounded-full px-2.5 py-1.5 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground lg:hidden"
              >
                <ChevronLeft className="h-3.5 w-3.5" aria-hidden />
                {t("settings.backToChat")}
              </button>
              <h1 className="text-[24px] font-normal leading-tight tracking-normal text-foreground sm:text-[28px]">
                {t(`settings.nav.${activeSection}`, {
                  defaultValue: standaloneSectionTitle(activeSection),
                })}
              </h1>
            </div>
          ) : null}

          {loading ? (
            <div className="flex h-48 items-center justify-center rounded-panel bg-settings-surface text-sm text-muted-foreground">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              {t("settings.status.loading")}
            </div>
          ) : error && !settings ? (
            <SettingsGroup>
              <SettingsRow title={t("settings.status.loadError")}>
                <span className="max-w-[520px] text-sm text-muted-foreground">{error}</span>
              </SettingsRow>
            </SettingsGroup>
          ) : settings ? (
            <div
              className={cn(
                "space-y-5",
                canonicalSection === "channels" &&
                  "flex min-h-0 flex-1 flex-col xl:overflow-hidden",
              )}
            >
              {error ? (
                <div className="rounded-floating border border-destructive/20 bg-destructive/5 px-4 py-3 text-[13px] text-destructive">
                  {error}
                </div>
              ) : null}
              {renderSection()}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
