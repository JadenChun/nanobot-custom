import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import {
  Check,
  ChevronDown,
  GripVertical,
  ListOrdered,
  Loader2,
  Trash2,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  ProviderPickerIcon,
  formatContextWindow,
  normalizeContextWindowTokens,
  settingsProviderConfigured,
} from "@/components/settings/shared/ModelControls";
import {
  SettingsGroup,
  SettingsRow,
  SettingsSectionTitle,
  SettingsStatusMessage,
  StatusPill,
} from "@/components/settings/shared/SettingsControls";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import type { SettingsPayload } from "@/lib/types";

export interface AgentSettingsDraft {
  model: string;
  provider: string;
  modelPreset: string;
  maxTokens: number;
  contextWindowTokens: number;
  temperature: number;
  reasoningEffort: string;
  timezone: string;
  toolHintMaxLength: number;
}

function modelPresetValue(payload: SettingsPayload): string {
  return (
    payload.model_call_order?.[0] ??
    payload.model_presets.find((preset) => !preset.is_default)?.name ??
    ""
  );
}

export const DEFAULT_AGENT_SETTINGS_DRAFT: AgentSettingsDraft = {
  model: "",
  provider: "",
  modelPreset: "",
  maxTokens: 8192,
  contextWindowTokens: 200_000,
  temperature: 0.1,
  reasoningEffort: "",
  timezone: "UTC",
  toolHintMaxLength: 40,
};

export function agentDraftFromPayload(
  payload: SettingsPayload,
  preferredPresetName?: string,
): AgentSettingsDraft {
  const activePresetName = preferredPresetName ?? modelPresetValue(payload);
  const activePreset =
    payload.model_presets.find(
      (preset) => !preset.is_default && preset.name === activePresetName,
    ) ?? null;
  return {
    model: activePreset?.model ?? payload.agent.model,
    provider: activePreset?.provider ?? payload.agent.provider ?? payload.agent.resolved_provider ?? "",
    modelPreset: activePresetName,
    maxTokens: activePreset?.max_tokens ?? payload.agent.max_tokens,
    contextWindowTokens: normalizeContextWindowTokens(
      activePreset?.context_window_tokens ?? payload.agent.context_window_tokens,
    ),
    temperature: activePreset?.temperature ?? payload.agent.temperature,
    reasoningEffort: activePreset?.reasoning_effort ?? "",
    timezone: payload.agent.timezone,
    toolHintMaxLength: payload.agent.tool_hint_max_length,
  };
}

export function ModelPresetDeleteDialog({
  preset,
  deleting,
  onOpenChange,
  onConfirm,
}: {
  preset: SettingsPayload["model_presets"][number] | null;
  deleting: boolean;
  onOpenChange: (open: boolean) => void;
  onConfirm: () => void;
}) {
  const { t } = useTranslation();
  const tx = (key: string, fallback: string, values?: Record<string, unknown>) =>
    t(key, { defaultValue: fallback, ...(values ?? {}) });
  return (
    <Dialog open={preset !== null} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-[440px]">
        <DialogHeader className="text-left">
          <DialogTitle>
            {tx("settings.models.deletePresetTitle", "Delete model preset?")}
          </DialogTitle>
          <DialogDescription className="leading-5">
            {tx(
              "settings.models.deletePresetHelp",
              "This removes the preset “{{name}}”. Provider credentials are not affected.",
              { name: preset?.name ?? "" },
            )}
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button
            type="button"
            variant="ghost"
            disabled={deleting}
            onClick={() => onOpenChange(false)}
          >
            {tx("settings.actions.cancel", "Cancel")}
          </Button>
          <Button
            type="button"
            variant="destructive"
            disabled={deleting}
            onClick={onConfirm}
          >
            {deleting ? (
              <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden />
            ) : null}
            {deleting
              ? tx("settings.actions.deleting", "Deleting...")
              : tx("settings.actions.delete", "Delete")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export function ModelsSettings({
  form,
  setForm,
  editingPresetName,
  presetNameError,
  settings,
  dirty,
  callOrder,
  saving,
  orderSaving,
  migrationSaving,
  showBrandLogos,
  providerSaving,
  onChangeCallOrder,
  onProviderOAuthLogin,
  onSave,
  onMigrate,
  onClearPresetNameError,
  onSelectConfiguration,
  onDeleteConfiguration,
}: {
  token?: string;
  form: AgentSettingsDraft;
  setForm: Dispatch<SetStateAction<AgentSettingsDraft>>;
  editingPresetName: string;
  presetNameError: string | null;
  settings: SettingsPayload;
  dirty: boolean;
  creating?: boolean;
  creatingSaving?: boolean;
  callOrder: string[];
  saving: boolean;
  orderSaving: boolean;
  migrationSaving: boolean;
  showBrandLogos: boolean;
  providerSaving: string | null;
  onChangeCallOrder: (order: string[]) => void;
  onProviderOAuthLogin: (provider: string) => void;
  onSave: () => void;
  onMigrate: () => void;
  onBeginCreate?: () => void;
  onCancelCreate?: () => void;
  onClearPresetNameError: () => void;
  onSelectConfiguration: (name: string) => void;
  onDeleteConfiguration: (preset: SettingsPayload["model_presets"][number]) => void;
}) {
  const { t } = useTranslation();
  const tx = (key: string, fallback: string, values?: Record<string, unknown>) =>
    t(key, { defaultValue: fallback, ...(values ?? {}) });
  const [editorOpen, setEditorOpen] = useState(false);
  const presetNameInputRef = useRef<HTMLInputElement>(null);
  const [editorRowKey, setEditorRowKey] = useState<string | null>(null);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [draggedCallOrderIndex, setDraggedCallOrderIndex] = useState<number | null>(null);
  const [dragOverCallOrderIndex, setDragOverCallOrderIndex] = useState<number | null>(null);

  useEffect(() => {
    if (presetNameError) {
      setAdvancedOpen(true);
      requestAnimationFrame(() => presetNameInputRef.current?.focus());
    }
  }, [presetNameError]);

  const namedPresets = settings.model_presets.filter((preset) => !preset.is_default);
  const namedPresetsByName = new Map(namedPresets.map((preset) => [preset.name, preset]));
  const unorderedPresets = namedPresets.filter((preset) => !callOrder.includes(preset.name));
  const callOrderOccurrences = new Map<string, number>();
  const presetRows = [
    ...callOrder.map((name, orderIndex) => {
      const occurrence = callOrderOccurrences.get(name) ?? 0;
      callOrderOccurrences.set(name, occurrence + 1);
      return {
        key: `preset:${name}:${occurrence}`,
        name,
        orderIndex,
        preset: namedPresetsByName.get(name),
      };
    }),
    ...unorderedPresets.map((preset) => ({
      key: `preset:${preset.name}:0`,
      name: preset.name,
      orderIndex: -1,
      preset,
    })),
  ];
  const selectedPreset = namedPresetsByName.get(editingPresetName) ?? null;
  const activeEditorRowKey =
    editorRowKey ??
    presetRows.find((row) => row.name === selectedPreset?.name)?.key ??
    null;

  useEffect(() => {
    setAdvancedOpen(false);
  }, [editorOpen, selectedPreset?.name]);

  const selectedProvider = settings.providers.find((provider) => provider.name === form.provider);
  const selectedProviderNeedsSignIn =
    selectedProvider?.auth_type === "oauth" && !selectedProvider.configured;
  const selectedProviderSigningIn = providerSaving === selectedProvider?.name;
  const selectedProviderConfigured = settingsProviderConfigured(
    settings,
    form.provider,
    selectedPreset?.resolved_provider,
  );
  const modelFieldsMissing =
    !form.model.trim() ||
    !form.provider.trim() ||
    !form.modelPreset.trim() ||
    form.maxTokens <= 0 ||
    form.temperature < 0 ||
    form.temperature > 2;
  const selectedPresetReferenced = Boolean(
    selectedPreset && callOrder.includes(selectedPreset.name),
  );
  const callOrderBusy = orderSaving || saving;

  const formatEffort = (effort: string) =>
    t(`thread.composer.reasoningEfforts.${effort}`, {
      defaultValue: reasoningEffortLabel(effort),
    });

  const selectPreset = (
    preset: SettingsPayload["model_presets"][number],
    rowKey: string,
  ) => {
    const toggleCurrentPreset =
      selectedPreset?.name === preset.name && activeEditorRowKey === rowKey;
    onSelectConfiguration(preset.name);
    if (toggleCurrentPreset) {
      setEditorOpen((open) => !open);
      return;
    }
    setForm((prev) => ({
      ...prev,
      modelPreset: preset.name,
      model: preset.model,
      provider: preset.provider,
      maxTokens: preset.max_tokens,
      contextWindowTokens: normalizeContextWindowTokens(preset.context_window_tokens),
      temperature: preset.temperature,
      reasoningEffort: preset.reasoning_effort ?? "",
    }));
    setEditorRowKey(rowKey);
    setEditorOpen(true);
  };

  const moveCallOrderItem = (index: number, offset: -1 | 1) => {
    if (callOrderBusy) return;
    const nextIndex = index + offset;
    if (nextIndex < 0 || nextIndex >= callOrder.length) return;
    const next = [...callOrder];
    [next[index], next[nextIndex]] = [next[nextIndex], next[index]];
    onChangeCallOrder(next);
  };

  const removeCallOrderItem = (index: number) => {
    if (callOrderBusy || callOrder.length <= 1) return;
    onChangeCallOrder(callOrder.filter((_, itemIndex) => itemIndex !== index));
  };

  const dropCallOrderItem = (targetIndex: number) => {
    if (
      callOrderBusy ||
      draggedCallOrderIndex === null ||
      draggedCallOrderIndex === targetIndex
    ) {
      setDraggedCallOrderIndex(null);
      setDragOverCallOrderIndex(null);
      return;
    }
    const next = [...callOrder];
    const moved = next.splice(draggedCallOrderIndex, 1)[0];
    if (!moved) {
      setDraggedCallOrderIndex(null);
      setDragOverCallOrderIndex(null);
      return;
    }
    next.splice(targetIndex, 0, moved);
    setDraggedCallOrderIndex(null);
    setDragOverCallOrderIndex(null);
    onChangeCallOrder(next);
  };

  const renderPresetEditor = (orderIndex = -1) => {
    const supportedEfforts = (selectedPreset?.reasoning_effort_values ?? []).filter(Boolean);
    const dropdownEfforts = Array.from(
      new Set([
        ...supportedEfforts,
        ...(form.reasoningEffort ? [form.reasoningEffort] : []),
      ]),
    );
    const hasReasoningEffortOptions = dropdownEfforts.length > 0;

    return (
      <div
        id="model-preset-editor"
        data-testid="model-preset-editor"
        className="mx-3 mb-3 divide-y divide-border/45 overflow-hidden rounded-floating border border-border/45 bg-background/80 shadow-sm motion-reduce:animate-none animate-in fade-in-0 slide-in-from-top-1 duration-200 sm:mx-5 lg:mx-auto lg:w-[calc(100%-2.5rem)] lg:max-w-6xl"
      >
        <SettingsRow
          title={tx("settings.models.defaultReasoningEffort", "Default reasoning effort")}
          description={
            hasReasoningEffortOptions
              ? tx(
                  "settings.models.defaultReasoningEffortHelp",
                  "Applied by default when starting a chat with this model.",
                )
              : tx(
                  "settings.models.reasoningEffortManagedByModel",
                  "Reasoning effort is managed automatically by this model.",
                )
          }
        >
          <ReasoningEffortDropdown
            value={form.reasoningEffort}
            options={dropdownEfforts}
            disabled={!hasReasoningEffortOptions}
            defaultLabel={tx("settings.values.default", "Default")}
            managedLabel={tx("settings.models.managedByModel", "Managed by model")}
            ariaLabel={tx("settings.models.defaultReasoningEffort", "Default reasoning effort")}
            formatLabel={formatEffort}
            onChange={(reasoningEffort) =>
              setForm((prev) => ({ ...prev, reasoningEffort }))
            }
          />
        </SettingsRow>
        {selectedProviderNeedsSignIn ? (
          <SettingsRow
            title={tx("settings.oauth.signInRequired", "Sign in required")}
            description={tx(
              "settings.oauth.signInBeforeSaving",
              "Sign in before saving this provider in the preset.",
            )}
          >
            <Button
              size="sm"
              variant="outline"
              onClick={() => selectedProvider && onProviderOAuthLogin(selectedProvider.name)}
              disabled={!selectedProvider?.oauth_login_supported || selectedProviderSigningIn}
              className="rounded-full"
            >
              {selectedProviderSigningIn ? (
                <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden />
              ) : null}
              {selectedProviderSigningIn
                ? tx("settings.oauth.signingIn", "Signing in...")
                : tx("settings.oauth.signIn", "Sign in")}
            </Button>
          </SettingsRow>
        ) : null}
        <button
          type="button"
          aria-expanded={advancedOpen}
          onClick={() => setAdvancedOpen((value) => !value)}
          className="flex min-h-[56px] w-full items-center justify-between gap-4 px-4 py-3 text-left transition-colors hover:bg-muted/30 sm:px-5"
        >
          <span>
            <span className="block text-[13.5px] font-medium text-foreground">
              {tx("settings.models.advancedOptions", "Advanced options")}
            </span>
            <span className="mt-0.5 block text-[12px] text-muted-foreground">
              {tx(
                "settings.models.advancedSummaryCompact",
                "Max {{max}} tokens · Temp {{temperature}}",
                {
                  max: formatContextWindow(form.maxTokens),
                  temperature: form.temperature,
                },
              )}
            </span>
          </span>
          <ChevronDown
            className={cn(
              "h-4 w-4 shrink-0 text-muted-foreground transition-transform",
              advancedOpen && "rotate-180",
            )}
            aria-hidden
          />
        </button>
        {advancedOpen ? (
          <div className="bg-muted/12 px-4 py-4 sm:px-5">
            <ModelAdvancedFields
              presetName={form.modelPreset}
              presetNameError={presetNameError}
              presetNameInputRef={presetNameInputRef}
              maxTokens={form.maxTokens}
              temperature={form.temperature}
              onPresetNameChange={(value) => {
                onClearPresetNameError();
                setForm((prev) => ({ ...prev, modelPreset: value }));
              }}
              onChange={(value) => setForm((prev) => ({ ...prev, ...value }))}
            />
          </div>
        ) : null}
        <div className="flex min-h-[56px] flex-col gap-3 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-5">
          {selectedPreset ? (
            <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
              <Button
                size="sm"
                variant="ghost"
                className="rounded-full text-muted-foreground"
                disabled={callOrderBusy || (orderIndex >= 0 && callOrder.length <= 1)}
                onClick={() => {
                  if (orderIndex >= 0) {
                    removeCallOrderItem(orderIndex);
                  } else {
                    onChangeCallOrder([...callOrder, selectedPreset.name]);
                  }
                }}
              >
                {orderIndex >= 0
                  ? tx("settings.models.removeFromOrder", "Disable preset")
                  : tx("settings.models.addToOrder", "Enable preset")}
              </Button>
              <Button
                size="sm"
                variant="ghost"
                className="rounded-full text-muted-foreground hover:text-destructive"
                disabled={selectedPresetReferenced || saving || orderSaving}
                aria-describedby={
                  selectedPresetReferenced ? "model-preset-delete-hint" : undefined
                }
                onClick={() => onDeleteConfiguration(selectedPreset)}
              >
                <Trash2 className="mr-1.5 h-3.5 w-3.5" aria-hidden />
                {tx("settings.actions.delete", "Delete")}
              </Button>
              {selectedPresetReferenced ? (
                <span
                  id="model-preset-delete-hint"
                  className="text-[11px] leading-4 text-muted-foreground"
                >
                  {tx(
                    "settings.models.removeBeforeDelete",
                    "Remove this preset from the call order before deleting it.",
                  )}
                </span>
              ) : null}
            </div>
          ) : null}
          <div className="flex items-center justify-end gap-3">
            <Button
              size="sm"
              variant="outline"
              className="rounded-full"
              disabled={
                !dirty ||
                !selectedProviderConfigured ||
                modelFieldsMissing ||
                saving ||
                orderSaving
              }
              onClick={onSave}
            >
              {saving
                ? tx("settings.actions.saving", "Saving...")
                : tx("settings.actions.savePreset", "Save")}
            </Button>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="space-y-7">
      <section className="space-y-3">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <SettingsSectionTitle>
              {tx("settings.models.presets", "Model presets")}
            </SettingsSectionTitle>
            <p className="px-1 text-xs text-muted-foreground">
              {tx(
                "settings.models.presetsDescription",
                "Drag to set fallback order. Expand a model to configure its default reasoning effort.",
              )}
            </p>
          </div>
          {orderSaving ? (
            <SettingsStatusMessage>
              <span className="inline-flex items-center gap-1.5 text-xs">
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
                {tx("settings.actions.saving", "Saving...")}
              </span>
            </SettingsStatusMessage>
          ) : null}
        </div>
        <SettingsGroup>
          {!settings.model_call_order_editable &&
          settings.model_configuration_migratable !== false ? (
            <div className="flex flex-col gap-4 px-4 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-5">
              <div className="flex min-w-0 items-start gap-3">
                <span className="grid h-9 w-9 shrink-0 place-items-center rounded-control bg-muted text-muted-foreground">
                  <ListOrdered className="h-4 w-4" aria-hidden />
                </span>
                <div className="min-w-0">
                  <p className="text-[14px] font-medium text-foreground">
                    {tx("settings.models.convertTitle", "Convert the current model setup")}
                  </p>
                  <p className="mt-0.5 max-w-[34rem] text-[12px] leading-5 text-muted-foreground">
                    {tx(
                      "settings.models.convertHelp",
                      "Turn the existing primary and fallback models into presets so their order can be managed here.",
                    )}
                  </p>
                </div>
              </div>
              <Button
                size="sm"
                variant="outline"
                className="shrink-0 rounded-full"
                disabled={migrationSaving}
                onClick={onMigrate}
              >
                {migrationSaving ? (
                  <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden />
                ) : null}
                {migrationSaving
                  ? tx("settings.models.converting", "Converting...")
                  : tx("settings.models.convertAction", "Convert to presets")}
              </Button>
            </div>
          ) : presetRows.length === 0 ? (
            <div className="px-4 py-6 text-center sm:px-5">
              <p className="text-[13.5px] font-medium text-foreground">
                {tx("settings.models.noPresetsTitle", "No models enabled yet")}
              </p>
              <p className="mt-1 text-[12px] text-muted-foreground">
                {tx(
                  "settings.models.noPresetsHelp",
                  "Turn on models in Available models below to add them here.",
                )}
              </p>
            </div>
          ) : (
            <div role="list" className="divide-y divide-border/45">
              {presetRows.map(({ key, name, orderIndex, preset }) => {
                const ordered = orderIndex >= 0;
                const provider = preset
                  ? modelPresetProviderKey(preset, settings)
                  : settings.agent.resolved_provider ?? settings.agent.provider;
                const presetConfigured = preset
                  ? settingsProviderConfigured(
                      settings,
                      preset.provider,
                      preset.resolved_provider,
                    )
                  : true;
                const isDropTarget =
                  ordered &&
                  dragOverCallOrderIndex === orderIndex &&
                  draggedCallOrderIndex !== orderIndex;
                const dropAfterTarget =
                  isDropTarget &&
                  draggedCallOrderIndex !== null &&
                  draggedCallOrderIndex < orderIndex;
                const isSelected =
                  editorOpen &&
                  activeEditorRowKey === key &&
                  selectedPreset?.name === name;
                const presetEffort = preset?.reasoning_effort?.trim() || "";
                const presetRow = (
                  <div
                    tabIndex={ordered ? 0 : -1}
                    draggable={ordered && !callOrderBusy}
                    aria-label={
                      ordered
                        ? `${name}. ${tx(
                            "settings.models.dragToReorder",
                            "Drag to reorder",
                          )}`
                        : name
                    }
                    data-testid={`model-call-order-row-${name}`}
                    onDragStart={(event) => {
                      if (!ordered || callOrderBusy) {
                        event.preventDefault();
                        return;
                      }
                      event.dataTransfer.effectAllowed = "move";
                      event.dataTransfer.setData("text/plain", name);
                      setDraggedCallOrderIndex(orderIndex);
                      setDragOverCallOrderIndex(orderIndex);
                    }}
                    onDragEnd={() => {
                      setDraggedCallOrderIndex(null);
                      setDragOverCallOrderIndex(null);
                    }}
                    onDragEnter={(event) => {
                      if (ordered && draggedCallOrderIndex !== null) {
                        event.preventDefault();
                        setDragOverCallOrderIndex(orderIndex);
                      }
                    }}
                    onDragOver={(event) => {
                      if (!ordered || draggedCallOrderIndex === null) return;
                      event.preventDefault();
                      event.dataTransfer.dropEffect = "move";
                    }}
                    onDrop={(event) => {
                      if (!ordered) return;
                      event.preventDefault();
                      dropCallOrderItem(orderIndex);
                    }}
                    onKeyDown={(event) => {
                      if (event.currentTarget !== event.target) return;
                      if (ordered && event.key === "ArrowUp") {
                        event.preventDefault();
                        moveCallOrderItem(orderIndex, -1);
                      } else if (ordered && event.key === "ArrowDown") {
                        event.preventDefault();
                        moveCallOrderItem(orderIndex, 1);
                      } else if ((event.key === "Enter" || event.key === " ") && preset) {
                        event.preventDefault();
                        selectPreset(preset, key);
                      }
                    }}
                    className={cn(
                      "group relative flex min-h-[72px] select-none items-center gap-3 px-4 py-3 outline-none transition-[background-color,opacity] duration-150 sm:px-5",
                      ordered &&
                        (callOrderBusy
                          ? "cursor-wait"
                          : "cursor-grab active:cursor-grabbing"),
                      "hover:bg-muted/25",
                      isDropTarget &&
                        !dropAfterTarget &&
                        "before:absolute before:inset-x-4 before:top-0 before:z-10 before:h-0.5 before:rounded-full before:bg-foreground sm:before:inset-x-5",
                      isDropTarget &&
                        dropAfterTarget &&
                        "after:absolute after:inset-x-4 after:bottom-0 after:z-10 after:h-0.5 after:rounded-full after:bg-foreground sm:after:inset-x-5",
                      ordered && draggedCallOrderIndex === orderIndex && "opacity-35",
                      isSelected && "bg-muted/45 hover:bg-muted/45",
                      "focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
                    )}
                  >
                    {ordered ? (
                      <GripVertical
                        className="pointer-events-none h-4 w-4 shrink-0 text-muted-foreground/40 transition-colors group-hover:text-muted-foreground"
                        aria-hidden
                      />
                    ) : (
                      <span className="h-4 w-4 shrink-0" aria-hidden />
                    )}
                    <button
                      type="button"
                      aria-pressed={selectedPreset?.name === name}
                      aria-expanded={isSelected}
                      aria-controls={isSelected ? "model-preset-editor" : undefined}
                      disabled={!preset}
                      onClick={() => preset && selectPreset(preset, key)}
                      className="flex min-w-0 flex-1 items-center gap-3 rounded-control text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      {ordered ? (
                        <span className="grid h-7 w-7 shrink-0 place-items-center rounded-full bg-muted font-mono text-[11px] font-semibold tabular-nums text-muted-foreground">
                          {orderIndex + 1}
                        </span>
                      ) : (
                        <span className="h-7 w-7 shrink-0" aria-hidden />
                      )}
                      <ProviderPickerIcon
                        provider={provider}
                        showBrandLogos={showBrandLogos}
                        unconfigured={!presetConfigured}
                      />
                      <span className="min-w-0 flex-1">
                        <span className="flex min-w-0 flex-wrap items-center gap-2">
                          <span className="truncate text-[14px] font-medium text-foreground">
                            {name}
                          </span>
                          {orderIndex === 0 ? (
                            <StatusPill tone="success">
                              {tx("settings.models.primary", "Primary")}
                            </StatusPill>
                          ) : !ordered ? (
                            <StatusPill tone="neutral">
                              {tx("settings.models.disabled", "Disabled")}
                            </StatusPill>
                          ) : null}
                          {presetEffort ? (
                            <StatusPill tone="neutral">
                              {formatEffort(presetEffort)}
                            </StatusPill>
                          ) : null}
                          {!presetConfigured ? (
                            <span className="text-[11px] font-medium text-amber-700 dark:text-amber-300">
                              {tx(
                                "settings.models.providerSetupRequired",
                                "Provider setup required",
                              )}
                            </span>
                          ) : null}
                        </span>
                        <span className="mt-0.5 block truncate text-[12px] text-muted-foreground">
                          {preset?.model ?? name}
                        </span>
                      </span>
                      <ChevronDown
                        className={cn(
                          "h-4 w-4 shrink-0 text-muted-foreground transition-transform",
                          isSelected && "rotate-180",
                        )}
                        aria-hidden
                      />
                    </button>
                  </div>
                );
                return (
                  <div key={key} role="listitem">
                    {presetRow}
                    {isSelected ? renderPresetEditor(orderIndex) : null}
                  </div>
                );
              })}
            </div>
          )}
        </SettingsGroup>
      </section>
    </div>
  );
}

function reasoningEffortLabel(effort: string): string {
  if (effort === "xhigh") return "Extra high";
  return effort.charAt(0).toUpperCase() + effort.slice(1);
}

function ReasoningEffortDropdown({
  value,
  options,
  disabled,
  defaultLabel,
  managedLabel,
  ariaLabel,
  formatLabel,
  onChange,
}: {
  value: string;
  options: string[];
  disabled: boolean;
  defaultLabel: string;
  managedLabel: string;
  ariaLabel: string;
  formatLabel: (effort: string) => string;
  onChange: (value: string) => void;
}) {
  const triggerLabel = disabled
    ? managedLabel
    : value
      ? formatLabel(value)
      : defaultLabel;

  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild disabled={disabled}>
        <Button
          type="button"
          variant="outline"
          disabled={disabled}
          aria-label={ariaLabel}
          data-testid="reasoning-effort-dropdown"
          className={cn(
            "h-8 w-[190px] justify-between rounded-full border-input bg-background px-3 text-[13px] font-normal shadow-none",
            "hover:bg-accent/55 focus-visible:ring-2 focus-visible:ring-ring",
            disabled && "text-muted-foreground",
          )}
        >
          <span className="truncate">{triggerLabel}</span>
          <ChevronDown className="ml-2 h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="max-h-[18rem] w-[200px] overflow-y-auto scrollbar-thin scrollbar-track-transparent"
      >
        {["", ...options].map((option) => {
          const selected = value === option;
          return (
            <DropdownMenuItem
              key={option || "default"}
              onSelect={() => onChange(option)}
              className={cn(
                "flex cursor-default items-center justify-between gap-2 text-[13px]",
                selected && "bg-muted/80 text-foreground focus:bg-muted",
              )}
            >
              <span className="truncate">
                {option ? formatLabel(option) : defaultLabel}
              </span>
              {selected ? <Check className="h-3.5 w-3.5 shrink-0" aria-hidden /> : null}
            </DropdownMenuItem>
          );
        })}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function ModelAdvancedFields({
  presetName,
  presetNameError,
  presetNameInputRef,
  maxTokens,
  temperature,
  onPresetNameChange,
  onChange,
}: {
  presetName: string;
  presetNameError: string | null;
  presetNameInputRef: React.RefObject<HTMLInputElement>;
  maxTokens: number;
  temperature: number;
  onPresetNameChange: (value: string) => void;
  onChange: (
    value: Partial<Pick<AgentSettingsDraft, "maxTokens" | "temperature">>,
  ) => void;
}) {
  const { t } = useTranslation();
  const tx = (key: string, fallback: string) => t(key, { defaultValue: fallback });
  return (
    <div className="space-y-4">
      <label className="block">
        <span className="mb-1.5 block text-[12px] font-medium text-muted-foreground">
          {tx("settings.models.presetName", "Preset name")}
        </span>
        <div
          className={cn(
            "motion-reduce:animate-none",
            presetNameError && "animate-[preset-name-shake_180ms_ease-in-out]",
          )}
        >
          <Input
            ref={presetNameInputRef}
            aria-label={tx("settings.models.presetName", "Preset name")}
            aria-invalid={Boolean(presetNameError)}
            aria-describedby={presetNameError ? "model-preset-name-error" : undefined}
            value={presetName}
            placeholder={tx("settings.models.presetNamePlaceholder", "e.g. Fast writing")}
            onChange={(event) => onPresetNameChange(event.target.value)}
            className={cn(
              "h-9 text-[13px]",
              presetNameError &&
                "border-destructive/70 focus-visible:border-destructive focus-visible:ring-destructive/25",
            )}
          />
          {presetNameError ? (
            <p
              id="model-preset-name-error"
              role="alert"
              className="mt-1.5 px-1 text-[12px] leading-4 text-destructive"
            >
              {presetNameError}
            </p>
          ) : null}
        </div>
      </label>
      <div className="grid gap-4 sm:grid-cols-2">
        <label className="block">
          <span className="mb-1.5 block text-[12px] font-medium text-muted-foreground">
            {tx("settings.models.maxTokens", "Max output tokens")}
          </span>
          <Input
            type="number"
            min={1}
            step={1}
            value={maxTokens}
            onChange={(event) => {
              const value = Number(event.target.value);
              if (Number.isFinite(value)) onChange({ maxTokens: value });
            }}
            className="h-9 text-[13px]"
          />
        </label>
        <label className="block">
          <span className="mb-1.5 block text-[12px] font-medium text-muted-foreground">
            {tx("settings.models.temperature", "Temperature")}
          </span>
          <Input
            type="number"
            min={0}
            max={2}
            step={0.1}
            value={temperature}
            onChange={(event) => {
              const value = Number(event.target.value);
              if (Number.isFinite(value)) onChange({ temperature: value });
            }}
            className="h-9 text-[13px]"
          />
        </label>
      </div>
    </div>
  );
}

function modelPresetProviderKey(
  preset: SettingsPayload["model_presets"][number],
  settings: SettingsPayload,
  options: { draftProvider?: string } = {},
): string {
  const provider = options.draftProvider ?? preset.provider;
  if (provider === "auto") {
    return (
      preset.resolved_provider ||
      settings.agent.resolved_provider ||
      settings.agent.provider ||
      preset.provider
    );
  }
  return provider;
}
