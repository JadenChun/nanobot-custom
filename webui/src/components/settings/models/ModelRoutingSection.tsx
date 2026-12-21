import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, Check, CheckCircle2, ChevronDown, Info, Loader2 } from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  SettingsGroup,
  SettingsRow,
  SettingsSectionTitle,
} from "@/components/settings/shared/SettingsControls";
import { ToggleButton } from "@/components/settings/ToggleButton";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import {
  ApiError,
  updateSuperAgentModelRouting,
  type WebUIMutationTransport,
} from "@/lib/api";
import type {
  AvailableModelPresetPayload,
  ModelLocality,
  RoleModelDefaultPayload,
  RoleModelDefaultUpdatePayload,
  SuperAgentModelRoutingPayload,
} from "@/lib/projects-types";
import { cn } from "@/lib/utils";
import { useOptionalClient } from "@/providers/ClientProvider";

const STANDARD_ROLES = ["planning", "coding", "research", "writing"] as const;

interface RoleDraft {
  preset: string;
  reasoning_effort: string | null;
  description: string;
  touched: boolean;
}

export interface ModelRoutingSectionProps {
  routing: SuperAgentModelRoutingPayload;
  transport?: WebUIMutationTransport | null;
  onSaved?: (updated: SuperAgentModelRoutingPayload) => void;
  className?: string;
}

function formatEffortLabel(
  effort: string,
  t: ReturnType<typeof useTranslation>["t"],
): string {
  const fallback =
    effort === "xhigh"
      ? "Extra high"
      : effort.charAt(0).toUpperCase() + effort.slice(1);
  return t(`thread.composer.reasoningEfforts.${effort}`, { defaultValue: fallback });
}

function formatRoleLabel(
  role: string,
  t: ReturnType<typeof useTranslation>["t"],
): string {
  const defaults: Record<string, string> = {
    planning: "Planning",
    coding: "Coding",
    research: "Research",
    writing: "Writing",
  };
  const fallback = defaults[role] ?? role.charAt(0).toUpperCase() + role.slice(1);
  return t(`settings.modelRouting.roles.${role}`, { defaultValue: fallback });
}

function formatLocalityText(
  locality: ModelLocality,
  t: ReturnType<typeof useTranslation>["t"],
): string {
  switch (locality) {
    case "local":
      return t("settings.modelRouting.locality.local", { defaultValue: "Local" });
    case "cloud":
      return t("settings.modelRouting.locality.cloud", { defaultValue: "Cloud" });
    default:
      return t("settings.modelRouting.locality.unknown", { defaultValue: "Unknown" });
  }
}

function parseRoutingSaveError(
  error: unknown,
  t: ReturnType<typeof useTranslation>["t"],
): string {
  const rawMessage = error instanceof Error ? error.message : "";
  let code = "";
  let detail = "";

  if (error instanceof ApiError && error.details && typeof error.details === "object") {
    const record = error.details as Record<string, unknown>;
    if (typeof record.error === "string") code = record.error;
    if (typeof record.detail === "string") detail = record.detail;
  }

  if ((!code || !detail) && rawMessage.trim().startsWith("{")) {
    try {
      const parsed: unknown = JSON.parse(rawMessage);
      if (parsed && typeof parsed === "object") {
        const record = parsed as Record<string, unknown>;
        if (!code && typeof record.error === "string") code = record.error;
        if (!detail && typeof record.detail === "string") detail = record.detail;
      }
    } catch {
      // Preserve non-JSON error text.
    }
  }

  if (!code && rawMessage) {
    if (rawMessage.includes("invalid_preset")) code = "invalid_preset";
    else if (rawMessage.includes("invalid_reasoning_effort")) code = "invalid_reasoning_effort";
  }

  if (code === "invalid_preset") {
    return detail || t("settings.modelRouting.errors.invalidPreset", {
      defaultValue: "Selected model preset is unknown or no longer available.",
    });
  }
  if (code === "invalid_reasoning_effort") {
    return detail || t("settings.modelRouting.errors.invalidReasoningEffort", {
      defaultValue: "Selected reasoning effort is not supported by this preset.",
    });
  }
  return (
    detail
    || rawMessage
    || t("settings.modelRouting.errors.saveFailed", {
      defaultValue: "Could not save model routing settings.",
    })
  );
}

function buildOrderedRoles(roleDefaults: Record<string, RoleModelDefaultPayload>): string[] {
  const ordered: string[] = [...STANDARD_ROLES];
  for (const role of Object.keys(roleDefaults)) {
    if (!ordered.includes(role)) {
      ordered.push(role);
    }
  }
  return ordered;
}

function buildRoleDrafts(
  routing: SuperAgentModelRoutingPayload,
): Record<string, RoleDraft> {
  const drafts: Record<string, RoleDraft> = {};
  const fallbackPreset = routing.main_assistant || routing.available_presets[0]?.name || "default";
  for (const role of buildOrderedRoles(routing.role_defaults)) {
    const existing = routing.role_defaults[role];
    drafts[role] = {
      preset: existing?.preset ?? fallbackPreset,
      reasoning_effort: existing?.reasoning_effort ?? null,
      description: existing?.description ?? "",
      touched: Boolean(existing),
    };
  }
  return drafts;
}

function LocalityBadge({
  locality,
  testId,
}: {
  locality: ModelLocality;
  testId?: string;
}) {
  const { t } = useTranslation();
  const label = formatLocalityText(locality, t);
  return (
    <span
      data-testid={testId}
      data-locality={locality}
      className={cn(
        "inline-flex shrink-0 items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium",
        locality === "unknown"
          ? "border-border/70 bg-muted/35 text-muted-foreground"
          : "border-border/80 bg-muted/55 text-foreground",
      )}
    >
      {label}
    </span>
  );
}

function RoutingPresetDropdown({
  value,
  presets,
  ariaLabel,
  testId,
  disabled = false,
  onChange,
}: {
  value: string;
  presets: AvailableModelPresetPayload[];
  ariaLabel: string;
  testId?: string;
  disabled?: boolean;
  onChange: (presetName: string) => void;
}) {
  const { t } = useTranslation();
  const selected = presets.find((item) => item.name === value) ?? null;

  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild disabled={disabled || presets.length === 0}>
        <Button
          type="button"
          variant="outline"
          disabled={disabled || presets.length === 0}
          aria-label={ariaLabel}
          data-testid={testId}
          className={cn(
            "min-h-11 w-full justify-between rounded-full border-input bg-background px-3 text-[13px] font-normal shadow-none sm:min-h-8 sm:h-8 sm:w-[200px]",
            "hover:bg-accent/55 focus-visible:ring-2 focus-visible:ring-ring",
          )}
        >
          <span className="truncate">{selected?.name ?? value}</span>
          <ChevronDown className="ml-2 h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="max-h-[18rem] w-[260px] overflow-y-auto scrollbar-thin scrollbar-track-transparent"
      >
        {presets.map((preset) => {
          const isSelected = preset.name === value;
          return (
            <DropdownMenuItem
              key={preset.name}
              onSelect={() => onChange(preset.name)}
              className={cn(
                "flex min-h-11 cursor-default items-center justify-between gap-2 text-[13px] sm:min-h-8",
                isSelected && "bg-muted/80 text-foreground focus:bg-muted",
              )}
            >
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-1.5">
                  <span className="truncate font-medium text-foreground">{preset.name}</span>
                  <span className="shrink-0 text-[10.5px] text-muted-foreground">
                    · {formatLocalityText(preset.locality, t)}
                  </span>
                </span>
                <span className="block truncate text-[11px] text-muted-foreground">
                  {preset.provider} / {preset.model}
                </span>
              </span>
              {isSelected ? <Check className="h-3.5 w-3.5 shrink-0" aria-hidden /> : null}
            </DropdownMenuItem>
          );
        })}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function RoleEffortDropdown({
  value,
  options,
  ariaLabel,
  testId,
  disabled = false,
  onChange,
}: {
  value: string | null;
  options: string[];
  ariaLabel: string;
  testId?: string;
  disabled?: boolean;
  onChange: (effort: string | null) => void;
}) {
  const { t } = useTranslation();
  const hasOptions = options.length > 0;
  const isDisabled = disabled || !hasOptions;
  const triggerLabel = !hasOptions
    ? t("settings.models.managedByModel", { defaultValue: "Managed by model" })
    : value
      ? formatEffortLabel(value, t)
      : t("settings.modelRouting.presetDefaultEffort", { defaultValue: "Preset default" });

  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild disabled={isDisabled}>
        <Button
          type="button"
          variant="outline"
          disabled={isDisabled}
          aria-label={ariaLabel}
          data-testid={testId}
          className={cn(
            "min-h-11 w-full justify-between rounded-full border-input bg-background px-3 text-[13px] font-normal shadow-none sm:min-h-8 sm:h-8 sm:w-[175px]",
            "hover:bg-accent/55 focus-visible:ring-2 focus-visible:ring-ring",
            isDisabled && "text-muted-foreground",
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
        <DropdownMenuItem
          onSelect={() => onChange(null)}
          className={cn(
            "flex min-h-11 cursor-default items-center justify-between gap-2 text-[13px] sm:min-h-8",
            value === null && "bg-muted/80 text-foreground focus:bg-muted",
          )}
        >
          <span className="truncate">
            {t("settings.modelRouting.presetDefaultEffort", { defaultValue: "Preset default" })}
          </span>
          {value === null ? <Check className="h-3.5 w-3.5 shrink-0" aria-hidden /> : null}
        </DropdownMenuItem>
        {options.map((effort) => {
          const isSelected = value === effort;
          return (
            <DropdownMenuItem
              key={effort}
              onSelect={() => onChange(effort)}
              className={cn(
                "flex min-h-11 cursor-default items-center justify-between gap-2 text-[13px] sm:min-h-8",
                isSelected && "bg-muted/80 text-foreground focus:bg-muted",
              )}
            >
              <span className="truncate">{formatEffortLabel(effort, t)}</span>
              {isSelected ? <Check className="h-3.5 w-3.5 shrink-0" aria-hidden /> : null}
            </DropdownMenuItem>
          );
        })}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function ModelRoutingSection({
  routing,
  transport: propTransport,
  onSaved,
  className,
}: ModelRoutingSectionProps) {
  const { t } = useTranslation();
  const clientCtx = useOptionalClient();
  const transport = propTransport ?? clientCtx?.client ?? null;

  const [savedRouting, setSavedRouting] = useState<SuperAgentModelRoutingPayload>(routing);
  const [mainAssistant, setMainAssistant] = useState<string>(routing.main_assistant);
  const [autoApproveSessionLaunch, setAutoApproveSessionLaunch] = useState<boolean>(
    Boolean(routing.auto_approve_session_launch),
  );
  const [roleDrafts, setRoleDrafts] = useState<Record<string, RoleDraft>>(() =>
    buildRoleDrafts(routing),
  );
  const [saving, setSaving] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState(false);

  useEffect(() => {
    setSavedRouting(routing);
    setMainAssistant(routing.main_assistant);
    setAutoApproveSessionLaunch(Boolean(routing.auto_approve_session_launch));
    setRoleDrafts(buildRoleDrafts(routing));
    setErrorMessage(null);
  }, [routing]);

  const presetsByName = useMemo(
    () => new Map(savedRouting.available_presets.map((preset) => [preset.name, preset])),
    [savedRouting.available_presets],
  );

  const orderedRoles = useMemo(
    () => buildOrderedRoles(savedRouting.role_defaults),
    [savedRouting.role_defaults],
  );

  const resolvePresetLocality = (
    presetName: string,
    savedPresetName: string | undefined,
    savedLocality: ModelLocality | undefined,
  ): ModelLocality => {
    const matched = presetsByName.get(presetName);
    if (matched) return matched.locality;
    if (savedPresetName && presetName === savedPresetName && savedLocality) {
      return savedLocality;
    }
    return "unknown";
  };

  const mainAssistantPresetInfo = presetsByName.get(mainAssistant) ?? null;
  const mainAssistantLocality = resolvePresetLocality(
    mainAssistant,
    savedRouting.main_assistant,
    savedRouting.main_assistant_locality,
  );

  const isDirty = useMemo(() => {
    if (mainAssistant !== savedRouting.main_assistant) return true;
    if (autoApproveSessionLaunch !== Boolean(savedRouting.auto_approve_session_launch)) return true;
    for (const role of orderedRoles) {
      const draft = roleDrafts[role];
      const saved = savedRouting.role_defaults[role];
      if (!draft) continue;
      if (!saved) {
        if (draft.touched) return true;
        continue;
      }
      if (draft.preset !== saved.preset) return true;
      if ((draft.reasoning_effort ?? null) !== (saved.reasoning_effort ?? null)) return true;
      if ((draft.description ?? "") !== (saved.description ?? "")) return true;
    }
    return false;
  }, [autoApproveSessionLaunch, mainAssistant, orderedRoles, roleDrafts, savedRouting]);

  const updateRoleDraft = (role: string, updater: (prev: RoleDraft) => RoleDraft) => {
    setSavedNotice(false);
    setErrorMessage(null);
    setRoleDrafts((prev) => {
      const current = prev[role] ?? {
        preset: mainAssistant || "default",
        reasoning_effort: null,
        description: "",
        touched: false,
      };
      return {
        ...prev,
        [role]: { ...updater(current), touched: true },
      };
    });
  };

  const handleRolePresetChange = (role: string, nextPresetName: string) => {
    const nextPreset = presetsByName.get(nextPresetName);
    const supported = (nextPreset?.supported_reasoning_efforts ?? []).filter(Boolean);
    updateRoleDraft(role, (prev) => ({
      ...prev,
      preset: nextPresetName,
      reasoning_effort:
        prev.reasoning_effort && supported.includes(prev.reasoning_effort)
          ? prev.reasoning_effort
          : null,
    }));
  };

  const handleReset = () => {
    setMainAssistant(savedRouting.main_assistant);
    setAutoApproveSessionLaunch(Boolean(savedRouting.auto_approve_session_launch));
    setRoleDrafts(buildRoleDrafts(savedRouting));
    setErrorMessage(null);
    setSavedNotice(false);
  };

  const handleSave = async () => {
    if (!transport || saving) return;

    // Client-side sanity checks against available preset catalog when present.
    if (presetsByName.size > 0 && mainAssistant !== "default" && !presetsByName.has(mainAssistant)) {
      setErrorMessage(
        t("settings.modelRouting.errors.invalidPreset", {
          defaultValue: "Selected model preset is unknown or no longer available.",
        }),
      );
      return;
    }

    const nextRoleDefaults: Record<string, RoleModelDefaultUpdatePayload> = {};
    for (const role of orderedRoles) {
      const draft = roleDrafts[role];
      if (!draft) continue;
      const inSaved = Boolean(savedRouting.role_defaults[role]);
      if (!inSaved && !draft.touched) continue;

      if (presetsByName.size > 0 && draft.preset !== "default" && !presetsByName.has(draft.preset)) {
        setErrorMessage(
          t("settings.modelRouting.errors.invalidPreset", {
            defaultValue: "Selected model preset is unknown or no longer available.",
          }),
        );
        return;
      }

      const presetInfo = presetsByName.get(draft.preset);
      const supportedEfforts = (presetInfo?.supported_reasoning_efforts ?? []).filter(Boolean);
      if (
        draft.reasoning_effort
        && supportedEfforts.length > 0
        && !supportedEfforts.includes(draft.reasoning_effort)
      ) {
        setErrorMessage(
          t("settings.modelRouting.errors.invalidReasoningEffort", {
            defaultValue: "Selected reasoning effort is not supported by this preset.",
          }),
        );
        return;
      }

      const trimmedDesc = draft.description.trim();
      nextRoleDefaults[role] = {
        preset: draft.preset,
        reasoning_effort: draft.reasoning_effort ?? null,
        description: trimmedDesc ? trimmedDesc : null,
      };
    }

    setSaving(true);
    setErrorMessage(null);
    setSavedNotice(false);
    try {
      const updated = await updateSuperAgentModelRouting(transport, {
        main_assistant: mainAssistant,
        role_defaults: nextRoleDefaults,
        ...(autoApproveSessionLaunch !== Boolean(savedRouting.auto_approve_session_launch)
          ? { auto_approve_session_launch: autoApproveSessionLaunch }
          : {}),
      });
      setSavedRouting(updated);
      setMainAssistant(updated.main_assistant);
      setAutoApproveSessionLaunch(Boolean(updated.auto_approve_session_launch));
      setRoleDrafts(buildRoleDrafts(updated));
      setSavedNotice(true);
      onSaved?.(updated);
    } catch (err) {
      setErrorMessage(parseRoutingSaveError(err, t));
    } finally {
      setSaving(false);
    }
  };

  return (
    <section
      aria-label={t("settings.modelRouting.title", { defaultValue: "Model routing" })}
      data-testid="model-routing-section"
      className={cn("space-y-3", className)}
    >
      <div className="min-w-0">
        <SettingsSectionTitle>
          {t("settings.modelRouting.title", { defaultValue: "Model routing" })}
        </SettingsSectionTitle>
        <p className="px-1 text-xs text-muted-foreground">
          {t("settings.modelRouting.description", {
            defaultValue:
              "Choose default presets for Kohaku Home and each project role. Locality is verified from the configured provider and endpoint.",
          })}
        </p>
      </div>

      <SettingsGroup>
        <SettingsRow
          title={t("settings.modelRouting.mainAssistantTitle", {
            defaultValue: "Main assistant (Kohaku)",
          })}
          description={
            mainAssistantPresetInfo
              ? `${mainAssistantPresetInfo.provider} / ${mainAssistantPresetInfo.model}`
              : t("settings.modelRouting.mainAssistantHelp", {
                  defaultValue: "Used by Kohaku Home when interpreting requests and proposing work.",
                })
          }
        >
          <div
            data-testid="model-routing-main-assistant"
            className="flex flex-wrap items-center gap-2 sm:justify-end"
          >
            <LocalityBadge
              locality={mainAssistantLocality}
              testId="model-routing-main-locality"
            />
            <RoutingPresetDropdown
              value={mainAssistant}
              presets={savedRouting.available_presets}
              ariaLabel={t("settings.modelRouting.mainAssistantAria", {
                defaultValue: "Main assistant preset",
              })}
              testId="model-routing-main-preset"
              disabled={saving}
              onChange={(presetName) => {
                setMainAssistant(presetName);
                setSavedNotice(false);
                setErrorMessage(null);
              }}
            />
          </div>
        </SettingsRow>

        {orderedRoles.map((role) => {
          const draft = roleDrafts[role] ?? {
            preset: mainAssistant || "default",
            reasoning_effort: null,
            description: "",
            touched: false,
          };
          const savedRole = savedRouting.role_defaults[role];
          const presetInfo = presetsByName.get(draft.preset) ?? null;
          const locality = resolvePresetLocality(
            draft.preset,
            savedRole?.preset,
            savedRole?.locality,
          );
          const supportedEfforts = (presetInfo?.supported_reasoning_efforts ?? []).filter(Boolean);
          const roleLabel = formatRoleLabel(role, t);
          const providerLabel = presetInfo?.provider ?? savedRole?.provider ?? null;
          const modelLabel = presetInfo?.model ?? savedRole?.model ?? null;

          return (
            <div
              key={role}
              data-testid={`model-routing-role-${role}`}
              className="space-y-3 px-4 py-3.5 sm:px-5"
            >
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[14px] font-medium leading-5 text-foreground">
                      {roleLabel}
                    </span>
                    <LocalityBadge
                      locality={locality}
                      testId={`model-routing-role-locality-${role}`}
                    />
                  </div>
                  <p className="mt-0.5 truncate text-[12px] text-muted-foreground">
                    {providerLabel && modelLabel
                      ? `${providerLabel} / ${modelLabel}`
                      : draft.preset}
                  </p>
                </div>

                <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                  <RoutingPresetDropdown
                    value={draft.preset}
                    presets={savedRouting.available_presets}
                    ariaLabel={t("settings.modelRouting.rolePresetAria", {
                      defaultValue: "Preset for {{role}}",
                      role: roleLabel,
                    })}
                    testId={`model-routing-role-preset-${role}`}
                    disabled={saving}
                    onChange={(nextPreset) => handleRolePresetChange(role, nextPreset)}
                  />
                  <RoleEffortDropdown
                    value={draft.reasoning_effort}
                    options={supportedEfforts}
                    ariaLabel={t("settings.modelRouting.roleEffortAria", {
                      defaultValue: "Reasoning effort for {{role}}",
                      role: roleLabel,
                    })}
                    testId={`model-routing-role-effort-${role}`}
                    disabled={saving}
                    onChange={(effort) =>
                      updateRoleDraft(role, (prev) => ({
                        ...prev,
                        reasoning_effort: effort,
                      }))
                    }
                  />
                </div>
              </div>

              <div className="min-w-0">
                <label className="sr-only" htmlFor={`model-routing-desc-${role}`}>
                  {t("settings.modelRouting.roleDescriptionAria", {
                    defaultValue: "Description hint for {{role}}",
                    role: roleLabel,
                  })}
                </label>
                <Input
                  id={`model-routing-desc-${role}`}
                  type="text"
                  value={draft.description}
                  disabled={saving}
                  onChange={(event) =>
                    updateRoleDraft(role, (prev) => ({
                      ...prev,
                      description: event.target.value,
                    }))
                  }
                  placeholder={t("settings.modelRouting.roleDescriptionPlaceholder", {
                    defaultValue: "Optional short hint for when to use this role",
                  })}
                  className="min-h-11 text-[12.5px] sm:min-h-9 sm:h-9"
                />
              </div>
            </div>
          );
        })}

        <SettingsRow
          title={t("settings.modelRouting.autoApproveTitle", {
            defaultValue: "Auto-approve new session launch",
          })}
          description={t("settings.modelRouting.autoApproveDescription", {
            defaultValue:
              "When off (default), Kohaku Home asks you to manually confirm before launching a new project session. When on, sessions in already-authorized folders launch automatically.",
          })}
        >
          <div
            data-testid="model-routing-auto-approve"
            className="flex items-center gap-2 sm:justify-end"
          >
            <span className="text-[12px] text-muted-foreground">
              {autoApproveSessionLaunch
                ? t("settings.modelRouting.autoApproveOn", { defaultValue: "Auto-launch" })
                : t("settings.modelRouting.autoApproveOff", { defaultValue: "Manual confirm" })}
            </span>
            <ToggleButton
              checked={autoApproveSessionLaunch}
              disabled={saving}
              label={t("settings.modelRouting.autoApproveTitle", {
                defaultValue: "Auto-approve new session launch",
              })}
              onChange={(next) => {
                setAutoApproveSessionLaunch(next);
                setSavedNotice(false);
                setErrorMessage(null);
              }}
            />
          </div>
        </SettingsRow>

        <div className="flex flex-col gap-3 bg-muted/15 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-5">
          <div className="flex min-w-0 items-start gap-2 text-[12px] text-muted-foreground">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <p className="leading-snug" data-testid="model-routing-future-note">
              {t("settings.modelRouting.futureAllocationsOnly", {
                defaultValue:
                  "Changing role defaults affects future allocations only and leaves existing sessions unchanged.",
              })}
            </p>
          </div>
          <div className="flex shrink-0 flex-wrap items-center justify-end gap-2">
            {isDirty ? (
              <Button
                type="button"
                size="sm"
                variant="ghost"
                disabled={saving}
                data-testid="model-routing-reset"
                onClick={handleReset}
                className="min-h-11 rounded-full sm:min-h-8"
              >
                {t("settings.actions.cancel", { defaultValue: "Cancel" })}
              </Button>
            ) : null}
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={!isDirty || saving || !transport}
              data-testid="model-routing-save"
              onClick={() => void handleSave()}
              className="min-h-11 rounded-full sm:min-h-8"
            >
              {saving ? (
                <>
                  <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden />
                  {t("settings.actions.saving", { defaultValue: "Saving..." })}
                </>
              ) : (
                t("settings.modelRouting.save", { defaultValue: "Save routing" })
              )}
            </Button>
          </div>
        </div>
      </SettingsGroup>

      {errorMessage ? (
        <div
          role="alert"
          data-testid="model-routing-error"
          className="flex items-start gap-2 rounded-control border border-destructive/30 bg-destructive/5 px-3.5 py-2.5 text-[12.5px] text-destructive"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
          <span className="break-words [overflow-wrap:anywhere]">{errorMessage}</span>
        </div>
      ) : null}

      {savedNotice ? (
        <div
          role="status"
          data-testid="model-routing-saved"
          className="flex items-center gap-2 rounded-control border border-border/65 bg-muted/35 px-3.5 py-2.5 text-[12.5px] text-foreground"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden />
          <span>
            {t("settings.modelRouting.savedNotice", {
              defaultValue: "Model routing saved. Future allocations will use these defaults.",
            })}
          </span>
        </div>
      ) : null}
    </section>
  );
}
